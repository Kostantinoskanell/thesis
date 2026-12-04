"""F2 -- test vectors for the plasticity-engine C-simulation (fpga/hls/tb_plast_engine.cpp).

Each vector set is a directory fpga/hls/tv_f2/<set>[_net<n>_<preset>]/ (git-ignored: contains
trained weights; the suffix is omitted for net 0 / int8):
  params.bin   forward-core LOAD stream (scripts/f1_export_vectors.write_params format)
  pe.bin       engine PE_LOAD stream: PE_HDR (32 int32) + TH0[2][512] + RSTAR[2][512] + INV[2][512]
               + LUT[lut_n] + VQ[2][512] + S1M[512] + K0M[512] + CQ[8] + GQ[8] + SEED[16]
  frames.bin   int32 n, then per decision int32 [new_episode, direct_q[41], near_q[32]] (F1 format)
  lout.bin     per decision int32 Lout[4] (Q.16, the ARM's third factor)
  cfg.bin      uint32 [pe_flags]  (bit 0 ThreshAdapt, bit 1 e-prop)
  expected.bin per decision uint32: 31 forward words (F1 layout, dchk words 0: the forward core
               runs with ThreshAdapt off) + 7 engine words (plasticity_engine.PE_OUT_WORDS)
  meta.txt     how the set was made

Sets (default: both):
  cl  CLOSED LOOP. The golden model (integer forward + engine, ThreshAdapt eta 2^-10 + e-prop at
      the P3 eta, anchor 0.005, float linear TD critic on the "ARM") drives Go2NavEnv (sensor
      dropout 0.20, screening seed 9952: never used in evaluation) for --cl-eps (6) episodes; every
      frame and Lout word is recorded. A bit-exact C++ system fed the same frames + Lout makes the
      same decisions, so it would have produced the same trajectory.
  ol  OPEN-LOOP STRESS. recorded_obs.npz (F1) frames, matched eta (18.4 / 7.8e-4) so many updates
      cross the int8 LSB, ThreshAdapt eta 2^-8, delta_n = 0.5 sin(0.7 n) stand-in TD error.

Run (repo root):  python scripts/f2_export_vectors.py [--sets cl,ol] [--net 0] [--preset int8]
Verify the golden model against the exported files:  python scripts/f2_export_vectors.py --verify
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np

from nmc.fpga import fixed_point as fx
from nmc.fpga import plasticity_engine as pe
import f1_export_vectors as f1

TV = ROOT / "fpga" / "hls" / "tv_f2"
PE_MAGIC = 0x50453032
PE_HDR = ["magic", "version", "T", "Fr", "Fi", "Fz", "Fd", "alpha_sh", "eta_sh", "lam_sh", "DMAX", "ZMAX",
          "Fs", "G", "Fp", "S2m", "S2sh", "S1sh", "K0sh", "K2m", "K2sh", "BQs", "RQs", "BAs", "invT",
          "ANC", "ANCF", "WB0", "WB2", "qmax", "lut_n", "pad"]
FWD_WORDS = f1.EXP_WORDS                 # 31
P3_ETA = (0.07719, 0.002694)             # archive/P3_adaptation eta_choice.json (e-prop)
SETS = {
    "cl": dict(kind="closed", ta_eta_shift=10, eta=P3_ETA, anchor=0.005, ta=True, ep=True),
    "ol": dict(kind="open", ta_eta_shift=8, eta=f1.EP_ETA, anchor=0.005, ta=True, ep=True),
    # extra coverage of the PE_LEARN flag bits (not exported by default)
    "cl_ta": dict(kind="closed", ta_eta_shift=10, eta=P3_ETA, anchor=0.005, ta=True, ep=False),
    "ol_ep": dict(kind="open", ta_eta_shift=8, eta=f1.EP_ETA, anchor=0.005, ta=False, ep=True),
}


def make_engine(net, preset, s, seed=0):
    from nmc.controllers.snn_v2 import snn_v2_path
    ck = snn_v2_path(net)
    p = fx.params_from_checkpoint(ck, fx.PRESETS[preset])
    m = fx.FxpSNNv2(p)
    rs, sg = fx.calib_of(ck)
    eng = pe.PlasticEngineInt(m, rs, sg, ta_cfg=fx.ThreshAdaptConfig(eta_shift=s["ta_eta_shift"]),
                              eta=s["eta"], anchor=s["anchor"], seed=seed)
    return p, m, eng


def write_pe(path: Path, eng: pe.PlasticEngineInt):
    ta, ep, p = eng.ta, eng.ep, eng.m.p
    tc = ta.c
    h = dict(magic=PE_MAGIC, version=1, T=p.T, Fr=tc.rate_frac_bits, Fi=tc.inv_frac_bits, Fz=tc.z_frac_bits,
             Fd=tc.dth_frac_bits, alpha_sh=tc.alpha_shift, eta_sh=tc.eta_shift, lam_sh=tc.lam_shift, DMAX=ta.DMAX,
             ZMAX=ta.ZMAX, Fs=ep.c.sig_frac_bits, G=ep.c.guard_bits, Fp=ep.Fp, S2m=int(ep.S2m[0]), S2sh=ep.S2sh,
             S1sh=ep.S1sh, K0sh=ep.K0sh, K2m=int(ep.K2m[0]), K2sh=ep.K2sh, BQs=ep.BQs, RQs=ep.RQs, BAs=ep.BAs,
             invT=ep.invT, ANC=ep.ANC, ANCF=ep.c.anchor_frac_bits, WB0=ep.wb_q[0], WB2=ep.wb_q[2],
             qmax=(1 << (p.cfg.bits_of(0) - 1)) - 1, lut_n=len(ep.LUT), pad=0)
    if tc.stochastic:
        raise ValueError("the HLS engine implements deterministic ThreshAdapt rounding (24-bit offsets)")
    hdr = np.array([h[k] for k in PE_HDR], np.int64)
    arr = np.concatenate([p.TH0[0], p.TH0[1], ta.Rstar[0], ta.Rstar[1], ta.INV[0], ta.INV[1], ep.LUT,
                          ep.VQ[0], ep.VQ[1], ep.S1m, ep.K0m, np.pad(ep.cq, (0, 8 - p.T)),
                          np.pad(ep.gq, (0, 8 - p.T))]).astype(np.int64)
    assert np.abs(hdr).max() < 2 ** 31 and np.abs(arr).max() < 2 ** 31
    with open(path, "wb") as f:
        f.write(hdr.astype("<i4").tobytes())
        f.write(arr.astype("<i4").tobytes())
        f.write(ep.seeds.astype("<u4").tobytes())


def fwd_words(ev, S, action, counts):
    S = np.asarray(S, np.int64)
    lohi = np.stack([S & 0xFFFFFFFF, (S >> 32) & 0xFFFFFFFF], 1).ravel()
    evw = (np.asarray(ev, np.int64).reshape(16, 4) << np.array([0, 8, 16, 24])).sum(1)
    return np.concatenate([evw, lohi, [action, counts[0].sum(), counts[1].sum(), f1.chk(counts[0]),
                                       f1.chk(counts[1]), 0, 0]])


def replay(net, preset, s, frames, lout, stats=None):
    """Golden system on recorded frames + Lout: forward (TA off in the core) then engine.learn.
    Returns (n, 38) expected words. stats (dict) collects datapath ranges / change counts."""
    p, m, eng = make_engine(net, preset, s)
    enc = fx.SigmaDeltaInt(p.cfg.sd_frac_bits, p.nmax)
    out = np.zeros((len(frames), FWD_WORDS + pe.PE_OUT_WORDS), np.int64)
    W0_start = p.Wq[0].copy()
    for n, fr in enumerate(frames):
        if fr[0]:
            enc.reset()
        ev = enc.step(fr[42:])
        xq = m.make_input(fr[1:42], ev)
        r = m.forward(xq, record=True)
        w = eng.learn(r, xq, lout[n], ta=s["ta"], ep=s["ep"])
        out[n] = np.concatenate([fwd_words(ev, r["S"], r["action"], r["counts"]), w])
        if stats is not None:
            last = eng.ep.last
            for k in ("P", "ebar", "L1"):
                stats[f"max|{k}|"] = max(stats.get(f"max|{k}|", 0), int(np.abs(last[k]).max()) if last else 0)
            stats.setdefault("n_changed_W0", []).append(eng.ep.n_changed[0])
            stats.setdefault("n_changed_W2", []).append(eng.ep.n_changed[2])
            stats.setdefault("spikes", []).append([int(r["counts"][0].sum()), int(r["counts"][1].sum())])
            stats.setdefault("dth_absmean", []).append(float(np.mean([np.abs(eng.ta.dth_real(l)).mean()
                                                                      for l in range(2)])))
    if stats is not None:
        stats["W0_frac_changed_end"] = float(np.mean(p.Wq[0] != W0_start))
        stats["W0_absdiff_end"] = float(np.abs(p.Wq[0] - W0_start).mean())
    return out


def run_closed_loop(net, preset, s, n_eps, seed0=9952, shift="sensor", severity=0.20, onset=0.5):
    from nmc.controllers.snn_v2 import snn_v2_path
    from p2_shifts import make_env_cfg, make_env
    env = make_env(shift, make_env_cfg(shift, severity, onset))
    ctrl = pe.FxpPlasticController(snn_v2_path(net), preset, ta=s["ta"], ep=s["ep"],
                                   ta_cfg=fx.ThreshAdaptConfig(eta_shift=s["ta_eta_shift"]), eta=s["eta"],
                                   anchor=s["anchor"])
    eps = []
    for ep in range(n_eps):
        obs, _ = env.reset(seed=seed0 * 100 + ep)
        ctrl.reset_episode()
        steps = 0
        while True:
            a = ctrl.act(obs)
            obs, r, term, trunc, info = env.step(a)
            ctrl.observe(r, obs, term or trunc)
            steps += 1
            if term or trunc:
                break
        eps.append({"env_seed": seed0 * 100 + ep, "steps": steps, "reached": int(info["reached"]),
                    "collision": int(bool(info.get("collision")))})
    env.close()
    L = ctrl.log
    live = np.array([np.concatenate([fwd_words(*f), w]) for f, w in zip(L["fwd"], L["pe"])])
    return np.array(L["frames"], np.int64), np.array(L["lout"], np.int64), live, eps, np.array(L["delta"])


def ol_inputs(net, preset, n_eps, name="ol"):
    p, m, _ = f1.build(net, preset)
    frames = f1.make_frames(net, n_eps, p.cfg, p.theta)
    # the same deterministic third factor as F1 (pi from the integer logits of the run itself
    # would couple Lout to the plastic forward; a fixed Lout sequence keeps the vector simple)
    s = SETS[name]
    _, m, eng = make_engine(net, preset, s)
    enc = fx.SigmaDeltaInt(p.cfg.sd_frac_bits, p.nmax)
    lout = []
    for n, fr in enumerate(frames):
        if fr[0]:
            enc.reset()
        ev = enc.step(fr[42:])
        xq = m.make_input(fr[1:42], ev)
        r = m.forward(xq, record=True)
        Lq = pe.lout_q16(0.5 * np.sin(0.7 * n), r["logits"], r["action"])
        eng.learn(r, xq, Lq, ta=s["ta"], ep=s["ep"])
        lout.append(Lq)
    return frames, np.array(lout, np.int64)


def save_set(d: Path, net, preset, s, frames, lout, expected, meta):
    d.mkdir(parents=True, exist_ok=True)
    p, m, eng = make_engine(net, preset, s)
    f1.write_params(d / "params.bin", p, eng.ta)
    write_pe(d / "pe.bin", eng)
    with open(d / "frames.bin", "wb") as f:
        f.write(np.array([len(frames)], "<i4").tobytes())
        f.write(frames.astype("<i4").tobytes())
    f1.to_u32(lout).tofile(d / "lout.bin")
    np.array([int(s["ta"]) | (int(s["ep"]) << 1)], "<u4").tofile(d / "cfg.bin")
    f1.to_u32(expected).tofile(d / "expected.bin")
    (d / "meta.txt").write_text(json.dumps(meta, indent=1))


def export(sets, net, preset, cl_eps, ol_eps, tv: Path = TV):
    for name in sets:
        s = SETS[name]
        t0 = time.time()
        stats = {}
        meta = {"set": name, "net": net, "preset": preset, **{k: v for k, v in s.items()}}
        if s["kind"] == "closed":
            frames, lout, live, eps, delta = run_closed_loop(net, preset, s, cl_eps)
            exp = replay(net, preset, s, frames, lout, stats)
            bad = int((f1.to_u32(exp) != f1.to_u32(live)).sum())
            if bad:
                raise SystemExit(f"replay != live closed loop ({bad} words)")
            meta.update(episodes=eps, delta_absmean=float(np.abs(delta).mean()),
                        delta_absmax=float(np.abs(delta).max()))
        else:
            frames, lout = ol_inputs(net, preset, ol_eps, name)
            exp = replay(net, preset, s, frames, lout, stats)
        nc0, nc2 = np.array(stats.pop("n_changed_W0")), np.array(stats.pop("n_changed_W2"))
        spk = np.array(stats.pop("spikes"))
        dth = np.array(stats.pop("dth_absmean"))
        meta.update(decisions=len(frames), stats={k: v for k, v in stats.items()},
                    W0_changes_per_decision_mean=float(nc0.mean()), W0_changes_total=int(nc0.sum()),
                    W2_changes_per_decision_mean=float(nc2.mean()), W2_changes_total=int(nc2.sum()),
                    spikes_L0_mean=float(spk[:, 0].mean()), spikes_L1_mean=float(spk[:, 1].mean()),
                    spikes_L0_p95=float(np.percentile(spk[:, 0], 95)),
                    dth_absmean_end=float(dth[-1]), seconds=round(time.time() - t0, 1))
        dname = name if (net == 0 and preset == "int8") else f"{name}_net{net}_{preset}"
        save_set(tv / dname, net, preset, s, frames, lout, exp, meta)
        np.savez_compressed(tv / dname / "trace.npz", n_changed_W0=nc0, n_changed_W2=nc2, spikes=spk,
                            dth_absmean=dth)
        print(f"[{dname}] {len(frames)} decisions -> {tv / dname}  ({meta['seconds']} s)")
        print(json.dumps({k: v for k, v in meta.items() if k not in ("eta",)}, indent=1))


def verify(tv: Path = TV, sets: list | None = None, limit: int | None = None) -> int:
    """Re-run the golden system on the exported frames + Lout; number of mismatching words.
    sets: directory names (default all); limit: only the first `limit` decisions of each set."""
    bad = 0
    for d in sorted(x for x in tv.iterdir() if (x / "meta.txt").exists()):
        if sets and d.name not in sets:
            continue
        meta = json.loads((d / "meta.txt").read_text())
        s = SETS[meta["set"]]
        n = int(np.fromfile(d / "frames.bin", "<i4", count=1)[0])
        frames = np.fromfile(d / "frames.bin", "<i4")[1:].reshape(n, f1.FRAME_WORDS).astype(np.int64)
        lout = np.fromfile(d / "lout.bin", "<i4").reshape(n, 4).astype(np.int64)
        k = n if limit is None else min(n, limit)
        e = f1.to_u32(replay(meta["net"], meta["preset"], s, frames[:k], lout[:k]))
        ref = np.fromfile(d / "expected.bin", "<u4").reshape(n, -1)[:k]
        b = int((e != ref).sum())
        print(f"{d.name}: {k}/{n} decisions, mismatching words {b}")
        bad += b
    return bad


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", default="cl,ol")
    ap.add_argument("--net", type=int, default=0)
    ap.add_argument("--preset", default="int8")
    ap.add_argument("--cl-eps", type=int, default=6)
    ap.add_argument("--ol-eps", type=int, default=2)
    ap.add_argument("--out", default=str(TV))
    ap.add_argument("--verify", action="store_true")
    a = ap.parse_args()
    if a.verify:
        b = verify(Path(a.out))
        print("golden model vs exported F2 vectors: mismatching words =", b)
        sys.exit(1 if b else 0)
    export(a.sets.split(","), a.net, a.preset, a.cl_eps, a.ol_eps, Path(a.out))
