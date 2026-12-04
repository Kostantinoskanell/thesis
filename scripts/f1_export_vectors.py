"""F1 -- export test vectors for the HLS C-simulation testbench (fpga/hls/tb_snn_core.cpp).

Writes into fpga/hls/tv/ (git-ignored: it contains the trained weights):
  params.bin     int32 header (HDR_FIELDS) + int32 per-neuron constants + int8 weights
                 (W0 [512][105] post-major, W1T [512 pre][512 post], W2T [512 pre][4])
  frames.bin     int32 n_frames, then per frame int32 [new_episode, direct_q[41], near_q[32]]
  expected_frozen.bin / expected_ta.bin
                 per frame uint32 [events[64] packed 4 per word (16 words), S[4] as (lo, hi) pairs, action,
                 spikes_L0, spikes_L1, chk_L0, chk_L1, dchk_L0, dchk_L1]
                 chk_l = sum_j (j+1) * count_j mod 2^32 (per-neuron spike counts);
                 dchk_l = sum_j (j+1) * D_j mod 2^32 (ThreshAdapt offsets after the update).
The expected outputs come from the Python golden model (src/nmc/fpga/fixed_point.py) fed the
same integer frames, so a bit-exact C++ core must reproduce every word.

Run (repo root): python scripts/f1_export_vectors.py [--net 0] [--preset int8] [--episodes 2]
Verify the golden model against the files: python scripts/f1_export_vectors.py --verify
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np

from nmc.fpga import fixed_point as fx

TV = ROOT / "fpga" / "hls" / "tv"
REC = ROOT / "archive" / "F1_fixed_point" / "recorded_obs.npz"
MAGIC = 0x534E4E32          # "SNN2"
HDR_FIELDS = ["magic", "version", "n_in", "n_h", "n_out", "T", "F0", "F1", "F2", "mem_bits", "out_bits",
              "leak_bits", "Fa", "BQ", "RQ", "ev_unit", "sd_k", "nmax", "Fr", "Fi", "Fz", "Fd",
              "alpha_sh", "eta_sh", "lam_sh", "DMAX", "ZMAX", "w_bits", "x_bits", "pad0", "pad1", "pad2"]
FRAME_WORDS = 1 + 41 + 32
EXP_WORDS = 16 + 8 + 1 + 2 + 2 + 2


def build(net: int, preset: str):
    from nmc.controllers.snn_v2 import snn_v2_path
    ck = snn_v2_path(net)
    p = fx.params_from_checkpoint(ck, fx.PRESETS[preset])
    m = fx.FxpSNNv2(p)
    rs, sg = fx.calib_of(ck)
    ta = fx.ThreshAdaptInt(m, rs, sg)
    return p, m, ta


def write_params(path: Path, p: fx.FxpParams, ta: fx.ThreshAdaptInt):
    c, tc = p.cfg, ta.c
    h = dict(magic=MAGIC, version=1, n_in=105, n_h=512, n_out=4, T=p.T, F0=c.frac_bits[0], F1=c.frac_bits[1],
             F2=c.frac_bits[2], mem_bits=c.mem_bits, out_bits=c.out_bits, leak_bits=c.leak_bits,
             Fa=c.adapt_frac_bits, BQ=p.BQ, RQ=p.RQ, ev_unit=p.ev_unit, sd_k=c.sd_frac_bits, nmax=p.nmax,
             Fr=tc.rate_frac_bits, Fi=tc.inv_frac_bits, Fz=tc.z_frac_bits, Fd=tc.dth_frac_bits,
             alpha_sh=tc.alpha_shift, eta_sh=tc.eta_shift, lam_sh=tc.lam_shift, DMAX=ta.DMAX, ZMAX=ta.ZMAX,
             w_bits=c.bits_of(0), x_bits=c.x_bits, pad0=0, pad1=0, pad2=0)
    if max(c.bits_of(l) for l in range(3)) > 8:
        raise ValueError("the HLS core stores int8 weights")
    hdr = np.array([h[k] for k in HDR_FIELDS], np.int64)
    per = np.concatenate([p.TH0[0], p.TH0[1], p.KA[0], p.KA[1], ta.Rstar[0], ta.Rstar[1], ta.INV[0], ta.INV[1]])
    for arr in (hdr, per):
        assert np.abs(arr).max() < 2 ** 31
    with open(path, "wb") as f:
        f.write(hdr.astype("<i4").tobytes())
        f.write(per.astype("<i4").tobytes())
        f.write(p.Wq[0].astype(np.int8).tobytes())                          # [post][pre]
        f.write(np.ascontiguousarray(p.Wq[1].T).astype(np.int8).tobytes())  # [pre][post]
        f.write(np.ascontiguousarray(p.Wq[2].T).astype(np.int8).tobytes())  # [pre][out]


def make_frames(net: int, n_eps: int, cfg: fx.FxpConfig, theta: float):
    d = np.load(REC)
    sel = np.flatnonzero(d["net"] == net)
    frames = []
    for e in np.unique(d["ep_id"][sel])[:n_eps]:
        for k, i in enumerate(sel[d["ep_id"][sel] == e]):
            o = d["obs"][i]
            frames.append(np.concatenate([[int(k == 0)], fx.quantise_direct(o, cfg.x_bits),
                                          fx.quantise_nearness(o, theta, cfg.sd_frac_bits)]))
    fr = np.array(frames, np.int64)
    assert fr.shape[1] == FRAME_WORDS and fr[:, 42:].max() < 2 ** 16 and fr[:, 1:42].max() < 256
    return fr


def chk(v):
    return int(np.sum((np.arange(len(v), dtype=np.int64) + 1) * np.asarray(v, np.int64)) & 0xFFFFFFFF)


def golden_outputs(p, m, ta, frames, adapt: bool):
    enc = fx.SigmaDeltaInt(p.cfg.sd_frac_bits, p.nmax)
    out = np.zeros((len(frames), EXP_WORDS), np.int64)
    for n, fr in enumerate(frames):
        if fr[0]:
            enc.reset()
        ev = enc.step(fr[42:])
        r = m.forward(m.make_input(fr[1:42], ev))
        if adapt:
            ta.update(r["counts"])
        S = r["S"].astype(np.int64)
        lohi = np.stack([S & 0xFFFFFFFF, (S >> 32) & 0xFFFFFFFF], 1).ravel()
        evw = (ev.reshape(16, 4) << np.array([0, 8, 16, 24])).sum(1)     # 4 uint8 per word
        out[n] = np.concatenate([evw, lohi, [r["action"], r["counts"][0].sum(), r["counts"][1].sum(),
                                            chk(r["counts"][0]), chk(r["counts"][1]),
                                            chk(ta.D[0]) if adapt else 0, chk(ta.D[1]) if adapt else 0]])
    return out


def to_u32(a):
    return (np.asarray(a, np.int64) & 0xFFFFFFFF).astype("<u4")


def export(net: int, preset: str, n_eps: int, tv: Path = TV):
    tv.mkdir(parents=True, exist_ok=True)
    p, m, ta = build(net, preset)
    write_params(tv / "params.bin", p, ta)
    frames = make_frames(net, n_eps, p.cfg, p.theta)
    with open(tv / "frames.bin", "wb") as f:
        f.write(np.array([len(frames)], "<i4").tobytes())
        f.write(frames.astype("<i4").tobytes())
    for name, adapt in (("frozen", False), ("ta", True)):
        p, m, ta = build(net, preset)
        e = golden_outputs(p, m, ta, frames, adapt)
        to_u32(e).tofile(tv / f"expected_{name}.bin")
    (tv / "expected.bin").write_bytes((tv / "expected_frozen.bin").read_bytes())
    (tv / "meta.txt").write_text(f"net {net}\npreset {preset}\nframes {len(frames)}\nepisodes {n_eps}\n")
    export_eprop(net, preset, tv)
    print(f"exported {len(frames)} frames (net {net}, {preset}) -> {tv}")


# ---------------------------------------------------------------------------- e-prop vectors
EP_HDR = ["Fs", "G", "Fp", "S2m", "S2sh", "S1sh", "K0sh", "K2m", "K2sh", "BQs", "RQs", "BAs", "invT", "ANC",
          "ANCF", "WB0", "WB2", "qmax", "lut_n", "T", "pad0", "pad1", "pad2", "pad3"]
EP_ETA = (18.4, 7.82e-4)          # "matched" eta: updates cross the int8 LSB -> the forward changes too
EP_OUT_WORDS = 2


def ep_engine(m):
    return fx.EPropInt(m, eta=EP_ETA, anchor=0.005, cfg=fx.EPropIntConfig(guard_bits=16, round_mode="shadow"))


def write_eprop(path: Path, eng):
    p = eng.m.p
    h = dict(Fs=eng.c.sig_frac_bits, G=eng.c.guard_bits, Fp=eng.Fp, S2m=int(eng.S2m[0]), S2sh=eng.S2sh,
             S1sh=eng.S1sh, K0sh=eng.K0sh, K2m=int(eng.K2m[0]), K2sh=eng.K2sh, BQs=eng.BQs, RQs=eng.RQs,
             BAs=eng.BAs, invT=eng.invT, ANC=eng.ANC, ANCF=eng.c.anchor_frac_bits, WB0=eng.WB[0], WB2=eng.WB[2],
             qmax=(1 << (p.cfg.bits_of(0) - 1)) - 1, lut_n=len(eng.LUT), T=p.T, pad0=0, pad1=0, pad2=0, pad3=0)
    hdr = np.array([h[k] for k in EP_HDR], np.int64)
    arr = np.concatenate([eng.LUT, eng.VQ[0], eng.VQ[1], eng.S1m, eng.K0m, np.pad(eng.cq, (0, 8 - p.T)),
                          np.pad(eng.gq, (0, 8 - p.T))]).astype(np.int64)
    assert np.abs(hdr).max() < 2 ** 31 and np.abs(arr).max() < 2 ** 31
    with open(path, "wb") as f:
        f.write(hdr.astype("<i4").tobytes())
        f.write(arr.astype("<i4").tobytes())


def ep_golden(net, preset, frames):
    """Frozen-ThreshAdapt-off forward + e-prop after every decision. Lout = delta (onehot - pi),
    pi = softmax of the integer model's logits, delta_n = 0.5 sin(0.7 n) (stand-in for the ARM's
    TD error). Returns (Lout_q (n,4), expected (n, 31 + 2))."""
    p, m, ta = build(net, preset)
    eng = ep_engine(m)
    enc = fx.SigmaDeltaInt(p.cfg.sd_frac_bits, p.nmax)
    L, out = [], []
    for n, fr in enumerate(frames):
        if fr[0]:
            enc.reset()
        ev = enc.step(fr[42:])
        xq = m.make_input(fr[1:42], ev)
        r = m.forward(xq, record=True)
        y = r["logits"]; pi = np.exp(y - y.max()); pi /= pi.sum()
        oh = np.zeros(4); oh[r["action"]] = 1
        Lq = np.rint(0.5 * np.sin(0.7 * n) * (oh - pi) * 65536).astype(np.int64)
        eng.step(r, xq, Lq, apply=True)
        S = r["S"].astype(np.int64)
        evw = (ev.reshape(16, 4) << np.array([0, 8, 16, 24])).sum(1)
        lohi = np.stack([S & 0xFFFFFFFF, (S >> 32) & 0xFFFFFFFF], 1).ravel()
        out.append(np.concatenate([evw, lohi, [r["action"], r["counts"][0].sum(), r["counts"][1].sum(),
                                               chk(r["counts"][0]), chk(r["counts"][1]), 0, 0,
                                               chk(eng.W_sh[0].ravel()), chk(eng.W_sh[2].ravel())]]))
        L.append(Lq)
    return np.array(L), np.array(out), eng


def export_eprop(net: int, preset: str, tv: Path = TV):
    p, m, ta = build(net, preset)
    write_eprop(tv / "eprop.bin", ep_engine(m))
    n = int(np.fromfile(tv / "frames.bin", "<i4", count=1)[0])
    frames = np.fromfile(tv / "frames.bin", "<i4")[1:].reshape(n, FRAME_WORDS).astype(np.int64)
    L, e, eng = ep_golden(net, preset, frames)
    to_u32(L).tofile(tv / "lout.bin")
    to_u32(e).tofile(tv / "expected_eprop.bin")
    ch = np.abs(eng.m.p.Wq[0] - build(net, preset)[0].Wq[0])
    print(f"e-prop vectors: {n} decisions; int8 W0 entries changed by the end: {np.mean(ch != 0):.2%}")


def verify(tv: Path = TV) -> int:
    """Re-run the golden model on the exported frames; number of mismatching words."""
    meta = dict(l.split() for l in (tv / "meta.txt").read_text().splitlines())
    net, preset = int(meta["net"]), meta["preset"]
    n = int(np.fromfile(tv / "frames.bin", "<i4", count=1)[0])
    frames = np.fromfile(tv / "frames.bin", "<i4")[1:].reshape(n, FRAME_WORDS).astype(np.int64)
    bad = 0
    for name, adapt in (("frozen", False), ("ta", True)):
        p, m, ta = build(net, preset)
        e = to_u32(golden_outputs(p, m, ta, frames, adapt))
        ref = np.fromfile(tv / f"expected_{name}.bin", "<u4").reshape(n, EXP_WORDS)
        bad += int((e != ref).sum())
    if (tv / "expected_eprop.bin").exists():
        _, e, _ = ep_golden(net, preset, frames)
        ref = np.fromfile(tv / "expected_eprop.bin", "<u4").reshape(n, -1)
        bad += int((to_u32(e) != ref).sum())
    return bad


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--net", type=int, default=0)
    ap.add_argument("--preset", default="int8")
    ap.add_argument("--episodes", type=int, default=2)
    ap.add_argument("--out", default=str(TV))
    ap.add_argument("--verify", action="store_true")
    a = ap.parse_args()
    if a.verify:
        b = verify(Path(a.out))
        print("golden model vs exported vectors: mismatching words =", b)
        sys.exit(1 if b else 0)
    export(a.net, a.preset, a.episodes, Path(a.out))
