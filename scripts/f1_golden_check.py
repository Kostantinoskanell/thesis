"""F1 / D1 -- float SNN v2 vs the integer golden model (src/nmc/fpga/fixed_point.py), open loop.

1. record: the FLOAT frozen SNN v2 drives Go2NavEnv under sensor dropout 0.20 on screening
   seeds (never used by any evaluation: unit seeds 9950-9951, env seed = seed*100 + ep), the
   37-d observations of every decision are stored (recorded_obs.npz) together with the float
   logits / actions.
2. forward agreement: every integer config replays the same observation sequences (its own
   integer sigma-delta encoder, reset per episode) -> per-decision action agreement, logit
   error, event / spike agreement, saturation counts, peak register magnitudes.
3. ThreshAdapt: float ThreshAdaptSNNv2 vs ThreshAdaptInt on the same sequences (each adapts on
   its own spikes): threshold-offset error and action agreement.
4. e-prop: (a) the rank-1 factorisation (float64) vs EPropSNNv2._update, (b) EPropInt vs the
   float update (cosine, relative error), (c) the fraction of int<b> weights an update changes
   under nearest rounding (the sub-LSB problem) at P1's eta and at the "matched" eta.

Run (repo root): python scripts/f1_golden_check.py [--eps 5] [--skip-record]
Outputs: archive/F1_fixed_point/{recorded_obs.npz, golden_sweep.csv, golden_check.md,
         thresh_adapt_check.csv, eprop_check.csv, fig_*.png}
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np
import torch

from nmc.fpga import fixed_point as fx

OUT = ROOT / "archive" / "F1_fixed_point"
SEEDS = (9950, 9951)


def record(n_eps: int) -> dict:
    from p2_shifts import make_env_cfg, make_env
    from nmc.controllers.snn_v2 import SNNv2Controller, snn_v2_path
    import mujoco
    cfg = make_env_cfg("sensor", 0.20, 0.5)
    data = {"obs": [], "net": [], "ep_id": [], "logits": [], "action": []}
    eid = 0
    for net in (0, 1, 2):
        ctrl = SNNv2Controller(snn_v2_path(net))
        env = make_env("sensor", cfg)
        for seed in SEEDS:
            for ep in range(n_eps):
                obs, _ = env.reset(seed=seed * 100 + ep)
                ctrl.reset_episode()
                while True:
                    a = ctrl.act(obs)
                    data["obs"].append(np.asarray(obs, np.float64))
                    data["logits"].append(ctrl.logits())
                    data["action"].append(a)
                    data["net"].append(net)
                    data["ep_id"].append(eid)
                    obs, r, te, tr, info = env.step(a)
                    ctrl.observe(r, obs, te or tr)
                    if te or tr:
                        break
                eid += 1
        env.close()
    d = {k: np.asarray(v) for k, v in data.items()}
    d["obs"] = d["obs"].astype(np.float64)
    d["mujoco"] = np.array(mujoco.__version__)
    return d


def episodes(d, net):
    for e in np.unique(d["ep_id"][d["net"] == net]):
        yield np.flatnonzero(d["ep_id"] == e)


def float_events(d, idx):
    from nmc.encoding.lidar_events import LidarEventEncoder
    enc = LidarEventEncoder("sd:theta=0.01,nmax=3,leak=1.0")
    out = []
    for i in idx:
        enc.step(d["obs"][i])
        out.append(enc.last_events.copy())
    return np.array(out)


def float_counts(net, d, idx):
    """Per-decision hidden spike counts of the float model (for spike agreement)."""
    from nmc.controllers.snn_v2 import SNNv2Controller, snn_v2_path
    c = SNNv2Controller(snn_v2_path(net))
    c.reset_episode()
    res = []
    for i in idx:
        c.act(d["obs"][i])
        sp = c._last["spikes"]
        res.append([torch.stack([s[l][0] for s in sp]).sum(0).numpy().astype(np.int64) for l in range(2)])
    return res


def eval_config(d, cfg: fx.FxpConfig, with_spikes=False, fcounts=None):
    from nmc.controllers.snn_v2 import snn_v2_path
    rows = {"agree": [], "abserr": [], "relerr": [], "margin": [], "ev_agree": [], "spk_agree": []}
    sat, mx, mxS = 0, [0, 0, 0], 0
    for net in (0, 1, 2):
        ctrl = fx.FxpSNNv2Controller(snn_v2_path(net), cfg)
        for k, idx in enumerate(episodes(d, net)):
            ctrl._pending_reset = True
            fev = float_events(d, idx)
            for j, i in enumerate(idx):
                xq = ctrl.encode(d["obs"][i])
                ev = (xq[41:] // ctrl.params.ev_unit)
                out = ctrl.model.forward(xq)
                lf = d["logits"][i]
                rows["agree"].append(out["action"] == d["action"][i])
                e = np.abs(out["logits"] - lf)
                rows["abserr"].append(e.max())
                rows["relerr"].append(e.max() / max(lf.max() - lf.min(), 1e-9))
                srt = np.sort(lf)
                rows["margin"].append(srt[-1] - srt[-2])
                rows["ev_agree"].append(float(np.mean(ev == fev[j])))
                if with_spikes and fcounts is not None:
                    fc = fcounts[(net, k)][j]
                    rows["spk_agree"].append(float(np.mean([np.mean(out["counts"][l] == fc[l]) for l in range(2)])))
        sat += ctrl.model.sat_count[0]
        mx = [max(a, b) for a, b in zip(mx, ctrl.model.max_abs_mem)]
        mxS = max(mxS, ctrl.model.max_abs_S)
    r = {k: np.asarray(v) for k, v in rows.items()}
    r.update(sat=sat, max_mem=mx, max_S=mxS)
    return r


SWEEP = [
    # (name, cfg) -- the first block = closed-loop arms (fixed before any closed-loop result)
    ("int16 (sanity)", fx.PRESETS["int16"]),
    ("int8", fx.PRESETS["int8"]),
    ("int6", fx.PRESETS["int6"]),
    ("int4", fx.PRESETS["int4"]),
    ("int3", fx.FxpConfig(w_bits=3)),
    ("int2", fx.FxpConfig(w_bits=2)),
    ("int8 per-channel", fx.FxpConfig(w_bits=8, per_channel=True)),
    ("int6 per-channel", fx.FxpConfig(w_bits=6, per_channel=True)),
    ("int4 per-channel", fx.FxpConfig(w_bits=4, per_channel=True)),
    ("int8, x 6 bit", fx.FxpConfig(w_bits=8, x_bits=6)),
    ("int8, x 4 bit", fx.FxpConfig(w_bits=8, x_bits=4)),
    ("int8, leak 8 bit", fx.FxpConfig(w_bits=8, leak_bits=8)),
    ("int8, leak 12 bit", fx.FxpConfig(w_bits=8, leak_bits=12)),
    ("int8, F = 0/0/0", fx.FxpConfig(w_bits=8, frac_bits=(0, 0, 0))),
    ("int8, F = 0/4/4", fx.FxpConfig(w_bits=8, frac_bits=(0, 4, 4))),
    ("int8, Fa 6", fx.FxpConfig(w_bits=8, adapt_frac_bits=6)),
    ("int8, mem 24 bit", fx.FxpConfig(w_bits=8, mem_bits=24)),
    ("int8, mem 20 bit", fx.FxpConfig(w_bits=8, mem_bits=20)),
    ("int8, mem 16 bit", fx.FxpConfig(w_bits=8, mem_bits=16)),
    ("int8, F=0/0/0, mem 16", fx.FxpConfig(w_bits=8, frac_bits=(0, 0, 0), mem_bits=16, out_bits=24)),
    ("int8, sd k=4", fx.FxpConfig(w_bits=8, sd_frac_bits=4)),
    ("int8, sd k=0", fx.FxpConfig(w_bits=8, sd_frac_bits=0)),
]


def threshadapt_check(d):
    """Float ThreshAdaptSNNv2 vs ThreshAdaptInt, both adapting on their own spikes over the
    whole recorded sequence of a net (state persists across episodes, as in the runner)."""
    from nmc.controllers.snn_v2 import ThreshAdaptSNNv2, snn_v2_path
    rows = []
    for name, cfg in (("int16", fx.PRESETS["int16"]), ("int8", fx.PRESETS["int8"])):
        for net in (0, 1, 2):
            fc = ThreshAdaptSNNv2(snn_v2_path(net))
            ic = fx.FxpSNNv2Controller(snn_v2_path(net), cfg, thresh_adapt=True)
            agree, n, derr, dabs = 0, 0, [], []
            for idx in episodes(d, net):
                fc.reset_episode(); ic.reset_episode()
                for j, i in enumerate(idx):
                    a = fc.act(d["obs"][i]); b = ic.act(d["obs"][i])
                    done = j == len(idx) - 1
                    nxt = d["obs"][idx[j + 1]] if not done else d["obs"][i]
                    fc.observe(0.0, nxt, done); ic.observe(0.0, nxt, done)
                    agree += a == b; n += 1
                    for l in range(2):
                        derr.append(np.abs(ic.ta.dth_real(l) - fc.dth[l]).max())
                        dabs.append(np.abs(fc.dth[l]).mean())
            # also: integer ThreshAdapt fed the FLOAT controller's spike counts (pure datapath check)
            rows.append({"config": name, "net": net, "decisions": n, "action_agree": agree / n,
                         "dth_maxerr": float(np.max(derr)), "dth_err_median": float(np.median(derr)),
                         "dth_absmean_float": float(np.mean(dabs))})
    return rows


TA_VARIANTS = [("24-bit dth (default)", fx.ThreshAdaptConfig()),
               ("16-bit dth, round-to-nearest", fx.ThreshAdaptConfig(dth_frac_bits=16)),
               ("16-bit dth, stochastic rounding", fx.ThreshAdaptConfig(dth_frac_bits=16, stochastic=True)),
               ("8-bit state, round-to-nearest", fx.TA_STATE8),
               ("8-bit state, stochastic rounding", fx.TA_STATE8_SR),
               ("8-bit dth + SR, 11-bit rate", fx.TA_DTH8_SR)]


def threshadapt_datapath_check(d):
    """ThreshAdaptInt driven by the float model's own spike counts -> isolates the integer
    rule's rounding (no forward-pass differences). State-width variants x eta in {2^-8 (the
    M14/P3 default), 2^-10}: the 8-bit state underflows (the eta and lam steps fall below one
    LSB), 16 bits track the float rule, stochastic rounding restores the mean drift."""
    import dataclasses
    from nmc.controllers.snn_v2 import ThreshAdaptSNNv2, snn_v2_path
    rows = []
    for eta_sh in (8, 10):
        for net in (0, 1, 2):
            fc = ThreshAdaptSNNv2(snn_v2_path(net), eta=2.0 ** -eta_sh)
            rs, sg = fx.calib_of(snn_v2_path(net))
            tas = {}
            for vname, vcfg in TA_VARIANTS:
                m = fx.FxpSNNv2(fx.params_from_checkpoint(snn_v2_path(net), fx.PRESETS["int8"]))
                tas[vname] = fx.ThreshAdaptInt(m, rs, sg, dataclasses.replace(vcfg, eta_shift=eta_sh, seed=net))
            err = {v: [] for v in tas}
            last = None
            for idx in episodes(d, net):
                fc.reset_episode()
                for j, i in enumerate(idx):
                    fc.act(d["obs"][i])
                    sp = fc._last["spikes"]
                    counts = [torch.stack([s[l][0] for s in sp]).sum(0).numpy().astype(np.int64) for l in range(2)]
                    fc.observe(0.0, d["obs"][i], j == len(idx) - 1)
                    for v, ta in tas.items():
                        ta.update(counts)
                        err[v].append(max(np.abs(ta.dth_real(l) - fc.dth[l]).max() for l in range(2)))
            fl = np.concatenate([fc.dth[0], fc.dth[1]])
            for v, ta in tas.items():
                it = np.concatenate([ta.dth_real(0), ta.dth_real(1)])
                rows.append({"eta": f"2^-{eta_sh}", "net": net, "state": v, "decisions": len(err[v]),
                             "dth_maxerr": float(np.max(err[v])), "dth_err_median": float(np.median(err[v])),
                             "final_absmean_float": float(np.abs(fl).mean()),
                             "final_absmean_int": float(np.abs(it).mean()),
                             "final_corr": float(np.corrcoef(fl, it)[0, 1]) if it.std() > 0 else 0.0,
                             "final_frac_zero_int": float(np.mean(it == 0)),
                             "final_frac_zero_float": float(np.mean(np.abs(fl) < 2 ** -9))})
    return rows


class _CaptureEProp:
    """Build an EPropSNNv2 whose _apply records dW instead of applying it."""

    @staticmethod
    def make(net, eta_layers=None):
        from nmc.controllers.snn_v2 import EPropSNNv2, snn_v2_path
        c = EPropSNNv2(snn_v2_path(net), eta=0.005, anchor=0.0, eta_layers=eta_layers)
        c.captured = {}

        def _apply(i, dW, c=c):
            c.captured[i] = dW.copy()
        c._apply = _apply
        return c


def rank1_float(c, delta):
    """Rank-1 e-prop update (float64) from the controller's recordings of the last decision."""
    T, rec = c.T, c._last["rec"]
    beta, rho, ba, bo = c.beta, c.rho, c.beta_a, c.beta_o
    y = c.logits(); p = np.exp(y - y.max()); p /= p.sum()
    oh = np.zeros(4); oh[c._last["action"]] = 1
    Lout = delta * (oh - p)
    Wo = c.W[2]; W1 = c.net.fc[1].weight.detach().double().numpy()
    L1 = Wo.T @ Lout
    x = rec["pre"][0][0][0].double().numpy()
    g = np.cumsum([beta ** k for k in range(T)])
    P = np.zeros(512); h = np.zeros(512); zb = np.zeros(512); eb = np.zeros(512)
    from nmc.controllers.snn_v2 import pseudo_derivative
    for t in range(T):
        psi1 = pseudo_derivative(rec["v"][1][t][0].double().numpy())
        psi0 = pseudo_derivative(rec["v"][0][t][0].double().numpy())
        L0 = W1.T @ (psi1 * L1)
        P += L0 * c.c[t] * psi0 * (g[t] - ba * h)
        h = psi0 * g[t] + (rho - psi0 * ba) * h
        zb = bo * zb + rec["pre"][2][t][0].double().numpy()
        eb += zb
    eb /= T
    return {0: c.eta_l[0] * np.outer(P, x), 2: c.eta_l[2] * np.outer(Lout, eb)}, Lout


def cos(a, b):
    a, b = a.ravel(), b.ravel()
    return float(a @ b / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-300))


def eprop_check(d, n_dec=60):
    rows = []
    rng = np.random.default_rng(0)
    for net in (0, 1, 2):
        sel = np.flatnonzero(d["net"] == net)
        pick = np.sort(rng.choice(sel, size=min(n_dec, len(sel)), replace=False))
        for variant, eta_layers in (("P1 eta", None), ("P3 t1 eta (chosen)", {"0": 0.07719, "-1": 0.002694}),
                                    ("matched eta", {"0": 18.4, "-1": 7.82e-4})):
            c = _CaptureEProp.make(net, eta_layers)
            engines = {}
            for name, preset, ecfg in (("int16", "int16", fx.EPropIntConfig()),
                                       ("int8", "int8", fx.EPropIntConfig()),
                                       ("int8_G24", "int8", fx.EPropIntConfig(guard_bits=24)),
                                       ("int8_SR", "int8", fx.EPropIntConfig(guard_bits=24, round_mode="stochastic")),
                                       ("int6", "int6", fx.EPropIntConfig()),
                                       ("int4", "int4", fx.EPropIntConfig())):
                m = fx.FxpSNNv2(fx.params_from_checkpoint(c.ckpt_path, fx.PRESETS[preset]))
                eta = (c.eta_l[0], c.eta_l[2])
                engines[name] = (m, fx.EPropInt(m, eta=eta, anchor=0.0, cfg=ecfg, seed=net))
            for i in pick:
                c._pending_reset = False              # encoder state: evaluate decisions standalone
                if c.enc is not None:
                    c.enc.reset()
                c.act(d["obs"][i])
                delta = 1.0
                c._update(delta)
                ref = c.captured
                r1, Lout = rank1_float(c, delta)
                row = {"net": net, "eta": variant, "idx": int(i),
                       "rank1_relerr_L0": float(np.linalg.norm(r1[0] - ref[0]) / max(np.linalg.norm(ref[0]), 1e-300)),
                       "rank1_relerr_L2": float(np.linalg.norm(r1[2] - ref[2]) / max(np.linalg.norm(ref[2]), 1e-300))}
                Lq = np.rint(Lout * (1 << 16)).astype(np.int64)
                for name, (m, eng) in engines.items():
                    enc = fx.SigmaDeltaInt(m.cfg.sd_frac_bits)
                    xq = m.make_input(fx.quantise_direct(d["obs"][i], m.cfg.x_bits),
                                      enc.step(fx.quantise_nearness(d["obs"][i], 0.01, m.cfg.sd_frac_bits)))
                    out = m.forward(xq, record=True)
                    eng.step(out, xq, Lq, apply=False)
                    dw = eng.dW_real()
                    row[f"{name}_cos_L0"] = cos(dw[0], ref[0])
                    row[f"{name}_cos_L2"] = cos(dw[2], ref[2])
                    row[f"{name}_relnorm_L0"] = float(np.linalg.norm(dw[0]) / max(np.linalg.norm(ref[0]), 1e-300))
                    row[f"{name}_relnorm_L2"] = float(np.linalg.norm(dw[2]) / max(np.linalg.norm(ref[2]), 1e-300))
                    G = eng.c.guard_bits
                    # fraction of weights changed by nearest rounding to the int<b> LSB (no shadow)
                    row[f"{name}_nearest_nz_L0"] = float(np.mean(fx.rsr(eng.last["dW0_sh"], G) != 0))
                    row[f"{name}_nearest_nz_L2"] = float(np.mean(fx.rsr(eng.last["dW2_sh"], G) != 0))
                    row[f"{name}_maxabs_lsb_L0"] = float(np.abs(eng.last["dW0_sh"]).max() / (1 << G))
                    row[f"{name}_maxabs_lsb_L2"] = float(np.abs(eng.last["dW2_sh"]).max() / (1 << G))
                    # resolution of the shadow register: fraction of synapses with a nonzero update
                    row[f"{name}_shadow_nz_L0"] = float(np.mean(eng.last["dW0_sh"] != 0))
                    row[f"{name}_shadow_nz_L2"] = float(np.mean(eng.last["dW2_sh"] != 0))
                    if name == "int8_SR":       # stochastic rounding: changed fraction + bias of the mean
                        d_sr = (eng.last["dW0_sh"] + (fx.hash_u32(np.arange(eng.last["dW0_sh"].size).reshape(
                            eng.last["dW0_sh"].shape), int(i), 5) & ((1 << G) - 1))) >> G
                        row["int8_SR_changed_L0"] = float(np.mean(d_sr != 0))
                        tot = eng.last["dW0_sh"].sum() / (1 << G)
                        row["int8_SR_sum_ratio_L0"] = float(d_sr.sum() / tot) if tot != 0 else np.nan
                rows.append(row)
    return rows


def main():
    import pandas as pd
    ap = argparse.ArgumentParser()
    ap.add_argument("--eps", type=int, default=5, help="episodes per screening seed and net")
    ap.add_argument("--skip-record", action="store_true")
    ap.add_argument("--only", default="", help="comma list of parts: sweep,ta,eprop")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    rec_path = OUT / "recorded_obs.npz"
    if args.skip_record and rec_path.exists():
        d = dict(np.load(rec_path))
    else:
        t0 = time.time()
        d = record(args.eps)
        np.savez_compressed(rec_path, **{k: (v.astype(np.float32) if k == "obs" and False else v) for k, v in d.items()})
        print(f"recorded {len(d['action'])} decisions in {time.time() - t0:.0f} s", flush=True)
    parts = set(args.only.split(",")) if args.only else {"sweep", "ta", "eprop"}
    n = len(d["action"])
    if "sweep" in parts:
        fcounts = {}
        for net in (0, 1, 2):
            for k, idx in enumerate(episodes(d, net)):
                for j, c in enumerate(float_counts(net, d, idx)):
                    fcounts.setdefault((net, k), []).append(c)
        rows, raw = [], {}
        for name, cfg in SWEEP:
            t0 = time.time()
            try:
                r = eval_config(d, cfg, with_spikes=True, fcounts=fcounts)
            except ValueError as e:          # e.g. the threshold does not fit the membrane width
                rows.append({"config": name, "w_bits": cfg.w_bits, "mem_bits": cfg.mem_bits,
                             "frac_bits": "/".join(map(str, cfg.frac_bits)), "invalid": str(e)})
                print(f"{name:24s} INVALID: {e}", flush=True)
                continue
            raw[name] = r
            dis = ~r["agree"]
            rows.append({"config": name, "w_bits": cfg.w_bits, "per_channel": cfg.per_channel,
                         "x_bits": cfg.x_bits, "frac_bits": "/".join(map(str, cfg.frac_bits)),
                         "mem_bits": cfg.mem_bits, "leak_bits": cfg.leak_bits, "adapt_frac_bits": cfg.adapt_frac_bits,
                         "sd_frac_bits": cfg.sd_frac_bits, "decisions": len(r["agree"]),
                         "action_agree": r["agree"].mean(),
                         "logit_abserr_median": float(np.median(r["abserr"])),
                         "logit_abserr_p95": float(np.percentile(r["abserr"], 95)),
                         "logit_abserr_max": float(r["abserr"].max()),
                         "logit_relerr_median": float(np.median(r["relerr"])),
                         "event_agree": float(r["ev_agree"].mean()),
                         "spike_count_agree": float(r["spk_agree"].mean()) if len(r["spk_agree"]) else np.nan,
                         "float_margin_median_at_disagreement": float(np.median(r["margin"][dis])) if dis.any() else np.nan,
                         "saturations": r["sat"], "max_mem_bits": int(np.ceil(np.log2(max(r["max_mem"]) + 1))) + 1,
                         "max_S_bits": int(np.ceil(np.log2(r["max_S"] + 1))) + 1})
            print(f"{name:24s} agree {r['agree'].mean():.4f}  logit err med {np.median(r['abserr']):.4f} "
                  f"({time.time() - t0:.0f} s)", flush=True)
        df = pd.DataFrame(rows)
        df.to_csv(OUT / "golden_sweep.csv", index=False)
        np.savez_compressed(OUT / "golden_raw.npz", **{     # per-decision data of the plotted configs only
            f"{k}|{f}": (v.astype(np.float32) if v.dtype.kind == "f" else v) for k, r in raw.items()
            if k in ("int16 (sanity)", "int8", "int6", "int4")
            for f, v in r.items() if f in ("abserr", "agree", "margin")})
    if "ta" in parts:
        ta = pd.DataFrame(threshadapt_check(d))
        ta_dp = pd.DataFrame(threshadapt_datapath_check(d))
        ta.to_csv(OUT / "thresh_adapt_check.csv", index=False)
        ta_dp.to_csv(OUT / "thresh_adapt_datapath_check.csv", index=False)
        print(ta.to_string()); print(ta_dp.to_string())
    if "eprop" in parts:
        ep = pd.DataFrame(eprop_check(d))
        ep.to_csv(OUT / "eprop_check.csv", index=False)
        print(ep.groupby("eta").median(numeric_only=True).T.to_string())
    (OUT / "golden_check_run.json").write_text(json.dumps(
        {"decisions": int(n), "episodes": int(len(np.unique(d["ep_id"]))), "seeds": SEEDS,
         "mujoco": str(d["mujoco"])}, indent=1))


if __name__ == "__main__":
    main()
