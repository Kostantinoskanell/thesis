"""F2 -- does the shadow-free SR write-back (Zynq-7020 choice) follow the shadow-register
write-back (UltraScale+ choice, F1 EPropInt round_mode="shadow", G = 16)?

Replays the exported frames + Lout of a vector set through two golden systems that differ only
in the e-prop write-back (each forward runs on its own learned weights; ThreshAdapt identical
rule) and compares the accumulated weight change dW = W_end - W_start of the input layer and
the readout: Pearson r, regression slope SR on shadow (1 = unbiased), and the fraction of
weights whose int8 value differs at the end. Exploratory datapath check, not a learning study.

Run: python scripts/f2_sr_vs_shadow.py [--sets cl,ol] -> archive/F2_plasticity_engine/sr_vs_shadow.csv
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np
import pandas as pd

from nmc.fpga import fixed_point as fx
import f1_export_vectors as f1
import f2_export_vectors as f2

OUT = ROOT / "archive" / "F2_plasticity_engine"


def run(name, limit):
    d = f2.TV / name
    meta = json.loads((d / "meta.txt").read_text())
    s = f2.SETS[meta["set"]]
    n = int(np.fromfile(d / "frames.bin", "<i4", count=1)[0])
    k = min(n, limit)
    frames = np.fromfile(d / "frames.bin", "<i4")[1:].reshape(n, f1.FRAME_WORDS).astype(np.int64)[:k]
    lout = np.fromfile(d / "lout.bin", "<i4").reshape(n, 4).astype(np.int64)[:k]
    # SR system (the F2 engine)
    p, m, eng = f2.make_engine(meta["net"], meta["preset"], s)
    # shadow system: same forward + TA, F1 shadow write-back (G = 16)
    from nmc.controllers.snn_v2 import snn_v2_path
    ck = snn_v2_path(meta["net"])
    ps = fx.params_from_checkpoint(ck, fx.PRESETS[meta["preset"]])
    ms = fx.FxpSNNv2(ps)
    rs, sg = fx.calib_of(ck)
    tas = fx.ThreshAdaptInt(ms, rs, sg, fx.ThreshAdaptConfig(eta_shift=s["ta_eta_shift"]))
    eps = fx.EPropInt(ms, eta=s["eta"], anchor=s["anchor"], cfg=fx.EPropIntConfig(guard_bits=16, round_mode="shadow"))
    W_start = {0: p.Wq[0].copy(), 2: p.Wq[2].copy()}
    encs = [fx.SigmaDeltaInt(p.cfg.sd_frac_bits, p.nmax) for _ in range(2)]
    agree = 0
    G = eps.c.guard_bits
    ideal = {0: np.zeros(p.Wq[0].shape), 2: np.zeros(p.Wq[2].shape)}    # sum of E[dW] of the SR system
    pvar = {0: np.zeros(p.Wq[0].shape), 2: np.zeros(p.Wq[2].shape)}     # predicted SR variance sum f(1-f)
    for i, fr in enumerate(frames):
        outs = []
        for (mm, enc) in ((m, encs[0]), (ms, encs[1])):
            if fr[0]:
                enc.reset()
            xq = mm.make_input(fr[1:42], enc.step(fr[42:]))
            outs.append((mm.forward(xq, record=True), xq))
        agree += outs[0][0]["action"] == outs[1][0]["action"]
        eng.learn(outs[0][0], outs[0][1], lout[i], ta=s["ta"], ep=s["ep"])
        if s["ep"]:
            for l in (0, 2):
                e = eng.ep.last_d[l] / 2.0 ** G
                ideal[l] += e
                f = e - np.floor(e)
                pvar[l] += f * (1 - f)
        if s["ta"]:
            tas.update(outs[1][0]["counts"])
        if s["ep"]:
            eps.step(outs[1][0], outs[1][1], lout[i], apply=True)
    rows = []
    for l in (0, 2):
        d_sr = (p.Wq[l] - W_start[l]).ravel().astype(float)
        d_sh = ((eps.W_sh[l] - eps.W0_sh[l]) / 2.0 ** G).ravel()          # exact (sub-LSB) shadow change
        d_sh_q = (ps.Wq[l] - W_start[l]).ravel().astype(float)              # int8 change of the shadow system
        r = np.corrcoef(d_sr, d_sh)[0, 1] if d_sr.std() > 0 and d_sh.std() > 0 else float("nan")
        slope = float(d_sr @ d_sh / (d_sh @ d_sh)) if (d_sh @ d_sh) > 0 else float("nan")
        idl = ideal[l].ravel()
        res = d_sr - idl
        r_i = np.corrcoef(d_sr, idl)[0, 1] if idl.std() > 0 and d_sr.std() > 0 else float("nan")
        rows.append({"set": name, "decisions": k, "layer": "W0" if l == 0 else "W2",
                     "r(SR realised, SR expected)": r_i,
                     "slope realised on expected": float(d_sr @ idl / (idl @ idl)) if (idl @ idl) > 0 else float("nan"),
                     "mean residual (LSB)": float(res.mean()),
                     "residual var / predicted SR var": float(res.var() / max(pvar[l].mean(), 1e-12)),
                     "sum|expected| (LSB)": float(np.abs(idl).sum()),
                     "r(SR, shadow exact)": r,
                     "slope SR on shadow": slope, "sum|dW| SR (LSB)": float(np.abs(d_sr).sum()),
                     "sum|dW| shadow exact (LSB)": float(np.abs(d_sh).sum()),
                     "frac int8 differ at end": float(np.mean(p.Wq[l].ravel() != ps.Wq[l].ravel())),
                     "frac changed SR": float(np.mean(d_sr != 0)), "frac changed shadow int8": float(np.mean(d_sh_q != 0)),
                     "action agreement SR vs shadow system": agree / k})
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", default="cl,ol")
    ap.add_argument("--limit", type=int, default=100000)
    a = ap.parse_args()
    rows = []
    for nm in a.sets.split(","):
        rows += run(nm, a.limit)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "sr_vs_shadow.csv", index=False)
    print(df.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
