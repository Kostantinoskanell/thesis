"""F2 -- static latency / resource ESTIMATE of forward core + plasticity engine (NOT synthesis).

Three parts, all analytic (no Xilinx tools exist on this PC):
  1. Datapath widths MEASURED on the golden model (closed-loop + stress vectors): peak |value| of
     every plasticity signal -> bits needed vs the width assumed in plast_engine.h.
  2. Cycle model per decision from the HLS loop structure (II = 1, LANES-wide synapse loops,
     + a fixed pipeline fill per loop), driven by the measured spike counts of the closed-loop
     episodes (event-driven layer-1 work). Clock 100 MHz (Zynq-7020 -1) and 200 MHz (ZU3EG -1).
  3. BRAM36 (F1 aspect-ratio model, scripts/f1_memory_budget.py) and DSP48 counts per operation
     (ceil(a/25) x ceil(b/18) for DSP48E1, ceil(a/27) x ceil(b/18) for DSP48E2) vs Zynq-7020 and ZU3EG.
     LUT/FF: only the SR lane is synthesised (yosys synth_xilinx, scripts/f2_rtl_check.py); the rest
     is a coarse adder-bit count (+-2x).

Run (repo root): python scripts/f2_resource_estimate.py -> archive/F2_plasticity_engine/{widths,cycle_budget,
resource_estimate}.{csv,md}
"""
from __future__ import annotations

import json
import math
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
import f1_memory_budget as mb
import f2_export_vectors as f2

OUT = ROOT / "archive" / "F2_plasticity_engine"
TV = ROOT / "fpga" / "hls" / "tv_f2"
LANES, N_IN, N_H, N_OUT, T = 16, 105, 512, 4, 5
BOARDS = {"Zynq-7020": dict(bram=140, dsp=220, lut=53_200, ff=106_400, dsp_kind="E1", mhz=100),
          "ZU3EG": dict(bram=216, dsp=360, lut=70_560, ff=141_120, dsp_kind="E2", mhz=200)}


def bits(v) -> int:
    """signed bits needed for peak |v| (incl. sign)."""
    v = int(v)
    return int(math.ceil(math.log2(v + 1))) + 1 if v > 0 else 1


# ============================================================================ 1. widths
def measure_widths(sets=("cl", "ol"), limit=400):
    peaks = {}

    def upd(k, x):
        peaks[k] = max(peaks.get(k, 0), int(np.abs(np.asarray(x, np.int64)).max()))

    for name in sets:
        d = TV / name
        meta = json.loads((d / "meta.txt").read_text())
        s = f2.SETS[meta["set"]]
        n = int(np.fromfile(d / "frames.bin", "<i4", count=1)[0])
        frames = np.fromfile(d / "frames.bin", "<i4")[1:].reshape(n, f1.FRAME_WORDS).astype(np.int64)[:limit]
        lout = np.fromfile(d / "lout.bin", "<i4").reshape(n, 4).astype(np.int64)[:limit]
        p, m, eng = f2.make_engine(meta["net"], meta["preset"], s)
        ep = eng.ep
        Fs, G, Fp = ep.c.sig_frac_bits, ep.c.guard_bits, ep.Fp
        enc = fx.SigmaDeltaInt(p.cfg.sd_frac_bits, p.nmax)
        for k, fr in enumerate(frames):
            if fr[0]:
                enc.reset()
            xq = m.make_input(fr[1:42], enc.step(fr[42:]))
            r = m.forward(xq, record=True)
            rec = r["rec"]
            # mirror of EPropInt.signals with peak tracking (asserted equal below)
            L1 = fx.rsr((p.Wq[2].T @ lout[k]) * ep.S2m[0], ep.S2sh)
            upd("Lout", lout[k]); upd("L1", L1); upd("L1 acc (W2.Lout)", p.Wq[2].T @ lout[k])
            P = np.zeros(512, np.int64); h = np.zeros_like(P); zbar = np.zeros_like(P); ebar = np.zeros_like(P)
            for t in range(p.T):
                upd("v = M - THR (REC_V)", rec["v"][0][t]); upd("v = M - THR (REC_V)", rec["v"][1][t])
                q = fx.rsr(fx.rsr(ep.psi(1, rec["v"][1][t]) * L1, Fs) * ep.S1m, ep.S1sh - 16)
                acc = p.Wq[1].T @ q
                upd("q", q); upd("L0 acc (W1T.q)", acc)
                L0 = fx.rsr(acc, 16)
                psi0 = ep.psi(0, rec["v"][0][t])
                e = fx.rsr(psi0 * (ep.gq[t] - fx.rsr(ep.BAs * h, Fs)), Fs)
                P = P + fx.rsr(fx.rsr(L0 * ep.cq[t], Fs) * e, Fs)
                h = fx.rsr(psi0 * ep.gq[t], Fs) + fx.rsr((ep.RQs - fx.rsr(psi0 * ep.BAs, Fs)) * h, Fs)
                zbar = fx.rsr(ep.BQs * zbar, Fs) + (rec["z"][1][t].astype(np.int64) << np.int64(Fs))
                ebar = ebar + zbar
                upd("L0", L0); upd("e", e); upd("P", P); upd("h", h); upd("zbar", zbar); upd("ebar acc", ebar)
            post0 = fx.rsr(P * ep.K0m, Fs + ep.K0sh - G - Fp)
            upd("post0", post0)
            w = eng.learn(r, xq, lout[k], ta=s["ta"], ep=s["ep"])
            if s["ep"]:
                assert (eng.ep.last["P"] == P).all()
                upd("dW0_sh", eng.ep.last["dW0_sh"]); upd("dW2_sh", eng.ep.last["dW2_sh"])
                upd("ebar", eng.ep.last["ebar"])
            for l in range(2):
                upd("ThreshAdapt D (Fd 24)", eng.ta.D[l]); upd("ThreshAdapt rbar (Fr 16)", eng.ta.R[l])
                upd("DTH (membrane LSB)", m.dTH[l])
        upd("TH0", np.concatenate(p.TH0)); upd("KA", np.concatenate(p.KA)); upd("INV", np.concatenate(eng.ta.INV))
        upd("K0m", ep.K0m); upd("S1m", ep.S1m); upd("psi LUT", ep.LUT); upd("VQ", np.concatenate(ep.VQ))
    assumed = {"Lout": 32, "L1": 32, "q": 32, "L0 acc (W1T.q)": 48, "L0": 32, "P": 32, "h": 32, "e": 32,
               "zbar": 32, "ebar acc": 32, "ebar": 32, "post0": 32, "dW0_sh": 32, "dW2_sh": 32,
               "ThreshAdapt D (Fd 24)": 24, "ThreshAdapt rbar (Fr 16)": 20, "DTH (membrane LSB)": 32,
               "v = M - THR (REC_V)": 33, "TH0": 32, "KA": 32, "INV": 17, "K0m": 18, "S1m": 18, "psi LUT": 17,
               "VQ": 32, "L1 acc (W2.Lout)": 40}
    unsigned = {"INV", "K0m", "S1m", "psi LUT", "VQ", "TH0", "KA", "ThreshAdapt rbar (Fr 16)"}
    rows = []
    for k, v in peaks.items():
        b = bits(v) - 1 if k in unsigned else bits(v)
        rows.append({"signal": k, "signed": k not in unsigned, "peak_abs": v, "bits_needed": b,
                     "width_assumed": assumed.get(k, ""), "ok": (b <= assumed[k]) if k in assumed else ""})
    return pd.DataFrame(rows)


# ============================================================================ 2. cycles
FILL = 12          # pipeline fill / loop-exit overhead per pipelined loop (cycles; typical HLS depth)


def forward_cycles(N0, N1):
    """snn_core STEP: N0 / N1 = total layer-0 / layer-1 spikes over the T ticks."""
    c = {"stream in + sigma-delta": 28 + 32 + 2 * FILL,
         "layer-0 current W0.x (16 MAC lanes)": N_H * math.ceil(N_IN / LANES) + FILL,
         "neuron updates 2 x T x 512": 2 * T * (N_H + FILL),
         "layer-1 event-driven accumulation": N0 * (N_H // LANES) + T * (2 * N_H // LANES + 2 * FILL),
         "readout accumulation": N1 + T * FILL,
         "argmax + stream out": 4 + 31 + FILL}
    return c


def learn_cycles(lanes_bp=LANES, diagnostics=True):
    c = {"Lout in + spike counts (1024)": 4 + 2 * N_H + FILL,
         "ThreshAdapt (1024 neurons, DTH fused)": 2 * N_H + FILL,
         "L1 = s2 W2.Lout": N_H + FILL,
         "per tick: q (512)": T * (N_H + FILL),
         "per tick: L0 = W1T.q (512 x 512)": T * N_H * (math.ceil(N_H / lanes_bp) + 2),
         "W0 SR write-back (512 x 105)": N_H * math.ceil(N_IN / LANES) + FILL,
         "readout SR write-back (4 x 512)": N_OUT * (N_H // LANES) + FILL}
    if diagnostics:
        c["checksums (diagnostic only)"] = N_H * math.ceil(N_IN / LANES) + N_OUT * N_H // LANES + 2 * N_H + 7
    return c


# ============================================================================ 3. memory / DSP
def memory_items(variant: str):
    """(group, item, words, width, lanes). variant: 'sr' (7020) or 'shadow' (G = 16 shadow registers)."""
    W0, W1, W2 = N_IN * N_H, N_H * N_H, N_H * N_OUT
    it = [("forward", "W0 int8", W0, 8, LANES), ("forward", "W1T int8", W1, 8, LANES),
          ("forward", "W2T int8", W2, 8, 1),
          ("forward", "TH0, KA (2x512 x 32)", 4 * N_H, 32, 1),
          ("forward", "membranes M, adaptation A (2x512 x 32/16)", 2 * N_H, 48, 1),
          ("forward", "spike list + currents I0, I1 (512 x 24, 2x512 x 32)", 3 * N_H, 32, 1),
          ("forward", "sigma-delta state (2x32 x 18)", 64, 18, 1),
          ("shared rec.", "REC_V (2 x T_MAX 8 x 512 x 33)", 2 * 8 * N_H, 33, 1),
          ("shared rec.", "REC_Z1 (8 x 512 x 1) + REC_X (105 x 8)", 8 * N_H + N_IN, 1, 1),
          ("engine", "ThreshAdapt R, D, RSTAR, INV, DTH (5 x 1024 x <=24)", 5 * 2 * N_H, 24, 1),
          ("engine", "psi LUT (1024 x 17) + VQ (1024 x 32)", 2 * 1024, 32, 1),
          ("engine", "S1M, K0M (2 x 512 x 18)", 2 * N_H, 18, 1),
          ("engine", "traces L1, P, h, zbar, ebar, q (6 x 512 x 32)", 6 * N_H, 32, 1),
          ("engine", "anchor copy W0_anc int8", W0, 8, LANES),
          ("engine", "anchor copy W2_anc int8", W2, 8, 1)]
    if variant == "shadow":
        it += [("engine", "shadow W0 (int8 + 16 guard = 24 bit)", W0, 24, LANES),
               ("engine", "shadow W2 (24 bit)", W2, 24, 1)]
    return it


# (unit, operation, a_bits, b_bits, copies)  -- multipliers only; adders / shifts are LUT logic.
# Widths from the measured table (part 1) rounded up; copies = parallel instances.
MULTS = [
    ("forward", "I0 MAC W0 x xq (int8 x uint8)", 8, 9, LANES),
    ("forward", "leak BQ x M (17 x 32)", 32, 17, 1),
    ("forward", "adaptation RQ x A (17 x 16)", 16, 17, 1),
    ("forward", "KA x A (18 x 16)", 18, 16, 1),
    ("forward", "readout leak BQ x O (17 x 32), 4 outputs", 32, 17, 1),
    ("engine TA", "(r - r*) x INV (22 x 17)", 22, 17, 1),
    ("engine TA", "D x TH0 (24 x 18)", 24, 18, 1),
    ("engine e-prop", "W2 x Lout (8 x 32), 4 terms", 32, 8, 4),
    ("engine e-prop", "acc x S2m (34 x 18)", 34, 18, 1),
    ("engine e-prop", "psi x L1 (17 x 24)", 24, 17, 1),
    ("engine e-prop", "x S1m (24 x 18)", 24, 18, 1),
    ("engine e-prop", "L0 MAC W1T x q (8 x q bits)", "q", 8, LANES),
    ("engine e-prop", "L0 x CQ, x e (2 products, 24 x 17)", 24, 17, 2),
    ("engine e-prop", "psi0 x (g - beta_a h), psi0 x g, (rho - psi0 beta_a) x h, psi0 x BAs", 24, 17, 4),
    ("engine e-prop", "BQs x zbar (17 x 24)", 24, 17, 1),
    ("engine e-prop", "P x K0m (post0) / Lout x K2m (post2) (32 x 18)", 32, 18, 1),
    ("engine e-prop", "ebar x invT (24 x 17)", 24, 17, 1),
    ("engine SR lanes", "post x pre (post0 x xq, post2 x ebar) (32 x 24)", 32, 24, LANES),
    ("engine SR lanes", "anchor (A<<G - t) x ANC (34 x 18)", 34, 18, LANES),
]


def dsp_tiles(a, b, kind):
    aw = 27 if kind == "E2" else 25
    return min(math.ceil(a / aw) * math.ceil(b / 18), math.ceil(b / aw) * math.ceil(a / 18))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    md = ["# F2 -- static latency / resource ESTIMATE (analytic; NOT synthesis)\n",
          "Generated by `scripts/f2_resource_estimate.py`. Every number below is a model of the HLS loop "
          "structure and the memories, not a Vitis/Vivado report. See README section 5 for caveats.\n"]
    # ---- 1. widths
    wd = measure_widths()
    wd.to_csv(OUT / "widths.csv", index=False)
    qbits = int(wd.loc[wd.signal == "q", "bits_needed"].iloc[0])
    md += ["## 1. Datapath widths measured on the golden model (cl + ol vector sets, first 400 decisions each)\n",
           "| signal | signed | peak abs | bits needed | width assumed (plast_engine.h / snn_core.h) | ok |",
           "|---|---|---|---|---|---|"]
    md += [f"| {r.signal} | {'s' if r.signed else 'u'} | {r.peak_abs:,} | {r.bits_needed} | {r.width_assumed} | {r.ok} |"
           for r in wd.itertuples()]
    # ---- 2. cycles
    tr = np.load(TV / "cl" / "trace.npz")
    spk = tr["spikes"]
    tot_fw = np.array([sum(forward_cycles(a, b).values()) for a, b in spk])
    lc = learn_cycles()
    lc64 = learn_cycles(lanes_bp=64)
    tot_learn, tot_learn_nd, tot_learn64 = sum(lc.values()), sum(learn_cycles(diagnostics=False).values()), sum(lc64.values())
    med = np.median(spk, 0)
    fw_med = forward_cycles(*med)
    rows = [{"phase": "forward (STEP)", "item": k, "cycles": v} for k, v in fw_med.items()]
    rows += [{"phase": "plasticity (PE_LEARN)", "item": k, "cycles": v} for k, v in lc.items()]
    pd.DataFrame(rows).to_csv(OUT / "cycle_budget.csv", index=False)
    md += ["\n## 2. Cycles per decision (II = 1 everywhere, 16 lanes, loop fill 12 cycles)\n",
           f"Spike counts from the closed-loop vector set `cl` ({len(spk)} decisions): layer-0 total over T median "
           f"{med[0]:.0f} (p95 {np.percentile(spk[:, 0], 95):.0f}, max {spk[:, 0].max()}), layer-1 median {med[1]:.0f}.\n",
           "| phase | item | cycles (median decision) |", "|---|---|---|"]
    md += [f"| {r['phase']} | {r['item']} | {r['cycles']:,.0f} |" for r in rows]
    per = 40e-3
    md += ["\n| total per decision | cycles | @100 MHz | @200 MHz | share of the 40 ms period @100 MHz |",
           "|---|---|---|---|---|"]
    for name, c in [("forward, median", np.median(tot_fw)), ("forward, max", tot_fw.max()),
                    ("PE_LEARN (TA + e-prop), 16-lane backprop", tot_learn),
                    ("PE_LEARN without diagnostic checksums", tot_learn_nd),
                    ("PE_LEARN, 64-lane W1T.q backprop", tot_learn64),
                    ("PE_LEARN, ThreshAdapt only", lc["Lout in + spike counts (1024)"] + lc["ThreshAdapt (1024 neurons, DTH fused)"]),
                    ("forward max + PE_LEARN (16 lanes)", tot_fw.max() + tot_learn)]:
        md.append(f"| {name} | {c:,.0f} | {c / 100e6 * 1e3:.3f} ms | {c / 200e6 * 1e3:.3f} ms | {100 * c / 100e6 / per:.2f} % |")
    # ---- 3. memory
    md += ["\n## 3. On-chip memory (BRAM36, F1 aspect-ratio model; per-neuron arrays conservatively in BRAM)\n",
           "| item | words | width | lanes | BRAM36 (SR variant) |", "|---|---|---|---|---|"]
    mem_tot = {}
    for variant in ("sr", "shadow"):
        tot = 0
        for g, name, n, w, lanes in memory_items(variant):
            b = mb.banked(n, w, lanes)
            tot += b
            if variant == "sr":
                md.append(f"| {g}: {name} | {n:,} | {w} | {lanes} | {b} |")
        mem_tot[variant] = tot
    for variant in ("sr", "shadow"):
        md.append(f"| **total, {variant} write-back** | | | | **{mem_tot[variant]}** |")
    # ---- DSP
    md += ["\n## 4. DSP48 count (multipliers; one instance per sequential unit, LANES copies for the synapse lanes)\n",
           "| unit | operation | a x b bits | copies | DSP48E1 (7020) | DSP48E2 (ZU3EG) |", "|---|---|---|---|---|---|"]
    dsp = {"E1": 0, "E2": 0}
    dsp_rows = []
    for unit, op, a, b, k in MULTS:
        a = qbits if a == "q" else a
        e1, e2 = dsp_tiles(a, b, "E1") * k, dsp_tiles(a, b, "E2") * k
        dsp["E1"] += e1
        dsp["E2"] += e2
        dsp_rows.append({"unit": unit, "op": op, "a": a, "b": b, "copies": k, "dsp48e1": e1, "dsp48e2": e2})
        md.append(f"| {unit} | {op} | {a} x {b} | {k} | {e1} | {e2} |")
    md.append(f"| **total** | | | | **{dsp['E1']}** | **{dsp['E2']}** |")
    pd.DataFrame(dsp_rows).to_csv(OUT / "dsp_estimate.csv", index=False)
    # ---- LUT (coarse) from the synthesised SR lane
    stat = OUT / "rtl" / "yosys_sr_lane_xc7_stat.txt"
    lane_lut = lane_ff = None
    if stat.exists():
        t = stat.read_text()
        luts = [int(l.split()[0]) for l in t.splitlines() if l.strip().split()[-1:] and l.strip().split()[-1].startswith("LUT")
                and l.strip().split()[0].isdigit()]
        ffs = [int(l.split()[0]) for l in t.splitlines() if l.strip().endswith("FDRE") and l.strip().split()[0].isdigit()]
        lane_lut, lane_ff = sum(luts), sum(ffs)
    md += ["\n## 5. Fit summary vs boards (estimate)\n",
           "| board | clock | BRAM36 SR / shadow | DSP | decision latency fwd max + learn | LUT (SR lanes only, yosys) |",
           "|---|---|---|---|---|---|"]
    summ = []
    for bname, bd in BOARDS.items():
        d = dsp[bd["dsp_kind"]]
        lat = (tot_fw.max() + tot_learn) / (bd["mhz"] * 1e6) * 1e3
        lanes_lut = f"{LANES * lane_lut:,} ({100 * LANES * lane_lut / bd['lut']:.0f} %)" if lane_lut else "n/a"
        md.append(f"| {bname} | {bd['mhz']} MHz | {mem_tot['sr']} ({100 * mem_tot['sr'] / bd['bram']:.0f} %) / "
                  f"{mem_tot['shadow']} ({100 * mem_tot['shadow'] / bd['bram']:.0f} %) of {bd['bram']} | {d} "
                  f"({100 * d / bd['dsp']:.0f} %) of {bd['dsp']} | {lat:.2f} ms | {lanes_lut} |")
        summ.append({"board": bname, "mhz": bd["mhz"], "bram_sr": mem_tot["sr"], "bram_shadow": mem_tot["shadow"],
                     "bram_avail": bd["bram"], "dsp": d, "dsp_avail": bd["dsp"], "latency_ms": lat,
                     "sr_lane_lut_x16": LANES * lane_lut if lane_lut else None, "lut_avail": bd["lut"]})
    pd.DataFrame(summ).to_csv(OUT / "resource_estimate.csv", index=False)
    if lane_lut:
        md.append(f"\nOne SR lane (yosys 0.71 `synth_xilinx -family xc7`, anchor coefficient as a run-time input): "
                  f"{lane_lut} LUT, {lane_ff} FF, 2 DSP48E1; x16 lanes = {LANES * lane_lut:,} LUT.")
    (OUT / "resource_estimate.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    json.dump({"forward_cycles_median": float(np.median(tot_fw)), "forward_cycles_max": int(tot_fw.max()),
               "learn_cycles": int(tot_learn), "learn_cycles_no_diag": int(tot_learn_nd),
               "learn_cycles_64lane": int(tot_learn64), "bram": mem_tot, "dsp": dsp,
               "sr_lane_lut": lane_lut, "sr_lane_ff": lane_ff},
              open(OUT / "resource_estimate.json", "w"), indent=1)
    print("\n".join(md))


if __name__ == "__main__":
    main()
