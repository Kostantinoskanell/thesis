"""T1-S FPGA note (ESTIMATE only, nothing synthesised): the final T1-S spiking walkers (terrain_snn2.DirectSNN,
direct-current input) mapped onto F5's walker IP style. Differs from scripts/t1_fpga_note.py (PopSAN students):
DirectSNN has NO population encoder; its first layer(s) are dense int8 MACs computed once per 50 Hz step and held over
the T=2 ticks, the rest is event-driven like F5.

Model (assumptions stated in the output): int8 weights, 4 per 32-bit BRAM word, BRAM36 = 1024 words;
dense MACs at 4 per cycle (one 32-bit weight word per cycle, 4 DSPs, or 2 with int8 packing);
event layers = spikes x ceil(fan-out/4) cycles per tick, scaled by F5's measured overhead factor
(mean STEP 4,211 cycles vs its event model; see t1_fpga_note.py). Rates = final-eval means (t1s/energy_final.json).

  python scripts/t1s_fpga_note.py --energy archive/T1_terrain_walker/t1s/energy_final.json --out archive/T1_terrain_walker/t1s/fpga_note_t1s.md
"""
import argparse, json, math, os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from t1_fpga_note import F5, model, DEV  # noqa: E402

K_EV = F5["step_cycles_mean"] / model(F5["sizes"], F5["T"], F5["rates"])["cyc_event"]


def est(name, dense, pops, fan, rates, T=2):
    w_dense = sum(a * b for a, b in dense)
    w_ev = sum(p * f for p, f in zip(pops, fan))
    mems = [math.ceil(a * b / 4) for a, b in dense] + [math.ceil(p * f / 4) for p, f in zip(pops, fan)]
    b36 = sum(math.ceil(m / 1024) for m in mems)
    uram = sum(math.ceil(m / 8192) for m in mems)
    cyc_dense = sum(math.ceil(b / 4) * a for a, b in dense)
    cyc_ev = K_EV * T * sum(r * p * math.ceil(f / 4) for r, p, f in zip(rates, pops, fan))
    cyc_ev_bound = K_EV * T * sum(p * math.ceil(f / 4) for p, f in zip(pops, fan))
    return dict(name=name, weights=w_dense + w_ev, dense_w=w_dense, b36=b36, uram=uram, cyc_dense=cyc_dense,
                cyc_ev=cyc_ev, cyc_bound=cyc_dense + cyc_ev_bound, rates=rates)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--energy", default="archive/T1_terrain_walker/t1s/energy_final.json")
    ap.add_argument("--out", default="archive/T1_terrain_walker/t1s/fpga_note_t1s.md")
    a = ap.parse_args()
    E = json.load(open(a.energy))
    rs, rb = E["S_star"]["rates_mean"], E["blind_s1"]["rates_mean"]
    rows = [est("S_star (perceptive: scan 187->64 LIF enc, proprio 48->h1, 256-256-256, mem readout 12)",
                [(187, 64), (48, 256)], [64, 256, 256, 256], [256, 256, 256, 12], rs),
            est("blind_s1 (5-frame proprio 240 -> 256-256-256, mem readout 12)",
                [(240, 256)], [256, 256, 256], [256, 256, 12], rb)]
    L = ["# T1-S FPGA note: final spiking walkers on F5-style IP (ESTIMATE, not synthesised)", "",
         "Script: `scripts/t1s_fpga_note.py`. Reference: F5 measured walker t2c_sp = 34.5 BRAM36 (28 for weights), 2 DSP, "
         "mean STEP 4,211 cycles (42 us at 100 MHz).",
         f"Assumptions: int8 weights packed 4 per 32-bit word; dense input MACs at 4 per cycle, once per step; event layers "
         f"scaled by F5's measured overhead factor {K_EV:.2f}.", "",
         "| network | int8 weights | of which dense input | weight BRAM36 | or URAM | dense cycles | event cycles (mean rates) | total @100 MHz | dense bound @100 MHz |",
         "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        tot = r["cyc_dense"] + r["cyc_ev"]
        L.append(f"| {r['name']} | {r['weights']:,} | {r['dense_w']:,} | {r['b36']} | {r['uram']} | {r['cyc_dense']:,} | "
                 f"{r['cyc_ev']:,.0f} | {tot / 100:.0f} us | {r['cyc_bound'] / 100:.0f} us |")
    L += ["", "Fit (weights + F5's ~6.5 BRAM36 non-weight part):", ""]
    for r in rows:
        for d, c in DEV.items():
            t = r["b36"] + 6.5
            L.append(f"* {r['name'].split(' ')[0]} on {d}: {t:.1f} of {c['bram36']} BRAM36 ({100 * t / c['bram36']:.0f} %)")
    L += ["", "Reading:",
          "* The height scan costs 187 x 64 = 11,968 dense int8 weights (3 BRAM36) because the learned 64-neuron scan encoder",
          "  compresses it before the 256-wide hidden layers. The perceptive student therefore has FEWER input weights than",
          "  the blind one (whose 5-frame proprio stack is 240 x 256). The bulk of memory is the two 256x256 hidden layers.",
          "* Weights alone fit the Zynq-7020 but not next to the F5 navigator (F5 used 139/140 BRAM36 for the full stack);",
          "  on the KV260 they fit in URAM. The 256-wide hidden layers are ~4x F5's 128-wide ones; shrinking them is the main lever.",
          "* The dense input stage needs MAC DSPs (F5's walker had only the encoder DSP): 4 DSPs at 4 MACs/cycle, ~6k cycles.",
          "  Latency (~0.2-0.3 ms at mean rates, <1.5 ms dense bound) is far below the 20 ms control period.",
          "* Bit-exactness is NOT free: post-training int8 quantisation moved this SNN's actions ~6x more than the MLP's",
          "  (debug-log 2026-12-14_t1s-tgrl-smoke-lr.md, int8 follow-up), so an FPGA port needs QAT (`terrain_qat.py`) and a",
          "  closed-loop re-check of the quantised model on terrain before synthesis.", ""]
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    open(a.out, "w", encoding="utf-8").write("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    main()
