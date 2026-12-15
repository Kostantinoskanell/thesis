"""T1 FPGA note (estimate only, nothing synthesised): what the 187-ray height scan does to F5's walker IP.

Scales F5's measured walker IP (archive/F5_walker_fpga: t2c_sp = PopSAN 48x10 -> 128-128-128 -> 120, int8 weights,
32-bit BRAM words holding 4 weights, event-driven synaptic layers, one DSP for the encoder |d|*K) to the T1 spiking
students, using their real layer sizes and their measured closed-loop spike rates (t1_eval --rates-json).

Memory  : int8 weights / 4 per 32-bit word; BRAM36 = 1024 x 32-bit words; URAM = 4096 x 72 bit = 8192 words.
Cycles  : per step = T * (n_enc encoder evaluations (1/cycle, the F5 DSP pipeline)
                          + sum_l spikes_l * ceil(n_{l+1} / 4) (one weight row per presynaptic spike, 4 weights/cycle)).
          F5 measured: mean STEP 4,211 cycles; dense bound 123,478 cycles. Estimates are ratios against the same model
          evaluated for t2c_sp at its L9 rates (enc 1.7 %, hidden 3.2 %), so they inherit F5's overheads.
Usage   : python scripts/t1_fpga_note.py --rates assets/t1_terrain/gate/gate_rates.json --keys "gateA|p_snn,gateA|b_snn"
"""
import argparse, json, math, os

F5 = dict(name="F5 walker t2c_sp (flat, measured)", sizes=[480, 128, 128, 128, 120], T=2,
          rates=[0.017, 0.032, 0.032, 0.032, None], bram36=34.5, weight_bram36=28, dsp=2, lut=4965,
          step_cycles_mean=4211, step_cycles_dense=123478)
BRAM36_WORDS, URAM_WORDS = 1024, 8192
DEV = {"xc7z020 (Zynq-7020)": dict(bram36=140, uram=0), "XCK26 (KV260)": dict(bram36=144, uram=64)}


def model(sizes, T, rates):
    w = sum(sizes[i] * sizes[i + 1] for i in range(len(sizes) - 1))
    mems = [math.ceil(sizes[i] * sizes[i + 1] / 4) for i in range(len(sizes) - 1)]
    b36 = sum(math.ceil(m / BRAM36_WORDS) for m in mems)
    uram = sum(math.ceil(m / URAM_WORDS) for m in mems)
    ev = T * (sizes[0] + sum(rates[i] * sizes[i] * math.ceil(sizes[i + 1] / 4) for i in range(len(sizes) - 1)))
    dense = T * (sizes[0] + sum(sizes[i] * math.ceil(sizes[i + 1] / 4) for i in range(len(sizes) - 1)))
    return dict(weights=w, words=sum(mems), weight_bram36=b36, weight_uram=uram, cyc_event=ev, cyc_dense=dense,
                enc_evals=T * sizes[0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rates", default="assets/t1_terrain/gate/gate_rates.json")
    ap.add_argument("--keys", default="gateA|p_snn,gateA|b_snn")
    ap.add_argument("--out", default="archive/T1_terrain_walker/results/fpga_note.md")
    a = ap.parse_args()
    R = json.load(open(a.rates))
    ref = model(F5["sizes"], F5["T"], F5["rates"])
    k_ev = F5["step_cycles_mean"] / ref["cyc_event"]
    k_dn = F5["step_cycles_dense"] / ref["cyc_dense"]
    rows = [(F5["name"], F5["sizes"], F5["rates"], ref)]
    for key in [k for k in a.keys.split(",") if k]:
        r = R[key]
        rows.append((key, r["layer_sizes"], r["rates"], model(r["layer_sizes"], 2, r["rates"])))
    L = ["# T1 FPGA note: the height scan on F5's walker IP (ESTIMATE, not synthesised)", "",
         "Method: `scripts/t1_fpga_note.py`, which scales F5's measured walker IP (`archive/F5_walker_fpga`) by weight memory and",
         "an event-driven cycle model, using the T1 students' real layer sizes and measured closed-loop spike rates.",
         f"Cycle model calibrated on F5: measured mean STEP / model = {k_ev:.2f}; dense bound / model = {k_dn:.2f}.", "",
         "| network | layer sizes | spike rates (enc, h1, h2, h3) | int8 weights | weight BRAM36 | or URAM | encoder evals / step "
         "| est. STEP cycles (mean) | est. dense bound | at 100 MHz |", "|---|---|---|---|---|---|---|---|---|---|"]
    for name, sz, rt, m in rows:
        ev, dn = m["cyc_event"] * k_ev, m["cyc_dense"] * k_dn
        rs = ", ".join(f"{x:.3f}" for x in rt[:4])
        L.append(f"| {name} | {'-'.join(map(str, sz))} | {rs} | {m['weights']:,} | {m['weight_bram36']} | {m['weight_uram']} "
                 f"| {m['enc_evals']:,} | {ev:,.0f} | {dn:,.0f} | {ev / 1e5:.2f} ms (dense {dn / 1e5:.1f} ms) |")
    L += ["", "Fit (weights only; F5's non-weight part of the walker is ≈ 6.5 BRAM36, 2 DSP):", ""]
    for name, sz, rt, m in rows[1:]:
        for d, c in DEV.items():
            tot = m["weight_bram36"] + 6.5
            L.append(f"* {name} on {d}: {tot:.1f} BRAM36 of {c['bram36']} ({100 * tot / c['bram36']:.0f} %)"
                     + (f"; with `-DWALKER_URAM`: {m['weight_uram']} of {c['uram']} URAM + 6.5 BRAM36" if c["uram"] else ""))
    scan_share = None
    if len(rows) > 1:
        sz = rows[1][1]; pop = sz[0] // 235 if sz[0] % 235 == 0 else None
        if pop:
            scan_share = 187 * pop * sz[1] / rows[1][3]["weights"]
    L += ["", "Reading:",
          "* The scan adds 187 inputs, i.e. 1,870 encoder neurons at 10 fields each. With the encoder fully connected to h1, the scan's",
          f"  rows are {'%.0f %%' % (100 * scan_share) if scan_share else 'most'} of all weights in the perceptive student. Weight memory, not DSP or logic, is what grows.",
          "  The encoder DSP stays at one; it just runs ≈ 5× as many |d|·K evaluations per tick.",
          "* Latency stays far below the 20 ms control period even at the dense bound, so a single event-driven core is still enough.",
          "* Check the fit lines above: if a student needs more than 140 BRAM36, the Zynq-7020 cannot hold its weights even on its own,",
          "  never mind next to the navigator (F5 §6 already used 139/140 BRAM36).",
          "  On the KV260 the weights fit in URAM. Cheaper alternatives, not evaluated: a small conv / pooling front-end on the",
          "  scan (e.g. 187 → 32 features), fewer fields per scan ray, or a sparse / local h1 connection.",
          "* Energy is not estimated here; see `results/energy*.md` for the repo's 45 nm accounting. Nothing here was synthesised.", ""]
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    open(a.out, "w", encoding="utf-8").write("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    main()
