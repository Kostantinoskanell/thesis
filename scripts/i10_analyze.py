"""I10 analysis: ratios, decision rules (PLAN.md), analytic E1-v2 comparison, tables and figures.

  python scripts/i10_analyze.py            -> archive/I10_activity_power/results/summary.json, tables.md, figures/*
Reads results/flow_<D>.json (scripts/i10_flow.py), results/vectors_*.json (scripts/i10_vectors.py).
"""
from __future__ import annotations

import dataclasses
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import numpy as np  # noqa: E402

A = os.path.join(ROOT, "archive", "I10_activity_power")
RES = os.path.join(A, "results")
FIG = os.path.join(A, "figures")
DES = ["D1", "D2", "D2b", "D3"]
FAULT = ["D2_flat", "D2_ice", "D2_weakRL"]       # PLAN_A1, descriptive only
LABEL = {"D1": "D1 S_star clock-driven", "D2": "D2 S_star event-driven (gated)", "D2b": "D2b S_star predicated",
         "D3": "D3 dense int8 twin", "D2_flat": "D2 on flat healthy", "D2_ice": "D2 on ice (mu 0.15)",
         "D2_weakRL": "D2 on weak RL leg (x0.6)"}
COMP = [("Clocks", "clocks"), ("Signals", "signals"), ("Slice Logic", "logic"), ("Block RAM", "BRAM"), ("DSPs", "DSP")]


def analytic(rates):
    from la_energy import SC_REGS
    from nmc.eval.energy_v2 import mlp_energy
    from t1s_energy import direct_snn_nj
    nocomp = dataclasses.replace(SC_REGS, memory=False)
    fc = [(187, 64), (112, 256), (256, 256), (256, 256), (256, 12)]
    s = direct_snn_nj("p_dsnn+scan64+nc", rates, SC_REGS)
    return dict(sstar_nj=s["e_nj"], sstar_compute_nj=direct_snn_nj("p_dsnn+scan64+nc", rates, nocomp)["e_nj"],
                sstar_rate1_nj=direct_snn_nj("p_dsnn+scan64+nc", [1.0] * 4, SC_REGS)["e_nj"],
                dense_nj=mlp_energy(fc, SC_REGS, layernorm_dims=()).total_nj,
                dense_compute_nj=mlp_energy(fc, nocomp, layernorm_dims=()).total_nj,
                sstar_macs=s["macs"], sstar_synops=s["synops"], dense_macs=sum(i * o for i, o in fc))


def verdict(r_gated, r_clk):
    if r_gated is None:
        return "n/a"
    if r_gated >= 2.0:
        return "SURVIVES (R_gated >= 2.0)"
    if r_gated < 1.3 and (r_clk is None or r_clk < 1.3):
        return "ASIC-ANALYTIC ONLY (R_gated and R_clk < 1.3)"
    return "PARTIALLY SURVIVES"


def main():
    os.makedirs(FIG, exist_ok=True)
    F = {d: json.load(open(f"{RES}/flow_{d}.json")) for d in DES + FAULT if os.path.exists(f"{RES}/flow_{d}.json")}
    vs = json.load(open(f"{RES}/vectors_sstar.json"))
    an = analytic(vs["rates_window"])
    E = {d: F[d].get("E_step_uJ") for d in F}
    def ratio(a, b):
        return E[a] / E[b] if E.get(a) and E.get(b) else None
    R_gated, R_clk = ratio("D3", "D2"), ratio("D3", "D1")
    A_ratio = an["dense_nj"] / an["sstar_nj"]
    summ = dict(analytic=an, analytic_ratio=A_ratio, rates_window=vs["rates_window"], E_step_uJ=E,
                R_gated=R_gated, R_clk=R_clk, R_D1_over_D2=ratio("D1", "D2"), R_D3_over_D2b=ratio("D3", "D2b"),
                verdict=verdict(R_gated, R_clk))
    if R_gated:
        q = R_gated / A_ratio
        summ["R_gated_over_analytic"] = q
        summ["agreement"] = "agrees" if 0.67 <= q <= 1.5 else ("FPGA ratio lower" if q < 0.67 else "FPGA ratio higher")
    # period energy (50 Hz), with and without clock gating between steps
    per = {}
    for d in F:
        if "power_win" in F[d] and F[d]["sim"].get("ok"):
            P, L = F[d]["power_win"]["Dynamic (W)"], F[d]["sim"]["mean_latency"] * 1e-8
            Pi = F[d].get("power_idle", {}).get("Dynamic (W)")
            per[d] = dict(active_uJ=P * L * 1e6, idle_W=Pi, period_nogate_uJ=(P * L + Pi * (0.02 - L)) * 1e6 if Pi else None)
    summ["period_20ms"] = per
    json.dump(summ, open(f"{RES}/summary.json", "w"), indent=1)

    # ---------------------------------------------------------------- tables
    mw = lambda x: "" if x is None else f"{1e3 * x:.1f}"
    L = ["Post-route (xc7z020clg400-1, OOC, 10 ns) resources, timing, netlist-simulation latency, power and energy.",
         "Power = Vivado report_power dynamic PL power with switching activity from the post-route netlist simulation (SAIF).",
         "", "| design | LUT | FF | BRAM tiles | DSP | WNS (ns) | mean latency (cycles) | min / max | "
         "P_dyn SAIF (mW) | P_dyn vectorless (mW) | P_dyn idle SAIF (mW) | E_step (uJ) | bit-exact (64-frame window) |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for d in DES + FAULT:
        if d not in F:
            continue
        f = F[d]
        u, s = f["util"], f["sim"]
        pw = f.get("power_win", {}).get("Dynamic (W)")
        pv = f["power_vectorless"].get("Dynamic (W)")
        pi = f.get("power_idle", {}).get("Dynamic (W)")
        L.append(f"| {LABEL[d]} | {u.get('Slice LUTs', 0):.0f} | {u.get('Slice Registers', 0):.0f} | "
                 f"{u.get('Block RAM Tile', 0):g} | {u.get('DSPs', 0):.0f} | {f['timing']['wns_ns']} | "
                 f"{s.get('mean_latency', float('nan')):.0f} | {s.get('min_latency')} / {s.get('max_latency')} | "
                 f"{mw(pw)} | {mw(pv)} | {mw(pi)} | {f.get('E_step_uJ', float('nan')):.2f} | "
                 f"{'yes, 0 words differ' if s.get('ok') else 'NO'} |")
    L += ["", "Power breakdown, SAIF window (mW):", "",
          "| design | " + " | ".join(n for _, n in COMP) + " | dynamic | static | confidence | nets matched |",
          "|---|" + "---|" * (len(COMP) + 4)]
    for d in DES + FAULT:
        if d in F and "power_win" in F[d]:
            p = F[d]["power_win"]
            L.append(f"| {LABEL[d]} | " + " | ".join(mw(p["components"].get(k)) for k, _ in COMP) +
                     f" | {mw(p['Dynamic (W)'])} | {mw(p['components'].get('Static Power'))} | {p.get('confidence')} | "
                     f"{p.get('Design Nets Matched', '')} |")
    L += ["", "Energy per control step, FPGA (SAIF) vs 45 nm analytic (E1-v2 SC_REGS, window spike rates):", "",
          "| quantity | FPGA | analytic 45 nm |", "|---|---|---|"]
    for d in DES:
        if E.get(d):
            ref = {"D3": an["dense_nj"], "D1": an["sstar_rate1_nj"], "D2": an["sstar_nj"], "D2b": an["sstar_rate1_nj"]}[d]
            L.append(f"| {LABEL[d]} | {E[d]:.2f} uJ | {ref:.0f} nJ |")
    def fr(x):
        return "n/a (pending)" if x is None else f"{x:.2f}x"
    L += [f"| R_gated = E(D3)/E(D2) | {fr(R_gated)} | {A_ratio:.2f}x (dense / S_star) |",
          f"| R_clk = E(D3)/E(D1) | {fr(R_clk)} | {an['dense_nj'] / an['sstar_rate1_nj']:.2f}x (dense / S_star at rate 1) |",
          f"| E(D1)/E(D2) (gain from event-driven skip) | {fr(ratio('D1', 'D2'))} | "
          f"{an['sstar_rate1_nj'] / an['sstar_nj']:.2f}x |",
          "", f"Verdict (PLAN rules): {summ['verdict']}" + (f"; R_gated / analytic = {summ['R_gated_over_analytic']:.2f} "
                                                           f"-> {summ['agreement']}" if R_gated else "")]
    open(f"{RES}/tables.md", "w").write("\n".join(L) + "\n")
    print("\n".join(L))
    print(json.dumps({k: v for k, v in summ.items() if k != "analytic"}, indent=1))
    figures(F, summ, an)


def figures(F, summ, an):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cols = ["#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B3"]
    ds = [d for d in DES if d in F and "power_win" in F[d]]
    if not ds:
        return
    # 1. power breakdown per design (SAIF window), plus vectorless total as a marker
    fig, ax = plt.subplots(figsize=(8, 4.5))
    x = np.arange(len(ds))
    bottom = np.zeros(len(ds))
    for (k, n), c in zip(COMP, cols):
        v = np.array([F[d]["power_win"]["components"].get(k, 0.0) or 0.0 for d in ds]) * 1e3
        ax.bar(x, v, 0.55, bottom=bottom, label=n, color=c)
        bottom += v
    vl = [F[d]["power_vectorless"]["Dynamic (W)"] * 1e3 for d in ds]
    ax.scatter(x, vl, marker="_", s=900, color="k", zorder=5, label="vectorless total (default activity)")
    ax.set_xticks(x, [LABEL[d].replace(" S_star", "\nS_star").replace(" dense", "\ndense") for d in ds], fontsize=8)
    ax.set_ylabel("PL dynamic power (mW)")
    ax.set_title("Activity-annotated (post-route SAIF) dynamic power, xc7z020 @ 100 MHz")
    ax.set_ylim(0, 230)
    ax.legend(fontsize=8, ncol=3, loc="upper center")
    fig.tight_layout()
    fig.savefig(f"{FIG}/power_breakdown.png", dpi=150)
    plt.close(fig)
    # 2. energy per step: FPGA vs analytic, both normalised to the dense twin
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.4))
    E = summ["E_step_uJ"]
    names = [d for d in ["D3", "D1", "D2b", "D2"] if E.get(d)]
    axs[0].bar(range(len(names)), [E[d] for d in names], color=[{"D3": cols[3], "D1": cols[0], "D2b": cols[4], "D2": cols[2]}[d] for d in names])
    for i, d in enumerate(names):
        axs[0].text(i, E[d], f"{E[d]:.1f}", ha="center", va="bottom", fontsize=8)
    axs[0].set_xticks(range(len(names)), [LABEL[d].split(" ", 1)[1].replace(" S_star", "\nS_star").replace(" (", "\n(")
                                          for d in names], fontsize=7)
    axs[0].set_ylabel("energy per control step (uJ)\n= P_dyn(SAIF) x latency")
    axs[0].set_title("FPGA (7020, 100 MHz, activity-annotated)", fontsize=9)
    rel_f = [E["D3"] / E[d] for d in names] if E.get("D3") else []
    rel_a = {"D3": 1.0, "D1": an["dense_nj"] / an["sstar_rate1_nj"], "D2": an["dense_nj"] / an["sstar_nj"],
             "D2b": an["dense_nj"] / an["sstar_rate1_nj"]}
    w = 0.38
    xx = np.arange(len(names))
    axs[1].bar(xx - w / 2, rel_f, w, label="FPGA (SAIF)", color=cols[0])
    axs[1].bar(xx + w / 2, [rel_a[d] for d in names], w, label="45 nm analytic (E1-v2)", color=cols[1])
    for i in range(len(names)):
        axs[1].text(xx[i] - w / 2, rel_f[i], f"{rel_f[i]:.2f}x", ha="center", va="bottom", fontsize=7)
        axs[1].text(xx[i] + w / 2, rel_a[names[i]], f"{rel_a[names[i]]:.2f}x", ha="center", va="bottom", fontsize=7)
    axs[1].axhline(2.0, ls="--", color="gray", lw=0.8)
    axs[1].text(-0.45, 2.05, "pre-set bar 2x", fontsize=7, ha="left", color="gray")
    axs[1].set_xticks(xx, [d for d in names])
    axs[1].set_ylabel("dense-twin energy / design energy")
    axs[1].set_title("Saving vs the dense twin (higher = better)\nanalytic D1/D2b = S_star at rate 1 (no sparsity used)",
                     fontsize=9)
    axs[1].legend(fontsize=8)
    # 3. energy per 20 ms control period: clock gated between steps (active only) vs clock running (+ idle power)
    per = summ["period_20ms"]
    pn = [d for d in names if d in per and per[d]["period_nogate_uJ"]]
    xx = np.arange(len(pn))
    axs[2].bar(xx - w / 2, [per[d]["active_uJ"] for d in pn], w, label="clock gated between steps (active only)",
               color=cols[2])
    axs[2].bar(xx + w / 2, [per[d]["period_nogate_uJ"] for d in pn], w, label="clock running between steps",
               color=cols[3])
    for i, d in enumerate(pn):
        axs[2].text(xx[i] - w / 2, per[d]["active_uJ"], f"{per[d]['active_uJ']:.0f}", ha="center", va="bottom", fontsize=7)
        axs[2].text(xx[i] + w / 2, per[d]["period_nogate_uJ"], f"{per[d]['period_nogate_uJ']:.0f}", ha="center",
                    va="bottom", fontsize=7)
    axs[2].set_xticks(xx, pn)
    axs[2].set_ylabel("PL dynamic energy per 20 ms period (uJ)")
    axs[2].set_title("50 Hz control period: idle clock power dominates\nunless the clock is gated (I1)", fontsize=9)
    axs[2].set_ylim(0, 480)
    axs[2].legend(fontsize=7, loc="upper center")
    fig.tight_layout()
    fig.savefig(f"{FIG}/energy_vs_analytic.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
