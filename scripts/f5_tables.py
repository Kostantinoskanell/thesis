"""F5: collect the HLS / post-route numbers and the adapter closed-loop results into CSV / markdown tables and the
utilisation figure (archive/F5_walker_fpga/).

Inputs: fpga/hls/prj_{walker_infer,loco_adapter}_*_f5*/sol/syn/report/*_csynth.rpt (HLS estimates), the post-route
reports copied to archive/F5_walker_fpga/reports/ (walker_infer_*_routed.rpt, loco_adapter_*_routed.rpt), the F4
reference numbers (archive/F4_narrow_types/README.md, typed in below with their section), and
archive/F5_walker_fpga/results/adapter_*.json.
Outputs: hls_results.csv, fullstack.csv, fullstack.md, adapter_table.md, fig_utilisation.png.
Run: python scripts/f5_tables.py
"""
from __future__ import annotations

import csv
import glob
import json
import os
import re
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HLS = os.path.join(ROOT, "fpga", "hls")
OUT = os.path.join(ROOT, "archive", "F5_walker_fpga")
PARTS = {"xc7z020clg400-1": "7020", "xczu3eg-sbva484-1-i": "ZU3EG", "xck26-sfvc784-2LV-c": "K26"}
CAP = {"7020": dict(LUT=53200, FF=106400, DSP=220, BRAM36=140, URAM=0),
       "ZU3EG": dict(LUT=70560, FF=141120, DSP=360, BRAM36=216, URAM=0),
       "K26": dict(LUT=117120, FF=234240, DSP=1248, BRAM36=144, URAM=64)}


def parse_csynth(path):
    t = open(path, encoding="utf-8", errors="replace").read()
    clk = re.search(r"\|ap_clk\s*\|\s*([\d.]+) ns\|\s*([\d.]+) ns\|", t)
    tot = re.search(r"\|Total\s*\|\s*(\d+)\|\s*(\d+)\|\s*(\d+)\|\s*(\d+)\|\s*(\d+)\|", t)
    lat = re.search(r"\|\s*(\d+)\|\s*(\d+)\|\s*[\d.]+ [mun]?s\|\s*[\d.]+ [mun]?s\|\s*(\d+)\|\s*(\d+)\|\s*\w+\|", t)
    b18, dsp, ff, lut, uram = (int(x) for x in tot.groups())
    return dict(target_ns=float(clk.group(1)), est_ns=float(clk.group(2)), BRAM36=b18 / 2, DSP=dsp, FF=ff, LUT=lut,
                URAM=uram, lat_min=int(lat.group(1)) if lat else None, lat_max=int(lat.group(2)) if lat else None)


def hls_rows():
    rows = []
    for top in ("walker_infer", "loco_adapter"):
        for d in sorted(glob.glob(os.path.join(HLS, f"prj_{top}_*_f5*"))):
            name = os.path.basename(d)
            if "impl" in name or "cos" in name or "try" in name or "fab4" in name:
                continue
            rpt = os.path.join(d, "sol", "syn", "report", f"{top}_csynth.rpt")
            if not os.path.exists(rpt):
                continue
            m = re.match(rf"prj_{top}_(.+)_(\d+)ns(_f5\w*)", name)
            part, clk, tag = m.group(1), m.group(2), m.group(3)
            r = parse_csynth(rpt)
            rows.append(dict(top=top, part=PARTS.get(part, part), clk_ns=int(clk), tag=tag, **r))
    return rows


def parse_routed(prefix):
    """Vivado post-route utilisation / timing / vectorless power reports (copied into reports/)."""
    u = os.path.join(OUT, "reports", f"{prefix}_utilization_routed.rpt")
    if not os.path.exists(u):
        return None
    t = open(u, encoding="utf-8", errors="replace").read()
    g = lambda k: float(re.search(rf"\|\s*{re.escape(k)}\s*\|\s*([\d.]+)", t).group(1))
    tm = open(os.path.join(OUT, "reports", f"{prefix}_timing_routed.rpt"), encoding="utf-8", errors="replace").read()
    wns = float(re.search(r"Slack \(\w+\)\s*:\s*(-?[\d.]+)ns", tm).group(1))
    pw = open(os.path.join(OUT, "reports", f"{prefix}_power_routed.rpt"), encoding="utf-8", errors="replace").read()
    dyn = float(re.search(r"\| Dynamic \(W\)\s*\|\s*([\d.]+)", pw).group(1))
    st = float(re.search(r"\| Device Static \(W\)\s*\|\s*([\d.]+)", pw).group(1))
    return dict(LUT=g("Slice LUTs"), FF=g("Slice Registers"), DSP=g("DSPs"), BRAM36=g("Block RAM Tile"), URAM=0,
                WNS=wns, P_dyn=dyn, P_static=st)


# F4 reference numbers (archive/F4_narrow_types/README.md): post-route where implemented, else HLS (section given)
F4 = {
    ("snn_infer", "7020"): dict(LUT=7148, FF=7257, DSP=25, BRAM36=94, URAM=0, src="F4 post-route (6.1)"),
    ("snn_infer", "ZU3EG"): dict(LUT=20271, FF=10936, DSP=22, BRAM36=91.5, URAM=0, src="F4 HLS (4)"),
    ("snn_infer", "K26"): dict(LUT=19774, FF=10083, DSP=26, BRAM36=27.5, URAM=8, src="F4 HLS, W1T in URAM (4)"),
    ("snn_system", "7020"): dict(LUT=25466, FF=19113, DSP=132, BRAM36=129, URAM=0, src="F4 post-route (6.2)"),
    ("snn_system", "ZU3EG"): dict(LUT=60514, FF=34947, DSP=126, BRAM36=126, URAM=0, src="F4 HLS (4)"),
    ("snn_system", "K26"): dict(LUT=24975, FF=14609, DSP=138, BRAM36=63, URAM=8,
                                src="F4 post-route, W1T in URAM + SNN_BRAM_OREG (6.3)"),
}


def block(top, part, hls, routed):
    """Best available number for a block on a part: post-route if we have it, else HLS."""
    if routed.get((top, part)):
        r = routed[(top, part)]
        return dict(LUT=r["LUT"], FF=r["FF"], DSP=r["DSP"], BRAM36=r["BRAM36"], URAM=0, src="F5 post-route")
    want = {"walker_infer": {"7020": "_f5", "ZU3EG": "_f5", "K26": "_f5uram"},
            "loco_adapter": {"7020": "_f5", "ZU3EG": "_f5", "K26": "_f5"}}[top][part]
    for r in hls:
        if r["top"] == top and r["part"] == part and r["tag"] == want:
            return dict(LUT=r["LUT"], FF=r["FF"], DSP=r["DSP"], BRAM36=r["BRAM36"], URAM=r["URAM"],
                        src=f"F5 HLS ({want})")
    return None


def adapter_table():
    R = {}
    for f in glob.glob(os.path.join(OUT, "results", "adapter_*_s*.json")):
        d = json.load(open(f))
        if "episodes" in d:
            R[(d["arm"], d["cond"], d["walker_seed"])] = d["episodes"]
    if not R:
        return ""
    arms = ["Frozen", "ReS-float", "int-Frozen", "int-ReS"]
    conds = ["none", "weak_RL_0.6", "weak_FR_0.5", "weak_FL_0.5"]
    rng = np.random.default_rng(0)

    def mat(arm, c, key):
        return np.array([[float(e[key]) for e in R[(arm, c, w)]] for w in range(3)])

    def boot(D):
        S, E = D.shape
        b = [np.nanmean(D[np.ix_(rng.integers(0, S, S), rng.integers(0, E, E))]) for _ in range(2000)]
        return float(np.nanmean(D)), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))

    lines = ["| condition | " + " | ".join(arms) + " | int-ReS - ReS-float falls (pts) [95% CI] | int-ReS - int-Frozen falls |",
             "|---|" + "---|" * (len(arms) + 2)]
    csvrows = []
    for c in conds:
        cells = []
        for a in arms:
            F = mat(a, c, "fell"); X = mat(a, c, "xy_err")
            xy = np.nanmean(np.where(F > 0, np.nan, X))
            cells.append(f"{int(F.sum())}/{F.size} falls, xy {xy:.3f}")
            csvrows.append(dict(cond=c, arm=a, falls=int(F.sum()), n=F.size, task_fail=int(mat(a, c, "task_fail").sum()),
                                xy_err_survivors=round(float(xy), 4),
                                e_mae=round(float(mat(a, c, "e_mae").mean()), 4) if a not in ("Frozen", "int-Frozen") else ""))
        d1 = boot(100 * (mat("int-ReS", c, "fell") - mat("ReS-float", c, "fell")))
        d2 = boot(100 * (mat("int-ReS", c, "fell") - mat("int-Frozen", c, "fell")))
        lines.append(f"| {c} | " + " | ".join(cells) + f" | {d1[0]:+.1f} [{d1[1]:+.1f}, {d1[2]:+.1f}] | "
                     f"{d2[0]:+.1f} [{d2[1]:+.1f}, {d2[2]:+.1f}] |")
    with open(os.path.join(OUT, "results", "adapter_closed_loop.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(csvrows[0])); w.writeheader(); w.writerows(csvrows)
    md = "\n".join(lines) + "\n"
    open(os.path.join(OUT, "results", "adapter_table.md"), "w", encoding="utf-8").write(md)
    return md


def widths():
    """SNN_RANGE reports (make range_walker / range_adapter) -> range/widths_{walker,adapter}.csv + raw copies."""
    os.makedirs(os.path.join(OUT, "range"), exist_ok=True)
    for nm in ("walker", "adapter"):
        src = os.path.join(HLS, "build", "range", f"{nm}.txt")
        if not os.path.exists(src):
            continue
        txt = open(src, encoding="utf-8", errors="replace").read()
        open(os.path.join(OUT, "range", f"{nm}.txt"), "w", encoding="utf-8").write(txt)
        rows = []
        for ln in txt.splitlines():
            if ln.startswith("RANGE,"):
                _, name, sg, w, mn, mx, need, margin, n, ovf = ln.split(",")
                rows.append(dict(type=name, signed=sg, width=w, min=mn, max=mx, bits_needed=need, margin_bits=margin,
                                 assignments=n, overflows=ovf))
        with open(os.path.join(OUT, "range", f"widths_{nm}.csv"), "w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)
        summ = [ln for ln in txt.splitlines() if ln.startswith("RANGE-SUMMARY")]
        print(nm, summ)


def main():
    widths()
    hls = hls_rows()
    with open(os.path.join(OUT, "hls_results.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(hls[0])); w.writeheader(); w.writerows(hls)
    for r in hls:
        print(r)
    routed = {("walker_infer", "7020"): parse_routed("walker_infer"), ("loco_adapter", "7020"): parse_routed("loco_adapter")}
    print("routed", routed)
    rows = []
    for part in ("7020", "ZU3EG", "K26"):
        W = block("walker_infer", part, hls, routed)
        A = block("loco_adapter", part, hls, routed)
        for nav in ("snn_infer", "snn_system"):
            N = F4[(nav, part)]
            comp = [("navigator " + ("inference" if nav == "snn_infer" else "inference + F2 learning"), N),
                    ("walker", W), ("L-ReS-RMA adapter", A)]
            if any(c[1] is None for c in comp):
                continue
            tot = {k: sum(c[1][k] for c in comp) for k in ("LUT", "FF", "DSP", "BRAM36", "URAM")}
            cap = CAP[part]
            fit = all(tot[k] <= cap[k] for k in ("LUT", "FF", "DSP", "BRAM36")) and tot["URAM"] <= cap["URAM"]
            rows.append(dict(part=part, stack=nav, **{f"{k}": round(tot[k], 1) for k in tot},
                             **{f"{k}_pct": round(100 * tot[k] / cap[k], 1) for k in ("LUT", "DSP", "BRAM36")},
                             URAM_pct=round(100 * tot["URAM"] / cap["URAM"], 1) if cap["URAM"] else "",
                             fits=fit, sources="; ".join(f"{n}: {c['src']}" for n, c in comp),
                             nav=N, walker=W, adapter=A))
    with open(os.path.join(OUT, "fullstack.csv"), "w", newline="") as f:
        keys = [k for k in rows[0] if k not in ("nav", "walker", "adapter")]
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader()
        for r in rows:
            w.writerow({k: r[k] for k in keys})
    md = ["| part | stack | navigator BRAM36 / DSP / LUT | walker | adapter | **total BRAM36** (%) | URAM | **DSP** (%) | **LUT** (%) | fits? |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    fmt = lambda c: f"{c['BRAM36']:g} / {c['DSP']:g} / {c['LUT']:,.0f}" + (f" + {c['URAM']} URAM" if c["URAM"] else "")
    for r in rows:
        md.append(f"| {r['part']} | {'inference' if r['stack'] == 'snn_infer' else 'inference + F2 learning'} | "
                  f"{fmt(r['nav'])} | {fmt(r['walker'])} | {fmt(r['adapter'])} | **{r['BRAM36']:g}** ({r['BRAM36_pct']} %) | "
                  f"{r['URAM']:g}{' (' + str(r['URAM_pct']) + ' %)' if r['URAM_pct'] != '' else ''} | **{r['DSP']:g}** ({r['DSP_pct']} %) | "
                  f"**{r['LUT']:,.0f}** ({r['LUT_pct']} %) | {'yes' if r['fits'] else 'NO'} |")
    open(os.path.join(OUT, "fullstack.md"), "w", encoding="utf-8").write("\n".join(md) + "\n")
    print("\n".join(md))
    print(adapter_table())
    figure(rows)


def figure(rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    parts = ["7020", "ZU3EG", "K26"]
    res = ["BRAM36", "DSP", "LUT"]
    cols = {"navigator": "#4C72B0", "F2 learning (extra)": "#8172B2", "walker": "#55A868", "adapter": "#DD8452"}
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.2), sharey=False)
    for ax, res_k in zip(axes, res):
        x = 0
        ticks, labels = [], []
        for p in parts:
            for stack in ("snn_infer", "snn_system"):
                r = next((q for q in rows if q["part"] == p and q["stack"] == stack), None)
                if r is None:
                    continue
                cap = CAP[p][res_k]
                inf = F4[("snn_infer", p)][res_k]
                segs = [("navigator", inf)]
                if stack == "snn_system":
                    segs.append(("F2 learning (extra)", r["nav"][res_k] - inf))
                segs += [("walker", r["walker"][res_k]), ("adapter", r["adapter"][res_k])]
                b = 0
                for nm, v in segs:
                    ax.bar(x, 100 * v / cap, bottom=b, color=cols[nm], width=0.8,
                           label=nm if (x == 0 or (nm == "F2 learning (extra)" and x == 1)) else None)
                    b += 100 * v / cap
                ticks.append(x); labels.append(f"{p}\n{'inf' if stack == 'snn_infer' else '+F2'}")
                x += 1
            x += 0.5
        ax.axhline(100, color="k", lw=1, ls="--")
        ax.set_xticks(ticks); ax.set_xticklabels(labels, fontsize=8)
        ax.set_title(f"{res_k} (% of part)" + (" - BRAM only, K26 URAM not shown" if res_k == "BRAM36" else ""), fontsize=9)
        ax.set_ylim(0, 125)
    handles, labels = [], []
    for ax in axes:
        h, l = ax.get_legend_handles_labels()
        for hh, ll in zip(h, l):
            if ll not in labels:
                handles.append(hh); labels.append(ll)
    fig.legend(handles, labels, loc="upper center", ncol=4, fontsize=9)
    fig.text(0.5, 0.01, "7020: all blocks post-route (F4 navigator, F5 walker + adapter). ZU3EG: all HLS (HLS LUT is ~2.4x "
             "pessimistic). K26: navigator+F2 post-route, navigator inference HLS, walker (weights in URAM) + adapter HLS; "
             "the '+F2 extra' segment = F2 stack minus inference, mixed sources on K26", ha="center", fontsize=7)
    fig.tight_layout(rect=(0, 0.04, 1, 0.9))
    fig.savefig(os.path.join(OUT, "fig_utilisation.png"), dpi=130)
    print("fig ->", os.path.join(OUT, "fig_utilisation.png"))


if __name__ == "__main__":
    main()
