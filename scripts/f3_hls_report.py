"""F3 -- collect the Vitis HLS synthesis / co-simulation / implementation results (REAL tool output).

Reads the git-ignored project directories fpga/hls/prj_<top>_<part>_<clk>ns<tag>/sol/ written by
fpga/hls/run_hls.tcl (Vitis HLS 2026.1) and writes
  archive/F3_hls_synthesis/hls_results.csv        one row per project (csynth + cosim + impl if present)
  archive/F3_hls_synthesis/hls_modules.csv        per-module / per-loop latency, II, slack, resources
  archive/F3_hls_synthesis/reports/<prj>_*        copies of csynth.rpt, cosim.rpt, export/impl reports
  archive/F3_hls_synthesis/fig_utilisation.png    utilisation bars per board (python ... --figure)

BRAM is reported by HLS in BRAM_18K units; BRAM36 = BRAM_18K / 2 (what the F1/F2 estimates count).

Run (repo root): python scripts/f3_hls_report.py [prj_name ...]     (default: every prj_* directory)
                 python scripts/f3_hls_report.py --figure
"""
from __future__ import annotations

import csv
import re
import shutil
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HLS = ROOT / "fpga" / "hls"
OUT = ROOT / "archive" / "F3_hls_synthesis"

BOARDS = {  # part -> (board, BRAM36, DSP, LUT, FF, URAM)
    "xc7z020-clg400-1": ("Zynq-7020 (PYNQ-Z2)", 140, 220, 53200, 106400, 0),
    "xczu3eg-sbva484-1-i": ("ZU3EG (Ultra96-V2)", 216, 360, 70560, 141120, 0),
    "xck26-sfvc784-2LV-c": ("K26 (Kria KV260)", 144, 1248, 117120, 234240, 64),
}


def _txt(node, path, default=None):
    x = node.find(path)
    return x.text.strip() if x is not None and x.text is not None else default


def parse_csynth(sol: Path) -> dict:
    x = ET.parse(sol / "syn" / "report" / "csynth.xml").getroot()
    ua = x.find("UserAssignments")
    res = x.find("AreaEstimates/Resources")
    av = x.find("AreaEstimates/AvailableResources")
    clk = float(_txt(ua, "TargetClockPeriod"))
    unc = float(_txt(ua, "ClockUncertainty"))
    est = float(_txt(x, "PerformanceEstimates/SummaryOfTimingAnalysis/EstimatedClockPeriod"))
    d = {
        "top": _txt(ua, "TopModelName"),
        "part": _txt(ua, "Part"),
        "clk_ns": clk,
        "uncert_ns": unc,
        "est_clk_ns": est,
        "hls_slack_ns": round(clk - unc - est, 3),
        "hls_fmax_mhz": round(1000.0 / est, 1),
        "bram18k": int(_txt(res, "BRAM_18K")),
        "dsp": int(_txt(res, "DSP")),
        "ff": int(_txt(res, "FF")),
        "lut": int(_txt(res, "LUT")),
        "uram": int(_txt(res, "URAM")),
        "avail_bram18k": int(_txt(av, "BRAM_18K")),
        "avail_dsp": int(_txt(av, "DSP")),
        "avail_ff": int(_txt(av, "FF")),
        "avail_lut": int(_txt(av, "LUT")),
        "avail_uram": int(_txt(av, "URAM")),
    }
    d["bram36"] = d["bram18k"] / 2
    return d


def parse_modules(sol: Path) -> list[dict]:
    """Module / loop table of csynth.rpt: name, latency, II, slack, resources."""
    rows = []
    rpt = (sol / "syn" / "report" / "csynth.rpt").read_text(errors="replace").splitlines()
    for line in rpt:
        if not line.startswith("|"):
            continue
        c = [s.strip() for s in line.strip().strip("|").split("|")]
        if len(c) < 14:
            continue
        head = line[1:].lstrip(" ")
        if not (head.startswith("+ ") or head.startswith("o ")):
            continue
        depth = len(line[1:]) - len(head)
        rows.append({
            "name": head[2:].split("|")[0].strip(), "kind": "loop" if head.startswith("o ") else "module",
            "depth": depth, "issue": c[1], "violation": c[2], "iter_latency": c[3], "ii": c[4], "trip": c[5],
            "pipelined": c[6], "latency_cycles": c[7], "slack": c[9], "bram18k": c[10], "dsp": c[11],
            "ff": c[12], "lut": c[13],
        })
    return rows


def parse_cosim(sol: Path, top: str) -> dict | None:
    rpt = sol / "sim" / "report" / f"{top}_cosim.rpt"
    if not rpt.exists():
        return None
    t = rpt.read_text(errors="replace")
    m = re.search(r"\|\s*Verilog\|\s*(\w+)\|\s*([\d\-]+)\|\s*([\d\-]+)\|\s*([\d\-]+)\|", t)
    if not m:
        return {"cosim_status": "unparsed"}
    return {"cosim_status": m.group(1), "cosim_lat_min": m.group(2), "cosim_lat_avg": m.group(3),
            "cosim_lat_max": m.group(4)}


def cosim_transactions(sol: Path, top: str) -> list[int]:
    """Per-transaction latencies (cycles) from the cosim *.performance.result.transaction.xml, in call order."""
    p = sol / "sim" / "verilog" / f"{top}.performance.result.transaction.xml"
    if not p.exists():
        return []
    txt = p.read_text(errors="replace")
    return [int(v) for v in re.findall(r"transaction\s+\d+:\s+(\d+)", txt)]


def parse_impl(sol: Path) -> dict | None:
    d = (sol / "impl" / "report" / "verilog")
    cands = sorted(d.glob("*export*.rpt")) if d.exists() else []
    if not cands:
        return None
    t = cands[0].read_text(errors="replace")
    out = {"impl_report": cands[0].name}
    for key, col in [("LUT", "impl_lut"), ("FF", "impl_ff"), ("DSP", "impl_dsp"), ("BRAM", "impl_bram36"),
                     ("URAM", "impl_uram"), ("SRL", "impl_srl"), ("CLB", "impl_clb"), ("SLICE", "impl_slice")]:
        m = re.search(rf"^\s*{key}\s+(\d+(?:\.\d+)?)\s", t, re.M)
        if m:
            out[col] = float(m.group(1))
    m = re.search(r"CP achieved post-implementation\s+([\d.]+)", t)
    if m:
        out["impl_cp_ns"] = float(m.group(1))
    m = re.search(r"CP achieved post-synthesis\s+([\d.]+)", t)
    if m:
        out["synth_cp_ns"] = float(m.group(1))
    m = re.search(r"Timing constraints are (met|NOT met)", t, re.I)
    if m:
        out["impl_timing"] = m.group(1)
    return out


def trim_csynth(path: Path) -> str:
    """csynth.rpt without the (very long) 'Bind Op Report' section; everything else verbatim."""
    out, skip = [], False
    lines = path.read_text(errors="replace").splitlines()
    for i, line in enumerate(lines):
        if line.startswith("== "):
            skip = line.startswith("== Bind Op Report")
            if skip:
                out.append(line)
                out.append("(Bind Op Report omitted in this archive copy; see the HLS project directory)")
                continue
        if skip and line.startswith("=" * 20) and i + 1 < len(lines) and lines[i + 1].startswith("== "):
            skip = False
        if not skip:
            out.append(line)
    return "\n".join(out) + "\n"


def main(argv: list[str]) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "reports").mkdir(exist_ok=True)
    prjs = [HLS / a for a in argv] if argv else sorted(p for p in HLS.glob("prj_*") if p.is_dir())
    rows, mods = [], []
    for prj in prjs:
        sol = prj / "sol"
        if not (sol / "syn" / "report" / "csynth.xml").exists():
            continue
        d = {"project": prj.name}
        d.update(parse_csynth(sol))
        d["board"] = BOARDS.get(d["part"], (d["part"],))[0]
        for k in ("bram18k", "dsp", "lut", "ff"):
            d[f"util_{k}_pct"] = round(100.0 * d[k] / d[f"avail_{k}"], 1) if d[f"avail_{k}"] else None
        cs = parse_cosim(sol, d["top"])
        if cs:
            d.update(cs)
            tr = cosim_transactions(sol, d["top"])
            d["cosim_transactions"] = len(tr)
            (OUT / "reports" / f"{prj.name}_cosim_latency.txt").write_text("\n".join(str(v) for v in tr) + "\n")
            shutil.copy(sol / "sim" / "report" / f"{d['top']}_cosim.rpt", OUT / "reports" / f"{prj.name}_cosim.rpt")
        im = parse_impl(sol)
        if im:
            d.update(im)
            shutil.copy(sol / "impl" / "report" / "verilog" / im["impl_report"],
                        OUT / "reports" / f"{prj.name}_{im['impl_report']}")
        # csynth copies: one per source revision; cosim / impl projects repeat their csynth, the superseded
        # snn_system v3 differs from v4 only by two storage pragmas (numbers stay in hls_results.csv)
        if not re.search(r"cos|_impl", prj.name) and not (d["top"] == "snn_system" and "_v3" in prj.name):
            (OUT / "reports" / f"{prj.name}_csynth.rpt").write_text(trim_csynth(sol / "syn" / "report" / "csynth.rpt"))
        rows.append(d)
        for m in parse_modules(sol):
            m["project"] = prj.name
            mods.append(m)
    keys: list[str] = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(OUT / "hls_results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    if mods:
        with open(OUT / "hls_modules.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(mods[0].keys()))
            w.writeheader()
            w.writerows(mods)
    for r in rows:
        print(f"{r['project']:50s} BRAM36 {r['bram36']:6.1f} ({r['util_bram18k_pct']:5.1f}%) DSP {r['dsp']:4d} "
              f"({r['util_dsp_pct']:5.1f}%) LUT {r['lut']:6d} ({r['util_lut_pct']:5.1f}%) FF {r['ff']:6d} "
              f"est {r['est_clk_ns']:.3f} ns slack {r['hls_slack_ns']:+.2f} cosim {r.get('cosim_status', '-')} "
              f"impl {r.get('impl_cp_ns', '-')}")


# projects shown in the figure (final source state, see README), hand estimates (BRAM36, DSP) to overlay
FINAL = {
    ("snn_infer", "xc7z020-clg400-1"): "prj_snn_infer_xc7z020clg400-1_10ns_v2",
    ("snn_infer", "xczu3eg-sbva484-1-i"): "prj_snn_infer_xczu3eg-sbva484-1-i_5ns_v2",
    ("snn_infer", "xck26-sfvc784-2LV-c"): "prj_snn_infer_xck26-sfvc784-2LV-c_5ns_v2",
    ("snn_system", "xc7z020-clg400-1"): "prj_snn_system_xc7z020clg400-1_10ns_v4",
    ("snn_system", "xczu3eg-sbva484-1-i"): "prj_snn_system_xczu3eg-sbva484-1-i_5ns_v4",
    ("snn_system", "xck26-sfvc784-2LV-c"): "prj_snn_system_xck26-sfvc784-2LV-c_5ns_v4",
    ("snn_core", "xc7z020-clg400-1"): "prj_snn_core_xc7z020clg400-1_10ns_v3",
    ("snn_core", "xczu3eg-sbva484-1-i"): "prj_snn_core_xczu3eg-sbva484-1-i_5ns_v3",
    ("snn_core", "xck26-sfvc784-2LV-c"): "prj_snn_core_xck26-sfvc784-2LV-c_5ns_v3",
}
HAND = {  # top -> (BRAM36, DSP48) hand estimates: F1 memory_budget.md (int8, A+B / A+B+C), F2 resource_estimate.md
    "snn_infer": (84, 22),
    "snn_system": (117, 126),
    "snn_core": (143, None),
}
LABEL = {"snn_infer": "inference + TA\n(snn_infer)", "snn_system": "F2 forward + engine\n(snn_system)",
         "snn_core": "legacy F1 core\n(snn_core, shadow)"}


def figure() -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    rows = {r["project"]: r for r in csv.DictReader(open(OUT / "hls_results.csv"))}
    parts = list(BOARDS)
    tops = ["snn_infer", "snn_system", "snn_core"]
    res = [("BRAM", "bram18k", "avail_bram18k"), ("DSP", "dsp", "avail_dsp"), ("LUT", "lut", "avail_lut"),
           ("FF", "ff", "avail_ff")]
    colors = ["#4C78A8", "#F58518", "#54A24B", "#B279A2"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), sharey=True)
    for ax, part in zip(axes, parts):
        x = np.arange(len(tops))
        w = 0.2
        for k, (name, key, av) in enumerate(res):
            vals = []
            for t in tops:
                r = rows.get(FINAL.get((t, part), ""))
                vals.append(100.0 * float(r[key]) / float(r[av]) if r else np.nan)
            bars = ax.bar(x + (k - 1.5) * w, vals, w, color=colors[k], label=name)
            for b, v in zip(bars, vals):
                if np.isfinite(v):
                    ax.text(b.get_x() + b.get_width() / 2, min(v, 225) + 3, f"{v:.0f}", ha="center", va="bottom",
                            fontsize=7, rotation=90)
        b36, dsp = BOARDS[part][1], BOARDS[part][2]
        for i, t in enumerate(tops):
            hb, hd = HAND[t]
            if hb:
                ax.plot([x[i] - 1.5 * w - w / 2, x[i] - 1.5 * w + w / 2], [100 * hb / b36] * 2, "k-", lw=2.5)
            if hd:
                ax.plot([x[i] - 0.5 * w - w / 2, x[i] - 0.5 * w + w / 2], [100 * hd / dsp] * 2, "k-", lw=2.5)
        ax.axhline(100, color="red", ls="--", lw=1)
        ax.set_xticks(x)
        ax.set_xticklabels([LABEL[t] for t in tops], fontsize=8)
        clk = "10 ns" if part.startswith("xc7") else "5 ns"
        ax.set_title(f"{BOARDS[part][0]} @ {clk}", fontsize=10)
        ax.set_ylim(0, 250)
        ax.grid(axis="y", alpha=0.3)
    axes[0].set_ylabel("HLS csynth utilisation (% of device)")
    axes[0].legend(loc="upper left", fontsize=8)
    fig.suptitle("F3: Vitis HLS 2026.1 csynth utilisation per board (black ticks = F1/F2 hand estimates for "
                 "BRAM36 / DSP; red dashed = 100 %)", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "fig_utilisation.png", dpi=150)
    print("wrote", OUT / "fig_utilisation.png")


if __name__ == "__main__":
    if sys.argv[1:] == ["--figure"]:
        figure()
    else:
        main(sys.argv[1:])
