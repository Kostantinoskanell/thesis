"""F4 -- collect the Vitis HLS results of the narrow-type sources (REAL tool output) and compare with F3.

Reads the git-ignored project directories fpga/hls/prj_*_f4*/sol/ (run_hls.tcl / run_f4.sh, Vitis HLS 2026.1)
plus out-of-tree implementation projects given with --extra <dir> (Windows MAX_PATH workaround), and writes
  archive/F4_narrow_types/hls_results.csv        one row per F4 project (csynth + cosim + impl if present)
  archive/F4_narrow_types/hls_modules.csv        per-module / per-loop latency, II, slack, resources
  archive/F4_narrow_types/f3_vs_f4.csv           F4 final vs F3 final per top x part, with deltas
  archive/F4_narrow_types/widths.csv             range proof: per-signal min / max / bits needed / margin
                                                 (from archive/F4_narrow_types/range/*.txt = fpga/hls/build/range/*.txt of `make range`)
  archive/F4_narrow_types/reports/<prj>_*        trimmed csynth.rpt, cosim reports + latencies, impl reports
  archive/F4_narrow_types/fig_utilisation.png    F3 vs F4 utilisation per board (python ... --figure)

The parsers are F3's (scripts/f3_hls_report.py). BRAM36 = BRAM_18K / 2.

Run (repo root):  python scripts/f4_hls_report.py [--extra C:/f4/prj_x ...]
                  python scripts/f4_hls_report.py --figure
"""
from __future__ import annotations

import csv
import re
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import f3_hls_report as f3  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
HLS = ROOT / "fpga" / "hls"
OUT = ROOT / "archive" / "F4_narrow_types"
F3OUT = ROOT / "archive" / "F3_hls_synthesis"

# final F4 projects per (top, part); URAM variants listed separately
FINAL = {
    ("snn_infer", "xc7z020-clg400-1"): "prj_snn_infer_xc7z020clg400-1_10ns_f4",
    ("snn_infer", "xczu3eg-sbva484-1-i"): "prj_snn_infer_xczu3eg-sbva484-1-i_5ns_f4",
    ("snn_infer", "xck26-sfvc784-2LV-c"): "prj_snn_infer_xck26-sfvc784-2LV-c_5ns_f4",
    ("snn_system", "xc7z020-clg400-1"): "prj_snn_system_xc7z020clg400-1_10ns_f4",
    ("snn_system", "xczu3eg-sbva484-1-i"): "prj_snn_system_xczu3eg-sbva484-1-i_5ns_f4",
    ("snn_system", "xck26-sfvc784-2LV-c"): "prj_snn_system_xck26-sfvc784-2LV-c_5ns_f4",
    ("snn_core", "xc7z020-clg400-1"): "prj_snn_core_xc7z020clg400-1_10ns_f4",
    ("snn_core", "xczu3eg-sbva484-1-i"): "prj_snn_core_xczu3eg-sbva484-1-i_5ns_f4",
    ("snn_core", "xck26-sfvc784-2LV-c"): "prj_snn_core_xck26-sfvc784-2LV-c_5ns_f4",
}
F3FINAL = {k: v for k, v in f3.FINAL.items()}


def collect(prjs: list[Path]) -> tuple[list[dict], list[dict]]:
    rows, mods = [], []
    rep = OUT / "reports"
    rep.mkdir(parents=True, exist_ok=True)
    for prj in prjs:
        sol = prj / "sol"
        if not (sol / "syn" / "report" / "csynth.xml").exists():
            continue
        d = {"project": prj.name}
        d.update(f3.parse_csynth(sol))
        d["board"] = f3.BOARDS.get(d["part"], (d["part"],))[0]
        for k in ("bram18k", "dsp", "lut", "ff"):
            d[f"util_{k}_pct"] = round(100.0 * d[k] / d[f"avail_{k}"], 1) if d[f"avail_{k}"] else None
        cs = f3.parse_cosim(sol, d["top"])
        if cs:
            d.update(cs)
            tr = f3.cosim_transactions(sol, d["top"])
            d["cosim_transactions"] = len(tr)
            (rep / f"{prj.name}_cosim_latency.txt").write_text("\n".join(str(v) for v in tr) + "\n")
            shutil.copy(sol / "sim" / "report" / f"{d['top']}_cosim.rpt", rep / f"{prj.name}_cosim.rpt")
        im = parse_impl(sol, d["top"])
        if im:
            d.update(im)
            for p in (sol / "impl" / "report" / "verilog").glob("*.rpt"):
                shutil.copy(p, rep / f"{prj.name}_{p.name}")
            # Vivado post-route reports (power = vectorless estimate), as in F3
            for kind in ("power_routed", "timing_routed", "utilization_routed",
                         "utilization_hierarchical_routed", "utilization_synth"):
                for p in (sol / "impl" / "verilog" / "report").glob(f"*_{kind}.rpt"):
                    shutil.copy(p, rep / f"{prj.name}_{kind}.rpt")
        if "cos" not in prj.name and "impl" not in prj.name:
            (rep / f"{prj.name}_csynth.rpt").write_text(f3.trim_csynth(sol / "syn" / "report" / "csynth.rpt"))
        rows.append(d)
        for m in f3.parse_modules(sol):
            m["project"] = prj.name
            mods.append(m)
    return rows, mods


def parse_impl(sol: Path, top: str) -> dict | None:
    """F3's parser, but reading <top>_export.rpt (the summary with post-route numbers), and the routed WNS."""
    d = sol / "impl" / "report" / "verilog"
    rpt = d / f"{top}_export.rpt"
    if not rpt.exists():
        return None
    t = rpt.read_text(errors="replace")
    out = {"impl_report": rpt.name}
    for key, col in [("LUT", "impl_lut"), ("FF", "impl_ff"), ("DSP", "impl_dsp"), ("BRAM", "impl_bram18k"),
                     ("URAM", "impl_uram"), ("SRL", "impl_srl"), ("SLICE", "impl_slice")]:
        m = re.search(rf"Post-Implementation Resource usage ===.*?^\s*{key}:\s+(\d+)", t, re.M | re.S)
        if m:
            out[col] = int(m.group(1))
    if "impl_bram18k" in out:
        out["impl_bram36"] = out["impl_bram18k"] / 2
    for pat, col in [(r"CP achieved post-implementation:\s+([\d.]+)", "impl_cp_ns"),
                     (r"CP achieved post-synthesis:\s+([\d.]+)", "synth_cp_ns")]:
        m = re.search(pat, t)
        if m:
            out[col] = float(m.group(1))
    out["impl_timing"] = "met" if re.search(r"^Timing met", t, re.M) else "NOT met"
    tr = sol / "impl" / "verilog" / "report" / f"{top}_timing_routed.rpt"
    if tr.exists():
        m = re.search(r"WNS\(ns\).*?\n\s*-+.*?\n\s*(-?[\d.]+)", tr.read_text(errors="replace"), re.S)
        if m:
            out["impl_wns_ns"] = float(m.group(1))
    pw = sol / "impl" / "verilog" / "report" / f"{top}_power_routed.rpt"
    if pw.exists():
        t2 = pw.read_text(errors="replace")
        for pat, col in [(r"Dynamic \(W\)\s*\|\s*([\d.]+)", "power_dynamic_w_vectorless"),
                         (r"Device Static \(W\)\s*\|\s*([\d.]+)", "power_static_w")]:
            m = re.search(pat, t2)
            if m:
                out[col] = float(m.group(1))
    return out


def write_csv(path: Path, rows: list[dict]) -> None:
    keys: list[str] = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def compare(rows: list[dict]) -> list[dict]:
    f3rows = {r["project"]: r for r in csv.DictReader(open(F3OUT / "hls_results.csv"))}
    f4rows = {r["project"]: r for r in rows}
    out = []
    for key, p4 in FINAL.items():
        p3 = F3FINAL.get(key)
        a, b = f3rows.get(p3), f4rows.get(p4)
        if not a or not b:
            continue
        r = {"top": key[0], "part": key[1], "f3_project": p3, "f4_project": p4}
        for k in ("bram36", "dsp", "lut", "ff", "est_clk_ns", "hls_slack_ns"):
            va, vb = float(a[k]), float(b[k])
            r[f"f3_{k}"], r[f"f4_{k}"] = va, vb
            r[f"delta_{k}"] = round(vb - va, 3)
            if k in ("bram36", "dsp", "lut", "ff") and va:
                r[f"delta_{k}_pct"] = round(100.0 * (vb - va) / va, 1)
        for k in ("bram18k", "dsp", "lut", "ff"):
            r[f"f4_util_{k}_pct"] = b[f"util_{k}_pct"]
        out.append(r)
    return out


def widths() -> list[dict]:
    """Merge the RANGE lines of the three `make range` testbench runs (max over runs per signal)."""
    agg: dict[str, dict] = {}
    for f in sorted((OUT / "range").glob("*.txt")):
        for line in f.read_text().splitlines():
            if not line.startswith("RANGE,"):
                continue
            _, name, s, w, mn, mx, _b, _m, n, ovf = line.split(",")
            a = agg.setdefault(name, {"signal": name, "signed": int(s), "width": int(w), "min": None, "max": None,
                                      "assignments": 0, "overflows": 0, "runs": []})
            if int(n):
                a["min"] = int(mn) if a["min"] is None else min(a["min"], int(mn))
                a["max"] = int(mx) if a["max"] is None else max(a["max"], int(mx))
            a["assignments"] += int(n)
            a["overflows"] += int(ovf)
            a["runs"].append(f.stem)
    rows = []
    for a in agg.values():
        if a["min"] is None:
            continue
        mn, mx = a["min"], a["max"]
        if a["signed"]:
            b = 1
            while not (mn >= -(1 << (b - 1)) and mx <= (1 << (b - 1)) - 1):
                b += 1
        else:
            b = max(1, mx.bit_length())
        a["bits_needed"] = b
        a["margin_bits"] = a["width"] - b
        a["runs"] = "+".join(sorted(set(a["runs"])))
        rows.append(a)
    rows.sort(key=lambda r: (r["signal"].startswith("(anon)"), r["signal"]))
    return rows


def main(argv: list[str]) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    extra, on = [], False  # --extra <dir> [<dir> ...]
    for a in argv:
        if a.startswith("--"):
            on = a == "--extra"
        elif on:
            extra.append(Path(a))
    prjs = sorted(p for p in HLS.glob("prj_*_f4*") if p.is_dir()) + extra
    rows, mods = collect(prjs)
    write_csv(OUT / "hls_results.csv", rows)
    if mods:
        write_csv(OUT / "hls_modules.csv", mods)
    cmp_rows = compare(rows)
    if cmp_rows:
        write_csv(OUT / "f3_vs_f4.csv", cmp_rows)
    w = widths()
    if w:
        write_csv(OUT / "widths.csv", w)
    for r in rows:
        print(f"{r['project']:52s} BRAM36 {r['bram36']:6.1f} ({r['util_bram18k_pct']:5.1f}%) DSP {r['dsp']:4d} "
              f"({r['util_dsp_pct']:5.1f}%) LUT {r['lut']:6d} ({r['util_lut_pct']:5.1f}%) FF {r['ff']:6d} "
              f"est {r['est_clk_ns']:.3f} slack {r['hls_slack_ns']:+.2f} cosim {r.get('cosim_status', '-')} "
              f"impl {r.get('impl_cp_ns', '-')}")


def figure() -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    f3rows = {r["project"]: r for r in csv.DictReader(open(F3OUT / "hls_results.csv"))}
    f4rows = {r["project"]: r for r in csv.DictReader(open(OUT / "hls_results.csv"))}
    parts = list(f3.BOARDS)
    tops = ["snn_infer", "snn_system", "snn_core"]
    res = [("BRAM", "bram18k", "avail_bram18k"), ("DSP", "dsp", "avail_dsp"), ("LUT", "lut", "avail_lut"),
           ("FF", "ff", "avail_ff")]
    colors = ["#4C78A8", "#F58518", "#54A24B", "#B279A2"]
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.2), sharey=True)
    for ax, part in zip(axes, parts):
        x = np.arange(len(tops))
        w = 0.2
        for k, (name, key, av) in enumerate(res):
            v3, v4 = [], []
            for t in tops:
                a, b = f3rows.get(F3FINAL.get((t, part), "")), f4rows.get(FINAL.get((t, part), ""))
                v3.append(100.0 * float(a[key]) / float(a[av]) if a else np.nan)
                v4.append(100.0 * float(b[key]) / float(b[av]) if b else np.nan)
            xs = x + (k - 1.5) * w
            ax.bar(xs, v3, w, color="none", edgecolor=colors[k], hatch="///", lw=0.8,
                   label=f"{name} F3" if part == parts[0] else None)
            bars = ax.bar(xs, v4, w * 0.6, color=colors[k], label=f"{name} F4" if part == parts[0] else None)
            for b_, v in zip(bars, v4):
                if np.isfinite(v):
                    ax.text(b_.get_x() + b_.get_width() / 2, min(v, 235) + 3, f"{v:.0f}", ha="center", va="bottom",
                            fontsize=7, rotation=90)
        ax.axhline(100, color="red", ls="--", lw=1)
        ax.set_xticks(x)
        ax.set_xticklabels([f3.LABEL[t] for t in tops], fontsize=8)
        clk = "10 ns" if part.startswith("xc7") else "5 ns"
        ax.set_title(f"{f3.BOARDS[part][0]} @ {clk}", fontsize=10)
        ax.set_ylim(0, 250)
        ax.grid(axis="y", alpha=0.3)
    axes[0].set_ylabel("HLS csynth utilisation (% of device)")
    axes[0].legend(loc="upper left", fontsize=7, ncol=2)
    fig.suptitle("F3 (hatched outline, int32/int64 C types) vs F4 (solid, ap_int widths) -- Vitis HLS 2026.1 csynth "
                 "estimates; red dashed = 100 %", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "fig_utilisation.png", dpi=150)
    print("wrote", OUT / "fig_utilisation.png")


if __name__ == "__main__":
    if sys.argv[1:] == ["--figure"]:
        figure()
    else:
        main(sys.argv[1:])
