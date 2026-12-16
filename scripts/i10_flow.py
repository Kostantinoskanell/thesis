"""I10 hardware flow driver (archive/I10_activity_power/PLAN.md): Vivado OOC implementation of an HLS IP, post-route
functional (netlist) simulation in xsim with SAIF logging, activity-annotated report_power, report parsing.
Idempotent per stage (a stage is skipped when its output exists); everything is built under $I10_BUILD (outside the
repo); logs in $I10_BUILD/logs.

  python scripts/i10_flow.py D1 [--stages impl,sim,power,parse] [--frames 64]
Designs: D1 = sstar_core I10_MODE 0 (clock-driven), D2 = mode 1 (event-driven skip), D2b = mode 2 (predicated),
D3 = dense_core. The HLS projects must exist: fpga/hls/i10/run_hls_i10.sh <top> <mode> csim,csynth.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
B = os.environ.get("I10_BUILD", "C:/Users/hapos/i10_build")
VIV = "C:/AMDDesignTools/2026.1/Vivado/bin"
HERE = os.path.join(ROOT, "fpga", "hls", "i10").replace("\\", "/")
RES = os.path.join(ROOT, "archive", "I10_activity_power", "results")
DESIGNS = {
    "D1": dict(top="sstar_core", prj="prj_sstar_core_m0", net="sstar", out_words=25, p_words=47332),
    "D2": dict(top="sstar_core", prj="prj_sstar_core_m1", net="sstar", out_words=25, p_words=47332),
    "D2b": dict(top="sstar_core", prj="prj_sstar_core_m2", net="sstar", out_words=25, p_words=47332),
    "D3": dict(top="dense_core", prj="prj_dense_core_m0", net="dense", out_words=20, p_words=None),
    # PLAN_A1 (descriptive): D2's routed design on faulted / flat-healthy walking traces
    "D2_flat": dict(top="sstar_core", prj="prj_sstar_core_m1", net="sstar", out_words=25, impl="D2", tv="window_flat"),
    "D2_ice": dict(top="sstar_core", prj="prj_sstar_core_m1", net="sstar", out_words=25, impl="D2", tv="window_ice"),
    "D2_weakRL": dict(top="sstar_core", prj="prj_sstar_core_m1", net="sstar", out_words=25, impl="D2",
                      tv="window_weakRL"),
}
PART, CLK = "xc7z020clg400-1", 10


def log(msg):
    print(f"[{time.strftime('%m-%d %H:%M:%S')}] {msg}", flush=True)


def run(cmd, cwd, logfile):
    log(f"run in {cwd}: {' '.join(cmd)[:200]}")
    with open(logfile, "a") as f:
        f.write(f"\n=== {time.ctime()} {' '.join(cmd)}\n")
        f.flush()
        r = subprocess.run(cmd, cwd=cwd, stdout=f, stderr=subprocess.STDOUT, shell=False)
    if r.returncode != 0:
        raise RuntimeError(f"command failed ({r.returncode}), see {logfile}")


def bat(name):
    return os.path.join(VIV, name + ".bat")


def impl(d, D):
    out = f"{B}/impl/{d}"
    if os.path.exists(f"{out}/netlist_funcsim.v") and os.path.exists(f"{out}/routed.dcp"):
        log(f"{d} impl exists"); return
    os.makedirs(out, exist_ok=True)
    vdir = f"{B}/hls/{D['prj']}/sol/syn/verilog"
    assert os.path.isdir(vdir), vdir
    run([bat("vivado"), "-mode", "batch", "-nojournal", "-log", f"{out}/vivado_impl.log", "-source",
         f"{HERE}/i10_impl.tcl", "-tclargs", vdir, D["top"], PART, str(CLK), out], out, f"{B}/logs/{d}_impl.out")


def sim(d, D, frames):
    out = f"{B}/sim/{d}"
    if os.path.exists(f"{out}/idle.saif") and os.path.exists(f"{out}/xsim_run.log"):
        log(f"{d} sim exists"); return
    os.makedirs(out, exist_ok=True)
    tv = f"{B}/tv/{D['net']}/{D.get('tv', 'window')}"
    imp = D.get("impl", d)
    meta = dict(l.split() for l in open(f"{tv}/meta.txt"))
    pw = int(meta["params_words"])
    nf = int(meta["frames"])
    with open(f"{out}/tb_top.sv", "w") as f:
        f.write(f"""`timescale 1ns / 1ps
module tb_top;
    tb_i10 #(.TV("{tv}"), .P_WORDS({pw}), .N_FRAMES({nf}), .OUT_WORDS({D['out_words']}), .MAX_FRAMES({frames})) u();
endmodule
""")
    with open(f"{out}/saif.tcl", "w") as f:
        f.write("""run -all
open_saif win.saif
log_saif [get_objects -r /tb_top/u/dut/*]
run -all
close_saif
open_saif idle.saif
log_saif [get_objects -r /tb_top/u/dut/*]
run -all
close_saif
quit
""")
    lg = f"{B}/logs/{d}_sim.out"
    defs = ["-d", "I10_DENSE"] if D["net"] == "dense" else []
    run([bat("xvlog"), f"{B}/impl/{imp}/netlist_funcsim.v", "C:/AMDDesignTools/2026.1/Vivado/data/verilog/src/glbl.v"], out, lg)
    run([bat("xvlog"), "-sv", *defs, f"{HERE}/tb_i10.sv", "tb_top.sv"], out, lg)
    run([bat("xelab"), "-L", "unisims_ver", "-L", "secureip", "-O3", "--relax", "-debug", "typical", "-s", "snap", "tb_top", "glbl"],
        out, lg)
    run([bat("xsim"), "snap", "-tclbatch", "saif.tcl", "-log", "xsim_run.log"], out, lg)
    txt = open(f"{out}/xsim_run.log", errors="replace").read()
    ok = re.search(r"I10TB WINDOW frames \d+ .* mismatching_words 0 mismatching_frames 0", txt) is not None
    if not ok or "ERROR:" in txt or not os.path.exists(f"{out}/idle.saif"):
        os.replace(f"{out}/xsim_run.log", f"{out}/xsim_run_failed.log")
        raise RuntimeError(f"{d}: netlist simulation failed / not bit-exact / no SAIF, see {out}/xsim_run_failed.log")


def power(d, imp):
    out = f"{B}/sim/{d}"
    pre = f"{B}/power/{d}"
    if os.path.exists(pre + "_idle.rpt"):
        log(f"{d} power exists"); return
    os.makedirs(f"{B}/power", exist_ok=True)
    run([bat("vivado"), "-mode", "batch", "-nojournal", "-log", f"{pre}_vivado.log", "-source", f"{HERE}/i10_power.tcl",
         "-tclargs", f"{B}/impl/{imp}/routed.dcp", "tb_top/u/dut", pre, f"win@{out}/win.saif", f"idle@{out}/idle.saif"],
        f"{B}/power", f"{B}/logs/{d}_power.out")


# ------------------------------------------------------------------------------------------------- parsing
def parse_power(path):
    txt = open(path, encoding="utf-8", errors="replace").read()
    def num(label):
        m = re.search(r"\|\s*" + re.escape(label) + r"\s*\|\s*([0-9.<>]+)", txt)
        if not m:
            return None
        v = m.group(1).replace("<", "")
        try:
            return float(v)
        except ValueError:
            return None
    mw = "Dynamic (mW)" in txt
    sc = 1e-3 if mw else 1.0
    u = "mW" if mw else "W"
    out = {k: (num(k.replace("(W)", f"({u})")) or 0.0) * sc for k in ("Total On-Chip Power (W)", "Dynamic (W)", "Device Static (W)")}
    m = re.search(r"\|\s*Confidence Level\s*\|\s*(\w+)", txt)
    out["confidence"] = m.group(1) if m else None
    # on-chip components table: | Clocks | 0.012 | 3 | ...
    comp = {}
    for name in ("Clocks", "Slice Logic", "Signals", "Block RAM", "DSPs", "LUT as Logic", "Register", "LUT as Distributed RAM",
                 "CARRY4", "F7/F8 Muxes", "Static Power", "Others", "LUT as Shift Register"):
        m = re.search(r"\|\s*" + re.escape(name) + r"\s*\|\s*([0-9.<]+)\s*\|", txt)
        if m:
            try:
                comp[name] = float(m.group(1).replace("<", "")) * sc
            except ValueError:
                pass
    out["components"] = comp
    # user-specified activity coverage
    for lab in ("Design Nets Matched", "Clock nodes activity", "I/O nodes activity",
                "Internal nodes activity"):
        m = re.search(r"\|\s*" + re.escape(lab) + r"\s*\|\s*([^|\n]+)", txt)
        if m:
            out[lab] = " ".join(m.group(1).split())
    return out


def parse_sim(path):
    txt = open(path, encoding="utf-8", errors="replace").read()
    m = re.search(r"I10TB WINDOW frames (\d+) cycles (\d+) mean_latency ([0-9.]+) min (\d+) max (\d+) "
                  r"mismatching_words (\d+) mismatching_frames (\d+)", txt)
    lats = [int(x) for x in re.findall(r"I10TB frame \d+ latency (\d+)", txt)]
    ld = re.search(r"I10TB LOAD done: (\d+) cycles", txt)
    if not m:
        return dict(ok=False)
    return dict(ok=int(m.group(6)) == 0 and int(m.group(7)) == 0, frames=int(m.group(1)), window_cycles=int(m.group(2)),
                mean_latency=float(m.group(3)), min_latency=int(m.group(4)), max_latency=int(m.group(5)),
                mismatching_words=int(m.group(6)), mismatching_frames=int(m.group(7)), latencies=lats,
                load_cycles=int(ld.group(1)) if ld else None)


def parse_util(path):
    txt = open(path, encoding="utf-8", errors="replace").read()
    out = {}
    for lab in ("Slice LUTs", "LUT as Logic", "LUT as Memory", "Slice Registers", "Block RAM Tile", "RAMB36/FIFO",
                "RAMB18", "DSPs"):
        m = re.search(r"\|\s*" + re.escape(lab) + r"\*?\s*\|\s*([0-9.]+)\s*\|", txt)
        if m:
            out[lab] = float(m.group(1))
    return out


def parse_timing(path):
    txt = open(path, encoding="utf-8", errors="replace").read()
    m = re.search(r"WNS\(ns\)\s+TNS\(ns\).*?\n\s*-+.*?\n\s*([-0-9.]+)\s+([-0-9.]+)", txt, re.S)
    met = "All user specified timing constraints are met" in txt
    return dict(wns_ns=float(m.group(1)) if m else None, met=met)


def parse(d, D):
    res = dict(design=d, top=D["top"], prj=D["prj"], part=PART, clk_ns=CLK)
    imp = D.get("impl", d)
    res["impl"], res["tv"] = imp, D.get("tv", "window")
    res["util"] = parse_util(f"{B}/impl/{imp}/util.rpt")
    res["timing"] = parse_timing(f"{B}/impl/{imp}/timing.rpt")
    pv = f"{B}/power/{d}_vectorless.rpt"
    res["power_vectorless"] = parse_power(pv if os.path.exists(pv) else f"{B}/impl/{imp}/power_vectorless.rpt")
    res["sim"] = parse_sim(f"{B}/sim/{d}/xsim_run.log")
    for w in ("win", "idle"):
        p = f"{B}/power/{d}_{w}.rpt"
        if os.path.exists(p):
            res[f"power_{w}"] = parse_power(p)
    if "power_win" in res and res["sim"].get("ok"):
        P = res["power_win"]["Dynamic (W)"]
        L = res["sim"]["mean_latency"] * CLK * 1e-9
        res["E_step_J"] = P * L
        res["E_step_uJ"] = P * L * 1e6
        if "power_idle" in res:
            Pi = res["power_idle"]["Dynamic (W)"]
            res["E_period_nogate_uJ"] = (P * L + Pi * (0.02 - L)) * 1e6
    os.makedirs(RES, exist_ok=True)
    json.dump(res, open(f"{RES}/flow_{d}.json", "w"), indent=1)
    log(json.dumps({k: v for k, v in res.items() if k not in ("sim",)}, indent=1)[:3000])
    log(json.dumps({k: v for k, v in res["sim"].items() if k != "latencies"}))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("design", choices=list(DESIGNS))
    ap.add_argument("--stages", default="impl,sim,power,parse")
    ap.add_argument("--frames", type=int, default=0, help="0 = all window frames")
    a = ap.parse_args()
    D = DESIGNS[a.design]
    os.makedirs(f"{B}/logs", exist_ok=True)
    st = a.stages.split(",")
    t0 = time.time()
    if "impl" in st:
        impl(a.design, D)
    if "sim" in st:
        sim(a.design, D, a.frames)
    if "power" in st:
        power(a.design, D.get("impl", a.design))
    if "parse" in st:
        parse(a.design, D)
    log(f"{a.design} done in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
