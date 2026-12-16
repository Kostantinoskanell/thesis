"""I10: copy the text reports (not checkpoints, netlists, SAIFs or weights) from the scratch build dir into the archive.

  python scripts/i10_collect_reports.py   -> archive/I10_activity_power/reports/{hls,impl,power,sim,logs}/
"""
from __future__ import annotations

import glob
import os
import shutil

B = "C:/Users/hapos/i10_build"
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = os.path.join(ROOT, "archive", "I10_activity_power", "reports")
PRJ = {"prj_sstar_core_m0": "D1", "prj_sstar_core_m1": "D2", "prj_sstar_core_m2": "D2b", "prj_dense_core_m0": "D3"}


def cp(src, dst):
    if os.path.exists(src):
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copyfile(src, dst)
        return 1
    return 0


def main():
    n = 0
    for prj, d in PRJ.items():
        top = "dense_core" if "dense" in prj else "sstar_core"
        n += cp(f"{B}/hls/{prj}/sol/syn/report/{top}_csynth.rpt", f"{R}/hls/{d}_{top}_csynth.rpt")
        n += cp(f"{B}/hls/{prj}/sol/csim/report/{top}_csim.log", f"{R}/hls/{d}_{top}_csim.log")
        n += cp(f"{B}/logs/hls_{prj}_csim-csynth.log", f"{R}/logs/hls_{prj}_csim-csynth.log")
    for d in ["D1", "D2", "D2b", "D3"]:
        for f in ["util.rpt", "util_hier.rpt", "timing.rpt", "power_vectorless.rpt"]:
            n += cp(f"{B}/impl/{d}/{f}", f"{R}/impl/{d}_{f}")
    for f in glob.glob(f"{B}/power/*.rpt"):
        n += cp(f, f"{R}/power/{os.path.basename(f)}")
    for d in sorted(os.listdir(f"{B}/sim")):
        n += cp(f"{B}/sim/{d}/xsim_run.log", f"{R}/sim/{d}_xsim_run.log")
        n += cp(f"{B}/sim/{d}/xsim_run_failed.log", f"{R}/sim/{d}_xsim_run_failed.log")
    for f in glob.glob(f"{B}/logs/*"):
        b = os.path.basename(f)
        if b.startswith(("flow_", "regression_", "collect_", "dense_train")):
            n += cp(f, f"{R}/logs/{b}")
    print(f"copied {n} files to {R}")


if __name__ == "__main__":
    main()
