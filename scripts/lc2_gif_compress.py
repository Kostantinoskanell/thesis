"""Shrink the L-C2 GIFs (scripts/lc2_figures.py) to < 400 KB in place, with L-C's shrink() (lc_gif_compress.py).
Run: .venv/bin/python scripts/lc2_gif_compress.py
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import lc_gif_compress as G  # noqa: E402

FIG = os.path.join(ROOT, "archive", "LC2_closed_loop_dagger", "figures")
G.SWATCH = ["#f47230", "#00b894", "#7b3fe4"]          # lc2_figures.COL: teacher, t2c_sp, LC2
JOBS = {"lc2_fullstack_net0_seed86000.gif": dict(step=3, scale=0.72, colors=64),
        "lc2_3arms_net0_seed86000.gif": dict(step=3, scale=0.8, colors=64)}

if __name__ == "__main__":
    for name, kw in JOBS.items():
        G.shrink(os.path.join(FIG, name), **kw)
