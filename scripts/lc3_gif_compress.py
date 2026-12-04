"""Shrink the L-C3 GIFs (scripts/lc3_figures.py) in place with L-C's shrink() (scripts/lc_gif_compress.py).
Run: .venv/bin/python scripts/lc3_gif_compress.py
"""
import glob
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import lc_gif_compress as G  # noqa: E402

FIG = os.path.join(ROOT, "archive", "LC3_speed_tracking", "figures")
G.SWATCH = ["#f47230", "#00b894", "#257de0", "#e0257d", "#b07c00"]     # lc3_figures.COL: b, c, n, x_s2a, g

if __name__ == "__main__":
    for p in sorted(glob.glob(os.path.join(FIG, "*.gif"))):
        if os.path.getsize(p) <= 400_000:
            continue
        five = "5arms" in os.path.basename(p)
        G.shrink(p, step=3, scale=0.62 if five else 0.72, colors=64)
