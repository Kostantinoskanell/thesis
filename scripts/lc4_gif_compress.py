"""Shrink the L-C4 GIFs (scripts/lc4_figures.py) in place with L-C's shrink() (scripts/lc_gif_compress.py).
Run: .venv/bin/python scripts/lc4_gif_compress.py
"""
import glob
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import lc_gif_compress as G  # noqa: E402

FIG = os.path.join(ROOT, "archive", "LC4_turn_tracking", "figures")
G.SWATCH = ["#f47230", "#00b894", "#7b3fe4", "#257de0"]     # lc4_figures.COL: b, c, e, y

if __name__ == "__main__":
    for p in sorted(glob.glob(os.path.join(FIG, "*.gif"))):
        if os.path.getsize(p) > 400_000:
            G.shrink(p, step=2 if "chase" in p else 3, scale=0.72, colors=64)
