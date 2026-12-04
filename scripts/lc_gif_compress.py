"""Shrink the L-C GIFs written by scripts/lc_figures.py to < 400 KB (archive rule), in place.

Keeps every `--step`-th frame (frame duration scaled so playback speed is unchanged), always keeps the
last frame + hold, downsizes by `--scale`, and quantises to one shared adaptive palette.
Run: .venv/bin/python scripts/lc_gif_compress.py   (after lc_figures.py)
"""
import argparse
import os

import numpy as np
from PIL import Image, ImageSequence

FIG = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "archive", "LC_full_stack", "figures")
SWATCH = ["#257de0", "#f47230", "#00b894", "#b07c00"]     # arms a, b, c, d (lc_figures.COL)
JOBS = {"lc_fullstack_net0_seed14000.gif": dict(step=3, scale=0.72, colors=64),
        "lc_4arms_net0_seed14000.gif": dict(step=2, scale=1.0, colors=64)}


def shrink(path, step, scale, colors, limit=400_000):
    im = Image.open(path)
    dur = im.info.get("duration", 120)
    fr = [f.convert("RGB") for f in ImageSequence.Iterator(im)]
    if len(fr) <= 1:
        return
    keep = fr[::step]
    if keep[-1] is not fr[-1]:
        keep.append(fr[-1])
    w, h = int(fr[0].width * scale), int(fr[0].height * scale)
    keep = [f.resize((w, h), Image.LANCZOS) for f in keep]
    # shared palette from a mosaic of sampled frames
    sample = keep[:: max(1, len(keep) // 12)]
    # + a swatch of the arm trail colours (lc_figures.COL) so the shared palette cannot drop them
    sw = np.zeros((h * 2, w, 3), np.uint8)
    for j, c in enumerate(SWATCH):
        sw[:, j * w // len(SWATCH):(j + 1) * w // len(SWATCH)] = [int(c[i:i + 2], 16) for i in (1, 3, 5)]
    # the trails' rendered (lit) colours: pixels that differ between the first and the last frame, tiled
    a0, a1 = np.asarray(keep[0]).astype(int), np.asarray(keep[-1])
    px = a1[np.abs(a1 - a0).sum(-1) > 60]
    trail = np.resize(px if len(px) else a1.reshape(-1, 3), (h, w, 3)).astype(np.uint8)
    mosaic = Image.fromarray(np.concatenate([np.asarray(f) for f in sample] + [trail] * 8 + [sw], axis=0))
    pal = mosaic.quantize(colors=colors, method=Image.FASTOCTREE)
    q = [f.quantize(palette=pal, dither=Image.NONE) for f in keep]
    hold = [q[-1]] * 4
    out = q + hold
    out[0].save(path, save_all=True, append_images=out[1:], duration=dur * step, loop=0, optimize=True)
    size = os.path.getsize(path)
    print(f"{os.path.basename(path)}: {len(fr)} -> {len(out)} frames, {w}x{h}, {size / 1e3:.0f} KB")
    if size > limit:
        print("  WARNING: still above the limit")


def main():
    ap = argparse.ArgumentParser()
    ap.parse_args()
    for name, kw in JOBS.items():
        shrink(os.path.join(FIG, name), **kw)


if __name__ == "__main__":
    main()
