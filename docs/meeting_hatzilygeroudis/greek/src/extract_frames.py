"""Extract representative frames / frame strips from archive GIFs and downscale archive PNGs
into docs/meeting_hatzilygeroudis/greek/figs/ for the Greek paper (paper_el.tex).

Run from the repo root:
    python docs/meeting_hatzilygeroudis/greek/src/extract_frames.py
Read-only on archive/; writes only into the greek/figs folder.
"""
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[4]
ARCH = ROOT / "archive"
OUT = Path(__file__).resolve().parents[1] / "figs"
OUT.mkdir(parents=True, exist_ok=True)

MAX_W = 1600  # px, keeps the PDF small


def frame(gif, idx):
    im = Image.open(gif)
    idx = min(idx, im.n_frames - 1)
    im.seek(idx)
    return im.convert("RGB")


def strip(gif, fracs, out, vertical=True, pad=4):
    """Stack frames at fractions of the GIF length (vertically for wide GIFs)."""
    im = Image.open(gif)
    n = im.n_frames
    frames = [frame(gif, int(round(f * (n - 1)))) for f in fracs]
    w, h = frames[0].size
    if vertical:
        canvas = Image.new("RGB", (w, len(frames) * h + pad * (len(frames) - 1)), "white")
        for i, fr in enumerate(frames):
            canvas.paste(fr, (0, i * (h + pad)))
    else:
        canvas = Image.new("RGB", (len(frames) * w + pad * (len(frames) - 1), h), "white")
        for i, fr in enumerate(frames):
            canvas.paste(fr, (i * (w + pad), 0))
    save(canvas, out)


def save(im, out):
    if im.width > MAX_W:
        im = im.resize((MAX_W, int(im.height * MAX_W / im.width)), Image.LANCZOS)
    im.save(OUT / out, optimize=True)
    print(out, im.size)


def png(src, out, crop=None):
    im = Image.open(ARCH / src).convert("RGB")
    if crop:
        im = im.crop(crop)
    save(im, out)


# --- GIF frame strips -----------------------------------------------------------------
strip(ARCH / "L9_mujoco_spiking_walker/figures/ho_fwd0.6.gif", [0.2, 0.55, 0.9], "strip_walk_l9.png")
strip(ARCH / "L9c_device_walker/figures/dppo_vs_dq16_L16s2d5_chip4_fwd0.6.gif", [0.05, 0.35, 0.7], "strip_device_fall.png")
strip(ARCH / "LB_weak_leg/gifs/rl06_latL_all_fall_s0_b0_e16.gif", [0.1, 0.5, 0.95], "strip_weakleg_fall.png")
strip(ARCH / "AV_avoidability/gifs/crowd_G1_seed53000_ep0.gif", [0.3, 1.0], "strip_av_crowd.png")
strip(ARCH / "LRTMA_locomotion/gifs/gif_04_mid_stride_injury.gif", [0.6], "frame_lrtma_midstride.png")

# --- archive PNGs (downscaled copies) ---------------------------------------------------
png("X3_nav_heuristic_control/figures/fig_forest.png", "x3_forest.png")
png("LC_full_stack/figures/fig_success_energy.png", "lc_success_energy.png")
png("DA2_accumulate_write/fig_retention_da2.png", "da2_retention.png")
png("HR_headroom/fig_hr_ceiling.png", "hr_ceiling_left.png", crop=(0, 0, 975, 806))
png("F2_plasticity_engine/fig_datapath.png", "f2_datapath.png")
png("L4_gait_check/fig_gait_diagnostic.png", "l4_bellyflop.png")
png("P1_go2_mujoco/stand.png", "go2_stand.png")
