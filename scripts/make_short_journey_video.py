"""Short (~2.5 min, 720p) thesis-journey video built from archived GIFs/figures.

Numbers in the captions are the audited ones (docs/THESIS_DIARY.md after the 2026-12-08
audit, X1/X2 READMEs). Output is an mp4 that must NOT be committed (repo rule: no mp4);
default location media/ is git-ignored.

Usage:  python scripts/make_short_journey_video.py [--out media/thesis_journey_short.mp4]
"""
from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageSequence

ROOT = Path(__file__).resolve().parents[1]
W, H, FPS = 1280, 720, 15
MIN_READ_S = 7.0  # minimum on-screen time per clip (whole loops are added to reach it)
BG = (16, 20, 28)
FG = (235, 238, 245)
ACC = (110, 190, 255)
DIM = (150, 160, 175)

# (kind, path or None, date, title, caption lines, seconds)
SCENES = [
    ("card", None, "", "Neuromorphic control for a Go2 quadruped",
     ["Spiking navigator + spiking walker, online adaptation, memristive devices, FPGA",
      "Thesis journey, July - December 2026"], 4),
    ("gif", "archive/D2_go2_rl_go2model/walk.gif", "Jul 2026", "Platform: Go2 in MuJoCo",
     ["PPO velocity-tracking walker on the real Go2 model (200M steps).",
      "The navigator outputs [vx, vy, w]; the walker turns them into steps."], 7),
    ("gif", "archive/L5_energy/sparse_t5_v3_walk.gif", "Jul 2026", "First walking spiking Go2",
     ["Direct PPO of a spiking actor crouched; distillation + DAgger from the MLP walks.",
      "Lesson that stuck: watch the robot, don't trust the reward."], 8),
    ("gif", "archive/P1_powered_retest/learning_curves_sensor_0.2_P1core.gif", "Sep - Nov 2026",
     "Plasticity under rigour",
     ["At 10 seeds R-STDP no longer beats the frozen SNN (the pilot's 30% was luck).",
      "Powered P1: e-prop +10.1 pts under LiDAR dropout on the older, weaker nets."], 8),
    ("gif", "archive/T1_teacher_v2/compare_seed1013.gif", "Nov 2026", "A better teacher",
     ["Velocity-aware sampling MPC predicts moving obstacles: 98/100 success.",
      "It becomes the teacher for the next spiking student."], 7),
    ("gif", "archive/T2_student_v2/s5_dagger/s5_dagger.gif", "Nov 2026", "SNN v2: the gap closed",
     ["Direct input + membrane readout + sigma-delta LiDAR events + SNN-driven DAgger.",
      "80.9% success (MLP 81.3%) at 881 nJ per decision."], 8),
    ("gif", "archive/P3_adaptation/gif_e1_ep1_vs_ep30_31003_net2.gif", "Nov 2026",
     "On a strong net, learning rules do nothing",
     ["e-prop / R-STDP: no gain on trap maps or any shift. Threshold adaptation: traps +19.9,",
      "but ~60% of that is deadlock escape (BL control). Best-case replay shown."], 9),
    ("gif", "archive/DA_device_plasticity/grid_t1/retention.gif", "Nov - Dec 2026",
     "Learning on memristive devices",
     ["32-level devices keep ~91% of the e-prop gain, 16-level only ~24%;",
      "accumulate-then-write rescues 16-level devices to ~95%."], 8),
    ("gif", "archive/L9_mujoco_spiking_walker/figures/ho_fwd0.6.gif", "Nov 2026",
     "Sparse spiking walker in the navigator's simulator",
     ["PopSAN T=2 with carry, firing penalty: 0/420 held-out falls,",
      "26.3 nJ per step (4.8x below the int8 MLP student)."], 8),
    ("gif", "archive/LC_full_stack/figures/lc_4arms_net0_seed14000.gif", "Dec 2026",
     "Full spiking stack",
     ["SNN v2 navigator commanding the spiking walker: -65% energy per metre,",
      "but -5.9 pts success vs the teacher stack (turning lag)."], 8),
    ("gif", "archive/AV_avoidability/gifs/crowd_G1_seed53000_ep0.gif", "Dec 2026",
     "Open problem: moving obstacles",
     ["The MPC teacher threads the movers; the SNN student gets hit.",
      "72-96% of moving collisions are avoidable: an imitation-fidelity gap."], 8),
    ("gif", "archive/RTMA_v2_heavy/gifs/gif_01_lidar_yaw_45_ood.gif", "Dec 2026",
     "Spiking RMA: adapt without writing weights",
     ["All SNN v2 weights frozen; a spiking estimator on reafference signals: +15.5 pts mean",
      "over 13 shifts. Acts partly via hand-designed LiDAR re-alignment. Best-case clip."], 9),
    ("gif", "archive/X2_pathwayA_controls/gifs/weak_FR_0.5_rescue.gif", "Dec 2026",
     "Locomotion adapters, checked honestly",
     ["Weak-leg failures cut ~19 pts, but a one-line heuristic gets 77% of the oracle gain",
      "and a fixed stiffness boost 64%: credit goes to the hand-designed compensator."], 9),
    ("img", "archive/F2_plasticity_engine/fig_datapath.png", "Nov - Dec 2026", "Towards the FPGA",
     ["int8 SNN v2 = float in closed loop (-0.4 pts, equivalent).",
      "HLS plasticity engine bit-exact over 12,781 decisions in C-sim; synthesis is next."], 7),
    ("card", None, "", "Where it stands",
     ["Sparse spiking control is cheap: navigator 881 nJ/decision, walker 26 nJ/step.",
      "Online synaptic plasticity does not help a strong net; adaptation comes from",
      "low-dimensional neuron modulation + designed compensation, audited with controls.",
      "Next: FPGA synthesis, fair CNN / heuristic baselines, moving-obstacle gap."], 8),
]


def font(size, bold=False):
    names = ["segoeuib.ttf", "arialbd.ttf", "DejaVuSans-Bold.ttf"] if bold else \
            ["segoeui.ttf", "arial.ttf", "DejaVuSans.ttf"]
    for n in names:
        try:
            return ImageFont.truetype(n, size)
        except OSError:
            continue
    return ImageFont.load_default()


F_TITLE, F_CAP, F_DATE, F_BIG = font(38, True), font(26), font(22, True), font(52, True)


def load_frames(path: Path):
    im = Image.open(path)
    if getattr(im, "n_frames", 1) == 1:
        return [im.convert("RGB")], [1000]
    frames, durs = [], []
    for fr in ImageSequence.Iterator(im):
        frames.append(fr.convert("RGB"))
        durs.append(max(int(fr.info.get("duration", 100) or 100), 20))
    return frames, durs


def fit(img: Image.Image, box_w, box_h):
    s = min(box_w / img.width, box_h / img.height)
    return img.resize((max(1, int(img.width * s)), max(1, int(img.height * s))), Image.LANCZOS)


def base(date, title, lines):
    c = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(c)
    if date:
        d.text((40, 24), date, font=F_DATE, fill=ACC)
    d.text((40, 52), title, font=F_TITLE, fill=FG)
    y = H - 30 - 36 * len(lines)
    for ln in lines:
        d.text((40, y), ln, font=F_CAP, fill=FG)
        y += 36
    return c, (40, 112, W - 40, H - 46 - 36 * len(lines))


def card(title, lines):
    c = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(c)
    tw = d.textlength(title, font=F_BIG)
    d.text(((W - tw) / 2, 230), title, font=F_BIG, fill=FG)
    y = 330
    for ln in lines:
        lw = d.textlength(ln, font=F_CAP)
        d.text(((W - lw) / 2, y), ln, font=F_CAP, fill=DIM if y > 330 else ACC)
        y += 40
    return c


def scene_frames(kind, path, date, title, lines, secs):
    if kind == "card":
        fr = np.asarray(card(title, lines))
        return [fr] * int(secs * FPS)
    frames, durs = load_frames(ROOT / path)
    canvas, (x0, y0, x1, y1) = base(date, title, lines)
    fitted = [fit(f, x1 - x0, y1 - y0) for f in frames]
    t_cum = np.cumsum(durs) / 1000.0
    total = t_cum[-1]
    if len(frames) > 1:
        # Play every clip whole: an integer number of complete loops, at least once, and long
        # enough (>= MIN_READ_S) to read the caption. Never cut a clip mid-play.
        loops = max(1, int(np.ceil(MIN_READ_S / total)))
        n_out = int(round(loops * total * FPS))
    else:
        n_out = int(secs * FPS)
    out = []
    for k in range(n_out):
        t = (k / FPS) % total
        i = int(np.searchsorted(t_cum, t, side="right"))
        g = fitted[min(i, len(fitted) - 1)]
        c = canvas.copy()
        c.paste(g, (x0 + (x1 - x0 - g.width) // 2, y0 + (y1 - y0 - g.height) // 2))
        out.append(np.asarray(c))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="media/thesis_journey_short.mp4")
    args = ap.parse_args()
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    cmd = [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "slow",
           "-crf", "26", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out)]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)
    total = 0
    for sc in SCENES:
        for fr in scene_frames(*sc):
            p.stdin.write(fr.tobytes())
            total += 1
    p.stdin.close()
    p.wait()
    print(f"wrote {out} ({total / FPS:.1f} s, {out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
