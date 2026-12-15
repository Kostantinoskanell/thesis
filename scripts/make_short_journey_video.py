"""Short (~3.5 min, 1080p, H.264, 25 fps) thesis-journey video built from archived GIFs/figures/clips.

Numbers in the captions are the audited ones (docs/THESIS_DIARY.md after the 2026-12-08
audit, X1/X2 READMEs; 15 Dec update: F5, T1, LC5 READMEs). Output is an mp4 that must NOT be
committed (repo rule: no mp4); default location media/ is git-ignored.

15 Dec update: 1080p (layout in 1280x720 logical units, scaled by K = 1.5), the LC5 favourite clips
(media/hq_clips/*.mp4, each played once, whole), the T1 stairs side-by-side, and one FPGA card (F5 fit)
replacing the 3 Dec "synthesis is next" card. Frames are generated lazily (memory at 1080p).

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
K = 1.5
W, H, FPS = 1920, 1080, 25
MIN_READ_S = 7.0  # minimum on-screen time per clip (whole loops are added to reach it)
BG = (16, 20, 28)
FG = (235, 238, 245)
ACC = (110, 190, 255)
DIM = (150, 160, 175)


def s(v):
    return int(round(v * K))


# (kind, path or None, date, title, caption lines, seconds[, crop fraction of image height])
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
    ("img", "archive/F5_walker_fpga/fig_utilisation.png", "12 - 13 Dec 2026", "FPGA: the whole spiking stack synthesised",
     ["Navigator, walker and adapter are bit-exact HLS blocks; Vivado post-route on a Zynq-7020, no board yet.",
      "Inference stack 139/140 BRAM36 (no room left for DMA); with on-chip learning only the KV260 fits."], 9, 0.94),
    ("gif", "archive/T1_terrain_walker/t1s/final_gifs/sbs_teacher_vs_Sstar_stairs_up_10.gif", "15 Dec 2026",
     "A spiking walker on stairs",
     ["MLP teacher (left) and the DAgger-distilled spiking student S* (right) climb 10 cm stairs: 96/96.",
      "Fails on 20 cm+ stairs (teacher too) and gaps; PPO fine-tuning made it worse."], 7),
    ("video", "media/hq_clips/fav1_dodge_sstar_s170010.mp4", "15 Dec 2026",
     "Both layers spiking: dodging a crossing mover",
     ["SNN v2 navigator picks forward/turn commands 25x/s; the spiking walker S* turns them into steps.",
      "A mover crosses at ~4 s: the navigator turns away and arcs to the goal. Full stack: 80.8% success."], 0),
    ("video", "media/hq_clips/fav2_pass_sstar_s170039.mp4", "15 Dec 2026",
     "Slipping past a mover",
     ["A mover drifts into the corridor; S* is fast enough to squeeze past with a small jog (~7.9 s).",
      "Timing more than a dodge (selected clip)."], 0),
    ("video", "media/hq_clips/fav2b_hit_l9_s170039.mp4", "15 Dec 2026",
     "Same episode, old flat-ground walker: hit",
     ["The slower L9-recipe walker arrives when the mover fills the gap: hit at 7.68 s.",
      "Moving collisions: S* 14.5% vs L9 19.7%; the navigator's own mover gap remains."], 0),
    ("card", None, "", "Where it stands",
     ["Both layers spiking: SNN v2 + spiking terrain walker reach 80.8%, level with the MLP teacher walker.",
      "Cheap in compute (analytic): navigator 881 nJ/decision, terrain walker 329 nJ/step.",
      "Online synaptic plasticity does not help a strong net; adaptation comes mostly from designed compensation.",
      "Next (in progress): LiDAR-only MPC teacher, spiking range forecaster, yaw wobble, FPGA activity power."], 9),
]


def font(size, bold=False):
    names = ["segoeuib.ttf", "arialbd.ttf", "DejaVuSans-Bold.ttf"] if bold else \
            ["segoeui.ttf", "arial.ttf", "DejaVuSans.ttf"]
    for n in names:
        try:
            return ImageFont.truetype(n, s(size))
        except OSError:
            continue
    return ImageFont.load_default()


F_TITLE, F_CAP, F_DATE, F_BIG = font(38, True), font(26), font(22, True), font(52, True)
F_CAP_S = font(22)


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
    sc = min(box_w / img.width, box_h / img.height)
    return img.resize((max(1, int(img.width * sc)), max(1, int(img.height * sc))), Image.LANCZOS)


def cap_font(d, lines):
    """Caption font: 26 (logical) unless a line would overflow, then 22."""
    if all(d.textlength(ln, font=F_CAP) <= W - s(80) for ln in lines):
        return F_CAP
    if not all(d.textlength(ln, font=F_CAP_S) <= W - s(80) for ln in lines):
        print("WARNING caption overflow:", lines)
    return F_CAP_S


def base(date, title, lines):
    c = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(c)
    if date:
        d.text((s(40), s(24)), date, font=F_DATE, fill=ACC)
    d.text((s(40), s(52)), title, font=F_TITLE, fill=FG)
    if d.textlength(title, font=F_TITLE) > W - s(80):
        print("WARNING title overflow:", title)
    fc = cap_font(d, lines)
    y = H - s(30) - s(36) * len(lines)
    for ln in lines:
        d.text((s(40), y), ln, font=fc, fill=FG)
        y += s(36)
    return c, (s(40), s(112), W - s(40), H - s(46) - s(36) * len(lines))


def card(title, lines):
    c = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(c)
    tw = d.textlength(title, font=F_BIG)
    d.text(((W - tw) / 2, s(230) - s(20) * max(0, len(lines) - 2)), title, font=F_BIG, fill=FG)
    fc = cap_font(d, lines)
    y0 = s(330) - s(20) * max(0, len(lines) - 2)
    y = y0
    for ln in lines:
        lw = d.textlength(ln, font=fc)
        d.text(((W - lw) / 2, y), ln, font=fc, fill=DIM if y > y0 else ACC)
        y += s(40)
    return c


def video_meta(path):
    rd = imageio_ffmpeg.read_frames(str(path))
    meta = next(rd)
    rd.close()
    n, _ = imageio_ffmpeg.count_frames_and_secs(str(path))
    return n, meta["fps"], tuple(meta["size"])


def scene_len(kind, path, secs):
    """Number of output frames of a scene (whole loops for GIFs, one whole play for MP4s)."""
    if kind == "card":
        return int(secs * FPS)
    if kind == "video":
        n, vfps, _ = video_meta(ROOT / path)
        return int(np.ceil(n / vfps * FPS - 1e-6))
    frames, durs = load_frames(ROOT / path)
    total = sum(durs) / 1000.0
    if len(frames) > 1:
        loops = max(1, int(np.ceil(MIN_READ_S / total)))
        return int(np.ceil(loops * total * FPS - 1e-6))
    return int(secs * FPS)


def scene_frames(kind, path, date, title, lines, secs, crop=None):
    """Yield frames lazily. Play every clip whole: an integer number of complete loops (GIF) or
    exactly once (MP4), at least once and long enough (>= MIN_READ_S) to read the caption."""
    n_out = scene_len(kind, path, secs)
    if kind == "card":
        fr = np.asarray(card(title, lines))
        for _ in range(n_out):
            yield fr
        return
    canvas, (x0, y0, x1, y1) = base(date, title, lines)
    bw, bh = x1 - x0, y1 - y0
    if kind == "video":
        n, vfps, (vw, vh) = video_meta(ROOT / path)
        rd = imageio_ffmpeg.read_frames(str(ROOT / path))
        next(rd)
        cur_idx, arr = -1, None
        try:
            for k in range(n_out):
                want = min(int(k / FPS * vfps + 1e-6), n - 1)
                fresh = False
                while cur_idx < want:
                    buf = next(rd)
                    cur_idx += 1
                    fresh = True
                if fresh:
                    g = fit(Image.frombuffer("RGB", (vw, vh), buf, "raw", "RGB", 0, 1), bw, bh)
                    c = canvas.copy()
                    c.paste(g, (x0 + (bw - g.width) // 2, y0 + (bh - g.height) // 2))
                    arr = np.asarray(c)
                yield arr
        finally:
            rd.close()
        return
    frames, durs = load_frames(ROOT / path)
    if crop:  # drop a footnote strip at the bottom of a figure (keeps the plot itself whole)
        frames = [f.crop((0, 0, f.width, int(f.height * crop))) for f in frames]
    t_cum = np.cumsum(durs) / 1000.0
    total = t_cum[-1]
    cache = (-1, None)
    for k in range(n_out):
        t = (k / FPS) % total
        i = min(int(np.searchsorted(t_cum, t, side="right")), len(frames) - 1)
        if cache[0] != i:
            g = fit(frames[i], bw, bh)
            c = canvas.copy()
            c.paste(g, (x0 + (bw - g.width) // 2, y0 + (bh - g.height) // 2))
            cache = (i, np.asarray(c))
        yield cache[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="media/thesis_journey_short.mp4")
    ap.add_argument("--preview", default=None, help="write one still per scene to this folder, no video")
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()
    if args.preview:
        pdir = Path(args.preview)
        pdir.mkdir(parents=True, exist_ok=True)
        for si, sc in enumerate(SCENES):
            n = scene_len(sc[0], sc[1], sc[5])
            for k, fr in enumerate(scene_frames(*sc)):
                if k == n // 2:
                    Image.fromarray(fr).save(pdir / f"short_{si:02d}.png")
            print(f"scene {si:02d} {sc[3]}: {n / FPS:.2f} s")
        return
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    cmd = [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "medium",
           "-crf", "22", "-tune", "animation", "-threads", str(args.threads), "-pix_fmt", "yuv420p",
           "-movflags", "+faststart", str(out)]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)
    total, rows, t0 = 0, [], 0.0
    for sc in SCENES:
        n = 0
        for fr in scene_frames(*sc):
            p.stdin.write(fr.tobytes())
            n += 1
        rows.append(f"{t0:6.1f}s  {n / FPS:5.2f}s  {sc[0]:5s}  {sc[3]}  [{sc[1] or 'text card'}]")
        t0 += n / FPS
        total += n
    p.stdin.close()
    p.wait()
    print("\n".join(rows))
    print(f"wrote {out} ({total / FPS:.1f} s, {out.stat().st_size / 1e6:.1f} MB)")
    (ROOT / "media/thesis_journey_short_scenes.txt").write_text("\n".join(rows) + f"\nTOTAL {total / FPS:.1f} s\n",
                                                                encoding="utf-8")


if __name__ == "__main__":
    main()
