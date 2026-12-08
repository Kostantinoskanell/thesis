"""Build a crisp 1280x720 H.264 MP4 highlight reel video for Prof. Hatzilygeroudis.

Output: docs/meeting_hatzilygeroudis/thesis_demo_reel.mp4 (~81 seconds, 15 fps)
Stitches clean, plain-English theory/architecture slides with selected (best-case) live MuJoCo clips.
Text corrected 2026-12-08 after the Track 3 audit (see the D41-D43 amendments in
docs/references/sota_decisions.md); the .mp4 must be re-rendered to pick up the corrections.
  1. Title & 2-Brain Architecture Diagram (5.5 s)
  2. The Problem & the Track 3 Idea (5.5 s)
  3. Clip 1: Layer 1 Navigation — Held-Out Triple Shift Combination + Live Spiking Raster (12.5 s)
  4. Clip 2: Layer 2 Locomotion — Held-Out 3-Phase Mid-Stride Injury + Raster (13 s)
  5. Clip 3: Full-Stack All-Spiking Go2NavEnv — Dual-Leg Weakness (11.5 s)
  6. Clip 4: Push-Recovery Reflex (VSR, exploratory) — 4 Rotating 182 N Kicks While Standing (13.5 s)
  7. Clip 5: Simulated INT8 — Weak Front Leg + 150 N Sideways Kick (12 s)
  8. Summary Scorecard & FPGA Hardware Next Step (7.5 s)
"""
from __future__ import annotations

import os
import subprocess
from pathlib import Path

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "docs/meeting_hatzilygeroudis"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_MP4 = OUT_DIR / "thesis_demo_reel.mp4"

W, H = 1280, 720
FPS = 15

BG = (15, 20, 30)
CARD = (24, 32, 46)
BORDER = (62, 78, 104)
WHITE = (242, 246, 252)
MUTED = (170, 184, 205)
TEAL = (45, 220, 175)
CYAN = (80, 200, 255)
AMBER = (255, 195, 75)
RED = (245, 95, 95)


def load_font(size: int, bold: bool = False):
    candidates = [
        "C:/Windows/Fonts/segoeuib.ttf" if bold else "C:/Windows/Fonts/segoeui.ttf",
        "C:/Windows/Fonts/arialbd.ttf" if bold else "C:/Windows/Fonts/arial.ttf",
    ]
    for p in candidates:
        if os.path.exists(p):
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


F_H1 = load_font(36, bold=True)
F_H2 = load_font(25, bold=True)
F_H3 = load_font(20, bold=True)
F_BODY = load_font(20, bold=False)
F_SMALL = load_font(17, bold=False)
F_BANNER = load_font(23, bold=True)
F_SUB = load_font(17, bold=False)


def draw_rounded(dr: ImageDraw.ImageDraw, box, fill, outline=None, radius=14, width=2):
    dr.rounded_rectangle(box, radius=radius, fill=fill, outline=outline, width=width)


def slide_title() -> np.ndarray:
    im = Image.new("RGB", (W, H), BG)
    dr = ImageDraw.Draw(im)
    dr.rectangle([0, 0, W, 8], fill=TEAL)

    dr.text((64, 46), "Neuromorphic Online Adaptation for Quadruped Robotics", font=F_H1, fill=WHITE)
    dr.text((64, 102), "Frozen-Synapse Spiking Brains + Tiny Reafferent Adaptation & Reflex Modules (Unitree Go2)",
            font=F_BODY, fill=CYAN)

    # Clean 2-Brain Architecture Diagram
    # Top Brain box
    draw_rounded(dr, [70, 175, 620, 325], CARD, CYAN, width=2)
    dr.text((95, 192), "TOP BRAIN: 25 Hz SNN Navigator (FROZEN)", font=F_H3, fill=CYAN)
    dr.text((95, 228), "Reads LiDAR + Goal  ->  1 of 4 discrete actions", font=F_BODY, fill=WHITE)
    dr.text((95, 264), "317,952 synapses | 100% frozen online | 881 nJ/dec", font=F_SMALL, fill=MUTED)

    # Helper 1 box
    draw_rounded(dr, [690, 175, 1210, 325], (20, 44, 48), TEAL, width=2)
    dr.text((715, 192), "HELPER 1: ReS-RMA-v2 (32 LIF + 64 ALIF)", font=F_H3, fill=TEAL)
    dr.text((715, 228), "Estimates LiDAR Rotation, Steering Bias & Delay", font=F_BODY, fill=WHITE)
    dr.text((715, 264), "0 weight writes | +15.5 pts vs Frozen | ties CNN (n.s.)", font=F_SMALL, fill=AMBER)
    dr.line([(620, 250), (690, 250)], fill=TEAL, width=4)

    # Arrow down
    dr.line([(345, 325), (345, 395)], fill=WHITE, width=4)
    dr.polygon([(335, 385), (355, 385), (345, 402)], fill=WHITE)
    dr.text((365, 348), "Velocity Commands", font=F_SMALL, fill=MUTED)

    # Bottom Brain box
    draw_rounded(dr, [70, 405, 620, 565], CARD, CYAN, width=2)
    dr.text((95, 422), "BOTTOM BRAIN: 50 Hz Spiking Walker (FROZEN)", font=F_H3, fill=CYAN)
    dr.text((95, 458), "Reads IMU + 12 Joints  ->  12 Joint Targets", font=F_BODY, fill=WHITE)
    dr.text((95, 494), "217,344 synapses | PopSAN T=2 | 26 nJ/step (43x < teacher)", font=F_SMALL, fill=MUTED)

    # Helper 2 + 3 box
    draw_rounded(dr, [690, 405, 1210, 565], (20, 44, 48), TEAL, width=2)
    dr.text((715, 422), "HELPERS 2 & 3: L-ReS-RMA + VSR Reflex", font=F_H3, fill=TEAL)
    dr.text((715, 458), "Weak Legs & Ice; Pushes (exploratory)", font=F_BODY, fill=WHITE)
    dr.text((715, 494), "0 weight writes | Loco ties CNN | INT8 simulated", font=F_SMALL, fill=AMBER)
    dr.line([(620, 485), (690, 485)], fill=TEAL, width=4)

    # Bottom bar
    draw_rounded(dr, [70, 608, 1210, 676], (22, 28, 40), BORDER, width=1)
    dr.text((95, 628), "80,340 MuJoCo episodes (push reflex post hoc)  |  INT8 simulated, within +-5 pts  |  No synthesis yet",
            font=F_H3, fill=WHITE)
    return np.asarray(im, dtype=np.uint8)


def slide_theory() -> np.ndarray:
    im = Image.new("RGB", (W, H), BG)
    dr = ImageDraw.Draw(im)
    dr.rectangle([0, 0, W, 8], fill=CYAN)

    dr.text((64, 44), "Why Standard Online Plasticity Struggled — And the Track 3 Idea", font=F_H1, fill=WHITE)

    # Left card: What failed
    draw_rounded(dr, [64, 130, 610, 585], (42, 22, 26), RED, width=2)
    dr.text((92, 154), "Earlier Chapters: Online Weight Updates", font=F_H2, fill=RED)
    bullets_l = [
        "Tested R-STDP, e-prop & meta-ES on",
        "sensor, body & world shifts.",
        "",
        "On strong SNN v2: protective at best.",
        "R-STDP 0/6 shifts; rm & CPG hurt gait.",
        "",
        "Why it struggles:",
        "  - 1 scalar reward cannot guide 55,000+",
        "    synapses on which sensor/leg broke.",
        "  - F2 engine (core + plasticity): est.",
        "    117 BRAM / 126 DSP (C-sim only).",
    ]
    y = 212
    for b in bullets_l:
        dr.text((92, y), b, font=F_BODY, fill=WHITE if not b.startswith("  -") else MUTED)
        y += 31

    # Right card: Our solution
    draw_rounded(dr, [660, 130, 1216, 585], (18, 42, 44), TEAL, width=2)
    dr.text((688, 154), "Our Solution: Reafferent Spiking Helpers", font=F_H2, fill=TEAL)
    bullets_r = [
        "1. FREEZE 100% of main policy weights.",
        "",
        "2. Compute Reafference (0 privileged info):",
        "   'What I commanded' vs 'What happened'",
        "",
        "3. Feed into 96 Bipolar Ternary Spiking",
        "   Neurons ({-1, 0, +1}: no multipliers):",
        "   - Fast Reflex bank (0.04-0.25 s)",
        "   - Slow Memory bank (0.30-4.0 s)",
        "",
        "4. Hand-designed pathways apply the fix;",
        "   0 weight writes, 2.3-2.8x more spikes.",
    ]
    y = 212
    for b in bullets_r:
        dr.text((688, y), b, font=F_BODY, fill=WHITE if not b.startswith("   ") else AMBER)
        y += 29

    dr.text((64, 632), "Next: 5 selected (best-case) MuJoCo clips, replay-checked against logged CSVs: Navigation, Locomotion, Push ->",
            font=F_H3, fill=CYAN)
    return np.asarray(im, dtype=np.uint8)


def slide_fpga() -> np.ndarray:
    im = Image.new("RGB", (W, H), BG)
    dr = ImageDraw.Draw(im)
    dr.rectangle([0, 0, W, 8], fill=AMBER)

    dr.text((64, 42), "Summary Results & Next Step: Real FPGA Hardware (M7' / M8)", font=F_H1, fill=WHITE)

    # Top scorecard row
    cards = [
        ("Navigation (32,640 eps)", "+15.5 pts vs Frozen", "vs CNN: 0/14 signif. (tie)\n~3x lower est. adapter energy\nSim. INT8 within +-5 (not +-2)", CYAN),
        ("Locomotion (12,420 eps)", "-20.3 pts fail (sim. INT8)", "Ties CNN (-19.3 vs -19.2)\nDrift -60% (RL_0.6 survivors)\nFull stack 4.8-7.6x: weak RL only", TEAL),
        ("Push Recovery (VSR)", "Exploratory, post hoc", "VSR 44.1% vs Teacher 48.7%\n4 kicks: 44.4% (INT8 52.8%)\nTeacher 58.3%, Frozen 18.1%", AMBER),
    ]
    cx = 64
    for title, big, desc, col in cards:
        draw_rounded(dr, [cx, 122, cx + 365, 336], CARD, col, width=2)
        dr.text((cx + 22, 138), title, font=F_H3, fill=col)
        dr.text((cx + 22, 178), big, font=F_H2, fill=WHITE)
        y = 228
        for line in desc.split("\n"):
            dr.text((cx + 22, y), line, font=F_SMALL, fill=MUTED)
            y += 28
        cx += 392

    # Bottom FPGA box
    draw_rounded(dr, [64, 368, 1216, 668], (22, 30, 44), TEAL, width=2)
    dr.text((92, 388), "Why We Need a Physical FPGA Now (Completing Hypothesis H3)", font=F_H2, fill=TEAL)
    lines = [
        "• Adapter cost (nav + loco, analytic estimate): +10 BRAM36 / +12 DSP48; VSR >= 6 BRAM. No synthesis yet.",
        "• Steps:  (1) Vitis HLS/Vivado synthesis (no board needed)   (2) Ethernet Hardware-in-the-Loop w/ MuJoCo",
        "          (3) Board power: PL vs event-driven code on the ARM (H3a); static power share (H3e).",
        "",
        "• Hardware Options (Check Lab First):",
        "    1. BEST VALUE NEW ORDER:  AMD Kria KV260 (~260 EUR) — 144 BRAM + 64 UltraRAM, 1,248 DSPs.",
        "       Full stack (~148 BRAM est.) needs URAM here; Ultra96-V2 (ZU3EG, 216 BRAM) also fits both layers.",
        "    2. IF LAB ALREADY HAS ONE:  PYNQ-Z1/Z2, Arty Z7-20, ZedBoard (Zynq-7020, 140 BRAM): one layer at a time.",
    ]
    y = 438
    for ln in lines:
        col = AMBER if "BEST VALUE" in ln or "IF LAB" in ln else (WHITE if ln.startswith("•") else MUTED)
        dr.text((92, y), ln, font=F_SMALL, fill=col)
        y += 27

    return np.asarray(im, dtype=np.uint8)


def load_gif_frames(gif_path: Path) -> list[Image.Image]:
    im = Image.open(gif_path)
    frames = []
    try:
        while True:
            frames.append(im.convert("RGB").copy())
            im.seek(im.tell() + 1)
    except EOFError:
        pass
    return frames


def compose_clip_frame(raw_im: Image.Image, title: str, subtitle: str, badge: str,
                       badge_col=TEAL) -> np.ndarray:
    canvas = Image.new("RGB", (W, H), BG)
    dr = ImageDraw.Draw(canvas)

    # Top banner (0..82)
    dr.rectangle([0, 0, W, 84], fill=(20, 27, 40))
    dr.rectangle([0, 82, W, 85], fill=badge_col)
    dr.text((28, 12), title, font=F_BANNER, fill=WHITE)
    dr.text((28, 46), subtitle, font=F_SUB, fill=MUTED)

    # Top-right pill badge
    bw = int(dr.textlength(badge, font=F_SUB)) + 28
    draw_rounded(dr, [W - bw - 24, 22, W - 24, 58], badge_col, radius=10, width=0)
    dr.text((W - bw - 10, 29), badge, font=F_SUB, fill=(10, 16, 24))

    # Fit GIF frame cleanly in (16..W-16, 94..H-16) preserving aspect ratio
    avail_w, avail_h = W - 32, H - 110
    rw, rh = raw_im.size
    scale = min(avail_w / rw, avail_h / rh)
    nw, nh = int(round(rw * scale)), int(round(rh * scale))
    resized = raw_im.resize((nw, nh), Image.Resampling.LANCZOS)
    ox = (W - nw) // 2
    oy = 94 + (avail_h - nh) // 2
    canvas.paste(resized, (ox, oy))
    return np.asarray(canvas, dtype=np.uint8)


def write_frames(proc, frame_arr: np.ndarray, repeat: int = 1):
    raw = frame_arr.tobytes()
    for _ in range(repeat):
        proc.stdin.write(raw)


def main():
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    cmd = [
        ffmpeg_exe, "-y",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", f"{W}x{H}", "-pix_fmt", "rgb24", "-r", str(FPS),
        "-i", "-",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "-preset", "medium",
        "-movflags", "+faststart",
        str(OUT_MP4),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)

    # Save slide preview PNGs so we can visually inspect them.
    s1 = slide_title()
    s2 = slide_theory()
    s3 = slide_fpga()
    Image.fromarray(s1).save(OUT_DIR / "slide_01_architecture.png")
    Image.fromarray(s2).save(OUT_DIR / "slide_02_idea.png")
    Image.fromarray(s3).save(OUT_DIR / "slide_03_fpga_summary.png")

    total_frames = 0
    # 1. Title slide (5.5 s)
    write_frames(proc, s1, int(5.5 * FPS)); total_frames += int(5.5 * FPS)
    # 2. Theory slide (5.5 s)
    write_frames(proc, s2, int(5.5 * FPS)); total_frames += int(5.5 * FPS)

    clips = [
        (
            ROOT / "archive/RTMA_v2_heavy/gifs/gif_04_triple_shift_chaos.gif",
            "CLIP 1 — Layer 1 Navigation (25 Hz): Held-Out Triple Shift Combination",
            "Steer +0.6 rad/s + LiDAR +25 deg + 15-step delay | best-case episode; condition means ReS +16.2, Re-SMA +19.2",
            "NAV: 0 WRITES", CYAN, 12.5,
        ),
        (
            ROOT / "archive/LRTMA_locomotion/gifs/gif_04_mid_stride_injury.gif",
            "CLIP 2 — Layer 2 Locomotion (50 Hz): Held-Out 3-Phase Mid-Stride Injury",
            "Healthy (0-5s) -> RL 50% (5-12s) -> FR 50% (12-20s) | selected episode: activity rises ~3x, switches legs",
            "LOCO: 0 WRITES", TEAL, 13.0,
        ),
        (
            ROOT / "archive/LRTMA_locomotion/gifs/gif_06_fullstack_actuator_asym.gif",
            "CLIP 3 — Full-Stack All-Spiking Go2NavEnv: Dual-Leg Weakness (E2b fault)",
            "Selected episode: L-ReS-RMA (float & sim. INT8) reach goal | all episodes: falls drop, reach gain n.s.",
            "FULL STACK", CYAN, 11.5,
        ),
        (
            ROOT / "archive/LRTMA_locomotion/push_recovery/gif_push_02_stand_4kick_gauntlet.gif",
            "CLIP 4 — Push-Recovery Reflex (VSR, post hoc): 4 Rotating 182 N Kicks",
            "Selected standing episode | 4-kick survival: float 44.4%, sim. INT8 52.8%, teacher 58.3%, Frozen 18.1%",
            "VSR: EXPLORATORY", AMBER, 13.5,
        ),
        (
            ROOT / "archive/LRTMA_locomotion/push_recovery/gif_push_03_weak_FR05_kick_synergy.gif",
            "CLIP 5 — Weak Front Leg (50%) + 150 N Kick (simulated INT8)",
            "Selected episode: only L-ReS-RMA + VSR stays up | condition: INT8 54.2%, float 45.8%, teacher 54.2%",
            "EXPLORATORY", TEAL, 12.0,
        ),
    ]

    for idx, (gp, title, sub, badge, col, target_sec) in enumerate(clips, 1):
        gframes = load_gif_frames(gp)
        n_target = int(target_sec * FPS)
        # Hold last frame 1.5 s so viewer reads the final outcome badge clearly.
        hold_end = int(1.6 * FPS)
        play_n = max(1, n_target - hold_end)
        idxs = np.linspace(0, len(gframes) - 1, play_n).round().astype(int)
        for k, fi in enumerate(idxs):
            fr = compose_clip_frame(gframes[fi], title, sub, badge, col)
            if k == len(idxs) // 2:
                Image.fromarray(fr).save(OUT_DIR / f"preview_clip_{idx}.png")
            write_frames(proc, fr, 1)
            total_frames += 1
        last_fr = compose_clip_frame(gframes[-1], title, sub, badge, col)
        write_frames(proc, last_fr, hold_end)
        total_frames += hold_end
        print(f"  Added Clip {idx}: {gp.name} ({len(gframes)} gif fr -> {target_sec:.1f}s)", flush=True)

    # 8. Final FPGA summary slide (7.5 s)
    write_frames(proc, s3, int(7.5 * FPS)); total_frames += int(7.5 * FPS)

    proc.stdin.close()
    _, err = proc.communicate()
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg failed:\n{err.decode(errors='ignore')}")

    mb = OUT_MP4.stat().st_size / (1024.0 * 1024.0)
    print(f"\nBUILT VIDEO: {OUT_MP4} | {total_frames / FPS:.1f} s | {mb:.2f} MB | {W}x{H} @ {FPS}fps", flush=True)


if __name__ == "__main__":
    main()
