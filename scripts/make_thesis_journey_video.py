"""Build a high-quality 1920x1080 (1080p) full-thesis documentary video (MP4).

Output: docs/meeting_hatzilygeroudis/thesis_full_journey.mp4 (~4 min 30 s, 20 fps, H.264)
Tone: Clear, professional, accessible academic narration — no hype phrases, no exclamation marks,
concrete bottom explanations under every archival video clip, custom animation, and quantitative figure.
Updated 2026-12-15 with:
  - Custom 1764x702 animations (SNN architectures & scale, V3.1 closed-loop + safety, FPGA HIL & post-route fit)
  - All post-audit numbers (MEETING_BRIEF_2026-12.md, X1, X2, V3.1, I3, T1/T1C, LC5, F3-F5)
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
VIS_DIR = OUT_DIR / "visuals"
PREV_DIR = OUT_DIR / "journey_previews"
PREV_DIR.mkdir(parents=True, exist_ok=True)
OUT_MP4 = OUT_DIR / "thesis_full_journey.mp4"

W, H = 1920, 1080
FPS = 20
FADE_FRAMES = 8  # 0.40 s smooth crossfade between scenes

# Calm, refined dark-slate academic palette
BG = (16, 20, 28)
PANEL = (24, 30, 42)
PANEL_LIGHT = (246, 248, 251)
BORDER = (58, 70, 92)
ACCENT = (64, 175, 225)
ACCENT_TEAL = (48, 195, 155)
ACCENT_AMBER = (225, 170, 75)
ACCENT_RED = (210, 92, 92)
TEXT_MAIN = (240, 244, 250)
TEXT_SUB = (176, 188, 206)
TEXT_DIM = (118, 130, 148)

CHAPTERS = [
    "1. Platform",
    "2. SNN Architecture",
    "3. Plasticity Limits",
    "4. Nav Adaptation",
    "5. Loco & Push",
    "6. Stairs & LC5",
    "7. FPGA Synthesis",
    "8. Next Steps",
]


def load_font(size: int, bold: bool = False):
    candidates = [
        "C:/Windows/Fonts/segoeuib.ttf" if bold else "C:/Windows/Fonts/segoeui.ttf",
        "C:/Windows/Fonts/arialbd.ttf" if bold else "C:/Windows/Fonts/arial.ttf",
    ]
    for p in candidates:
        if os.path.exists(p):
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


F_HERO = load_font(54, bold=True)
F_TITLE = load_font(35, bold=True)
F_SUB = load_font(22, bold=False)
F_CARD_H = load_font(26, bold=True)
F_BODY = load_font(23, bold=False)
F_CAP_TITLE = load_font(23, bold=True)
F_CAP = load_font(22, bold=False)
F_NAV = load_font(18, bold=True)
F_NAV_DIM = load_font(17, bold=False)
F_SMALL = load_font(19, bold=False)


def wrap_text(dr: ImageDraw.ImageDraw, text: str, font, max_w: int) -> list[str]:
    lines = []
    for para in text.split("\n"):
        if not para.strip():
            lines.append("")
            continue
        words = para.split(" ")
        cur = words[0]
        for w in words[1:]:
            cand = cur + " " + w
            if dr.textlength(cand, font=font) <= max_w:
                cur = cand
            else:
                lines.append(cur)
                cur = w
        lines.append(cur)
    return lines


def draw_wrapped(dr: ImageDraw.ImageDraw, text: str, x: int, y: int, font, fill,
                 max_w: int, line_gap: int = 7) -> int:
    lines = wrap_text(dr, text, font, max_w)
    bbox = font.getbbox("Ag")
    lh = (bbox[3] - bbox[1]) + line_gap
    for ln in lines:
        if ln:
            dr.text((x, y), ln, font=font, fill=fill)
        y += lh
    return y


def draw_chapter_bar(dr: ImageDraw.ImageDraw, active_idx: int):
    """Top progress bar (y = 0..54) showing position in the thesis journey."""
    dr.rectangle([0, 0, W, 54], fill=(12, 16, 23))
    dr.line([(0, 54), (W, 54)], fill=BORDER, width=1)
    n = len(CHAPTERS)
    seg_w = W / n
    for i, name in enumerate(CHAPTERS):
        x0 = int(i * seg_w)
        x1 = int((i + 1) * seg_w)
        cx = (x0 + x1) // 2
        if i == active_idx:
            dr.rectangle([x0, 0, x1, 54], fill=(24, 36, 52))
            dr.rectangle([x0, 50, x1, 54], fill=ACCENT)
            f, col = F_NAV, TEXT_MAIN
        elif i < active_idx:
            f, col = F_NAV_DIM, (150, 175, 195)
        else:
            f, col = F_NAV_DIM, TEXT_DIM
        tw = dr.textlength(name, font=f)
        dr.text((cx - tw / 2, 16), name, font=f, fill=col)


def make_visual_frame(media_im: Image.Image, chapter_idx: int, header: str, subheader: str,
                      cap_label: str, caption: str, light_stage: bool = False) -> np.ndarray:
    """Standard 1080p documentary layout:
       - Top chapter bar: 0..54
       - Title header: 54..136
       - Center visual stage: 144..874 (inner content area: 1764 x 702)
       - Bottom plain-English explanation box: 888..1060
    """
    canvas = Image.new("RGB", (W, H), BG)
    dr = ImageDraw.Draw(canvas)
    draw_chapter_bar(dr, chapter_idx)

    # Header
    dr.text((64, 64), header, font=F_TITLE, fill=TEXT_MAIN)
    dr.text((64, 108), subheader, font=F_SUB, fill=TEXT_SUB)

    # Center stage container
    sx0, sy0, sx1, sy1 = 64, 144, W - 64, 874
    stage_fill = PANEL_LIGHT if light_stage else (11, 14, 20)
    dr.rounded_rectangle([sx0, sy0, sx1, sy1], radius=12, fill=stage_fill, outline=BORDER, width=2)

    pad = 14
    avail_w = (sx1 - sx0) - 2 * pad
    avail_h = (sy1 - sy0) - 2 * pad
    rw, rh = media_im.size
    if rw == avail_w and rh == avail_h:
        resized = media_im
        nw, nh = rw, rh
    else:
        scale = min(avail_w / rw, avail_h / rh)
        nw, nh = int(round(rw * scale)), int(round(rh * scale))
        resized = media_im.resize((nw, nh), Image.Resampling.LANCZOS)
    ox = sx0 + (sx1 - sx0 - nw) // 2
    oy = sy0 + (sy1 - sy0 - nh) // 2
    canvas.paste(resized, (ox, oy))

    # Bottom explanation box
    bx0, by0, bx1, by1 = 64, 888, W - 64, 1060
    dr.rounded_rectangle([bx0, by0, bx1, by1], radius=12, fill=PANEL, outline=BORDER, width=2)
    dr.rectangle([bx0, by0 + 14, bx0 + 6, by1 - 14], fill=ACCENT)
    dr.text((bx0 + 28, by0 + 14), cap_label, font=F_CAP_TITLE, fill=ACCENT)
    draw_wrapped(dr, caption, bx0 + 28, by0 + 48, F_CAP, TEXT_MAIN, (bx1 - bx0) - 56, line_gap=6)

    return np.asarray(canvas, dtype=np.uint8)


def slide_cover() -> np.ndarray:
    im = Image.new("RGB", (W, H), BG)
    dr = ImageDraw.Draw(im)
    dr.rectangle([0, 0, W, 8], fill=ACCENT)

    dr.text((100, 104), "Neuromorphic Control and Online Adaptation", font=F_HERO, fill=TEXT_MAIN)
    dr.text((100, 172), "for Quadruped Robotics", font=F_HERO, fill=ACCENT)
    draw_wrapped(
        dr,
        "A thesis overview from rigid-body MuJoCo simulation and spiking neural architectures "
        "to closed-loop fault adaptation, stair climbing, and real Vivado FPGA synthesis.",
        100, 260, F_CARD_H, TEXT_SUB, W - 200, line_gap=9,
    )

    stages = [
        ("Stage 1: Spiking Brains",
         "Unitree Go2 in MuJoCo.\n25 Hz SNN navigator,\n50 Hz flat PopSAN walker,\nand 50 Hz terrain walker.",
         ACCENT),
        ("Stage 2: Plasticity Audit",
         "Tested R-STDP, e-prop,\nand meta-learned rules.\nIdentified where online\nweight updates stall.",
         ACCENT_RED),
        ("Stage 3: Adaptation & Terrain",
         "Closed-loop ReS-RMA V3.1\nplus safety monitor.\nSpiking walker climbs\n10 cm stairs (80.8% stack).",
         ACCENT_TEAL),
        ("Stage 4: Real FPGA Fit",
         "Post-route Vivado (F3-F5).\nBit-exact walker & adapter.\nNext: physical board HIL\nand real power logging.",
         ACCENT_AMBER),
    ]
    cw = 408
    gap = 28
    x = 100
    for title, body, col in stages:
        dr.rounded_rectangle([x, 430, x + cw, 760], radius=14, fill=PANEL, outline=col, width=2)
        dr.rectangle([x, 430, x + cw, 438], fill=col)
        dr.text((x + 24, 462), title, font=F_CARD_H, fill=col)
        draw_wrapped(dr, body, x + 24, 518, F_BODY, TEXT_MAIN, cw - 48, line_gap=9)
        x += cw + gap

    dr.rounded_rectangle([100, 835, W - 100, 972], radius=12, fill=(20, 26, 36), outline=BORDER, width=1)
    draw_wrapped(
        dr,
        "All results come from logged simulation and Vivado post-route builds in the thesis archive "
        "(over 500,000 total episodes, audited through December 2026). Pre-registered controls (X1, X2) "
        "and honest limits are stated alongside every gain; video clips are selected examples.",
        132, 868, F_BODY, TEXT_SUB, W - 264, line_gap=8,
    )
    return np.asarray(im, dtype=np.uint8)


def slide_reafference_method() -> np.ndarray:
    im = Image.new("RGB", (W, H), BG)
    dr = ImageDraw.Draw(im)
    draw_chapter_bar(dr, 3)

    dr.text((80, 78), "The Turning Point: Freezing Main Weights and Adding Reafferent Helpers", font=F_TITLE, fill=TEXT_MAIN)
    dr.text((80, 124), "Adapting without rewriting policy weights: avoiding credit-assignment limits and FPGA memory writes",
            font=F_SUB, fill=TEXT_SUB)

    boxes = [
        ("1. Reafference Signal",
         "Compare what the robot commanded against what its sensors measured.\n\n"
         "Navigation: commanded turn versus LiDAR rotation and gyro rate.\n"
         "Locomotion: commanded joint angles versus measured joint angles.",
         ACCENT),
        ("2. Small Spiking Inference Core",
         "96 bipolar spiking neurons emitting values in {-1, 0, +1}.\n\n"
         "32 fast neurons track sudden changes (0.04 to 0.25 s).\n"
         "64 slow neurons integrate persistent faults (0.3 to 4.0 s).\n"
         "Quiet under nominal driving (~10% firing); 2.3 to 2.8 times more active during a fault.",
         ACCENT_TEAL),
        ("3. Safe Modulation on Frozen Brains",
         "Main policy weights (318k nav / 110k walker) stay completely frozen.\n\n"
         "Navigation: hand-designed pathways un-rotate LiDAR and trim thresholds.\n"
         "Locomotion: Pathway A restores weak-leg torque and damps slip.\n"
         "Zero online weight writes needed in FPGA SRAM.",
         ACCENT_AMBER),
    ]
    bw, gap = 560, 40
    x = 80
    for i, (t, b, col) in enumerate(boxes):
        dr.rounded_rectangle([x, 192, x + bw, 742], radius=14, fill=PANEL, outline=col, width=2)
        dr.text((x + 28, 220), t, font=F_CARD_H, fill=col)
        draw_wrapped(dr, b, x + 28, 276, F_BODY, TEXT_MAIN, bw - 56, line_gap=9)
        if i < 2:
            ax0, ax1, ay = x + bw + 4, x + bw + gap - 6, 466
            dr.line([(ax0, ay), (ax1, ay)], fill=TEXT_SUB, width=4)
            dr.polygon([(ax1 - 10, ay - 9), (ax1 - 10, ay + 9), (ax1 + 2, ay)], fill=TEXT_SUB)
        x += bw + gap

    dr.rounded_rectangle([80, 790, W - 80, 1020], radius=12, fill=(22, 29, 41), outline=BORDER, width=2)
    dr.rectangle([80, 804, 86, 1006], fill=ACCENT_TEAL)
    dr.text((112, 814), "Two Complementary Spiking Adapters Compared Head-to-Head", font=F_CAP_TITLE, fill=ACCENT_TEAL)
    draw_wrapped(
        dr,
        "ReS-RMA (activity-only adaptation): keeps all adapter weights fixed and infers faults purely in neuron membrane states "
        "(0 online weight writes).\n"
        "Re-SMA (compact synaptic plasticity): updates only 704 to 896 readout synapses using a local three-factor rule — "
        "roughly 80 times fewer plastic synapses than updating the full policy network.",
        112, 854, F_CAP, TEXT_MAIN, W - 224, line_gap=8,
    )
    return np.asarray(im, dtype=np.uint8)


def slide_fpga_next_steps() -> np.ndarray:
    im = Image.new("RGB", (W, H), BG)
    dr = ImageDraw.Draw(im)
    draw_chapter_bar(dr, 7)

    dr.text((80, 78), "Hardware Verification Complete in Vivado — Next Step: Physical Board HIL", font=F_TITLE, fill=TEXT_MAIN)
    dr.text((80, 124), "Department of Electrical and Computer Engineering (ECE), University of Patras — LAR Lab Planning",
            font=F_SUB, fill=TEXT_SUB)

    # Left card: What is now proven post-route
    dr.rounded_rectangle([80, 184, 932, 850], radius=14, fill=PANEL, outline=ACCENT_TEAL, width=2)
    dr.text((110, 212), "Verified Without a Board (Vivado F3 to F5)", font=F_CARD_H, fill=ACCENT_TEAL)
    left_txt = (
        "1. Real Post-Place-and-Route Synthesis (F4 and F5):\n"
        "   - Navigator inference (snn_infer): 94 BRAM36, 25 DSP, 7,148 LUT, 173 us/decision at 100 MHz.\n"
        "   - Navigator + on-chip learning (snn_system): 129 BRAM36 (92%), 132 DSP, 25.5k LUT — fits Zynq-7020.\n"
        "   - Flat walker (walker_infer): 34.5 BRAM36, 2 DSP, 4,965 LUT; bit-exact with MuJoCo (3/216 vs 4/216 falls).\n"
        "   - Loco adapter (loco_adapter): 10.5 BRAM36, 3 DSP, 6,449 LUT; bit-exact with Python.\n\n"
        "2. Full-Stack Chip Capacity (Confirmed Post-Route):\n"
        "   - Zynq-7020 (140 BRAM): fits inference full stack at 139/140 BRAM (99.3%) OR nav+learning (92%).\n"
        "   - Kria KV260 (144 BRAM + 64 URAM): fits inference full stack at 27% BRAM + 23% URAM, and fits "
        "full stack plus on-chip learning at 51% BRAM + 23% URAM at 200 MHz.\n\n"
        "3. Remaining Algorithms Before Hardware Lock:\n"
        "   - Add terrain/stairs walker (T1 S*) HLS export and test spiking adaptation on rough ground."
    )
    draw_wrapped(dr, left_txt, 110, 264, F_SMALL, TEXT_MAIN, 792, line_gap=7)

    # Right card: Physical board plan for ECE Patras / LAR
    dr.rounded_rectangle([968, 184, W - 80, 850], radius=14, fill=PANEL, outline=ACCENT_AMBER, width=2)
    dr.text((998, 212), "Physical Hardware Plan (Milestones M7' and M8)", font=F_CARD_H, fill=ACCENT_AMBER)
    right_txt = (
        "Why a Physical Board Is Needed Now:\n"
        "Vivado confirms exact LUT, DSP, BRAM, and timing without hardware, but cannot measure real "
        "Ethernet HIL latency with MuJoCo or physical wall-plug / rail power (PL fabric vs. the same "
        "event-driven SNN running on the board's ARM CPU, plus static vs. dynamic power).\n\n"
        "Recommended Board Path at ECE Patras:\n"
        "  1. Check Existing University Boards First (Zero-Cost Borrow):\n"
        "     - Zynq-7020 boards (ZedBoard, PYNQ-Z2, Zybo Z7-20): enough for navigator, learning, or "
        "tight full-stack inference immediately.\n"
        "     - Zynq UltraScale+ boards (Kria KV260 / ZCU102 / ZCU104): full stack + learning with wide margin.\n\n"
        "  2. Best New Purchase (If Ordering for LAR):\n"
        "     - AMD Kria KV260 Starter Kit (~250 to 270 EUR) plus an INA260/INA228 I2C power sensor (~20 EUR).\n"
        "     - Fits the entire navigation + walking + learning stack at 200 MHz and leaves room for T1 S*."
    )
    draw_wrapped(dr, right_txt, 998, 264, F_SMALL, TEXT_MAIN, 816, line_gap=7)

    # Bottom summary strip
    dr.rounded_rectangle([80, 886, W - 80, 1034], radius=12, fill=(20, 27, 38), outline=BORDER, width=1)
    draw_wrapped(
        dr,
        "Thesis Summary: we built an all-spiking quadruped control stack (25 Hz navigator + 50 Hz terrain walker matching "
        "the MLP teacher at 80.8% full-stack success), audited online plasticity limits, added closed-loop fault adaptation "
        "with a safety stop, and verified post-route Vivado synthesis for both Zynq-7020 and Kria KV260.",
        112, 914, F_CAP, TEXT_MAIN, W - 224, line_gap=8,
    )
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


class StreamEncoder:
    def __init__(self, out_path: Path):
        ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
        cmd = [
            ffmpeg_exe, "-y",
            "-f", "rawvideo", "-vcodec", "rawvideo",
            "-s", f"{W}x{H}", "-pix_fmt", "rgb24", "-r", str(FPS),
            "-i", "-",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-preset", "medium",
            "-movflags", "+faststart",
            str(out_path),
        ]
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        self.last_frame: np.ndarray | None = None
        self.total_frames = 0

    def _emit(self, arr: np.ndarray):
        self.proc.stdin.write(arr.tobytes())
        self.last_frame = arr
        self.total_frames += 1

    def crossfade_to(self, next_frame: np.ndarray, n_fade: int = FADE_FRAMES):
        if self.last_frame is None or n_fade <= 0:
            return
        a = self.last_frame.astype(np.float32)
        b = next_frame.astype(np.float32)
        for k in range(1, n_fade + 1):
            alpha = k / (n_fade + 1)
            blended = np.clip((1.0 - alpha) * a + alpha * b, 0, 255).astype(np.uint8)
            self._emit(blended)

    def add_static(self, frame: np.ndarray, seconds: float, save_preview: Path | None = None):
        self.crossfade_to(frame)
        if save_preview is not None:
            Image.fromarray(frame).save(save_preview)
        n = max(1, int(round(seconds * FPS)))
        raw = frame.tobytes()
        for _ in range(n):
            self.proc.stdin.write(raw)
        self.last_frame = frame
        self.total_frames += n

    def add_gif_scene(self, gif_path: Path, chapter_idx: int, header: str, subheader: str,
                      cap_label: str, caption: str, seconds: float, light_stage: bool = False,
                      hold_end_s: float = 1.4, save_preview: Path | None = None):
        gframes = load_gif_frames(gif_path)
        n_total = max(2, int(round(seconds * FPS)))
        n_hold = min(int(round(hold_end_s * FPS)), n_total // 3)
        n_play = max(1, n_total - n_hold)
        idxs = np.linspace(0, len(gframes) - 1, n_play).round().astype(int)

        first_composed = make_visual_frame(gframes[idxs[0]], chapter_idx, header, subheader,
                                           cap_label, caption, light_stage=light_stage)
        self.crossfade_to(first_composed)
        self._emit(first_composed)

        mid_k = len(idxs) // 2
        for k in range(1, len(idxs)):
            fr = make_visual_frame(gframes[idxs[k]], chapter_idx, header, subheader,
                                   cap_label, caption, light_stage=light_stage)
            if k == mid_k and save_preview is not None:
                Image.fromarray(fr).save(save_preview)
            self._emit(fr)

        last_fr = make_visual_frame(gframes[-1], chapter_idx, header, subheader,
                                    cap_label, caption, light_stage=light_stage)
        raw = last_fr.tobytes()
        for _ in range(n_hold):
            self.proc.stdin.write(raw)
        self.last_frame = last_fr
        self.total_frames += n_hold

    def close(self):
        self.proc.stdin.close()
        _, err = self.proc.communicate()
        if self.proc.returncode != 0:
            raise RuntimeError(f"ffmpeg failed:\n{err.decode(errors='ignore')}")


def main():
    enc = StreamEncoder(OUT_MP4)
    total_scenes = 22
    print(f"Rendering {total_scenes}-scene 1080p full-thesis documentary...", flush=True)

    # 1. Cover slide
    enc.add_static(slide_cover(), 8.0, PREV_DIR / "01_cover.png")
    print("  [01/22] Cover slide", flush=True)

    # 2. Ch 1 — Go2 MuJoCo Physics & RL Walking Foundation (D2)
    enc.add_gif_scene(
        ROOT / "archive/D2_go2_rl_go2model/walk.gif", 0,
        "Building the Rigid-Body Quadruped Platform in MuJoCo",
        "Milestones D1 to D2: Porting the Unitree Go2 model and training a baseline velocity-tracking walker",
        "What this clip shows",
        "Rather than using a simplified kinematic robot, the thesis runs on the rigid-body Unitree Go2 model in MuJoCo "
        "with PD torque actuators and real ground contacts. An initial MLP reinforcement-learning teacher walks upright "
        "at 0.30 m height and tracks forward, lateral, and yaw velocity commands stably.",
        seconds=10.0, light_stage=False, hold_end_s=1.0, save_preview=PREV_DIR / "02_d2_walk.png",
    )
    print("  [02/22] D2 Go2 walk", flush=True)

    # 3. Ch 1 — Dynamic Arena & Sampling-MPC Teacher (D3, T1)
    enc.add_gif_scene(
        ROOT / "archive/T1_teacher_v2/compare_seed1013.gif", 0,
        "Dynamic Obstacle Arena and Privileged MPC Teacher",
        "Milestones D3 and T1: Raycast LiDAR navigation among static pillars and moving obstacles",
        "What this comparison shows",
        "We placed the walking Go2 inside a dynamic arena with 32-ray LiDAR, static pillars, and moving agents. "
        "Because a static A-star planner (72% success) ignores obstacle velocity, we built a sampling-MPC teacher "
        "that predicts obstacle motion and wall bounces, raising teacher success to 98%.",
        seconds=11.0, light_stage=True, hold_end_s=1.4, save_preview=PREV_DIR / "03_t1_mpc.png",
    )
    print("  [03/22] T1 MPC teacher", flush=True)

    # 4. Ch 2 — How the ALIF Spiking Neuron Works (M3, T2)
    enc.add_gif_scene(
        ROOT / "docs/explainer/alif_neuron.gif", 1,
        "How an Adaptive Spiking Neuron (ALIF) Works",
        "Milestones M3 and R3: Replacing dense continuous activations with sparse binary events",
        "What this animation explains",
        "An Adaptive Leaky Integrate-and-Fire (ALIF) neuron integrates incoming signals in its membrane voltage (blue) "
        "and emits a single binary spike only when crossing its threshold (red). After each spike, the threshold rises "
        "temporarily, preventing bursts and keeping network activity sparse.",
        seconds=10.5, light_stage=True, hold_end_s=1.3, save_preview=PREV_DIR / "04_alif.png",
    )
    print("  [04/22] ALIF neuron", flush=True)

    # 5. Ch 2 — NEW Custom Animation: SNN Architectures & Model Scale
    enc.add_gif_scene(
        VIS_DIR / "anim_snn_architecture.gif", 1,
        "Spiking Network Architectures and Parameter Scale Across the Stack",
        "Comparing the 25 Hz Navigator (SNN v2), 50 Hz Flat Walker (L9 PopSAN), and 50 Hz Terrain Walker (T1 S*)",
        "What this architecture animation shows",
        "All three spiking controllers remain compact enough for on-chip SRAM: 318k weights for navigation (5 ticks, "
        "881 nJ/decision), 110k for flat walking (2 ticks with state carry, 26.3 nJ/step), and 175k for stair climbing "
        "(2 ticks with 187-to-64 scan compression, 329 nJ/step). Spiking adapters add only 12.6k to 13.6k weights.",
        seconds=12.5, light_stage=False, hold_end_s=1.8, save_preview=PREV_DIR / "05_anim_snn_arch.png",
    )
    print("  [05/22] Custom SNN architecture animation", flush=True)

    # 6. Ch 2 — SNN Navigator Accuracy & Fair Energy Accounting (R3, E1)
    im_e1 = Image.open(ROOT / "archive/E1_energy_v2/fig_energy_v2.png").convert("RGB")
    enc.add_static(
        make_visual_frame(
            im_e1, 1,
            "SNN Navigator Performance and Memory-Inclusive Energy Accounting",
            "Milestones R3 and E1: Distilling the MPC teacher into SNN v2 and counting both compute and SRAM reads",
            "What this graph explains",
            "Using sigma-delta LiDAR events and on-policy DAgger distillation, SNN v2 reaches 80.9% goal-reaching "
            "success, matching the 81.3% MLP baseline. Counting both arithmetic and 8-bit SRAM reads, SNN v2 uses "
            "881 nJ/decision (2.70x less than a dense MLP and 1.37x less than a sparse MLP, though 17% above an equally sparse 3-bit twin).",
            light_stage=True,
        ),
        seconds=11.5, save_preview=PREV_DIR / "06_energy_v2.png",
    )
    print("  [06/22] E1 energy accounting", flush=True)

    # 7. Ch 3 — Testing Classical Online Plasticity (M5, P3, E7, E2b)
    im_e2b = Image.open(ROOT / "archive/E2b_body_shifts/fig_forest_e2b.png").convert("RGB")
    enc.add_static(
        make_visual_frame(
            im_e2b, 2,
            "Where Classical Online Plasticity Hit a Wall",
            "Milestones M5, P3, E7, and E2b: Testing R-STDP, e-prop, and meta-learned weight updates under faults",
            "What this forest plot shows",
            "Across sensor, body (shown here: 0 gains in 28 comparisons), and moving-world shifts, local synaptic weight "
            "updates were at best protective on the strong SNN v2 navigator. Exceptions were limited to older weaker nets "
            "or threshold integrals (D34). A single scalar reward cannot tell 55,808 synapses which sensor or leg failed.",
            light_stage=True,
        ),
        seconds=12.0, save_preview=PREV_DIR / "07_e2b_plasticity_wall.png",
    )
    print("  [07/22] E2b plasticity wall", flush=True)

    # 8. Ch 3 — Hardware Cost of Full-Network Plasticity (F2)
    im_f2 = Image.open(ROOT / "archive/F2_plasticity_engine/fig_datapath.png").convert("RGB")
    enc.add_static(
        make_visual_frame(
            im_f2, 2,
            "The Hardware Overhead of Online Synaptic Weight Updates",
            "Milestone F2 and F4: Bit-exact HLS C++ datapath for rank-1 e-prop with stochastic rounding",
            "What this architecture diagram shows",
            "Building online weight updates for the full SNN in HLS C++ works bit-for-bit, and after F4 type narrowing "
            "it fits on a Zynq-7020 (129 of 140 BRAM36, 132 DSPs). However, updating weights online consumes 35 extra "
            "BRAMs and 107 extra DSPs over inference alone, motivating frozen-weight adaptation.",
            light_stage=True,
        ),
        seconds=11.5, save_preview=PREV_DIR / "08_f2_datapath.png",
    )
    print("  [08/22] F2 FPGA datapath", flush=True)

    # 9. Ch 4 — Core Reafferent Adaptation Method Slide
    enc.add_static(slide_reafference_method(), 11.5, PREV_DIR / "09_method_slide.png")
    print("  [09/22] Reafference method slide", flush=True)

    # 10. Ch 4 — Navigation Triple Shift Live Clip (RTMA-v2)
    enc.add_gif_scene(
        ROOT / "archive/RTMA_v2_heavy/gifs/gif_04_triple_shift_chaos.gif", 3,
        "Navigation Adaptation Under Three Simultaneous Faults",
        "RTMA-v2: Steering bias (+0.6 rad/s), rotated LiDAR (+25 deg), and a 15-step command delay at t = 3 s",
        "What improves in this selected episode",
        "The frozen navigator and threshold trim veer into obstacles once the triple shift begins. ReS-RMA-v2 "
        "(zero weight writes) infers all three faults in the bottom-left curves, wakes its 96-neuron spiking raster "
        "after fault onset, realigns the LiDAR scan, and guides the robot to the green goal.",
        seconds=13.0, light_stage=False, hold_end_s=1.5, save_preview=PREV_DIR / "10_nav_triple.png",
    )
    print("  [10/22] RTMA-v2 triple shift clip", flush=True)

    # 11. Ch 4 — Navigation 14-Condition Quantitative Results (RTMA-v2 & X1)
    im_nav = Image.open(ROOT / "archive/RTMA_v2_heavy/figures/fig_v2_success_14conds.png").convert("RGB")
    enc.add_static(
        make_visual_frame(
            im_nav, 3,
            "Open-Loop Navigation Adaptation Across 14 Conditions (32,640 Episodes)",
            "RTMA-v2 and X1 Audit: Comparing ReS-RMA-v2 (float and INT8), Re-SMA-v2, and locked D34 controls",
            "What this bar chart and the X1 audit show",
            "Across 13 shift conditions, ReS-RMA-v2 raises goal success by an average of +15.5 pts over frozen, and "
            "simulated INT8 stays within +-5 pts of float. In the X1 audit against locked D34, ReS-RMA-v2 retains clear "
            "wins on LiDAR yaw (+21 to +33 pts) and latency (~+12 pts), while tying a non-spiking CNN adapter.",
            light_stage=True,
        ),
        seconds=12.5, save_preview=PREV_DIR / "11_nav_bars.png",
    )
    print("  [11/22] RTMA-v2 14-cond bars", flush=True)

    # 12. Ch 4 — NEW Custom Animation: Closed-Loop ReS-RMA V3.1 + Safety Monitor v2
    enc.add_gif_scene(
        VIS_DIR / "anim_closed_loop_v31.gif", 3,
        "Closing the Loop: ReS-RMA V3.1 and Unfixable-Fault Safety Monitor",
        "Feeding the adapter's own estimate back into the comparator to extrapolate past training range and stop safely",
        "What this animation explains",
        "Open-loop v2 saturates on out-of-range LiDAR twists (+60 deg). V3.1 computes the post-correction error and "
        "gates an integrator so the estimate climbs until the error vanishes (+15.2 pts on oor6). When an unfixable "
        "fault leaves the residual high, Safety Monitor v2 (AUROC 0.92 Heur / 0.85 SNN) triggers a safe stop.",
        seconds=13.0, light_stage=False, hold_end_s=1.8, save_preview=PREV_DIR / "12_anim_v31.png",
    )
    print("  [12/22] Custom V3.1 closed-loop animation", flush=True)

    # 13. Ch 4 — NEW Real Clip: V3.1 Closed-Loop +60 deg Yaw Recovery
    enc.add_gif_scene(
        ROOT / "archive/V3_1_gated_closed_loop/gifs/v31_yaw_p60_net0_seed66100_ep1.gif", 3,
        "Closed-Loop Recovery on an Out-of-Range +60 Degree LiDAR Twist",
        "Milestone V3.1: Gated closed-loop adaptation compared with open-loop v2 and safety-stop monitoring",
        "What improves and what caveat remains",
        "Under a +60 degree LiDAR rotation beyond the training range, V3.1 integrates the post-fix residual until "
        "steering realigns (+15.2 pts on oor6 without harming standard shifts), and Safety Monitor v2 cuts unfixable-fault "
        "collisions by 11 to 12 pts. Honest limit: the spiking variant still loses 3.8 pts on nominal (none) episodes.",
        seconds=12.0, light_stage=True, hold_end_s=1.5, save_preview=PREV_DIR / "13_v31_yaw60.png",
    )
    print("  [13/22] V3.1 +60 deg yaw clip", flush=True)

    # 14. Ch 5 — 50 Hz Flat Spiking Walker (L9 Energy vs Tracking)
    im_l9 = Image.open(ROOT / "archive/L9_mujoco_spiking_walker/figures/fig_energy_vs_tracking.png").convert("RGB")
    enc.add_static(
        make_visual_frame(
            im_l9, 4,
            "50 Hz Spiking Locomotion: PopSAN Flat-Ground Walker (L8 to L9)",
            "Distilling a sparse two-step PopSAN spiking walker with carried membrane state in MuJoCo",
            "What this scatter plot shows",
            "Each dot plots compute energy (horizontal, log scale) against velocity tracking error (vertical). "
            "Our sparse two-step PopSAN walker (pink, left) completes all 420 held-out tests with zero falls at "
            "26.3 nJ per step, compared to 127 nJ for a compact MLP student and 1,143 nJ for the MLP teacher.",
            light_stage=True,
        ),
        seconds=11.5, save_preview=PREV_DIR / "14_l9_energy.png",
    )
    print("  [14/22] L9 energy vs tracking", flush=True)

    # 15. Ch 5 — Locomotion Held-Out 3-Phase Mid-Stride Injury (L-RTMA + X2 Honest Audit)
    enc.add_gif_scene(
        ROOT / "archive/LRTMA_locomotion/gifs/gif_04_mid_stride_injury.gif", 4,
        "50 Hz Locomotion Under a Mid-Stride Leg Injury (L-RTMA and X2 Audit)",
        "Healthy (0-5 s), rear-left leg weakened to 50% (5-12 s), then swapped to front-right leg (12-20 s)",
        "What improves and what the X2 control audit revealed",
        "In this episode L-ReS-RMA tracks the active weak leg and restores torque (-20.3 pts mean failure across 9 "
        "shifts, INT8). However, our X2 control (96,000 eps) showed a 1-line torque heuristic achieves 76.9% of oracle "
        "gain on weak legs (harming ice by +3.3 pts), and I3 confirmed a dead leg cannot be rescued by boost alone.",
        seconds=13.5, light_stage=False, hold_end_s=1.6, save_preview=PREV_DIR / "15_loco_midstride.png",
    )
    print("  [15/22] L-RTMA mid-stride clip + X2 audit", flush=True)

    # 16. Ch 5 — Push Recovery 4-Kick Standing Gauntlet (VSR, Exploratory)
    enc.add_gif_scene(
        ROOT / "archive/LRTMA_locomotion/push_recovery/gif_push_02_stand_4kick_gauntlet.gif", 4,
        "External Push Recovery: Spiking Vestibular Reflex (VSR, Exploratory)",
        "Standing gauntlet: four rotating 182 N horizontal trunk impulses (0.10 s each) from four directions",
        "What this exploratory reflex adds",
        "Added post hoc to close the standing push gap, this two-step spiking reflex stays silent 99.6% of the time "
        "and fires on impact. On the 4-kick gauntlet survival rises from 18.1% (frozen) to 52.8% (INT8 VSR, vs. "
        "58.3% teacher). Overall push-suite survival is 44% vs. 49% teacher (exploratory; same seeds used to design/test).",
        seconds=13.0, light_stage=False, hold_end_s=1.5, save_preview=PREV_DIR / "16_push_4kick.png",
    )
    print("  [16/22] Push 4-kick gauntlet clip", flush=True)

    # 17. Ch 6 — NEW Real Clip: T1 S* Terrain & Stairs Spiking Walker
    enc.add_gif_scene(
        ROOT / "archive/T1_terrain_walker/t1s/final_clips/t1s_final_5001_S_star_stairs_up_10_first.gif", 5,
        "Terrain and Stair Climbing with a Perceptive Spiking Walker (T1 S*)",
        "Milestone T1: Compressing 187 height-scan rays into 64 LIF neurons plus 3x256 LIF trunk (329 nJ/step)",
        "What this clip and the T1 benchmark show",
        "Across fresh evaluation seeds, the spiking S* walker climbs 10 cm stairs in 96 of 96 episodes (100%), "
        "handles 8 cm rough ground, 40-degree slopes, 15 cm obstacles, and 25 cm stair descent at 329 nJ/step "
        "(0.16x teacher energy; 63% saved by scan compression, 37% by sparsity). Honest limit: 15 cm stairs up still fail in MuJoCo.",
        seconds=12.5, light_stage=False, hold_end_s=1.5, save_preview=PREV_DIR / "17_t1_stairs10.png",
    )
    print("  [17/22] T1 S* 10 cm stairs clip", flush=True)

    # 18. Ch 6 — NEW Real Clip: LC5 Full-Stack All-Spiking Navigation Over Terrain Walker
    enc.add_gif_scene(
        ROOT / "archive/LC5_terrain_walker_stack/mover_scan/mover_c_sstar_n0_s170010.gif", 5,
        "Full-Stack Breakthrough: SNN Navigator Over the S* Spiking Walker (LC5)",
        "Milestone LC5: Navigating moving obstacles in MuJoCo with zero dense neural layers in the control loop",
        "What this full-stack clip demonstrates",
        "Coupling the frozen 25 Hz SNN v2 navigator directly to the 50 Hz S* spiking walker closes the earlier "
        "locomotion-coupling gap. The robot tracks dynamic turns smoothly among moving obstacles with only 0.1% falls "
        "and 81.9 uJ per meter of stack compute (0.48x the MLP teacher stack).",
        seconds=12.5, light_stage=False, hold_end_s=1.5, save_preview=PREV_DIR / "18_lc5_mover.png",
    )
    print("  [18/22] LC5 full-stack mover clip", flush=True)

    # 19. Ch 6 — NEW Real Chart: LC5 Quantitative Outcomes (3,000 Paired Episodes/Arm)
    im_lc5 = Image.open(ROOT / "archive/LC5_terrain_walker_stack/figures/fig_outcomes.png").convert("RGB")
    enc.add_static(
        make_visual_frame(
            im_lc5, 5,
            "LC5 Full-Stack Evaluation: Matching the MLP Teacher (3,000 Paired Episodes)",
            "Comparing SNN v2 over S* spiking walker against the MLP teacher walker and kinematic unicycle",
            "What this figure shows",
            "In 3,000 paired MuJoCo episodes per arm, the all-spiking stack (SNN v2 + S*) reaches 80.8% goal success, "
            "statistically level with the MLP teacher walker (81.8%, diff -1.0 [-2.7, +0.6]) and well ahead of the "
            "lrtma flat walker shown here (60.9%, 16.9% falls). Caveat: without slip training, S* still fails on ice (mu=0.15).",
            light_stage=True,
        ),
        seconds=12.5, save_preview=PREV_DIR / "19_lc5_outcomes.png",
    )
    print("  [19/22] LC5 outcomes chart", flush=True)

    # 20. Ch 7 — NEW Custom Animation: FPGA HIL Architecture & Real Post-Route Fit (F3-F5)
    enc.add_gif_scene(
        VIS_DIR / "anim_fpga_architecture.gif", 6,
        "FPGA Hardware Architecture and Real Vivado Post-Route Synthesis (F3 to F5)",
        "Closed-loop Ethernet UDP + AXI-DMA dataflow and verified post-route utilization on Zynq-7020 vs. Kria KV260",
        "What this hardware animation explains",
        "All neural math runs on Programmable Logic (PL) in on-chip BRAM/URAM while the ARM CPU handles UDP and DMA. "
        "After F4 bit-width narrowing and F5 walker/adapter synthesis, the inference full stack fits a Zynq-7020 at "
        "139/140 BRAM (99.3%), while a Kria KV260 fits the full stack plus on-chip learning at 51% BRAM and 200 MHz.",
        seconds=13.5, light_stage=False, hold_end_s=2.0, save_preview=PREV_DIR / "20_anim_fpga.png",
    )
    print("  [20/22] Custom FPGA architecture animation", flush=True)

    # 21. Ch 7 — NEW Real Clip: F5 Bit-Exact Integer FPGA Walker Running in MuJoCo
    enc.add_gif_scene(
        ROOT / "archive/F5_walker_fpga/f5_walk_switch_s0_seed95150.gif", 6,
        "Bit-Exact Integer FPGA Walker Verified Closed-Loop in MuJoCo (F5)",
        "Milestone F5: Vitis HLS C++ fixed-point PopSAN walker (34.5 BRAM36, 2 DSP48, 4,965 LUT)",
        "What this hardware verification clip shows",
        "The integer HLS C++ walker and locomotion adapter match the Python integer simulator bit-for-bit across "
        "every timestep. In closed-loop MuJoCo tests, the integer FPGA walker has 3/216 falls versus 4/216 for the "
        "float walker (TOST equivalent), using just 2 DSP multipliers for the walker and 3 DSPs for the adapter.",
        seconds=12.0, light_stage=False, hold_end_s=1.5, save_preview=PREV_DIR / "21_f5_fpga_walk.png",
    )
    print("  [21/22] F5 bit-exact FPGA walker clip", flush=True)

    # 22. Ch 8 — Next Steps & Physical FPGA Board Plan
    enc.add_static(slide_fpga_next_steps(), 13.5, PREV_DIR / "22_fpga_next_steps.png")
    print("  [22/22] FPGA next steps slide", flush=True)

    enc.close()
    mb = OUT_MP4.stat().st_size / (1024.0 * 1024.0)
    dur = enc.total_frames / FPS
    print(f"\nBUILT 1080p VIDEO: {OUT_MP4} | {dur:.1f} s ({int(dur//60)}m {int(dur%60):02d}s) | {mb:.2f} MB | {W}x{H} @ {FPS}fps", flush=True)


if __name__ == "__main__":
    main()
