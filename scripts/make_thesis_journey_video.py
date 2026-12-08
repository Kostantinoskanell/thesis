"""Build a high-quality 1920x1080 (1080p) full-thesis documentary video (MP4).

Output: docs/meeting_hatzilygeroudis/thesis_full_journey.mp4 (~3 min 35 s, 20 fps, H.264)
Tone: Clear, professional, accessible academic narration — no hype phrases, no exclamation marks,
concrete bottom explanations under every archival video clip and quantitative figure.
Text corrected 2026-12-08 after the Track 3 audit (D41-D43 amendments in docs/references/sota_decisions.md);
the .mp4 must be re-rendered to pick up the corrections.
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
    "2. SNN Navigator",
    "3. Plasticity Limits",
    "4. Spiking Walker",
    "5. Nav Adaptation",
    "6. Loco & Push",
    "7. FPGA Plan",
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
F_TITLE = load_font(36, bold=True)
F_SUB = load_font(22, bold=False)
F_CARD_H = load_font(28, bold=True)
F_BODY = load_font(24, bold=False)
F_CAP_TITLE = load_font(24, bold=True)
F_CAP = load_font(23, bold=False)
F_NAV = load_font(19, bold=True)
F_NAV_DIM = load_font(18, bold=False)
F_SMALL = load_font(20, bold=False)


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
                 max_w: int, line_gap: int = 8) -> int:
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
        dr.text((cx - tw / 2, 15), name, font=f, fill=col)


def make_visual_frame(media_im: Image.Image, chapter_idx: int, header: str, subheader: str,
                      cap_label: str, caption: str, light_stage: bool = False) -> np.ndarray:
    """Standard 1080p documentary layout:
       - Top chapter bar: 0..54
       - Title header: 54..132
       - Center visual stage: 140..872
       - Bottom plain-English explanation box: 886..1060
    """
    canvas = Image.new("RGB", (W, H), BG)
    dr = ImageDraw.Draw(canvas)
    draw_chapter_bar(dr, chapter_idx)

    # Header
    dr.text((64, 66), header, font=F_TITLE, fill=TEXT_MAIN)
    dr.text((64, 108), subheader, font=F_SUB, fill=TEXT_SUB)

    # Center stage container
    sx0, sy0, sx1, sy1 = 64, 144, W - 64, 874
    stage_fill = PANEL_LIGHT if light_stage else (11, 14, 20)
    dr.rounded_rectangle([sx0, sy0, sx1, sy1], radius=12, fill=stage_fill, outline=BORDER, width=2)

    pad = 14
    avail_w = (sx1 - sx0) - 2 * pad
    avail_h = (sy1 - sy0) - 2 * pad
    rw, rh = media_im.size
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
    dr.text((bx0 + 28, by0 + 16), cap_label, font=F_CAP_TITLE, fill=ACCENT)
    draw_wrapped(dr, caption, bx0 + 28, by0 + 50, F_CAP, TEXT_MAIN, (bx1 - bx0) - 56, line_gap=7)

    return np.asarray(canvas, dtype=np.uint8)


def slide_cover() -> np.ndarray:
    im = Image.new("RGB", (W, H), BG)
    dr = ImageDraw.Draw(im)
    dr.rectangle([0, 0, W, 8], fill=ACCENT)

    dr.text((100, 110), "Neuromorphic Control and Online Adaptation", font=F_HERO, fill=TEXT_MAIN)
    dr.text((100, 178), "for Quadruped Robotics", font=F_HERO, fill=ACCENT)
    draw_wrapped(
        dr,
        "A thesis overview from physics simulation and classical synaptic plasticity "
        "to reafferent spiking adaptation, push recovery, and FPGA hardware deployment.",
        100, 268, F_CARD_H, TEXT_SUB, W - 200, line_gap=10,
    )

    # Clean 4-stage timeline graphic
    stages = [
        ("Stage 1: Platform & SNNs", "Unitree Go2 in MuJoCo.\n25 Hz SNN navigator and\n50 Hz spiking walker.", ACCENT),
        ("Stage 2: Plasticity Audit", "Tested R-STDP, e-prop,\nand meta-learned rules\nunder sensor & leg faults.", ACCENT_RED),
        ("Stage 3: Reafferent SNNs", "Frozen main weights plus\nsmall spiking helpers for\nsensors, legs, and kicks.", ACCENT_TEAL),
        ("Stage 4: FPGA Hardware", "INT8 adapters simulated.\nNext: Vitis HLS synthesis,\nHIL, and power tests.", ACCENT_AMBER),
    ]
    cw = 408
    gap = 28
    x = 100
    for title, body, col in stages:
        dr.rounded_rectangle([x, 450, x + cw, 760], radius=14, fill=PANEL, outline=col, width=2)
        dr.rectangle([x, 450, x + cw, 458], fill=col)
        dr.text((x + 26, 482), title, font=F_CARD_H, fill=col)
        draw_wrapped(dr, body, x + 26, 542, F_BODY, TEXT_MAIN, cw - 52, line_gap=10)
        x += cw + gap

    dr.rounded_rectangle([100, 845, W - 100, 965], radius=12, fill=(20, 26, 36), outline=BORDER, width=1)
    draw_wrapped(
        dr,
        "All results shown in this video come from logged MuJoCo evaluations in the thesis archive "
        "(more than 400,000 total episodes); most were pre-registered, the push reflex was added post hoc. "
        "Clips are selected examples.",
        132, 876, F_BODY, TEXT_SUB, W - 264, line_gap=8,
    )
    return np.asarray(im, dtype=np.uint8)


def slide_reafference_method() -> np.ndarray:
    im = Image.new("RGB", (W, H), BG)
    dr = ImageDraw.Draw(im)
    draw_chapter_bar(dr, 4)

    dr.text((80, 82), "The Turning Point: Freezing Main Weights and Adding Reafferent Helpers", font=F_TITLE, fill=TEXT_MAIN)
    dr.text((80, 128), "Adapting without online weight updates: avoiding the credit-assignment and FPGA write-cost problems",
            font=F_SUB, fill=TEXT_SUB)

    # Top flow diagram: 3 connected boxes
    boxes = [
        ("1. Reafference Signal",
         "Compare what the robot commanded against what its sensors measured.\n\n"
         "Navigation: commanded turn vs. LiDAR rotation and gyro rate.\n"
         "Locomotion: commanded joint angles vs. measured joint angles.",
         ACCENT),
        ("2. Small Spiking Inference Core",
         "96 bipolar spiking neurons emitting values in {-1, 0, +1}.\n\n"
         "32 fast neurons track sudden changes (0.04 to 0.25 s).\n"
         "64 slow neurons integrate persistent faults (0.3 to 4.0 s).\n"
         "Less active at nominal (about 10% firing); 2.3 to 2.8 times more active under a fault.",
         ACCENT_TEAL),
        ("3. Safe Modulation on Frozen Brains",
         "All 535,296 weights in the navigator and walker stay completely frozen.\n\n"
         "Navigation: hand-designed pathways realign rotated LiDAR and trim firing thresholds.\n"
         "Locomotion: a hand-designed compensation restores torque on the weak leg and damps slip on ice.\n"
         "Zero online weight writes needed in hardware.",
         ACCENT_AMBER),
    ]
    bw, gap = 560, 40
    x = 80
    for i, (t, b, col) in enumerate(boxes):
        dr.rounded_rectangle([x, 196, x + bw, 745], radius=14, fill=PANEL, outline=col, width=2)
        dr.text((x + 28, 224), t, font=F_CARD_H, fill=col)
        draw_wrapped(dr, b, x + 28, 282, F_BODY, TEXT_MAIN, bw - 56, line_gap=10)
        if i < 2:
            ax0, ax1, ay = x + bw + 4, x + bw + gap - 6, 470
            dr.line([(ax0, ay), (ax1, ay)], fill=TEXT_SUB, width=4)
            dr.polygon([(ax1 - 10, ay - 9), (ax1 - 10, ay + 9), (ax1 + 2, ay)], fill=TEXT_SUB)
        x += bw + gap

    # Bottom note comparing ReS-RMA and Re-SMA
    dr.rounded_rectangle([80, 795, W - 80, 1020], radius=12, fill=(22, 29, 41), outline=BORDER, width=2)
    dr.rectangle([80, 810, 86, 1005], fill=ACCENT_TEAL)
    dr.text((112, 818), "Two Complementary Spiking Adapters Compared Head-to-Head", font=F_CAP_TITLE, fill=ACCENT_TEAL)
    draw_wrapped(
        dr,
        "ReS-RMA (activity-only adaptation): keeps all adapter weights fixed and infers faults purely in neuron membrane states "
        "(0 online weight writes).\n"
        "Re-SMA (compact synaptic plasticity): updates only 704 to 896 readout synapses using a local three-factor rule — "
        "roughly 80 times fewer plastic synapses than updating the full policy network.",
        112, 858, F_CAP, TEXT_MAIN, W - 224, line_gap=8,
    )
    return np.asarray(im, dtype=np.uint8)


def slide_fpga_roadmap() -> np.ndarray:
    im = Image.new("RGB", (W, H), BG)
    dr = ImageDraw.Draw(im)
    draw_chapter_bar(dr, 6)

    dr.text((80, 82), "Hardware Readiness and Final Phase: Physical FPGA Implementation", font=F_TITLE, fill=TEXT_MAIN)
    dr.text((80, 128), "8-bit adapter quantisation is simulated in closed loop; next is synthesis, HIL testing, and power measurement",
            font=F_SUB, fill=TEXT_SUB)

    # Left card: What is already verified
    dr.rounded_rectangle([80, 186, 930, 845], radius=14, fill=PANEL, outline=ACCENT_TEAL, width=2)
    dr.text((110, 214), "Completed Hardware Preparation (Simulation)", font=F_CARD_H, fill=ACCENT_TEAL)
    left_txt = (
        "1. Simulated Fixed-Point Adapters (PyTorch fake-quant INT8 weights, Q8.16 states; SNN stays float):\n"
        "   - Navigation: INT8 minus float -0.77 pts, 90% CI [-2.22, +0.67] over 60 units: within +-5, not +-2.\n"
        "   - Locomotion: INT8 -20.3 vs float -19.3 pts task failure; 90% CI [-3.02, +0.83]: within +-5, not +-2.\n"
        "   - Push recovery (exploratory): no INT8-vs-float test; single cells differ by 8 to 12 pts.\n\n"
        "2. Estimated On-Chip Footprint (analytic, no synthesis yet):\n"
        "   - Navigation stack (SNN v2 + ReS-RMA-v2): about 88 to 91 BRAM36.\n"
        "   - Locomotion adapter about +3 BRAM36; VSR about 6 BRAM36 by the same rule.\n"
        "   - Zero online weight-write memory traffic; bipolar {-1, 0, +1} spikes avoid hardware multipliers.\n\n"
        "3. Existing HLS C++ Forward Core:\n"
        "   - Bit-exact C-simulation passes in fpga/hls/; HLS for the Track 3 adapters is not written yet."
    )
    draw_wrapped(dr, left_txt, 110, 268, F_SMALL, TEXT_MAIN, 790, line_gap=8)

    # Right card: Remaining FPGA work & board options
    dr.rounded_rectangle([970, 186, W - 80, 845], radius=14, fill=PANEL, outline=ACCENT_AMBER, width=2)
    dr.text((1000, 214), "Remaining Hardware Phase (Milestones M7' and M8)", font=F_CARD_H, fill=ACCENT_AMBER)
    right_txt = (
        "Why a Physical Board Is Needed Now:\n"
        "Current energy, latency and resource figures are analytic estimates. Synthesis and "
        "place-and-route need no board (free licence). The board is needed for Ethernet "
        "Hardware-in-the-Loop (HIL) with MuJoCo and for power: PL vs the same network as "
        "event-driven code on the board's ARM (H3a), and the static-power share (H3e).\n\n"
        "Target FPGA Board Options:\n"
        "  Option A (Check Lab First — Zynq-7020): PYNQ-Z2, Arty Z7-20, or ZedBoard "
        "(140 BRAM36, 220 DSP48). Fits the navigation stack or the locomotion stack, not both; pair with an external "
        "INA260/INA228 I2C current sensor (~18 EUR) for real power logging.\n\n"
        "  Option B (Best Value New Order — Zynq UltraScale+): AMD Kria KV260 Starter Kit (~260 EUR). "
        "Provides 144 BRAM36 + 64 UltraRAM and 1,248 DSPs; both layers (about 148 BRAM36 estimated) fit "
        "only with locomotion weights in UltraRAM. An Ultra96-V2 (ZU3EG, 216 BRAM36) also fits both.\n\n"
        "  Note: Boards with 50-60 BRAM (Basys 3, Arty A7-35T, Zybo Z7-10) are too small for on-chip weights."
    )
    draw_wrapped(dr, right_txt, 1000, 268, F_SMALL, TEXT_MAIN, 820, line_gap=8)

    # Bottom clean closing line
    dr.rounded_rectangle([80, 882, W - 80, 1032], radius=12, fill=(20, 27, 38), outline=BORDER, width=1)
    draw_wrapped(
        dr,
        "Summary: frozen spiking policies plus small reafferent spiking adapters and hand-designed correction pathways "
        "reduce failures under LiDAR rotation, steering bias and leg weakness in simulation; push recovery is exploratory. "
        "Estimated hardware: one layer per Zynq-7020, both layers on a Zynq UltraScale+ board. Controls X1/X2 and synthesis are next.",
        112, 910, F_CAP, TEXT_MAIN, W - 224, line_gap=8,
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
                      hold_end_s: float = 1.6, save_preview: Path | None = None):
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

    print("Rendering 18-scene 1080p full-thesis documentary...", flush=True)

    # 1. Cover slide
    enc.add_static(slide_cover(), 8.0, PREV_DIR / "01_cover.png")
    print("  [01/18] Cover slide", flush=True)

    # 2. Ch 1 — Go2 MuJoCo Physics & RL Walking Foundation (D2)
    enc.add_gif_scene(
        ROOT / "archive/D2_go2_rl_go2model/walk.gif", 0,
        "Building the Rigid-Body Quadruped Platform in MuJoCo",
        "Milestone D1-D2: Porting the Unitree Go2 model and training a baseline velocity-tracking walker",
        "What this clip shows",
        "Rather than using a simplified kinematic robot, the entire thesis runs on the rigid-body Unitree Go2 model "
        "in MuJoCo with torque actuators and ground contacts. An initial reinforcement-learning policy (MLP teacher) "
        "walks upright at 0.30 m and tracks forward, lateral, and turning velocity commands stably.",
        seconds=10.5, light_stage=False, hold_end_s=1.0, save_preview=PREV_DIR / "02_d2_walk.png",
    )
    print("  [02/18] D2 Go2 walk", flush=True)

    # 3. Ch 1 — Dynamic Arena & Sampling-MPC Teacher (D3, T1)
    enc.add_gif_scene(
        ROOT / "archive/T1_teacher_v2/compare_seed1013.gif", 0,
        "Dynamic Obstacle Arena and Privileged MPC Teacher",
        "Milestones D3 and T1: Raycast LiDAR navigation among static pillars and moving obstacles",
        "What this comparison shows",
        "We placed the walking Go2 inside a dynamic arena with raycast LiDAR, static obstacles, and moving agents. "
        "Because a static A-star planner (72% success) ignores obstacle velocity, we built a sampling-MPC teacher "
        "that predicts future obstacle motion and wall bounces, raising teacher success to 98%.",
        seconds=11.5, light_stage=True, hold_end_s=1.5, save_preview=PREV_DIR / "03_t1_mpc.png",
    )
    print("  [03/18] T1 MPC teacher", flush=True)

    # 4. Ch 2 — How the ALIF Spiking Neuron Works (M3, T2)
    enc.add_gif_scene(
        ROOT / "docs/explainer/alif_neuron.gif", 1,
        "Spiking Neural Control with Adaptive-Threshold Neurons (ALIF)",
        "Milestones M3 and R3: Replacing dense continuous activations with sparse binary spikes",
        "What this animation explains",
        "An Adaptive Leaky Integrate-and-Fire (ALIF) neuron accumulates incoming signals in its membrane voltage "
        "(blue) and emits a single binary spike only when crossing its threshold (red). After each spike, the "
        "threshold rises temporarily, preventing bursts and keeping average network firing sparse.",
        seconds=11.0, light_stage=True, hold_end_s=1.5, save_preview=PREV_DIR / "04_alif.png",
    )
    print("  [04/18] ALIF neuron", flush=True)

    # 5. Ch 2 — SNN Navigator Accuracy & Fair Energy Accounting (R3, E1)
    im_e1 = Image.open(ROOT / "archive/E1_energy_v2/fig_energy_v2.png").convert("RGB")
    enc.add_static(
        make_visual_frame(
            im_e1, 1,
            "SNN Navigator Performance and Hardware Energy Accounting",
            "Milestones R3 and E1: Distilling the MPC teacher into SNN v2 and measuring memory-inclusive energy",
            "What this graph explains",
            "Using sigma-delta LiDAR events and on-policy DAgger distillation, SNN v2 reaches 80.9% goal-reaching "
            "success, matching the 81.3% MLP baseline. When both arithmetic and SRAM memory reads are counted in "
            "8-bit integer hardware, SNN v2 uses 881 nJ per decision: 2.70 times less than a dense MLP and 1.37 times less "
            "than a sparse MLP, but about 17% more than its own equally sparse 3-bit quantised twin.",
            light_stage=True,
        ),
        seconds=12.0, save_preview=PREV_DIR / "05_energy_v2.png",
    )
    print("  [05/18] E1 energy accounting", flush=True)

    # 6. Ch 3 — Testing Classical Online Plasticity (M5, P3, E7, E2b)
    im_e2b = Image.open(ROOT / "archive/E2b_body_shifts/fig_forest_e2b.png").convert("RGB")
    enc.add_static(
        make_visual_frame(
            im_e2b, 2,
            "Where Classical Online Plasticity Hit a Wall",
            "Milestones M5, P3, E7, and E2b: Testing R-STDP, e-prop, and meta-learned weight updates under faults",
            "What this forest plot shows",
            "Across sensor, body (shown here, 0 gains out of 28 comparisons) and moving-world shifts, local weight-update "
            "rules were at best protective on the strong SNN v2 navigator. Exceptions: e-prop's dropout gain on older, weaker "
            "nets survived controls, and a threshold integral (D34) helped steering bias without changing weights. A single "
            "scalar reward cannot tell 55,808 synapses which sensor or joint experienced a fault.",
            light_stage=True,
        ),
        seconds=12.5, save_preview=PREV_DIR / "06_e2b_plasticity_wall.png",
    )
    print("  [06/18] E2b plasticity wall", flush=True)

    # 7. Ch 3 — Hardware Cost of Full-Network Plasticity (F2)
    im_f2 = Image.open(ROOT / "archive/F2_plasticity_engine/fig_datapath.png").convert("RGB")
    enc.add_static(
        make_visual_frame(
            im_f2, 2,
            "The Hardware Bottleneck of Online Synaptic Weight Updates",
            "Milestone F2: Bit-exact HLS C++ datapath for rank-1 e-prop with stochastic rounding on Zynq-7020",
            "What this architecture diagram shows",
            "Implementing online weight updates for the full SNN in HLS C++ is bit-exact in C-simulation, but the whole "
            "engine including the forward core is estimated (analytically) at 117 BRAM36 blocks (84% of a Zynq-7020), "
            "126 DSP slices, and per-lane random rounding hardware. "
            "This motivated searching for an adaptation method that does not rewrite policy weights online.",
            light_stage=True,
        ),
        seconds=12.0, save_preview=PREV_DIR / "07_f2_datapath.png",
    )
    print("  [07/18] F2 FPGA datapath", flush=True)

    # 8. Ch 4 — Extending Spiking Control to 50 Hz Locomotion (L8–L9)
    im_l9 = Image.open(ROOT / "archive/L9_mujoco_spiking_walker/figures/fig_energy_vs_tracking.png").convert("RGB")
    enc.add_static(
        make_visual_frame(
            im_l9, 3,
            "Extending Spiking Control Down to 50 Hz Quadruped Locomotion",
            "Milestones L8 and L9: Distilling a sparse two-step PopSAN spiking walker in MuJoCo",
            "What this scatter plot shows",
            "Each dot is a trained walking controller plotted by compute energy (horizontal, log scale) versus "
            "velocity tracking error (vertical). Our sparse two-step PopSAN walker (pink, left) walks all 140 held-out "
            "commands with zero falls at 26.3 nJ per step, compared to 127 nJ for a small MLP and 1,143 nJ for the teacher.",
            light_stage=True,
        ),
        seconds=12.0, save_preview=PREV_DIR / "08_l9_energy.png",
    )
    print("  [08/18] L9 energy vs tracking", flush=True)

    # 9. Ch 4 — Spiking Walker Verification & L-B Weak-Leg Wall
    enc.add_gif_scene(
        ROOT / "archive/L9_mujoco_spiking_walker/figures/ho_fwd0.6.gif", 3,
        "Nominal Spiking Gait and the Locomotion Plasticity Limit",
        "Milestones L9 and L-B: Clean walking on nominal hardware, but online rules destabilize weak-leg gaits",
        "What this clip and experiment L-B showed",
        "Under normal conditions the distilled two-step spiking walker tracks commands smoothly with zero falls. "
        "However, when we reduced rear-left leg torque to 60% in experiment L-B (72,000 episodes), two online "
        "locomotion rules increased failures and R-STDP only matched the frozen walker, so a different mechanism was needed.",
        seconds=10.5, light_stage=False, hold_end_s=1.2, save_preview=PREV_DIR / "09_l9_walk.png",
    )
    print("  [09/18] L9 nominal walk", flush=True)

    # 10. Ch 5 — Our Core Architecture Slide (Reafferent Spiking Adaptation)
    enc.add_static(slide_reafference_method(), 12.5, PREV_DIR / "10_method_slide.png")
    print("  [10/18] Reafference method slide", flush=True)

    # 11. Ch 5 — Navigation Triple Shift Live Clip (RTMA-v2)
    enc.add_gif_scene(
        ROOT / "archive/RTMA_v2_heavy/gifs/gif_04_triple_shift_chaos.gif", 4,
        "Navigation Adaptation Under Three Simultaneous Faults (Held-Out Combination)",
        "RTMA-v2: Steering bias (+0.6 rad/s), rotated LiDAR (+25 deg), and a 15-step command delay applied together at t = 3 s",
        "What improves in this selected episode",
        "The frozen navigator and integral threshold trim veer into obstacles once the triple shift begins. "
        "ReS-RMA-v2 (zero weight writes) infers all three faults in the bottom-left curves, wakes its 96-neuron "
        "spiking raster only after the shift onset, realigns the LiDAR scan, and guides the robot to the green goal.",
        seconds=14.0, light_stage=False, hold_end_s=1.8, save_preview=PREV_DIR / "11_nav_triple.png",
    )
    print("  [11/18] RTMA-v2 triple shift clip", flush=True)

    # 12. Ch 5 — Navigation 14-Condition Quantitative Results (RTMA-v2)
    im_nav = Image.open(ROOT / "archive/RTMA_v2_heavy/figures/fig_v2_success_14conds.png").convert("RGB")
    enc.add_static(
        make_visual_frame(
            im_nav, 4,
            "Navigation Adaptation Across 14 Shift Conditions (32,640 Episodes)",
            "RTMA-v2: Comparing ReS-RMA-v2 (float and INT8), Re-SMA-v2 (704 plastic synapses), and a non-spiking 1D-CNN",
            "What this bar chart shows",
            "Across 13 shift conditions, including 45-degree LiDAR rotations beyond the trained range and mid-episode "
            "reversals, ReS-RMA-v2 improves goal-reaching by an average of 15.5 points over the frozen navigator (exploratory "
            "summary). Simulated INT8 stays within 5 points of float. Against the non-spiking CNN adapter, none of the 14 "
            "differences is significant, and that CNN used an older training recipe.",
            light_stage=True,
        ),
        seconds=13.5, save_preview=PREV_DIR / "12_nav_bars.png",
    )
    print("  [12/18] RTMA-v2 14-cond bars", flush=True)

    # 13. Ch 6 — Locomotion Held-Out 3-Phase Mid-Stride Injury (L-RTMA)
    enc.add_gif_scene(
        ROOT / "archive/LRTMA_locomotion/gifs/gif_04_mid_stride_injury.gif", 5,
        "50 Hz Locomotion Under a Held-Out Three-Phase Mid-Stride Injury",
        "L-RTMA: Healthy walking (0-5 s), rear-left leg weakened to 50% (5-12 s), then swapped to front-right leg (12-20 s)",
        "What improves in this selected episode",
        "During the healthy phase, L-ReS-RMA fires at about 11%. When the "
        "rear-left leg weakens at 5 s, Frozen and L-RSTDP fall. L-ReS-RMA raises its spike rate to track the weak leg "
        "(gold curve), restores torque, and cleanly switches to the front-right leg (red curve) when the injury swaps at 12 s.",
        seconds=14.5, light_stage=False, hold_end_s=1.8, save_preview=PREV_DIR / "13_loco_midstride.png",
    )
    print("  [13/18] L-RTMA mid-stride clip", flush=True)

    # 14. Ch 6 — Locomotion Quantitative Results (L-RTMA)
    im_loco = Image.open(ROOT / "archive/LRTMA_locomotion/figures/fig_lrtma_task_failure.png").convert("RGB")
    enc.add_static(
        make_visual_frame(
            im_loco, 5,
            "Locomotion Failure Reduction Across 10 Physical Conditions (8,640 Episodes)",
            "L-RTMA: Task failure rate (lower is better) across single-leg, held-out dual-leg, mid-stride, and ice shifts",
            "What this figure shows",
            "L-RSTDP is about equal to the frozen walker (+1.2 pts). L-ReS-RMA (simulated INT8) lowers mean task failure "
            "by 20.3 points across nine shifts (float 19.3, CNN adapter 19.2: a tie), with the largest gains on weak front "
            "legs (44 to 59 points). These walkers are weaker than the archived one, and a hand-crafted-estimator control is still running.",
            light_stage=True,
        ),
        seconds=13.5, save_preview=PREV_DIR / "14_loco_bars.png",
    )
    print("  [14/18] L-RTMA task failure chart", flush=True)

    # 15. Ch 6 — Full-Stack All-Spiking Integration (Go2NavEnv)
    enc.add_gif_scene(
        ROOT / "archive/LRTMA_locomotion/gifs/gif_06_fullstack_actuator_asym.gif", 5,
        "Full-Stack Integration: Frozen SNN Navigator Over Adaptive Spiking Walker",
        "Go2NavEnv under dual-leg weakness (FL and RL at 60% torque), the body fault from E2b",
        "What improves in full-stack navigation",
        "High-level navigation plasticity could not prevent a weak leg from collapsing (E2b). Placing our adaptive "
        "walker underneath the frozen SNN navigator: in this selected episode float and simulated-INT8 L-ReS-RMA reach "
        "the goal. Over all episodes falls drop significantly, but the reach gain here is not significant; on rear-left "
        "weakness goal-reaching rises from 4.4% to 21-33% (45 paired units).",
        seconds=13.0, light_stage=True, hold_end_s=1.8, save_preview=PREV_DIR / "15_fullstack.png",
    )
    print("  [15/18] Full-stack Go2NavEnv clip", flush=True)

    # 16. Ch 6 — Push Recovery 4-Kick Standing Gauntlet (VSR)
    enc.add_gif_scene(
        ROOT / "archive/LRTMA_locomotion/push_recovery/gif_push_02_stand_4kick_gauntlet.gif", 5,
        "External Push Recovery: Spiking Vestibular Reflex (VSR, exploratory)",
        "Standing gauntlet: four rotating 182 N horizontal trunk impulses (0.10 s each) from right, front, left, and back",
        "What this reflex adds",
        "Initial push testing showed a survival gap against the MLP teacher. We then added (post hoc) a two-step spiking "
        "reflex that is off 99.6% of the time in calm standing and fires at each impact in this selected episode. Over all "
        "episodes, 4-kick survival is 18.1% (Frozen), 44.4% (float VSR), 52.8% (INT8 VSR) and 58.3% (teacher).",
        seconds=14.5, light_stage=False, hold_end_s=1.8, save_preview=PREV_DIR / "16_push_4kick.png",
    )
    print("  [16/18] Push 4-kick gauntlet clip", flush=True)

    # 17. Ch 6 — Double Dissociation: Broken Front Leg + 150 N Kick
    enc.add_gif_scene(
        ROOT / "archive/LRTMA_locomotion/push_recovery/gif_push_03_weak_FR05_kick_synergy.gif", 5,
        "Combined Faults: Weak Front Leg (50%) Plus 150 N Sideways Kick",
        "Selected episode comparing slow reafferent torque restoration (L-ReS-RMA) with the fast balance reflex (VSR)",
        "What this selected episode shows",
        "Frozen falls from the weak leg before the kick arrives. Slow reafference alone (L-ReS-RMA) stays upright "
        "until impact, then falls from the sudden impulse. Fast reflex alone (Frozen+VSR) survives the kick, then "
        "later collapses. Combined (simulated INT8) stays upright here. All episodes: INT8 54.2%, float 45.8%, teacher 54.2%; exploratory.",
        seconds=14.0, light_stage=False, hold_end_s=1.8, save_preview=PREV_DIR / "17_push_synergy.png",
    )
    print("  [17/18] Push broken-leg double dissociation clip", flush=True)

    # 18. Ch 7 — Hardware Readiness & FPGA Next Step
    enc.add_static(slide_fpga_roadmap(), 13.0, PREV_DIR / "18_fpga_roadmap.png")
    print("  [18/18] FPGA roadmap slide", flush=True)

    enc.close()
    mb = OUT_MP4.stat().st_size / (1024.0 * 1024.0)
    dur = enc.total_frames / FPS
    print(f"\nBUILT 1080p VIDEO: {OUT_MP4} | {dur:.1f} s ({int(dur//60)}m {int(dur%60):02d}s) | {mb:.2f} MB | {W}x{H} @ {FPS}fps", flush=True)


if __name__ == "__main__":
    main()
