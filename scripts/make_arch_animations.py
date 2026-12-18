"""Generate three 1764x702 high-resolution scientific animations for the thesis journey video
and standalone slides:
  1. docs/meeting_hatzilygeroudis/visuals/anim_snn_architecture.gif
  2. docs/meeting_hatzilygeroudis/visuals/anim_fpga_architecture.gif
  3. docs/meeting_hatzilygeroudis/visuals/anim_closed_loop_v31.gif

All numbers are strictly post-audit verified against:
  - docs/meeting_hatzilygeroudis/MEETING_BRIEF_2026-12.md
  - archive/F5_walker_fpga/README.md and fullstack.md
  - archive/V3_1_gated_closed_loop/README.md
  - archive/T1_terrain_walker/README.md and archive/LC5_terrain_walker_stack/README.md
"""
from __future__ import annotations

import math
import os
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "docs/meeting_hatzilygeroudis/visuals"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Exact 1:1 match to the 1080p video stage (avail_w=1764, avail_h=702)
W, H = 1764, 702
FPS = 20

# Palette matching make_thesis_journey_video.py
BG = (11, 14, 20)
CARD = (20, 26, 37)
CARD_ALT = (26, 33, 47)
BORDER = (58, 70, 92)
BORDER_DIM = (40, 49, 66)

BLUE = (64, 175, 225)
BLUE_DIM = (32, 82, 112)
TEAL = (48, 195, 155)
TEAL_DIM = (24, 92, 76)
CYAN = (96, 218, 240)
AMBER = (225, 170, 75)
AMBER_DIM = (115, 86, 38)
RED = (218, 92, 92)
RED_DIM = (112, 46, 46)
PURPLE = (158, 134, 232)

TEXT = (240, 244, 250)
SUB = (176, 188, 206)
DIM = (118, 130, 148)


def load_font(size: int, bold: bool = False):
    candidates = [
        "C:/Windows/Fonts/segoeuib.ttf" if bold else "C:/Windows/Fonts/segoeui.ttf",
        "C:/Windows/Fonts/arialbd.ttf" if bold else "C:/Windows/Fonts/arial.ttf",
    ]
    for p in candidates:
        if os.path.exists(p):
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


F_H1 = load_font(24, bold=True)
F_H2 = load_font(20, bold=True)
F_H3 = load_font(17, bold=True)
F_BODY = load_font(16, bold=False)
F_SM = load_font(15, bold=False)
F_SM_B = load_font(15, bold=True)
F_XS = load_font(13, bold=False)
F_XS_B = load_font(13, bold=True)


def blend(c1, c2, a: float):
    a = max(0.0, min(1.0, a))
    return tuple(int(round(c1[i] * (1 - a) + c2[i] * a)) for i in range(3))


def ease_out_cubic(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return 1.0 - (1.0 - t) ** 3


def draw_centered(dr: ImageDraw.ImageDraw, cx: float, cy: float, text: str, font, fill):
    bbox = dr.textbbox((0, 0), text, font=font)
    tw = bbox[2] - bbox[0]
    th = bbox[3] - bbox[1]
    dr.text((cx - tw / 2, cy - th / 2 - bbox[1] / 2), text, font=font, fill=fill)


def draw_arrow(dr: ImageDraw.ImageDraw, x0: float, y0: float, x1: float, y1: float,
               color, width: int = 2, head: int = 8):
    dr.line([(x0, y0), (x1, y1)], fill=color, width=width)
    ang = math.atan2(y1 - y0, x1 - x0)
    lx = x1 - head * math.cos(ang - 0.45)
    ly = y1 - head * math.sin(ang - 0.45)
    rx = x1 - head * math.cos(ang + 0.45)
    ry = y1 - head * math.sin(ang + 0.45)
    dr.polygon([(x1, y1), (lx, ly), (rx, ry)], fill=color)


def draw_glow_dot(dr: ImageDraw.ImageDraw, x: float, y: float, r: float, color):
    # Soft outer ring + bright core
    outer = blend(BG, color, 0.38)
    dr.ellipse([x - r * 1.9, y - r * 1.9, x + r * 1.9, y + r * 1.9], fill=outer)
    dr.ellipse([x - r, y - r, x + r, y + r], fill=color)
    dr.ellipse([x - r * 0.45, y - r * 0.45, x + r * 0.45, y + r * 0.45], fill=(245, 250, 255))


def draw_box(dr: ImageDraw.ImageDraw, x0: int, y0: int, x1: int, y1: int,
             title: str, sub: str = "", fill=CARD_ALT, outline=BORDER,
             title_col=TEXT, sub_col=SUB, radius: int = 8, width: int = 2):
    dr.rounded_rectangle([x0, y0, x1, y1], radius=radius, fill=fill, outline=outline, width=width)
    cx = (x0 + x1) / 2
    if sub:
        draw_centered(dr, cx, y0 + (y1 - y0) * 0.35, title, F_SM_B, title_col)
        draw_centered(dr, cx, y0 + (y1 - y0) * 0.69, sub, F_XS, sub_col)
    else:
        draw_centered(dr, cx, (y0 + y1) / 2, title, F_SM_B, title_col)


def save_gif(frames: list[Image.Image], path: Path, fps: int = FPS):
    dur_ms = int(round(1000 / fps))
    # Quantize with a single high-quality adaptive palette per frame
    pal_frames = [f.quantize(colors=192, method=Image.Quantize.FASTOCTREE, dither=Image.Dither.NONE) for f in frames]
    pal_frames[0].save(
        path,
        save_all=True,
        append_images=pal_frames[1:],
        duration=dur_ms,
        loop=0,
        optimize=False,
    )
    # Also save 3 key preview PNGs for visual QA
    for tag, frac in [("p25", 0.25), ("p55", 0.55), ("p88", 0.88)]:
        idx = min(len(frames) - 1, int(round(frac * (len(frames) - 1))))
        frames[idx].save(path.with_name(f"{path.stem}_{tag}.png"))
    mb = path.stat().st_size / (1024 * 1024)
    print(f"  Saved {path.name} ({len(frames)} frames, {len(frames)/fps:.1f}s, {mb:.2f} MB)", flush=True)


# =============================================================================
# ANIMATION 1: SNN Architectures & Model Scale (Navigator, Flat Walker, Terrain Walker)
# =============================================================================
def build_snn_architecture_anim():
    n_frames = 180  # 9.0 s @ 20 fps
    frames: list[Image.Image] = []

    # Deterministic sparse connection indices for crisp neural schematics
    rng = np.random.default_rng(42)
    # Generate sparse edges between layer columns for each card
    def make_edges(n_a: int, n_b: int, p: float):
        edges = []
        for i in range(n_a):
            for j in range(n_b):
                if rng.random() < p:
                    edges.append((i, j, float(rng.random())))
        return edges

    edges_nav = [make_edges(6, 8, 0.36), make_edges(8, 8, 0.32), make_edges(8, 4, 0.48)]
    edges_l9 = [make_edges(5, 8, 0.38), make_edges(8, 6, 0.34), make_edges(6, 6, 0.34), make_edges(6, 5, 0.42)]
    edges_t1_top = [make_edges(5, 5, 0.45)]
    edges_t1_main = [make_edges(7, 7, 0.32), make_edges(7, 7, 0.32), make_edges(7, 5, 0.40)]

    def draw_layer_column(dr, x, y_top, y_bot, n_nodes, col, active_mask=None):
        ys = np.linspace(y_top, y_bot, n_nodes)
        pts = []
        for idx, y in enumerate(ys):
            is_act = active_mask[idx] if active_mask is not None else False
            r = 7 if n_nodes <= 6 else 6
            fill = col if is_act else blend(CARD, col, 0.25)
            out = (240, 248, 255) if is_act else col
            dr.ellipse([x - r, y - r, x + r, y + r], fill=fill, outline=out, width=1)
            pts.append((x, float(y)))
        return pts

    def draw_synapse_wave(dr, pts_a, pts_b, edges, progress, col, sparse_bias=0.35):
        # Static subtle wires
        wire_col = blend(CARD, col, 0.16)
        for i, j, phase in edges:
            dr.line([pts_a[i], pts_b[j]], fill=wire_col, width=1)
        # Moving spike pulses
        if 0.0 <= progress <= 1.0:
            for i, j, phase in edges:
                # Only a sparse subset fires (sparse spiking!)
                if phase > sparse_bias:
                    continue
                x0, y0 = pts_a[i]
                x1, y1 = pts_b[j]
                px = x0 + (x1 - x0) * progress
                py = y0 + (y1 - y0) * progress
                dr.line([(x0, y0), (x1, y1)], fill=blend(CARD, col, 0.42), width=1)
                draw_glow_dot(dr, px, py, 3.3, col)

    for fi in range(n_frames):
        t = fi / FPS  # 0..9.0 s
        im = Image.new("RGB", (W, H), BG)
        dr = ImageDraw.Draw(im)

        # Header strip
        dr.text((22, 12), "Three Spiking Neural Architectures and Their Compute Footprint", font=F_H1, fill=TEXT)
        dr.text((1330, 16), "Exact int8 weights & analytic energy", font=F_BODY, fill=SUB)

        # --- THREE ARCHITECTURE CARDS (y = 50 .. 462) ---
        card_specs = [
            (20, 578, "1. Navigation SNN (SNN v2 · 25 Hz)", BLUE, "T = 5 ticks / decision",
             "317,952 int8 weights  |  881 nJ/decision  |  80.9% success"),
            (598, 1166, "2. Flat Walker (L9 PopSAN · 50 Hz)", CYAN, "T = 2 ticks + state carry",
             "109,688 int8 weights  |  26.3 nJ/step  |  0/420 held-out falls"),
            (1186, 1744, "3. Terrain Walker (T1 S* · 50 Hz)", TEAL, "T = 2 ticks, fresh reset",
             "174,784 int8 weights  |  329 nJ/step  |  96/96 on 10 cm stairs"),
        ]
        for x0, x1, title, col, tick_lbl, foot in card_specs:
            dr.rounded_rectangle([x0, 50, x1, 462], radius=12, fill=CARD, outline=BORDER, width=2)
            dr.rectangle([x0 + 12, 50, x1 - 12, 54], fill=col)
            dr.text((x0 + 18, 64), title, font=F_H2, fill=col)
            # Footer bar
            dr.rounded_rectangle([x0 + 14, 418, x1 - 14, 450], radius=6, fill=(14, 19, 28), outline=BORDER_DIM, width=1)
            draw_centered(dr, (x0 + x1) / 2, 434, foot, F_XS_B, TEXT)

        # ---- Card 1: SNN v2 Navigator (T = 5 ticks cycling continuously) ----
        cyc1 = (t * 1.4) % 5.0
        cur_tick1 = int(cyc1) + 1
        sub_p1 = cyc1 - int(cyc1)  # 0..1 within current tick
        # Tick pills (1..5)
        for tk in range(1, 6):
            px0 = 40 + (tk - 1) * 54
            active = (tk == cur_tick1)
            dr.rounded_rectangle([px0, 96, px0 + 46, 120], radius=5,
                                 fill=BLUE if active else (16, 22, 32),
                                 outline=BLUE if active else BORDER_DIM, width=1)
            draw_centered(dr, px0 + 23, 108, f"t={tk}", F_XS_B, (10, 14, 20) if active else DIM)
        dr.text((318, 100), "Sigma-delta ON/OFF events", font=F_XS, fill=SUB)

        xs1 = [96, 232, 370, 506]
        lbls1 = [("Input 105", "32 LiDAR + 64 evt"),
                 ("ALIF 1 512", "sparse ~6%"),
                 ("ALIF 2 512", "sparse ~3%"),
                 ("Out 4", "F / L / R / B")]
        pts1 = []
        # Determine active nodes pulsing when wave passes each stage
        for s_idx, (lx, n_nd) in enumerate(zip(xs1, [6, 8, 8, 4])):
            stage_phase = sub_p1 * 3.0 - s_idx
            mask = [(abs(stage_phase) < 0.45 and ((k + cur_tick1) % 3 == 0)) for k in range(n_nd)]
            pts1.append(draw_layer_column(dr, lx, 164, 344, n_nd, BLUE, mask))
            draw_centered(dr, lx, 143, lbls1[s_idx][0], F_XS_B, TEXT)
            draw_centered(dr, lx, 374, lbls1[s_idx][1], F_XS, SUB)
        for seg in range(3):
            prog = sub_p1 * 3.0 - seg
            draw_synapse_wave(dr, pts1[seg], pts1[seg + 1], edges_nav[seg], prog, BLUE, sparse_bias=0.34)
        # Re-draw nodes on top of wires
        for s_idx, (lx, n_nd) in enumerate(zip(xs1, [6, 8, 8, 4])):
            stage_phase = sub_p1 * 3.0 - s_idx
            mask = [(abs(stage_phase) < 0.45 and ((k + cur_tick1) % 3 == 0)) for k in range(n_nd)]
            draw_layer_column(dr, lx, 164, 344, n_nd, BLUE, mask)

        # ---- Card 2: L9 PopSAN Flat Walker (T = 2 + state carry) ----
        cyc2 = (t * 1.1) % 2.0
        cur_tick2 = int(cyc2) + 1
        sub_p2 = cyc2 - int(cyc2)
        for tk in range(1, 3):
            px0 = 618 + (tk - 1) * 66
            active = (tk == cur_tick2)
            dr.rounded_rectangle([px0, 96, px0 + 56, 120], radius=5,
                                 fill=CYAN if active else (16, 22, 32),
                                 outline=CYAN if active else BORDER_DIM, width=1)
            draw_centered(dr, px0 + 28, 108, f"t={tk}/2", F_XS_B, (10, 14, 20) if active else DIM)
        dr.text((760, 100), "Membrane state carried across 50 Hz steps", font=F_XS, fill=SUB)

        xs2 = [652, 764, 876, 988, 1106]
        ns2 = [5, 8, 6, 6, 5]
        l2_top = ["Proprio 48", "Gauss 480", "LIF 128x2", "LIF 128", "Pop 120->12"]
        l2_bot = ["IMU+joints", "10 fields", "sparse", "state carry", "12 joints"]
        pts2 = []
        for s_idx, (lx, n_nd) in enumerate(zip(xs2, ns2)):
            stage_phase = sub_p2 * 4.0 - s_idx
            mask = [(abs(stage_phase) < 0.48 and ((k + cur_tick2) % 3 == 0)) for k in range(n_nd)]
            pts2.append(draw_layer_column(dr, lx, 168, 340, n_nd, CYAN, mask))
            draw_centered(dr, lx, 145, l2_top[s_idx], F_XS_B, TEXT)
            draw_centered(dr, lx, 366, l2_bot[s_idx], F_XS, SUB)
        for seg in range(4):
            prog = sub_p2 * 4.0 - seg
            draw_synapse_wave(dr, pts2[seg], pts2[seg + 1], edges_l9[seg], prog, CYAN, sparse_bias=0.30)
        for s_idx, (lx, n_nd) in enumerate(zip(xs2, ns2)):
            stage_phase = sub_p2 * 4.0 - s_idx
            mask = [(abs(stage_phase) < 0.48 and ((k + cur_tick2) % 3 == 0)) for k in range(n_nd)]
            draw_layer_column(dr, lx, 168, 340, n_nd, CYAN, mask)
        # State-carry feedback arc under hidden layers (text neatly centered inside arc)
        dr.arc([864, 354, 1000, 412], start=15, end=165, fill=AMBER, width=2)
        draw_arrow(dr, 874, 392, 867, 384, AMBER, width=2, head=7)
        draw_centered(dr, 932, 392, "carried state", F_XS_B, AMBER)

        # ---- Card 3: T1 S* Terrain Walker (Dual stream: 187->64 scan + 48 proprio -> 256x3 -> 12) ----
        cyc3 = (t * 1.1) % 2.0
        cur_tick3 = int(cyc3) + 1
        sub_p3 = cyc3 - int(cyc3)
        for tk in range(1, 3):
            px0 = 1206 + (tk - 1) * 66
            active = (tk == cur_tick3)
            dr.rounded_rectangle([px0, 96, px0 + 56, 120], radius=5,
                                 fill=TEAL if active else (16, 22, 32),
                                 outline=TEAL if active else BORDER_DIM, width=1)
            draw_centered(dr, px0 + 28, 108, f"t={tk}/2", F_XS_B, (10, 14, 20) if active else DIM)
        dr.text((1350, 100), "scan 187->64: 63% of saving vs MLP", font=F_XS, fill=SUB)

        # Top branch: 187 height rays -> 64 LIF scan encoder
        p_scan_in = draw_layer_column(dr, 1236, 162, 246, 5, AMBER)
        p_scan_64 = draw_layer_column(dr, 1346, 162, 246, 5, TEAL)
        draw_centered(dr, 1236, 143, "Scan 187", F_XS_B, AMBER)
        draw_centered(dr, 1346, 143, "LIF 64", F_XS_B, TEAL)
        draw_synapse_wave(dr, p_scan_in, p_scan_64, edges_t1_top[0], sub_p3 * 3.5, AMBER, sparse_bias=0.45)

        # Bottom branch: 48 proprio
        p_prop_in = draw_layer_column(dr, 1346, 286, 352, 4, BLUE)
        draw_centered(dr, 1246, 319, "Proprio 48", F_XS_B, BLUE)
        draw_arrow(dr, 1294, 319, 1330, 319, BLUE, width=2, head=7)

        # Combined trunk: [64+48=112] -> 256 -> 256 -> 256 -> 12 membrane readout
        xs3 = [1438, 1528, 1618, 1702]
        ns3 = [7, 7, 7, 5]
        l3_top = ["LIF 256", "LIF 256", "LIF 256", "Out 12"]
        l3_bot = ["concat 112", "3.1x sparse", "no carry", "membrane"]
        pts3 = []
        for s_idx, (lx, n_nd) in enumerate(zip(xs3, ns3)):
            stage_phase = sub_p3 * 3.5 - (s_idx + 0.7)
            mask = [(abs(stage_phase) < 0.5 and ((k + cur_tick3) % 3 == 0)) for k in range(n_nd)]
            pts3.append(draw_layer_column(dr, lx, 168, 344, n_nd, TEAL, mask))
            draw_centered(dr, lx, 143, l3_top[s_idx], F_XS_B, TEXT)
            draw_centered(dr, lx, 372, l3_bot[s_idx], F_XS, SUB)
        # Connect scan_64 & proprio to first trunk column
        for p in p_scan_64:
            dr.line([p, pts3[0][1]], fill=blend(CARD, TEAL, 0.28), width=1)
        for p in p_prop_in:
            dr.line([p, pts3[0][5]], fill=blend(CARD, BLUE, 0.28), width=1)
        for seg in range(3):
            prog = sub_p3 * 3.5 - (seg + 0.7)
            draw_synapse_wave(dr, pts3[seg], pts3[seg + 1], edges_t1_main[seg], prog, TEAL, sparse_bias=0.30)
        # Redraw nodes cleanly on top
        draw_layer_column(dr, 1236, 162, 246, 5, AMBER, [sub_p3 < 0.35 and k % 2 == 0 for k in range(5)])
        draw_layer_column(dr, 1346, 162, 246, 5, TEAL, [0.2 < sub_p3 < 0.55 and k % 2 == 0 for k in range(5)])
        draw_layer_column(dr, 1346, 286, 352, 4, BLUE, [0.2 < sub_p3 < 0.55 and k % 2 == 0 for k in range(4)])
        for s_idx, (lx, n_nd) in enumerate(zip(xs3, ns3)):
            stage_phase = sub_p3 * 3.5 - (s_idx + 0.7)
            mask = [(abs(stage_phase) < 0.5 and ((k + cur_tick3) % 3 == 0)) for k in range(n_nd)]
            draw_layer_column(dr, lx, 168, 344, n_nd, TEAL, mask)

        # --- BOTTOM PANEL (y = 478 .. 686): Animated Parameter Count & Energy Comparison ---
        grow = ease_out_cubic(min(1.0, t / 2.2))

        # Left panel: Model Size (int8 weights)
        dr.rounded_rectangle([20, 478, 868, 686], radius=12, fill=CARD, outline=BORDER, width=2)
        dr.text((40, 492), "Model Size Comparison (Exact INT8 Synaptic Weights)", font=F_H3, fill=TEXT)
        size_rows = [
            ("SNN v2 Navigator (25 Hz)", 317952, 340000, BLUE, "317,952"),
            ("T1 S* Terrain Walker (50 Hz)", 174784, 340000, TEAL, "174,784"),
            ("L9 PopSAN Flat Walker (50 Hz)", 109688, 340000, CYAN, "109,688"),
            ("Spiking Adapters (ReS-RMA / L-ReS)", 13632, 340000, AMBER, "13,632  (~4% of nav)"),
        ]
        by = 528
        for lbl, val, vmax, col, txt in size_rows:
            dr.text((40, by + 3), lbl, font=F_SM, fill=SUB)
            bx0, bx1 = 330, 686
            dr.rounded_rectangle([bx0, by + 2, bx1, by + 24], radius=5, fill=(14, 19, 28))
            fw = max(6, int(round((bx1 - bx0) * (val / vmax) * grow)))
            dr.rounded_rectangle([bx0, by + 2, bx0 + fw, by + 24], radius=5, fill=col)
            dr.text((bx1 + 14, by + 3), txt, font=F_XS_B, fill=TEXT)
            by += 37

        # Right panel: Compute Energy per Step (nJ)
        dr.rounded_rectangle([894, 478, 1744, 686], radius=12, fill=CARD, outline=BORDER, width=2)
        dr.text((914, 492), "Analytic INT8 Compute Energy per Decision / Step (Lower is Better)", font=F_H3, fill=TEXT)
        eng_rows = [
            ("T1 MLP Teacher (dense)", 2052.0, 2200.0, RED, "2,052 nJ"),
            ("L9 MLP Teacher (dense)", 1143.0, 2200.0, (170, 120, 120), "1,143 nJ"),
            ("SNN v2 Navigator (25 Hz)", 881.0, 2200.0, BLUE, "881 nJ"),
            ("T1 S* Terrain SNN (50 Hz)", 329.0, 2200.0, TEAL, "329 nJ  (0.16x teacher)"),
            ("L9 PopSAN Walker (50 Hz)", 26.3, 2200.0, CYAN, "26.3 nJ  (0.023x teacher)"),
        ]
        by = 524
        for lbl, val, vmax, col, txt in eng_rows:
            dr.text((914, by + 1), lbl, font=F_XS, fill=SUB)
            bx0, bx1 = 1152, 1546
            dr.rounded_rectangle([bx0, by + 1, bx1, by + 20], radius=4, fill=(14, 19, 28))
            fw = max(6, int(round((bx1 - bx0) * (val / vmax) * grow)))
            dr.rounded_rectangle([bx0, by + 1, bx0 + fw, by + 20], radius=4, fill=col)
            dr.text((bx1 + 12, by + 1), txt, font=F_XS_B, fill=TEXT)
            by += 31

        frames.append(im)

    save_gif(frames, OUT_DIR / "anim_snn_architecture.gif", fps=FPS)


# =============================================================================
# ANIMATION 2: FPGA Hardware Architecture & Real Vivado Post-Route Utilization (F3-F5)
# =============================================================================
def build_fpga_architecture_anim():
    n_frames = 200  # 10.0 s @ 20 fps
    frames: list[Image.Image] = []

    for fi in range(n_frames):
        t = fi / FPS  # 0..10.0 s
        im = Image.new("RGB", (W, H), BG)
        dr = ImageDraw.Draw(im)

        dr.text((22, 12), "FPGA Hardware-in-the-Loop Architecture and Vivado Fit (7020 post-route; full stack + KV260 = estimates)", font=F_H1, fill=TEXT)
        dr.text((1350, 16), "Milestones F3, F4, F5 (no board needed)", font=F_BODY, fill=SUB)

        # --- TOP SECTION (y = 50 .. 366): Live Closed-Loop HIL Hardware Block Diagram ---
        dr.rounded_rectangle([20, 50, 1744, 366], radius=12, fill=CARD, outline=BORDER, width=2)
        dr.text((40, 62), "Closed-Loop Hardware-in-the-Loop (HIL) Dataflow Between Physics PC and Zynq SoC", font=F_H3, fill=TEXT)

        # 4-stage loop cycle (every 2.5 s one full round-trip highlight)
        loop_p = (t * 0.45) % 1.0  # 0..1

        # 1. Host PC box
        pc_hi = (loop_p < 0.16 or loop_p > 0.86)
        draw_box(dr, 44, 114, 344, 326, "", "",
                 fill=(24, 36, 52) if pc_hi else CARD_ALT,
                 outline=BLUE if pc_hi else BORDER, radius=10, width=3 if pc_hi else 2)
        dr.text((64, 128), "Host PC (Simulation)", font=F_H2, fill=BLUE)
        dr.text((64, 162), "MuJoCo Rigid-Body Go2", font=F_BODY, fill=TEXT)
        dr.text((64, 190), "Physics loop: 250 Hz", font=F_SM, fill=SUB)
        dr.text((64, 218), "Sends: 32 LiDAR + 48 proprio", font=F_SM, fill=SUB)
        dr.text((64, 246), "Applies: 12 joint PD targets", font=F_SM, fill=SUB)
        dr.rounded_rectangle([64, 282, 324, 312], radius=6, fill=(14, 20, 30), outline=BLUE_DIM, width=1)
        draw_centered(dr, 194, 297, "UDP Client / Logger", F_XS_B, CYAN)

        # Ethernet arrows between Host PC (344) and Zynq PS (530)
        # Top arrow: Obs ->
        draw_arrow(dr, 352, 178, 522, 178, BLUE, width=3, head=10)
        draw_centered(dr, 437, 156, "Gigabit Ethernet UDP", F_XS_B, BLUE)
        draw_centered(dr, 437, 196, "obs packet ->", F_XS, SUB)
        # Bottom arrow: <- Actions
        draw_arrow(dr, 522, 268, 352, 268, TEAL, width=3, head=10)
        draw_centered(dr, 437, 290, "<- commands / joints", F_XS, TEAL)

        # Packet dots on Ethernet
        if 0.08 <= loop_p <= 0.30:
            q = (loop_p - 0.08) / 0.22
            draw_glow_dot(dr, 356 + q * 162, 178, 5.5, CYAN)
        if 0.72 <= loop_p <= 0.94:
            q = (loop_p - 0.72) / 0.22
            draw_glow_dot(dr, 518 - q * 162, 268, 5.5, TEAL)

        # 2. Zynq SoC Chip Enclosure (x = 530 .. 1720)
        dr.rounded_rectangle([530, 96, 1720, 348], radius=12, fill=(15, 20, 30), outline=AMBER, width=2)
        dr.rounded_rectangle([546, 84, 948, 108], radius=5, fill=AMBER)
        draw_centered(dr, 747, 96, "AMD / Xilinx Zynq SoC (Zynq-7020 or Kria KV260)", F_XS_B, (15, 18, 24))

        # 2a. ARM PS Box
        ps_hi = (0.24 <= loop_p <= 0.42) or (0.64 <= loop_p <= 0.78)
        draw_box(dr, 550, 122, 818, 328, "", "",
                 fill=(30, 34, 48) if ps_hi else CARD_ALT,
                 outline=AMBER if ps_hi else BORDER, radius=10, width=3 if ps_hi else 2)
        dr.text((570, 136), "ARM CPU (PS)", font=F_H2, fill=AMBER)
        dr.text((570, 170), "Cortex-A9 / A53 Linux", font=F_BODY, fill=TEXT)
        dr.text((570, 200), "PYNQ / C++ Runtime", font=F_SM, fill=SUB)
        dr.text((570, 228), "Packs INT8 input vectors", font=F_SM, fill=SUB)
        dr.text((570, 256), "Streams over AXI-DMA", font=F_SM, fill=SUB)
        dr.rounded_rectangle([570, 286, 798, 314], radius=6, fill=(18, 22, 32), outline=AMBER_DIM, width=1)
        draw_centered(dr, 684, 300, "No neural math on CPU", F_XS_B, AMBER)

        # AXI-DMA arrows between ARM PS (818) and PL Fabric (974)
        draw_arrow(dr, 826, 182, 966, 182, AMBER, width=3, head=10)
        draw_centered(dr, 896, 160, "AXI4-Stream", F_XS_B, AMBER)
        draw_centered(dr, 896, 200, "DMA in ->", F_XS, SUB)
        draw_arrow(dr, 966, 268, 826, 268, TEAL, width=3, head=10)
        draw_centered(dr, 896, 290, "<- DMA out", F_XS, TEAL)

        if 0.30 <= loop_p <= 0.48:
            q = (loop_p - 0.30) / 0.18
            draw_glow_dot(dr, 830 + q * 132, 182, 5.0, AMBER)
        if 0.58 <= loop_p <= 0.74:
            q = (loop_p - 0.58) / 0.16
            draw_glow_dot(dr, 962 - q * 132, 268, 5.0, TEAL)

        # 2b. PL Fabric Box containing the 4 real synthesized HLS cores
        pl_hi = (0.42 <= loop_p <= 0.64)
        dr.rounded_rectangle([974, 118, 1700, 334], radius=10,
                             fill=(18, 32, 38) if pl_hi else (18, 24, 34),
                             outline=TEAL if pl_hi else BORDER, width=3 if pl_hi else 2)
        dr.text((992, 128), "Programmable Logic Fabric (PL · Vitis HLS C++ · On-Chip BRAM / URAM)",
                font=F_SM_B, fill=TEAL)

        # 2x2 Grid of synthesized IP cores
        cores = [
            (992, 158, 1336, 238, "snn_infer (Nav Core · F4)",
             "94 BRAM36 · 25 DSP · 7,148 LUT · 151 us", BLUE, True),
            (1352, 158, 1682, 238, "plast_engine (Optional F2/F4)",
             "+35 BRAM · +107 DSP · +18.3k LUT", PURPLE, False),
            (992, 248, 1336, 322, "walker_infer (PopSAN · F5)",
             "34.5 BRAM · 2 DSP · 4,965 LUT · bit-exact", CYAN, True),
            (1352, 248, 1682, 322, "loco_adapter (L-ReS-RMA · F5)",
             "10.5 BRAM · 3 DSP · 6,449 LUT · bit-exact", TEAL, True),
        ]
        for cx0, cy0, cx1, cy1, c_title, c_sub, c_col, active_core in cores:
            pulse = 0.25 + 0.25 * math.sin(t * 7.0) if (pl_hi and active_core) else 0.0
            bg_c = blend(CARD_ALT, c_col, pulse)
            dr.rounded_rectangle([cx0, cy0, cx1, cy1], radius=8, fill=bg_c, outline=c_col, width=2)
            dr.text((cx0 + 12, cy0 + 10), c_title, font=F_SM_B, fill=c_col)
            dr.text((cx0 + 12, cy0 + 38), c_sub, font=F_XS, fill=TEXT)

        # --- BOTTOM SECTION (y = 382 .. 686): Real Vivado Post-Route Fit Comparison ---
        grow = ease_out_cubic(min(1.0, t / 2.6))

        # Left chart: Zynq-7020
        dr.rounded_rectangle([20, 382, 868, 686], radius=12, fill=CARD, outline=BORDER, width=2)
        dr.text((40, 396), "Zynq-7020 Fit (F4 rows post-route, others est. · 100 MHz)", font=F_H3, fill=BLUE)
        dr.text((40, 420), "Budget: 140 BRAM36 · 220 DSP48 · 53,200 LUT (no URAM)", font=F_XS, fill=SUB)

        z7020_rows = [
            ("Nav Inference only (F4)", 67.1, 11.4, 13.4, "FITS", TEAL),
            ("Nav + On-Chip Learning (F4)", 92.1, 60.0, 48.0, "FITS", TEAL),
            ("Full Inference Stack (F5)", 99.3, 13.6, 34.9, "TIGHT (est.)", AMBER),
            ("Full Stack + Learning", 124.3, 62.3, 69.3, "OVERFLOW", RED),
        ]
        ry = 454
        for lbl, bram, dsp, lut, badge, bcol in z7020_rows:
            dr.text((40, ry), lbl, font=F_SM_B, fill=TEXT)
            # Status pill
            dr.rounded_rectangle([726, ry - 2, 848, ry + 22], radius=5, fill=blend(CARD, bcol, 0.22), outline=bcol, width=1)
            draw_centered(dr, 787, ry + 10, badge, F_XS_B, bcol)
            # Mini stacked bars for BRAM, DSP, LUT (generous gap before right status badge)
            bx0, bx_w = 274, 290
            # BRAM bar (primary bottleneck)
            dr.rectangle([bx0, ry + 1, bx0 + bx_w, ry + 14], fill=(14, 19, 28))
            # 100% tick mark at 78% of bar width so 124% overflow is visually obvious!
            x100 = bx0 + int(bx_w * 0.78)
            dr.line([(x100, ry - 2), (x100, ry + 34)], fill=(120, 130, 145), width=1)
            bram_col = RED if bram > 100 else (AMBER if bram > 95 else BLUE)
            bw = int(round((bx_w * 0.78) * (bram / 100.0) * grow))
            dr.rectangle([bx0, ry + 1, min(bx0 + bx_w, bx0 + bw), ry + 14], fill=bram_col)
            dr.text((bx0 + bx_w + 10, ry - 2), f"BRAM {bram:.1f}%", font=F_XS_B, fill=bram_col)

            # DSP + LUT compact sub-bar
            dr.rectangle([bx0, ry + 19, bx0 + bx_w, ry + 30], fill=(14, 19, 28))
            lw = int(round((bx_w * 0.78) * (lut / 100.0) * grow))
            dr.rectangle([bx0, ry + 19, min(bx0 + bx_w, bx0 + lw), ry + 30], fill=TEAL)
            dr.text((bx0 + bx_w + 10, ry + 17), f"LUT {lut:.0f}% · DSP {dsp:.0f}%", font=F_XS, fill=SUB)
            ry += 55

        # Right chart: Kria KV260
        dr.rounded_rectangle([894, 382, 1744, 686], radius=12, fill=CARD, outline=TEAL, width=2)
        dr.text((914, 396), "AMD Kria KV260 Fit (HLS estimates · K26 · 200 MHz)", font=F_H3, fill=TEAL)
        dr.text((914, 420), "Budget: 144 BRAM36 · 64 URAM (6.4x more on-chip SRAM) · 1,248 DSP · 117.1k LUT", font=F_XS, fill=SUB)

        k26_rows = [
            ("Full Inference Stack (Nav + Walk + Adapt)",
             [("BRAM36", 26.7, "38.5 / 144", BLUE),
              ("URAM", 23.4, "15 / 64", CYAN),
              ("DSP48", 2.5, "31 / 1,248", AMBER),
              ("LUT", 39.9, "46.8k / 117k", TEAL)]),
            ("Full Stack + On-Chip Learning (F4 + F5)",
             [("BRAM36", 51.4, "74 / 144", BLUE),
              ("URAM", 23.4, "15 / 64", CYAN),
              ("DSP48", 11.5, "143 / 1,248", AMBER),
              ("LUT", 44.4, "52.0k / 117k", TEAL)]),
        ]
        ky = 454
        for sec_title, metrics in k26_rows:
            dr.text((914, ky), sec_title, font=F_SM_B, fill=TEXT)
            dr.rounded_rectangle([1566, ky - 2, 1724, ky + 22], radius=5, fill=blend(CARD, TEAL, 0.24), outline=TEAL, width=1)
            draw_centered(dr, 1645, ky + 10, "FITS @ 200 MHz", F_XS_B, TEAL)
            ky += 28
            for m_lbl, pct, m_txt, m_col in metrics:
                dr.text((930, ky), m_lbl, font=F_XS_B, fill=SUB)
                bx0, bx_w = 1018, 490
                dr.rectangle([bx0, ky + 2, bx0 + bx_w, ky + 15], fill=(14, 19, 28))
                fw = max(4, int(round(bx_w * (pct / 100.0) * grow)))
                dr.rectangle([bx0, ky + 2, bx0 + fw, ky + 15], fill=m_col)
                dr.text((bx0 + bx_w + 12, ky), f"{pct:4.1f}%  ({m_txt})", font=F_XS, fill=TEXT)
                ky += 20
            ky += 14

        frames.append(im)

    save_gif(frames, OUT_DIR / "anim_fpga_architecture.gif", fps=FPS)


# =============================================================================
# ANIMATION 3: V3.1 Closed-Loop ReS-RMA + Safety Monitor v2
# =============================================================================
def build_closed_loop_v31_anim():
    n_frames = 200  # 10.0 s @ 20 fps
    frames: list[Image.Image] = []

    # Pre-simulate smooth physical curves across 200 steps (0..10 s)
    # Phase 1: 0..50 (0.0-2.5 s) Nominal (true yaw = 0)
    # Phase 2: 50..130 (2.5-6.5 s) Out-of-range LiDAR twist (+60 deg) -> V3.1 closed-loop tracks to +60 deg, residual -> 0
    # Phase 3: 130..200 (6.5-10.0 s) Unfixable fault (sensor freeze / extreme slip) -> residual stays high -> Safe Stop!
    true_fault = np.zeros(n_frames)
    est_open = np.zeros(n_frames)
    est_v31 = np.zeros(n_frames)
    residual_pc = np.zeros(n_frames)
    safety_score = np.zeros(n_frames)
    stop_active = np.zeros(n_frames, dtype=bool)

    for k in range(n_frames):
        if k < 50:
            true_fault[k] = 0.0
            est_open[k] = 0.0
            est_v31[k] = 0.0
            residual_pc[k] = 0.04 + 0.02 * math.sin(k * 0.4)
            safety_score[k] = 0.08
        elif k < 130:
            s = k - 50  # 0..79
            true_fault[k] = 60.0
            # Open-loop v2 saturates at training ceiling (~36-39 deg)
            est_open[k] = 34.0 * (1.0 - math.exp(-s / 10.0))
            # Closed-loop V3.1 integrates post-fix error until reaching 60 deg!
            est_v31[k] = 60.0 * (1.0 - math.exp(-s / 14.0))
            # Post-fix residual drops cleanly to near 0 as estimate catches up
            residual_pc[k] = max(0.05, 0.92 * math.exp(-s / 14.0))
            # Safety score rises briefly during adaptation then drops back below threshold (0.65)
            safety_score[k] = 0.12 + 0.36 * math.exp(-((s - 10) / 14.0) ** 2)
        else:
            s = k - 130  # 0..69
            true_fault[k] = 60.0
            est_open[k] = 34.0
            est_v31[k] = 60.0  # adapter saturated on unfixable sensor freeze
            # Residual spikes and STAYS high because unfixable fault persists!
            residual_pc[k] = 0.10 + 0.84 * (1.0 - math.exp(-s / 6.0))
            safety_score[k] = min(0.96, 0.15 + 0.85 * (1.0 - math.exp(-s / 11.0)))
            if safety_score[k] >= 0.65:
                stop_active[k] = True

    for fi in range(n_frames):
        t = fi / FPS
        im = Image.new("RGB", (W, H), BG)
        dr = ImageDraw.Draw(im)

        # Phase state
        if fi < 50:
            phase = 1
            p_col = BLUE
            p_title = "Phase 1 (Nominal): Gate Closed, Spiking Adapter Quiet"
        elif fi < 130:
            phase = 2
            p_col = TEAL
            p_title = "Phase 2 (+60 deg OOD LiDAR Twist): Closed-Loop Integrator Cancels Error"
        else:
            phase = 3
            p_col = RED if stop_active[fi] else AMBER
            p_title = "Phase 3 (Unfixable Fault): Residual Stays High -> Safety Monitor Triggers Safe Stop"

        dr.text((22, 12), "Closed-Loop Adaptation (ReS-RMA V3.1) and Unfixable-Fault Safety Monitor", font=F_H1, fill=TEXT)
        # Live Phase Pill top right
        dr.rounded_rectangle([1040, 10, 1744, 42], radius=8, fill=blend(BG, p_col, 0.22), outline=p_col, width=2)
        draw_centered(dr, 1392, 26, p_title, F_XS_B, p_col)

        # --- TOP SECTION (y = 52 .. 392): Interactive Closed-Loop Block Diagram ---
        dr.rounded_rectangle([20, 52, 1744, 392], radius=12, fill=CARD, outline=BORDER, width=2)

        # 1. Robot & Sensors (left)
        draw_box(dr, 48, 120, 300, 260, "", "", fill=CARD_ALT, outline=BLUE, radius=10, width=2)
        dr.text((68, 136), "Robot & Sensors", font=F_H3, fill=BLUE)
        dr.text((68, 168), "LiDAR scan + IMU gyro", font=F_SM, fill=TEXT)
        dr.text((68, 194), "Measured motion y_t", font=F_SM, fill=SUB)
        if phase == 1:
            fault_txt, fc = "Fault: None (0 deg)", TEAL
        elif phase == 2:
            fault_txt, fc = "Fault: LiDAR +60 deg", AMBER
        else:
            fault_txt, fc = "Fault: Unfixable freeze", RED
        dr.rounded_rectangle([66, 222, 282, 248], radius=5, fill=blend(CARD, fc, 0.22), outline=fc, width=1)
        draw_centered(dr, 174, 235, fault_txt, F_XS_B, fc)

        # 2. Post-Correction Reafference Comparator (circle + clean top caption)
        cx_cmp, cy_cmp = 456, 190
        cmp_col = RED if phase == 3 else (TEAL if phase == 2 else BLUE)
        dr.ellipse([cx_cmp - 52, cy_cmp - 52, cx_cmp + 52, cy_cmp + 52],
                   fill=blend(CARD_ALT, cmp_col, 0.18), outline=cmp_col, width=3)
        draw_centered(dr, cx_cmp, cy_cmp - 12, "Post-Fix", F_XS_B, TEXT)
        draw_centered(dr, cx_cmp, cy_cmp + 8, "Error d_PC", F_SM_B, cmp_col)
        draw_centered(dr, cx_cmp, 118, "measured - pred(a, e_hat)", F_XS, SUB)

        # Arrow: Robot -> Comparator
        draw_arrow(dr, 300, 190, cx_cmp - 54, 190, BLUE, width=3, head=9)
        q1 = (t * 1.4) % 1.0
        draw_glow_dot(dr, 304 + q1 * 94, 190, 4.5, BLUE)

        # 3. Gated Spiking Estimator + Integrator (V3.1 core)
        v31_active = (phase == 2)
        draw_box(dr, 616, 102, 1004, 276, "", "",
                 fill=blend(CARD_ALT, TEAL, 0.16 if v31_active else 0.0),
                 outline=TEAL if v31_active else BORDER, radius=10, width=3 if v31_active else 2)
        dr.text((638, 116), "ReS-RMA V3.1 (Gated Closed-Loop)", font=F_H3, fill=TEAL)
        dr.text((638, 146), "96 bipolar ALIF neurons {-1, 0, +1}", font=F_SM, fill=TEXT)
        dr.text((638, 172), "Gated integrator updates e_hat only", font=F_SM, fill=SUB)
        dr.text((638, 194), "when residual exceeds gate threshold.", font=F_SM, fill=SUB)
        # Live Gate & Estimate pill
        gate_str = "GATE: OPEN (integrating)" if (phase == 2 and residual_pc[fi] > 0.10) else (
            "GATE: SATURATED" if phase == 3 else "GATE: CLOSED (no updates)")
        g_col = TEAL if phase == 2 else (AMBER if phase == 3 else SUB)
        dr.rounded_rectangle([638, 224, 982, 260], radius=6, fill=(14, 19, 28), outline=g_col, width=1)
        draw_centered(dr, 810, 242, f"{gate_str}  |  e_hat = +{est_v31[fi]:.1f} deg", F_XS_B, g_col)

        # Arrow: Comparator -> V3.1
        draw_arrow(dr, cx_cmp + 52, 190, 614, 190, cmp_col, width=3, head=9)
        draw_centered(dr, 560, 170, f"d_PC={residual_pc[fi]:.2f}", F_XS_B, cmp_col)
        if phase >= 2:
            draw_glow_dot(dr, cx_cmp + 56 + q1 * 100, 190, 4.5, cmp_col)

        # 4. Frozen SNN Navigator + Pathway Correction (right top)
        nav_col = RED if stop_active[fi] else BLUE
        draw_box(dr, 1140, 80, 1476, 212, "", "",
                 fill=blend(CARD_ALT, RED, 0.22) if stop_active[fi] else CARD_ALT,
                 outline=nav_col, radius=10, width=2)
        dr.text((1160, 94), "Frozen SNN v2 Navigator", font=F_H3, fill=nav_col)
        dr.text((1160, 124), "All 317,952 weights unchanged", font=F_SM, fill=TEXT)
        dr.text((1160, 150), "Un-rotates LiDAR by -e_hat", font=F_SM, fill=SUB)
        st_nav = "ACTION: OVERRIDDEN (STOP)" if stop_active[fi] else "ACTION: 25 Hz Goal Steering"
        dr.text((1160, 180), st_nav, font=F_XS_B, fill=RED if stop_active[fi] else CYAN)

        # Arrow: V3.1 -> Frozen SNN Navigator
        draw_arrow(dr, 1004, 152, 1138, 152, TEAL, width=3, head=9)
        draw_centered(dr, 1071, 134, "e_hat", F_XS_B, TEAL)
        if phase == 2:
            draw_glow_dot(dr, 1008 + q1 * 124, 152, 4.5, TEAL)

        # CLOSED-LOOP FEEDBACK LINE: e_hat loops back from V3.1 bottom -> Comparator bottom!
        fb_y = 326
        fb_col = TEAL if phase == 2 else BORDER
        dr.line([(810, 276), (810, fb_y), (cx_cmp, fb_y), (cx_cmp, cy_cmp + 54)], fill=fb_col, width=3)
        draw_arrow(dr, cx_cmp, cy_cmp + 64, cx_cmp, cy_cmp + 54, fb_col, width=3, head=9)
        if phase == 2:
            # Traveling feedback dot along the bottom wire right-to-left (drawn cleanly before label)
            fx = 810 - q1 * (810 - cx_cmp)
            draw_glow_dot(dr, fx, fb_y, 4.5, TEAL)
        dr.rounded_rectangle([580, fb_y - 26, 796, fb_y - 4], radius=5, fill=CARD, outline=fb_col, width=1)
        draw_centered(dr, 688, fb_y - 15, "Closed-loop feedback (e_hat)", F_XS_B, TEAL if phase == 2 else SUB)

        # 5. Safety Monitor v2 (right bottom)
        saf_col = RED if stop_active[fi] else (AMBER if phase == 3 else BORDER)
        draw_box(dr, 1140, 232, 1476, 368, "", "",
                 fill=blend(CARD_ALT, saf_col, 0.25 if phase == 3 else 0.0),
                 outline=saf_col, radius=10, width=3 if stop_active[fi] else 2)
        dr.text((1160, 246), "Safety Monitor v2", font=F_H3, fill=RED if stop_active[fi] else AMBER)
        dr.text((1160, 276), "Tracks persistent d_PC residual", font=F_SM, fill=TEXT)
        dr.text((1160, 300), "AUROC: 0.920 (Heur) / 0.852 (SNN)", font=F_XS, fill=SUB)
        s_badge = "TRIGGERED: SAFE STOP" if stop_active[fi] else f"Status: SAFE (score {safety_score[fi]:.2f})"
        dr.rounded_rectangle([1160, 326, 1456, 354], radius=5,
                             fill=RED if stop_active[fi] else (14, 22, 30),
                             outline=RED if stop_active[fi] else TEAL_DIM, width=1)
        draw_centered(dr, 1308, 340, s_badge, F_XS_B, TEXT if stop_active[fi] else TEAL)

        # Wire from residual to Safety Monitor (routed cleanly at x=548, y=366 below feedback pill)
        dr.line([(548, 190), (548, 366), (1140, 366)], fill=AMBER if phase == 3 else BORDER_DIM, width=2)
        draw_arrow(dr, 1126, 366, 1138, 366, AMBER if phase == 3 else BORDER_DIM, width=2, head=8)
        if phase == 3:
            draw_glow_dot(dr, 548 + q1 * 580, 366, 4.5, RED)

        # 6. Final Robot Command Gate (far right)
        gate_col = RED if stop_active[fi] else TEAL
        draw_box(dr, 1528, 148, 1718, 294, "", "",
                 fill=blend(CARD_ALT, gate_col, 0.22), outline=gate_col, radius=10, width=3)
        draw_centered(dr, 1623, 184, "Motor Gate", F_H3, TEXT)
        draw_centered(dr, 1623, 224, "SAFE STOP" if stop_active[fi] else "DRIVE", F_H2, gate_col)
        draw_centered(dr, 1623, 262, "-11 to -12 pts" if stop_active[fi] else "25 Hz cmd", F_XS_B, SUB)
        draw_arrow(dr, 1476, 174, 1526, 194, nav_col, width=2, head=8)
        draw_arrow(dr, 1476, 286, 1526, 254, saf_col, width=3 if stop_active[fi] else 2, head=8)

        # --- BOTTOM SECTION (y = 408 .. 686): Live Synchronized Signal Plots ---
        # Left plot: LiDAR Twist Estimate (Open-Loop v2 vs. Closed-Loop V3.1)
        dr.rounded_rectangle([20, 408, 868, 686], radius=12, fill=CARD, outline=BORDER, width=2)
        dr.text((40, 420), "1. Out-of-Range Twist: Open-Loop v2 vs. Closed-Loop V3.1 (illustrative)", font=F_H3, fill=TEXT)

        px0, py0, px1, py1 = 84, 462, 836, 636
        dr.rectangle([px0, py0, px1, py1], fill=(13, 17, 25), outline=BORDER_DIM, width=1)
        # Phase background shading
        x_p2 = px0 + int((px1 - px0) * 50 / n_frames)
        x_p3 = px0 + int((px1 - px0) * 130 / n_frames)
        dr.rectangle([x_p2, py0 + 1, x_p3, py1 - 1], fill=(16, 28, 34))
        dr.rectangle([x_p3, py0 + 1, px1 - 1, py1 - 1], fill=(32, 18, 22))
        # Y-axis labels (0, 35, 60 deg)
        for deg in [0, 35, 60]:
            yy = py1 - int((py1 - py0) * (deg / 70.0))
            dr.line([(px0, yy), (px1, yy)], fill=(30, 38, 52), width=1)
            dr.text((34, yy - 8), f"+{deg}d", font=F_XS, fill=SUB)

        def plot_curve(vals, vmax, col, width=3):
            pts = []
            for k in range(fi + 1):
                xx = px0 + (px1 - px0) * (k / (n_frames - 1))
                yy = py1 - (py1 - py0) * (vals[k] / vmax)
                pts.append((xx, yy))
            if len(pts) >= 2:
                dr.line(pts, fill=col, width=width)
            return pts[-1]

        plot_curve(true_fault, 70.0, AMBER, width=2)
        plot_curve(est_open, 70.0, RED, width=2)
        last_v31 = plot_curve(est_v31, 70.0, TEAL, width=3)
        draw_glow_dot(dr, last_v31[0], last_v31[1], 4.5, TEAL)

        # Legend
        dr.text((84, 650), "Gold: True twist (+60 deg)    Red: Open-loop v2 (sat. ~36-39 deg)    Teal: V3.1 closed-loop (+15.2 pts on oor6)",
                font=F_XS_B, fill=SUB)

        # Right plot: Post-Fix Residual & Safety Monitor Trigger
        dr.rounded_rectangle([894, 408, 1744, 686], radius=12, fill=CARD, outline=BORDER, width=2)
        dr.text((914, 420), "2. Post-Fix Residual (d_PC) and Safety Monitor v2 Stop Trigger", font=F_H3, fill=TEXT)

        qx0, qy0, qx1, qy1 = 958, 462, 1712, 636
        dr.rectangle([qx0, qy0, qx1, qy1], fill=(13, 17, 25), outline=BORDER_DIM, width=1)
        qx_p2 = qx0 + int((qx1 - qx0) * 50 / n_frames)
        qx_p3 = qx0 + int((qx1 - qx0) * 130 / n_frames)
        dr.rectangle([qx_p2, qy0 + 1, qx_p3, qy1 - 1], fill=(16, 28, 34))
        dr.rectangle([qx_p3, qy0 + 1, qx1 - 1, qy1 - 1], fill=(32, 18, 22))
        # Threshold dashed line at 0.65
        yth = qy1 - int((qy1 - qy0) * 0.65)
        for sx in range(qx0, qx1, 14):
            dr.line([(sx, yth), (min(qx1, sx + 8), yth)], fill=RED, width=2)
        dr.text((906, yth - 8), "Stop", font=F_XS_B, fill=RED)
        dr.text((912, qy1 - 10), "0.0", font=F_XS, fill=SUB)
        dr.text((912, qy0 - 4), "1.0", font=F_XS, fill=SUB)

        def plot_curve_r(vals, col, width=3):
            pts = []
            for k in range(fi + 1):
                xx = qx0 + (qx1 - qx0) * (k / (n_frames - 1))
                yy = qy1 - (qy1 - qy0) * vals[k]
                pts.append((xx, yy))
            if len(pts) >= 2:
                dr.line(pts, fill=col, width=width)
            return pts[-1]

        plot_curve_r(residual_pc, CYAN, width=2)
        last_saf = plot_curve_r(safety_score, RED if stop_active[fi] else AMBER, width=3)
        draw_glow_dot(dr, last_saf[0], last_saf[1], 4.5, RED if stop_active[fi] else AMBER)

        dr.text((958, 650), "Cyan: Post-fix residual d_PC    Amber/Red: Safety score (triggers stop only on persistent unfixable faults)",
                font=F_XS_B, fill=SUB)

        frames.append(im)

    save_gif(frames, OUT_DIR / "anim_closed_loop_v31.gif", fps=FPS)


def main():
    print("Building 3 custom high-resolution scientific animations (1764x702 @ 20 fps)...", flush=True)
    build_snn_architecture_anim()
    build_fpga_architecture_anim()
    build_closed_loop_v31_anim()
    print("Done! Animations saved to:", OUT_DIR, flush=True)


if __name__ == "__main__":
    main()
