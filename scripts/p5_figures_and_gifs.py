"""Generate publication figures and 4-panel MuJoCo 10 cm stair-climbing verification GIF + strip for P5."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

from nmc.locomotion.terrain_mujoco import Go2TerrainSim, build_model, load_tiles  # noqa: E402
from nmc.locomotion.terrain_students import load_student  # noqa: E402
from p5_memristor_sstar import ArmSpec, SSTAR_PATH, TILES_PATH, program_memristive_sstar  # noqa: E402

ARCH = ROOT / "archive" / "P5_prodromakis_sstar_memristor"
RES = ARCH / "results"
FIG = ARCH / "figures"
GIF = ARCH / "gifs"
FIG.mkdir(parents=True, exist_ok=True)
GIF.mkdir(parents=True, exist_ok=True)
P2_CKPT = ROOT / "data" / "p5_memristor" / "sstar_memaware_L16_s0.pt"


def load_rows(path: Path) -> dict[str, list[dict]]:
    by = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            by.setdefault(r["arm"], []).append(r)
    return by


def boot_ci(vals, n_boot=4000, seed=0):
    rng = np.random.default_rng(seed)
    a = np.asarray(vals, dtype=np.float64)
    idx = rng.integers(0, len(a), size=(n_boot, len(a)))
    m = a[idx].mean(axis=1)
    return float(a.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def make_figures():
    p1 = load_rows(RES / "phase1_episodes.jsonl")
    p1b = load_rows(RES / "phase1b_episodes.jsonl")
    p2 = load_rows(RES / "phase2_episodes.jsonl")

    # Figure 1: Single-Scale Memristor Collapse vs. Memristor-Aware Spiking Rescue across Levels & Non-Idealities
    arms = [
        ("ideal_float", "Ideal\nFloat"),
        ("L128_s2_d5_k0", "L128\nk0"),
        ("L64_s2_d5_k0", "L64\nk0"),
        ("L32_s2_d5_k0", "L32\nk0"),
        ("L16_s2_d5_k0", "L16\nk0"),
        ("L16_s2_d5_k1", "L16\nWV k1"),
        ("L16_s2_d5_k3", "L16\nWV k3"),
        ("L8_s2_d5_k0", "L8 (3b)\nk0"),
        ("L32_s2_d5_k3_r2", "L32+r2\nReadNoise"),
        ("L32_s2_d5_k3_drift10", "L32\nDrift 10%"),
        ("L32_s2_d5_k3_drift20", "L32\nDrift 20%"),
    ]
    x = np.arange(len(arms))
    w = 0.38

    fig, axs = plt.subplots(2, 1, figsize=(13.5, 7.6), sharex=True)
    # Top: Fall rate (all 4 terrains, 64 paired eps/arm)
    f1 = [100 * np.mean([r["fall"] for r in p1[a]]) for a, _ in arms]
    f2 = [100 * np.mean([r["fall"] for r in p2[a]]) for a, _ in arms]
    axs[0].bar(x - w / 2, f1, w, label="Unmodified T1 S* (single-scale Wr=max|W|, max/std=38.6x)", color="#C44E52")
    axs[0].bar(x + w / 2, f2, w, label="Memristor-Aware Spiking S* (bounded 3.0x std + L16 STE QAT)", color="#2E9F7F")
    for i in range(len(arms)):
        axs[0].text(x[i] - w / 2, f1[i] + 1.5, f"{f1[i]:.0f}%", ha="center", va="bottom", fontsize=7.5, color="#8B2226")
        axs[0].text(x[i] + w / 2, f2[i] + 1.5, f"{f2[i]:.0f}%", ha="center", va="bottom", fontsize=7.5, color="#17614C", fontweight="bold")
    axs[0].set_ylabel("Fall rate across 4 terrains (%)")
    axs[0].set_ylim(0, 124)
    axs[0].set_title("P5: Prodromakis Metal-Oxide Memristor Emulation on Stair-Climbing Spiking S* (64 paired eps/arm)", fontsize=11, fontweight="bold")
    axs[0].legend(loc="upper center", ncol=2, fontsize=8.5, framealpha=0.95)
    axs[0].grid(axis="y", alpha=0.25)

    # Bottom: 10 cm Stairs forward progress (m)
    s1 = [np.mean([r["prog"] for r in p1[a] if r["cell"] == "stairs_up_10"]) for a, _ in arms]
    s2 = [np.mean([r["prog"] for r in p2[a] if r["cell"] == "stairs_up_10"]) for a, _ in arms]
    axs[1].bar(x - w / 2, s1, w, label="Unmodified T1 S*", color="#C44E52")
    axs[1].bar(x + w / 2, s2, w, label="Memristor-Aware Spiking S*", color="#2E9F7F")
    axs[1].axhline(2.5, ls="--", color="#555", lw=1.0, label="Crossing bar (2.5 m)")
    for i in range(len(arms)):
        axs[1].text(x[i] - w / 2, max(s1[i], 0) + 0.06, f"{s1[i]:.2f}", ha="center", va="bottom", fontsize=7.5, color="#8B2226")
        axs[1].text(x[i] + w / 2, max(s2[i], 0) + 0.06, f"{s2[i]:.2f}", ha="center", va="bottom", fontsize=7.5, color="#17614C", fontweight="bold")
    axs[1].set_ylabel("10 cm Stairs progress (m)")
    axs[1].set_ylim(0, 3.35)
    axs[1].set_xticks(x, [lbl for _, lbl in arms], fontsize=8.5)
    axs[1].legend(loc="upper right", fontsize=8.5)
    axs[1].grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIG / "fig_p5_memristor_rescue.png", dpi=160)
    plt.close(fig)

    # Figure 2: Hardware Mapping Mitigation Ladder (Zero-Retrain vs. Per-Row vs. Clip vs. Memristor-Aware) + Energy
    ladder = [
        ("Ideal Float", p1["ideal_float"], "#4C72B0"),
        ("Naive L16 k3\n(Wr=max|W|)", p1["L16_s2_d5_k3"], "#C44E52"),
        ("Per-Row TIA\nL128 k0", p1b["L128_perrow_s2_d5_k0"], "#DD8452"),
        ("Per-Row TIA\nL32 k0", p1b["L32_perrow_s2_d5_k0"], "#E5A04B"),
        ("Clip 4s (0-retrain)\nL16 k3", p1b["L16_clip4s_s2_d5_k3"], "#8172B3"),
        ("Mem-Aware S*\nL16 k1 (1.10x)", p2["L16_s2_d5_k1"], "#2E9F7F"),
        ("Mem-Aware S*\nL8 k0 (3-bit)", p2["L8_s2_d5_k0"], "#3EB489"),
        ("Mem-Aware S*\nL32 + r2 noise", p2["L32_s2_d5_k3_r2"], "#1F8A70"),
    ]
    fig, axs = plt.subplots(1, 2, figsize=(13.5, 4.6))
    lx = np.arange(len(ladder))
    cross = [100 * np.mean([r["crossed"] for r in rs]) for _, rs, _ in ladder]
    falls = [100 * np.mean([r["fall"] for r in rs]) for _, rs, _ in ladder]
    enjs = [np.mean([r["energy_nj"] for r in rs]) for _, rs, _ in ladder]
    cols = [c for _, _, c in ladder]

    axs[0].bar(lx, cross, 0.58, color=cols)
    for i, (cr, fl) in enumerate(zip(cross, falls)):
        axs[0].text(i, cr + 2.0, f"{cr:.0f}%\n(f:{fl:.0f}%)", ha="center", va="bottom", fontsize=7.5)
    axs[0].set_xticks(lx, [n for n, _, _ in ladder], fontsize=7.5, rotation=20, ha="right")
    axs[0].set_ylim(0, 120)
    axs[0].set_ylabel("Full Crossing Rate (%) [fall rate in parens]")
    axs[0].set_title("Mitigation Ladder: Outlier Hardware Mapping vs. Spiking QAT")
    axs[0].grid(axis="y", alpha=0.25)

    axs[1].bar(lx, enjs, 0.58, color=cols)
    axs[1].axhline(331.1, ls="--", color="#4C72B0", lw=1.0, label="Ideal float S* (331 nJ)")
    for i, e in enumerate(enjs):
        axs[1].text(i, e + 10, f"{e:.0f}", ha="center", va="bottom", fontsize=8)
    axs[1].set_xticks(lx, [n for n, _, _ in ladder], fontsize=7.5, rotation=20, ha="right")
    axs[1].set_ylim(0, 700)
    axs[1].set_ylabel("Analytic INT8 Compute Energy (nJ / step)")
    axs[1].set_title("Outlier Noise Inflates Spikes (614 nJ); Bounding Restores ~340 nJ")
    axs[1].legend(fontsize=8)
    axs[1].grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIG / "fig_p5_mitigation_ladder.png", dpi=160)
    plt.close(fig)
    print("Saved P5 figures ->", FIG, flush=True)


def render_one_panel(ckpt_path: Path, spec: ArmSpec, label: str, cell: str = "stairs_up_10",
                     chip: int = 0, ep: int = 0, w: int = 440, h: int = 330, stride: int = 3):
    ci = ["flat", "rough_04", "slope_up_20", "stairs_up_10"].index(cell)
    seed = 195000 + 100 * ci + 10 * chip + ep
    tile = load_tiles(str(TILES_PATH))[cell]
    sim = Go2TerrainSim(build_model(tile["h"], tile["x0"], tile["y0"], tile["res"], offwidth=max(w, 640), offheight=max(h, 480)))
    r = mujoco.Renderer(sim.m, height=h, width=w)
    opt = mujoco.MjvOption()

    base_pol = load_student(str(ckpt_path))
    pol, _, _ = program_memristive_sstar(base_pol, spec, chip)
    rng = np.random.default_rng(seed)
    cx, cy = float(tile["center"][0]), float(tile["center"][1])
    sim.heading_target = 0.0
    sim.reset((cx + rng.uniform(-0.25, 0.25), cy + rng.uniform(-0.25, 0.25)), rng.uniform(-0.2, 0.2))

    st = pol.zero_state(1, torch.device("cpu"))
    try:
        f1 = ImageFont.truetype("C:/Windows/Fonts/segoeuib.ttf", 15)
        f2 = ImageFont.truetype("C:/Windows/Fonts/segoeui.ttf", 13)
    except OSError:
        f1 = f2 = ImageFont.load_default()

    frames = []
    fall = False
    n_steps = 0
    with torch.no_grad():
        for t in range(300):
            if t % stride == 0:
                cam = mujoco.MjvCamera()
                cam.lookat[:] = sim.d.qpos[0:3] + np.array([0.25, 0.0, -0.05])
                cam.distance, cam.azimuth, cam.elevation = 2.45, 108.0, -18.0
                r.update_scene(sim.d, camera=cam, scene_option=opt)
                im = Image.fromarray(r.render())
                dr = ImageDraw.Draw(im)
                dr.rectangle([0, 0, w, 42], fill=(14, 18, 26))
                dr.text((8, 4), label, fill=(240, 244, 250), font=f1)
                prog_now = float(sim.d.qpos[0] - cx)
                dr.text((8, 22), f"t={t*0.02:4.1f}s | prog={prog_now:+.2f}m", fill=(165, 220, 200), font=f2)
                frames.append(im)
            obs = torch.from_numpy(sim.obs()).float().unsqueeze(0)
            a, st, _, _ = pol.net.step(pol.normalize(obs), st)
            sim.step(a[0].numpy())
            n_steps += 1
            if sim.base_contact() or sim.tilted():
                fall = True
                break

    prog = float(sim.d.qpos[0] - cx)
    # Stamp final frame with verdict
    cam = mujoco.MjvCamera()
    cam.lookat[:] = sim.d.qpos[0:3] + np.array([0.25, 0.0, -0.05])
    cam.distance, cam.azimuth, cam.elevation = 2.45, 108.0, -18.0
    r.update_scene(sim.d, camera=cam, scene_option=opt)
    im = Image.fromarray(r.render())
    dr = ImageDraw.Draw(im)
    dr.rectangle([0, 0, w, 42], fill=(14, 18, 26))
    dr.text((8, 4), label, fill=(240, 244, 250), font=f1)
    verdict = "FELL" if fall else ("CROSSED" if prog >= 2.5 else "STUCK")
    col = (240, 100, 100) if fall else ((80, 220, 160) if prog >= 2.5 else (235, 190, 90))
    dr.text((8, 22), f"t={n_steps*0.02:4.1f}s | prog={prog:+.2f}m | {verdict}", fill=col, font=f2)
    frames.append(im)
    r.close()
    print(f"  panel {label:32s}: fall={fall} steps={n_steps} prog={prog:.2f}m ({verdict})", flush=True)
    return frames, dict(label=label, seed=seed, fall=int(fall), steps=n_steps, prog=round(prog, 4))


def make_stairs_gif():
    specs = [
        (SSTAR_PATH, ArmSpec("ideal_float", None), "1. Ideal Float S* (0% falls)"),
        (SSTAR_PATH, ArmSpec("L16_s2_d5_k1", 16, 0.02, 0.05, 1), "2. Unmodified S* on L16 k1 (88% falls)"),
        (SSTAR_PATH, ArmSpec("L16_clip4s_s2_d5_k3", 16, 0.02, 0.05, 3, clip_sigma=4.0), "3. Clipped S* (0-retrain) L16 k3"),
        (P2_CKPT, ArmSpec("L16_s2_d5_k1", 16, 0.02, 0.05, 1), "4. Mem-Aware Spiking S* L16 k1 (0% falls)"),
    ]
    panels, meta = [], []
    for ck, sp, lbl in specs:
        fr, m = render_one_panel(ck, sp, lbl)
        panels.append(fr)
        meta.append(m)

    max_len = max(len(p) for p in panels)
    pw, ph = panels[0][0].size
    comp = []
    for t in range(max_len):
        grid = Image.new("RGB", (pw * 2, ph * 2), (10, 12, 18))
        for idx, p in enumerate(panels):
            fr = p[min(t, len(p) - 1)]
            grid.paste(fr, ((idx % 2) * pw, (idx // 2) * ph))
        comp.append(grid)
    # Hold final frame for 1.5 s
    comp.extend([comp[-1]] * 25)
    gif_path = GIF / "gif_p5_stairs10_L16_rescue.gif"
    pal = [f.quantize(colors=192, method=Image.Quantize.FASTOCTREE, dither=Image.Dither.NONE) for f in comp]
    pal[0].save(gif_path, save_all=True, append_images=pal[1:], duration=60, loop=0)

    # Save 4-frame contact strip (0%, 33%, 66%, 100%)
    idxs = [0, max_len // 3, (2 * max_len) // 3, max_len - 1]
    strip = Image.new("RGB", (pw * 2, ph * 2 * 2), (10, 12, 18))
    # 2x2 thumbnails of 4 keyframes
    tw, th = pw, ph
    strip = Image.new("RGB", (tw * 2, th * 2), (10, 12, 18))
    for k, fi in enumerate(idxs):
        thumb = comp[fi].resize((tw, th), Image.Resampling.LANCZOS)
        strip.paste(thumb, ((k % 2) * tw, (k // 2) * th))
    strip.save(GIF / "gif_p5_stairs10_L16_rescue_strip.png")
    (GIF / "replay_meta.json").write_text(json.dumps(meta, indent=1))
    print(f"Saved P5 stair rescue GIF ({gif_path.stat().st_size/1024:.0f} KB) + strip!", flush=True)


if __name__ == "__main__":
    make_figures()
    make_stairs_gif()
