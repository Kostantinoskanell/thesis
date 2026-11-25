"""L8 figures: energy/quality-vs-T chart (PNG + animated GIF), side-by-side walking GIFs
(MuJoCo kinematic replay of the Isaac closed-loop trajectories, as in L4/L5) and a
PNG still strip.

Run (repo root, nmc env): python scripts/l8_figures.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
OUT = ROOT / "archive" / "L8_temporal_shrink"

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw, ImageFont

# reference palette (dataviz skill, light mode): slot 1 blue, slot 2 orange; MLP = neutral ink
C_RESET, C_CARRY, C_SPARSE, C_MLP = "#2a78d6", "#eb6834", "#1baf7a", "#52514e"
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
DPI = 85


def load_rows():
    rows = json.loads((OUT / "energy_table.json").read_text())
    mlp = next(r for r in rows if "synops" not in r)
    main = [r for r in rows if "synops" in r and "_s1" not in r["name"] and "_sp" not in r["name"]]
    reset = sorted([r for r in main if not r["carry"]], key=lambda r: -r["T"])
    carry = sorted([r for r in main if r["carry"]], key=lambda r: -r["T"])
    sparse = next(r for r in rows if r["name"] == "t1_carry_sp0.1")
    return mlp, reset, carry, sparse


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.set_xticks([1, 2, 3, 4, 5, 8])
    ax.set_xlim(0.5, 8.5)


def chart(mlp, reset, carry, sparse, upto=None, path=None):
    """Three panels sharing x = T: energy (int8 + memory, state in registers), velocity
    error, and steps survived. upto = max number of T values revealed (for the GIF)."""
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.7), dpi=DPI)
    def cut(rs):
        return rs if upto is None else [r for r in rs if r["T"] >= upto]
    panels = [("e_v1_nj", "energy / inference (nJ)\nv1: fp32 arithmetic only (L5 method)", mlp["e_v1_nj"]),
              ("e_int8_regs_nj", "energy / inference (nJ)\nv2: int8 + SRAM weights, state in regs", mlp["e_int8_regs_nj"]),
              ("vx_err", "velocity error |vx - 0.5| (m/s)", mlp["vx_err"]),
              ("steps_mean", "steps survived of 1000 (mean, 3 ep.)", mlp["steps_mean"])]
    for ax, (key, title, ref) in zip(axes, panels):
        style(ax)
        ax.axhline(ref, color=C_MLP, lw=1.2, ls="--")
        ax.text(8.45, ref, "MLP teacher", color=MUTED, fontsize=7, ha="right", va="bottom")
        for rs, col, lab in ((cut(reset), C_RESET, "reset state"), (cut(carry), C_CARRY, "carried state")):
            if not rs:
                continue
            xs = [r["T"] for r in rs]; ys = [min(r[key], 1.0) if key == "vx_err" else r[key] for r in rs]
            ax.plot(xs, ys, color=col, lw=2, marker="o", ms=6, mec="white", mew=1.2, label=lab)
            for r, y in zip(rs, ys):
                if r["falls"] > 0:
                    ax.plot(r["T"], y, marker="x", color=INK, ms=6, mew=1.2)
        if upto is None or upto <= 1:
            y = min(sparse[key], 1.0) if key == "vx_err" else sparse[key]
            ax.plot(1, y, marker="D", color=C_SPARSE, ms=7, mec="white", mew=1.2, lw=0)
        ax.set_title(title, fontsize=9, color=INK, loc="left")
        ax.set_xlabel("timesteps per inference T", fontsize=8, color=MUTED)
    for ax, key in ((axes[0], "e_v1_nj"), (axes[1], "e_int8_regs_nj")):
        ax.set_ylim(0, max([r[key] for r in reset + carry] + [mlp[key]]) * 1.1)
    axes[2].set_ylim(0, 1.05)
    axes[3].set_ylim(0, 1080)
    handles = [plt.Line2D([], [], color=C_RESET, lw=2, marker="o", label="spiking, state reset each step"),
               plt.Line2D([], [], color=C_CARRY, lw=2, marker="o", label="spiking, state carried (CRPI-style)"),
               plt.Line2D([], [], color=C_SPARSE, lw=0, marker="D", label="T=1 carried, sparse (lambda=0.1)"),
               plt.Line2D([], [], color=C_MLP, lw=1.2, ls="--", label="MLP teacher (fp32 in v1, int8 in v2)"),
               plt.Line2D([], [], color=INK, lw=0, marker="x", label="at least one fall")]
    fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False, fontsize=8)
    fig.suptitle("L8 temporal shrinking: what the walker costs and how well it walks as T shrinks",
                 fontsize=10, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.08, 1, 0.95))
    if path:
        fig.savefig(path, dpi=DPI)
    fig.canvas.draw()
    img = Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3])
    plt.close(fig)
    return img


def chart_gif(mlp, reset, carry, sparse):
    Ts = sorted({r["T"] for r in reset + carry}, reverse=True)
    frames = [chart(mlp, reset, carry, sparse, upto=t) for t in Ts]
    frames += [frames[-1]] * 2
    pal = [f.convert("P", palette=Image.ADAPTIVE, colors=48) for f in frames]
    pal[0].save(OUT / "energy_quality_vs_T.gif", save_all=True, append_images=pal[1:],
                duration=900, loop=0, optimize=True)


def render_tiles(specs, out_gif, out_png, steps=(200, 360), stride=8, w=168, h=126, cols=None):
    import mujoco
    from nmc.platform.go2_rl_walker import _load_model
    model = _load_model()
    names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, i) for i in range(model.njnt)]
    act = [n for n in names if n and n != "floating_base" and "_joint" in n]
    data = mujoco.MjData(model)
    renderer = mujoco.Renderer(model, height=h, width=w)
    font = ImageFont.load_default()
    tiles = []
    for label, npz in specs:
        d = np.load(npz, allow_pickle=True)
        isaac = [str(x) for x in d["joint_names"]]
        remap = [isaac.index(n) for n in act]
        bp, bq, jp = d["base_pos"], d["base_quat"], d["joint_pos"]
        fr = []
        for t in range(steps[0], steps[1], stride):
            t = min(t, len(bp) - 2)
            data.qpos[0:3] = bp[t]; data.qpos[3:7] = bq[t]; data.qpos[7:19] = jp[t][remap]
            mujoco.mj_forward(model, data)
            cam = mujoco.MjvCamera()
            cam.lookat[:] = [bp[t][0], bp[t][1], 0.15]
            cam.distance, cam.azimuth, cam.elevation = 1.6, 120, -12
            renderer.update_scene(data, camera=cam)
            im = Image.fromarray(renderer.render())
            dr = ImageDraw.Draw(im)
            dr.rectangle([0, 0, w, 14], fill=(255, 255, 255))
            dr.text((4, 2), label, fill=(11, 11, 11), font=font)
            fr.append(im)
        tiles.append(fr)
    renderer.close()
    cols = cols or len(tiles)
    rows = int(np.ceil(len(tiles) / cols))
    frames = []
    for k in range(len(tiles[0])):
        canvas = Image.new("RGB", (cols * w, rows * h), (255, 255, 255))
        for i, fr in enumerate(tiles):
            canvas.paste(fr[k], ((i % cols) * w, (i // cols) * h))
        frames.append(canvas)
    frames[len(frames) // 2].save(out_png)
    pal = [f.convert("P", palette=Image.ADAPTIVE, colors=24) for f in frames]
    pal[0].save(out_gif, save_all=True, append_images=pal[1:], duration=160, loop=0, optimize=True)
    print(f"wrote {out_gif} ({out_gif.stat().st_size/1024:.0f} KB), {out_png}")


def main():
    mlp, reset, carry, sparse = load_rows()
    chart(mlp, reset, carry, sparse, path=OUT / "fig_energy_quality_vs_T.png")
    chart_gif(mlp, reset, carry, sparse)
    print("charts written")
    D = ROOT / "data"
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    if which in ("all", "walk"):
        reset_specs = [("MLP teacher", D / "l8_mlp_walktest.npz")] + \
            [(f"T={r['T']} reset", D / f"l8_{r['name']}_walktest.npz") for r in reset if r["T"] in (8, 5, 3, 2, 1)]
        render_tiles(reset_specs, OUT / "walk_reset_sweep.gif", OUT / "walk_reset_sweep.png", cols=3)
        carry_specs = [(f"T={r['T']} carry", D / f"l8_{r['name']}_walktest.npz") for r in carry] +             [("T=1 carry sparse", D / "l8_t1_carry_sp0.1_walktest.npz"),
             ("T=1 reset (fails)", D / "l8_t1_walktest.npz")]
        render_tiles(carry_specs, OUT / "walk_carry.gif", OUT / "walk_carry.png", cols=3)


if __name__ == "__main__":
    main()
