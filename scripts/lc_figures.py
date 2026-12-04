"""L-C figures + GIFs (pre-registered choice: net 0, first evaluation seed 14000; trajectories 14000-14002).

  fig_trajectories.png   all four arms overlaid on the same layouts (net 0, seeds 14000-14002)
  fig_success_energy.png outcome rates (95 % CI over units) + energy per metre split navigator / walker
  lc_fullstack_net0_seed14000.gif      arm c (spiking float): top-down arena + chase camera
  lc_4arms_net0_seed14000.gif          the same episode in all four arms, top-down, side by side
  frames/*.png           start / mid / end frames for checking by eye
  replay_check.json      the replays' outcomes vs the logged evaluation rows
Run: OMP_NUM_THREADS=1 .venv/bin/python scripts/lc_figures.py [--no-gif]
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts")); sys.path.insert(0, os.path.join(ROOT, "src"))
from lc_core import ARMS, ARM_LABEL, run_episode  # noqa: E402

D = os.path.join(ROOT, "archive", "LC_full_stack")
FIG = os.path.join(D, "figures")
COL = {"a_kin": "#257de0", "b_teacher": "#f47230", "c_snn": "#00b894", "d_snn8": "#b07c00"}
TEXT, TEXT2 = "#191919", "#666666"
GIF_NET, GIF_SEED = 0, 14000


def load_rows():
    return [json.loads(l) for l in open(os.path.join(D, "results", "episodes.jsonl"))]


def outcome(r):
    return "reached" if r["reached"] else ("fell" if r["fell"] else ("collision" if r["collision"] else "timeout"))


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#aaaaaa")
    ax.tick_params(colors=TEXT2, labelsize=8)


def fig_traj(rows):
    ix = {(r["arm"], r["net"], r["seed"]): r for r in rows}
    seeds = [14000, 14001, 14002]
    fig, axs = plt.subplots(1, 3, figsize=(13.5, 4.9))
    mk = {"reached": "*", "collision": "X", "fell": "v", "timeout": "s"}
    for ax, s in zip(axs, seeds):
        r0 = ix[("a_kin", 0, s)]
        for (x, y, rad, vx, vy) in r0["obstacles0"]:
            dyn = abs(vx) + abs(vy) > 0
            ax.add_patch(Circle((x, y), rad, fc="#e8e8e8" if not dyn else "white", ec="#888888",
                                ls="--" if dyn else "-", lw=1))
            if dyn:
                ax.annotate("", xy=(x + 3 * vx, y + 3 * vy), xytext=(x, y),
                            arrowprops=dict(arrowstyle="->", color="#888888", lw=1))
        g = r0["goal"]
        ax.add_patch(Circle(g, 0.6, fc="none", ec="#008a17", lw=1.5))
        ax.text(g[0], g[1] + 0.75, "goal", ha="center", fontsize=8, color=TEXT2)
        for a in ARMS:
            r = ix[(a, 0, s)]
            t = np.array(r["traj"])
            ax.plot(t[:, 0], t[:, 1], color=COL[a], lw=2, label=ARM_LABEL[a])
            o = outcome(r)
            ax.plot(t[-1, 0], t[-1, 1], mk[o], color=COL[a], ms=10, mec="white", mew=1)
        t = np.array(ix[("a_kin", 0, s)]["traj"])
        ax.plot(t[0, 0], t[0, 1], "o", color=TEXT, ms=6)
        ax.text(t[0, 0], t[0, 1] - 0.45, "start", ha="center", fontsize=8, color=TEXT2)
        ax.plot([-5, 5, 5, -5, -5], [-5, -5, 5, 5, -5], color="#888888", lw=1)
        ax.set_xlim(-5.2, 5.2); ax.set_ylim(-5.2, 5.2); ax.set_aspect("equal")
        outs = ", ".join(f"{a[0]}: {outcome(ix[(a, 0, s)])}" for a in ARMS)
        ax.set_title(f"net 0, env seed {s}\n{outs}", fontsize=9, color=TEXT)
        style(ax)
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, frameon=False, fontsize=9)
    fig.text(0.5, 0.075, "end marker: ★ reached, ✕ collision, ▼ fell, ■ timeout; grey = static obstacle (start "
                         "positions), dashed + arrow = moving obstacle (3 s of motion)", ha="center", fontsize=8, color=TEXT2)
    fig.suptitle("Same layouts, four locomotion layers under the same frozen SNN v2 navigator", fontsize=11, color=TEXT)
    fig.tight_layout(rect=(0, 0.1, 1, 0.95))
    fig.savefig(os.path.join(FIG, "fig_trajectories.png"), dpi=140)
    plt.close(fig)


def fig_bars():
    A = json.load(open(os.path.join(D, "analysis.json")))["descriptive"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.4), gridspec_kw={"width_ratios": [1.5, 1]})
    metrics = [("success", "success"), ("collision", "collision"), ("fall", "fall")]
    w = 0.2
    for j, a in enumerate(ARMS):
        xs = np.arange(len(metrics)) + (j - 1.5) * (w + 0.01)
        m = [A[a][k]["mean"] for k, _ in metrics]
        lo = [A[a][k]["mean"] - A[a][k]["ci95"][0] for k, _ in metrics]
        hi = [A[a][k]["ci95"][1] - A[a][k]["mean"] for k, _ in metrics]
        ax1.bar(xs, m, w, color=COL[a], label=ARM_LABEL[a], yerr=[lo, hi], ecolor="#444444", capsize=2,
                error_kw=dict(lw=1))
        for x, v in zip(xs, m):
            ax1.text(x, v + 2.5, f"{v:.1f}", ha="center", fontsize=7, color=TEXT, rotation=90)
    ax1.set_xticks(range(len(metrics))); ax1.set_xticklabels([n for _, n in metrics], fontsize=9)
    ax1.set_ylabel("% of episodes (95 % CI, 120 units)", fontsize=9, color=TEXT2)
    ax1.set_ylim(0, 105)
    ax1.legend(frameon=False, fontsize=8, loc="upper right")
    ax1.set_title("Episode outcome", fontsize=10, color=TEXT)
    style(ax1)
    order = ["b_teacher", "c_snn", "d_snn8", "a_kin"]
    nav = [A[a]["uJ_per_m_nav"]["mean"] for a in order]
    wlk = [A[a]["uJ_per_m_walk"]["mean"] for a in order]
    y = np.arange(len(order))
    ax2.barh(y, nav, 0.6, color="#9c9c9c", label="navigator (SNN v2)")
    ax2.barh(y, wlk, 0.6, left=np.array(nav) + 0.6, color=[COL[a] for a in order], label="walker")
    for yi, a, n_, w_ in zip(y, order, nav, wlk):
        tot = A[a]["uJ_per_m_headline"]
        ax2.text(n_ + w_ + 3, yi, f"{tot['mean']:.0f} µJ/m  (walker {w_:.1f})", va="center", fontsize=8, color=TEXT)
    ax2.set_yticks(y); ax2.set_yticklabels([ARM_LABEL[a] for a in order], fontsize=8)
    ax2.invert_yaxis()
    ax2.set_xlabel("compute energy per metre travelled, µJ/m (E1-v2 int8, analytical)", fontsize=8, color=TEXT2)
    ax2.set_xlim(0, max(np.array(nav) + np.array(wlk)) * 1.55)
    ax2.set_title("Energy per metre: navigator (grey) + walker", fontsize=10, color=TEXT)
    style(ax2)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_success_energy.png"), dpi=140)
    plt.close(fig)


# ----------------------------------------------------------------------------- rendering
class TopDown:
    def __init__(self, env, w, h, trail_rgba):
        import mujoco
        self.mj = mujoco
        self.r = mujoco.Renderer(env.model, height=h, width=w)
        self.cam = mujoco.MjvCamera()
        self.cam.lookat[:] = [0, 0, 0]
        self.cam.distance, self.cam.azimuth, self.cam.elevation = 15.5, 90, -89.9
        self.opt = mujoco.MjvOption(); self.opt.geomgroup[4] = 1
        self.trail, self.rgba = [], np.array(trail_rgba, np.float32)

    def __call__(self, env):
        mj = self.mj
        p = env.data.qpos[:3]
        self.trail.append(p[:2].copy())
        self.r.update_scene(env.data, camera=self.cam, scene_option=self.opt)
        sc = self.r.scene
        for q in self.trail[::2][-400:]:
            if sc.ngeom >= sc.maxgeom:
                break
            mj.mjv_initGeom(sc.geoms[sc.ngeom], mj.mjtGeom.mjGEOM_SPHERE, np.array([0.05, 0, 0]),
                            np.array([q[0], q[1], 0.03]), np.eye(3).flatten(), self.rgba)
            sc.ngeom += 1
        return self.r.render()

    def close(self):
        self.r.close()


def label(img, text):
    from PIL import Image, ImageDraw
    im = Image.fromarray(img); d = ImageDraw.Draw(im)
    d.rectangle([0, 0, im.width, 18], fill=(255, 255, 255))
    d.text((4, 3), text, fill=(25, 25, 25))
    return np.asarray(im)


def hex_rgba(h):
    h = h.lstrip("#")
    return [int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)] + [1.0]


def render_episode(arm, every, chase):
    frames = []
    st = {}

    def cb(env, k):
        if "td" not in st:
            st["td"] = TopDown(env, 300, 300, hex_rgba(COL[arm]))
        if k % every == 0 or k == 1:
            td = st["td"](env)
            t = env.t
            img = label(td, f"{ARM_LABEL[arm]}  t={t:4.1f}s")
            if chase:
                ch = env.bot.render(w=300, h=300, cam_dist=2.2, azimuth=135, elevation=-25)
                img = np.concatenate([img, label(ch, "chase camera")], axis=1)
            frames.append(img)
        else:
            st["td"].trail.append(env.data.qpos[:2].copy())

    row = run_episode(arm, GIF_NET, GIF_SEED, frame_cb=cb)
    # final frame (terminal state)
    return row, frames, st


def gifs(rows):
    import imageio.v2 as imageio
    from PIL import Image
    ix = {(r["arm"], r["net"], r["seed"]): r for r in rows}
    os.makedirs(os.path.join(FIG, "frames"), exist_ok=True)
    check = {}
    keys = ["reached", "collision", "kind", "fell", "decisions", "t", "path_m"]
    # 1. full stack GIF (arm c) with chase cam
    row, frames, _ = render_episode("c_snn", 3, chase=True)
    log = ix[("c_snn", GIF_NET, GIF_SEED)]
    check["c_snn"] = {"replay": {k: row[k] for k in keys}, "logged": {k: log[k] for k in keys},
                      "match": all(row[k] == log[k] for k in keys)}
    frames += [frames[-1]] * 8
    imageio.mimsave(os.path.join(FIG, "lc_fullstack_net0_seed14000.gif"), frames, duration=0.12, loop=0)
    n = len(frames) - 8
    for tag, i in (("start", 0), ("mid", n // 2), ("end", n - 1)):
        Image.fromarray(frames[i]).save(os.path.join(FIG, "frames", f"fullstack_{tag}.png"))
    # 2. four arms side by side (top-down)
    per = {}
    for a in ARMS:
        row, fr, _ = render_episode(a, 3, chase=False)
        log = ix[(a, GIF_NET, GIF_SEED)]
        check[a] = check.get(a, {}) | {"replay_topdown": {k: row[k] for k in keys}, "logged": {k: log[k] for k in keys},
                                       "match_topdown": all(row[k] == log[k] for k in keys)}
        per[a] = fr
    L = max(len(f) for f in per.values()) + 8
    comp = []
    for i in range(L):
        comp.append(np.concatenate([per[a][min(i, len(per[a]) - 1)] for a in ARMS], axis=1))
    comp = [np.asarray(Image.fromarray(c).resize((c.shape[1] * 3 // 4, c.shape[0] * 3 // 4))) for c in comp]
    imageio.mimsave(os.path.join(FIG, "lc_4arms_net0_seed14000.gif"), comp, duration=0.12, loop=0)
    for tag, i in (("start", 0), ("mid", L // 2), ("end", L - 1)):
        Image.fromarray(comp[i]).save(os.path.join(FIG, "frames", f"4arms_{tag}.png"))
    json.dump(check, open(os.path.join(D, "replay_check.json"), "w"), indent=1)
    print(json.dumps({a: (c.get("match"), c.get("match_topdown")) for a, c in check.items()}))


def main():
    os.makedirs(FIG, exist_ok=True)
    rows = load_rows()
    fig_traj(rows)
    fig_bars()
    if "--no-gif" not in sys.argv:
        gifs(rows)


if __name__ == "__main__":
    main()
