"""L-C2 figures + GIFs. GIF episode fixed in advance (as in L-C): net 0, first evaluation seed 86000.

  fig_outcomes_energy.png  outcome rates (95 % CI over 120 units) + stack energy per metre
  fig_tracking.png         full-stack yaw / planar tracking error per arm + L9 held-out walking errors per seed
  fig_dagger_rounds.png    training-side rollouts per DAgger round: success / dynamic collisions / action MSE
  lc2_3arms_net0_seed86000.gif  teacher | original t2c_sp | LC2 on the same episode, top-down
  lc2_fullstack_net0_seed86000.gif  LC2 walker: top-down + chase camera
  frames/*.png             start / mid / end frames + a chase-camera strip for checking by eye
  replay_check.json        replays vs logged evaluation rows
Run: MUJOCO_GL=egl OMP_NUM_THREADS=1 .venv/bin/python scripts/lc2_figures.py [--no-gif]
"""
from __future__ import annotations

import gc
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts")); sys.path.insert(0, os.path.join(ROOT, "src"))
from lc2_core import ARM2_LABEL, ARMS2, run_episode2  # noqa: E402
from lc_figures import TopDown, hex_rgba, label, style  # noqa: E402

D = os.path.join(ROOT, "archive", "LC2_closed_loop_dagger")
FIG = os.path.join(D, "figures")
COL = {"b_teacher": "#f47230", "c_snn": "#00b894", "e_lc2": "#7b3fe4", "f_lc2q8": "#b07c00"}
TEXT, TEXT2 = "#191919", "#666666"
GIF_NET, GIF_SEED = 0, 86000
SHORT = {"b_teacher": "teacher MLP", "c_snn": "t2c_sp (orig.)", "e_lc2": "LC2 float", "f_lc2q8": "LC2 int8"}


def fig_outcomes():
    A = json.load(open(os.path.join(D, "analysis_fullstack.json")))["descriptive"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.4), gridspec_kw={"width_ratios": [1.6, 1]})
    metrics = [("success", "success"), ("coll_dynamic", "moving-obstacle\ncollision"),
               ("coll_static", "static\ncollision"), ("fall", "fall")]
    w = 0.2
    for j, a in enumerate(ARMS2):
        xs = np.arange(len(metrics)) + (j - 1.5) * (w + 0.01)
        m = [A[a][k]["mean"] for k, _ in metrics]
        lo = [A[a][k]["mean"] - A[a][k]["ci95"][0] for k, _ in metrics]
        hi = [A[a][k]["ci95"][1] - A[a][k]["mean"] for k, _ in metrics]
        ax1.bar(xs, m, w, color=COL[a], label=ARM2_LABEL[a], yerr=[lo, hi], ecolor="#444444", capsize=2, error_kw=dict(lw=1))
        for x, v in zip(xs, m):
            ax1.text(x, v + 2.5, f"{v:.1f}", ha="center", fontsize=7, color=TEXT, rotation=90)
    ax1.set_xticks(range(len(metrics))); ax1.set_xticklabels([n for _, n in metrics], fontsize=9)
    ax1.set_ylabel("% of episodes (95 % CI, 120 units)", fontsize=9, color=TEXT2)
    ax1.set_ylim(0, 105); ax1.legend(frameon=False, fontsize=8, loc="upper right")
    ax1.set_title("Episode outcome (3000 episodes per arm, fresh seeds 86000–88999)", fontsize=10, color=TEXT)
    style(ax1)
    y = np.arange(len(ARMS2))
    nav = [A[a]["uJ_per_m_nav"]["mean"] for a in ARMS2]
    wlk = [A[a]["uJ_per_m_walk"]["mean"] for a in ARMS2]
    ax2.barh(y, nav, 0.6, color="#9c9c9c", label="navigator")
    ax2.barh(y, wlk, 0.6, left=nav, color=[COL[a] for a in ARMS2], label="walker")
    for yi, a, n_, w_ in zip(y, ARMS2, nav, wlk):
        ax2.text(n_ + w_ + 3, yi, f"{A[a]['uJ_per_m']['mean']:.0f} µJ/m (walker {w_:.1f})", va="center", fontsize=8, color=TEXT)
    ax2.set_yticks(y); ax2.set_yticklabels([SHORT[a] for a in ARMS2], fontsize=8); ax2.invert_yaxis()
    ax2.set_xlim(0, max(np.add(nav, wlk)) * 1.6)
    ax2.set_xlabel("compute energy per metre, µJ/m (E1-v2 int8, analytical)", fontsize=8, color=TEXT2)
    ax2.set_title("Energy per metre: navigator (grey) + walker", fontsize=10, color=TEXT)
    style(ax2)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_outcomes_energy.png"), dpi=140); plt.close(fig)


def fig_tracking():
    A = json.load(open(os.path.join(D, "analysis_fullstack.json")))["descriptive"]
    W = json.load(open(os.path.join(D, "results", "walk", "walk_heldout.json")))
    fig, axs = plt.subplots(1, 2, figsize=(11, 4))
    ax = axs[0]
    for j, (k, nm) in enumerate((("track_wz", "yaw-rate error, rad/s"), ("track_xy", "planar error, m/s"))):
        for i, a in enumerate(ARMS2):
            x = j + (i - 1.5) * 0.2
            m, ci = A[a][k]["mean"], A[a][k]["ci95"]
            ax.bar(x, m, 0.19, color=COL[a], label=ARM2_LABEL[a] if j == 0 else None)
            ax.text(x, m + 0.008, f"{m:.3f}", ha="center", fontsize=7, rotation=90, color=TEXT)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["yaw-rate error (rad/s)", "planar error (m/s)"], fontsize=9)
    ax.set_ylim(0, max(A[a]["track_wz"]["mean"] for a in ARMS2) * 1.35)
    ax.set_title("Full stack: command-tracking error (all ticks)", fontsize=10, color=TEXT)
    ax.legend(frameon=False, fontsize=7, loc="upper right"); style(ax)
    ax = axs[1]
    by = {r["name"]: r for r in W}
    for j, met in enumerate(("wz_err", "xy_err")):
        for i, (nm, col) in enumerate((("teacher", COL["b_teacher"]), ("t2c_sp", COL["c_snn"]), ("lc2", COL["e_lc2"]))):
            names = ["teacher"] if nm == "teacher" else [f"{nm}_s{k}" for k in range(3)]
            for kk, n_ in enumerate(names):
                v = np.nanmean([e[met] for e in by[n_]["episodes"] if not e["fell"]])
                ax.plot(j + (i - 1) * 0.25 + (kk - 1) * 0.05, v, "o", color=col, ms=6,
                        label=(nm if j == 0 and kk == 0 else None))
    ax.set_xticks([0, 1]); ax.set_xticklabels(["yaw-rate error (rad/s)", "planar error (m/s)"], fontsize=9)
    ax.set_ylim(0, None)
    ax.set_title("L9 held-out walking set (140 episodes; one dot per training seed)", fontsize=10, color=TEXT)
    ax.legend(frameon=False, fontsize=8); style(ax)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_tracking.png"), dpi=140); plt.close(fig)


def fig_rounds():
    fig, axs = plt.subplots(1, 3, figsize=(12, 3.6))
    for k in range(3):
        vals = []
        for r in ("r1", "r2"):
            rows = [json.loads(l) for l in open(os.path.join(D, "results", "collect", f"{r}_s{k}.jsonl"))]
            meta = json.loads(str(np.load(os.path.join(ROOT, "data", "lc2_data", f"{r}_s{k}.npz"))["meta"]))
            vals.append((np.mean([x["reached"] for x in rows]) * 100, np.mean([x["kind"] == "dynamic" for x in rows]) * 100,
                         meta["student_teacher_mse"]))
        for ax, j in zip(axs, range(3)):
            ax.plot([0, 1], [vals[0][j], vals[1][j]], "o-", color=COL["e_lc2"], alpha=0.4 + 0.3 * k, label=f"seed {k}")
    for ax, t in zip(axs, ("success % (training seeds)", "moving-obstacle collision %", "student–teacher action MSE at visited states")):
        ax.set_xticks([0, 1]); ax.set_xticklabels(["R1 rollouts\n(orig. t2c_sp)", "R2 rollouts\n(R1 walker)"], fontsize=8)
        ax.set_title(t, fontsize=9, color=TEXT); style(ax)
    axs[0].legend(frameon=False, fontsize=8)
    fig.suptitle("Training-side rollouts (env seeds 80000–85999, 1000 per seed and round; descriptive)", fontsize=10, color=TEXT)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_dagger_rounds.png"), dpi=140); plt.close(fig)


def render(arm, every, chase):
    frames, chase_fr, st = [], [], {}

    def cb(env, k):
        if "td" not in st:
            st["td"] = TopDown(env, 300, 300, hex_rgba(COL[arm]))
        if k % every == 0 or k == 1:
            img = label(st["td"](env), f"{SHORT[arm]}  t={env.t:4.1f}s")
            if chase:
                ch = env.bot.render(w=300, h=300, cam_dist=2.2, azimuth=135, elevation=-25)
                chase_fr.append(ch)
                img = np.concatenate([img, label(ch, f"chase camera  h={env.data.qpos[2]:.2f} m")], axis=1)
            frames.append(img)
        else:
            st["td"].trail.append(env.data.qpos[:2].copy())

    row = run_episode2(arm, GIF_NET, GIF_SEED, frame_cb=cb)
    st["td"].close()
    gc.collect()
    return row, frames, chase_fr


def gifs():
    import imageio.v2 as imageio
    from PIL import Image
    rows = [json.loads(l) for l in open(os.path.join(D, "results", "episodes.jsonl"))]
    ix = {(r["arm"], r["net"], r["seed"]): r for r in rows}
    os.makedirs(os.path.join(FIG, "frames"), exist_ok=True)
    keys = ["reached", "collision", "kind", "fell", "decisions", "t", "path_m"]
    check = {}
    row, frames, ch = render("e_lc2", 3, chase=True)
    log = ix[("e_lc2", GIF_NET, GIF_SEED)]
    check["e_lc2_chase"] = {"replay": {k: row[k] for k in keys}, "logged": {k: log[k] for k in keys},
                            "match": all(row[k] == log[k] for k in keys)}
    imageio.mimsave(os.path.join(FIG, "lc2_fullstack_net0_seed86000.gif"), frames + [frames[-1]] * 8, duration=0.12, loop=0)
    n = len(frames)
    for tag, i in (("start", 0), ("mid", n // 2), ("end", n - 1)):
        Image.fromarray(frames[i]).save(os.path.join(FIG, "frames", f"fullstack_{tag}.png"))
    sel = np.linspace(0, len(ch) - 1, 8).astype(int)
    Image.fromarray(np.concatenate([ch[i] for i in sel], axis=1)).save(os.path.join(FIG, "frames", "chase_strip.png"))
    per = {}
    for a in ("b_teacher", "c_snn", "e_lc2"):
        row, fr, _ = render(a, 3, chase=False)
        log = ix[(a, GIF_NET, GIF_SEED)]
        check[a] = {"replay": {k: row[k] for k in keys}, "logged": {k: log[k] for k in keys},
                    "match": all(row[k] == log[k] for k in keys)}
        per[a] = fr
    L = max(len(f) for f in per.values()) + 8
    comp = [np.concatenate([per[a][min(i, len(per[a]) - 1)] for a in per], axis=1) for i in range(L)]
    imageio.mimsave(os.path.join(FIG, "lc2_3arms_net0_seed86000.gif"), comp, duration=0.12, loop=0)
    for tag, i in (("start", 0), ("mid", L // 2), ("end", L - 1)):
        Image.fromarray(comp[i]).save(os.path.join(FIG, "frames", f"3arms_{tag}.png"))
    json.dump(check, open(os.path.join(D, "replay_check.json"), "w"), indent=1)
    print(json.dumps({a: c["match"] for a, c in check.items()}))


def main():
    os.makedirs(FIG, exist_ok=True)
    if "--gif-only" not in sys.argv:
        fig_outcomes(); fig_tracking(); fig_rounds()
    if "--no-gif" not in sys.argv:
        gifs()


if __name__ == "__main__":
    main()
