"""T1: side-by-side top-down replay of the A* teacher vs the MPC teacher on the SAME episode.

For a given env seed, runs both teachers exactly as scripts/t1_eval_teacher.py does
(base distribution, shift disabled, A* with the D3 inflation config, MPC with
reset(seed)), logs robot pose + all obstacle discs every step (plus the MPC's chosen
action, Q-values and its best predicted 3.2 s rollout), and writes
archive/T1_teacher_v2/compare_seed<seed>.gif and a PNG of the final frame.

Usage: python scripts/t1_render_compare.py --seeds 1013 1033 1045 1056
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
OUT = ROOT / "archive" / "T1_teacher_v2"
ACT = ["fwd", "left", "right", "brake"]


def rollout_xy(T, pos, yaw, v, w, plan):
    """Integrate the sysid unicycle model along a chosen action sequence."""
    x, y, th = pos[0], pos[1], yaw
    out = []
    for a in plan:
        v += T.av * (T.V[a] - v)
        w += T.aw * (T.W[a] - w)
        x += v * np.cos(th) * T.cfg.dt
        y += v * np.sin(th) * T.cfg.dt
        th += w * T.cfg.dt
        out.append((x, y))
    return np.array(out)


def run(name, seed):
    from nmc.envs.go2_nav_env import Go2NavEnv, Go2NavConfig
    env = Go2NavEnv(Go2NavConfig(shift_time_s=1e9, episode_len_s=60.0))
    if name == "astar":
        from nmc.controllers.privileged_expert import PrivilegedExpert, PrivilegedConfig
        teacher = PrivilegedExpert(PrivilegedConfig(inflate_m=0.9,
                                                    fallback_inflations_m=(0.9, 0.7, 0.55)))
    else:
        from nmc.controllers.mpc_teacher import MPCTeacher
        teacher = MPCTeacher()
    obs = env.reset(seed=seed)
    obs = obs[0] if isinstance(obs, tuple) else obs
    if name == "mpc":
        teacher.reset(seed)
    log = []
    info = {}
    while True:
        pos, yaw, goal, obst = env.privileged_state()
        rec = {"pos": np.array(pos, float), "yaw": float(yaw), "goal": np.array(goal, float),
               "obst": np.array(obst, float)}
        if name == "mpc":
            s = env.bot.base_state()
            a, q = teacher.plan(env)
            rec["q"] = q.copy()
            rec["pred"] = rollout_xy(teacher, pos, yaw, s["vx"], s["yaw_rate"], teacher.prev_plan)
        else:
            a = teacher.act(obs, env)
        rec["a"] = int(a)
        log.append(rec)
        obs, r, term, trunc, info = env.step(a)
        if term or trunc:
            break
    pos, yaw, goal, obst = env.privileged_state()
    log.append({"pos": np.array(pos, float), "yaw": float(yaw), "goal": np.array(goal, float),
                "obst": np.array(obst, float), "a": -1})
    env.close()
    if info.get("reached"):
        outcome = f"REACHED  t={info['t']:.1f} s"
    elif info.get("collision"):
        outcome = f"COLLISION ({info.get('collision_kind')})  t={info['t']:.1f} s"
    elif info.get("fell"):
        outcome = f"FELL  t={info['t']:.1f} s"
    else:
        outcome = "TIMEOUT  t=60 s"
    return log, outcome, info


def draw_panel(ax, log, k, title, outcome, done, color):
    import matplotlib.patches as mp
    k = min(k, len(log) - 1)
    rec = log[k]
    ax.clear()
    ax.set_xlim(-5.2, 5.2); ax.set_ylim(-5.2, 5.2); ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    ax.add_patch(mp.Rectangle((-5, -5), 10, 10, fill=False, lw=2, ec="k"))
    for o in rec["obst"]:
        moving = o[3] ** 2 + o[4] ** 2 > 1e-9
        ax.add_patch(mp.Circle((o[0], o[1]), o[2], color=("tab:orange" if moving else "0.45"),
                               alpha=0.85, lw=0))
        if moving:
            ax.arrow(o[0], o[1], o[3] * 2.0, o[4] * 2.0, head_width=0.15, color="tab:red", lw=1.2)
    g = rec["goal"]
    ax.add_patch(mp.Circle((g[0], g[1]), 0.6, fill=False, ec="tab:green", lw=2, ls="--"))
    ax.plot(g[0], g[1], "*", color="tab:green", ms=12)
    trail = np.array([r["pos"] for r in log[:k + 1]])
    ax.plot(trail[:, 0], trail[:, 1], "-", color=color, lw=1.5, alpha=0.8)
    if "pred" in rec and not done:
        p = rec["pred"]
        ax.plot(p[:, 0], p[:, 1], "--", color="tab:purple", lw=1.2, label="best 3.2 s plan")
    x, y, th = rec["pos"][0], rec["pos"][1], rec["yaw"]
    tri = np.array([[0.42, 0], [-0.3, 0.2], [-0.3, -0.2]])
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    ax.add_patch(mp.Polygon(tri @ R.T + [x, y], color=color))
    txt = f"t={k * 0.04:.1f} s"
    if rec.get("a", -1) >= 0:
        txt += f"  action={ACT[rec['a']]}"
    if "q" in rec and not done:
        q = rec["q"] - rec["q"].min()
        txt += "\nQ-min: " + " ".join(f"{ACT[i][0].upper()}{q[i]:.2f}" for i in range(4))
    ax.text(-5.1, 5.05, txt, fontsize=7, va="top", family="monospace")
    ax.set_title(title, fontsize=9)
    if done:
        good = outcome.startswith("REACHED")
        ax.text(0, -4.6, outcome, ha="center", fontsize=9, weight="bold",
                color=("tab:green" if good else "tab:red"),
                bbox=dict(fc="white", ec="none", alpha=0.8))


def render(seed, step=6, max_frames=110, dpi=85):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter
    la, oa, _ = run("astar", seed)
    lm, om, _ = run("mpc", seed)
    n = max(len(la), len(lm))
    st = max(step, int(np.ceil(n / max_frames)))
    frames = list(range(0, n, st)) + [n - 1] * 6
    fig, axs = plt.subplots(1, 2, figsize=(8.4, 4.5), dpi=dpi)

    def draw(k):
        draw_panel(axs[0], la, k, "A* teacher (v1, D3 config)", oa, k >= len(la) - 1, "tab:blue")
        draw_panel(axs[1], lm, k, "MPC teacher (v2)", om, k >= len(lm) - 1, "tab:cyan")
        fig.suptitle(f"T1 teacher comparison, env seed {seed} (identical layout and obstacle motion)",
                     fontsize=9)
        fig.tight_layout()

    anim = FuncAnimation(fig, draw, frames=frames)
    out = OUT / f"compare_seed{seed}.gif"
    anim.save(out, writer=PillowWriter(fps=8))
    draw(n - 1)
    fig.savefig(OUT / f"compare_seed{seed}.png")
    plt.close(fig)
    print(f"seed {seed}: A* {oa} | MPC {om} | {out.stat().st_size / 1024:.0f} KB, "
          f"{len(frames)} frames", flush=True)
    return oa, om


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", required=True)
    ap.add_argument("--step", type=int, default=6)
    ap.add_argument("--max-frames", type=int, default=110)
    args = ap.parse_args()
    for s in args.seeds:
        render(s, step=args.step, max_frames=args.max_frames)


if __name__ == "__main__":
    main()
