"""R4 phase 0': top-down GIFs that make each new shift family visible (user verifies by video).

  python scripts/r4_shift_gifs.py e2   -> archive/R4_shifts/gif_e2_body.gif
  python scripts/r4_shift_gifs.py e3   -> archive/R4_shifts/gif_e3_sensing.gif
  python scripts/r4_shift_gifs.py e1   -> archive/R4_shifts/gif_e1_traps.gif

Each panel is one recorded Go2NavEnv episode (real MuJoCo dynamics, real LiDAR raycasts);
panels in a GIF share a clock. Drawn per frame: obstacles (blue static, orange moving, grey trap
walls), goal (green), the robot (triangle) and its trail. E3 panels also draw the LiDAR as the
NAVIGATOR sees it (each observed range plotted at the bearing the navigator assumes for that ray
index): red = what the net gets, faint grey = the true scan at that moment. Shift onset is
marked in the title (turns red once active).
"""
from __future__ import annotations

import io
import os
import sys
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import torch  # noqa: F401  (import before matplotlib/PIL: Windows DLL-order conflict otherwise)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from nmc.envs.go2_nav_env import OBST_RADIUS
OUT = ROOT / "archive" / "R4_shifts"
SNN0 = "snn:assets/t2/s3/s5/seq_T5_reset_dm_sd_s5r2.pt"


def record(cfg, seed, policy="snn", fixed_action=None, start=None, max_s=None, mpc_cfg=None):
    """Run one episode; return per-step dicts + static scene info."""
    from p2_shifts import make_env
    from t2_eval_students import Student
    env = make_env(cfg.shift_type, cfg)
    obs, _ = env.reset(seed=seed)
    if start is not None:          # open-loop runs: fixed start pose
        import mujoco
        q = env.data.qpos; q[0:2] = start[:2]
        q[3:7] = [np.cos(start[2] / 2), 0, 0, np.sin(start[2] / 2)]
        mujoco.mj_forward(env.model, env.data)
        obs = env._observation()
    if policy == "mpc":
        from nmc.controllers.mpc_teacher import MPCTeacher, MPCConfig
        mpc = MPCTeacher(MPCConfig(**(mpc_cfg or {}))); mpc.reset(seed)
        act = lambda o: mpc.act(o, env)
    elif fixed_action is not None:
        act = lambda o: fixed_action
    else:
        st = Student(SNN0 if policy == "snn" else policy, seed)
        act = st.act
    stat = [env.data.mocap_pos[env._mocap[n]][:2].copy() for n in env._active_s]
    frames, info = [], {}
    n = 0
    while True:
        pos, yaw = env._robot_pose()
        true_scan = None
        if env._shifted and cfg.shift_type in ("lidar_yaw", "range_noise", "lidar_stale", "scan_rate"):
            sh = env._shifted
            env._shifted = False
            rng_state = env.rng.bit_generator.state
            true_scan = env._raycast_lidar()            # clean scan for the overlay only
            env.rng.bit_generator.state = rng_state
            env._shifted = sh
        frames.append(dict(t=env.t, pos=pos.copy(), yaw=yaw, lidar=obs[:32].copy(), true=true_scan,
                           dyn=[env.data.mocap_pos[env._mocap[d["name"]]][:2].copy() for d in env._active_d],
                           shifted=env._shifted))
        obs, r, term, trunc, info = env.step(act(obs))
        n += 1
        if term or trunc:
            break
        if max_s and env.t >= max_s:
            info = {"open_loop_end": True}
            break
    pos, yaw = env._robot_pose()
    frames.append(dict(t=env.t, pos=pos.copy(), yaw=yaw, lidar=obs[:32].copy(), true=None,
                       dyn=[env.data.mocap_pos[env._mocap[d["name"]]][:2].copy() for d in env._active_d],
                       shifted=env._shifted))
    scene = dict(static=stat, walls=env._wall_xy.copy(), wall_r=env._wall_r, goal=env.goal.copy(),
                 info=info, onset=cfg.shift_time_s)
    env.close()
    return frames, scene


def outcome(info):
    if info.get("open_loop_end"):
        return "(end of open-loop run)"
    if info.get("reached"):
        return "REACHED"
    if info.get("fell"):
        return "FELL"
    if info.get("collision"):
        return f"COLLISION ({info.get('collision_kind')})"
    return "TIMEOUT"


def draw_panel(ax, frames, scene, k, title, rays=False, view=None, show_goal=True):
    f = frames[min(k, len(frames) - 1)]
    done = k >= len(frames) - 1
    ax.clear()
    ax.add_patch(plt.Rectangle((-5, -5), 10, 10, fill=False, lw=1.5, ec="0.4"))
    for p in scene["static"]:
        ax.add_patch(plt.Circle(p, OBST_RADIUS, color="#4a74c9"))
    for p in scene["walls"]:
        ax.add_patch(plt.Circle(p, scene["wall_r"], color="0.4"))
    for p in f["dyn"]:
        ax.add_patch(plt.Circle(p, OBST_RADIUS, color="#e8892b"))
    if show_goal:
        ax.add_patch(plt.Circle(scene["goal"], 0.6, color="#3cb44b", alpha=0.45))
    tr = np.array([g["pos"] for g in frames[:k + 1]])
    on = np.array([g["shifted"] for g in frames[:k + 1]])
    ax.plot(tr[~on, 0], tr[~on, 1], color="0.5", lw=1.2)
    if on.any():
        ax.plot(tr[on, 0], tr[on, 1], color="crimson", lw=1.5)
    p, yaw = f["pos"], f["yaw"]
    if rays:
        # scans as outlines of the free-space polygon (compresses far better than 32 lines)
        ang = yaw + np.linspace(-np.pi, np.pi, 32, endpoint=False)
        if f["true"] is not None:
            d = f["true"] * 8.0
            P = np.c_[p[0] + d * np.cos(ang), p[1] + d * np.sin(ang)]
            ax.add_patch(plt.Polygon(P, closed=True, fc="0.85", ec="0.55", lw=0.8, alpha=0.6))
        d = f["lidar"] * 8.0
        col = "crimson" if f["shifted"] else "#2a9d8f"
        P = np.c_[p[0] + d * np.cos(ang), p[1] + d * np.sin(ang)]
        ax.add_patch(plt.Polygon(P, closed=True, fill=False, ec=col, lw=1.2))
        ax.scatter(P[:, 0], P[:, 1], s=7, color=col, zorder=5)
        ax.plot([p[0], P[16, 0]], [p[1], P[16, 1]], color=col, lw=0.8, ls=":")   # ray 16 = "ahead"
    tri = np.array([[0.35, 0], [-0.25, 0.18], [-0.25, -0.18]])
    R = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
    ax.add_patch(plt.Polygon(tri @ R.T + p, color="k"))
    if view == "follow":
        ax.set_xlim(p[0] - 2.8, p[0] + 2.8); ax.set_ylim(p[1] - 2.8, p[1] + 2.8)
    elif view is None:
        ax.set_xlim(-5.2, 5.2); ax.set_ylim(-5.2, 5.2)
    else:
        ax.set_xlim(*view[0]); ax.set_ylim(*view[1])
    ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    status = f"t={f['t']:4.1f}s" + ("  " + outcome(scene["info"]) if done else "")
    ax.set_title(f"{title}\n{status}", fontsize=8, color="crimson" if f["shifted"] else "k")


def save_gif(panels, path, ncols, step=5, fps=10, size=2.6, max_kb=300, rays=False, views=None,
             suptitle="", k0=0, k1=None):
    """panels: list of (frames, scene, title, rays?). Shared clock; frames every `step` steps."""
    T = max(len(fr) for fr, *_ in panels)
    nrows = int(np.ceil(len(panels) / ncols))
    for attempt in range(10):
        dpi = (80, 70, 62, 55)[min(attempt, 3)]
        fig, axs = plt.subplots(nrows, ncols, figsize=(size * ncols, size * nrows + 0.3), squeeze=False)
        for ax in axs.flat[len(panels):]:
            ax.axis("off")
        if suptitle:
            fig.suptitle(suptitle, fontsize=9)
        imgs = []
        kend = T if k1 is None else min(T, k1)
        ks = list(range(k0, kend, step)) + [kend - 1] * 8   # hold the last frame
        for k in ks:
            for i, (fr, sc, title, ry) in enumerate(panels):
                draw_panel(axs.flat[i], fr, sc, k, title, rays=ry,
                           view=None if views is None else views[i])
            fig.tight_layout()
            buf = io.BytesIO(); fig.savefig(buf, format="png", dpi=dpi); buf.seek(0)
            imgs.append(Image.open(buf).convert("RGB").quantize(colors=32, method=Image.Quantize.MEDIANCUT))
        plt.close(fig)
        imgs[0].save(path, save_all=True, append_images=imgs[1:], duration=int(1000 / fps), loop=0,
                     optimize=True)
        kb = path.stat().st_size / 1024
        print(f"{path.name}: {len(imgs)} frames, dpi {dpi}, {kb:.0f} KB", flush=True)
        if kb <= max_kb:
            return
        step = int(step * 1.3) + 1


# ------------------------------------------------------------------------------------------ E2
def gif_e2(sev):
    from p2_shifts import make_env_cfg
    ons = 1.0
    start = (-4.0, -3.0, 0.0)
    base = dict(n_static_obstacles=0, n_dynamic_obstacles=0)
    panels = []
    for name, shift, s in [("open loop 'forward': nominal", "none", 0),
                           (f"open loop: steer bias {sev['steer_bias']:g} rad/s", "steer_bias", sev["steer_bias"]),
                           (f"open loop: left legs x{sev['actuator_asym']}", "actuator_asym", sev["actuator_asym"]),
                           (f"open loop: +{sev['payload']:g} kg", "payload", sev["payload"])]:
        cfg = make_env_cfg(shift, s, ons)
        for k, v in base.items():
            setattr(cfg, k, v)
        fr, sc = record(cfg, 50001, fixed_action=0, start=start, max_s=12.0)
        panels.append((fr, sc, name, False))
    seed = 50005
    for name, shift, s in [("SNN v2, no shift", "none", 0),
                           (f"SNN v2, steer bias {sev['steer_bias']:g}", "steer_bias", sev["steer_bias"]),
                           (f"SNN v2, cmd latency {sev['cmd_latency']:g} steps", "cmd_latency", sev["cmd_latency"]),
                           (f"SNN v2, +{sev['payload']:g} kg", "payload", sev["payload"])]:
        fr, sc = record(make_env_cfg(shift, s, 3.0), seed)
        panels.append((fr, sc, name, False))
    save_gif(panels, OUT / "gif_e2_body.gif", ncols=4, step=10, size=3.0,
             suptitle="E2 body shifts (red trail = after onset). Top: constant 'forward' command. "
                      "Bottom: frozen SNN v2 navigating (same map).")


# ------------------------------------------------------------------------------------------ E3
def gif_e3(sev, seed=50013):
    """One single-panel GIF per E3 shift (gif_e3_<shift>.gif): robot-centred 5.6 m window,
    0.5 s before to 7 s after the onset (3 s)."""
    from p2_shifts import make_env_cfg
    for name, shift, s in [(f"mount yaw {sev['lidar_yaw']:g} deg", "lidar_yaw", sev["lidar_yaw"]),
                           (f"range noise sd {sev['range_noise']:g} m", "range_noise", sev["range_noise"]),
                           (f"stale scans {sev['lidar_stale']:g} steps", "lidar_stale", sev["lidar_stale"]),
                           (f"scan held {sev['scan_rate']:g} steps", "scan_rate", sev["scan_rate"])]:
        fr, sc = record(make_env_cfg(shift, s, 3.0), seed)
        save_gif([(fr, sc, f"SNN v2, {name}", True)], OUT / f"gif_e3_{shift}.gif", ncols=1, step=2,
                 size=3.6, fps=10, views=["follow"], k0=int(2.5 * 25), k1=int(10 * 25),
                 suptitle="red = scan the net sees (assumed bearings), grey = true")


# ------------------------------------------------------------------------------------------ E1
def gif_e1(ids, seed=60001, mpc_cfg=None):
    from p2_shifts import make_env_cfg
    panels = []
    for lid in ids:
        cfg = make_env_cfg("trap", lid, 0)
        fr, sc = record(cfg, seed)
        panels.append((fr, sc, f"layout {lid}: frozen SNN v2", False))
        fr, sc = record(cfg, seed, policy="mpc", mpc_cfg=mpc_cfg)
        panels.append((fr, sc, f"layout {lid}: MPC teacher", False))
    save_gif(panels, OUT / "gif_e1_traps.gif", ncols=2, step=30, size=3.0, fps=6,
             suptitle="E1 trap layouts (same start): frozen SNN v2 vs privileged MPC teacher")


if __name__ == "__main__":
    import json
    which = sys.argv[1]
    sev = json.loads((OUT / "chosen.json").read_text()) if (OUT / "chosen.json").exists() else {}
    if which == "e2":
        gif_e2(sev)
    elif which == "e3":
        gif_e3(sev)
    elif which == "e1":
        ids = [int(x) for x in sys.argv[2].split(",")]
        seed = int(sys.argv[3]) if len(sys.argv) > 3 else 60001
        gif_e1(ids, seed, mpc_cfg=sev.get("trap_mpc_cfg"))
