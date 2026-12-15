"""T1 video gate: gait diagram for one recorded episode (kinematic MuJoCo replay on the exported tile).

Per control step: foot positions (Menagerie foot geoms FL/FR/RL/RR) -> clearance above the tile height map,
contact = clearance < 2 cm; base height above the ground under the base; forward progress from the env
origin. Writes <out>.png (top: contact strip = gait diagram, black = stance; middle: foot clearance;
bottom: base height and forward progress vs the commanded 0.6 m/s) and returns the metrics:
  n_ticks_50hz (number of 50 Hz CONTROL TICKS analysed; renamed from "steps", which was easily misread as
  footsteps), forward distance vs commanded distance, mean speed, t_cross, base height (median), duty factor,
  stride_hz (= touch-downs per foot per second, i.e. stride frequency; footstep-level gait metrics such as stride
  length, swing duration / apex and body-terrain contacts are in scripts/t1s_gaitstats.py), diagonal-pair synchrony (FL~RR, FR~RL contact agreement vs lateral/same-side pairs; a trot
  has high diagonal and low lateral agreement), foot slip (median horizontal foot speed during stance).

  python scripts/t1_gait.py --tiles tiles.npz --traj traj.npz --cell stairs_up_10 --pick first --out gifs/x_gait
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from nmc.locomotion.terrain_mujoco import I2M, build_model, load_tiles  # noqa: E402
from t1_render import progress, select  # noqa: E402

FEET = ("FL", "FR", "RL", "RR")
CMD_VX = 0.6
FOOT_R = 0.022


def ground(tile, x, y):
    h = tile["h"]
    i = np.clip(np.round((x - tile["x0"]) / tile["res"]).astype(int), 0, h.shape[1] - 1)
    j = np.clip(np.round((y - tile["y0"]) / tile["res"]).astype(int), 0, h.shape[0] - 1)
    return h[j, i]


def analyse(traj, i, tile):
    m = build_model(tile["h"], tile["x0"], tile["y0"], tile["res"], physics=False)
    d = mujoco.MjData(m)
    gid = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f) for f in FEET]
    on = traj["ep_on"][i]
    T = int(on.sum())
    dt = float(traj["dt"])
    tc0 = float(traj["t_cross"][i])
    if tc0 > 0:  # recordings run on after crossing (off the exported tile): analyse up to t_cross + 1 s
        T = min(T, int((tc0 + 1.0) / dt))
    fp = np.zeros((T, 4, 3))
    base_h = np.zeros(T)
    for t in range(T):
        d.qpos[0:3] = traj["pos"][i, t]
        d.qpos[3:7] = traj["quat"][i, t]
        d.qpos[7:19] = traj["q"][i, t][I2M]
        mujoco.mj_kinematics(m, d)
        fp[t] = d.geom_xpos[gid]
        base_h[t] = traj["pos"][i, t, 2] - ground(tile, traj["pos"][i, t, 0], traj["pos"][i, t, 1])
    clear = fp[:, :, 2] - FOOT_R - ground(tile, fp[:, :, 0], fp[:, :, 1])
    contact = clear < 0.02
    prog = traj["pos"][i, :T, 0] - traj["origin"][i, 0]
    tc = float(traj["t_cross"][i])
    t_end = T * dt
    S = slice(min(50, T // 4), T)  # skip the first second (spawn drop / settling)
    agree = lambda a, b: float((contact[S, a] == contact[S, b]).mean())
    duty = contact[S].mean(0)
    # stride frequency from touch-down events
    td = (contact[1:] & ~contact[:-1])[S.start:]
    dur = max((T - S.start) * dt, 1e-6)
    freq = td.sum(0) / dur
    vel = np.zeros_like(fp)
    vel[1:] = (fp[1:] - fp[:-1]) / dt
    slip = np.linalg.norm(vel[:, :, :2], axis=-1)[S][contact[S]]
    met = dict(
        n_ticks_50hz=T, t_end=round(t_end, 2), t_cross=round(tc, 2), success=bool(traj["success"][i]),
        fall=bool(traj["fall"][i]), forward_m=round(float(prog.max()), 3),
        commanded_m=round(CMD_VX * (tc if tc > 0 else t_end), 3),
        mean_speed=round(float(min(prog.max(), 3.25) / (tc if tc > 0 else t_end)), 3),
        base_h_median=round(float(np.median(base_h[S])), 3), base_h_p10=round(float(np.percentile(base_h[S], 10)), 3),
        duty=[round(float(x), 2) for x in duty], stride_hz=[round(float(x), 2) for x in freq],
        diag_agree=round((agree(0, 3) + agree(1, 2)) / 2, 2), lateral_agree=round((agree(0, 1) + agree(2, 3)) / 2, 2),
        same_side_agree=round((agree(0, 2) + agree(1, 3)) / 2, 2),
        stance_slip_ms=round(float(np.median(slip)) if slip.size else float("nan"), 3),
        min_clear_swing_cm=round(float(np.percentile(clear[S].max(0), 50) * 100), 1),
    )
    return met, contact, clear, base_h, prog, dt


def plot(out, title, contact, clear, base_h, prog, dt, met):
    T = len(base_h)
    t = np.arange(T) * dt
    fig, ax = plt.subplots(3, 1, figsize=(10, 6.4), sharex=True, gridspec_kw={"height_ratios": [1.0, 1.3, 1.3]})
    ax[0].imshow(contact.T, aspect="auto", cmap="Greys", interpolation="nearest", extent=[0, T * dt, 3.5, -0.5])
    ax[0].set_yticks(range(4), FEET)
    ax[0].set_title(f"{title}\ncontact strip (black = stance)  diag agree {met['diag_agree']}  lateral {met['lateral_agree']}  "
                    f"duty {met['duty']}", fontsize=9)
    for k, f in enumerate(FEET):
        ax[1].plot(t, clear[:, k] * 100, lw=0.8, label=f)
    ax[1].set_ylabel("foot clearance (cm)")
    ax[1].legend(ncol=4, fontsize=7, loc="upper right")
    ax[2].plot(t, base_h, color="k", lw=1, label="base height above ground (m)")
    ax[2].axhspan(0.30, 0.34, color="g", alpha=0.12, label="normal 0.30-0.34 m")
    a2 = ax[2].twinx()
    a2.plot(t, prog, color="tab:blue", lw=1, label="forward progress (m)")
    a2.plot(t, np.clip(CMD_VX * t, None, max(prog.max(), 3.5)), color="tab:blue", ls=":", lw=1, label="commanded 0.6 m/s")
    a2.axhline(3.25, color="tab:red", lw=0.6, ls="--")
    a2.set_ylabel("progress (m)", color="tab:blue")
    ax[2].set_ylabel("base height (m)")
    ax[2].set_xlabel("time (s)")
    ax[2].legend(loc="upper left", fontsize=7)
    a2.legend(loc="lower right", fontsize=7)
    ax[2].set_title(f"forward {met['forward_m']} m vs commanded {met['commanded_m']} m; t_cross {met['t_cross']} s; "
                    f"base h median {met['base_h_median']} m; stance slip {met['stance_slip_ms']} m/s", fontsize=9)
    fig.tight_layout()
    fig.savefig(out + ".png", dpi=110)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tiles", required=True)
    ap.add_argument("--traj", required=True)
    ap.add_argument("--cell", required=True)
    ap.add_argument("--pick", default="first", choices=["first", "minprog"])
    ap.add_argument("--label", default="")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    traj = np.load(a.traj)
    tile = load_tiles(a.tiles)[a.cell]
    i = select(traj, a.cell, 0, a.pick)
    met, contact, clear, base_h, prog, dt = analyse(traj, i, tile)
    met.update(cell=a.cell, pick=a.pick, env=int(traj["envs"][i]), traj=os.path.basename(a.traj))
    plot(a.out, f"{a.label} | {a.cell} | {a.pick} (env {met['env']})", contact, clear, base_h, prog, dt, met)
    json.dump(met, open(a.out + ".json", "w"), indent=1)
    print(json.dumps(met))


if __name__ == "__main__":
    main()
