"""R3 S3 GIF: one held-out episode with a moving obstacle (data/t2_s3/heldout.npz, never an
evaluation seed), real Go2NavEnv scans. Per decision:
  left    top-down scene: robot, static discs (grey), moving discs (red), 32 rays coloured by
          the ego-motion-cancelled events (red = ON / approaching, blue = OFF)
  middle  per ray: the dense ON-OFF Delta channels (MLP features, gain 25, lag 4; grey bars),
          raw sigma-delta events (orange) and ego-motion-cancelled events (red)
  right   the 8 LGMD looming sectors (spikes; membrane as outline)
Writes archive/T2_student_v2/s3_events/s3_events.gif (<= 300 KB).

Usage: python scripts/s3_events_gif.py [--ep <held-out episode index>] [--k0 <first decision>]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from nmc.encoding.lidar_events import LidarEventEncoder, ANG, SECTORS  # noqa: E402
from nmc.envs.faults import motion_channels  # noqa: E402

OUT = ROOT / "archive" / "T2_student_v2" / "s3_events"
SD = "sd:theta=0.01"
EGO = "ego_lgmd:theta=0.005,edge_mode=interval,edge=0.05,theta_l=0.5"


def static_discs(seed):
    from nmc.envs.go2_nav_env import Go2NavEnv, Go2NavConfig
    env = Go2NavEnv(Go2NavConfig(shift_time_s=1e9))
    env.reset(seed=int(seed))
    _, _, goal, obst = env.privileged_state()
    env.close()
    return [o for o in obst if o[3] == 0.0 and o[4] == 0.0], goal


def pick(D, n_frames):
    """episode / window with the most decisions where a mover within 3 m is hit by a ray."""
    best = (-1, 0, 0)
    for j in range(len(D["seeds"])):
        idx = np.where(D["ep"] == j)[0]
        near_mv = ((D["kind"][idx] == 3) & (D["range"][idx] < 3.0)).any(1).astype(int)
        if len(idx) < n_frames + 5:
            continue
        c = np.convolve(near_mv, np.ones(n_frames, int), "valid")
        k = int(np.argmax(c))
        if c[k] > best[0] and D["fault"][j][0] < 0:          # fault-free episode
            best = (int(c[k]), j, k)
    return best[1], best[2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ep", type=int, default=-1)
    ap.add_argument("--k0", type=int, default=-1)
    ap.add_argument("--frames", type=int, default=24)
    ap.add_argument("--stride", type=int, default=4)
    args = ap.parse_args()
    D = np.load(ROOT / "data" / "t2_s3" / "heldout.npz", allow_pickle=True)
    nwin = args.frames * args.stride
    j, k0 = pick(D, nwin) if args.ep < 0 else (args.ep, max(0, args.k0))
    idx = np.where(D["ep"] == j)[0]
    obs, pose, mv, kind = D["obs"][idx], D["pose"][idx], D["movers"][idx], D["kind"][idx]
    statics, goal = static_discs(D["seeds"][j])
    sd, eg = LidarEventEncoder(SD), LidarEventEncoder(EGO)
    rows = []
    for k in range(len(idx)):
        sd.step(obs[k]); eg.step(obs[k])
        m = motion_channels(obs[max(0, k - 7):k + 1, :32])
        rows.append((m[:32] - m[32:], sd.last_events[:32] - sd.last_events[32:],
                     eg.last_events[:32] - eg.last_events[32:], eg.last_lgmd.copy(), eg.u.copy()))
    frames = list(range(k0, min(len(idx), k0 + nwin), args.stride))
    # events accumulated over the stride so no event is skipped by frame subsampling
    acc = []
    for f in frames:
        sl = range(max(0, f - args.stride + 1), f + 1)
        acc.append((rows[f][0], sum(rows[i][1] for i in sl), sum(rows[i][2] for i in sl),
                    sum(rows[i][3] for i in sl), rows[f][4]))
    tot = {"sd": sum(np.abs(rows[i][1]).sum() for i in range(k0, frames[-1] + 1)),
           "ego": sum(np.abs(rows[i][2]).sum() for i in range(k0, frames[-1] + 1)),
           "delta": sum((np.abs(rows[i][0]) > 0).sum() for i in range(k0, frames[-1] + 1))}
    n_dec = frames[-1] + 1 - k0
    fig, (a0, a1, a2) = plt.subplots(1, 3, figsize=(10.5, 3.5), dpi=64,
                                     gridspec_kw={"width_ratios": [1.1, 1.5, 0.8]})
    lab = ["B", "BR", "R", "FR", "F", "FL", "L", "BL"]

    def draw(i):
        f = frames[i]
        x, y, yaw = pose[f]
        dl, sde, ege, lg, u = acc[i]
        for a in (a0, a1, a2):
            a.clear()
        for cx, cy, r, *_ in statics:
            a0.add_patch(plt.Circle((cx, cy), r, color="#9a9a9a"))
        for m in mv[f]:
            if m[2] > 0:
                a0.add_patch(plt.Circle((m[0], m[1]), m[2], color="#C44E52"))
                a0.arrow(m[0], m[1], m[3] * 2, m[4] * 2, head_width=0.15, color="#C44E52")
        a0.plot(*goal, marker="*", ms=11, color="#55A868")
        rng = (1 - obs[f, :32]) * 0 + obs[f, :32] * 8.0
        for r_ in range(32):
            a = yaw + ANG[r_]
            col = "#C44E52" if ege[r_] > 0 else ("#4C72B0" if ege[r_] < 0 else "#d5dce8")
            lw = 1.6 if ege[r_] != 0 else 0.6
            a0.plot([x, x + np.cos(a) * min(rng[r_], 4)], [y, y + np.sin(a) * min(rng[r_], 4)],
                    color=col, lw=lw)
        a0.plot(x, y, marker=(3, 0, np.degrees(yaw) - 90), ms=10, color="#4C72B0")
        a0.set_xlim(x - 4, x + 4); a0.set_ylim(y - 4, y + 4); a0.set_aspect("equal")
        a0.set_xticks([]); a0.set_yticks([])
        a0.set_title(f"held-out seed {D['seeds'][j]}, t = {f * 0.04:.2f} s", fontsize=8)
        xr = np.arange(32)
        a1.bar(xr - 0.3, dl * 3, width=0.3, color="#b0b0b0", label=f"dense Δ ×3 ({tot['delta'] / n_dec:.0f} nonzero/dec)")
        a1.bar(xr, sde, width=0.3, color="#DD8452", label=f"raw σΔ events ({tot['sd'] / n_dec:.1f}/dec)")
        a1.bar(xr + 0.3, ege, width=0.3, color="#C44E52", label=f"ego-cancelled ({tot['ego'] / n_dec:.1f}/dec)")
        a1.axhline(0, color="k", lw=0.5)
        a1.set_ylim(-4, 4); a1.set_xlim(-1, 32)
        a1.set_xticks([0, 8, 16, 24]); a1.set_xticklabels(["behind", "right", "ahead", "left"], fontsize=7)
        a1.set_ylabel("ON (+, approaching) / OFF (−)", fontsize=7)
        a1.legend(fontsize=6.5, loc="upper left", ncol=1, frameon=False)
        a1.set_title(f"per-ray input, {args.stride} decisions/frame", fontsize=8)
        a2.bar(np.arange(8), u, color="none", edgecolor="#55A868")
        a2.bar(np.arange(8), lg, color="#55A868")
        a2.set_ylim(0, 3.2); a2.set_xticks(range(8)); a2.set_xticklabels(lab, fontsize=7)
        a2.set_title("LGMD sectors (spikes; outline = membrane)", fontsize=8)
        fig.suptitle("S3 event LiDAR: raw change vs ego-motion-cancelled events vs LGMD looming", fontsize=9)
        fig.tight_layout()

    from PIL import Image
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / "s3_events.gif"
    ims = []
    for i in range(len(frames)):
        draw(i)
        fig.canvas.draw()
        im = Image.frombuffer("RGBA", fig.canvas.get_width_height(), fig.canvas.buffer_rgba()).convert("RGB")
        ims.append(im.quantize(colors=16, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE))
    ims[0].save(p, save_all=True, append_images=ims[1:], duration=170, loop=0, optimize=True)
    print(f"wrote {p} ({p.stat().st_size / 1024:.0f} KB), episode {j} seed {D['seeds'][j]} decisions {k0}-{frames[-1]}")


if __name__ == "__main__":
    main()
