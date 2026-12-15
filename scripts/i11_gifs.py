"""I11: top-down GIF + strip of a test episode with a mover crossing: LiDAR rays, true 1 s world-forecast range vs the
SNN (seed 0) and the per-ray Kalman forecast (+ persistence as the faint reference).

Clip selection is mechanical (never by forecast quality): in test-split order (none condition first, then crowd),
the first decision t0 >= 40 at which a mover is 1.0-3.0 m from the robot, inside the front half (|bearing| < 90 deg),
and its velocity component across the line of sight is >= 0.2 m/s. Window t0 - 30 .. t0 + 45, every 2nd decision.

  PYTHONPATH=src python scripts/i11_gifs.py [--n 2]
Output: archive/I11_spiking_range_forecaster/gifs/i11_crossing_<k>.gif + _strip.png + clips.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import imageio.v2 as imageio  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from nmc.forecast.data import DATA, load_episodes  # noqa: E402
from nmc.forecast.range_forecast import ANG, DT, HORIZONS  # noqa: E402

ARCH = ROOT / "archive" / "I11_spiking_range_forecaster"
HI = 1                       # 1 s horizon
H = HORIZONS[HI]
COL = {"true": "#111111", "snn": "#1a9850", "kalman": "#d73027", "persistence": "#9e9e9e"}


def find_clips(eps, n, conds=("none", "crowd")):
    clips = []
    for c in conds:
        for k, d in enumerate(eps):
            if d["cond"] != c:
                continue
            P, MV = d["pose"], d["movers"]
            for t in range(40, len(P) - 45):
                hit = False
                for j in range(MV.shape[1]):
                    if np.isnan(MV[t, j, 0]) or np.isnan(MV[t + 1, j, 0]):
                        continue
                    rel = MV[t, j] - P[t, :2]
                    dist = np.linalg.norm(rel)
                    bear = np.arctan2(rel[1], rel[0]) - P[t, 2]
                    bear = (bear + np.pi) % (2 * np.pi) - np.pi
                    vel = (MV[t + 1, j] - MV[t, j]) / DT
                    lat = abs(vel[0] * (-rel[1]) + vel[1] * rel[0]) / max(dist, 1e-6)
                    if 1.0 <= dist <= 3.0 and abs(bear) < np.pi / 2 and lat >= 0.2:
                        hit = True
                        break
                if hit:
                    clips.append((k, t))
                    break
            if len([x for x in clips if eps[x[0]]["cond"] == c]) >= n:
                break
    return clips


def draw(ax, d, t, preds, title):
    P, MV, ST = d["pose"], d["movers"], d["statics"]
    x, y, yaw = P[t]
    ax.clear()
    ax.set_xlim(x - 4, x + 4); ax.set_ylim(y - 4, y + 4); ax.set_aspect("equal")
    ax.add_patch(plt.Rectangle((-4.9, -4.9), 9.8, 9.8, fill=False, lw=2, color="#555"))
    for sx, sy in ST:
        ax.add_patch(plt.Circle((sx, sy), 0.4, color="#4a6fb5", alpha=0.8))
    for j in range(MV.shape[1]):
        if not np.isnan(MV[t, j, 0]):
            ax.add_patch(plt.Circle(MV[t, j], 0.4, color="#f28e2b", alpha=0.9))
        if t + H < len(MV) and not np.isnan(MV[t + H, j, 0]):
            ax.add_patch(plt.Circle(MV[t + H, j], 0.4, fill=False, ls="--", lw=1.2, color="#f28e2b"))
    a = yaw + ANG
    u = np.stack([np.cos(a), np.sin(a)], 1)
    R = d["R"][t]
    for i in range(32):
        ax.plot([x, x + R[i] * u[i, 0]], [y, y + R[i] * u[i, 1]], color="#cccccc", lw=0.6, zorder=1)
    mv = d["mover"][t, HI]
    for name, p in preds.items():
        r = p[t, HI]
        ms = 5 if name != "persistence" else 3
        ax.scatter(x + r * u[:, 0], y + r * u[:, 1], s=ms * np.where(mv, 4, 1), color=COL[name], zorder=3,
                   label=name, marker="o" if name != "true" else "x")
    ax.add_patch(plt.Polygon([[x + 0.35 * np.cos(yaw), y + 0.35 * np.sin(yaw)],
                              [x + 0.25 * np.cos(yaw + 2.5), y + 0.25 * np.sin(yaw + 2.5)],
                              [x + 0.25 * np.cos(yaw - 2.5), y + 0.25 * np.sin(yaw - 2.5)]], color="k", zorder=4))
    ax.set_title(title, fontsize=8)
    ax.set_xticks([]); ax.set_yticks([])


def err_panel(ax, d, t, preds):
    ax.clear()
    idx = np.arange(32)
    deg = np.degrees(ANG)
    mv = d["mover"][t, HI]
    for i in np.where(mv)[0]:
        ax.axvspan(deg[i] - 5.6, deg[i] + 5.6, color="#f28e2b", alpha=0.15, lw=0)
    for name, p in preds.items():
        ax.plot(deg, p[t, HI], color=COL[name], lw=1.6 if name in ("true", "snn", "kalman") else 0.8,
                ls="-" if name != "true" else "--", label=name)
    ax.set_xlim(-180, 180); ax.set_ylim(0, 8.2)
    ax.set_xlabel("ray bearing (deg, 0 = ahead, + = left)", fontsize=7)
    ax.set_ylabel("1 s world-forecast range (m)", fontsize=7)
    ax.tick_params(labelsize=6)
    ax.legend(fontsize=6, loc="lower right")
    del idx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1)
    a = ap.parse_args()
    eps = load_episodes("test", keep_movers=True)
    off = np.cumsum([0] + [len(d["R"]) for d in eps])
    pd = DATA / "preds_test"
    allp = {"persistence": np.load(pd / "persistence.npy", mmap_mode="r"),
            "kalman": np.load(pd / "kalman.npy", mmap_mode="r"), "snn": np.load(pd / "snn_s0.npy", mmap_mode="r")}
    clips = find_clips(eps, a.n)
    out_dir = ARCH / "gifs"
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = []
    for ci, (k, t0) in enumerate(clips):
        d = eps[k]
        sl = slice(off[k], off[k + 1])
        preds = {"true": d["Y"], **{n: np.asarray(p[sl]) for n, p in allp.items()}}
        ts = list(range(max(16, t0 - 30), min(len(d["R"]) - 1, t0 + 45), 2))
        frames = []
        fig, (ax, ax2) = plt.subplots(1, 2, figsize=(9, 4.4), dpi=90, gridspec_kw={"width_ratios": [1, 1.1]})
        err = {n: [] for n in ("snn", "kalman", "persistence")}
        for t in ts:
            m = d["mover"][t, HI] & d["valid"][t, HI]
            for n in err:
                if m.any():
                    err[n].append(float(np.sqrt(np.mean((preds[n][t, HI][m] - d["Y"][t, HI][m]) ** 2))))
            e_txt = "  ".join(f"{n} {err[n][-1]:.2f}" for n in err if m.any() and err[n])
            draw(ax, d, t, preds, f"{d['cond']} net{d['net']} env {d['env_seed']}  t={t * DT:.2f}s\n"
                                  f"x true / o SNN / o Kalman (1 s ahead); dashed = mover in 1 s\nmover-ray RMSE {e_txt}")
            err_panel(ax2, d, t, preds)
            fig.tight_layout()
            fig.canvas.draw()
            frames.append(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())
        plt.close(fig)
        g = out_dir / f"i11_crossing_{ci}_{d['cond']}.gif"
        imageio.mimsave(g, frames, duration=0.12, loop=0)
        pick = np.linspace(0, len(frames) - 1, 6).astype(int)
        strip = np.concatenate([frames[i] for i in pick[:3]], 1)
        strip2 = np.concatenate([frames[i] for i in pick[3:]], 1)
        imageio.imwrite(out_dir / f"i11_crossing_{ci}_{d['cond']}_strip.png", np.concatenate([strip, strip2], 0))
        meta.append({"gif": g.name, "cond": d["cond"], "net": d["net"], "env_seed": d["env_seed"], "t0": t0,
                     "window": [ts[0], ts[-1]],
                     "clip_mover_ray_rmse_mean": {n: float(np.mean(v)) if v else None for n, v in err.items()}})
        print(meta[-1], flush=True)
    (out_dir / "clips.json").write_text(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
