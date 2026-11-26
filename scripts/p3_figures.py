"""P3 figures.

  python scripts/p3_figures.py curves [exp,exp,...]
      -> archive/P3_adaptation/fig_learning_curves_p3.png + learning_curves_p3.gif (<= 300 KB):
         success per adaptation episode (5-episode rolling mean over units, bootstrap band in
         the PNG) for every main arm, one panel per experiment.
  python scripts/p3_figures.py trap <arm> <net> <seed> [<arm2> ...]
      -> archive/P3_adaptation/gif_e1_ep1_vs_ep30_<seed>_net<net>.gif: the same E1 unit
         (layout + env seeds seed*100 + ep), Frozen vs the plastic arm(s) at episode 1 and
         episode 30. The plastic controller is re-driven through all 30 episodes with its
         frozen eta_choice.json parameters (deterministic env + controller -> the CSV rows are
         reproduced; the script checks the outcomes against episodes_e1.csv).
"""
from __future__ import annotations

import io
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import torch  # noqa: F401,E402  (before matplotlib/PIL on Windows)
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image  # noqa: E402

OUT = ROOT / "archive" / "P3_adaptation"
FROZEN = "Frozen SNNv2"
COL = {"Frozen SNNv2": "#4C72B0", "e-prop SNNv2": "#55A868", "R-STDP SNNv2": "#DD8452",
       "ThreshAdapt SNNv2": "#937860", "e-prop shufTD SNNv2": "#8C8C8C",
       "e-prop epreset SNNv2": "#CCB974", "ThreshAdapt epreset SNNv2": "#C44E52", "ThreshAdapt shufneuron SNNv2": "#8172B3"}
TITLE = {"e1": "E1 repeated trap (60 units)", "steer_bias": "E2 steer bias 0.7 rad/s (120 units)",
         "cmd_latency": "E2 cmd latency 1 s (120 units)", "lidar_yaw": "E3 LiDAR yaw 30° (120 units)",
         "none": "no shift (60 units)"}
RNG = np.random.default_rng(0)


def curves_of(exp):
    df = pd.read_csv(OUT / f"episodes_{exp}.csv")
    df["unit"] = df.net.astype(str) + "_" + df.seed.astype(str)
    arms = [a for a in COL if a in df.controller.unique()]
    cnt = df.groupby(["unit", "controller"]).size().unstack()[arms]
    df = df[df.unit.isin(cnt[(cnt >= 30).all(axis=1)].index)]
    out = {}
    for a in arms:
        m = df[df.controller == a].pivot_table(index="unit", columns="ep", values="reached")
        roll = m.T.rolling(5, min_periods=1).mean().T
        boots = np.array([roll.values[RNG.integers(0, len(roll), len(roll))].mean(0) for _ in range(400)])
        out[a] = (roll.mean(0).values * 100, *np.percentile(boots, [2.5, 97.5], axis=0) * 100)
    return out, df.unit.nunique()


def curves(exps):
    data = {e: curves_of(e) for e in exps if (OUT / f"episodes_{e}.csv").exists()}
    n = len(data)
    fig, axs = plt.subplots(1, n, figsize=(3.6 * n, 3.2), squeeze=False)
    for ax, (e, (cv, nu)) in zip(axs[0], data.items()):
        for a, (mu, lo, hi) in cv.items():
            ax.plot(mu, color=COL[a], lw=2, label=a.replace(" SNNv2", ""))
            ax.fill_between(range(len(mu)), lo, hi, color=COL[a], alpha=0.15)
        ax.set_title(TITLE.get(e, e).replace("(60 units)", f"({nu} units)").replace("(120 units)", f"({nu} units)"), fontsize=9)
        ax.set_xlabel("adaptation episode")
        ax.set_ylim(0, 100)
    axs[0][0].set_ylabel("success, 5-ep rolling (%)")
    axs[0][0].legend(fontsize=7, loc="lower left")
    fig.tight_layout()
    fig.savefig(OUT / "fig_learning_curves_p3.png", dpi=140)
    plt.close(fig)
    # GIF: curves drawn episode by episode, small and palette-quantised
    for dpi, step in ((60, 2), (52, 3), (45, 3)):
        frames = []
        for k in list(range(1, 31, step)) + [30] * 6:
            fig, axs = plt.subplots(1, n, figsize=(2.9 * n, 2.5), squeeze=False)
            for ax, (e, (cv, nu)) in zip(axs[0], data.items()):
                for a, (mu, lo, hi) in cv.items():
                    ax.plot(range(k), mu[:k], color=COL[a], lw=2, label=a.replace(" SNNv2", ""))
                ax.set_xlim(0, 29); ax.set_ylim(0, 100)
                ax.set_title(TITLE.get(e, e).split(" (")[0], fontsize=8)
                ax.tick_params(labelsize=7)
            axs[0][0].set_ylabel("success %", fontsize=8)
            axs[0][0].legend(fontsize=6, loc="lower left")
            fig.tight_layout()
            buf = io.BytesIO(); fig.savefig(buf, format="png", dpi=dpi); buf.seek(0)
            frames.append(Image.open(buf).convert("RGB").quantize(colors=24, method=Image.Quantize.MEDIANCUT))
            plt.close(fig)
        p = OUT / "learning_curves_p3.gif"
        frames[0].save(p, save_all=True, append_images=frames[1:], duration=150, loop=0, optimize=True)
        kb = p.stat().st_size / 1024
        print(f"{p.name}: {len(frames)} frames, {kb:.0f} KB")
        if kb <= 300:
            break


# ------------------------------------------------------------------ E1 side-by-side replay
def record_unit(arm, params, net, seed, layout, keep=(0, 29), n_eps=30):
    from p2_shifts import make_env_cfg, make_env
    from nmc.controllers.snn_v2 import build_controller, snn_v2_path
    cfg = make_env_cfg("trap", layout, 3.0)
    env = make_env("trap", cfg)
    ctrl = build_controller(arm.split("@")[0], snn_v2_path(net), seed=seed, **params)
    rec, outcomes = {}, []
    for ep in range(n_eps):
        obs, _ = env.reset(seed=seed * 100 + ep)
        ctrl.reset_episode()
        frames = [] if ep in keep else None
        stat = [env.data.mocap_pos[env._mocap[n]][:2].copy() for n in env._active_s]
        steps = 0
        while True:
            if frames is not None:
                pos, yaw = env._robot_pose()
                frames.append(dict(t=env.t, pos=pos.copy(), yaw=yaw, lidar=obs[:32].copy(), true=None,
                                   dyn=[env.data.mocap_pos[env._mocap[d["name"]]][:2].copy() for d in env._active_d],
                                   shifted=False))
            a = ctrl.act(obs)
            nobs, r, term, trunc, info = env.step(a)
            ctrl.observe(r, nobs, term or trunc)
            obs = nobs
            steps += 1
            if term or trunc:
                break
        outcomes.append((int(info["reached"]), steps))
        if frames is not None:
            pos, yaw = env._robot_pose()
            frames.append(dict(t=env.t, pos=pos.copy(), yaw=yaw, lidar=obs[:32].copy(), true=None,
                               dyn=[env.data.mocap_pos[env._mocap[d["name"]]][:2].copy() for d in env._active_d],
                               shifted=False))
            rec[ep] = (frames, dict(static=stat, walls=env._wall_xy.copy(), wall_r=env._wall_r,
                                    goal=env.goal.copy(), info=info, onset=1e9))
    env.close()
    return rec, outcomes


def trap_gif(arms, net, seed):
    from r4_shift_gifs import save_gif
    ch = json.loads((OUT / "eta_choice.json").read_text())
    params = {FROZEN: {}, **{f"{r} SNNv2": p for r, p in ch["chosen_params"].items()},
              "e-prop epreset SNNv2": ch["chosen_params"]["e-prop"],
              "ThreshAdapt epreset SNNv2": ch["chosen_params"]["ThreshAdapt"]}
    df = pd.read_csv(OUT / "episodes_e1.csv")
    d = df[(df.net == net) & (df.seed == seed)]
    layout = int(d.severity.iloc[0])
    panels = []
    for arm in [FROZEN] + arms:
        rec, outc = record_unit(arm, params[arm], net, seed, layout)
        ref = d[d.controller == arm].sort_values("ep")
        same = [(int(a), int(b)) for a, b in zip(ref.reached, ref.steps)] == outc
        print(f"{arm}: replay matches episodes_e1.csv: {same}; success {np.mean([o[0] for o in outc]):.2f}")
        for ep in (0, 29):
            fr, sc = rec[ep]
            panels.append((fr, sc, f"{arm.replace(' SNNv2', '')}, episode {ep + 1}", False))
    # order: rows = arms, cols = ep1 / ep30
    p = OUT / f"gif_e1_ep1_vs_ep30_{seed}_net{net}.gif"
    save_gif(panels, p, ncols=2, step=12, size=2.6, fps=8,
             suptitle=f"E1 layout {layout}, net {net}: episode 1 vs episode 30 (same unit)")


if __name__ == "__main__":
    if sys.argv[1] == "curves":
        exps = sys.argv[2].split(",") if len(sys.argv) > 2 else ["e1", "steer_bias", "cmd_latency", "lidar_yaw"]
        curves(exps)
    elif sys.argv[1] == "trap":
        trap_gif(sys.argv[2].split(","), int(sys.argv[3]), int(sys.argv[4]))
