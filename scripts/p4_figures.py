"""P4 figures (archive/P4_dr_ceiling).

  python scripts/p4_figures.py summary
      -> fig_p4_success.png (success per arm and experiment, bootstrap 95% CI) and
         fig_p4_delta.png (Δ vs Frozen and vs DR-frozen), from analysis/summary_all.json
  python scripts/p4_figures.py curves
      -> fig_p4_curves.png (success per adaptation episode, 5-episode rolling mean, all arms)
  python scripts/p4_figures.py replay <exp> <net> <seed> <ep> <arm,arm,...> [<out name>]
      -> <out name>.gif: the same unit re-driven by every arm through episodes 0..ep (plastic
         state carried as in the runner), the episode `ep` replayed side by side. Each replay is
         checked against the arm's CSV rows (reached, steps). Arms: Frozen SNNv2, ThreshAdapt
         SNNv2, Frozen SNNv2@DR, Frozen SNNv2@ceil, ThreshAdapt SNNv2@DR.
  python scripts/p4_figures.py stills <exp> <net> <seed> <ep> <arm> <out.png>
      -> a 6-frame strip of one episode (for watching a new net's behaviour quickly)
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import torch  # noqa: F401,E402
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

P4 = ROOT / "archive" / "P4_dr_ceiling"
FROZEN, TA, DR, CEIL, TADR = ("Frozen SNNv2", "ThreshAdapt SNNv2", "Frozen SNNv2@DR",
                              "Frozen SNNv2@ceil", "ThreshAdapt SNNv2@DR")
ARMS = [FROZEN, TA, DR, CEIL, TADR]
LABEL = {FROZEN: "Frozen", TA: "ThreshAdapt", DR: "DR-frozen", CEIL: "ceiling (offline retrain)",
         TADR: "ThreshAdapt on DR (expl.)"}
COL = {FROZEN: "#4C72B0", TA: "#937860", DR: "#55A868", CEIL: "#C44E52", TADR: "#8172B3"}
EXPS = ["e1", "steer_bias", "cmd_latency", "lidar_yaw", "none"]
TITLE = {"e1": "E1 repeated trap", "steer_bias": "E2 steer bias 0.7 rad/s", "cmd_latency": "E2 cmd latency 1 s",
         "lidar_yaw": "E3 LiDAR yaw 30°", "none": "no shift"}


def summary():
    S = json.loads((P4 / "analysis" / "summary_all.json").read_text())
    exps = [e for e in EXPS if e in S]
    fig, ax = plt.subplots(figsize=(9, 3.6))
    w = 0.16
    for j, a in enumerate(ARMS):
        xs, ys, lo, hi = [], [], [], []
        for i, e in enumerate(exps):
            s = S[e]["success"].get(a)
            if s is None:
                continue
            xs.append(i + (j - 2) * w); ys.append(s[0] * 100)
            lo.append((s[0] - s[1][0]) * 100); hi.append((s[1][1] - s[0]) * 100)
        if xs:
            ax.bar(xs, ys, w, color=COL[a], label=LABEL[a], yerr=[lo, hi], capsize=2, error_kw={"lw": 0.8})
    ax.set_xticks(range(len(exps))); ax.set_xticklabels([f"{TITLE[e]}\n({S[e]['n_units']} units)" for e in exps], fontsize=8)
    ax.set_ylabel("success (%)"); ax.set_ylim(0, 100); ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=7, ncol=5, loc="upper center", bbox_to_anchor=(0.5, 1.13), frameon=False)
    fig.tight_layout(); fig.savefig(P4 / "fig_p4_success.png", dpi=140); plt.close(fig)
    # deltas
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.2))   # NOT sharey: the panels have different rows
    for k, (key, ttl) in enumerate([("vs_frozen", "Δ vs Frozen (pts)"), ("vs_dr", "Δ vs DR-frozen (pts)")]):
        ax = axs[k]
        rows = []
        for e in exps:
            for r in (S[e].get(key) or []) + (S[e].get("tadr_vs_dr") or [] if key == "vs_dr" else []):
                rows.append((e, r))
        for i, (e, r) in enumerate(rows):
            d, ci = r["delta"] * 100, [c * 100 for c in r["delta_ci"]]
            ax.errorbar(d, i, xerr=[[d - ci[0]], [ci[1] - d]], fmt="o", color=COL[r["arm"]], ms=4, capsize=2)
        ax.set_yticks(range(len(rows)))
        ax.set_yticklabels([f"{TITLE[e]}: {LABEL[r['arm']]}" for e, r in rows], fontsize=7)
        ax.axvline(0, color="k", lw=0.8); ax.axvspan(-5, 5, color="0.9", zorder=0)
        ax.set_title(ttl, fontsize=9); ax.invert_yaxis(); ax.grid(axis="x", alpha=0.3)
    fig.tight_layout(); fig.savefig(P4 / "fig_p4_delta.png", dpi=140); plt.close(fig)


def curves():
    exps = [e for e in EXPS if (P4 / "analysis" / e / f"episodes_{e}_merged.csv").exists()]
    fig, axs = plt.subplots(1, len(exps), figsize=(3.2 * len(exps), 3), sharey=True, squeeze=False)
    for ax, e in zip(axs[0], exps):
        df = pd.read_csv(P4 / "analysis" / e / f"episodes_{e}_merged.csv")
        for a in ARMS:
            d = df[df.controller == a]
            if not len(d):
                continue
            c = d.groupby("ep").reached.mean().rolling(5, min_periods=1, center=True).mean() * 100
            ax.plot(c.index + 1, c.values, color=COL[a], label=LABEL[a], lw=1.5)
        ax.set_title(TITLE[e], fontsize=9); ax.set_xlabel("episode in unit"); ax.grid(alpha=0.3)
    axs[0][0].set_ylabel("success (%), 5-ep rolling"); axs[0][0].legend(fontsize=6)
    fig.tight_layout(); fig.savefig(P4 / "fig_p4_curves.png", dpi=140); plt.close(fig)


def arm_setup(arm, net):
    from nmc.controllers.snn_v2 import snn_v2_path
    ch = json.loads((ROOT / "archive/P3_adaptation/eta_choice.json").read_text())
    params = dict(ch["chosen_params"]["ThreshAdapt"]) if arm.startswith("ThreshAdapt") else {}
    if arm.endswith("@DR"):
        ck = ROOT / f"assets/snn_v2_dr/snn_v2_dr_seed{net}.pt"
    elif arm.endswith("@ceil"):
        ck = None
    else:
        ck = snn_v2_path(net)
    return params, ck


def spec_of(exp):
    from p2_shifts import R4_CHOSEN
    return ("trap", None) if exp == "e1" else (("none", 0.0) if exp == "none" else (exp, R4_CHOSEN[exp]))


def record(exp, arm, net, seed, upto, keep):
    from p2_shifts import make_env_cfg, make_env
    from nmc.controllers.snn_v2 import build_controller
    df = csv_of(exp)
    d = df[(df.net == net) & (df.seed == seed) & (df.controller == arm)].sort_values("ep")
    shift, sev = spec_of(exp)
    if shift == "trap":
        sev = int(d.severity.iloc[0])
    cfg = make_env_cfg(shift, sev, 3.0)
    env = make_env(shift, cfg)
    params, ck = arm_setup(arm, net)
    if ck is None:
        ck = ROOT / f"assets/snn_v2_ceil/ceil_{'trap' if exp == 'e1' else exp}_seed{net}.pt"
    ctrl = build_controller(arm.split("@")[0], ck, seed=seed, **params)
    out, frames, scene = [], None, None
    for ep in range(upto + 1):
        obs, _ = env.reset(seed=seed * 100 + ep)
        ctrl.reset_episode()
        rec = ep == keep
        fr = []
        stat = [env.data.mocap_pos[env._mocap[n]][:2].copy() for n in env._active_s]
        steps = 0
        while True:
            if rec:
                pos, yaw = env._robot_pose()
                fr.append(dict(t=env.t, pos=pos.copy(), yaw=yaw, lidar=obs[:32].copy(), true=None,
                               dyn=[env.data.mocap_pos[env._mocap[x["name"]]][:2].copy() for x in env._active_d],
                               shifted=bool(env._shifted and shift != "trap")))
            a = ctrl.act(obs)
            nobs, r, term, trunc, info = env.step(a)
            ctrl.observe(r, nobs, term or trunc)
            obs = nobs
            steps += 1
            if term or trunc:
                break
        out.append((int(info["reached"]), steps))
        if rec:
            pos, yaw = env._robot_pose()
            fr.append(dict(t=env.t, pos=pos.copy(), yaw=yaw, lidar=obs[:32].copy(), true=None, dyn=[], shifted=fr[-1]["shifted"]))
            frames, scene = fr, dict(static=stat, walls=env._wall_xy.copy(), wall_r=env._wall_r, goal=env.goal.copy(),
                                     info=info, onset=3.0)
    env.close()
    ref = [(int(a), int(b)) for a, b in zip(d.reached, d.steps)][:upto + 1]
    print(f"{arm} net{net} seed{seed}: replay == CSV rows 0..{upto}: {ref == out}; ep{keep}: {out[keep]}")
    return frames, scene, ref == out, out[keep]


def csv_of(exp):
    import p4_analysis
    parts = [f for f in (P4 / "ref_pc2" / exp / f"episodes_{exp}.csv", P4 / "new" / f"p4_{exp}" / f"episodes_p4_{exp}.csv")
             if f.exists()]
    return pd.concat([pd.read_csv(f) for f in parts], ignore_index=True)


def replay(exp, net, seed, ep, arms, name):
    from r4_shift_gifs import save_gif
    panels = []
    for a in arms:
        fr, sc, ok, o = record(exp, a, net, seed, ep, ep)
        panels.append((fr, sc, f"{LABEL[a]}{'' if ok else ' (REPLAY MISMATCH)'}", False))
    p = P4 / f"{name}.gif"
    save_gif(panels, p, ncols=min(len(arms), 4 if len(arms) == 4 else 3) if len(arms) != 4 else 2, step=10, size=2.6, fps=8,
             max_kb=380, suptitle=f"{TITLE[exp]}, net {net}, unit seed {seed}, episode {ep + 1}")


def stills(exp, net, seed, ep, arm, out):
    from r4_shift_gifs import draw_panel
    fr, sc, ok, o = record(exp, arm, net, seed, ep, ep)
    ks = np.linspace(0, len(fr) - 1, 6).astype(int)
    fig, axs = plt.subplots(1, 6, figsize=(15, 2.8))
    for ax, k in zip(axs, ks):
        draw_panel(ax, fr, sc, k, f"{LABEL[arm]} {exp}")
    fig.tight_layout(); fig.savefig(out, dpi=80); plt.close(fig)
    print("saved", out, "outcome", o, "matches CSV", ok)


if __name__ == "__main__":
    c = sys.argv[1]
    if c == "summary":
        summary()
    elif c == "curves":
        curves()
    elif c == "replay":
        replay(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), sys.argv[6].split(","),
               sys.argv[7] if len(sys.argv) > 7 else f"gif_{sys.argv[2]}_{sys.argv[4]}_net{sys.argv[3]}_ep{int(sys.argv[5]) + 1}")
    elif c == "stills":
        stills(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), sys.argv[6], sys.argv[7])
