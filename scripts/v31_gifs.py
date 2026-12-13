"""V3.1 replay figures + GIFs (rules pre-registered in preregistration.json -> "gifs").

  python scripts/v31_gifs.py   -> archive/V3_1_gated_closed_loop/gifs/*.gif, *_strip.png, replay_check.json,
                                  figures/fig_psi_traces.png
Every panel re-drives episodes 0..ep of its unit (controller state carried exactly as in the runner) and must
reproduce (reached, collision, steps) of each of them; replay_check.json records the comparison.
  GIF 1  yaw_p60, OL-SNN / CL-SNN (V3) / CL-SNN-G: first eval episode in the order (net 0..2, seed, ep) whose 3
         outcomes are not all identical. SELECTED (divergent), not typical.
  GIF 2  OL-SNN / CL-SNN (V3) / CL-SNN-G on the first eval episode in the order (none, steer_pos, steer_neg; net; seed;
         ep) where V3 CL-SNN's max |applied yaw| > 10 deg and CL-SNN-G's < 5 deg (SELECTED by rule). If none exists:
         the same rule on CL-Heur / CL-Heur-G.
  psi traces: net 0, seed 66100, ep 0 (not selected) on none, steer_pos, yaw_p60, yaw_flip_45 for CL-Heur,
         CL-Heur-G, CL-SNN, CL-SNN-G (+ OL arms dotted).
"""
from __future__ import annotations

import gc
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
import torch  # noqa: E402,F401
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import v31_runner as V  # noqa: E402
import v3_runner as R  # noqa: E402

GD = V.OUT / "gifs"
FD = V.OUT / "figures"
LABEL = {"ReS-RMA-v2": "OL-SNN", "Heuristic-Paths": "OL-Heur", "CL-Heur": "CL-Heur (V3)", "CL-SNN": "CL-SNN (V3)",
         "CL-Heur-G": "CL-Heur-G", "CL-SNN-G": "CL-SNN-G"}
COL = {"ReS-RMA-v2": "#257de0", "Heuristic-Paths": "#f2a600", "CL-Heur": "#f47230", "CL-SNN": "#6a4ce2",
       "CL-Heur-G": "#b8420f", "CL-SNN-G": "#2a1a7a"}
KEY = ["arm", "cond", "net", "seed", "ep"]


def rows():
    d = pd.concat([pd.read_csv(V.RES / n, keep_default_na=False) for n in ("eval_d42.csv", "eval_oor.csv")])
    return d.drop_duplicates(KEY)


def record(arm, cond, net, seed, upto, c, frames_on=True):
    V.patch()
    env = V.build_env(cond)
    ctrl = V.build_ctrl(arm, net, seed, env, cond, choice=c)
    outc, rec = [], None
    for ep in range(upto + 1):
        obs, _ = env.reset(seed=100 * seed + ep)
        ctrl.reset_episode()
        keep = ep == upto
        frames, trace = [], []
        stat = [env.data.mocap_pos[env._mocap[n]][:2].copy() for n in env._active_s] if keep else None
        steps, coll = 0, False
        while True:
            if keep and frames_on:
                pos, yaw = env._robot_pose()
                frames.append(dict(t=env.t, pos=pos.copy(), yaw=yaw, lidar=obs[:32].copy(), true=None,
                                   dyn=[env.data.mocap_pos[env._mocap[q["name"]]][:2].copy() for q in env._active_d],
                                   shifted=bool(env._shifted)))
            a = ctrl.act(obs)
            if keep:
                trace.append({"t": env.t, "phi": R.applied_yaw(ctrl), "true": float(V.oracle_e(cond, env)[2]) * 30.0,
                              "psi_hat": float(getattr(ctrl, "psi_hat", np.nan)),
                              "res": float(getattr(ctrl, "psi_res", np.nan)),
                              "active": bool(getattr(ctrl, "cl_active", False))})
            nobs, r, term, trunc, info = env.step(a)
            ctrl.observe(r, nobs, term or trunc)
            obs = nobs
            steps += 1
            coll |= bool(info.get("collision"))
            if term or trunc:
                break
        outc.append((int(info["reached"]), int(coll), steps))
        if keep:
            if frames_on:
                pos, yaw = env._robot_pose()
                frames.append(dict(t=env.t, pos=pos.copy(), yaw=yaw, lidar=obs[:32].copy(), true=None,
                                   dyn=[env.data.mocap_pos[env._mocap[q["name"]]][:2].copy() for q in env._active_d],
                                   shifted=bool(env._shifted)))
            kind = "goal" if info["reached"] else ((info.get("collision_kind") or "") + " collision" if coll
                                                   else ("fall" if info.get("fell") else "timeout"))
            rec = (frames, dict(static=stat, walls=getattr(env, "_wall_xy", np.zeros((0, 2))).copy(),
                                wall_r=getattr(env, "_wall_r", 0.0), goal=env.goal.copy(), info=info, onset=3.0),
                   kind, trace)
        gc.collect()
    env.close()
    del ctrl, env
    gc.collect()
    return rec, outc


def check(d, arm, cond, net, seed, ep, outc):
    ref = d[(d.arm == arm) & (d.cond == cond) & (d.net == net) & (d.seed == seed)].sort_values("ep")
    exp = [(int(a), int(b), int(c)) for a, b, c in zip(ref.reached, ref.collision, ref.steps)][:ep + 1]
    return exp, exp == outc


def strip(panels, traces, path, title):
    from r4_shift_gifs import draw_panel
    T = max(len(fr) for fr, *_ in panels)
    ks = np.linspace(0, T - 1, 6).astype(int)
    fig = plt.figure(figsize=(13, 2.2 * len(panels) + 2.2))
    gs = fig.add_gridspec(len(panels) + 1, 6, height_ratios=[1] * len(panels) + [1.0])
    for i, (fr, sc, ttl, ry) in enumerate(panels):
        for j, k in enumerate(ks):
            ax = fig.add_subplot(gs[i, j])
            draw_panel(ax, fr, sc, k, ttl if j == 0 else ttl.split(":")[0], rays=ry)
            ax.title.set_fontsize(6.5)
    ax = fig.add_subplot(gs[len(panels), :])
    for arm, tr in traces.items():
        ax.plot([x["t"] for x in tr], [x["phi"] for x in tr], color=COL[arm], lw=1.3, label=f"{LABEL[arm]} applied yaw")
    tr = max(traces.values(), key=len)
    ax.plot([x["t"] for x in tr], [x["true"] for x in tr], color="#191919", lw=1.0, ls="--", label="true mount yaw")
    ax.set_xlabel("t (s)", fontsize=7)
    ax.set_ylabel("deg", fontsize=7)
    ax.set_title("Pathway-A correction actually applied (OL: clipped estimate; CL: integrated psi_hat)", fontsize=7)
    ax.legend(fontsize=6, frameon=False, ncol=5)
    ax.tick_params(labelsize=6)
    fig.suptitle(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=80)
    plt.close(fig)


def make_gif(name, cond, net, seed, ep, arms, c, d, log, sup):
    from r4_shift_gifs import save_gif
    panels, traces, entry = [], {}, {"name": name, "cond": cond, "net": net, "seed": seed, "ep": ep, "panels": {}}
    ok_all = True
    for arm in arms:
        (fr, sc, out, tr), outc = record(arm, cond, net, seed, ep, c)
        exp, ok = check(d, arm, cond, net, seed, ep, outc)
        ok_all &= ok
        entry["panels"][arm] = {"replay": outc, "csv": exp, "match": ok, "final": out, "t_end": round(fr[-1]["t"], 2),
                                "max_abs_phi": round(max(abs(x["phi"]) for x in tr), 2)}
        print(f"{name} {arm}: match {ok} ({out}, t={fr[-1]['t']:.1f})", flush=True)
        panels.append((fr, sc, f"{LABEL[arm]}: {out}", True))
        traces[arm] = tr
    save_gif(panels, GD / f"{name}.gif", ncols=len(arms), step=8, size=2.6, fps=10, max_kb=450, rays=True, suptitle=sup)
    strip(panels, traces, GD / f"{name}_strip.png", sup)
    entry["gif"] = f"gifs/{name}.gif"
    entry["gif_kb"] = round((GD / f"{name}.gif").stat().st_size / 1024, 1)
    entry["all_match"] = ok_all
    log["gifs"].append(entry)
    return ok_all


def pick1(d):
    arms = ["ReS-RMA-v2", "CL-SNN", "CL-SNN-G"]
    e = d[(d.cond == "yaw_p60") & d.arm.isin(arms)].pivot_table(index=["net", "seed", "ep"], columns="arm",
                                                                values="reached").sort_index()
    div = e[e[arms].nunique(axis=1) > 1]
    n, s, ep = div.index[0]
    return int(n), int(s), int(ep)


def pick2(d):
    for cl, g in (("CL-SNN", "CL-SNN-G"), ("CL-Heur", "CL-Heur-G")):
        for cond in ("none", "steer_pos", "steer_neg"):
            a = d[(d.arm == cl) & (d.cond == cond)].set_index(["net", "seed", "ep"]).sort_index()
            b = d[(d.arm == g) & (d.cond == cond)].set_index(["net", "seed", "ep"])
            for k in a.index:
                if float(a.loc[k, "phi_absmax"]) > 10.0 and k in b.index and float(b.loc[k, "phi_absmax"]) < 5.0:
                    return cl, g, cond, int(k[0]), int(k[1]), int(k[2])
    return None


def psi_trace_fig(c, d, log):
    conds = ["none", "steer_pos", "yaw_p60", "yaw_flip_45"]
    fams = [("Heuristic-Paths", "CL-Heur", "CL-Heur-G"), ("ReS-RMA-v2", "CL-SNN", "CL-SNN-G")]
    fig, axs = plt.subplots(2, len(conds), figsize=(14, 6.0), sharex=True)
    for j, cond in enumerate(conds):
        for i, fam in enumerate(fams):
            ax = axs[i, j]
            tr = None
            for arm in fam:
                rec, outc = record(arm, cond, 0, 66100, 0, c, frames_on=False)
                exp, ok = check(d, arm, cond, 0, 66100, 0, outc)
                log["replays"].append({"fig": "psi_traces", "arm": arm, "cond": cond, "net": 0, "seed": 66100, "ep": 0,
                                       "replay": outc, "csv": exp, "match": ok})
                tr = rec[3]
                ax.plot([x["t"] for x in tr], [x["phi"] for x in tr], color=COL[arm], lw=1.3,
                        ls=":" if arm in ("Heuristic-Paths", "ReS-RMA-v2") else "-", label=f"{LABEL[arm]} ({rec[2]})")
            ax.plot([x["t"] for x in tr], [x["true"] for x in tr], color="#191919", lw=1.0, ls="--", label="true")
            ax.set_title(f"{cond}, net 0 seed 66100 ep 0", fontsize=8)
            ax.legend(fontsize=5.5, frameon=False)
            ax.tick_params(labelsize=7)
            if j == 0:
                ax.set_ylabel("applied yaw correction (deg)", fontsize=7)
            if i == 1:
                ax.set_xlabel("t (s)", fontsize=7)
    fig.suptitle("V3.1: applied yaw vs true mount yaw (first unit, NOT selected; dotted = open loop, solid = closed "
                 "loop; outcome in legend)", fontsize=9)
    fig.tight_layout()
    fig.savefig(FD / "fig_psi_traces.png", dpi=140)
    plt.close(fig)


def main():
    GD.mkdir(parents=True, exist_ok=True)
    FD.mkdir(parents=True, exist_ok=True)
    c = V.ctx(True, True)
    d = rows()
    log = {"rule": __doc__.split("Every panel")[1].strip(), "gifs": [], "replays": []}
    allok = True
    n, s, ep = pick1(d)
    allok &= make_gif(f"v31_yaw_p60_net{n}_seed{s}_ep{ep}", "yaw_p60", n, s, ep, ["ReS-RMA-v2", "CL-SNN", "CL-SNN-G"],
                      c, d, log, f"LiDAR yaw +60 deg from 3 s | net {n}, seed {s}, ep {ep} | SELECTED: first divergent "
                                 f"episode of OL-SNN / CL-SNN (V3) / CL-SNN-G (not typical)")
    p = pick2(d)
    if p is None:
        log["gif2"] = "no episode satisfies the rule for either estimator"
    else:
        cl, g, cond, n, s, ep = p
        ol = "ReS-RMA-v2" if cl == "CL-SNN" else "Heuristic-Paths"
        allok &= make_gif(f"v31_{cond}_drift_{g}_net{n}_seed{s}_ep{ep}", cond, n, s, ep, [ol, cl, g], c, d, log,
                          f"{cond} | net {n}, seed {s}, ep {ep} | SELECTED by rule: first episode where {LABEL[cl]} "
                          f"max |applied yaw| > 10 deg and {g} < 5 deg")
    psi_trace_fig(c, d, log)
    allok &= all(x["match"] for x in log["replays"])
    log["all_match"] = bool(allok)
    (GD / "replay_check.json").write_text(json.dumps(log, indent=1))
    print("all replays match:", allok)


if __name__ == "__main__":
    main()
