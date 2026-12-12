"""V3 replay figures + GIFs (rules pre-registered in preregistration.json -> "gifs").

  python scripts/v3_gifs.py   -> archive/V3_closed_loop_rma/gifs/*.gif, *_strip.png, replay_check.json,
                                 figures/fig_psi_traces.png, figures/fig_firing_gating.png

Every panel re-drives episodes 0..ep of its unit (controller state carried exactly as in the runner) and must
reproduce (reached, collision, steps) of each of them; replay_check.json records the comparison.
  * yaw_p60 GIF: the first eval episode in the order (net 0..2, seed, ep) whose 4 outcomes (OL-SNN, CL-SNN, OL-Heur,
    CL-Heur) are not all identical. SELECTED (divergent), not typical.
  * psi_hat traces: net 0, seed 63000, episodes 0 and 1 (not selected) on yaw_p60, yaw_m60, yaw_ramp, yaw_flip_45.
  * firing / gating: the same net-0 seed-63000 ep-0 episodes, CL-SNN vs OL-SNN, on yaw_p60 and none.
  * animated dose-response from results/results.json (no replay).
"""
from __future__ import annotations

import gc
import io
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
from PIL import Image  # noqa: E402

from v3_runner import (D42_CSV, OUT, RES, X3_CSVS, applied_yaw, build_ctrl, build_env, load_choice,  # noqa: E402
                       oracle_e)

GD = OUT / "gifs"
FD = OUT / "figures"
GIF_ARMS = ["ReS-RMA-v2", "CL-SNN", "Heuristic-Paths", "CL-Heur"]
LABEL = {"Frozen": "Frozen", "ReS-RMA-v2": "OL-SNN", "Heuristic-Paths": "OL-Heur", "CL-Heur": "CL-Heur",
         "CL-SNN": "CL-SNN", "Oracle-Paths": "Oracle-Paths"}
COL = {"Frozen": "#666666", "ReS-RMA-v2": "#257de0", "Heuristic-Paths": "#f2a600", "CL-Heur": "#f47230",
       "CL-SNN": "#6a4ce2", "Oracle-Paths": "#ee7fac"}


def rows():
    parts = [pd.read_csv(D42_CSV, keep_default_na=False)]
    parts += [pd.read_csv(p, keep_default_na=False) for p in X3_CSVS]
    for n in ("eval_d42.csv", "eval_oor.csv", "eval_dose.csv"):
        if (RES / n).exists():
            parts.append(pd.read_csv(RES / n, keep_default_na=False))
    d = pd.concat(parts, ignore_index=True)
    d = d[d.seed.between(63000, 63019)]
    return d.drop_duplicates(["arm", "cond", "net", "seed", "ep"])


def record(arm, cond, net, seed, upto, choice, frames_on=True):
    env = build_env(cond)
    ctrl = build_ctrl(arm, net, seed, env, cond, choice=choice)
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
            sp0 = getattr(ctrl, "adapter_spikes_total", 0.0)
            ps0 = getattr(ctrl, "post_spikes_total", 0.0)
            a = ctrl.act(obs)
            if keep:
                n_ad = max(getattr(ctrl, "adapter_slots_total", 0), 1)
                trace.append({"t": env.t, "phi": applied_yaw(ctrl),
                              "true": float(oracle_e(cond, env)[2]) * 30.0,
                              "psi_hat": float(getattr(ctrl, "psi_hat", np.nan)),
                              "res": float(getattr(ctrl, "psi_res", np.nan)),
                              "active": bool(getattr(ctrl, "cl_active", False)),
                              "ad_spk": getattr(ctrl, "adapter_spikes_total", 0.0) - sp0,
                              "post_spk": getattr(ctrl, "post_spikes_total", 0.0) - ps0,
                              "n_ad": 96 if hasattr(ctrl, "adapter") and ctrl.adapter is not None else 0,
                              "_n": n_ad})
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


def pick(d, cond):
    e = d[(d.cond == cond) & d.arm.isin(GIF_ARMS)].pivot_table(index=["net", "seed", "ep"], columns="arm",
                                                               values="reached").sort_index()
    div = e[e[GIF_ARMS].nunique(axis=1) > 1]
    n, s, ep = div.index[0]
    return int(n), int(s), int(ep), {k: int(v) for k, v in e.loc[(n, s, ep)].items()}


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


def psi_trace_fig(choice, d, check_log):
    conds = ["yaw_p60", "yaw_m60", "yaw_ramp", "yaw_flip_45"]
    arms = ["Heuristic-Paths", "CL-Heur", "ReS-RMA-v2", "CL-SNN"]
    fig, axs = plt.subplots(2, len(conds), figsize=(13, 5.6), sharex=True)
    for j, c in enumerate(conds):
        for ep in (0, 1):
            for arm in arms:
                rec, outc = record(arm, c, 0, 63000, ep, choice, frames_on=False)
                exp, ok = check(d, arm, c, 0, 63000, ep, outc)
                check_log.append({"fig": "psi_traces", "arm": arm, "cond": c, "net": 0, "seed": 63000, "ep": ep,
                                  "replay": outc, "csv": exp, "match": ok})
                tr = rec[3]
                ax = axs[ep, j]
                ax.plot([x["t"] for x in tr], [x["phi"] for x in tr], color=COL[arm], lw=1.3,
                        ls="-" if arm.startswith("CL") else ":", label=f"{LABEL[arm]} ({rec[2]})")
            ax.plot([x["t"] for x in tr], [x["true"] for x in tr], color="#191919", lw=1.0, ls="--", label="true")
            ax.set_title(f"{c}, net 0 seed 63000 ep {ep}", fontsize=8)
            ax.legend(fontsize=5.5, frameon=False)
            ax.tick_params(labelsize=7)
            if j == 0:
                ax.set_ylabel("applied yaw correction (deg)", fontsize=7)
            if ep == 1:
                ax.set_xlabel("t (s)", fontsize=7)
    fig.suptitle("V3: Pathway-A yaw correction vs true mount yaw (first unit, NOT selected; dotted = open loop, "
                 "solid = closed loop; outcome in legend)", fontsize=9)
    fig.tight_layout()
    fig.savefig(FD / "fig_psi_traces.png", dpi=140)
    plt.close(fig)


def firing_fig(choice, d, check_log):
    fig, axs = plt.subplots(2, 2, figsize=(12, 5.4), sharex="col")
    for j, c in enumerate(["yaw_p60", "none"]):
        traces = {}
        for arm in ("ReS-RMA-v2", "CL-SNN"):
            rec, outc = record(arm, c, 0, 63000, 0, choice, frames_on=False)
            exp, ok = check(d, arm, c, 0, 63000, 0, outc)
            check_log.append({"fig": "firing_gating", "arm": arm, "cond": c, "net": 0, "seed": 63000, "ep": 0,
                              "replay": outc, "csv": exp, "match": ok})
            traces[arm] = rec
        k = np.ones(25) / 25.0
        ax = axs[0, j]
        for arm, rec in traces.items():
            tr = rec[3]
            t = np.array([x["t"] for x in tr])
            ad = np.array([x["ad_spk"] for x in tr]) / 96.0
            ax.plot(t, np.convolve(ad, k, "same"), color=COL[arm], lw=1.2,
                    label=f"{LABEL[arm]}: open-loop adapter (raw scan) [{rec[2]}]")
            if arm == "CL-SNN":
                ps = np.array([x["post_spk"] for x in tr]) / 96.0
                ax.plot(t, np.convolve(ps, k, "same"), color="#b9a8f0", lw=1.4,
                        label="CL-SNN: post-correction adapter (yaw residual)")
        ax.set_title(f"{c}: adapter firing (spikes / neuron / decision, 1 s moving mean)", fontsize=8)
        ax.legend(fontsize=6, frameon=False)
        ax = axs[1, j]
        tr = traces["CL-SNN"][3]
        t = np.array([x["t"] for x in tr])
        ax.plot(t, [x["phi"] for x in tr], color=COL["CL-SNN"], lw=1.3, label="CL-SNN applied yaw")
        ax.plot(t, [x["res"] for x in tr], color="#b9a8f0", lw=0.8, label="post-correction residual psi_res")
        ax.plot(t, [x["true"] for x in tr], color="#191919", ls="--", lw=1.0, label="true yaw")
        act = np.array([x["active"] for x in tr], float)
        ax.fill_between(t, -5, 65, where=act > 0, color="#6a4ce2", alpha=0.08, lw=0, label="integrator active")
        tr2 = traces["ReS-RMA-v2"][3]
        ax.plot([x["t"] for x in tr2], [x["phi"] for x in tr2], color=COL["ReS-RMA-v2"], lw=1.0, ls=":",
                label="OL-SNN applied yaw")
        ax.set_xlabel("t (s)", fontsize=7)
        ax.set_ylabel("deg", fontsize=7)
        ax.legend(fontsize=6, frameon=False)
    fig.suptitle("V3 exploratory: does the yaw adapter go quiet once the fault is compensated? (net 0, seed 63000, "
                 "ep 0; single episode, not selected)", fontsize=9)
    fig.tight_layout()
    fig.savefig(FD / "fig_firing_gating.png", dpi=140)
    plt.close(fig)


def dose_gif(path):
    res = json.loads((RES / "results.json").read_text())
    rates = res["rates"]
    grid = [("none", 0), ("yaw_p15", 15), ("lidar_yaw_pos", 30), ("lidar_yaw_45", 45), ("yaw_p60", 60),
            ("yaw_p75", 75)]
    arms = ["Frozen", "ReS-RMA-v2", "Heuristic-Paths", "CL-Heur", "CL-SNN", "Oracle-Paths"]
    imgs = []
    for k in range(1, len(grid) + 1):
        fig, ax = plt.subplots(figsize=(5.8, 4.0))
        ax.axvspan(-2, 36, color="#f2f2f2", zorder=0)
        ax.text(1, 3, "v2 trained range", fontsize=6.5, color="#777777")
        for a in arms:
            xs = [deg for c, deg in grid[:k] if c in rates.get(a, {})]
            ys = [rates[a][c] for c, deg in grid[:k] if c in rates.get(a, {})]
            ax.plot(xs, ys, "o-", color=COL[a], lw=1.6 if a.startswith("CL") else 1.1, ms=4,
                    label=LABEL[a])
        ax.set_xlim(-3, 78)
        ax.set_ylim(0, 100)
        ax.set_xlabel("LiDAR mount yaw (deg)", fontsize=8)
        ax.set_ylabel("success % (240 eps per point)", fontsize=8)
        ax.set_title(f"V3 dose-response: adding {grid[k - 1][1]} deg", fontsize=9)
        ax.legend(fontsize=6.5, frameon=False, loc="lower left")
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.tick_params(labelsize=7)
        fig.tight_layout()
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=75)
        plt.close(fig)
        buf.seek(0)
        imgs.append(Image.open(buf).convert("RGB").quantize(colors=32, method=Image.Quantize.MEDIANCUT))
    imgs = imgs + [imgs[-1]] * 3
    imgs[0].save(path, save_all=True, append_images=imgs[1:], duration=1200, loop=0, optimize=True)
    print(path.name, round(path.stat().st_size / 1024), "KB")


def dose_fig():
    """Re-draw of figures/fig_dose_response.png from results/units.csv (v3_analysis.py's version shades -36..36 and
    so stretches the x-axis; numbers identical)."""
    u = pd.read_csv(RES / "units.csv")
    rng = np.random.default_rng(7)
    nn, ns = 3, 20
    BI = (rng.integers(0, nn, size=(4000, nn))[:, :, None] * ns + rng.integers(0, ns, size=(4000, nn, ns))).reshape(4000, -1)
    grids = ([("none", 0), ("yaw_p15", 15), ("lidar_yaw_pos", 30), ("lidar_yaw_45", 45), ("yaw_p60", 60),
              ("yaw_p75", 75)], [("none", 0), ("lidar_yaw_neg", -30), ("yaw_m45", -45), ("yaw_m60", -60)])
    fig, axs = plt.subplots(1, 2, figsize=(10.5, 4.0), gridspec_kw={"width_ratios": [6, 4]})
    for ax, grid, ttl, span in ((axs[0], grids[0], "positive mount yaw", (0, 36)),
                                (axs[1], grids[1], "negative mount yaw", (-36, 0))):
        for a in ["Frozen", "ReS-RMA-v2", "Heuristic-Paths", "CL-Heur", "CL-SNN", "Oracle-Paths"]:
            xs, ys, lo, hi = [], [], [], []
            for c, deg in grid:
                s = u[(u.arm == a) & (u.cond == c)].sort_values(["net", "seed"]).unit_success_pts.to_numpy()
                if len(s) == 60:
                    m = s[BI].mean(1)
                    xs.append(deg)
                    ys.append(s.mean())
                    lo.append(np.percentile(m, 2.5))
                    hi.append(np.percentile(m, 97.5))
            if xs:
                ax.fill_between(xs, lo, hi, color=COL[a], alpha=0.12, lw=0)
                ax.plot(xs, ys, "o-", color=COL[a], ms=4, lw=1.8 if a.startswith("CL") else 1.2, label=LABEL[a])
        ax.axvspan(*span, color="#f2f2f2", zorder=0)
        ax.set_title(ttl, fontsize=9)
        ax.set_ylim(0, 100)
        ax.set_xlabel("LiDAR mount yaw (deg); grey = inside v2's trained range (|yaw| <= 36)", fontsize=8)
        for s_ in ("top", "right"):
            ax.spines[s_].set_visible(False)
    axs[1].invert_xaxis()
    axs[0].set_ylabel("success % (95 % hierarchical CI)")
    axs[0].legend(fontsize=7, frameon=False, loc="lower left")
    fig.suptitle("V3 dose-response: success vs LiDAR mount yaw (seeds 63000-63019, 240 episodes per point; "
                 "yaw_p15 = exploratory extra point)", fontsize=9.5)
    fig.tight_layout()
    fig.savefig(FD / "fig_dose_response.png", dpi=150)
    plt.close(fig)


def main():
    from r4_shift_gifs import save_gif
    dose_fig()
    GD.mkdir(parents=True, exist_ok=True)
    FD.mkdir(parents=True, exist_ok=True)
    choice = load_choice()
    d = rows()
    log = {"rule": __doc__.split("reproduce")[0].strip(), "gifs": [], "replays": []}
    allok = True
    cond = "yaw_p60"
    net, seed, ep, outcomes = pick(d, cond)
    panels, traces, entry = [], {}, {"cond": cond, "net": net, "seed": seed, "ep": ep, "logged": outcomes,
                                     "panels": {}}
    for arm in GIF_ARMS:
        (fr, sc, out, tr), outc = record(arm, cond, net, seed, ep, choice)
        exp, ok = check(d, arm, cond, net, seed, ep, outc)
        allok &= ok
        entry["panels"][arm] = {"replay": outc, "csv": exp, "match": ok, "final": out, "t_end": round(fr[-1]["t"], 2)}
        print(f"{cond} {arm}: match {ok} ({out}, t={fr[-1]['t']:.1f})", flush=True)
        panels.append((fr, sc, f"{LABEL[arm]}: {out}", True))
        traces[arm] = tr
    name = f"v3_{cond}_net{net}_seed{seed}_ep{ep}"
    sup = (f"LiDAR yaw +60 deg from 3 s (red trail) | net {net}, seed {seed}, ep {ep} | SELECTED: first divergent "
           f"episode (not typical)")
    save_gif(panels, GD / f"{name}.gif", ncols=4, step=8, size=2.5, fps=10, max_kb=450, rays=True, suptitle=sup)
    strip(panels, traces, GD / f"{name}_strip.png", sup)
    entry["gif"] = f"gifs/{name}.gif"
    entry["gif_kb"] = round((GD / f"{name}.gif").stat().st_size / 1024, 1)
    log["gifs"].append(entry)
    psi_trace_fig(choice, d, log["replays"])
    firing_fig(choice, d, log["replays"])
    dose_gif(GD / "v3_dose_response_animated.gif")
    allok &= all(x["match"] for x in log["replays"])
    log["all_match"] = bool(allok)
    (GD / "replay_check.json").write_text(json.dumps(log, indent=1))
    print("all replays match:", allok)


if __name__ == "__main__":
    main()
