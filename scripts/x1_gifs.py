"""X1 replay GIFs + strips (rules pre-registered in archive/X1_d34_rebaseline/preregistration.json -> "gifs").

  python scripts/x1_gifs.py          -> archive/X1_d34_rebaseline/gifs/*.gif, *_strip.png, replay_check.json

Rules (primary block CSV, rows sorted by (seed, net, ep)):
  divergent: first episode where reached(D34-locked) != reached(D34-RTMAvar); fallback: first where the three
             arms (Frozen, D34-locked, D34-RTMAvar) do not all agree.
  all-fail:  first episode where all three fail.
Each panel re-drives episodes 0..ep of its unit with state carried and must reproduce (reached, steps) of
every one of those episodes in the CSV.
"""
from __future__ import annotations

import gc
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
import torch  # noqa: E402,F401  (before matplotlib, as r4_shift_gifs)
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from x1_runner import OUT, make_ctrl  # noqa: E402

ARMS = ["Frozen", "D34-locked", "D34-RTMAvar"]
GD = OUT / "gifs"


def pick(cond):
    d = pd.read_csv(OUT / "runs/primary/episodes_primary.csv", keep_default_na=False)
    d = d[(d.cond == cond) & d.arm.isin(ARMS)]
    e = d.pivot_table(index=["seed", "net", "ep"], columns="arm", values="reached").sort_index()
    div = e[e["D34-locked"] != e["D34-RTMAvar"]]
    rule = "D34-locked != D34-RTMAvar"
    if not len(div):
        div = e[e.nunique(axis=1) > 1]
        rule = "three arms not all equal (fallback)"
    fail = e[(e[ARMS] == 0).all(axis=1)]
    out = {}
    if len(div):
        s, n, ep = div.index[0]
        out["divergent"] = dict(seed=int(s), net=int(n), ep=int(ep), rule=rule, outcomes=e.loc[(s, n, ep)].to_dict())
    if len(fail):
        s, n, ep = fail.index[0]
        out["allfail"] = dict(seed=int(s), net=int(n), ep=int(ep), rule="all three fail", outcomes=e.loc[(s, n, ep)].to_dict())
    return out, d


def record(arm, cond, net, seed, upto):
    from rtma_v2_eval import build_env
    env = build_env(cond)
    ctrl = make_ctrl(arm, net, seed)
    outc, rec = [], None
    for ep in range(upto + 1):
        obs, _ = env.reset(seed=100 * seed + ep)
        ctrl.reset_episode()
        keep = ep == upto
        frames, trace = [], []
        stat = [env.data.mocap_pos[env._mocap[n]][:2].copy() for n in env._active_s] if keep else None
        steps = 0
        while True:
            if keep:
                pos, yaw = env._robot_pose()
                frames.append(dict(t=env.t, pos=pos.copy(), yaw=yaw, lidar=obs[:32].copy(), true=None,
                                   dyn=[env.data.mocap_pos[env._mocap[d["name"]]][:2].copy() for d in env._active_d],
                                   shifted=bool(env._shifted)))
            a = ctrl.act(obs)
            nobs, r, term, trunc, info = env.step(a)
            ctrl.observe(r, nobs, term or trunc)
            obs = nobs
            steps += 1
            if keep:
                tr = {"t": env.t, "a": int(a)}
                if hasattr(ctrl, "s_motor"):
                    tr["s"] = float(ctrl.s_motor)
                    tr["c"] = float(min(1.0, max(0.0, (abs(ctrl.s_motor) - ctrl.gate_lo) / (ctrl.gate_hi - ctrl.gate_lo))))
                if getattr(ctrl, "I", None) is not None:
                    tr["Ik0"] = float(ctrl.I[0] @ ctrl.k[0] / max(np.abs(ctrl.k[0]).sum(), 1e-12))
                    tr["Ik1"] = float(ctrl.I[1] @ ctrl.k[1] / max(np.abs(ctrl.k[1]).sum(), 1e-12))
                trace.append(tr)
            if term or trunc:
                break
        outc.append((int(info["reached"]), steps))
        if keep:
            pos, yaw = env._robot_pose()
            frames.append(dict(t=env.t, pos=pos.copy(), yaw=yaw, lidar=obs[:32].copy(), true=None,
                               dyn=[env.data.mocap_pos[env._mocap[d["name"]]][:2].copy() for d in env._active_d],
                               shifted=bool(env._shifted)))
            kind = "goal" if info["reached"] else ((info.get("collision_kind") or "") + " collision" if info.get("collision") else ("fall" if info.get("fell") else "timeout"))
            rec = (frames, dict(static=stat, walls=getattr(env, "_wall_xy", np.zeros((0, 2))).copy(),
                                wall_r=getattr(env, "_wall_r", 0.0), goal=env.goal.copy(), info=info, onset=3.0),
                   kind, trace)
        gc.collect()
    env.close()
    del ctrl, env
    gc.collect()
    return rec, outc


def strip(panels, traces, path, title):
    from r4_shift_gifs import draw_panel
    T = max(len(fr) for fr, *_ in panels)
    ks = np.linspace(0, T - 1, 6).astype(int)
    fig = plt.figure(figsize=(13, 2.25 * len(panels) + 2.2))
    gs = fig.add_gridspec(len(panels) + 1, 6, height_ratios=[1] * len(panels) + [0.9])
    for i, (fr, sc, ttl, ry) in enumerate(panels):
        for j, k in enumerate(ks):
            ax = fig.add_subplot(gs[i, j])
            draw_panel(ax, fr, sc, k, ttl if j == 0 else ttl.split(":")[0], rays=False)
            for t_ in ax.texts:
                t_.set_fontsize(6)
            ax.title.set_fontsize(6.5)
    ax = fig.add_subplot(gs[len(panels), :3])
    ax2 = fig.add_subplot(gs[len(panels), 3:])
    styles = {"D34-locked": ("#257de0", "-"), "D34-RTMAvar": ("#f47230", "--")}
    for arm, tr in traces.items():
        if arm not in styles or not tr:
            continue
        t = [x["t"] for x in tr]
        c, ls = styles[arm]
        ax.plot(t, [x["s"] for x in tr], color=c, ls=ls, lw=1.2, label=f"{arm}: s (efference EMA)")
        ax2.plot(t, [x["Ik0"] for x in tr], color=c, ls=ls, lw=1.2, label=f"{arm}: I·k L0")
        ax2.plot(t, [x["Ik1"] for x in tr], color=c, ls=ls, lw=0.7, alpha=0.6, label=f"{arm}: I·k L1")
    from x1_runner import arm_table
    for arm, (c, ls) in styles.items():
        kw = arm_table()[arm][1]
        for v in (kw["gate_lo"], kw["gate_hi"]):
            for sgn in (1, -1):
                ax.axhline(sgn * v, color=c, lw=0.5, ls=":")
    ax.axvline(3.0, color="#666666", lw=0.6)
    ax2.axvline(3.0, color="#666666", lw=0.6)
    ax.set_xlabel("t (s)", fontsize=7); ax2.set_xlabel("t (s)", fontsize=7)
    ax.set_title("gate signal s (dotted: ±gate_lo, ±gate_hi per arm)", fontsize=7)
    ax2.set_title("integral threshold term projected on steering loading k (mean I·k / Σ|k|)", fontsize=7)
    for a_ in (ax, ax2):
        a_.tick_params(labelsize=6)
        a_.legend(fontsize=5.5, frameon=False, loc="best")
        a_.grid(color="#eeeeee", lw=0.5)
    fig.suptitle(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=80)
    plt.close(fig)


def main():
    from r4_shift_gifs import save_gif
    GD.mkdir(parents=True, exist_ok=True)
    check = {"rules": "see scripts/x1_gifs.py docstring / preregistration.json", "gifs": []}
    allok = True
    for cond in ("cmd_latency", "none"):
        picks, d = pick(cond)
        for kind, p in picks.items():
            net, seed, ep = p["net"], p["seed"], p["ep"]
            panels, traces, entry = [], {}, {"cond": cond, "kind": kind, **p, "panels": {}}
            for arm in ARMS:
                (fr, sc, out, tr), outc = record(arm, cond, net, seed, ep)
                ref = d[(d.arm == arm) & (d.net == net) & (d.seed == seed)].sort_values("ep")
                exp = [(int(a), int(b)) for a, b in zip(ref.reached, ref.steps)][:ep + 1]
                ok = exp == outc
                allok &= ok
                entry["panels"][arm] = {"replay": outc, "csv": exp, "match": ok, "final": out,
                                        "t_end": round(fr[-1]["t"], 2)}
                print(f"{cond} {kind} {arm}: match {ok} ({out}, t={fr[-1]['t']:.1f})", flush=True)
                panels.append((fr, sc, f"{arm}: {out}", False))
                traces[arm] = tr
            name = f"gif_{cond}_{kind}_net{net}_seed{seed}_ep{ep}"
            sup = (f"{cond} (onset 3 s, red trail) | net {net}, unit seed {seed}, episode {ep} (0-based) | "
                   f"rule: {p['rule']}")
            save_gif(panels, GD / f"{name}.gif", ncols=3, step=10, size=2.7, fps=10, max_kb=380, suptitle=sup)
            strip(panels, traces, GD / f"{name}_strip.png", sup)
            entry["gif"] = f"gifs/{name}.gif"
            entry["gif_kb"] = round((GD / f"{name}.gif").stat().st_size / 1024, 1)
            # compact trace summaries for the README
            for arm in ("D34-locked", "D34-RTMAvar"):
                tr = traces[arm]
                entry["panels"][arm]["trace_summary"] = {
                    "frac_gate_open_c>0": float(np.mean([x["c"] > 0 for x in tr])),
                    "max_abs_s": float(np.max(np.abs([x["s"] for x in tr]))),
                    "Ik0_end": tr[-1]["Ik0"], "max_abs_Ik0": float(np.max(np.abs([x["Ik0"] for x in tr]))),
                    "n_sign_changes_s": int(np.sum(np.diff(np.sign([x["s"] for x in tr])) != 0)),
                    "action_counts": {str(a): int(sum(x["a"] == a for x in tr)) for a in range(4)}}
            check["gifs"].append(entry)
    check["all_match"] = bool(allok)
    (GD / "replay_check.json").write_text(json.dumps(check, indent=1))
    print("all replays match:", allok)


if __name__ == "__main__":
    main()
