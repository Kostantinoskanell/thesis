"""X3 replay GIFs + strips + animated forest plot (rule pre-registered in preregistration.json -> "gifs").

  python scripts/x3_gifs.py   -> archive/X3_nav_heuristic_control/gifs/*.gif, *_strip.png, replay_check.json

Selection (per condition lidar_yaw_pos and steer_pos): the first eval episode in the order (net 0..2, seed, ep)
whose three outcomes (Frozen, ReS-RMA-v2, Heuristic-TM; D42 rows for the first two) are not all identical.
These are SELECTED (divergent) episodes, not typical ones. Each panel re-drives episodes 0..ep of its unit
(state carried as in the runner) and must reproduce (reached, collision, steps) of each of them.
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

from x3_runner import D42_CSV, OUT, RES, build_ctrl, load_choice  # noqa: E402

ARMS = ["Frozen", "ReS-RMA-v2", "Heuristic-TM"]
GD = OUT / "gifs"
COL = {"Frozen": "#666666", "ReS-RMA-v2": "#257de0", "Heuristic-TM": "#f47230", "Oracle-TM": "#6a4ce2",
       "Heuristic-Paths": "#f2a600", "ReS-RMA-v2-NoPaths": "#00b894", "Oracle-Paths": "#ee7fac"}


def rows():
    d42 = pd.read_csv(D42_CSV, keep_default_na=False)
    d42 = d42[d42.arm.isin(["Frozen", "ReS-RMA-v2"]) & d42.seed.between(63000, 63019)]
    x3 = pd.read_csv(RES / "eval_primary.csv", keep_default_na=False)
    return pd.concat([d42, x3], ignore_index=True).drop_duplicates(["arm", "cond", "net", "seed", "ep"])


def pick(d, cond):
    e = d[(d.cond == cond) & d.arm.isin(ARMS)].pivot_table(index=["net", "seed", "ep"], columns="arm",
                                                           values="reached").sort_index()
    div = e[e[ARMS].nunique(axis=1) > 1]
    n, s, ep = div.index[0]
    return int(n), int(s), int(ep), {k: int(v) for k, v in e.loc[(n, s, ep)].items()}


def record(arm, cond, net, seed, upto, params):
    from rtma_v2_eval import build_env, oracle_e_phys
    env = build_env(cond)
    ctrl = build_ctrl(arm, net, seed, env, cond, params=params)
    outc, rec = [], None
    for ep in range(upto + 1):
        obs, _ = env.reset(seed=100 * seed + ep)
        ctrl.reset_episode()
        keep = ep == upto
        frames, trace = [], []
        stat = [env.data.mocap_pos[env._mocap[n]][:2].copy() for n in env._active_s] if keep else None
        steps, coll = 0, False
        while True:
            if keep:
                pos, yaw = env._robot_pose()
                frames.append(dict(t=env.t, pos=pos.copy(), yaw=yaw, lidar=obs[:32].copy(), true=None,
                                   dyn=[env.data.mocap_pos[env._mocap[q["name"]]][:2].copy() for q in env._active_d],
                                   shifted=bool(env._shifted)))
            a = ctrl.act(obs)
            if keep:
                eh = getattr(ctrl, "last_e_hat", np.zeros(3))
                trace.append({"t": env.t, "e_hat": np.asarray(eh, float).tolist(),
                              "e_true": oracle_e_phys(cond, env).tolist()})
            nobs, r, term, trunc, info = env.step(a)
            ctrl.observe(r, nobs, term or trunc)
            obs = nobs
            steps += 1
            coll |= bool(info.get("collision"))
            if term or trunc:
                break
        outc.append((int(info["reached"]), int(coll), steps))
        if keep:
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


def strip(panels, traces, path, title, axis):
    from r4_shift_gifs import draw_panel
    T = max(len(fr) for fr, *_ in panels)
    ks = np.linspace(0, T - 1, 6).astype(int)
    fig = plt.figure(figsize=(13, 2.25 * len(panels) + 2.0))
    gs = fig.add_gridspec(len(panels) + 1, 6, height_ratios=[1] * len(panels) + [0.9])
    for i, (fr, sc, ttl, ry) in enumerate(panels):
        for j, k in enumerate(ks):
            ax = fig.add_subplot(gs[i, j])
            draw_panel(ax, fr, sc, k, ttl if j == 0 else ttl.split(":")[0], rays=ry)
            ax.title.set_fontsize(6.5)
    ax = fig.add_subplot(gs[len(panels), :])
    j, name = axis
    for arm, tr in traces.items():
        if arm == "Frozen" or not tr:
            continue
        ax.plot([x["t"] for x in tr], [x["e_hat"][j] for x in tr], color=COL[arm], lw=1.3, label=f"{arm} e_hat[{j}]")
    tr = max(traces.values(), key=len)  # truth from the longest episode
    ax.plot([x["t"] for x in tr], [x["e_true"][j] for x in tr], color="#191919", lw=1.0, ls="--", label="true")
    dz = 0.08 if j == 0 else 2.0 / 30.0
    for s in (1, -1):
        ax.axhline(s * dz, color="#999999", lw=0.5, ls=":")
    ax.set_xlabel("t (s)", fontsize=7)
    ax.set_title(f"estimated {name} (normalised; dotted = pathway deadzone)", fontsize=7)
    ax.legend(fontsize=6, frameon=False)
    ax.tick_params(labelsize=6)
    fig.suptitle(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=80)
    plt.close(fig)


def forest_gif(path):
    res = json.loads((RES / "results.json").read_text())
    from x3_runner import COND14
    conds = COND14 + ["mean13"]
    dec = res["decomposition"]
    arms = [("Heuristic-TM", "Heuristic-TM - Frozen"), ("ReS-RMA-v2", "ReS-RMA-v2 - Frozen"),
            ("Oracle-TM", "Oracle-TM - Frozen"), ("Heuristic-Paths", "Heuristic-Paths - Frozen"),
            ("ReS-RMA-v2-NoPaths", "ReS-RMA-v2-NoPaths - Frozen"), ("Oracle-Paths", "Oracle-Paths - Frozen")]
    arms = [a for a in arms if a[1] in dec]
    imgs = []
    for k in range(1, len(arms) + 1):
        fig, ax = plt.subplots(figsize=(5.6, 4.6))
        off = np.linspace(-0.3, 0.3, len(arms))
        for j, (a, key) in enumerate(arms[:k]):
            for i, c in enumerate(conds):
                if c not in dec[key]:
                    continue
                v = dec[key][c]
                ax.plot(v["ci95"], [i + off[j]] * 2, color=COL[a], lw=1.5)
                ax.plot(v["delta"], i + off[j], "o", ms=3.5, color=COL[a], mec="white", mew=0.6,
                        label=a if i == 0 else None)
        ax.axvline(0, color="#999999", lw=0.8)
        ax.set_yticks(range(len(conds)))
        ax.set_yticklabels([c if c != "mean13" else "MEAN 13" for c in conds], fontsize=7)
        ax.invert_yaxis()
        ax.set_xlim(-25, 65)
        ax.tick_params(labelsize=7)
        ax.set_xlabel("success - Frozen (pts), 95 % hierarchical CI", fontsize=7)
        ax.set_title(f"X3 forest: adding {arms[k - 1][0]}", fontsize=8.5)
        ax.legend(loc="lower right", frameon=False, fontsize=6.5)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        fig.tight_layout()
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=70)
        plt.close(fig)
        buf.seek(0)
        imgs.append(Image.open(buf).convert("RGB").quantize(colors=32, method=Image.Quantize.MEDIANCUT))
    imgs = imgs + [imgs[-1]] * 2
    imgs[0].save(path, save_all=True, append_images=imgs[1:], duration=1400, loop=0, optimize=True)
    print(path.name, round(path.stat().st_size / 1024), "KB")


def main():
    from r4_shift_gifs import save_gif
    GD.mkdir(parents=True, exist_ok=True)
    params = load_choice()
    d = rows()
    check = {"rule": __doc__.split("Selection")[1].split("Each panel")[0].strip(), "gifs": []}
    allok = True
    for cond, axis, rays in (("lidar_yaw_pos", (2, "LiDAR yaw / 30 deg"), True),
                             ("steer_pos", (0, "steer bias / 0.7 rad/s"), False)):
        net, seed, ep, outcomes = pick(d, cond)
        panels, traces, entry = [], {}, {"cond": cond, "net": net, "seed": seed, "ep": ep, "logged": outcomes,
                                         "panels": {}}
        for arm in ARMS:
            (fr, sc, out, tr), outc = record(arm, cond, net, seed, ep, params)
            ref = d[(d.arm == arm) & (d.cond == cond) & (d.net == net) & (d.seed == seed)].sort_values("ep")
            exp = [(int(a), int(b), int(c)) for a, b, c in zip(ref.reached, ref.collision, ref.steps)][:ep + 1]
            ok = exp == outc
            allok &= ok
            entry["panels"][arm] = {"replay": outc, "csv": exp, "match": ok, "final": out,
                                    "t_end": round(fr[-1]["t"], 2)}
            print(f"{cond} {arm}: match {ok} ({out}, t={fr[-1]['t']:.1f})", flush=True)
            panels.append((fr, sc, f"{arm}: {out}", rays))
            traces[arm] = tr
        name = f"x3_{cond}_net{net}_seed{seed}_ep{ep}"
        sup = (f"{cond} (onset 3 s, red trail) | net {net}, seed {seed}, ep {ep} | SELECTED: first divergent "
               f"episode (not typical)")
        save_gif(panels, GD / f"{name}.gif", ncols=3, step=8, size=2.6, fps=10, max_kb=380, rays=rays,
                 suptitle=sup)
        strip(panels, traces, GD / f"{name}_strip.png", sup, axis)
        entry["gif"] = f"gifs/{name}.gif"
        entry["gif_kb"] = round((GD / f"{name}.gif").stat().st_size / 1024, 1)
        check["gifs"].append(entry)
    forest_gif(GD / "x3_forest_animated.gif")
    check["all_match"] = bool(allok)
    (GD / "replay_check.json").write_text(json.dumps(check, indent=1))
    print("all replays match:", allok)


if __name__ == "__main__":
    main()
