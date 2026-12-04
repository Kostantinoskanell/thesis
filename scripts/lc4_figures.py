"""L-C4 figures + GIFs.

  fig_step0.png          step 0: in-stack yaw toward the command by ticks since turn onset (teacher / t2c_sp / LC2)
  fig_outcomes_turn.png  evaluation: outcomes (95 % CI) + onset profile per arm + turn yaw vs success
  fig_screening.png      screening: turn yaw vs fall %, success labels, guard lines
  lc4_4arms_<tag>_net<k>_seed<s>.gif   teacher | t2c_sp | LC2 | LC4, same episode, top-down
  lc4_turn_chase_net<k>_seed<s>.gif    LC4 walker, top-down + chase camera around its first long turn bout
  frames/*.png, replay_check.json
GIF episodes (pre-registered rule): 'improve' = lowest evaluation seed (net 0 first) where y_lc4 reaches and e_lc2 fails;
'allfail' = lowest seed where b, c, e, y all fail.
Run: MUJOCO_GL=egl OMP_NUM_THREADS=1 .venv/bin/python scripts/lc4_figures.py [--no-gif] [--gif-only]
"""
from __future__ import annotations

import gc
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts")); sys.path.insert(0, os.path.join(ROOT, "src"))
from lc4_core import ARM4_LABEL, ARMS4, D4, pooled_turn, run_episode4  # noqa: E402
from lc_figures import TopDown, hex_rgba, label, style  # noqa: E402

FIG = os.path.join(D4, "figures")
COL = {"b_teacher": "#f47230", "c_snn": "#00b894", "e_lc2": "#7b3fe4", "y_lc4": "#257de0", "g_tslow": "#b07c00"}
SHORT = {"b_teacher": "teacher", "c_snn": "t2c_sp (orig.)", "e_lc2": "LC2", "y_lc4": "LC4", "g_tslow": "teacher x0.874"}
TEXT, TEXT2 = "#191919", "#666666"
GIF_ARMS = ("b_teacher", "c_snn", "e_lc2", "y_lc4")
BASE = 103000
AGE_X = ["0–1", "2–4", "5–9", "10–24", "25+"]


def _age_plot(ax, P, arms, title):
    for a in arms:
        ax.plot(range(5), P[a]["age_wz"], "o-", color=COL.get(a, "#555555"), label=SHORT.get(a, a))
    ax.axhline(1.0, color=TEXT2, ls=":", lw=1)
    ax.set_xticks(range(5)); ax.set_xticklabels(AGE_X)
    ax.set_xlabel("walker ticks (20 ms) since the turn command started", fontsize=8.5, color=TEXT2)
    ax.set_ylabel("yaw rate toward the command, rad/s (cmd 1.0)", fontsize=8.5, color=TEXT2)
    ax.set_title(title, fontsize=10, color=TEXT); ax.legend(frameon=False, fontsize=8); style(ax)


def fig_step0():
    R = json.load(open(os.path.join(D4, "step0_result.json")))
    fig, ax = plt.subplots(figsize=(6.5, 4))
    _age_plot(ax, R["pooled"], ("b_teacher", "c_snn", "e_lc2"),
              f"Step 0, in-stack (900 episodes): D = {R['D']['c_snn']['est']:.2f} (t2c_sp), {R['D']['e_lc2']['est']:.2f} (LC2)")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_step0.png"), dpi=140); plt.close(fig)


def fig_screening():
    ch = json.load(open(os.path.join(D4, "choice.json")))
    S = ch["screening_summary"]
    fig, ax = plt.subplots(figsize=(7.5, 4.3))
    for a, s in S.items():
        c = COL.get(a, COL["y_lc4"] if a == ch["chosen"] else "#9c9c9c")
        ax.plot(s["turn_wz_signed"], s["fall"], "o", color=c, ms=8)
        ax.annotate(f"{a}\n{s['success']:.1f} % succ.", (s["turn_wz_signed"], s["fall"]), xytext=(5, 3),
                    textcoords="offset points", fontsize=7.5, color=TEXT)
    ax.axhline(S["c_snn"]["fall"], color=TEXT2, ls=":", lw=1, label="fall guard: ≤ t2c_sp")
    ax.axvline(S["e_lc2"]["turn_wz_signed"] + 0.03, color=TEXT2, ls="--", lw=1, label="yaw check: ≥ LC2 + 0.03")
    ax.set_xlabel("in-stack turn yaw toward command, rad/s (900 episodes)", fontsize=9, color=TEXT2)
    ax.set_ylabel("fall %", fontsize=9, color=TEXT2)
    ax.set_title(f"Screening (seeds 96200+): chosen = {ch['chosen']}" + (f" [{ch['fallback']}]" if ch["fallback"] else ""),
                 fontsize=9.5, color=TEXT)
    ax.legend(frameon=False, fontsize=8); style(ax)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_screening.png"), dpi=140); plt.close(fig)


def fig_outcomes():
    A = json.load(open(os.path.join(D4, "analysis_fullstack.json")))
    d = A["descriptive"]
    rows = [json.loads(l) for l in open(os.path.join(D4, "results", "episodes.jsonl"))]
    P = {a: pooled_turn([r for r in rows if r["arm"] == a]) for a in ARMS4}
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.4), gridspec_kw={"width_ratios": [1.5, 1]})
    metrics = [("success", "success"), ("coll_dynamic", "moving-obstacle\ncollision"), ("coll_static", "static\ncollision"), ("fall", "fall")]
    w = 0.16
    for j, a in enumerate(ARMS4):
        xs = np.arange(len(metrics)) + (j - 2) * (w + 0.01)
        m = [d[a][k]["mean"] for k, _ in metrics]
        lo = [d[a][k]["mean"] - d[a][k]["ci95"][0] for k, _ in metrics]
        hi = [d[a][k]["ci95"][1] - d[a][k]["mean"] for k, _ in metrics]
        ax1.bar(xs, m, w, color=COL[a], label=ARM4_LABEL[a], yerr=[lo, hi], ecolor="#444444", capsize=2, error_kw=dict(lw=1))
        for x, v in zip(xs, m):
            ax1.text(x, v + 2.5, f"{v:.1f}", ha="center", fontsize=6.5, rotation=90, color=TEXT)
    ax1.set_xticks(range(len(metrics))); ax1.set_xticklabels([n for _, n in metrics], fontsize=9)
    ax1.set_ylim(0, 108); ax1.legend(frameon=False, fontsize=7.5, loc="upper right")
    ax1.set_ylabel("% of episodes (95 % CI, 120 units)", fontsize=9, color=TEXT2)
    ax1.set_title("Episode outcome (3000 per arm, fresh seeds 103000–105999)", fontsize=10, color=TEXT); style(ax1)
    _age_plot(ax2, P, ARMS4, "In-stack yaw onset profile (evaluation episodes)")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_outcomes_turn.png"), dpi=140); plt.close(fig)


def render(arm, net, seed, every, chase=False):
    frames, chase_fr, cmds, st = [], [], [], {}

    def cb(env, k):
        if "td" not in st:
            st["td"] = TopDown(env, 300, 300, hex_rgba(COL[arm]))
        if chase:
            img = label(st["td"](env), f"{SHORT[arm]}  t={env.t:4.1f}s  cmd wz={env.bot.cmd[2]:+.0f}")
            ch = env.bot.render(w=300, h=300, cam_dist=2.0, azimuth=135, elevation=-25)
            frames.append(np.concatenate([img, label(ch, f"chase  yaw rate {env.data.qvel[5]:+.2f} rad/s")], axis=1))
            cmds.append(float(env.bot.cmd[2]))
        elif k % every == 0 or k == 1:
            frames.append(label(st["td"](env), f"{SHORT[arm]}  t={env.t:4.1f}s"))
        else:
            st["td"].trail.append(env.data.qpos[:2].copy())

    row = run_episode4(arm, net, seed, frame_cb=cb)
    st["td"].close(); gc.collect()
    return row, frames, cmds


def pick(rows):
    ix = {(r["arm"], r["net"], r["seed"]): r for r in rows}
    out = {}
    for n in range(3):
        for i in range(1000):
            s = BASE + 1000 * n + i
            R = {a: ix[(a, n, s)] for a in GIF_ARMS}
            if "improve" not in out and R["y_lc4"]["reached"] and not R["e_lc2"]["reached"]:
                out["improve"] = (n, s)
            if "allfail" not in out and not any(R[a]["reached"] for a in GIF_ARMS):
                out["allfail"] = (n, s)
        if len(out) == 2:
            break
    return out


def gifs():
    import imageio.v2 as imageio
    from PIL import Image
    rows = [json.loads(l) for l in open(os.path.join(D4, "results", "episodes.jsonl"))]
    ix = {(r["arm"], r["net"], r["seed"]): r for r in rows}
    os.makedirs(os.path.join(FIG, "frames"), exist_ok=True)
    keys = ["reached", "collision", "kind", "fell", "decisions", "t", "path_m"]
    eps = pick(rows)
    check = {"episodes": {k: list(v) for k, v in eps.items()}}
    for tag, (net, seed) in eps.items():
        per = {}
        for a in GIF_ARMS:
            row, fr, _ = render(a, net, seed, 3)
            log = ix[(a, net, seed)]
            check[f"{tag}_{a}"] = {"replay": {k: row[k] for k in keys}, "logged": {k: log[k] for k in keys},
                                   "match": all(row[k] == log[k] for k in keys)}
            per[a] = fr
        L = max(len(f) for f in per.values()) + 8
        comp = [np.concatenate([per[a][min(i, len(per[a]) - 1)] for a in GIF_ARMS], axis=1) for i in range(L)]
        name = f"lc4_4arms_{tag}_net{net}_seed{seed}"
        imageio.mimsave(os.path.join(FIG, name + ".gif"), comp, duration=0.12, loop=0)
        sel = np.linspace(0, L - 9, 6).astype(int)
        strip = np.concatenate([np.concatenate([per[a][min(i, len(per[a]) - 1)] for i in sel], axis=1) for a in GIF_ARMS], axis=0)
        Image.fromarray(strip).save(os.path.join(FIG, "frames", f"{name}_strip.png"))
        Image.fromarray(comp[L - 1]).save(os.path.join(FIG, "frames", f"{name}_end.png"))
        if tag == "improve":
            row, fr, cm = render("y_lc4", net, seed, 1, chase=True)
            log = ix[("y_lc4", net, seed)]
            check["improve_y_lc4_chase"] = {"replay": {k: row[k] for k in keys}, "logged": {k: log[k] for k in keys},
                                            "match": all(row[k] == log[k] for k in keys)}
            cm = np.abs(np.asarray(cm)) > 0.5
            start = 0
            for i in range(len(cm) - 5):                 # first turn bout of >= 5 decisions (>= 10 walker ticks)
                if cm[i:i + 5].all() and (i == 0 or not cm[i - 1]):
                    start = i; break
            lo, hi = max(0, start - 25), min(len(fr), start + 50)       # 1 s before to 2 s after onset
            win = fr[lo:hi]
            imageio.mimsave(os.path.join(FIG, f"lc4_turn_chase_net{net}_seed{seed}.gif"), win + [win[-1]] * 6, duration=0.08, loop=0)
            sel = np.linspace(0, len(win) - 1, 8).astype(int)
            Image.fromarray(np.concatenate([win[i] for i in sel], axis=0)).save(os.path.join(FIG, "frames", "turn_chase_strip.png"))
            check["turn_chase_window_decisions"] = [lo, hi, start]
    json.dump(check, open(os.path.join(D4, "replay_check.json"), "w"), indent=1)
    print(json.dumps({k: (c["match"] if isinstance(c, dict) and "match" in c else c) for k, c in check.items()}))


def main():
    os.makedirs(FIG, exist_ok=True)
    if "--gif-only" not in sys.argv:
        fig_step0(); fig_screening(); fig_outcomes()
    if "--no-gif" not in sys.argv:
        gifs()


if __name__ == "__main__":
    main()
