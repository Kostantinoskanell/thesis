"""L-C3 figures + GIFs.

  fig_outcomes_speed.png   outcome rates (95 % CI, 120 units) + speed and moving-collision hazard per arm
  fig_calibration.png      calibration curves: teacher speed vs forward-command scale; lc2 + gain speed vs g
  fig_screening.png        screening: speed vs fall % per candidate (teacher / e_lc2 references)
  fig_navchain.png         isolated walking under the navigator command chain: forward speed / yaw rate per command
  lc3_5arms_<tag>_net<k>_seed<s>.gif   teacher | original | L-C3 n (S3) | S2a [exploratory] | speed-matched teacher
  lc3_fullstack_net<k>_seed<s>.gif     L-C3 walker: top-down + chase camera
  frames/*.png             start / mid / end frames, chase strip, 4-arm strips
  replay_check.json        replays vs logged evaluation rows
GIF episodes (rule fixed in the pre-registration): 'avoid' = lowest seed (net 0 first, then 1, 2) where n_lc3 reaches
the goal and c_snn ends in a moving-obstacle collision; 'allfail' = lowest seed where b, c, n and g all fail.
Run: MUJOCO_GL=egl OMP_NUM_THREADS=1 .venv/bin/python scripts/lc3_figures.py [--no-gif] [--gif-only]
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
from lc3_core import ARM3_LABEL, ARMS3, D3, run_episode3, run_raw  # noqa: E402
from lc_figures import TopDown, hex_rgba, label, style  # noqa: E402

FIG = os.path.join(D3, "figures")
COL = {"b_teacher": "#f47230", "c_snn": "#00b894", "e_lc2": "#7b3fe4", "n_lc3": "#257de0", "g_tslow": "#b07c00",
       "x_s2a": "#e0257d"}
X_CKPT = {"x_s2a": os.path.join(ROOT, "assets/lc3/s2a_ppo_w2/lc3_ppo_w2_s{k}.pt")}   # exploratory arm (amendment 1)
TEXT, TEXT2 = "#191919", "#666666"
SHORT = {"b_teacher": "teacher", "c_snn": "t2c_sp (orig.)", "e_lc2": "LC2", "n_lc3": "LC3 n (S3)", "g_tslow": "teacher x0.874",
         "x_s2a": "S2a speed [expl.]"}
GIF_ARMS = ("b_teacher", "c_snn", "n_lc3", "g_tslow")          # pre-registered panels + selection rule
PANELS = ("b_teacher", "c_snn", "n_lc3", "x_s2a", "g_tslow")    # + the exploratory teacher-speed walker
BASE = 93000


LABEL = dict(ARM3_LABEL, n_lc3="(n) L-C3 chosen walker (S3, speed-weighted DAgger)")


def fig_outcomes():
    A = json.load(open(os.path.join(D3, "analysis_fullstack.json")))
    d = A["descriptive"]
    xp = os.path.join(D3, "analysis_exploratory.json")
    X = json.load(open(xp))["descriptive"] if os.path.exists(xp) else {}
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.4), gridspec_kw={"width_ratios": [1.6, 1]})
    metrics = [("success", "success"), ("coll_dynamic", "moving-obstacle\ncollision"), ("coll_static", "static\ncollision"),
               ("fall", "fall")]
    w = 0.16
    for j, a in enumerate(ARMS3):
        xs = np.arange(len(metrics)) + (j - 2) * (w + 0.01)
        m = [d[a][k]["mean"] for k, _ in metrics]
        lo = [d[a][k]["mean"] - d[a][k]["ci95"][0] for k, _ in metrics]
        hi = [d[a][k]["ci95"][1] - d[a][k]["mean"] for k, _ in metrics]
        ax1.bar(xs, m, w, color=COL[a], label=LABEL[a], yerr=[lo, hi], ecolor="#444444", capsize=2, error_kw=dict(lw=1))
        for x, v in zip(xs, m):
            ax1.text(x, v + 2.5, f"{v:.1f}", ha="center", fontsize=6.5, color=TEXT, rotation=90)
    ax1.set_xticks(range(len(metrics))); ax1.set_xticklabels([n for _, n in metrics], fontsize=9)
    ax1.set_ylabel("% of episodes (95 % CI, 120 units)", fontsize=9, color=TEXT2)
    ax1.set_ylim(0, 108); ax1.legend(frameon=False, fontsize=7.5, loc="upper right")
    ax1.set_title("Episode outcome (3000 episodes per arm, fresh seeds 93000–95999)", fontsize=10, color=TEXT)
    style(ax1)
    for a in ARMS3:
        x, y = d[a]["speed"], d[a]["hazard_dyn_100s"]
        ax2.errorbar(x["mean"], y["mean"], xerr=[[x["mean"] - x["ci95"][0]], [x["ci95"][1] - x["mean"]]],
                     yerr=[[y["mean"] - y["ci95"][0]], [y["ci95"][1] - y["mean"]]], fmt="o", color=COL[a], ms=7, capsize=3)
        ax2.annotate(f"{SHORT[a]}\n{d[a]['success']['mean']:.1f} % success", (x["mean"], y["mean"]),
                     xytext={"b_teacher": (-75, -30)}.get(a, (6, 4)),
                     textcoords="offset points", fontsize=7.5, color=TEXT)
    XC = {"x_s2a": ("#e0257d", "S2a PPO speed [expl.]"), "x_s1": ("#555555", "S1 gain [expl.]")}
    for a, (c, nm) in XC.items():
        if a not in X:
            continue
        x, y = X[a]["speed"], X[a]["hazard_dyn_100s"]
        ax2.errorbar(x["mean"], y["mean"], xerr=[[x["mean"] - x["ci95"][0]], [x["ci95"][1] - x["mean"]]],
                     yerr=[[y["mean"] - y["ci95"][0]], [y["ci95"][1] - y["mean"]]], fmt="s", mfc="white", color=c, ms=7, capsize=3)
        ax2.annotate(f"{nm}\n{X[a]['success']['mean']:.1f} % success", (x["mean"], y["mean"]),
                     xytext={"x_s1": (-95, 14)}.get(a, (6, -22)),
                     textcoords="offset points", fontsize=7.5, color=TEXT)
    ax2.set_xlabel("in-stack speed, m/s (Σ path / Σ time per unit)", fontsize=8.5, color=TEXT2)
    ax2.set_ylabel("moving-obstacle collisions per 100 s", fontsize=8.5, color=TEXT2)
    ax2.set_title("Speed vs per-second moving-collision hazard", fontsize=10, color=TEXT)
    style(ax2)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_outcomes_speed.png"), dpi=140); plt.close(fig)


def fig_calibration():
    C = json.load(open(os.path.join(D3, "calibration.json")))
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.8))
    t = C["teacher_scale"]
    ax = axs[0]
    ax.plot(t["grid"], t["speed"], "o-", color=COL["b_teacher"], label="teacher, forward command × s")
    ax.axhline(t["target_c_snn_speed"], color=COL["c_snn"], ls="--", label=f"original t2c_sp ({t['target_c_snn_speed']:.3f} m/s)")
    ax.axvline(t["s_star"], color=TEXT2, ls=":", label=f"s* = {t['s_star']:.3f}")
    ax.set_xlabel("forward-command scale s", fontsize=9, color=TEXT2); ax.set_ylabel("in-stack speed, m/s", fontsize=9, color=TEXT2)
    ax.set_title("Speed-matched teacher calibration (300 episodes per point)", fontsize=10, color=TEXT)
    ax.legend(frameon=False, fontsize=8); style(ax)
    ax = axs[1]
    for k in range(3):
        g = C["s1_gain"][str(k)]
        ax.plot(g["grid"], g["speed"], "o-", color=COL["e_lc2"], alpha=0.4 + 0.3 * k, label=f"lc2_s{k} + gain (g* = {g['g_star']:.3f})")
        ax.axhline(g["target_teacher_speed"], color=COL["b_teacher"], ls="--", alpha=0.4 + 0.3 * k, lw=1)
    ax.set_xlabel("forward-command input gain g", fontsize=9, color=TEXT2)
    ax.set_title("Candidate S1 calibration (100 episodes per point and net; dashed = teacher)", fontsize=10, color=TEXT)
    ax.legend(frameon=False, fontsize=8); style(ax)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_calibration.png"), dpi=140); plt.close(fig)


def fig_screening():
    ch = json.load(open(os.path.join(D3, "choice.json")))
    S = ch["screening_summary"]
    fig, ax = plt.subplots(figsize=(7, 4.2))
    cols = {"b_teacher": COL["b_teacher"], "e_lc2": COL["e_lc2"], "g_tslow": COL["g_tslow"]}
    for a, s in S.items():
        c = cols.get(a, COL["n_lc3"] if a == ch["chosen"] else "#9c9c9c")
        ax.plot(s["speed"], s["fall"], "o", color=c, ms=8)
        off = {"e_lc2": (-55, 8), "S3_dagger_sw": (6, -22), "S2b_ppo_w1": (-70, 6), "S2a_ppo_w2": (6, -24)}.get(a, (5, 3))
        ax.annotate(f"{a}\n{s['success']:.1f} % succ.", (s["speed"], s["fall"]), xytext=off, textcoords="offset points",
                    fontsize=7.5, color=TEXT)
    ax.axvline(S["b_teacher"]["speed"], color=COL["b_teacher"], ls="--", lw=1)
    ax.axhline(S["e_lc2"]["fall"] + 1.0, color=TEXT2, ls=":", lw=1, label="eligibility: fall ≤ LC2 + 1 pt")
    ax.set_xlabel("screening speed, m/s (600 episodes)", fontsize=9, color=TEXT2); ax.set_ylabel("fall %", fontsize=9, color=TEXT2)
    ax.set_title(f"Screening (seeds 90500+): chosen = {ch['chosen']}", fontsize=10, color=TEXT)
    ax.legend(frameon=False, fontsize=8); style(ax)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_screening.png"), dpi=140); plt.close(fig)


def fig_navchain():
    p = os.path.join(D3, "results", "navchain", "navchain_all_candidates.json")
    if not os.path.exists(p):
        return
    raw = json.load(open(p))
    fam = {"teacher": ["teacher"]}
    for nm, pat in (("t2c_sp", "t2c_sp_s"), ("LC2", "lc2_s"), ("S1 gain", "lc3_gain_s"), ("S2a PPO w2", "lc3_ppo_w2_s"),
                    ("S2b PPO w1", "lc3_ppo_w1_s"), ("S3 (= n_lc3)", "lc3_dsw_s")):
        fam[nm] = [k for k in raw if os.path.basename(k).startswith(pat)]
    fig, axs = plt.subplots(1, 2, figsize=(12, 3.8))
    cmap = {"teacher": COL["b_teacher"], "t2c_sp": COL["c_snn"], "LC2": COL["e_lc2"], "S3 (= n_lc3)": COL["n_lc3"],
            "S1 gain": "#9c9c9c", "S2a PPO w2": "#555555", "S2b PPO w1": "#bbbbbb"}
    for j, (met, cmds, ttl) in enumerate((("vx", ("forward", "left", "right"), "forward speed vx, m/s (commanded 0.6 / 0.3 / 0.3)"),
                                          ("wz", ("left", "right"), "|yaw rate|, rad/s (commanded 1.0)"))):
        ax = axs[j]
        n = len(fam)
        for i, (nm, ks) in enumerate(fam.items()):
            v = [np.mean([abs(raw[k][c][met]) for k in ks]) for c in cmds]
            xs = np.arange(len(cmds)) + (i - n / 2 + 0.5) * 0.8 / n
            ax.bar(xs, v, 0.8 / n, color=cmap[nm], label=nm)
            for x, y in zip(xs, v):
                ax.text(x, y + 0.01, f"{y:.2f}", ha="center", fontsize=5.5, rotation=90, color=TEXT)
        ax.set_xticks(range(len(cmds))); ax.set_xticklabels(cmds); ax.set_title(ttl, fontsize=9, color=TEXT); style(ax)
    axs[0].legend(frameon=False, fontsize=6.5, ncol=2)
    fig.suptitle("Isolated walking under the navigator command chain (no arena; mean over walker seeds; descriptive)",
                 fontsize=10, color=TEXT)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_navchain.png"), dpi=140); plt.close(fig)


def render(arm, net, seed, every, chase):
    frames, chase_fr, st = [], [], {}

    def cb(env, k):
        if "td" not in st:
            st["td"] = TopDown(env, 300, 300, hex_rgba(COL[arm]))
        if k % every == 0 or k == 1:
            img = label(st["td"](env), f"{SHORT[arm]}  t={env.t:4.1f}s")
            if chase:
                ch = env.bot.render(w=300, h=300, cam_dist=2.2, azimuth=135, elevation=-25)
                chase_fr.append(ch)
                img = np.concatenate([img, label(ch, f"chase camera  h={env.data.qpos[2]:.2f} m")], axis=1)
            frames.append(img)
        else:
            st["td"].trail.append(env.data.qpos[:2].copy())

    if arm in X_CKPT:
        row = run_raw("c_snn", net, seed, X_CKPT[arm], 1.0, False, cb, arm)
    else:
        row = run_episode3(arm, net, seed, frame_cb=cb)
    st["td"].close()
    gc.collect()
    return row, frames, chase_fr


def pick_episodes(rows):
    ix = {(r["arm"], r["net"], r["seed"]): r for r in rows}
    out = {}
    for n in range(3):
        for i in range(1000):
            s = BASE + 1000 * n + i
            R = {a: ix[(a, n, s)] for a in GIF_ARMS}
            if "avoid" not in out and R["n_lc3"]["reached"] and R["c_snn"]["kind"] == "dynamic":
                out["avoid"] = (n, s)
            if "allfail" not in out and not any(R[a]["reached"] for a in GIF_ARMS):
                out["allfail"] = (n, s)
        if len(out) == 2:
            break
    return out


def gifs():
    import imageio.v2 as imageio
    from PIL import Image
    rows = [json.loads(l) for l in open(os.path.join(D3, "results", "episodes.jsonl"))]
    xrows = [json.loads(l) for l in open(os.path.join(D3, "results", "episodes_exploratory.jsonl"))]
    ix = {(r["arm"], r["net"], r["seed"]): r for r in rows + xrows}
    os.makedirs(os.path.join(FIG, "frames"), exist_ok=True)
    keys = ["reached", "collision", "kind", "fell", "decisions", "t", "path_m"]
    eps = pick_episodes(rows)
    check = {"episodes": {k: list(v) for k, v in eps.items()}}
    for tag, (net, seed) in eps.items():
        per = {}
        for a in PANELS:
            row, fr, _ = render(a, net, seed, 3, chase=False)
            log = ix[(a, net, seed)]
            check[f"{tag}_{a}"] = {"replay": {k: row[k] for k in keys}, "logged": {k: log[k] for k in keys},
                                   "match": all(row[k] == log[k] for k in keys)}
            per[a] = fr
        L = max(len(f) for f in per.values()) + 8
        comp = [np.concatenate([per[a][min(i, len(per[a]) - 1)] for a in PANELS], axis=1) for i in range(L)]
        name = f"lc3_5arms_{tag}_net{net}_seed{seed}"
        imageio.mimsave(os.path.join(FIG, name + ".gif"), comp, duration=0.12, loop=0)
        for ft, i in (("start", 0), ("mid", L // 2), ("end", L - 1)):
            Image.fromarray(comp[i]).save(os.path.join(FIG, "frames", f"{name}_{ft}.png"))
        # strip: 6 evenly spaced frames per arm (rows = arms)
        sel = np.linspace(0, L - 9, 6).astype(int)
        strip = np.concatenate([np.concatenate([per[a][min(i, len(per[a]) - 1)] for i in sel], axis=1) for a in PANELS], axis=0)
        Image.fromarray(strip).save(os.path.join(FIG, "frames", f"{name}_strip.png"))
        if tag == "avoid":
            row, frames, ch = render("n_lc3", net, seed, 3, chase=True)
            log = ix[("n_lc3", net, seed)]
            check["avoid_n_lc3_chase"] = {"replay": {k: row[k] for k in keys}, "logged": {k: log[k] for k in keys},
                                          "match": all(row[k] == log[k] for k in keys)}
            imageio.mimsave(os.path.join(FIG, f"lc3_fullstack_net{net}_seed{seed}.gif"), frames + [frames[-1]] * 8,
                            duration=0.12, loop=0)
            sel = np.linspace(0, len(ch) - 1, 8).astype(int)
            Image.fromarray(np.concatenate([ch[i] for i in sel], axis=1)).save(os.path.join(FIG, "frames", "chase_strip.png"))
    json.dump(check, open(os.path.join(D3, "replay_check.json"), "w"), indent=1)
    print(json.dumps({k: (c["match"] if isinstance(c, dict) and "match" in c else c) for k, c in check.items()}))


def main():
    os.makedirs(FIG, exist_ok=True)
    if "--gif-only" not in sys.argv:
        fig_outcomes(); fig_calibration(); fig_screening(); fig_navchain()
    if "--no-gif" not in sys.argv:
        gifs()


if __name__ == "__main__":
    main()
