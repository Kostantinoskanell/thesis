"""L9b analysis of the pre-registered comparisons (prereg_ppo/qat/gate_pe.json).

  ppo  <set>   PPO-fp vs distilled t2c_sp (C1-C3), descriptive vs teacher / L9 exploratory PPO
  qat  <set>   device-fine-tuned vs base under the same programming (H1-H4), 'survives' S, extras
  gate <set>   tagpe vs ta vs Frozen under the weak leg (G1-G3), descriptive shifts
set in {heldout, heldout_b}. Writes results/<name>_<set>.md/.json. Statistics: scripts/l9_stats.py.
"""
from __future__ import annotations

import json
import os
import sys
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src")); sys.path.insert(0, os.path.join(ROOT, "scripts"))

import numpy as np

from l9_analysis import is_trans, summary
from l9_stats import fmt, holm, paired
from nmc.locomotion.l9b_protocol import TASK_FAIL_XY

A = os.path.join(ROOT, "archive", "L9b_walker_followups")
R = os.path.join(A, "results")
L9R = os.path.join(ROOT, "archive", "L9_mujoco_spiking_walker", "results")


def load(p):
    return json.load(open(p))


def seed_of(r):
    return int(r["name"].split("_s")[-1].split("_")[0])


def add_taskfail(rs):
    for r in rs:
        for e in r["episodes"]:
            x = e["xy_err"]
            e["taskfail"] = float(bool(e["fell"]) or (x is not None and np.isfinite(x) and x > TASK_FAIL_XY))
    return rs


def nf(rs, key="fell"):
    return int(sum(e[key] for r in rs for e in r["episodes"])), sum(len(r["episodes"]) for r in rs)


def write(name, lines, out):
    txt = "\n".join(lines) + "\n"
    open(os.path.join(R, name + ".md"), "w").write(txt)
    json.dump(out, open(os.path.join(R, name + ".json"), "w"), indent=1)
    print(txt)


def srow(label, rs):
    s = summary(rs)
    return s, (f"| {label} | {s['falls']}/{s['n']} ({'/'.join(map(str, s['falls_per_seed']))}) | {s['xy_err']:.3f} | {s['wz_err']:.3f} | "
               f"{s['height']:.3f} | {s['cot']:.3f} | {s['power']:.0f} | {s['jitter']:.3f} | {s['td_min_foot']:.2f} | "
               f"{s['e_int8_regs_nj']:.1f} ({s['e_int8_regs_nj_range'][0]:.1f}–{s['e_int8_regs_nj_range'][1]:.1f}) |")


HDR = ["| policy | falls (per seed) | planar err m/s | yaw err rad/s | height m | CoT (transl.) | P W | jitter | min-foot Hz | E int8 nJ |",
       "|---|---|---|---|---|---|---|---|---|---|"]


# --------------------------------------------------------------------------------- PPO
def ppo(S):
    base = sorted([r for r in load(os.path.join(R, "heldout", f"base_dev_{S}.json")) if r["variant"] == ""], key=seed_of)
    P = sorted(load(os.path.join(R, "heldout", f"ppofp_{S}.json")), key=seed_of)
    tch = load(os.path.join(R, "heldout", f"teacher_{S}.json")) if S == "heldout_b" else \
        load(os.path.join(L9R, "heldout", "walk_ho_teacher.json"))
    lines = [f"# Follow-up 1 — pre-registered PPO + fall penalty vs distilled `t2c_sp` ({S}; 3 seeds × 140 episodes)\n"] + HDR
    out = {"summary": {}}
    for lab, rs in (("teacher", tch), ("distilled t2c_sp", base), ("PPO-fp (final iterate)", P)):
        s, row = srow(lab, rs); lines.append(row); out["summary"][lab] = s
    l9p = os.path.join(R, "heldout", f"ppo_l9_{S}.json")
    L9P = sorted(load(l9p), key=seed_of) if os.path.exists(l9p) else None
    if L9P:
        s, row = srow("L9 exploratory PPO (no fall penalty, 300×128)", L9P); lines.append(row); out["summary"]["l9_ppo"] = s
    c1 = paired(P, base, "cot_mech", cond=is_trans)
    c2 = paired(P, base, "fell")
    c3 = paired(P, base, "xy_err")
    ok1, ok2, ok3 = c1["ci95"][1] < 0, c2["ci95"][1] <= 0.02, c3["ci95"][1] <= 0.010
    extra = dict(wz_err=paired(P, base, "wz_err"), jitter=paired(P, base, "action_jitter"),
                 height=paired(P, base, "height_mean"))
    tc = out["summary"]["teacher"]["cot"]
    vs_t = paired(P, tch, "cot_mech", cond=is_trans, margin=0.10 * tc)
    lines += ["\n## Pre-registered criteria (PPO-fp − distilled, paired by seed × episode; 95 % CI)\n",
              "| criterion | Δ (95 % CI) | rule | pass |", "|---|---|---|---|",
              f"| C1 CoT (transl.) | {fmt(c1)} | upper < 0 | {'yes' if ok1 else '**no**'} |",
              f"| C2 falls (pts) | {fmt(c2, pct=True)} | upper ≤ +2 pts | {'yes' if ok2 else '**no**'} |",
              f"| C3 planar err (m/s) | {fmt(c3)} | upper ≤ +0.010 | {'yes' if ok3 else '**no**'} |",
              f"\n**Verdict ({S}): {'SUCCESS' if (ok1 and ok2 and ok3) else 'NOT MET'}** (intersection-union; per-seed Δ CoT "
              f"{', '.join(f'{x:+.3f}' for x in c1['per_seed'])}; per-seed Δ planar {', '.join(f'{x:+.3f}' for x in c3['per_seed'])})\n",
              "## Descriptive\n", "| metric | Δ PPO-fp − distilled (95 % CI) |", "|---|---|"]
    for k, v in extra.items():
        lines.append(f"| {k} | {fmt(v)} |")
    lines.append(f"| CoT vs teacher [TOST ±10 %] | {fmt(vs_t)} |")
    if L9P:
        d = paired(P, L9P, "fell"); dc = paired(P, L9P, "cot_mech", cond=is_trans); dx = paired(P, L9P, "xy_err")
        lines += [f"| falls vs L9 exploratory PPO | {fmt(d, pct=True)} |", f"| CoT vs L9 exploratory PPO | {fmt(dc)} |",
                  f"| planar err vs L9 exploratory PPO | {fmt(dx)} |"]
        out["vs_l9_ppo"] = dict(falls=d, cot=dc, xy_err=dx)
    # where are the falls
    fl = defaultdict(int)
    for r in P:
        for e in r["episodes"]:
            if e["fell"]:
                fl[e["tag"]] += 1
    lines.append(f"\nPPO-fp falls by command: {dict(fl) or 'none'}")
    out.update(C1=c1, C2=c2, C3=c3, verdict=bool(ok1 and ok2 and ok3), passes=[ok1, ok2, ok3], extra=extra, cot_vs_teacher=vs_t)
    write(f"ppo_{S}", lines, out)


# --------------------------------------------------------------------------------- QAT
DEVS = ["L16", "L16 s2 d5", "L32", "L32 s2 d5"]
HYP = [("H1", "dq16", "L16"), ("H2", "dq16", "L16 s2 d5"), ("H3", "dq32", "L32"), ("H4", "dq32", "L32 s2 d5")]


def group(rs):
    g = defaultdict(list)
    for r in rs:
        v = r["variant"]
        if v == "":
            cfg, inst = "float", 0
        else:
            cfg, inst = v[4:].rsplit("@", 1)
        g[cfg].append((seed_of(r), int(inst), r))
    for k in g:
        g[k].sort(key=lambda t: (t[0], t[1]))
    return g


def qat(S):
    base = group(add_taskfail(load(os.path.join(R, "heldout", f"base_dev_{S}.json"))))
    arms = {a: group(add_taskfail(load(os.path.join(R, "heldout", f"{a}_dev_{S}.json")))) for a in ("dq16", "dq32")}
    F = [t[2] for t in base["float"]]
    lines = [f"# Follow-up 2 — device-aware fine-tuning ({S}; 3 seeds × 140 episodes × instances)\n",
             "| policy | device | units | falls | task failures | planar err (survived) | E int8 nJ |", "|---|---|---|---|---|---|---|"]
    from l9_energy import energy_row
    for lab, g in (("base t2c_sp", base), ("dq16", arms["dq16"]), ("dq32", arms["dq32"])):
        for cfg in ["float", "L64", "L32", "L32 s2 d5", "L16", "L16 s2 d5", "L8"]:
            if cfg not in g:
                continue
            rs = [t[2] for t in g[cfg]]
            f, n = nf(rs); tf, _ = nf(rs, "taskfail")
            xy = np.nanmean([e["xy_err"] for r in rs for e in r["episodes"] if not e["fell"]])
            en = np.mean([energy_row(r)["e_int8_regs_nj"] for r in rs])
            lines.append(f"| {lab} | {cfg} | {len(rs)} | {f}/{n} ({100*f/n:.1f} %) | {tf}/{n} ({100*tf/n:.1f} %) | {xy:.3f} | {en:.1f} |")
    out = {}
    tests, ps = [], []
    for h, arm, cfg in HYP:
        a_items, b_items = arms[arm][cfg], base[cfg]
        assert [(t[0], t[1]) for t in a_items] == [(t[0], t[1]) for t in b_items]
        Ar, Br = [t[2] for t in a_items], [t[2] for t in b_items]
        d = dict(falls=paired(Ar, Br, "fell"), taskfail=paired(Ar, Br, "taskfail"), xy_err=paired(Ar, Br, "xy_err"))
        tests.append((h, arm, cfg, d)); ps.append(d["falls"]["p_perm"])
    adj = holm(ps)
    lines += ["\n## Pre-registered H1–H4: fine-tuned − base under the SAME programming (paired by seed × chip × episode)\n",
              "| H | arm | device | Δ falls pts (95 % CI) | Holm p | holds | Δ task failure pts | Δ planar err (both survived) |",
              "|---|---|---|---|---|---|---|---|"]
    for (h, arm, cfg, d), p in zip(tests, adj):
        ok = d["falls"]["ci95"][1] < 0 and p < 0.05
        lines.append(f"| {h} | {arm} | {cfg} | {fmt(d['falls'], pct=True)} | {p:.3g} | {'yes' if ok else '**no**'} | "
                     f"{fmt(d['taskfail'], pct=True)} | {fmt(d['xy_err'])} |")
        out[h] = dict(arm=arm, device=cfg, **d, p_holm=p, holds=bool(ok))
    lines += ["\n## 'Survives' (descriptive): fine-tuned under programming − FLOAT un-fine-tuned walker\n",
              "| arm | device | Δ falls pts (95 % CI) [≤ +5] | Δ task failure pts | Δ planar err (95 % CI) [≤ +0.03] | survives |",
              "|---|---|---|---|---|---|"]
    out["survives"] = {}
    for arm in ("dq16", "dq32"):
        for cfg in ["float"] + DEVS + ["L8", "L64"]:
            if cfg not in arms[arm]:
                continue
            items = arms[arm][cfg]
            Ar = [t[2] for t in items]; Br = [F[t[0]] for t in items]
            f = paired(Ar, Br, "fell"); tf = paired(Ar, Br, "taskfail"); x = paired(Ar, Br, "xy_err")
            sv = f["ci95"][1] <= 0.05 and x["ci95"][1] <= 0.03
            lines.append(f"| {arm} | {cfg} | {fmt(f, pct=True)} | {fmt(tf, pct=True)} | {fmt(x)} | {'yes' if sv else 'no'} |")
            out["survives"][f"{arm}|{cfg}"] = dict(falls=f, taskfail=tf, xy_err=x, survives=bool(sv))
    # per-seed falls under the target device
    lines.append("\nPer-seed falls (base → fine-tuned), summed over chips:")
    for h, arm, cfg, d in tests:
        per = []
        for k in range(3):
            fb = sum(e["fell"] for t in base[cfg] if t[0] == k for e in t[2]["episodes"])
            fa = sum(e["fell"] for t in arms[arm][cfg] if t[0] == k for e in t[2]["episodes"])
            per.append(f"s{k} {fb}→{fa}")
        lines.append(f"* {h} {arm} @ {cfg}: " + ", ".join(per))
    write(f"qat_{S}", lines, out)


def qat_r2(S):
    base = group(add_taskfail(load(os.path.join(R, "heldout", f"base_dev_{S}.json"))))
    d1 = group(add_taskfail(load(os.path.join(R, "heldout", f"dq16_dev_{S}.json"))))
    d2 = group(add_taskfail(load(os.path.join(R, "heldout", f"dq16r2_dev_{S}.json"))))
    F = [t[2] for t in base["float"]]
    lines = [f"# Follow-up 2b — second device-DAgger round (dq16r2) vs dq16 ({S})\n",
             "| device | base falls | dq16 falls | dq16r2 falls | dq16r2 task failures | dq16r2 planar err |", "|---|---|---|---|---|---|"]
    for cfg in ["float", "L64", "L32", "L32 s2 d5", "L16", "L16 s2 d5", "L8"]:
        c = [nf([t[2] for t in g[cfg]]) for g in (base, d1, d2)]
        tf = nf([t[2] for t in d2[cfg]], "taskfail")
        xy = np.nanmean([e["xy_err"] for t in d2[cfg] for e in t[2]["episodes"] if not e["fell"]])
        lines.append(f"| {cfg} | " + " | ".join(f"{a}/{b} ({100*a/b:.1f} %)" for a, b in c) + f" | {tf[0]}/{tf[1]} | {xy:.3f} |")
    out, tests, ps = {}, [], []
    for h, cfg in (("R1", "L16 s2 d5"), ("R2", "L16")):
        Ar, Br = [t[2] for t in d2[cfg]], [t[2] for t in d1[cfg]]
        d = dict(falls=paired(Ar, Br, "fell"), taskfail=paired(Ar, Br, "taskfail"), xy_err=paired(Ar, Br, "xy_err"))
        tests.append((h, cfg, d)); ps.append(d["falls"]["p_perm"])
    lines += ["\n## Pre-registered R1–R2 (dq16r2 − dq16, same chips)\n", "| H | device | Δ falls pts | Holm p | holds | Δ task failure | Δ planar err |",
              "|---|---|---|---|---|---|---|"]
    for (h, cfg, d), p in zip(tests, holm(ps)):
        ok = d["falls"]["ci95"][1] < 0 and p < 0.05
        lines.append(f"| {h} | {cfg} | {fmt(d['falls'], pct=True)} | {p:.3g} | {'yes' if ok else '**no**'} | {fmt(d['taskfail'], pct=True)} | {fmt(d['xy_err'])} |")
        out[h] = dict(device=cfg, **d, p_holm=p, holds=bool(ok))
    lines += ["\n## 'Survives' (dq16r2 under programming − float base)\n", "| device | Δ falls pts [≤ +5] | Δ planar err [≤ +0.03] | survives |", "|---|---|---|---|"]
    for cfg in ["float", "L16", "L16 s2 d5", "L32", "L32 s2 d5"]:
        Ar = [t[2] for t in d2[cfg]]; Br = [F[t[0]] for t in d2[cfg]]
        f = paired(Ar, Br, "fell"); x = paired(Ar, Br, "xy_err")
        sv = f["ci95"][1] <= 0.05 and x["ci95"][1] <= 0.03
        lines.append(f"| {cfg} | {fmt(f, pct=True)} | {fmt(x)} | {'yes' if sv else 'no'} |")
        out[f"survives|{cfg}"] = dict(falls=f, xy_err=x, survives=bool(sv))
    write(f"qat_r2_{S}", lines, out)


# --------------------------------------------------------------------------------- gate
def fam(sh):
    return "weak_leg_RL" if "weak_gain" in sh else ("payload" if "payload_kg" in sh else ("friction" if "friction" in sh else "none"))


def gate(S):
    rs = load(os.path.join(R, "gate", f"gate_{S}.json"))
    g = defaultdict(list)
    for r in rs:
        g[(fam(r["shift"]), r["variant"])].append(r)
    for k in g:
        g[k].sort(key=seed_of)
    V = ["", "ta", "tag", "tagfa", "tagld", "tagpe"]
    lines = [f"# Follow-up 3 — gate signals under L-B shifts ({S}; 3 seeds × 140 episodes)\n",
             "| shift | " + " | ".join((v or "Frozen") + " falls" for v in V) + " | closure tagpe | closure tagfa | closure tagld |",
             "|" + "---|" * (len(V) + 4)]
    out = {}
    for fm in ("none", "weak_leg_RL", "payload", "friction"):
        if (fm, "") not in g:
            continue
        cells = [f"{nf(g[(fm, v)])[0]}/{nf(g[(fm, v)])[1]}" if (fm, v) in g else "–" for v in V]
        cl = [np.mean([r["extra"]["gate_closed_mean"] for r in g[(fm, v)]]) if (fm, v) in g else float("nan") for v in ("tagpe", "tagfa", "tagld")]
        lines.append(f"| {fm} | " + " | ".join(cells) + " | " + " | ".join(f"{100*c:.1f} %" for c in cl) + " |")
    W = "weak_leg_RL"
    g1 = paired(g[(W, "tagpe")], g[(W, "ta")], "fell")
    g2 = paired(g[(W, "tagpe")], g[(W, "")], "fell")
    ok1, ok2 = g1["ci95"][1] < 0, g2["ci95"][1] <= 0.05
    g3a = paired(g[("none", "tagpe")], g[("none", "")], "xy_err"); g3b = paired(g[("none", "tagpe")], g[("none", "ta")], "xy_err")
    lines += ["\n## Pre-registered G1–G3 (prereg_gate_pe.json)\n", "| test | Δ (95 % CI) | rule | pass |", "|---|---|---|---|",
              f"| G1 falls tagpe − ta (weak leg) | {fmt(g1, pct=True)} | upper < 0 | {'yes' if ok1 else '**no**'} |",
              f"| G2 falls tagpe − Frozen (weak leg) | {fmt(g2, pct=True)} | upper ≤ +5 pts | {'yes' if ok2 else '**no**'} |",
              f"| G3 planar err tagpe − Frozen (no shift) | {fmt(g3a)} | reported | – |",
              f"| G3 planar err tagpe − ta (no shift) | {fmt(g3b)} | reported | – |",
              f"\n**Verdict ({S}): {'gate WORKS' if ok1 and ok2 else ('reduces harm (G1 only)' if ok1 else 'NOT MET')}**\n",
              "## Descriptive (no test): Δ falls vs Frozen per shift\n", "| shift | ta | tagpe | tagfa | tagld |", "|---|---|---|---|---|"]
    out.update(G1=g1, G2=g2, G3_vs_frozen=g3a, G3_vs_ta=g3b, verdict=dict(G1=bool(ok1), G2=bool(ok2)))
    for fm in ("none", "weak_leg_RL", "payload", "friction"):
        if (fm, "") not in g:
            continue
        cells = [fmt(paired(g[(fm, v)], g[(fm, "")], "fell"), pct=True) if (fm, v) in g else "–" for v in ("ta", "tagpe", "tagfa", "tagld")]
        lines.append(f"| {fm} | " + " | ".join(cells) + " |")
    write(f"gate_{S}", lines, out)


if __name__ == "__main__":
    {"ppo": ppo, "qat": qat, "qat_r2": qat_r2, "gate": gate}[sys.argv[1]](sys.argv[2])
