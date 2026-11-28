"""L9 phase-2 analysis (pre-registered comparisons; preregistration.json "phase2").

  fixed    -> results/phase2_fixed.md      (int-b weights / int16 state vs float, paired by seed x episode)
  device   -> results/phase2_device.md     (frozen memristive programming vs float)
  lbsev    -> lb_severity.json (+ sha256)  (severity rule on the screening set, BEFORE lb_eval)
  lb       -> results/phase2_lb.md         (Frozen vs ThreshAdapt vs gated under the chosen shifts)
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src")); sys.path.insert(0, os.path.join(ROOT, "scripts"))

import numpy as np

from l9_energy import energy_row
from l9_stats import fmt, holm, paired

A = os.path.join(ROOT, "archive", "L9_mujoco_spiking_walker")
R = os.path.join(A, "results", "phase2")
CHOICE = json.load(open(os.path.join(A, "phase2_choice.json")))["choice"] if os.path.exists(os.path.join(A, "phase2_choice.json")) else None


def load(p):
    return json.load(open(os.path.join(R, p)))


def seed_of(r):
    return int(r["name"].rsplit("_s", 1)[1]) if "_s" in r["name"] else 0


def nfalls(rs):
    return sum(e["fell"] for r in rs for e in r["episodes"]), sum(len(r["episodes"]) for r in rs)


def xy(rs):
    return float(np.nanmean([e["xy_err"] for r in rs for e in r["episodes"] if not e["fell"]]))


def e_mean(rs):
    rows = [energy_row(r) for r in rs]
    return float(np.mean([x["e_int8_regs_nj"] for x in rows]))


def fixed():
    res = load(f"fixed_{CHOICE}.json")
    g = defaultdict(list)
    for r in res:
        g[r["variant"]].append(r)
    for k in g:
        g[k].sort(key=seed_of)
    F = g[""]
    lines = [f"# Phase 2a — fixed point on the chosen walker `{CHOICE}` (held-out, 3 seeds × 140 episodes, paired with float)\n",
             "| variant | falls | Δ falls pts (95 % CI) [TOST ±5] | planar err | Δ planar err (95 % CI) [TOST ±0.03] | E int8 nJ | Holm p (falls) |",
             "|---|---|---|---|---|---|---|"]
    rows, ps = [], []
    for v in [k for k in g if k]:
        f = paired(g[v], F, "fell", margin=0.05)
        x = paired(g[v], F, "xy_err", margin=0.03)
        rows.append((v, f, x)); ps.append(f["p_perm"])
    adj = holm(ps) if ps else []
    fl, n = nfalls(F)
    lines.append(f"| float | {fl}/{n} | – | {xy(F):.3f} | – | {e_mean(F):.1f} | – |")
    out = {}
    for (v, f, x), p in zip(rows, adj):
        fl, n = nfalls(g[v])
        lines.append(f"| {v} | {fl}/{n} | {fmt(f, pct=True)} | {xy(g[v]):.3f} | {fmt(x)} | {e_mean(g[v]):.1f} | {p:.3g} |")
        out[v] = dict(falls=f, xy_err=x, p_holm=p)
    # MLPs
    m = load("fixed_mlps.json")
    gm = defaultdict(list)
    for r in m:
        arm = "teacher" if r["name"] == "teacher" else "mlp"
        gm[(arm, r["variant"])].append(r)
    for k in gm:
        gm[k].sort(key=seed_of)
    lines += ["\n## MLP baselines at int-b weights (closed loop)\n", "| policy | variant | falls | Δ falls pts | planar err | Δ planar err |",
              "|---|---|---|---|---|---|"]
    for arm in ("teacher", "mlp"):
        Fm = gm[(arm, "")]
        fl, n = nfalls(Fm)
        lines.append(f"| {arm} | float | {fl}/{n} | – | {xy(Fm):.3f} | – |")
        for v in ("q8", "q4"):
            if (arm, v) not in gm:
                continue
            f = paired(gm[(arm, v)], Fm, "fell", margin=0.05); x = paired(gm[(arm, v)], Fm, "xy_err", margin=0.03)
            fl, n = nfalls(gm[(arm, v)])
            lines.append(f"| {arm} | {v} | {fl}/{n} | {fmt(f, pct=True)} | {xy(gm[(arm, v)]):.3f} | {fmt(x)} |")
            out[f"{arm}_{v}"] = dict(falls=f, xy_err=x)
    txt = "\n".join(lines) + "\n"
    open(os.path.join(A, "results", "phase2_fixed.md"), "w").write(txt)
    json.dump(out, open(os.path.join(A, "results", "phase2_fixed.json"), "w"), indent=1)
    print(txt)


def device():
    res = load(f"device_{CHOICE}.json")
    F = sorted([r for r in load(f"fixed_{CHOICE}.json") if r["variant"] == ""], key=seed_of)
    g = defaultdict(list)
    for r in res:
        cfg, inst = r["variant"][4:].rsplit("@", 1)
        g[cfg].append((seed_of(r), int(inst), r))
    lines = [f"# Phase 2b — frozen memristive programming of every synaptic layer of `{CHOICE}` (held-out; 3 seeds × 2 device instances × 140 episodes)\n",
             "| device | falls | Δ falls pts (95 % CI) | planar err | Δ planar err (95 % CI) | Holm p (falls) |", "|---|---|---|---|---|---|"]
    fl, n = nfalls(F)
    lines.append(f"| float | {fl}/{n} | – | {xy(F):.3f} | – | – |")
    rows, ps = [], []
    for cfg, items in g.items():
        items.sort(key=lambda t: (t[0], t[1]))
        Ar = [t[2] for t in items]
        Br = [F[t[0]] for t in items]
        f = paired(Ar, Br, "fell"); x = paired(Ar, Br, "xy_err")
        rows.append((cfg, Ar, f, x)); ps.append(f["p_perm"])
    out = {}
    for (cfg, Ar, f, x), p in zip(rows, holm(ps)):
        fl, n = nfalls(Ar)
        lines.append(f"| {cfg} | {fl}/{n} | {fmt(f, pct=True)} | {xy(Ar):.3f} | {fmt(x)} | {p:.3g} |")
        out[cfg] = dict(falls=f, xy_err=x, p_holm=p)
    txt = "\n".join(lines) + "\n"
    open(os.path.join(A, "results", "phase2_device.md"), "w").write(txt)
    json.dump(out, open(os.path.join(A, "results", "phase2_device.json"), "w"), indent=1)
    print(txt)


FAMILY = lambda sh: "weak_leg_RL" if "weak_gain" in sh else ("payload" if "payload_kg" in sh else ("friction" if "friction" in sh else "none"))
LADDER = {"weak_leg_RL": ("weak_gain", [0.6, 0.45, 0.3, 0.2]), "payload": ("payload_kg", [4, 7, 10]),
          "friction": ("friction", [0.35, 0.25, 0.15])}


def lbsev():
    res = load("lb_screen.json")
    out = dict(rule="mildest ladder step with frozen fall rate >= 20 % on the screening set (3 seeds x 30 eps); else harshest",
               families={}, table={})
    for fam, (key, ladder) in LADDER.items():
        rates = {}
        for val in ladder:
            rs = [r for r in res if r["name"] != "teacher" and r["shift"].get(key) == val]
            tr = [r for r in res if r["name"] == "teacher" and r["shift"].get(key) == val]
            fl, n = nfalls(rs); tf, tn = nfalls(tr)
            rates[val] = dict(frozen=fl / n, teacher=tf / tn, n=n)
        chosen = next((v for v in ladder if rates[v]["frozen"] >= 0.20), ladder[-1])
        sh = next(r["shift"] for r in res if r["shift"].get(key) == chosen)
        out["families"][fam] = dict(value=chosen, shift=sh, frozen_rate=rates[chosen]["frozen"])
        out["table"][fam] = {str(k): v for k, v in rates.items()}
    p = os.path.join(A, "lb_severity.json")
    if os.path.exists(p):
        raise SystemExit(f"refusing to overwrite {p}")
    data = json.dumps(out, indent=1).encode()
    open(p, "wb").write(data)
    h = hashlib.sha256(data).hexdigest()
    open(p.replace(".json", ".sha256"), "w").write(f"{h}  lb_severity.json\n")
    print(json.dumps(out, indent=1)); print("sha256", h)


def lb():
    res = load("lb_eval.json")
    tch = load("lb_eval_teacher.json")
    g = defaultdict(list)
    for r in res:
        g[(FAMILY(r["shift"]), r["variant"])].append(r)
    for k in g:
        g[k].sort(key=seed_of)
    fams = ["none", "weak_leg_RL", "payload", "friction"]
    lines = [f"# Phase 2c — L-B shifts: Frozen vs ThreshAdapt (ta) vs efference-gated (tag), `{CHOICE}` (held-out, shift from step 0)\n",
             "| shift | teacher falls | Frozen falls | ta falls | tag falls | Δ falls ta − Frozen | Δ falls tag − Frozen | "
             "Frozen planar err | Δ planar ta | Δ planar tag |", "|---|---|---|---|---|---|---|---|---|---|"]
    tests, ps, keys = {}, [], []
    for fam in fams:
        if (fam, "") not in g:
            continue
        Fz = g[(fam, "")]
        row = {}
        for v in ("ta", "tag"):
            row[v] = dict(falls=paired(g[(fam, v)], Fz, "fell", margin=0.05), xy_err=paired(g[(fam, v)], Fz, "xy_err", margin=0.03))
            if fam != "none":
                ps.append(row[v]["falls"]["p_perm"]); keys.append((fam, v))
        tests[fam] = row
        tr = [r for r in tch if FAMILY(r["shift"]) == fam]
        tf = f"{nfalls(tr)[0]}/{nfalls(tr)[1]}" if tr else "–"
        f0, n0 = nfalls(Fz); f1, _ = nfalls(g[(fam, 'ta')]); f2, _ = nfalls(g[(fam, 'tag')])
        lines.append(f"| {fam} | {tf} | {f0}/{n0} | {f1}/{n0} | {f2}/{n0} | {fmt(row['ta']['falls'], pct=True)} | "
                     f"{fmt(row['tag']['falls'], pct=True)} | {xy(Fz):.3f} | {fmt(row['ta']['xy_err'])} | {fmt(row['tag']['xy_err'])} |")
    for (fam, v), p in zip(keys, holm(ps)):
        tests[fam][v]["falls"]["p_holm"] = p
    lines.append("\nHolm (6 tests on falls, shifted families): " + ", ".join(f"{f}/{v} p={tests[f][v]['falls']['p_holm']:.3g}" for f, v in keys))
    lines.append("≡ = TOST-equivalent (falls ±5 pts, planar ±0.03 m/s). Extra stats (gate closure, |Δθ|) in lb_eval.json `extra`.")
    gate = {f"{FAMILY(r['shift'])}/{r['variant']}/{r['name']}": r.get("extra") for r in res if r["variant"] in ("ta", "tag")}
    txt = "\n".join(lines) + "\n"
    open(os.path.join(A, "results", "phase2_lb.md"), "w").write(txt)
    json.dump(dict(tests=tests, gate=gate), open(os.path.join(A, "results", "phase2_lb.json"), "w"), indent=1)
    print(txt)


if __name__ == "__main__":
    {"fixed": fixed, "device": device, "lbsev": lbsev, "lb": lb}[sys.argv[1]]()
