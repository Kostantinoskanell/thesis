"""L9c analysis of the pre-registered comparisons (prereg_l9c_wv.json, prereg_l9c_ppo.json).

  wv  [set]   write-verify k = 0/1/3: W1-W4 (Holm), E (TOST vs noise-free), S (survives), descriptive
  ppo [set]   device-in-the-loop PPO: P1-P2 (Holm), P3, descriptive
set defaults to heldout_c. Writes archive/L9c_device_walker/results/<name>_<set>.md/.json.
Statistics: scripts/l9_stats.py (unchanged); helpers from scripts/l9b_analysis.py / l9_analysis.py.
"""
from __future__ import annotations

import json
import os
import sys
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src")); sys.path.insert(0, os.path.join(ROOT, "scripts"))

import numpy as np

from l9_analysis import is_trans
from l9_energy import energy_row
from l9_stats import fmt, holm, paired
from nmc.locomotion.l9b_protocol import TASK_FAIL_XY

A = os.path.join(ROOT, "archive", "L9c_device_walker")
R = os.path.join(A, "results")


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


def parse_variant(v):
    """'' -> ('float', 0, 0); 'dev:L16@0' -> ('L16', 0, 0); 'devwv:L16 s2 d5 k3@2' -> ('L16 s2 d5', 3, 2)."""
    if v == "":
        return "float", 0, 0
    if v.startswith("devwv:"):
        body, inst = v[6:].rsplit("@", 1)
        cfg, k = body.rsplit(" k", 1)
        return cfg, int(k), int(inst)
    if v.startswith("dev:"):
        cfg, inst = v[4:].rsplit("@", 1)
        return cfg, 0, int(inst)
    raise ValueError(v)


def group(rs):
    """(cfg, k) -> sorted list of (seed, inst, result)."""
    g = defaultdict(list)
    for r in rs:
        cfg, k, inst = parse_variant(r["variant"])
        g[(cfg, k)].append((seed_of(r), inst, r))
    for key in g:
        g[key].sort(key=lambda t: (t[0], t[1]))
    return g


def items(g, cfg, k):
    return [t[2] for t in g[(cfg, k)]]


def keys(g, cfg, k):
    return [(t[0], t[1]) for t in g[(cfg, k)]]


def cell(rs):
    eps = [e for r in rs for e in r["episodes"]]
    n = len(eps)
    f = int(sum(e["fell"] for e in eps)); tf = int(sum(e["taskfail"] for e in eps))
    ok = [e for e in eps if not e["fell"]]
    tr = [e for e in ok if is_trans(e)]
    en = [energy_row(r)["e_int8_regs_nj"] for r in rs]
    return dict(n=n, falls=f, fall_rate=f / n, taskfail=tf, taskfail_rate=tf / n,
                falls_per_seed=[int(sum(e["fell"] for r in rs if seed_of(r) == s for e in r["episodes"])) for s in range(3)],
                xy_err=float(np.nanmean([e["xy_err"] for e in ok])) if ok else float("nan"),
                wz_err=float(np.nanmean([e["wz_err"] for e in ok])) if ok else float("nan"),
                height=float(np.mean([e["height_mean"] for e in eps])),
                cot=float(np.mean([e["cot_mech"] for e in tr])) if tr else float("nan"),
                td_min_foot=float(np.min(np.mean([e["touchdown_hz"] for e in tr], 0))) if tr else float("nan"),
                e_nj=float(np.mean(en)), e_nj_range=[float(min(en)), float(max(en))])


def unit_boot(a, b, seed=0, n=10_000):
    """Paired difference of per-unit scalars (e.g. nJ per (seed, chip) job); bootstrap over units."""
    d = np.asarray(a) - np.asarray(b)
    rng = np.random.default_rng(seed)
    bs = np.array([d[rng.integers(0, d.size, d.size)].mean() for _ in range(n)])
    return dict(est=float(d.mean()), ci95=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))])


def fp(p):
    """Holm p; 0 from 20,000 sign flips means < 5e-5 (resolution) times the Holm factor."""
    return "< 2e-4" if p == 0 else f"{p:.2g}"


def fmtu(d):
    return f"{d['est']:+.1f} [{d['ci95'][0]:+.1f}, {d['ci95'][1]:+.1f}]"


def write(name, lines, out):
    txt = "\n".join(lines) + "\n"
    open(os.path.join(R, name + ".md"), "w").write(txt)
    json.dump(out, open(os.path.join(R, name + ".json"), "w"), indent=1)
    print(txt)


def row(label, cfg, kk, c, extra=""):
    return (f"| {label} | {cfg} | {kk} | {c['falls']}/{c['n']} ({100*c['fall_rate']:.1f} %) | "
            f"{c['taskfail']}/{c['n']} ({100*c['taskfail_rate']:.1f} %) | {c['xy_err']:.3f} | {c['wz_err']:.3f} | "
            f"{c['height']:.3f} | {c['cot']:.3f} | {c['td_min_foot']:.2f} | {c['e_nj']:.1f} |{extra}")


HDR = ["| policy | device | k | falls | task failures | planar err (survived) | yaw err | height m | CoT (transl.) | min-foot Hz | E int8 nJ |",
       "|---|---|---|---|---|---|---|---|---|---|---|"]

LAB = dict(base="base t2c_sp (L9)", dq16="dq16 (L9b)", dq32="dq32 (L9b)", dq16r2="dq16r2 (L9b, descr.)",
           dppo16="dPPO16 (L9c)", cppo16="cPPO16 (L9c control)")


# ------------------------------------------------------------------------------------------------ WV
WHYP = [("W1", "dq16", "L16 s2 d5"), ("W2", "dq32", "L32 s2 d5"), ("W3", "base", "L32 s2 d5"), ("W4", "base", "L16 s2 d5")]
EHYP = [("E-dq16", "dq16", "L16 s2 d5", "L16"), ("E-dq32", "dq32", "L32 s2 d5", "L32"), ("E-base", "base", "L32 s2 d5", "L32")]


def wv(S="heldout_c"):
    G = {a: group(add_taskfail(load(os.path.join(R, S, f"wv_{a}_{S}.json")))) for a in ("base", "dq16", "dq32", "dq16r2")
         if os.path.exists(os.path.join(R, S, f"wv_{a}_{S}.json"))}
    F = items(G["base"], "float", 0)                       # float base, one per seed
    out = dict(cells={}, overhead={})
    lines = [f"# L9c experiment 1 — write-verify programming ({S}; 3 seeds × 140 episodes × chips)\n"] + HDR
    for a, g in G.items():
        for cfg, kk in [("float", 0), ("L32", 0), ("L16", 0)] + [(c, k) for c in ("L32 s2 d5", "L16 s2 d5") for k in (0, 1, 3)]:
            if (cfg, kk) not in g:
                continue
            c = cell(items(g, cfg, kk)); out["cells"][f"{a}|{cfg}|k{kk}"] = c
            lines.append(row(LAB[a], cfg, kk if "s2" in cfg else "–", c))
    # programming overhead
    lines += ["\n## Programming overhead (one-time, per programming of all 4 synaptic layers)\n",
              "| device | k | devices failing verify after pass 0 / 1 / 2 / 3 | attempts per device |", "|---|---|---|---|"]
    for cfg in ("L16 s2 d5", "L32 s2 d5"):
        for kk in (0, 1, 3):
            ex = [r["extra"] for r in items(G["base"], cfg, kk)]
            ff = np.mean([e["wv_fail_frac_after_pass"] for e in ex], 0)
            at = float(np.mean([e["wv_attempts_per_device"] for e in ex]))
            out["overhead"][f"{cfg}|k{kk}"] = dict(fail_after_pass=ff.tolist(), attempts=at)
            lines.append(f"| {cfg} | {kk} | {' / '.join(f'{100*x:.2f} %' for x in ff)} | {at:.3f} |")
    # W1-W4
    tests, ps = [], []
    for h, a, cfg in WHYP:
        assert keys(G[a], cfg, 3) == keys(G[a], cfg, 0)
        A3, A0 = items(G[a], cfg, 3), items(G[a], cfg, 0)
        d = dict(falls=paired(A3, A0, "fell"), taskfail=paired(A3, A0, "taskfail", both_survive=False), xy_err=paired(A3, A0, "xy_err"),
                 cot=paired(A3, A0, "cot_mech", cond=is_trans),
                 e_nj=unit_boot([energy_row(r)["e_int8_regs_nj"] for r in A3], [energy_row(r)["e_int8_regs_nj"] for r in A0]))
        tests.append((h, a, cfg, d)); ps.append(d["falls"]["p_perm"])
    adj = holm(ps)
    lines += ["\n## Pre-registered W1–W4: k = 3 − k = 0 under the same chips (paired by seed × chip × episode)\n",
              "| H | policy | device | falls k0 → k3 | Δ falls pts (95 % CI) | Holm p | holds | Δ task failure pts | Δ planar err (both survived) | Δ CoT | Δ nJ/step |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
    out["W"] = {}
    for (h, a, cfg, d), p in zip(tests, adj):
        ok = d["falls"]["ci95"][1] < 0 and p < 0.05
        c0, c3 = out["cells"][f"{a}|{cfg}|k0"], out["cells"][f"{a}|{cfg}|k3"]
        lines.append(f"| {h} | {LAB[a]} | {cfg} | {100*c0['fall_rate']:.1f} → {100*c3['fall_rate']:.1f} % | {fmt(d['falls'], pct=True)} | "
                     f"{fp(p)} | {'**yes**' if ok else '**no**'} | {fmt(d['taskfail'], pct=True)} | {fmt(d['xy_err'])} | "
                     f"{fmt(d['cot'])} | {fmtu(d['e_nj'])} |")
        out["W"][h] = dict(policy=a, device=cfg, **d, p_holm=p, holds=bool(ok))
    # dose-response (descriptive)
    lines += ["\n## Dose-response (descriptive): Δ falls pts, k1 − k0 and k3 − k1\n",
              "| policy | device | k1 − k0 | k3 − k1 |", "|---|---|---|---|"]
    out["dose"] = {}
    for a in G:
        for cfg in ("L16 s2 d5", "L32 s2 d5"):
            d10 = paired(items(G[a], cfg, 1), items(G[a], cfg, 0), "fell")
            d31 = paired(items(G[a], cfg, 3), items(G[a], cfg, 1), "fell")
            out["dose"][f"{a}|{cfg}"] = dict(k1_k0=d10, k3_k1=d31)
            lines.append(f"| {LAB[a]} | {cfg} | {fmt(d10, pct=True)} | {fmt(d31, pct=True)} |")
    # E: equivalence to noise-free programming at own grid
    lines += ["\n## Pre-registered E (secondary): k3 on noisy chips − noise-free programming, same seed (TOST ±5 pts on falls)\n",
              "| test | policy | noisy k3 vs noise-free | Δ falls pts (95 % CI) | 90 % CI | equivalent (±5) | Δ task failure | Δ planar err |",
              "|---|---|---|---|---|---|---|---|"]
    out["E"] = {}
    for h, a, noisy, clean in EHYP:
        A3 = items(G[a], noisy, 3)
        cl = {seed_of(r): r for r in items(G[a], clean, 0)}
        B = [cl[seed_of(r)] for r in A3]
        f = paired(A3, B, "fell", margin=0.05); tf = paired(A3, B, "taskfail", both_survive=False); x = paired(A3, B, "xy_err")
        lines.append(f"| {h} | {LAB[a]} | {noisy} k3 vs {clean} | {fmt(f, pct=True)} | [{100*f['ci90'][0]:+.1f}, {100*f['ci90'][1]:+.1f}] | "
                     f"{'**yes**' if f['tost_equivalent'] else '**no**'} | {fmt(tf, pct=True)} | {fmt(x)} |")
        out["E"][h] = dict(policy=a, noisy=noisy, clean=clean, falls=f, taskfail=tf, xy_err=x, equivalent=f["tost_equivalent"])
    # S: survives vs float base
    lines += ["\n## Pre-registered S (secondary): under programming − FLOAT base walker (falls upper ≤ +5 pts AND planar upper ≤ +0.03 m/s)\n",
              "| policy | device | k | Δ falls pts (95 % CI) | Δ task failure pts | Δ planar err (95 % CI) | survives |", "|---|---|---|---|---|---|---|"]
    out["S"] = {}
    for a in ("base", "dq16", "dq32", "dq16r2"):
        if a not in G:
            continue
        for cfg, kk in [("L16", 0), ("L32", 0), ("L16 s2 d5", 0), ("L16 s2 d5", 3), ("L32 s2 d5", 0), ("L32 s2 d5", 3), ("float", 0)]:
            Ar = items(G[a], cfg, kk); Br = [F[seed_of(r)] for r in Ar]
            if a == "base" and cfg == "float":
                continue
            f = paired(Ar, Br, "fell"); tf = paired(Ar, Br, "taskfail", both_survive=False); x = paired(Ar, Br, "xy_err")
            sv = f["ci95"][1] <= 0.05 and x["ci95"][1] <= 0.03
            pre = "s2" in cfg and kk == 3 and a != "dq16r2"
            lines.append(f"| {LAB[a]} | {cfg} | {kk if 's2' in cfg else '–'}{'' if pre else ' (descr.)'} | {fmt(f, pct=True)} | {fmt(tf, pct=True)} | "
                         f"{fmt(x)} | {('**yes**' if sv else 'no')} |")
            out["S"][f"{a}|{cfg}|k{kk}"] = dict(falls=f, taskfail=tf, xy_err=x, survives=bool(sv), preregistered=bool(pre))
    # per-seed and per-chip falls under W cells
    lines.append("\nPer-seed falls k0 → k3 (summed over 5 chips):")
    for h, a, cfg, d in tests:
        per = []
        for s in range(3):
            f0 = sum(e["fell"] for t in G[a][(cfg, 0)] if t[0] == s for e in t[2]["episodes"])
            f3 = sum(e["fell"] for t in G[a][(cfg, 3)] if t[0] == s for e in t[2]["episodes"])
            per.append(f"s{s} {f0}→{f3}")
        chips0 = [sum(e["fell"] for e in t[2]["episodes"]) for t in G[a][(cfg, 0)]]
        chips3 = [sum(e["fell"] for e in t[2]["episodes"]) for t in G[a][(cfg, 3)]]
        lines.append(f"* {h} {LAB[a]} @ {cfg}: " + ", ".join(per) + f"; per (seed, chip) /140: k0 median {np.median(chips0):.0f} "
                     f"(range {min(chips0)}–{max(chips0)}), k3 median {np.median(chips3):.0f} (range {min(chips3)}–{max(chips3)})")
    # falls by command for the k3 cells
    lines.append("\nFalls by command at k3:")
    for h, a, cfg, d in tests:
        fl = defaultdict(int)
        for r in items(G[a], cfg, 3):
            for e in r["episodes"]:
                if e["fell"]:
                    fl[e["tag"]] += 1
        lines.append(f"* {LAB[a]} @ {cfg} k3: {dict(sorted(fl.items(), key=lambda kv: -kv[1])) or 'none'}")
    write(f"wv_{S}", lines, out)


# ------------------------------------------------------------------------------------------------ PPO
def ppo(S="heldout_c"):
    P = os.path.join(R, S, f"ppo_{S}.json")
    rs = add_taskfail(load(P))
    by = defaultdict(list)
    for r in rs:
        arm = "dq16" if r["name"].endswith("_dq16") else r["name"].split("_")[-1]
        by[arm].append(r)
    G = {a: group(v) for a, v in by.items()}
    base = group(add_taskfail(load(os.path.join(R, S, f"wv_base_{S}.json"))))
    F = items(base, "float", 0)
    out = dict(cells={})
    lines = [f"# L9c experiment 2 — device-in-the-loop PPO ({S}; 3 seeds × 140 episodes × chips)\n"] + HDR
    for a in ("dq16", "cppo16", "dppo16"):
        for cfg, kk in [("float", 0), ("L16", 0), ("L16 s2 d5", 0), ("L16 s2 d5", 3), ("L32 s2 d5", 0)]:
            if (cfg, kk) in G[a]:
                c = cell(items(G[a], cfg, kk)); out["cells"][f"{a}|{cfg}|k{kk}"] = c
                lines.append(row(LAB[a], cfg, kk if "s2" in cfg else "–", c))
    D = "L16 s2 d5"
    for a in ("dppo16", "cppo16", "dq16"):
        assert keys(G[a], D, 0) == keys(G["dq16"], D, 0)
    tests, ps = [], []
    for h, a, b in (("P1", "dppo16", "dq16"), ("P2", "dppo16", "cppo16")):
        Ar, Br = items(G[a], D, 0), items(G[b], D, 0)
        d = dict(falls=paired(Ar, Br, "fell"), taskfail=paired(Ar, Br, "taskfail", both_survive=False), xy_err=paired(Ar, Br, "xy_err"),
                 wz_err=paired(Ar, Br, "wz_err"), cot=paired(Ar, Br, "cot_mech", cond=is_trans),
                 e_nj=unit_boot([energy_row(r)["e_int8_regs_nj"] for r in Ar], [energy_row(r)["e_int8_regs_nj"] for r in Br]))
        tests.append((h, a, b, d)); ps.append(d["falls"]["p_perm"])
    adj = holm(ps)
    lines += [f"\n## Pre-registered P1–P2 under {D} (chips 0–4; paired by seed × chip × episode)\n",
              "| H | comparison | Δ falls pts (95 % CI) | Holm p | holds | Δ task failure pts | Δ planar err | Δ yaw err | Δ CoT | Δ nJ/step |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    out["P"] = {}
    for (h, a, b, d), p in zip(tests, adj):
        ok = d["falls"]["ci95"][1] < 0 and p < 0.05
        lines.append(f"| {h} | {LAB[a]} − {LAB[b]} | {fmt(d['falls'], pct=True)} | {fp(p)} | {'**yes**' if ok else '**no**'} | "
                     f"{fmt(d['taskfail'], pct=True)} | {fmt(d['xy_err'])} | {fmt(d['wz_err'])} | {fmt(d['cot'])} | {fmtu(d['e_nj'])} |")
        out["P"][h] = dict(a=a, b=b, **d, p_holm=p, holds=bool(ok))
    p3 = out["P"]["P1"]["taskfail"]; ok3 = p3["ci95"][1] < 0
    lines.append(f"\n**P3 (secondary)**: Δ task failure dPPO16 − dq16 under {D} = {fmt(p3, pct=True)} → {'holds' if ok3 else '**does not hold**'}")
    out["P3"] = dict(taskfail=p3, holds=bool(ok3))
    # descriptive: other devices
    lines += ["\n## Descriptive: dPPO16 / cPPO16 − dq16 on other devices\n", "| comparison | device | k | Δ falls pts | Δ task failure | Δ planar err |", "|---|---|---|---|---|---|"]
    out["descr"] = {}
    for a in ("dppo16", "cppo16"):
        for cfg, kk in [("float", 0), ("L16", 0), ("L16 s2 d5", 3), ("L32 s2 d5", 0)]:
            Ar, Br = items(G[a], cfg, kk), items(G["dq16"], cfg, kk)
            f, tf, x = paired(Ar, Br, "fell"), paired(Ar, Br, "taskfail", both_survive=False), paired(Ar, Br, "xy_err")
            out["descr"][f"{a}|{cfg}|k{kk}"] = dict(falls=f, taskfail=tf, xy_err=x)
            lines.append(f"| {LAB[a]} − dq16 | {cfg} | {kk if 's2' in cfg else '–'} | {fmt(f, pct=True)} | {fmt(tf, pct=True)} | {fmt(x)} |")
    lines += ["\n## 'Survives' (descriptive): under programming − FLOAT base walker\n",
              "| policy | device | k | Δ falls pts | Δ planar err | survives |", "|---|---|---|---|---|---|"]
    for a in ("dppo16", "cppo16", "dq16"):
        for cfg, kk in [("L16", 0), ("L16 s2 d5", 0), ("L16 s2 d5", 3)]:
            Ar = items(G[a], cfg, kk); Br = [F[seed_of(r)] for r in Ar]
            f, x = paired(Ar, Br, "fell"), paired(Ar, Br, "xy_err")
            sv = f["ci95"][1] <= 0.05 and x["ci95"][1] <= 0.03
            out["descr"][f"survives|{a}|{cfg}|k{kk}"] = dict(falls=f, xy_err=x, survives=bool(sv))
            lines.append(f"| {LAB[a]} | {cfg} | {kk if 's2' in cfg else '–'} | {fmt(f, pct=True)} | {fmt(x)} | {'**yes**' if sv else 'no'} |")
    lines.append("\nPer-seed falls under L16 s2 d5 (5 chips): " + "; ".join(
        f"{LAB[a]} " + "/".join(str(sum(e["fell"] for t in G[a][(D, 0)] if t[0] == s for e in t[2]["episodes"])) for s in range(3))
        for a in ("dq16", "cppo16", "dppo16")))
    for a in ("dq16", "cppo16", "dppo16"):
        fl = defaultdict(int)
        for r in items(G[a], D, 0):
            for e in r["episodes"]:
                if e["fell"]:
                    fl[e["tag"]] += 1
        lines.append(f"* falls by command, {LAB[a]} @ {D}: {dict(sorted(fl.items(), key=lambda kv: -kv[1]))}")
    write(f"ppo_{S}", lines, out)


if __name__ == "__main__":
    which = sys.argv[1]
    S = sys.argv[2] if len(sys.argv) > 2 else "heldout_c"
    if which in ("wv", "ppo"):
        {"wv": wv, "ppo": ppo}[which](S)


# ------------------------------------------------------------------------------------------------ on-chip (EXPLORATORY)
def onchip(S="heldout_c"):
    oc = add_taskfail(load(os.path.join(R, S, f"onchip_{S}.json")))
    g = group(add_taskfail(load(os.path.join(R, S, f"wv_dq16_{S}.json"))))
    chip = lambda r: int(r["name"].rsplit("_c", 1)[1])
    oc.sort(key=lambda r: (seed_of(r), chip(r)))
    base0 = {(t[0], t[1]): t[2] for t in g[("L16 s2 d5", 0)]}
    base3 = {(t[0], t[1]): t[2] for t in g[("L16 s2 d5", 3)]}
    B0 = [base0[(seed_of(r), chip(r))] for r in oc]; B3 = [base3[(seed_of(r), chip(r))] for r in oc]
    out = dict(cells=dict(onchip=cell(oc), dq16_k0=cell(B0), dq16_k3=cell(B3)))
    lines = [f"# L9c experiment 3 (EXPLORATORY) — on-chip adaptation of dq16 on L16 s2 d5 chips 0–4 ({S})\n"] + HDR
    for lab, rs, kk in (("dq16, programmed (k0)", B0, 0), ("dq16, write-verify k3", B3, 3), ("dq16 + on-chip adaptation (from k0)", oc, 0)):
        lines.append(row(lab, "L16 s2 d5", kk, cell(rs)))
    lines += ["\n## Paired (same seed × chip × episode), exploratory — no pre-registration\n",
              "| comparison | Δ falls pts (95 % CI) | Δ task failure pts | Δ planar err | Δ CoT | Δ nJ/step |", "|---|---|---|---|---|---|"]
    for lab, Bs in (("on-chip − programmed k0", B0), ("on-chip − write-verify k3", B3)):
        d = dict(falls=paired(oc, Bs, "fell"), taskfail=paired(oc, Bs, "taskfail", both_survive=False), xy_err=paired(oc, Bs, "xy_err"),
                 cot=paired(oc, Bs, "cot_mech", cond=is_trans),
                 e_nj=unit_boot([energy_row(r)["e_int8_regs_nj"] for r in oc], [energy_row(r)["e_int8_regs_nj"] for r in Bs]))
        out[lab] = d
        lines.append(f"| {lab} | {fmt(d['falls'], pct=True)} | {fmt(d['taskfail'], pct=True)} | {fmt(d['xy_err'])} | {fmt(d['cot'])} | {fmtu(d['e_nj'])} |")
    logs = [json.load(open(os.path.join(ROOT, "data", "l9c_onchip", f"t2c_sp_s{seed_of(r)}_onchip_c{chip(r)}_onchip.json")))["log"] for r in oc]
    v0 = np.array([L[0]["val_mse"] for L in logs]); v1 = np.array([L[-1]["val_mse"] for L in logs])
    pul = np.array([L[-1]["pulses_per_device"] for L in logs])
    lines.append(f"\nOn-chip BC validation MSE (chip's own DAgger round, 10 % held-out envs): {v0.mean():.4f} → {v1.mean():.4f} "
                 f"(per chip change {np.min(v1 / v0 - 1):+.1%} … {np.max(v1 / v0 - 1):+.1%}); device write pulses per device over the "
                 f"adaptation: mean {pul.mean():.3f}")
    out["val_mse"] = dict(before=v0.tolist(), after=v1.tolist(), pulses_per_device=pul.tolist())
    write(f"onchip_{S}", lines, out)


if __name__ == "__main__" and sys.argv[1] == "onchip":
    onchip(sys.argv[2] if len(sys.argv) > 2 else "heldout_c")
