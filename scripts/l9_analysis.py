"""L9 analysis.

  select  <sel.json>                       -> selection-set table + phase2_choice.json (+ sha256), pre-registered rule
  phase1  <heldout.json> <teacher.json>    -> results/phase1.{md,json}: per-arm table, H1-H6
Policy names in the walk-test JSONs are '<arm>_s<seed>' (teacher: 'teacher').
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

from l9_energy import INT8_MLP_STUDENT, INT8_TEACHER, energy_row
from l9_stats import fmt, holm, paired
from nmc.locomotion.l9_protocol import TRANSLATIONAL

A = os.path.join(ROOT, "archive", "L9_mujoco_spiking_walker")
ARMS = ["mlp", "t2c", "t1c_sp", "t2c_sp", "cpg_t2c_sp", "cpg_t3c_sp"]
SPIKING = ARMS[1:]
LABEL = {"mlp": "MLP student 48-128³-12 (non-spiking)", "t2c": "SNN T2 + carry, λ 0.015",
         "t1c_sp": "SNN T1 + carry, λ 0.1 (+enc)", "t2c_sp": "SNN T2 + carry, λ 0.3 (+enc)",
         "cpg_t2c_sp": "CPG + SNN T2, λ 0.3", "cpg_t3c_sp": "CPG + SNN T3, λ 0.3", "teacher": "MLP teacher 48-512-256-128"}


def by_arm(results):
    g = defaultdict(list)
    for r in results:
        arm = "teacher" if r["name"] == "teacher" else r["name"].rsplit("_s", 1)[0]
        g[arm].append(r)
    for k in g:
        g[k].sort(key=lambda r: r["name"])
    return g


def is_trans(e):
    return e["tag"] in TRANSLATIONAL


def summary(rs):
    """Pooled summary of a list of seed results (episode-level means)."""
    eps = [e for r in rs for e in r["episodes"]]
    ok = [e for e in eps if not e["fell"]]
    tr = [e for e in ok if is_trans(e)]
    out = dict(n=len(eps), falls=int(sum(e["fell"] for e in eps)),
               falls_per_seed=[int(sum(e["fell"] for e in r["episodes"])) for r in rs],
               xy_err=float(np.nanmean([e["xy_err"] for e in ok])), wz_err=float(np.nanmean([e["wz_err"] for e in ok])),
               height=float(np.mean([e["height_mean"] for e in eps])),
               cot=float(np.mean([e["cot_mech"] for e in tr])) if tr else float("nan"),
               power=float(np.mean([e["mech_power_w"] for e in tr])) if tr else float("nan"),
               jitter=float(np.mean([e["action_jitter"] for e in ok])),
               td_min_foot=float(np.min(np.mean([e["touchdown_hz"] for e in tr], 0))) if tr else float("nan"),
               xy_err_per_seed=[float(np.nanmean([e["xy_err"] for e in r["episodes"] if not e["fell"]])) for r in rs])
    en = [energy_row(r) for r in rs]
    for k in ("e_int8_regs_nj", "e_int8_sram_nj", "e_v1_nj"):
        out[k] = float(np.mean([x[k] for x in en])); out[k + "_range"] = [float(min(x[k] for x in en)), float(max(x[k] for x in en))]
    if "synops" in en[0]:
        for k in ("enc_rate", "hidden_rate", "out_rate", "synops"):
            out[k] = float(np.mean([x[k] for x in en]))
    return out


def table(g, order):
    hdr = ("| policy | seeds | falls | falls/seed | planar err m/s | yaw err rad/s | height m | CoT (transl.) | P W | "
           "jitter | min-foot steps Hz | enc rate | hidden rate | SynOps | E int8 nJ (regs) | E int8 nJ (SRAM) | E v1 nJ |")
    lines = [hdr, "|" + "---|" * (hdr.count("|") - 1)]
    out = {}
    for arm in order:
        if arm not in g:
            continue
        s = summary(g[arm]); out[arm] = s
        sp = "synops" in s
        lines.append(
            f"| {LABEL.get(arm, arm)} | {len(g[arm])} | {s['falls']}/{s['n']} | {'/'.join(map(str, s['falls_per_seed']))} | "
            f"{s['xy_err']:.3f} | {s['wz_err']:.3f} | {s['height']:.3f} | {s['cot']:.2f} | {s['power']:.0f} | {s['jitter']:.3f} | "
            f"{s['td_min_foot']:.1f} | {s['enc_rate']:.1%} | {s['hidden_rate']:.1%} | {s['synops']:,.0f} | " if sp else
            f"| {LABEL.get(arm, arm)} | {len(g[arm])} | {s['falls']}/{s['n']} | {'/'.join(map(str, s['falls_per_seed']))} | "
            f"{s['xy_err']:.3f} | {s['wz_err']:.3f} | {s['height']:.3f} | {s['cot']:.2f} | {s['power']:.0f} | {s['jitter']:.3f} | "
            f"{s['td_min_foot']:.1f} | – | – | – | ")
        lines[-1] += (f"{s['e_int8_regs_nj']:.1f} ({s['e_int8_regs_nj_range'][0]:.0f}–{s['e_int8_regs_nj_range'][1]:.0f}) | "
                      f"{s['e_int8_sram_nj']:.1f} | {s['e_v1_nj']:.1f} |")
    return "\n".join(lines), out


def select(path):
    res = json.load(open(path))
    g = by_arm(res)
    md, summ = table(g, ["teacher"] + ARMS)
    t_xy = summ["teacher"]["xy_err"]
    qual = []
    for arm in SPIKING:
        if arm not in g:
            continue
        ok = all(sum(e["fell"] for e in r["episodes"]) <= 1 for r in g[arm]) and \
            all(x <= t_xy + 0.10 for x in summ[arm]["xy_err_per_seed"])
        if ok:
            qual.append(arm)
    if qual:
        choice = min(qual, key=lambda a: summ[a]["e_int8_regs_nj"])
        why = f"qualifying arms {qual}; lowest int8 energy"
    else:
        choice = min([a for a in SPIKING if a in g], key=lambda a: (summ[a]["falls"], summ[a]["e_int8_regs_nj"]))
        why = "no arm qualified; fewest selection-set falls (ties: energy)"
    out = dict(rule="preregistration.json selection_rule_phase2", choice=choice, reason=why, teacher_xy=t_xy,
               per_arm={a: dict(falls_per_seed=summ[a]["falls_per_seed"], xy_err_per_seed=summ[a]["xy_err_per_seed"],
                                e_int8_regs_nj=summ[a]["e_int8_regs_nj"]) for a in SPIKING if a in summ},
               seeds=[r["name"] for r in g[choice]], selection_file=os.path.relpath(path, ROOT))
    p = os.path.join(A, "phase2_choice.json")
    if os.path.exists(p):
        raise SystemExit(f"refusing to overwrite {p}")
    data = json.dumps(out, indent=1).encode()
    open(p, "wb").write(data)
    h = hashlib.sha256(data).hexdigest()
    open(p.replace(".json", ".sha256"), "w").write(f"{h}  phase2_choice.json\n")
    with open(os.path.join(A, "results", "selection_table.md"), "w") as f:
        f.write("# Selection set (10 commands x seeds 100-104), final arms\n\n" + md + "\n")
    print(md); print(json.dumps(out, indent=1)); print("sha256", h)


def phase1(path, teacher_path):
    res = json.load(open(path)) + json.load(open(teacher_path))
    g = by_arm(res)
    md, summ = table(g, ["teacher"] + ARMS)
    T = g["teacher"]
    tc = summ["teacher"]["cot"]
    tests = {}
    lines = ["\n## Paired comparisons vs the teacher (held-out; arm − teacher; 95 % CI; ≡ = TOST-equivalent)\n",
             "| arm | Δ falls (pts) | Δ planar err (m/s) [TOST ±0.05] | Δ yaw err | Δ CoT (transl.) [TOST ±10 %] | Δ jitter |",
             "|---|---|---|---|---|---|"]
    for arm in ARMS:
        if arm not in g:
            continue
        f = paired(g[arm], T, "fell", margin=0.05)
        x = paired(g[arm], T, "xy_err", margin=0.05)
        w = paired(g[arm], T, "wz_err")
        c = paired(g[arm], T, "cot_mech", cond=is_trans, margin=0.10 * tc)
        j = paired(g[arm], T, "action_jitter")
        tests[arm] = dict(falls=f, xy_err=x, wz_err=w, cot=c, jitter=j)
        lines.append(f"| {LABEL[arm]} | {fmt(f, pct=True)} | {fmt(x)} | {fmt(w)} | {fmt(c)} | {fmt(j)} |")
    # H1 walks
    h1 = {}
    for arm in ARMS:
        if arm not in g:
            continue
        s = summ[arm]
        h1[arm] = dict(pooled_fall_rate=s["falls"] / s["n"], max_seed_fall_rate=max(s["falls_per_seed"]) / (s["n"] / len(g[arm])),
                       height=s["height"], min_foot_td=s["td_min_foot"])
        h1[arm]["walks"] = bool(h1[arm]["pooled_fall_rate"] <= 0.05 and h1[arm]["max_seed_fall_rate"] <= 0.10
                                and s["height"] >= 0.25 and s["td_min_foot"] >= 0.5)
    lines += ["\n## H1 — does the arm walk? (pooled falls ≤ 5 %, every seed ≤ 10 %, height ≥ 0.25 m, every foot ≥ 0.5 Hz)\n",
              "| arm | pooled fall rate | worst seed | height | min-foot steps Hz | walks |", "|---|---|---|---|---|---|"]
    for arm, v in h1.items():
        lines.append(f"| {LABEL[arm]} | {v['pooled_fall_rate']:.1%} | {v['max_seed_fall_rate']:.1%} | {v['height']:.3f} | "
                     f"{v['min_foot_td']:.2f} | {'yes' if v['walks'] else '**no**'} |")
    # H5 CPG vs no CPG (T2, lambda 0.3), paired by seed index and episode
    h5 = {}
    if "cpg_t2c_sp" in g and "t2c_sp" in g:
        C, N = g["cpg_t2c_sp"], g["t2c_sp"]
        h5 = dict(cot=paired(C, N, "cot_mech", cond=is_trans), jitter=paired(C, N, "action_jitter"),
                  falls=paired(C, N, "fell"), xy_err=paired(C, N, "xy_err"))
        ps = holm([h5[k]["p_perm"] for k in ("cot", "jitter", "falls", "xy_err")])
        for k, p in zip(("cot", "jitter", "falls", "xy_err"), ps):
            h5[k]["p_holm"] = p
        eC, eN = summ["cpg_t2c_sp"]["e_int8_regs_nj"], summ["t2c_sp"]["e_int8_regs_nj"]
        h5["energy_nj"] = dict(cpg=eC, nocpg=eN, diff=eC - eN)
        lines += ["\n## H5 — CPG + SNN T2 λ0.3 minus no-CPG SNN T2 λ0.3 (paired by seed index and episode; Holm over 4)\n",
                  "| metric | Δ (95 % CI) | Holm p |", "|---|---|---|"]
        for k in ("cot", "jitter", "falls", "xy_err"):
            lines.append(f"| {k} | {fmt(h5[k], pct=(k == 'falls'))} | {h5[k]['p_holm']:.3g} |")
        lines.append(f"| int8 energy (nJ) | {eC:.1f} vs {eN:.1f} ({eC - eN:+.1f}) | – |")
    lines += [f"\nint8 MLP student {INT8_MLP_STUDENT:.1f} nJ; int8 teacher {INT8_TEACHER:.1f} nJ. Energy = mean over seeds "
              "(range) of the closed-loop held-out spike rates."]
    text = "# Phase 1 — held-out results (140 episodes × 3 training seeds per arm)\n\n" + md + "\n" + "\n".join(lines) + "\n"
    with open(os.path.join(A, "results", "phase1.md"), "w") as f:
        f.write(text)
    with open(os.path.join(A, "results", "phase1.json"), "w") as f:
        json.dump(dict(summary=summ, vs_teacher=tests, h1=h1, h5=h5), f, indent=1)
    print(text)


if __name__ == "__main__":
    if sys.argv[1] == "select":
        select(sys.argv[2])
    elif sys.argv[1] == "phase1":
        phase1(sys.argv[2], sys.argv[3])
