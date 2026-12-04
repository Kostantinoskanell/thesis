"""L-C4 step 0: is there an in-stack yaw-rate deficit? (pre-registered threshold, archive/LC4_turn_tracking/step0_*)

  prereg  : write step0_preregistration.json + .sha256 (refuses to overwrite) BEFORE any probe episode
  analyze : results/step0/episodes.jsonl -> step0_result.json / .md (decision continue / stop)
Probe episodes: scripts/lc4_run.py --base 96000 --n 100 --arms b_teacher,c_snn,e_lc2 (900 episodes, turn recorder on).
Run: .venv/bin/python scripts/lc4_step0.py prereg|analyze
"""
from __future__ import annotations

import datetime
import hashlib
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from lc4_core import D4, pooled_turn  # noqa: E402

THRESH, LOWER = 0.15, 0.05
PRE = os.path.join(D4, "step0_preregistration.json")
CODE = ["scripts/lc4_core.py", "scripts/lc4_run.py", "scripts/lc4_step0.py", "scripts/lc4_parity.py",
        "scripts/lc3_core.py", "scripts/lc2_core.py", "scripts/lc_core.py"]

PREREG = {
    "title": "L-C4 step 0: in-stack yaw-rate deficit of the spiking walkers vs the teacher",
    "status": "written before any step-0 probe episode; the recorder's parity with archived rows was checked first "
              "(48/48 L-C3 / L-C rows identical on every archived field except wall_s, parity/parity.json)",
    "episodes": "arms b_teacher, c_snn (t2c_sp_s{k}), e_lc2 (lc2_s{k}); navigator net k; env seeds 96000 + 1000k + i, "
                "i < 100 (900 episodes); in-stack turn recorder (scripts/lc4_core.py)",
    "metric": "Y(arm) = tick-weighted mean over all turn ticks (|c_wz| > 0.5) of the achieved yaw rate toward the commanded "
              "side (gyro z * sign(c_wz)), pooled over the arm's 300 episodes; deficit D(arm) = 1 - Y(arm) / Y(teacher). "
              "95 % CI by bootstrap over env seeds (paired across arms; 10 000 resamples, default_rng(0)).",
    "rule": f"CONTINUE to step 1 iff max(D(c_snn), D(e_lc2)) >= {THRESH} AND the 95 % CI lower bound of that D > {LOWER}; "
            "otherwise STOP and report (the in-stack yaw deficit is small).",
    "descriptive": ["forward speed in turns (navigator commands 0.3 m/s) and on pure forward ticks per arm",
                    "yaw rate by ticks since turn onset (bins 0-1, 2-4, 5-9, 10-24, 25+)",
                    "turn bout length and turn fraction per arm",
                    "same metrics for the L-C3 exploratory walkers are NOT part of step 0"],
    "seed_scan": "logs/seed_scan.txt: 23,333 json/jsonl/csv files under archive/, data/, competition/; no seed in 96000-129999 "
                 "except P2 123xxx; 121000 is a T2/S5 training constant; L-C3 used 90000-95999",
}


def sha(p):
    return hashlib.sha256(open(os.path.join(ROOT, p), "rb").read()).hexdigest()


def prereg():
    if os.path.exists(PRE):
        raise SystemExit("exists")
    p = dict(PREREG, written_utc=datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
             threshold=THRESH, ci_lower=LOWER, code_sha256={f: sha(f) for f in CODE})
    json.dump(p, open(PRE, "w"), indent=1)
    h = hashlib.sha256(open(PRE, "rb").read()).hexdigest()
    open(PRE.replace(".json", ".sha256"), "w").write(f"{h}  step0_preregistration.json\n")
    print(h)


def ratio_stats(rows_by_arm, seeds, arm, key="turn_wz_signed", n_key="turn_ticks"):
    """Y(arm)/Y(teacher) with a paired seed bootstrap."""
    def per_seed(a):
        ix = {(r["net"], r["seed"]): r for r in rows_by_arm[a]}
        s = np.array([ix[k][key] * ix[k][n_key] if ix[k][n_key] > 0 else 0.0 for k in seeds])
        n = np.array([ix[k][n_key] for k in seeds], float)
        return s, n
    sa, na = per_seed(arm); sb, nb = per_seed("b_teacher")
    est = (sa.sum() / na.sum()) / (sb.sum() / nb.sum())
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(seeds), size=(10000, len(seeds)))
    bs = (sa[idx].sum(1) / na[idx].sum(1)) / (sb[idx].sum(1) / nb[idx].sum(1))
    return float(est), [float(v) for v in np.percentile(bs, [2.5, 97.5])]


def analyze():
    rows = [json.loads(l) for l in open(os.path.join(D4, "results", "step0", "episodes.jsonl"))]
    by = {}
    for r in rows:
        by.setdefault(r["arm"], []).append(r)
    seeds = sorted({(r["net"], r["seed"]) for r in rows})
    assert all(len(by[a]) == 300 for a in ("b_teacher", "c_snn", "e_lc2")), {a: len(v) for a, v in by.items()}
    out = {"pooled": {a: pooled_turn(by[a]) for a in by}, "D": {}, "turn_vx_ratio": {}}
    for a in ("c_snn", "e_lc2"):
        y, ci = ratio_stats(by, seeds, a)
        out["D"][a] = {"est": 1 - y, "ci95": [1 - ci[1], 1 - ci[0]]}
        v, vci = ratio_stats(by, seeds, a, "turn_vx", "turn_ticks")
        out["turn_vx_ratio"][a] = {"est": v, "ci95": vci}
    best = max(("c_snn", "e_lc2"), key=lambda a: out["D"][a]["est"])
    d = out["D"][best]
    out["decision"] = "CONTINUE" if (d["est"] >= THRESH and d["ci95"][0] > LOWER) else "STOP"
    out["decisive_arm"] = best
    json.dump(out, open(os.path.join(D4, "step0_result.json"), "w"), indent=1)
    P = out["pooled"]
    L = ["# L-C4 step 0 result (pre-registered threshold D >= 0.15, CI lower > 0.05)", "",
         "| arm | turn ticks | turn fraction | mean bout (ticks) | yaw toward command in turns, rad/s | vx in turns (cmd 0.3) | vx forward (cmd 0.6) |",
         "|---|---|---|---|---|---|---|"]
    for a in ("b_teacher", "c_snn", "e_lc2"):
        p = P[a]
        L.append(f"| {a} | {p['turn_ticks']} | {p['turn_frac']:.3f} | {p['turn_bout_ticks_mean']:.1f} | {p['turn_wz_signed']:.3f} | "
                 f"{p['turn_vx']:.3f} | {p['fwd_vx']:.3f} |")
    L += ["", "Yaw toward command by ticks since turn onset (bins " + str(P['b_teacher']['age_bins']) + "):"]
    for a in ("b_teacher", "c_snn", "e_lc2"):
        L.append(f"* {a}: " + ", ".join(f"{w:.2f} (n {n})" for w, n in zip(P[a]['age_wz'], P[a]['age_n'])))
    L += ["", "| arm | yaw deficit D [95 % CI] | turn vx ratio vs teacher [95 % CI] |", "|---|---|---|"]
    for a in ("c_snn", "e_lc2"):
        L.append(f"| {a} | {out['D'][a]['est']:.3f} [{out['D'][a]['ci95'][0]:.3f}, {out['D'][a]['ci95'][1]:.3f}] | "
                 f"{out['turn_vx_ratio'][a]['est']:.3f} [{out['turn_vx_ratio'][a]['ci95'][0]:.3f}, {out['turn_vx_ratio'][a]['ci95'][1]:.3f}] |")
    L += ["", f"**Decision: {out['decision']}** (decisive arm {best})"]
    open(os.path.join(D4, "step0_result.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    {"prereg": prereg, "analyze": analyze}[sys.argv[1]]()
