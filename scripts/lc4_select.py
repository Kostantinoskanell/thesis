"""L-C4 screening rule (archive/LC4_turn_tracking/preregistration.json) -> choice.json + choice.sha256.

  screen-specs : print the --spec arguments for scripts/lc4_run.py on the screening seeds
  screen       : results/screen/episodes.jsonl -> choice.json
Rule (fixed before any screening episode):
  1. fall guard: eligible iff screening fall % <= the ORIGINAL walker t2c_sp's screening fall % (the deployed D31
     walker; "no more falls than the stack uses today");
  2. manipulation check: eligible iff pooled in-stack turn yaw Y >= Y(e_lc2) + 0.03 rad/s;
  3. among eligible: maximise screening success; ties within 0.5 pts -> higher Y, then lower walker nJ/step;
  4. fallbacks (flagged): nobody passes 2 -> max success among those passing 1; nobody passes 1 -> lowest fall %.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from lc3_core import summarize  # noqa: E402
from lc4_core import D4, pooled_turn  # noqa: E402

CANDIDATES = {"Y1a_ppo_yaw2": "assets/lc4/y1a_ppo_yaw2/lc4_y1a_s{k}.pt",
              "Y1b_ppo_yaw4_v1": "assets/lc4/y1b_ppo_yaw4_v1/lc4_y1b_s{k}.pt",
              "Y2_dagger_yw": "assets/lc4/y2_dagger_yw/lc4_y2_s{k}.pt"}
REFS = {"b_teacher": "b_teacher,-,1.0", "c_snn": "c_snn,data/l9_final/t2c_sp_s{k}.pt,1.0",
        "e_lc2": "c_snn,data/lc2_final/lc2_s{k}.pt,1.0"}
YAW_MARGIN, TIE = 0.03, 0.5


def screen_specs():
    return [f"{a}={v}" for a, v in REFS.items()] + [f"{c}=c_snn,{p},1.0" for c, p in CANDIDATES.items()]


def screen(path=None):
    rows = [json.loads(l) for l in open(path or os.path.join(D4, "results", "screen", "episodes.jsonl"))]
    by = {}
    for r in rows:
        by.setdefault(r["arm"], []).append(r)
    S = {a: dict(summarize(R), **{k: pooled_turn(R)[k] for k in ("turn_wz_signed", "turn_vx", "fwd_vx", "age_wz")})
         for a, R in by.items()}
    f_ref, y_ref = S["c_snn"]["fall"], S["e_lc2"]["turn_wz_signed"]
    g1 = {c: S[c]["fall"] <= f_ref for c in CANDIDATES}
    g2 = {c: S[c]["turn_wz_signed"] >= y_ref + YAW_MARGIN for c in CANDIDATES}
    pool = [c for c in CANDIDATES if g1[c] and g2[c]]
    flag = None
    if not pool:
        pool = [c for c in CANDIDATES if g1[c]]
        flag = "no candidate passed the yaw manipulation check" if pool else None
    if not pool:
        best = min(CANDIDATES, key=lambda c: S[c]["fall"]); flag = "no candidate passed the fall guard"
    else:
        smax = max(S[c]["success"] for c in pool)
        tied = [c for c in pool if S[c]["success"] >= smax - TIE]
        best = max(tied, key=lambda c: (S[c]["turn_wz_signed"], -S[c]["walk_nj_step"]))
    ch = {"frozen_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "rule": __doc__.split("Rule")[1].strip(),
          "screening_summary": S, "fall_guard_pass": g1, "yaw_check_pass": g2, "chosen": best, "fallback": flag,
          "y_lc4_ckpt": CANDIDATES[best]}
    p = os.path.join(D4, "choice.json")
    if os.path.exists(p):
        raise SystemExit("choice.json exists")
    json.dump(ch, open(p, "w"), indent=1)
    h = hashlib.sha256(open(p, "rb").read()).hexdigest()
    open(os.path.join(D4, "choice.sha256"), "w").write(f"{h}  choice.json\n")
    for a, s in S.items():
        print(f"{a:16s} succ {s['success']:.1f} fall {s['fall']:.2f} yaw {s['turn_wz_signed']:.3f} turnvx {s['turn_vx']:.3f} "
              f"fwdvx {s['fwd_vx']:.3f} speed {s['speed']:.3f} dyn {s['coll_dynamic']:.1f} stat {s['coll_static']:.1f}")
    print(json.dumps({k: ch[k] for k in ("fall_guard_pass", "yaw_check_pass", "chosen", "fallback")}), "\nsha256", h)


if __name__ == "__main__":
    {"screen": screen, "screen-specs": lambda: print(" ".join(f"--spec {x}" for x in screen_specs()))}[sys.argv[1]]()
