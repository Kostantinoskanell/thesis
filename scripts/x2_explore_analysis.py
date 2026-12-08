"""X2 EXPLORATORY analysis of an exploratory arm (argv: arm name, tag; default Constant-0.3-expl / c03) against the locked eval arms
(same units, same resamples as x2_analysis). No Holm family; labelled exploratory."""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from x2_analysis import Stats, SHIFTS, CONDS, EVAL_START, NW, NB
from x2_launch import ARCH
U = {}
C3 = sys.argv[1] if len(sys.argv) > 1 else "Constant-0.3-expl"
TAG = sys.argv[2] if len(sys.argv) > 2 else "c03"
for p in (ARCH / "results/eval.jsonl", ARCH / f"results/eval_explore_{TAG}.jsonl"):
    for l in open(p):
        r = json.loads(l)
        for m in ("task_fail", "fell"):
            U.setdefault((r["arm"], r["cond"], m), np.zeros((NW, NB)))[r["walker_seed"], r["ep_seed"] - EVAL_START] += 100.0 * r[m] / 16
st = Stats(); out = {"note": __doc__}
for m in ("task_fail", "fell"):
    m9 = lambda a: np.mean([U[(a, c, m)] for c in SHIFTS], axis=0)
    d = {"rates": {c: float(U[(C3, c, m)].mean()) for c in CONDS} | {"mean9": float(m9(C3).mean())}}
    for nm, B in (("X-F", "Frozen-TM"), ("H-X", None)):
        A_, B_ = (C3, "Frozen-TM") if nm == "X-F" else ("Heuristic-A", C3)
        d[nm] = {c: st.contrast(U[(A_, c, m)] - U[(B_, c, m)]) for c in CONDS}
        d[nm]["mean9"] = st.contrast(m9(A_) - m9(B_))
    F, O = m9("Frozen-TM"), m9("Oracle-A")
    bs = st.boot_ratio(F - m9(C3), F - O)
    d["share"] = {"share": float((F - m9(C3)).mean() / (F - O).mean()), "ci95": np.percentile(bs, [2.5, 97.5]).tolist()}
    out[m] = d
json.dump(out, open(ARCH / f"results/explore_{TAG}_analysis.json", "w"), indent=1)
T = out["task_fail"]
print(f"{C3} (EXPLORATORY) task fail:", {k: round(v, 1) for k, v in T["rates"].items()})
for nm in ("X-F", "H-X"):
    for c in CONDS + ["mean9"]:
        v = T[nm][c]; print(f"  {nm} {c:18s} {v['delta']:+6.1f} [{v['ci95'][0]:+.1f},{v['ci95'][1]:+.1f}] 90%[{v['ci90'][0]:+.1f},{v['ci90'][1]:+.1f}] seeds {np.round(v['per_seed'],1).tolist()}")
print("  share", T["share"], " falls share", out["fell"]["share"])
