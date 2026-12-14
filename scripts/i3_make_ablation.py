"""I3 stage 1 (exploratory ablation of the chosen c1 oracle, decided after tuning, before its confirmation rows were
seen): Cross-c1-posture = the chosen per-fault c1 with the command terms removed (vscale 1, wz_bias 0);
Cross-c2-cmd = the command terms only (all posture offsets 0). Both keep Oracle Pathway A. RL faults only."""
import json, os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
S = os.path.join(ROOT, "archive/I3_dead_leg/results/specs")
c1 = json.load(open(os.path.join(S, "c1_best.json")))
out = {}
for arm, sp in c1.items():
    f = sp["_faults"][0]
    if not f.startswith("RL"):
        continue
    p = sp["params"]
    post = dict(p, vscale=1.0, wz_bias=0.0)
    cmd = {k: (p[k] if k in ("vscale", "wz_bias") else 0.0) for k in p}
    out[f"Cross-c1-posture@{f}"] = {"kind": "cross", "pathA": "oracle", "params": post, "_faults": [f]}
    out[f"Cross-c2-cmd@{f}"] = {"kind": "cross", "pathA": "oracle", "params": cmd, "_faults": [f]}
json.dump(out, open(os.path.join(S, "c1_ablation.json"), "w"), indent=1)
print(list(out))
