"""Compare re-run L-C episodes with the logged rows, every field except wall_s (exact equality).

Run: .venv/bin/python scripts/lc_determinism_check.py archive/LC_full_stack/determinism/rerun_episodes.jsonl
"""
import json
import math
import sys

ref_path = "archive/LC_full_stack/results/episodes.jsonl"
new_path = sys.argv[1]
ref = {(r["arm"], r["net"], r["seed"]): r for r in map(json.loads, open(ref_path))}
n = same = missing = 0
for r in map(json.loads, open(new_path)):
    k = (r["arm"], r["net"], r["seed"])
    if k not in ref:
        missing += 1
        continue
    o = ref[k]
    n += 1
    keys = (set(r) | set(o)) - {"wall_s"}
    diff = [f for f in sorted(keys)
            if not (f in r and f in o and (r[f] == o[f] or (isinstance(r[f], float) and math.isnan(r[f]) and math.isnan(o[f]))))]
    if diff:
        print("DIFF", k, diff)
    else:
        same += 1
print(f"compared {n} episodes (not in log: {missing}); identical on all fields except wall_s: {same}/{n}")
