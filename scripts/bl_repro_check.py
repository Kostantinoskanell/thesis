"""BL: compare BL-runner rows with archived PC-2 rows (bit-identity of the default path)."""
import csv, json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
REF = {"e1": "archive/P4_dr_ceiling/ref_pc2/e1/episodes_e1.csv",
       "cmd_latency": "archive/P4_dr_ceiling/ref_pc2/cmd_latency/episodes_cmd_latency.csv",
       "steer_bias": "archive/P4_dr_ceiling/ref_pc2/steer_bias/episodes_steer_bias.csv",
       "none": "archive/P4_dr_ceiling/ref_pc2/none/episodes_none.csv",
       "drop": "archive/DA_device_plasticity/grid_t1/episodes_grid_t1.csv"}
KEYS = ["reached", "collision", "collision_kind", "fell", "steps"]
def load(p):
    return {(r["controller"], r["net"], r["seed"], r["ep"]): r for r in csv.DictReader(open(ROOT / p))}
out = {}
for d in sys.argv[2:]:
    mine = load(Path(sys.argv[1]) / d / f"episodes_{d}.csv")
    ref = load(REF[d])
    n = same = 0; bad = []
    for k, r in mine.items():
        if k not in ref: continue
        n += 1
        ok = all(r[x] == ref[k][x] for x in KEYS) and ("env_seed" not in ref[k] or r["env_seed"] == ref[k]["env_seed"])
        same += ok
        if not ok: bad.append([*k, {x: (r[x], ref[k][x]) for x in KEYS}])
    out[d] = {"compared": n, "identical": same, "mismatches": bad[:20], "reference": REF[d]}
    print(d, n, same)
json.dump(out, open(Path(sys.argv[1]) / "repro_check.json", "w"), indent=1)
