"""Summarise the L8 varied-command walk test (5 held commands per policy, 1 episode each):
(0.5,0,0) (1.0,0,0) (0.3,0.3,0) (0.5,0,0.6) (-0.4,0,0)  [vx, vy, yaw-rate].
Prints a markdown table: per command, steps survived + planar velocity error |v_xy - c_xy|.

Run (repo root): python scripts/l8_cmdset_summary.py archive/L8_temporal_shrink/cmdset_*.json
"""
import json
import sys

rows = []
for p in sys.argv[1:]:
    rows += json.load(open(p))
order = {"mlp": -1}
rows.sort(key=lambda r: (order.get(r["name"], 0), r["carry"], -r["T"], r["name"]))
labels = ["fwd 0.5", "fwd 1.0", "diag 0.3/0.3", "arc 0.5 + yaw 0.6", "back -0.4"]
print("| policy | " + " | ".join(labels) + " | falls | mean xy err (survived) |")
print("|---" * (len(labels) + 3) + "|")
out = []
for r in rows:
    cells, errs, falls = [], [], 0
    for e in r["episodes"]:
        if e["fell"]:
            falls += 1
            cells.append(f"FELL @{e['len']}")
        else:
            errs.append(e["xy_err"])
            cells.append(f"{e['xy_err']:.2f} (yaw {e['wz_err']:.2f})")
    me = sum(errs) / len(errs) if errs else float("nan")
    name = r["name"] + (" (MLP)" if r["name"] == "mlp" else "")
    print(f"| {name} | " + " | ".join(cells) + f" | {falls}/{len(r['episodes'])} | {me:.3f} |")
    out.append(dict(name=r["name"], T=r["T"], carry=r["carry"], falls=falls, mean_xy_err=me))
json.dump(out, open(sys.argv[1].rsplit("/", 1)[0] + "/cmdset_summary.json", "w"), indent=1)
