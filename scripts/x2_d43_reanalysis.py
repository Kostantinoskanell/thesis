"""X2 EXPLORATORY: re-analyse D43's archived eval_loco.csv with a hierarchical bootstrap (walker seeds, then episodes
within walker; 10,000 reps), for the L-ReS-RMA and L-Oracle-TM mean-9 deltas vs Frozen and the headroom share.
D43 itself treated the 96 episodes per cell as iid units. Unit here = (walker, cmd, ep_seed) episode."""
import csv, json, sys
import numpy as np
from collections import defaultdict
SH = ["weak_RL_0.6", "weak_FR_0.5", "weak_FL_0.5", "weak_RL_0.35", "weak_FL_RL_0.6", "weak_FR_RL_0.55",
      "mid_stride_injury", "ice_0.15", "payload_4kg"]
rows = list(csv.DictReader(open(sys.argv[1])))
tags = sorted({r["cmd_tag"] for r in rows}); seeds = sorted({int(r["ep_seed"]) for r in rows})
U = defaultdict(lambda: np.full((3, len(tags) * len(seeds)), np.nan))
for r in rows:
    j = tags.index(r["cmd_tag"]) * len(seeds) + seeds.index(int(r["ep_seed"]))
    U[(r["arm"], r["cond"])][int(r["walker_seed"]), j] = 100.0 * int(r["task_fail"])
m9 = lambda a: np.mean([U[(a, c)] for c in SH], axis=0)
F, H, O = m9("Frozen"), m9("L-ReS-RMA"), m9("L-Oracle-TM")
rng = np.random.default_rng(1); NE = F.shape[1]
W = rng.integers(0, 3, (10000, 3)); E = rng.integers(0, NE, (10000, 3, NE))
bs = lambda D: D[W[:, :, None], E].mean(axis=(1, 2))
out = {"note": "exploratory re-analysis of archive/LRTMA_locomotion/eval_loco.csv; unit = episode within walker",
       "n_units_per_cell": int(3 * NE)}
for nm, D in (("LReSRMA-Frozen_mean9", H - F), ("Oracle-Frozen_mean9", O - F)):
    b = bs(D); out[nm] = {"delta": float(D.mean()), "ci95": np.percentile(b, [2.5, 97.5]).tolist(),
                          "per_seed": D.mean(1).tolist()}
sh = bs(F - H) / bs(F - O)
out["LReSRMA_share"] = {"share": float((F - H).mean() / (F - O).mean()), "ci95": np.percentile(sh, [2.5, 97.5]).tolist()}
out["frozen_rates"] = {c: float(U[("Frozen", c)].mean()) for c in ["none"] + SH}
json.dump(out, open(sys.argv[2], "w"), indent=1); print(json.dumps(out, indent=1))
