"""L-B: mechanical choice of the rule hyper-parameters from the SCREENING runs (pre-registered rule).

For each tuned arm (rm, cpg_rm, rstdp) and each screened config (hp_tag), compute the mean late-window
task-failure rate (episodes 10-19, all episodes, lb_stats.ep_metric) over the 30 screening units
(3 walker seeds x 10 blocks, screen set, primary shift). Choose the config with the lowest value;
ties (|diff| < 1e-9) -> smaller eta, then smaller sigma. Writes choice.json + choice.sha256 (refuses
to overwrite). Frozen / perturbation-only references are reported, never used for the choice.
Run: .venv/bin/python scripts/lb_choose.py archive/LB_weak_leg/results/screen_rules.jsonl
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import numpy as np

from lb_stats import load_rows, unit_table

OUT = os.path.join(ROOT, "archive/LB_weak_leg/choice.json")
PRIMARY = "weakRL0.6"


def main():
    src = sys.argv[1]
    if os.path.exists(OUT):
        raise SystemExit(f"refusing to overwrite {OUT}")
    rows = [r for r in load_rows(src) if r["set"] == "screen" and r["shift"] == PRIMARY]
    table = {}
    for arm in ("rm", "cpg_rm", "rstdp", "frozen", "cpg_frozen", "rm_noise", "cpg_noise"):
        tags = sorted({r["hp_tag"] for r in rows if r["arm"] == arm})
        for tag in tags:
            U = unit_table(rows, arm, PRIMARY, "taskfail", "late", hp_tag=tag)
            hp = next(r["hp"] for r in rows if r["arm"] == arm and r["hp_tag"] == tag)
            table.setdefault(arm, []).append(dict(hp_tag=tag, hp=hp, taskfail_late=float(np.nanmean(U)),
                                                  falls_late=float(np.nanmean(unit_table(rows, arm, PRIMARY, "fell", "late", hp_tag=tag))),
                                                  n_units=int(np.isfinite(U).sum())))
    chosen = {}
    for arm in ("rm", "cpg_rm", "rstdp"):
        cands = table.get(arm, [])
        if not cands:
            raise SystemExit(f"no screening rows for {arm}")
        best = min(cands, key=lambda d: (round(d["taskfail_late"], 9), d["hp"].get("eta", 0), d["hp"].get("sigma", 0)))
        chosen[arm] = best["hp"]
    out = dict(rule=__doc__.split("\n\n")[1].replace("\n", " "), source=os.path.relpath(src, ROOT),
               source_sha256=hashlib.sha256(open(src, "rb").read()).hexdigest(),
               written=time.strftime("%Y-%m-%d %H:%M:%S %Z"), hp=chosen, table=table)
    with open(OUT, "w") as f:
        json.dump(out, f, indent=1)
    h = hashlib.sha256(open(OUT, "rb").read()).hexdigest()
    open(OUT.replace(".json", ".sha256"), "w").write(f"{h}  choice.json\n")
    print(json.dumps(chosen), h)
    for arm, L in table.items():
        for d in L:
            print(f"  {arm:10s} {d['hp_tag']:22s} TF_late {100*d['taskfail_late']:.1f}  falls_late {100*d['falls_late']:.1f}  n={d['n_units']}")


if __name__ == "__main__":
    main()
