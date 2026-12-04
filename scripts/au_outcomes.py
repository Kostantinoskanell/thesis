"""AU audit: outcome-definition and seed-range checks over every per-episode CSV (read-only)."""
import csv, glob, sys, collections, json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1] / "archive"
pats = ["P3_adaptation/episodes_*.csv", "P4_dr_ceiling/new/*/episodes_*.csv", "P4_dr_ceiling/ref_pc2/*/episodes_*.csv",
        "S4_homeostatic_gate/runs/*/episodes_*.csv", "S4b_gate_heldout/runs/*/episodes_*.csv",
        "E56_dose_onset/runs/*/episodes_*.csv", "DA_device_plasticity/grid_t1/episodes_grid_t1.csv"]
for p in pats:
    for f in sorted(glob.glob(str(ROOT / p))):
        rows = list(csv.DictReader(open(f)))
        if not rows: continue
        n = len(rows); g = lambda k: sum(int(r.get(k, 0) or 0) for r in rows)
        both = sum(int(r["collision"]) and int(r["fell"]) for r in rows)
        reach_coll = sum(int(r["reached"]) and (int(r["collision"]) or int(r["fell"])) for r in rows)
        tout = sum(not (int(r["reached"]) or int(r["collision"]) or int(r["fell"])) for r in rows)
        steps = [int(r["steps"]) for r in rows]
        maxst = max(steps); atmax = sum(s == maxst for s in steps)
        tout_steps = collections.Counter(int(r["steps"]) for r in rows if not (int(r["reached"]) or int(r["collision"]) or int(r["fell"])))
        short = sum(1 for r in rows if int(r["steps"]) <= 3)
        seeds = sorted({int(r["seed"]) for r in rows}); es = [int(r["env_seed"]) for r in rows if r.get("env_seed")]
        kinds = collections.Counter(r["collision_kind"] for r in rows if int(r["collision"]))
        print(f"{Path(f).relative_to(ROOT)}: n={n} reach={g('reached')/n:.3f} coll={g('collision')/n:.3f} fell={g('fell')/n:.3f} "
              f"coll&fell={both} reach&fail={reach_coll} timeout={tout} maxsteps={maxst}(x{atmax}) tout_steps={dict(list(tout_steps.items())[:3])} "
              f"le3steps={short} kinds={dict(kinds)} seeds={seeds[0]}-{seeds[-1]} env_seed={min(es) if es else None}-{max(es) if es else None}")
