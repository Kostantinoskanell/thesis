"""AV: mechanical choice of the looming-reflex configuration from the fresh-seed screening (pre-registered rule).

Rule (preregistration.json "loom_screening"): over the 12 grid configs, maximise the mean over the 4 conditions
of the success % (unit = net x seed, 12 units x 30 episodes per condition). Ties (within 0.1 pts) -> lower mean
moving-collision %, then fewer overrides per episode, then grid order. The choice is made even if no config
beats Frozen (the reflex is then evaluated as chosen and reported as such).

  .venv/bin/python scripts/av_choose.py -> archive/AV_avoidability/choice.json + choice.sha256
"""
import hashlib
import json
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import av_runner as R  # noqa: E402

pr = R.prereg()
d = pd.read_csv(R.OUT / "runs/screen/episodes_screen.csv", keep_default_na=False)
n_exp = len(R.tasks_of("screen")) * R.EPS
if len(d) != n_exp:
    raise SystemExit(f"screening incomplete: {len(d)} / {n_exp} rows")
d["moving"] = (d.collision_kind == "dynamic").astype(int)
tab = []
for arm, g in d.groupby("controller"):
    per = g.groupby("shift").agg(success=("reached", "mean"), moving=("moving", "mean"), ovr=("n_override", "mean"))
    i = None if arm == R.F else int(arm.split("#")[1])
    tab.append({"arm": arm, "grid_index": i, "cfg": None if i is None else R.LOOM_GRID[i],
                "success_by_cond": {k: round(100 * v, 2) for k, v in per.success.items()},
                "moving_by_cond": {k: round(100 * v, 2) for k, v in per.moving.items()},
                "mean_success": round(100 * per.success.mean(), 3), "mean_moving": round(100 * per.moving.mean(), 3),
                "mean_override": round(float(per.ovr.mean()), 2)})
cands = sorted([t for t in tab if t["grid_index"] is not None],
               key=lambda t: (-t["mean_success"], t["mean_moving"], t["mean_override"], t["grid_index"]))
best = cands[0]
ties = [t for t in cands if best["mean_success"] - t["mean_success"] <= 0.1]
best = sorted(ties, key=lambda t: (t["mean_moving"], t["mean_override"], t["grid_index"]))[0]
frozen = next(t for t in tab if t["arm"] == R.F)
out = {"rule": pr["loom_screening"]["rule"], "time": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
       "prereg_sha256": R.sha(R.PREREG), "screen_rows": len(d),
       "chosen_index": best["grid_index"], "chosen_cfg": best["cfg"],
       "chosen_beats_frozen_on_screen": bool(best["mean_success"] > frozen["mean_success"]),
       "frozen": frozen, "table": sorted(tab, key=lambda t: -1 if t["grid_index"] is None else t["grid_index"])}
p = R.OUT / "choice.json"
p.write_text(json.dumps(out, indent=1))
(R.OUT / "choice.sha256").write_text(hashlib.sha256(p.read_bytes()).hexdigest() + "  choice.json\n")
print(json.dumps({k: v for k, v in out.items() if k != "table"}, indent=1))
for t in out["table"]:
    print(f"{t['arm']:24s} succ {t['mean_success']:6.2f} mov {t['mean_moving']:6.2f} ovr {t['mean_override']:6.1f} {t['cfg']}")
