"""M12p stop rule (pre-registered, preregistration.json "screening"): mechanical, applied once after screening.
Screening = Motion / control / Frozen on fresh unit seeds 56000-56009 x 3 nets x {none, fast_movers, crowd} x 30 eps.
Rule: M = pooled in-distribution moving-collision % of the motion arm (mean of the three per-condition rates over
all its screening episodes), C = same for the control. If M < C: full evaluation (n_eval_seeds = 40); else the
stop rule applies and the evaluation is run at reduced size (n_eval_seeds = 20), reported as a negative screen.
Writes choice.json + choice.sha256 (before any evaluation episode).
"""
import hashlib
import json
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
OUT = ROOT / "archive/M12p_motion_input"
MOT, CTL, F = "Motion SNNv2@M12p", "Frozen SNNv2@M12p-ctrl", "Frozen SNNv2"


def main():
    if (OUT / "choice.json").exists():
        raise SystemExit("choice.json exists; the rule is applied once")
    pr_sha = hashlib.sha256((OUT / "preregistration.json").read_bytes()).hexdigest()
    assert pr_sha == (OUT / "preregistration.sha256").read_text().split()[0], "prereg changed"
    d = pd.read_csv(OUT / "runs/screen/episodes_screen.csv", keep_default_na=False)
    n = d.groupby(["controller", "net", "seed", "shift"]).size()
    assert len(n) == 3 * 3 * 10 * 3 and (n == 30).all(), "screening incomplete"
    d["moving"] = (d.collision_kind == "dynamic").astype(float) * 100
    d["success"] = d.reached.astype(float) * 100
    d["static"] = (d.collision_kind == "static").astype(float) * 100
    tab = d.groupby(["controller", "shift"])[["success", "moving", "static"]].mean()
    pooled = {a: float(tab.loc[a]["moving"].mean()) for a in (MOT, CTL, F)}
    full = pooled[MOT] < pooled[CTL]
    out = {"written": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "prereg_sha256": pr_sha,
           "rule": __doc__.split("Rule: ")[1].split("Writes")[0].strip(),
           "pooled_moving_pct": pooled, "motion_below_control": bool(full),
           "n_eval_seeds": 40 if full else 20, "stop_rule_triggered": not full,
           "table": {f"{a}|{s}": {k: round(float(v), 3) for k, v in tab.loc[(a, s)].items()} for a, s in tab.index}}
    (OUT / "choice.json").write_text(json.dumps(out, indent=1))
    (OUT / "choice.sha256").write_text(hashlib.sha256((OUT / "choice.json").read_bytes()).hexdigest() + "  choice.json\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
