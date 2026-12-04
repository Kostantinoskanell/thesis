"""E7b: apply the hash-locked pilot stop rule (archive/E7_heldout_family/e7b/pilot_rule.json) to the ES logs."""
import json, sys
from pathlib import Path
import numpy as np
from scipy import stats
D = Path(__file__).resolve().parents[1] / "archive" / "E7_heldout_family" / "e7b"
out = {}
for run in ("dr3", "snnv2"):
    L = [json.loads(l) for l in open(D / "es" / run / "log.jsonl")][:15]
    if len(L) < 15:
        out[run] = {"error": f"only {len(L)} gens"}; continue
    f = np.array([r["F_mean_theta"] for r in L[5:15]])
    t = stats.ttest_1samp(f, 0.0, alternative="greater")
    y = np.array([r["F_pop_mean"] for r in L]); x = np.arange(15)
    lr = stats.linregress(x, y)
    p_slope = lr.pvalue / 2 if lr.slope > 0 else 1 - lr.pvalue / 2
    s1 = bool(f.mean() > 0 and t.pvalue < 0.10); s2 = bool(lr.slope > 0 and p_slope < 0.10)
    out[run] = {"S1_mean_F_mean_theta_g5_14": float(f.mean()), "S1_p": float(t.pvalue), "S1": s1,
                "S2_slope_F_pop_mean": float(lr.slope), "S2_p": float(p_slope), "S2": s2, "signal": s1 or s2,
                "mean_minus_shuf_g5_14": float(np.mean([r["mean_minus_shuf"] for r in L[5:15]])),
                "mean_minus_frozen_g5_14": float(np.mean([r["mean_minus_frozen"] for r in L[5:15]])),
                "drift_g14": L[14]["drift"]}
(D / "analysis" / "pilot_check.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
