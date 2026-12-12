"""V3 exploratory probe summary (before the pre-registration): design/probe_rows.csv -> design/probe_summary.txt.

  python scripts/v3_probe_summary.py
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from v3_runner import OUT, PROBE_GRID  # noqa: E402

COLS = ["reached", "collision", "yaw_abs_err_post", "phi_mean_post", "yaw_true_post", "t_comp", "osc_sign_per_s",
        "osc_rev_per_s", "gate_duty_post", "sat_frac", "post_rate", "adapter_rate"]


def main():
    df = pd.read_csv(OUT / "design" / "probe_rows.csv", keep_default_na=False)
    for c in COLS:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["t_comp_ok"] = (df.t_comp >= 0).astype(float)
    g = df.groupby(["cond", "arm"])[COLS + ["t_comp_ok"]].mean().round(3)
    L = ["V3 exploratory probe (seeds 65900-65901, 3 nets, 2 eps per unit = 12 eps per cell). NOT confirmatory.",
         "Purpose: fix lag_comp (Smith-predictor compensation of the contrast-EMA lag) and check the new conditions.",
         "Probe configs: " + "; ".join(f"{k}: {v}" for k, v in PROBE_GRID.items()), "",
         g.to_string(), ""]
    (OUT / "design" / "probe_summary.txt").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
