"""P2 analysis: scripts/powered_analysis.py (P1's paired statistics, unchanged) applied to a
p2_runner CSV, with the SNN v2 controller names (reference arm "Frozen SNNv2").

Writes analysis_<stem>.md, fig_forest_<stem>.png, fig_learning_curves_<stem>.png and
learning_curves_<stem>.gif next to the CSV (same outputs as powered_analysis).

Run: python scripts/p2_analysis.py --csv archive/P2_snn_v2/episodes_sensor_0.2_pilot.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import powered_analysis as pa  # noqa: E402

pa.FROZEN = "Frozen SNNv2"
pa.ORDER = ["Frozen SNNv2", "R-STDP SNNv2", "e-prop SNNv2", "ThreshAdapt SNNv2",
            "e-prop shufTD SNNv2", "e-prop epreset SNNv2"]
pa.COLORS = {"Frozen SNNv2": "#4C72B0", "R-STDP SNNv2": "#DD8452", "e-prop SNNv2": "#55A868",
             "ThreshAdapt SNNv2": "#937860", "e-prop shufTD SNNv2": "#8C8C8C",
             "e-prop epreset SNNv2": "#CCB974"}

if __name__ == "__main__":
    import argparse
    import pandas as pd
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--csv")
    a, _ = ap.parse_known_args()
    if a.csv:          # variant arms ("<name>@<variant>") are appended to the order
        extra = [c for c in pd.read_csv(a.csv).controller.unique() if c not in pa.ORDER]
        palette = ["#C44E52", "#8172B3", "#DA8BC3", "#64B5CD", "#937860"]
        for i, c in enumerate(extra):
            pa.ORDER.append(c)
            pa.COLORS[c] = palette[i % len(palette)]
    pa.main()
