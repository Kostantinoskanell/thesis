"""R4 E1: final table of the selected trap layouts (trap_layouts.E1_LAYOUTS).

Pools the screening seeds (60000-60009, screen_trap.csv) and the confirmation seeds
(60010-60029, screen_trap_confirm.csv) for SNN v2 (3 nets) and MLP r9 (confirmation only for the
batch-2 layouts), MPC on 60000-60019. Writes archive/R4_shifts/e1_layouts.md.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from nmc.envs.trap_layouts import CANDIDATES, E1_LAYOUTS  # noqa: E402

KIND = {"U": "cul-de-sac on the straight line", "endgap": "wall, gap at the far end (detour away from goal)",
        "slidedoor": "doorway periodically closed by a sliding disc", "zigzag": "S-bend (two offset gaps)",
        "V": "closed funnel pointing at the goal"}


def main():
    d = pd.concat([pd.read_csv(ROOT / f"archive/R4_shifts/{f}", keep_default_na=False)
                   for f in ("screen_trap.csv", "screen_trap_confirm.csv")])
    d["lid"] = d.severity.astype(int)
    lines = ["| id | template | SNN v2 screen (n=30) | SNN v2 confirm (n=60) | pooled (s0/s1/s2) | SNN failure mode "
             "(static coll. / dyn. coll. / timeout / fell) | MLP r9 | MPC (n=20) |",
             "|---|---|---|---|---|---|---|---|"]
    allp = []
    for lid in E1_LAYOUTS:
        g = d[d.lid == lid]
        s = g[g.student.str.startswith("SNN")]
        scr, con = s[s.seed < 60010], s[s.seed >= 60010]
        per = s.groupby("student").reached.mean()
        to = (s.reached == 0) & (s.collision == 0) & (s.fell == 0)
        m, mp = g[g.student == "MLP r9"], g[g.student == "MPC"]
        allp.append(s.reached.mean())
        L = CANDIDATES[lid]
        t = L.name.split("(")[0]
        lines.append(
            f"| {lid} | {t}: `{L.name}` | {100 * scr.reached.mean():.0f}% | {100 * con.reached.mean():.0f}% | "
            f"**{100 * s.reached.mean():.0f}%** ({'/'.join(f'{100 * x:.0f}' for x in per)}) | "
            f"{100 * (s.kind == 'static').mean():.0f} / {100 * (s.kind == 'dynamic').mean():.0f} / {100 * to.mean():.0f} / "
            f"{100 * s.fell.mean():.0f} | {100 * m.reached.mean():.0f}% (n={len(m)}) | {100 * mp.reached.mean():.0f}% |")
    lines.append(f"\nMean pooled frozen SNN v2 success over the {len(E1_LAYOUTS)} layouts: "
                 f"{100 * np.mean(allp):.1f}% (range {100 * min(allp):.0f}-{100 * max(allp):.0f}%).")
    md = "\n".join(lines)
    (ROOT / "archive/R4_shifts/e1_layouts.md").write_text(md + "\n", encoding="utf-8")
    print(md)
    mpc = d[(d.student == "MPC") & d.lid.isin(E1_LAYOUTS)]
    print("MPC overall", mpc.reached.mean(), len(mpc), "min per layout", mpc.groupby("lid").reached.mean().min())


if __name__ == "__main__":
    main()
