"""R4 E1: per-layout summary of the trap screen (archive/R4_shifts/screen_trap.csv).

Prints / writes trap_summary.md: SNN v2 success (pooled + per net), failure modes, MLP r9 and
MPC success, and whether the layout is in the E1 band (SNN 10-50%, MPC >= 80%).
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from nmc.envs.trap_layouts import CANDIDATES, E1_LAYOUTS  # noqa: E402


def summary():
    d = pd.read_csv(ROOT / "archive/R4_shifts/screen_trap.csv", keep_default_na=False)
    d["lid"] = d.severity.astype(int)
    rows = []
    for lid, g in d.groupby("lid"):
        s = g[g.student.str.startswith("SNN")]
        m, mp = g[g.student == "MLP r9"], g[g.student == "MPC"]
        to = (s.reached == 0) & (s.collision == 0) & (s.fell == 0)
        per = s.groupby("student").reached.mean()
        rows.append(dict(
            lid=lid, name=CANDIDATES[lid].name, snn=100 * s.reached.mean(),
            per="/".join(f"{100 * per.get(k, float('nan')):.0f}" for k in ("SNN v2 s0", "SNN v2 seed1", "SNN v2 seed2")),
            coll=100 * s.collision.mean(), timeout=100 * to.mean(), fell=100 * s.fell.mean(), n=len(s),
            mlp=100 * m.reached.mean() if len(m) else float("nan"),
            mpc=100 * mp.reached.mean() if len(mp) else float("nan"), n_mpc=len(mp)))
    return pd.DataFrame(rows)


def main():
    t = summary()
    t["band"] = (t.snn >= 10) & (t.snn <= 50)
    lines = ["| id | layout | SNN v2 (s0/s1/s2) | SNN coll. | SNN timeout | SNN fell | MLP r9 | MPC (n) | E1 |",
             "|---|---|---|---|---|---|---|---|---|"]
    for _, r in t.iterrows():
        mpc = "—" if r.n_mpc == 0 else f"{r.mpc:.0f}% ({r.n_mpc})"
        mlp = "—" if pd.isna(r.mlp) else f"{r.mlp:.0f}%"
        e1 = "**E1**" if r.lid in E1_LAYOUTS else ""
        lines.append(f"| {r.lid} | `{r['name']}` | {r.snn:.0f}% ({r.per}) | {r.coll:.0f}% | {r.timeout:.0f}% | "
                     f"{r.fell:.0f}% | {mlp} | {mpc} | {e1} |")
    md = "\n".join(lines)
    (ROOT / "archive/R4_shifts/trap_summary.md").write_text(md + "\n", encoding="utf-8")
    print(md)
    if len(sys.argv) > 1 and sys.argv[1] == "band":
        lo, hi = float(sys.argv[2]), float(sys.argv[3])
        print(",".join(str(x) for x in t[(t.snn >= lo) & (t.snn <= hi)].lid))


if __name__ == "__main__":
    main()
