"""R4 phase 0': severity-screen tables from archive/R4_shifts/screen_<tag>.csv.

Per (shift, severity): SNN v2 success (mean over the 3 nets, per-net values, Wilson 95% CI on
the pooled episodes), MLP r9 success, SNN v2 fall / collision / timeout rates, and a 'stalled'
rate (timeout with < 1 m net displacement after onset). Paired difference vs the no-shift
baseline on the same seeds. Writes screen_<tag>.md and prints it.

  python scripts/r4_screen_tables.py --tag e23
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "archive" / "R4_shifts"


def wilson(k, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (100 * (c - h), 100 * (c + h))


def table(df, baseline=None):
    snn = df[df.student.str.startswith("SNN")]
    lines = ["| shift | severity | SNN v2 success (s0/s1/s2) | 95% CI | Δ vs no-shift (paired) | "
             "MLP r9 | MPC | SNN fell | SNN coll. (stat/dyn) | SNN timeout | SNN stalled | n |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    base = None
    if baseline is not None:
        b = baseline[baseline.student.str.startswith("SNN")]
        base = b.set_index(["student", "seed"]).reached
    for (sh, sev, par), g in df.groupby(["shift", "severity", "params"], sort=False):
        s = snn[(snn["shift"] == sh) & (snn.severity == sev) & (snn.params == par)]
        if len(s):
            per = s.groupby("student").reached.mean().reindex(["SNN v2 s0", "SNN v2 seed1", "SNN v2 seed2"])
            lo, hi = wilson(s.reached.sum(), len(s))
            to = (s.reached == 0) & (s.collision == 0) & (s.fell == 0)
            stalled = to & (pd.to_numeric(s.disp_post, errors="coerce") < 1.0)
            dtxt = ""
            if base is not None:
                j = s.set_index(["student", "seed"]).reached
                common = j.index.intersection(base.index)
                if len(common):
                    d = (j.loc[common] - base.loc[common]).values
                    bs = np.random.default_rng(0).choice(d, (2000, len(d))).mean(1)
                    dtxt = f"{100 * d.mean():+.0f} [{100 * np.percentile(bs, 2.5):+.0f}, {100 * np.percentile(bs, 97.5):+.0f}]"
            snn_txt = f"**{100 * s.reached.mean():.0f}%** ({'/'.join(f'{100 * v:.0f}' for v in per.values)})"
            ci = f"[{lo:.0f}, {hi:.0f}]"
            fell = f"{100 * s.fell.mean():.0f}%"
            coll = f"{100 * s.collision.mean():.0f}% ({(s.kind == 'static').sum()}/{(s.kind == 'dynamic').sum()})"
            tos = f"{100 * to.mean():.0f}%"
            st = f"{100 * stalled.mean():.0f}%"
        else:
            snn_txt = ci = dtxt = fell = coll = tos = st = "—"
        m = g[g.student == "MLP r9"]
        mp = g[g.student == "MPC"]
        mtxt = f"{100 * m.reached.mean():.0f}%" if len(m) else "—"
        mptxt = f"{100 * mp.reached.mean():.0f}%" if len(mp) else "—"
        sev_txt = f"{sev:g}" + (f" ({par})" if par else "")
        lines.append(f"| {sh} | {sev_txt} | {snn_txt} | {ci} | {dtxt} | {mtxt} | {mptxt} | {fell} | {coll} | "
                     f"{tos} | {st} | {len(s)} |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="e23")
    args = ap.parse_args()
    df = pd.read_csv(OUT / f"screen_{args.tag}.csv", keep_default_na=False)
    df["params"] = df["params"].astype(str)
    baseline = df[df["shift"] == "none"]
    if not len(baseline) and (OUT / "screen_e23.csv").exists():
        e = pd.read_csv(OUT / "screen_e23.csv", keep_default_na=False)
        baseline = e[e["shift"] == "none"]
    md = table(df, baseline if len(baseline) else None)
    (OUT / f"screen_{args.tag}.md").write_text(md + "\n", encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
