"""S5: apply the pre-registered screening rule (preregistration.json -> screening.rule) to the screening
CSVs and write archive/S5_integral_threshold/integral_choice.json (+ .sha256) and screening.md.
Refuses to overwrite an existing choice (it must be frozen before evaluation)."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from s5_runner import CHOICE, CHOICE_SHA, INT, OUT, F, G, prereg, sha  # noqa: E402


def unit_means(exp, eps):
    df = pd.read_csv(OUT / "runs" / exp / f"episodes_{exp}.csv")
    df["unit"] = df.net.astype(str) + "_" + df.seed.astype(str)
    cnt = df.groupby(["unit", "controller"]).size().unstack()
    full = cnt[(cnt >= eps).all(axis=1)].index
    return df[df.unit.isin(full)].groupby(["unit", "controller"]).reached.mean().unstack() * 100


def main():
    if CHOICE.exists():
        raise SystemExit("integral_choice.json exists (frozen) -- refusing to overwrite")
    pr = prereg()
    eps = pr["screening"]["eps"]
    U = {e: unit_means(e, eps) for e in pr["screening"]["blocks"]}
    variants = list(pr["screening"]["variants"])
    rows, keep = [], []
    lines = ["# S5 screening (pre-registered rule; screening units only)", "",
             f"units: " + ", ".join(f"{e} {len(u)}" for e, u in U.items()) + f"; {eps} episodes per unit", "",
             "| arm | steer % | lat % | trap % | none % | steer Δ vs F | lat Δ vs G | trap Δ vs G | none Δ vs F | admissible |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for ref in (F, G):
        lines.append(f"| {ref} | " + " | ".join(f"{U[e][ref].mean():.1f}" for e in ("scr_steer", "scr_lat", "scr_trap", "scr_none"))
                     + " | — | — | — | — | — |")
    for v in variants:
        a = f"{INT}@{v}"
        d_st = (U["scr_steer"][a] - U["scr_steer"][F]).mean()
        d_lat = (U["scr_lat"][a] - U["scr_lat"][G]).mean()
        d_tr = (U["scr_trap"][a] - U["scr_trap"][G]).mean()
        d_no = (U["scr_none"][a] - U["scr_none"][F]).mean()
        ok = d_no >= -5 and d_tr >= -10 and d_lat >= -5
        if ok:
            keep.append((v, d_st))
        rows.append({"variant": v, "steer_d_vs_F": d_st, "lat_d_vs_G": d_lat, "trap_d_vs_G": d_tr,
                     "none_d_vs_F": d_no, "admissible": bool(ok)})
        lines.append(f"| {a} | " + " | ".join(f"{U[e][a].mean():.1f}" for e in ("scr_steer", "scr_lat", "scr_trap", "scr_none"))
                     + f" | {d_st:+.1f} | {d_lat:+.1f} | {d_tr:+.1f} | {d_no:+.1f} | {'yes' if ok else 'no'} |")
    flags = []
    imax = {v: pr["screening"]["variants"][v]["i_max"] for v in variants}
    if keep:
        best = max(d for _, d in keep)
        tied = [v for v, d in keep if d >= best - 1.0]
        chosen = min(tied, key=lambda v: imax[v])
    else:
        chosen = min(variants, key=lambda v: imax[v])
        flags.append("no admissible variant")
    d_ch = [r for r in rows if r["variant"] == chosen][0]["steer_d_vs_F"]
    if d_ch <= 0:
        flags.append("no screening gain")
    params = dict(pr["screening"]["variants"][chosen])
    out = {"variant": chosen, "arm": INT, "params": params, "flags": flags,
           "prereg_sha256": sha(OUT / "preregistration.json"), "screening": rows,
           "gated_steer_d_vs_F": float((U["scr_steer"][G] - U["scr_steer"][F]).mean())}
    CHOICE.write_text(json.dumps(out, indent=1))
    CHOICE_SHA.write_text(f"{sha(CHOICE)}  integral_choice.json\n")
    lines += ["", f"gated steer Δ vs Frozen: {out['gated_steer_d_vs_F']:+.1f}", "",
              f"**Choice: {chosen}** (i_max {params['i_max']}), flags: {flags or 'none'}; "
              f"integral_choice.json sha256 `{sha(CHOICE)}`"]
    (OUT / "screening.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
