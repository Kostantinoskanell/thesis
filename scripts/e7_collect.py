"""E7 (archive/E7_heldout_family/): DR data for the 3-family DR-frozen nets (held-out family removed).

Additive wrapper around scripts/p4_collect.py (not modified). Two jobs:

  filter   data/p4/round400.npz minus every episode of the held-out kind -> data/e7/round900.npz
           (same arrays, episodes re-indexed; the other families' episodes are bit-identical to P4's)
  collect  p4_collect.main() with the DR distribution's held-out-kind probability set to 0 and the
           other probabilities renormalised (same rng call sequence; the held-out kind is never drawn);
           output data/e7/round<rid>.npz. Episode env seeds = 9,000,000 + 1000 * rid (rid 901..922 ->
           9,901,000-9,922,099; disjoint from P4's 9,400,000-9,822,099 / 9,980,000-9,983,019 and every
           evaluation / screening range).

  python scripts/e7_collect.py filter --holdout steer_bias
  python scripts/e7_collect.py collect --holdout steer_bias --rid 901 --beta 0 --episodes 100 \
      --student snn:assets/snn_v2_dr3/base_seed0.pt --workers 3
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
import p4_collect as P4  # noqa: E402

DATA = ROOT / "data" / "e7"


def filter_round(holdout: str, src=ROOT / "data" / "p4" / "round400.npz", out=DATA / "round900.npz"):
    if out.exists():
        raise SystemExit(f"{out} exists")
    d = np.load(src, allow_pickle=True)
    k_ho = list(d["cond_kinds"]).index(holdout)
    keep = np.where(d["cond"][:, 0].astype(int) != k_ho)[0]
    m = np.isin(d["ep"], keep)
    remap = {int(k): i for i, k in enumerate(keep)}
    ep = np.array([remap[int(e)] for e in d["ep"][m]], np.int32)
    arrs = {k: d[k] for k in d.files}
    for k in ("step", "obs", "q", "a_teacher", "a_exec"):
        arrs[k] = d[k][m]
    for k in ("fault", "cond", "seeds", "reached", "collision", "fell"):
        arrs[k] = d[k][keep]
    arrs["ep"] = ep
    arrs["e7_filtered_from"] = str(src.relative_to(ROOT))
    arrs["e7_holdout"] = holdout
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **arrs)
    tmp.rename(out)
    kinds = np.bincount(arrs["cond"][:, 0].astype(int), minlength=len(d["cond_kinds"]))
    print(f"{out}: kept {len(keep)}/{len(d['seeds'])} episodes, {m.sum()} steps; per kind "
          f"{dict(zip(d['cond_kinds'].tolist(), kinds.tolist()))}")


def main():
    job = sys.argv[1]
    args = sys.argv[2:]
    i = args.index("--holdout")
    holdout = args[i + 1]
    del args[i:i + 2]
    if holdout not in ("steer_bias", "cmd_latency", "lidar_yaw", "trap"):
        raise SystemExit(f"bad holdout {holdout}")
    if job == "filter":
        return filter_round(holdout)
    assert job == "collect"
    P4.DR_P = dict(P4.DR_P)
    P4.DR_P[holdout] = 0.0
    tot = sum(P4.DR_P.values())
    P4.DR_P = {k: v / tot for k, v in P4.DR_P.items()}
    print("E7 DR distribution:", {k: round(v, 4) for k, v in P4.DR_P.items()}, flush=True)
    rid = int(args[args.index("--rid") + 1])
    if not 901 <= rid <= 922:
        raise SystemExit("E7 rids are 901..922")
    if "--out" not in args:
        args += ["--out", str(DATA / f"round{rid}.npz")]
    sys.argv = ["p4_collect.py"] + args
    P4.main()


if __name__ == "__main__":
    main()
