"""S4' bit-identity checks on PC 2 (within-platform; archived PC-1 rows are not bit-reproducible).

  python scripts/s4_bitcheck.py run  --arm "Frozen SNNv2" --params '{}' --shift steer_bias \
         --net 0 --seed 50010 --eps 10 --out <file.json>
  python scripts/s4_bitcheck.py cmp  a.json b.json       -> identical episodes / total
Rows = p2_runner.run_task rows (reached, collision, kind, fell, steps, env_seed) -- the episode
loop of every S4'/P3/P4 run.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

KEYS = ("ep", "reached", "collision", "collision_kind", "fell", "steps", "env_seed")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--arm", required=True)
    r.add_argument("--params", default="{}")
    r.add_argument("--shift", required=True)
    r.add_argument("--severity", type=float, default=None)
    r.add_argument("--net", type=int, required=True)
    r.add_argument("--seed", type=int, required=True)
    r.add_argument("--eps", type=int, default=10)
    r.add_argument("--out", required=True)
    c = sub.add_parser("cmp")
    c.add_argument("a")
    c.add_argument("b")
    args = ap.parse_args()
    if args.cmd == "run":
        from p2_runner import run_task
        from p3_runner import spec_of
        from p2_shifts import R4_CHOSEN
        sev = args.severity if args.severity is not None else R4_CHOSEN.get(args.shift, 0.0)
        out = Path(args.out)
        if out.exists():
            raise SystemExit(f"{out} exists (never overwrite a reference)")
        rows = run_task(args.arm, args.net, args.seed, spec_of(args.shift, sev), args.eps,
                        json.loads(args.params), False, "")
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps([{k: r[k] for k in KEYS} for r in rows], indent=0))
        print(f"{args.arm} {args.shift} net{args.net} seed{args.seed}: "
              f"{sum(r['reached'] for r in rows)}/{len(rows)} reached -> {out}")
    else:
        A, B = json.loads(Path(args.a).read_text()), json.loads(Path(args.b).read_text())
        same = sum(x == y for x, y in zip(A, B))
        print(f"{same}/{max(len(A), len(B))} identical episodes  ({args.a} vs {args.b})")
        sys.exit(0 if same == len(A) == len(B) else 1)


if __name__ == "__main__":
    main()
