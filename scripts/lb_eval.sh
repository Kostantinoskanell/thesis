#!/usr/bin/env bash
# L-B pre-registered evaluation: all arms x {weakRL0.6, weakFR0.5, none} x walker seeds 0-2, 40 blocks each.
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1
.venv/bin/python scripts/lb_run.py --set eval --arms rstdp,frozen,rm,rm_noise,ta,dr,nomft,cpg_frozen,cpg_rm,cpg_noise \
  --wseeds 0,1,2 --blocks 40 --shift '{"weak_leg":"RL","weak_gain":0.6}' --shift '{"weak_leg":"FR","weak_gain":0.5}' --shift '{}' \
  --hp archive/LB_weak_leg/choice.json --workers 3 --out archive/LB_weak_leg/results/eval.jsonl
echo EVAL_DONE
