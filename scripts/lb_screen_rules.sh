#!/usr/bin/env bash
# L-B rule-tuning screen (pre-registered grids, screen set, primary shift, 3 walker seeds x 10 blocks).
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1
PY=.venv/bin/python
OUT=archive/LB_weak_leg/results/screen_rules.jsonl
W=${LB_WORKERS:-2}
SH='{"weak_leg":"RL","weak_gain":0.6}'
$PY scripts/lb_run.py --set screen --arms frozen,cpg_frozen --blocks 10 --shift "$SH" --workers $W --hp-tag ref --out $OUT
for s in 0.05 0.1; do for e in 0.5 2.0 8.0; do
  $PY scripts/lb_run.py --set screen --arms rm,cpg_rm --blocks 10 --shift "$SH" --workers $W \
     --hp "{\"rm\":{\"sigma\":$s,\"eta\":$e},\"cpg_rm\":{\"sigma\":$s,\"eta\":$e}}" --hp-tag "s${s}_e${e}" --out $OUT
done; done
for e in 0.05 0.5 5.0; do
  $PY scripts/lb_run.py --set screen --arms rstdp --blocks 10 --shift "$SH" --workers $W \
     --hp "{\"rstdp\":{\"eta\":$e}}" --hp-tag "e${e}" --out $OUT
done
echo done
