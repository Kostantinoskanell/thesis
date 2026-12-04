#!/usr/bin/env bash
# L-C4 execution chain: wait for training + reference screening, screen candidates (3 workers), apply the locked rule,
# then run the evaluation (3 workers). Mechanical; every step is pre-registered.
cd "$(dirname "$0")/../../.."
D=archive/LC4_turn_tracking
while kill -0 "$(cat $D/logs/train_driver.pid)" 2>/dev/null; do sleep 10; done
while kill -0 "$(cat $D/logs/screen_gate_A.pid)" 2>/dev/null; do sleep 10; done
echo "[$(date '+%F %T')] screening candidates"
OMP_NUM_THREADS=1 .venv/bin/python scripts/lc4_run.py --base 96200 --n 300 --workers 3 --no-traj \
  --spec Y1a_ppo_yaw2=c_snn,assets/lc4/y1a_ppo_yaw2/lc4_y1a_s{k}.pt,1.0 \
  --spec Y1b_ppo_yaw4_v1=c_snn,assets/lc4/y1b_ppo_yaw4_v1/lc4_y1b_s{k}.pt,1.0 \
  --spec Y2_dagger_yw=c_snn,assets/lc4/y2_dagger_yw/lc4_y2_s{k}.pt,1.0 \
  --out $D/results/screen/episodes.jsonl >> $D/logs/screen_run.log 2>&1 || exit 1
echo "[$(date '+%F %T')] choice"
.venv/bin/python scripts/lc4_select.py screen > $D/logs/screen_choice.log 2>&1 || exit 1
echo "[$(date '+%F %T')] evaluation"
OMP_NUM_THREADS=1 .venv/bin/python scripts/lc4_run.py --base 103000 --n 1000 --workers 3 \
  --arms b_teacher,c_snn,e_lc2,y_lc4,g_tslow --out $D/results/episodes.jsonl > $D/logs/eval_run.log 2>&1 || exit 1
echo "[$(date '+%F %T')] done"
