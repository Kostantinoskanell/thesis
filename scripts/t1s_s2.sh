#!/usr/bin/env bash
# T1-S S2 teacher-guided RL pilot (PLAN 8.3 / 8.3a): imitation none | anneal | lagrange, each --iters 600 --stop-at 150,
# init = S1b perceptive spiking actor, fixed lr $LR, lagrange budget $EPS. Then the G1 quick screen of all three at it 150.
# Resumable: each arm resumes from its ckpt.pt; finished arms (actor_it150.pt) are skipped; screen keys are skipped.
set -u
: "${LR:?set LR}"; : "${EPS:?set EPS}"
TH=/mnt/c/Users/hapos/Desktop/thesis
A=$TH/assets/t1_terrain
INIT=$A/t1s_s1b/p_dsnn+scan64+nc_s0.pt   # S1b (PLAN 8.3b): encoder penalty off
for M in ${MODES:-lagrange anneal none}; do
  OUT=$A/t1s_tgrl/$M
  [ -f $OUT/actor_it150.pt ] && { echo "skip $M"; continue; }
  T1_LOG=/home/hapos/t1/t1s_s2.log bash $TH/scripts/t1_wsl.sh t1s_tgrl.py --init $INIT --teacher $A/teacher/teacher_final.pt \
    --out-dir $OUT --iters 600 --stop-at 150 --num-envs ${NENV:-2048} --imit $M --imit-eps $EPS --lr $LR --seed 0
  echo "$(date +%T) S2_ARM_DONE $M"
done
SPEC="g1_lagrange=p_dsnn+scan64+nc:$A/t1s_tgrl/lagrange/actor_it150.pt,g1_anneal=p_dsnn+scan64+nc:$A/t1s_tgrl/anneal/actor_it150.pt,g1_none=p_dsnn+scan64+nc:$A/t1s_tgrl/none/actor_it150.pt,s1_p=p_dsnn+scan64+nc:$INIT"
bash $TH/scripts/t1s_screen.sh g1 "$SPEC"
echo "$(date +%T) T1S_S2_ALL_DONE"
