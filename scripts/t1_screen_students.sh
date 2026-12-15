#!/usr/bin/env bash
# T1 student screening (seed-0 students + failed-stop-rule SNN checkpoints, descriptive), same screening seeds as
# the teacher (terrain 1234 / spawn 100), all 32 cells x 16 episodes, record 2 per cell. Resumable (CSV keys).
# Runs next to DAgger (MLP-only DAgger uses ~4.6 GB of the 8 GB GPU).
set -u
TH=/mnt/c/Users/hapos/Desktop/thesis
A=$TH/assets/t1_terrain
S=$A/students/s0
ARMS="p_mlp_s0=p_mlp:$S/p_mlp_s0.pt,b_mlp_s0=b_mlp:$S/b_mlp_s0.pt,b_gru_s0=b_gru:$S/b_gru_s0.pt"
ARMS="$ARMS,p_snnB_s0=p_snn+h256-256-256:$S/gate/p_snn+h256-256-256_s0_it325.pt"
ARMS="$ARMS,b_snnB_s0=b_snn+h256-256-256:$S/gate/b_snn+h256-256-256_s0_it325.pt"
for try in 1 2 3; do
  T1_LOG=/home/hapos/t1/screen_students.log bash $TH/scripts/t1_wsl.sh t1_eval.py --arms "$ARMS" \
    --tag screen --episodes 16 --terrain-seed 1234 --spawn-seed 100 --out-csv $A/screen/screen_eval.csv \
    --rates-json $A/screen/screen_rates.json --record 2 --rec-dir $A/screen/traj && break
  sleep 30
done
echo "$(date +%T) SCREEN_STUDENTS_DONE"
