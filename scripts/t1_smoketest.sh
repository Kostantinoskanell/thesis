#!/usr/bin/env bash
# T1 GPU smoke test window: pause the teacher (kill; it resumes from its last checkpoint), smoke-test
# t1_eval.py (all cells, 4 eps each, terrain export, recording) and t1_dagger.py (p_snn + b_gru, 6 iters),
# then relaunch the teacher chain. Usage (WSL): nohup bash t1_smoketest.sh <teacher_ckpt> > ~/t1/smoke.out 2>&1 &
set -u
CK=$1
TH=/mnt/c/Users/hapos/Desktop/thesis
pkill -f t1_teacher_chain.sh; pkill -9 -f t1_train_teacher.py; sleep 20  # Isaac python ignores SIGTERM: -9 (checkpoints every 50 it)
mkdir -p $TH/assets/t1_terrain/smoke
T1_LOG=/home/hapos/t1/smoke_eval.log bash $TH/scripts/t1_wsl.sh t1_eval.py --arms teacher=teacher:$CK \
  --tag smoke --episodes 4 --out-csv $TH/assets/t1_terrain/smoke/smoke_eval.csv \
  --rates-json $TH/assets/t1_terrain/smoke/smoke_rates.json --record 1 --rec-dir $TH/assets/t1_terrain/smoke \
  --export-terrain $TH/assets/t1_terrain/smoke/smoke_tiles.npz
for A in p_snn b_gru; do
  T1_LOG=/home/hapos/t1/smoke_dagger_$A.log bash $TH/scripts/t1_wsl.sh t1_dagger.py --arm $A --seed 99 --teacher $CK \
    --out-dir $TH/assets/t1_terrain/smoke/dagger_$A --iters 40 --num-envs 256 --buffer 16 --grad-steps 4 --smoke
done
T1_LOG=/home/hapos/t1/smoke_eval.log bash $TH/scripts/t1_wsl.sh t1_eval.py \
  --arms snn=p_snn:$TH/assets/t1_terrain/smoke/dagger_p_snn/smoke.pt,gru=b_gru:$TH/assets/t1_terrain/smoke/dagger_b_gru/smoke.pt \
  --tag smoke --episodes 4 --cells flat,stairs_up_10 --out-csv $TH/assets/t1_terrain/smoke/smoke_eval2.csv \
  --rates-json $TH/assets/t1_terrain/smoke/smoke_rates.json
echo SMOKE_DONE
cd ~; nohup setsid bash $TH/scripts/t1_teacher_chain.sh > /home/hapos/t1/teacher_chain.out 2>&1 < /dev/null & disown
echo TEACHER_RELAUNCHED
