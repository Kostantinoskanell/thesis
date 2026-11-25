#!/usr/bin/env bash
# L8 replicate: retrain the T=1 carried-state walker and its sparse (lambda=0.1) version with
# training seed 1 (same recipe), then walk-test both (forward x3 + command set). WSL isaac env.
set -u
D=/mnt/c/Users/hapos/Desktop/thesis; A=$D/archive/L8_temporal_shrink
cd $D
PY=/home/hapos/miniconda3/envs/isaac/bin/python
LOG=$A/train_seed1.log
$PY scripts/l8_distill_tshrink.py --T 1 --carry --seed 1 --out data/l8_t1_carry_s1.pt 2>&1 | grep -v -i warn >> $LOG
$PY scripts/l8_distill_tshrink.py --T 1 --carry --seed 1 --init-weights data/l8_t1_carry_s1.pt \
    --firing-penalty 0.1 --enc-penalty 0.1 --out data/l8_t1_carry_sp0.1_s1.pt 2>&1 | grep -v -i warn >> $LOG
S="--spec t1_carry_s1:$D/data/l8_t1_carry_s1.pt:1:1 --spec t1_carry_sp0.1_s1:$D/data/l8_t1_carry_sp0.1_s1.pt:1:1"
L8_LOG=/home/hapos/l8/walk_seed1.log bash $D/scripts/wsl_isaac_l8.sh --episodes 3 --out-json $A/walktest_seed1.json $S
cp /home/hapos/l8/walk_seed1.log $A/walktest_seed1.log
L8_LOG=/home/hapos/l8/cmd_seed1.log bash $D/scripts/wsl_isaac_l8.sh --episodes 5 \
    --command-list '0.5,0,0;1.0,0,0;0.3,0.3,0;0.5,0,0.6;-0.4,0,0' --traj-dir $D/data/l8_cmdset \
    --out-json $A/cmdset_seed1.json $S
cp /home/hapos/l8/cmd_seed1.log $A/cmdset_seed1.log
echo SEED1_DONE >> $LOG
