#!/usr/bin/env bash
# T1-S S3 (PLAN 8.3d): three arms from the G1 winner (t1s_tgrl/none at it 150) to it 600, then the G2 quick screen and
# body-contact stats. Order c, b, a (riskiest config first). Resumable: each arm resumes from its ckpt.pt; finished
# arms (actor_final.pt with iteration 600 in the log) are skipped.
set -u
TH=/mnt/c/Users/hapos/Desktop/thesis
A=$TH/assets/t1_terrain
SRC=$A/t1s_tgrl/none
INIT=$A/t1s_s1b/p_dsnn+scan64+nc_s0.pt
COMMON="--init $INIT --teacher $A/teacher/teacher_final.pt --iters 600 --num-envs ${NENV:-2048} --imit none --imit-eps 0.0894 --seed 0"
for d in c_fix_lr1e-5 b_lr1e-5; do   # branch copies of the it-150 state, made once, before S3a touches SRC
  mkdir -p $A/t1s_s3/$d
  [ -f $A/t1s_s3/$d/ckpt.pt ] || { cp $SRC/ckpt.pt $A/t1s_s3/$d/ckpt.pt; cp $SRC/log.csv $A/t1s_s3/$d/log.csv; }
done
done600() { grep -q "^599," $1/log.csv 2>/dev/null; }
O=$A/t1s_s3/c_fix_lr1e-5
done600 $O || T1_LOG=/home/hapos/t1/t1s_s3.log bash $TH/scripts/t1_wsl.sh t1s_tgrl.py $COMMON --out-dir $O --lr 1e-5 --task T1-Go2-Rough-Collide-v0
echo "$(date +%T) S3_ARM_DONE c"
O=$A/t1s_s3/b_lr1e-5
done600 $O || T1_LOG=/home/hapos/t1/t1s_s3.log bash $TH/scripts/t1_wsl.sh t1s_tgrl.py $COMMON --out-dir $O --lr 1e-5
echo "$(date +%T) S3_ARM_DONE b"
done600 $SRC || T1_LOG=/home/hapos/t1/t1s_s3.log bash $TH/scripts/t1_wsl.sh t1s_tgrl.py $COMMON --out-dir $SRC --lr 1e-6
echo "$(date +%T) S3_ARM_DONE a"
P=p_dsnn+scan64+nc
bash $TH/scripts/t1s_screen.sh g2 "s3a_lr1e-6=$P:$SRC/actor_final.pt,s3b_lr1e-5=$P:$A/t1s_s3/b_lr1e-5/actor_final.pt,s3c_fix=$P:$A/t1s_s3/c_fix_lr1e-5/actor_final.pt"
echo "$(date +%T) T1S_S3_ALL_DONE"
