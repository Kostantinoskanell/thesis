#!/usr/bin/env bash
# T2: continue student-driven DAgger rounds (beta=0) with the motion-channel MLP student.
# Usage: bash scripts/t2_dagger_chain.sh <first_round> <last_round>
set -e
cd "$(dirname "$0")/.."
PY=/c/Users/hapos/miniconda3/envs/nmc/python.exe
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
prev=$(( $1 - 1 ))
for r in $(seq "$1" "$2"); do
  rounds=$(seq -s, 0 $(( r - 1 )))
  student=assets/t2/mlp_r${prev}_motion.pt
  $PY scripts/t2_collect.py --round "$r" --beta 0.0 --episodes 100 --workers 3 --student "$student" \
      > archive/T2_student_v2/collect_round${r}.log 2>&1
  OMP_NUM_THREADS=3 $PY scripts/t2_train_mlp.py --rounds "${rounds},${r}" --labels soft --faults --motion \
      --threads 3 --epochs 30 --out assets/t2/mlp_r${r}_motion.pt > archive/T2_student_v2/train_mlp_r${r}_motion.log 2>&1
  tail -1 archive/T2_student_v2/collect_round${r}.log
  prev=$r
done
