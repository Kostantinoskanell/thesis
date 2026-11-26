#!/usr/bin/env bash
# L-A DAgger round (WSL isaac env, GPU):
#   NAME=snn_t3c KIND=snn T=3 CARRY=1 ROUND=1 bash scripts/wsl_la_dagger.sh
# collects data/la_dagger_${NAME}_r${ROUND}.npz with student data/la_${NAME}_r$((ROUND-1)).pt,
# then retrains (warm start) on la_bc.npz + every dagger round of this lineage so far.
set -u
cd /mnt/c/Users/hapos/Desktop/thesis
D=/mnt/c/Users/hapos/Desktop/thesis
PY=/home/hapos/miniconda3/envs/isaac/bin/python
PREV=$((ROUND-1))
LOG=archive/LA_cpg_residual/dagger_${NAME}.log
echo "=== $NAME round $ROUND: collect ===" >> $LOG
LA_LOG=/home/hapos/la/dagger_${NAME}_r${ROUND}.log bash scripts/wsl_la.sh la_collect.py --mode dagger \
   --student $D/data/la_${NAME}_r${PREV}.pt --T ${T:-0} --carry ${CARRY:-0} --beta ${BETA:-0} \
   --num-envs 256 --steps ${STEPS:-800} --hold 400 --seed $((100+ROUND)) --out $D/data/la_dagger_${NAME}_r${ROUND}.npz
grep la_collect /home/hapos/la/dagger_${NAME}_r${ROUND}.log | tail -3 >> $LOG
DATA=data/la_bc.npz
for r in $(seq 1 $ROUND); do DATA="$DATA,data/la_dagger_${NAME}_r${r}.npz"; done
echo "=== $NAME round $ROUND: train on $DATA ===" >> $LOG
EXTRA=""
[ "${CARRY:-0}" = "1" ] && EXTRA="--carry"
$PY scripts/la_distill.py --kind $KIND --T ${T:-3} $EXTRA --init data/la_${NAME}_r${PREV}.pt \
   --data $DATA --epochs ${EPOCHS:-40} --out data/la_${NAME}_r${ROUND}.pt 2>&1 | grep -v -i warn >> $LOG
echo ROUND_DONE >> $LOG
