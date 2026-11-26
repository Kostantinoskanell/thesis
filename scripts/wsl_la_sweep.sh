#!/usr/bin/env bash
# L-A final arms: every arm retrained (warm start) on the SAME aggregated data
# (teacher BC + all DAgger rounds of both lineages). WSL isaac env, GPU.
#   PARENT=data/la_snn_t3c_r2.pt MLP_PARENT=data/la_mlp_r2.pt ARMS="t3:0.015 t2:0.1 ..." bash scripts/wsl_la_sweep.sh
# arm syntax:  T:lambda  (carry always on; enc penalty = lambda for lambda >= 0.05, else 0) or "mlp"
set -u
cd /mnt/c/Users/hapos/Desktop/thesis
PY=/home/hapos/miniconda3/envs/isaac/bin/python
LOG=archive/LA_cpg_residual/${SWEEP_LOG:-sweep.log}
DATA=data/la_bc.npz
for f in data/la_dagger_*_r*.npz; do DATA="$DATA,$f"; done
echo "data: $DATA" >> $LOG
for arm in $ARMS; do
  if [ "$arm" = "mlp" ]; then
    echo "=== mlp+cpg final ===" >> $LOG
    $PY scripts/la_distill.py --kind mlp --init $MLP_PARENT --data $DATA --epochs ${EPOCHS:-40} \
        --out data/la_${TAG:-final}_mlp.pt 2>&1 | grep --line-buffered -v -i warn >> $LOG
    continue
  fi
  T=${arm%%:*}; L=${arm##*:}
  ENC=0; awk "BEGIN{exit !($L >= 0.05)}" && ENC=$L
  echo "=== snn T=$T carry lambda=$L enc=$ENC ===" >> $LOG
  $PY scripts/la_distill.py --kind snn --T $T --carry --init $PARENT --data $DATA --epochs ${EPOCHS:-40} --win-batch ${WINB:-32} \
      --firing-penalty $L --enc-penalty $ENC --out data/la_${TAG:-final}_t${T}_l${L}.pt 2>&1 | grep --line-buffered -v -i warn >> $LOG
done
echo SWEEP_DONE >> $LOG
