#!/usr/bin/env bash
# L-A: second attempt at the dense spiking residual parent (the from-scratch lineage fell 4-5/7).
# Both on the union of all data (teacher BC + 2 SNN-lineage + 2 MLP-lineage DAgger rounds), T=3 carry.
#   A = transplant from the L8 T=3 carry walker;  B = continue the from-scratch lineage (r2).
set -u
cd /mnt/c/Users/hapos/Desktop/thesis
PY=/home/hapos/miniconda3/envs/isaac/bin/python
DATA=data/la_bc.npz,data/la_dagger_snn_t3c_r1.npz,data/la_dagger_snn_t3c_r2.npz,data/la_dagger_mlp_r1.npz,data/la_dagger_mlp_r2.npz
WHICH=${WHICH:-A}
if [ "$WHICH" = A ]; then
  $PY scripts/la_distill.py --kind snn --T 3 --carry --transplant data/l8_t3_carry.pt --data $DATA \
      --epochs ${EPOCHS:-60} --win-batch 64 --out data/la_snn_tp_t3c.pt 2>&1 | grep -v -i warn >> archive/LA_cpg_residual/train_snn_v2_A.log
else
  $PY scripts/la_distill.py --kind snn --T 3 --carry --init data/la_snn_t3c_r2.pt --data $DATA \
      --epochs ${EPOCHS:-60} --win-batch 64 --out data/la_snn_t3c_r2b.pt 2>&1 | grep -v -i warn >> archive/LA_cpg_residual/train_snn_v2_B.log
fi
