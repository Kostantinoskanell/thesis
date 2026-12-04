#!/usr/bin/env bash
# M12p (archive/M12p_motion_input): DAgger chain in mover worlds for one arm, training seeds 0 1 2 in turn.
#   arm = motion : SNN v2 + slow event trace (in_dim 169), warm start assets/m12p/init_motion_seed<s>.pt
#   arm = ctrl   : same-recipe control, SNN v2 input (in_dim 105), warm start assets/snn_v2/snn_v2_seed<s>.pt
# Identical recipe for both arms (only --events / --init differ):
#   r0 : fine-tune on T2 rounds 0-9 + the shared teacher-driven mover round 1200 (600 eps)       4 epochs, Adam 2e-4 cosine
#   k=1,2 : the current net drives 200 mover-world episodes (beta 0, T1 labels; m12p_collect.py), then
#           fine-tune from the current net on everything so far                                  4 epochs, Adam 2e-4 cosine
#   final = r2 -> assets/m12p/<arm>_seed<s>.pt
# Validation split: the original rounds-0-9 split (--val-base-rounds) + 10 % of the added episodes; best val epoch.
# Round ids: rid = 1200 + 10 * (1 + 3 * armidx + s) + k  (armidx motion 0, ctrl 1) -> 1211 ... 1262.
# Env: W = collection workers (default 2). Resumable (existing rounds / checkpoints are skipped).
set -eu
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 KMP_DUPLICATE_LIB_OK=TRUE
export NMC_T2_DATA=$PWD/data/m12p NMC_T2_CACHE=   # no dataset cache: each round set is built once
PY=.venv/bin/python
arm=$1; W=${W:-2}; SEEDS=${SEEDS:-0 1 2}
case $arm in
  motion) ai=0; EV="sdtrace:theta=0.01,nmax=3,leak=1.0,lam=0.9"; drvkind=motion;;
  ctrl)   ai=1; EV="sd:theta=0.01,nmax=3,leak=1.0"; drvkind=frozen;;
  *) echo "arm must be motion or ctrl"; exit 2;;
esac
L=archive/M12p_motion_input/logs; A=assets/m12p; mkdir -p $L $A
BASE=0,1,2,3,4,5,6,7,8,9
R="--tsteps 5 --clip 1.0 --detach-reset --select best --encoding direct --readout membrane --no-carry --epochs 4 --lr 2e-4 --events $EV"
[ -f data/m12p/round1200.npz ] || { echo "missing data/m12p/round1200.npz"; exit 1; }
for s in $SEEDS; do
  if [ $arm = motion ]; then init=$A/init_motion_seed$s.pt; else init=assets/snn_v2/snn_v2_seed$s.pt; fi
  rounds=$BASE,1200
  out=$A/${arm}_r0_seed$s.pt
  [ -f $out ] || $PY -W ignore -u scripts/m12p_train.py --seed $s $R --rounds $rounds --val-base-rounds $BASE \
      --init $init --out $out > $L/train_${arm}_r0_seed$s.log 2>&1
  tail -n 1 $L/train_${arm}_r0_seed$s.log
  drv=$out
  for k in 1 2; do
    rid=$(( 1200 + 10 * (1 + 3 * ai + s) + k ))
    [ -f data/m12p/round$rid.npz ] || $PY -u scripts/m12p_collect.py --rid $rid --beta 0 --episodes 200 --workers $W \
        --student $drvkind:$drv > $L/collect_round$rid.log 2>&1
    tail -n 1 $L/collect_round$rid.log
    rounds=$rounds,$rid
    out=$A/${arm}_r${k}_seed$s.pt
    [ -f $out ] || $PY -W ignore -u scripts/m12p_train.py --seed $s $R --rounds $rounds --val-base-rounds $BASE \
        --init $drv --out $out > $L/train_${arm}_r${k}_seed$s.log 2>&1
    tail -n 1 $L/train_${arm}_r${k}_seed$s.log
    drv=$out
  done
  cp -n $drv $A/${arm}_seed$s.pt
  sha256sum $A/${arm}_seed$s.pt
done
echo "chain $arm done"
