#!/usr/bin/env bash
# E7 (archive/E7_heldout_family/): train one 3-family DR-frozen SNN v2 net (held-out family = steer_bias).
# = scripts/p4_train_chain.sh "dr" branch (same trainer, flags, epochs, lr, DAgger schedule), with
#   base data rounds 0-9 + 900 (= P4 round 400 minus its steer_bias episodes, scripts/e7_collect.py filter)
#   and the two SNN-driven DAgger rounds collected from the 3-family DR distribution (e7_collect.py collect).
#   bash scripts/e7_train_chain.sh <seed>      (W = collection workers, default 3; resumable)
set -eu
cd "$(dirname "$0")/.."
. .venv/bin/activate
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 KMP_DUPLICATE_LIB_OK=TRUE
export NMC_T2_DATA=$PWD/data/e7 NMC_T2_CACHE=$PWD/data/e7/cache
seed=$1; W=${W:-3}; HO=steer_bias
case "$seed" in 0|1|2) ;; *) echo "seed must be 0, 1 or 2"; exit 2;; esac
L=archive/E7_heldout_family/logs; mkdir -p $L
BASE=0,1,2,3,4,5,6,7,8,9
R="--tsteps 5 --clip 1.0 --detach-reset --select best --encoding direct --readout membrane --no-carry --events sd:theta=0.01"
train() {
  out=$1; log=$2; shift 2
  if [ ! -f "$out" ]; then
    python -W ignore -u scripts/t2_train_snn_seq.py --seed $seed $R --out "$out" "$@" > "$log" 2>&1
  fi
  tail -n 1 "$log"
}
collect() {
  rid=$1; drv=$2
  if [ ! -f data/e7/round${rid}.npz ]; then
    python -u scripts/e7_collect.py collect --holdout $HO --rid $rid --mode dr --beta 0 --episodes 100 \
        --workers $W --student "snn:$drv" > $L/collect_round${rid}.log 2>&1
  fi
  tail -n 1 $L/collect_round${rid}.log
}
A=assets/snn_v2_dr3; mkdir -p $A
[ -f data/e7/round900.npz ] || { echo "missing data/e7/round900.npz"; exit 1; }
rounds=$BASE,900
train $A/base_seed$seed.pt $L/train_dr3_base_seed$seed.log --rounds $rounds --epochs 12 --lr 5e-4
drv=$A/base_seed$seed.pt
for k in 1 2; do
  rid=$(( 900 + 10 * seed + k ))
  collect $rid $drv
  rounds=$rounds,$rid
  train $A/dagger${k}_seed$seed.pt $L/train_dr3_dagger${k}_seed$seed.log --rounds $rounds \
      --val-base-rounds $BASE,900 --init $drv --epochs 4 --lr 2e-4
  drv=$A/dagger${k}_seed$seed.pt
done
cp -n $drv $A/snn_v2_dr3_seed$seed.pt
sha256sum $A/snn_v2_dr3_seed$seed.pt
echo "chain dr3 seed $seed done"
