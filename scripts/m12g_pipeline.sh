#!/usr/bin/env bash
# M12g after step 0 + prereg: relabel the remaining 10 student-driven M12p rounds, relabel the validation set
# (secondary metric), label-ceiling summary, train the 8 cells x 3 seeds (two lanes: sd, trace), offline eval, choice.
set -eu
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 KMP_DUPLICATE_LIB_OK=TRUE
L=archive/M12g_label_consistency/logs
.venv/bin/python -u scripts/m12g_relabel.py --rids 1212,1221,1222,1231,1232,1242,1251,1252,1261,1262 --workers 4 > $L/relabel_rest.log 2>&1
grep -c '"rid"' $L/relabel_rest.log
[ -f data/m12g/valset_cons.npz ] || .venv/bin/python -u scripts/m12g_valset_relabel.py --workers 4 > $L/valset_relabel.log 2>&1
tail -n 1 $L/valset_relabel.log
OMP_NUM_THREADS=4 .venv/bin/python scripts/m12g_offline.py ceiling > $L/ceiling_cons.log 2>&1
lane() { for s in 0 1 2; do .venv/bin/python -W ignore -u scripts/m12g_train.py --seed $s --input $1 --cells all \
    --out-dir assets/m12g > $L/train_$1_seed$s.log 2>&1; grep '"out"' $L/train_$1_seed$s.log; done; }
lane sd & p1=$!
lane trace & p2=$!
wait $p1 $p2
OMP_NUM_THREADS=4 .venv/bin/python scripts/m12g_offline.py eval assets/snn_v2/snn_v2_seed{0,1,2}.pt assets/m12g/*.pt > $L/offline.log 2>&1
.venv/bin/python scripts/m12g_choose.py > $L/choose.log 2>&1
tail -n 30 $L/choose.log
echo "M12G PIPELINE DONE"
