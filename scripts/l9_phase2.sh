#!/usr/bin/env bash
# L9 phase 2 on the pre-chosen walker (archive/L9_mujoco_spiking_walker/phase2_choice.json).
# usage: bash scripts/l9_phase2.sh <stage>   stage in: fixed | device | calib | lb_screen | lb_eval
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1
PY=.venv/bin/python
A=archive/L9_mujoco_spiking_walker
R=$A/results/phase2
mkdir -p $R $A/logs/phase2
W=${L9_WORKERS:-3}
ARM=$($PY -c "import json;print(json.load(open('$A/phase2_choice.json'))['choice'])")
SPECS=""; for s in 0 1 2; do SPECS="$SPECS --spec ${ARM}_s$s=data/l9_final/${ARM}_s$s.pt"; done
MLPS=""; for s in 0 1 2; do MLPS="$MLPS --spec mlp_s$s=data/l9_final/mlp_s$s.pt"; done
case $1 in
  fixed)
    $PY scripts/l9_walktest.py --set heldout $SPECS --variant "" --variant q8 --variant q6 --variant q4 --variant q8pc --variant q4pc \
        --variant q8+s16 --workers $W --out $R/fixed_${ARM}.json > $A/logs/phase2/fixed.log 2>&1
    $PY scripts/l9_walktest.py --set heldout --spec teacher=teacher $MLPS --variant "" --variant q8 --variant q4 --workers $W \
        --out $R/fixed_mlps.json > $A/logs/phase2/fixed_mlps.log 2>&1 ;;
  device)
    eval $PY scripts/l9_walktest.py --set heldout $SPECS $(for k in 0 1; do for c in L64 L16 L8 "L16 s2" "L16 s2 d5" "L16 nl2 s2 d5" "L8 nl3 s5 d5" "L16 s2 d5 r1"; do printf -- "--variant 'dev:%s@%s' " "$c" "$k"; done; done) \
        --workers $W --out $R/device_${ARM}.json > $A/logs/phase2/device.log 2>&1 ;;
  calib)
    $PY scripts/l9_calib.py data/l9_final/${ARM}_s0.pt data/l9_final/${ARM}_s1.pt data/l9_final/${ARM}_s2.pt > $A/logs/phase2/calib.log 2>&1 ;;
  lb_screen)
    SH=""
    for g in 0.6 0.45 0.3 0.2; do SH="$SH --shift {\"weak_leg\":\"RL\",\"weak_gain\":$g}"; done
    for m in 4 7 10; do SH="$SH --shift {\"payload_kg\":$m,\"payload_x\":0.1}"; done
    for mu in 0.35 0.25 0.15; do SH="$SH --shift {\"friction\":$mu}"; done
    $PY scripts/l9_walktest.py --set screening $SPECS --spec teacher=teacher $SH --workers $W --out $R/lb_screen.json > $A/logs/phase2/lb_screen.log 2>&1 ;;
  lb_eval)
    SH=$($PY -c "
import json; d=json.load(open('$A/lb_severity.json'))
print(' '.join('--shift ' + json.dumps(v['shift']).replace(' ', '') for v in d['families'].values()))")
    $PY scripts/l9_walktest.py --set heldout $SPECS --variant "" --variant ta --variant tag $SH --shift '{}' \
        --workers $W --out $R/lb_eval.json > $A/logs/phase2/lb_eval.log 2>&1
    $PY scripts/l9_walktest.py --set heldout --spec teacher=teacher $SH --workers $W --out $R/lb_eval_teacher.json \
        > $A/logs/phase2/lb_eval_teacher.log 2>&1 ;;
  *) echo "unknown stage $1"; exit 2;;
esac
echo "stage $1 done"
