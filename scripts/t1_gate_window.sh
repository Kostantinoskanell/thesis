#!/usr/bin/env bash
# T1 SNN stop-rule decision point (PLAN §7.2), unattended:
#   nohup setsid bash t1_gate_window.sh <tag> <min_iter> > ~/t1/gate_window.out 2>&1 &
# 1. wait until students/s0/ckpt.pt holds iteration >= min_iter
# 2. pause the DAgger pipeline (kill; Isaac ignores SIGTERM -> -9), so the screen runs alone (a concurrent
#    Isaac eval overflows the 8 GB GPU and stalls both)
# 3. export all arms from ckpt.pt; quick Isaac screen: 4 cells x 16 eps, num-rows 1, record all 16, tile export
# 4. relaunch the pipeline (SEEDS=0): seed-0 DAgger resumes from ckpt.pt (replay buffers restart empty:
#    documented seed-0 deviation)
set -u
TAG=$1; MIN=$2
TH=/mnt/c/Users/hapos/Desktop/thesis
A=$TH/assets/t1_terrain
PYI=/home/hapos/miniconda3/envs/isaac/bin/python
ck_iter() { $PYI -c "import torch;print(torch.load('$A/students/s0/ckpt.pt',map_location='cpu',weights_only=False)['iteration'])" 2>/dev/null || echo 0; }
echo "$(date +%T) waiting for ckpt iteration >= $MIN"
while [ "$(ck_iter)" -lt "$MIN" ]; do sleep 60; done
sleep 5
echo "$(date +%T) ckpt iteration $(ck_iter); pausing DAgger"
for p in $(pgrep -f t1_after_teacher.sh); do kill $p; done
for p in $(pgrep -f 't1_wsl.sh t1_dagger'); do kill $p; done
for p in $(pgrep -f 'python.*t1_dagger.py'); do kill -9 $p; done
pkill -f 'sleep 120'; sleep 15
cd $TH && SPEC=$(PYTHONPATH=$TH/src $PYI scripts/t1_snn_gate.py --stage export --tag $TAG | grep ARMS_SPEC | cut -d= -f2-)
echo "$(date +%T) arms: $SPEC"
mkdir -p $A/gate
T1_LOG=/home/hapos/t1/gate_eval.log bash $TH/scripts/t1_wsl.sh t1_eval.py --arms "$SPEC" --tag $TAG --episodes 16 \
  --num-rows 1 --cells flat,rough_04,slope_up_20,stairs_up_10 --terrain-seed 1234 --spawn-seed 100 \
  --out-csv $A/gate/gate_eval.csv --rates-json $A/gate/gate_rates.json --record 16 --rec-dir $A/gate/traj \
  --export-terrain $A/gate/gate_tiles.npz
echo "$(date +%T) GATE_EVAL_DONE exit $?"
cd ~; ARMS=${ARMS:-p_snn,p_mlp,b_snn,b_mlp,b_gru} SEEDS=${RELAUNCH_SEEDS:-0} nohup setsid bash $TH/scripts/t1_after_teacher.sh > /home/hapos/t1/after_teacher.out 2>&1 < /dev/null &
disown; echo "$(date +%T) PIPELINE_RELAUNCHED"
