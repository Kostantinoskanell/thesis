#!/usr/bin/env bash
# I9 strictly sequential GPU queue (one Isaac job at a time; idempotent: i9_probe skips (tag, driver) rows already in
# the CSV). Stages: s2 = Step 2 diagnostic rollouts (no training); s3 = Step 3 (PLAN.md section 3.1): train (c) and c0,
# tuning run, automatic selection, main C1 evaluation, regression evaluation. Each sub-step is idempotent.
#   MSYS_NO_PATHCONV=1 wsl.exe -e bash -lc "cd ~; nohup setsid bash /mnt/c/Users/hapos/Desktop/thesis/scripts/i9_queue.sh s2 > /home/hapos/t1/i9_queue.out 2>&1 < /dev/null & disown"
set -u
TH=/mnt/c/Users/hapos/Desktop/thesis
A=$TH/assets/t1_terrain
S=$A/t1s_final/S_star_g1none_it150.pt
TE=$A/teacher/teacher_final.pt
P=$A/t1s_final/p_mlp_ref.pt
O=$A/i9
SK=p_dsnn+scan64+nc
gpu_free() { while pgrep -f "envs/isaac/bin/python" >/dev/null; do sleep 30; done; }
STAGE=${1:-s2}
mkdir -p $O/s2
if [ "$STAGE" = s2 ]; then
  CMDS="fwd03:0.3:0:0,fwd06:0.6:0:0,bwd06:-0.6:0:0,latp03:0:0.3:0,yawp05:0:0:0.5,yawp10:0:0:1.0"
  D="S_star=$SK:$S;teacher=teacher:$TE;p_mlp_ref=p_mlp:$P;S_int8=int8:$S;S_hyb_hipab=$SK:$S@hyb:hipab;S_hyb_legs=$SK:$S@hyb:legs"
  D="$D;S_dither=$SK:$S@dither:16:0.1;mlp_dither=p_mlp:$P@dither:16:0.1;S_scanfreeze=$SK:$S@scanfreeze;S_cmdgain13=$SK:$S@cmdgain:1.3"
  for try in 1 2 3; do
    gpu_free
    T1_LOG=/home/hapos/t1/i9_s2.log bash $TH/scripts/t1_wsl.sh i9_probe.py --drivers "$D" --tag i9s2_9101 \
      --cells flat,rough_04 --cmds "$CMDS" --episodes 16 --num-rows 4 --terrain-seed 9101 --spawn-seed 9201 \
      --out-csv $O/s2/s2.csv --rates-json $O/s2/rates.json --log-dir $O/s2/steps --log-eps 8 \
      --record 1 --rec-dir $O/s2/traj --export-terrain $O/s2/tiles_i9s2_9101.npz && break
    sleep 20
  done
  echo "$(date +%T) I9_S2_DONE"
fi

# ------------------------------------------------------------------ Step 3 (PLAN.md; run only after PLAN.sha256 exists)
if [ "$STAGE" = s3 ]; then
  [ -f $TH/archive/I9_yaw_wobble/PLAN.sha256 ] || { echo "NO LOCKED PLAN: refusing"; exit 1; }
  mkdir -p $O/carry $O/refit $O/tune $O/main $O/reg
  for try in 1 2 3; do
    [ -f $O/carry/carry_final.pt ] && break
    gpu_free
    T1_LOG=/home/hapos/t1/i9_carry.log bash $TH/scripts/t1_wsl.sh i9_carry_train.py --base $S --out-dir $O/carry --iters 100
    sleep 20
  done
  echo "$(date +%T) I9_CARRY_DONE"
  for try in 1 2 3; do
    [ -f $O/refit/carry_final.pt ] && break
    gpu_free
    T1_LOG=/home/hapos/t1/i9_refit.log bash $TH/scripts/t1_wsl.sh i9_carry_train.py --base $S --out-dir $O/refit --iters 100 --no-alpha
    sleep 20
  done
  echo "$(date +%T) I9_REFIT_DONE"
  C13="fwd03:0.3:0:0,fwd06:0.6:0:0,fwd10:1.0:0:0,bwd03:-0.3:0:0,bwd06:-0.6:0:0,latp03:0:0.3:0,latm03:0:-0.3:0,yawp05:0:0:0.5,yawm05:0:0:-0.5,yawp10:0:0:1.0,yawm10:0:0:-1.0,fwdyawp:0.5:0:0.5,fwdyawm:0.5:0:-0.5"
  PI="0.1:0.5:1.2"
  D="S_star=$SK:$S;teacher=teacher:$TE"
  for b in 025 040 055 070; do D="$D;S_ema_$b=$SK:$S@ema:0.${b:1:2}"; done
  D="$D;S_pi_kp03_ki05=$SK:$S@pi:0.3:0.5:$PI;S_pi_kp03_ki15=$SK:$S@pi:0.3:1.5:$PI;S_pi_kp06_ki05=$SK:$S@pi:0.6:0.5:$PI;S_pi_kp06_ki15=$SK:$S@pi:0.6:1.5:$PI"
  for try in 1 2 3; do
    gpu_free
    T1_LOG=/home/hapos/t1/i9_tune.log bash $TH/scripts/t1_wsl.sh i9_probe.py --drivers "$D" --tag i9tune_9102 \
      --cells flat,rough_04 --cmds "$C13" --episodes 16 --num-rows 4 --terrain-seed 9102 --spawn-seed 9202 \
      --out-csv $O/tune/tune.csv --rates-json $O/tune/rates.json && break
    sleep 20
  done
  echo "$(date +%T) I9_TUNE_DONE"
  # selection needs pandas (not in the WSL python3 / isaac env): if choice.json is missing, run
  #   C:/Users/hapos/miniconda3/envs/nmc/python.exe scripts/i9_select.py --csv .../tune/tune.csv --out .../choice.json
  # on Windows (same script, same rule) and relaunch; the queue then continues from here.
  [ -f $O/choice.json ] || python3 $TH/scripts/i9_select.py --csv $O/tune/tune.csv --out $O/choice.json > $O/choice.log 2>&1 || \
    /home/hapos/miniconda3/envs/isaac/bin/python $TH/scripts/i9_select.py --csv $O/tune/tune.csv --out $O/choice.json > $O/choice.log 2>&1
  [ -f $O/choice.json ] || { echo "selection failed"; exit 1; }
  # chosen modifiers (arm name -> modifier string)
  mod() { case "$1" in S_ema_*) b=${1#S_ema_}; echo "@ema:0.${b:1:2}";; S_pi_kp03_ki05) echo "@pi:0.3:0.5:$PI";;
          S_pi_kp03_ki15) echo "@pi:0.3:1.5:$PI";; S_pi_kp06_ki05) echo "@pi:0.6:0.5:$PI";; S_pi_kp06_ki15) echo "@pi:0.6:1.5:$PI";; esac; }
  CE=$(/home/hapos/miniconda3/envs/isaac/bin/python -c "import json;print(json.load(open('$O/choice.json'))['choice']['ema'])")
  CP=$(/home/hapos/miniconda3/envs/isaac/bin/python -c "import json;print(json.load(open('$O/choice.json'))['choice']['pi'])")
  ME=$(mod $CE); MP=$(mod $CP)
  echo "$(date +%T) chosen ema=$CE ($ME) pi=$CP ($MP)"
  CA=$O/carry/carry_final.pt; RF=$O/refit/carry_final.pt
  FIX="S_star=$SK:$S;S_ema=$SK:$S$ME;S_pi=$SK:$S$MP;S_ema_pi=$SK:$S$ME$MP;S_carry=carry:$CA;S_refit=carry:$RF"
  INT="S_int8=int8:$S;S_ema_int8=int8:$S$ME;S_pi_int8=int8:$S$MP;S_ema_pi_int8=int8:$S$ME$MP;S_carry_int8=carryint:$CA"
  for try in 1 2 3; do
    gpu_free
    T1_LOG=/home/hapos/t1/i9_main.log bash $TH/scripts/t1_wsl.sh i9_probe.py --drivers "$FIX;teacher=teacher:$TE;p_mlp_ref=p_mlp:$P;$INT" \
      --tag i9main_9103 --cells flat,rough_04 --cmds "$C13" --episodes 32 --num-rows 4 --terrain-seed 9103 --spawn-seed 9203 \
      --out-csv $O/main/main.csv --rates-json $O/main/rates.json --record 1 --rec-dir $O/main/traj \
      --export-terrain $O/main/tiles_i9main_9103.npz && break
    sleep 20
  done
  echo "$(date +%T) I9_MAIN_DONE"
  for try in 1 2 3; do
    gpu_free
    T1_LOG=/home/hapos/t1/i9_reg.log bash $TH/scripts/t1_wsl.sh i9_probe.py --drivers "$FIX;$INT" \
      --tag i9reg_9104 --cells flat,rough_04,slope_up_20,stairs_up_10 --cmds t1 --episodes 32 --num-rows 1 \
      --terrain-seed 9104 --spawn-seed 9204 --out-csv $O/reg/reg.csv --rates-json $O/reg/rates.json && break
    sleep 20
  done
  echo "$(date +%T) I9_S3_ALL_DONE"
fi
