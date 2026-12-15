#!/usr/bin/env bash
# T1 post-teacher pipeline (WSL), idempotent and resumable; re-issue after any laptop sleep:
#   cd ~; nohup setsid bash /mnt/c/Users/hapos/Desktop/thesis/scripts/t1_after_teacher.sh > ~/t1/after_teacher.out 2>&1 < /dev/null & disown
# 1. (re)launch the teacher chain if needed and wait until it logs "teacher DONE"
# 2. copy model_2999.pt (final; rsl_rl numbering) -> assets/t1_terrain/teacher/teacher_final.pt
# 3. teacher SCREENING eval (terrain seed 1234, spawn seed 100, 16 eps/cell, record 2, tile export)  [skips if done]
# 4. DAgger seeds 0,1,2: all 5 arms per process (t1_dagger.py resumes from ckpt.pt; skips finished seeds)
# The teacher acceptance gate (PLAN §2.1) is checked by hand on the screening CSV + GIFs while step 4 runs;
# if it fails, kill this chain (pkill -f t1_after_teacher.sh; pkill -9 -f t1_dagger.py).
set -u
TH=/mnt/c/Users/hapos/Desktop/thesis
A=$TH/assets/t1_terrain
ROOT=/home/hapos/IsaacLab/logs/rsl_rl/t1_go2_rough_teacher
L=/home/hapos/t1/after_teacher.log
exec 8>/home/hapos/t1/after_teacher.lock
if ! flock -n 8; then echo "$(date '+%F %T') another after_teacher holds the lock" >> $L; exit 0; fi
log() { echo "$(date '+%F %T') $*" >> $L; }

# 1. teacher
while ! grep -q "teacher DONE" /home/hapos/t1/teacher_chain.log; do
  if ! pgrep -f t1_teacher_chain.sh > /dev/null && ! pgrep -f t1_train_teacher.py > /dev/null && ! pgrep -f t1_gpu_window.sh > /dev/null; then
    log "teacher chain not running -> relaunch"
    (cd ~; nohup setsid bash $TH/scripts/t1_teacher_chain.sh >> /home/hapos/t1/teacher_chain.out 2>&1 < /dev/null &)
  fi
  sleep 120
done
CK=$(ls $ROOT/*_t1teacher/model_2999.pt 2>/dev/null | head -1)  # final = model_<MAX_ITER-1>; spurious re-runs moved to ../t1_spurious_final
[ -z "$CK" ] && { log "no model_2999.pt found"; exit 1; }
mkdir -p $A/teacher
[ -f $A/teacher/teacher_final.pt ] || { cp $CK $A/teacher/teacher_final.pt; log "copied $CK"; }
TCK=$A/teacher/teacher_final.pt

# 2. screening eval of the teacher (resumable via CSV keys)
mkdir -p $A/screen
for try in 1 2 3; do
  T1_LOG=/home/hapos/t1/screen_eval.log bash $TH/scripts/t1_wsl.sh t1_eval.py --arms teacher=teacher:$TCK \
    --tag screen --episodes 16 --terrain-seed 1234 --spawn-seed 100 --out-csv $A/screen/screen_eval.csv \
    --rates-json $A/screen/screen_rates.json --record 2 --rec-dir $A/screen/traj \
    --export-terrain $A/screen/screen_tiles.npz && break
  log "screen eval attempt $try failed"
done
log "teacher screening eval done"

# 3. DAgger, 3 seeds x 5 arms (ARMS env overrides the arm list, e.g. the attempt-B SNN variant, PLAN 7.3)
for S in ${SEEDS:-0 1 2}; do  # stop rule (PLAN §7.2): attempt judged on seed 0 first -> SEEDS=0
  OUT=$A/students/s$S
  for try in 1 2 3 4 5 6; do
    [ -f $OUT/b_gru_s$S.pt ] && break
    log "dagger seed $S attempt $try"
    T1_LOG=/home/hapos/t1/dagger_s$S.log bash $TH/scripts/t1_wsl.sh t1_dagger.py --arms ${ARMS:-p_snn,p_mlp,b_snn,b_mlp,b_gru} \
      --seed $S --teacher $TCK --out-dir $OUT --iters 600 ${DAGGER_EXTRA:-}
    sleep 20
  done
  log "dagger seed $S finished: $(ls $OUT/*.pt 2>/dev/null | wc -l) files"
done
log "AFTER_TEACHER DONE"
