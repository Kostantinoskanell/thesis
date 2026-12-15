#!/usr/bin/env bash
# T1 teacher training, crash-resilient and resumable. Run in WSL with nohup:
#   nohup setsid bash /mnt/c/Users/hapos/Desktop/thesis/scripts/t1_teacher_chain.sh > /home/hapos/t1/teacher_chain.out 2>&1 < /dev/null &
# Loop: find the newest run dir (*_t1teacher) that has checkpoints, resume from its highest model_N.pt with
# --resume --load_run <dir> --checkpoint model_N.pt (rsl_rl continues the iteration counter in a new run dir);
# fresh start if none. If the trainer exits (crash, kill) before MAX_ITER, retry (up to MAX_RETRY attempts;
# gives up after 3 consecutive attempts that did not produce a new checkpoint). Lock file prevents 2 copies.
set -u
MAX_ITER=${MAX_ITER:-3000}
MAX_RETRY=${MAX_RETRY:-30}
ROOT=/home/hapos/IsaacLab/logs/rsl_rl/t1_go2_rough_teacher
TH=/mnt/c/Users/hapos/Desktop/thesis
CL=/home/hapos/t1/teacher_chain.log
mkdir -p /home/hapos/t1 $ROOT
exec 9>/home/hapos/t1/teacher_chain.lock
if ! flock -n 9; then echo "$(date '+%F %T') another chain holds the lock; exiting" >> $CL; exit 0; fi

latest_ckpt() {  # prints "<run_dir> <iter>" of the highest checkpoint over all run dirs, or nothing
  for d in $(ls -d $ROOT/*_t1teacher 2>/dev/null); do
    for f in $d/model_*.pt; do [ -e "$f" ] && echo "$d $(basename $f .pt | sed 's/model_//')"; done
  done | sort -k2 -n | tail -1
}

no_progress=0
for attempt in $(seq 1 $MAX_RETRY); do
  if pgrep -f "t1_train_teacher.py" >/dev/null; then echo "$(date '+%F %T') trainer already running; exiting" >> $CL; exit 0; fi
  LC=$(latest_ckpt)
  if [ -n "$LC" ]; then
    RUN=$(echo $LC | cut -d' ' -f1); IT=$(echo $LC | cut -d' ' -f2)
    REMAIN=$((MAX_ITER - 1 - IT))  # rsl_rl names the final checkpoint model_<MAX_ITER-1>
    if [ $REMAIN -le 0 ]; then echo "$(date '+%F %T') teacher DONE at $IT" >> $CL; exit 0; fi
    echo "$(date '+%F %T') attempt $attempt: resume $(basename $RUN) model_$IT ($REMAIN left)" >> $CL
    T1_LOG=/home/hapos/t1/teacher_train.log bash $TH/scripts/t1_wsl.sh t1_train_teacher.py \
      --task T1-Go2-Rough-Teacher-v0 --headless --num_envs 4096 --seed 1 --max_iterations $REMAIN \
      --resume --load_run $(basename $RUN) --checkpoint model_${IT}.pt agent.run_name=t1teacher
    RC=$?
  else
    IT=-1
    echo "$(date '+%F %T') attempt $attempt: fresh start" >> $CL
    T1_LOG=/home/hapos/t1/teacher_train.log bash $TH/scripts/t1_wsl.sh t1_train_teacher.py \
      --task T1-Go2-Rough-Teacher-v0 --headless --num_envs 4096 --seed 1 --max_iterations $MAX_ITER \
      agent.run_name=t1teacher
    RC=$?
  fi
  NEW=$(latest_ckpt | cut -d' ' -f2)
  echo "$(date '+%F %T') trainer exit $RC, latest checkpoint ${NEW:-none}" >> $CL
  if [ "${NEW:--1}" -ge "$((MAX_ITER - 1))" ] 2>/dev/null; then echo "$(date '+%F %T') teacher DONE" >> $CL; exit 0; fi
  if [ "${NEW:--1}" -le "$IT" ] 2>/dev/null; then no_progress=$((no_progress+1)); else no_progress=0; fi
  if [ $no_progress -ge 3 ]; then echo "$(date '+%F %T') 3 attempts without a new checkpoint; giving up" >> $CL; exit 1; fi
  sleep 30
done
echo "$(date '+%F %T') MAX_RETRY reached" >> $CL
