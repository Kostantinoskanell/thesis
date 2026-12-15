#!/bin/bash
# T1: pause the teacher chain right after the next checkpoint, run a short GPU job, relaunch the chain.
#   nohup setsid bash t1_gpu_window.sh "<t1_wsl.sh args...>" > ~/t1/gpu_window.out 2>&1 &
# Waits for a new model_N.pt (N > current latest), kills chain + trainer (-9: Isaac ignores SIGTERM),
# runs the job via t1_wsl.sh (log ~/t1/gpu_window_job.log), then relaunches t1_teacher_chain.sh.
TH=/mnt/c/Users/hapos/Desktop/thesis
ROOT=/home/hapos/IsaacLab/logs/rsl_rl/t1_go2_rough_teacher
latest() { ls $ROOT/*_t1teacher/model_*.pt 2>/dev/null | sed 's/.*model_\([0-9]*\)\.pt/\1/' | sort -n | tail -1; }
L0=$(latest); echo "$(date +%T) waiting for checkpoint > $L0"
if pgrep -f t1_train_teacher.py > /dev/null; then
  while [ "$(latest)" == "$L0" ]; do sleep 10; done
  sleep 5
fi
echo "$(date +%T) checkpoint $(latest); pausing teacher"
pkill -f t1_teacher_chain.sh; pkill -9 -f t1_train_teacher.py; sleep 15
T1_LOG=/home/hapos/t1/gpu_window_job.log bash $TH/scripts/t1_wsl.sh "$@"
echo "$(date +%T) job exit $?"
cd ~ && nohup setsid bash $TH/scripts/t1_teacher_chain.sh >> /home/hapos/t1/teacher_chain.out 2>&1 < /dev/null &
disown; echo "$(date +%T) TEACHER_RELAUNCHED"
