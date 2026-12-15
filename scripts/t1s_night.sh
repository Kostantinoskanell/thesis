#!/usr/bin/env bash
# T1-S strictly sequential GPU queue (after the 2026-12-15 00:30 contention stall; debug-log 2026-12-15_t1s-gpu-contention.md):
#  1. wait until no Isaac python process is running (the g2sweep eval finishes);
#  2. teacher on the identical g2sweep protocol (tag g2sweep, num-rows 1, seeds 1234/100, 16 eps, all cells);
#  3. S4 (t1s_s4.sh: b-rma-snn from scratch with split replay, b-rma-gru resumes from its it-25 ckpt, b-plain), then screen.
# Every step waits for an exclusive GPU. Idempotent (each step skips finished work).
set -u
TH=/mnt/c/Users/hapos/Desktop/thesis
A=$TH/assets/t1_terrain
gpu_free() { while pgrep -f "envs/isaac/bin/python" >/dev/null; do sleep 60; done; }
gpu_free
bash $TH/scripts/t1s_screen.sh g2sweep "teacher=teacher:$A/teacher/teacher_final.pt" all
echo "$(date +%T) NIGHT_TEACHER_SWEEP_DONE"
gpu_free
IMIT=none LR=1e-5 TASK=T1-Go2-Rough-RMA-v0 ITERS=300 bash $TH/scripts/t1s_s4.sh
echo "$(date +%T) T1S_NIGHT_ALL_DONE"
