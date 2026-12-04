#!/bin/bash
cd /home/ricky-stanicky/Bobot_Kanellos/thesis
. .venv/bin/activate
export OMP_NUM_THREADS=1
while kill -0 33898 2>/dev/null; do sleep 10; done
python scripts/s4_runner.py --exp ev_steer_bias,ev_cmd_latency,ev_e1,ev_none,ev_lidar_yaw --workers 2 > archive/S4_homeostatic_gate/logs/eval_gate.log 2>&1
