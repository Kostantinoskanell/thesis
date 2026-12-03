#!/bin/bash
cd /home/ricky-stanicky/Bobot_Kanellos/thesis
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
exec .venv/bin/python scripts/e2b_runner.py --exp actuator_asym,torque_loss,payload,terrain --workers 5
