#!/bin/bash
cd /home/ricky-stanicky/Bobot_Kanellos/thesis
export MUJOCO_GL=egl OMP_NUM_THREADS=1
for a in "e1 0 31004 0 e1_U116_net0_seed31004_ep0" "e1 0 31006 0 e1_U11_net0_seed31006_ep0" \
         "drop 2 7013 0 drop_net2_seed7013_ep0" "cmd_latency 0 8005 0 cmd_latency_net0_seed8005_ep0" \
         "steer_bias 1 8000 3 steer_bias_net1_seed8000_ep3" "none 0 8000 1 none_net0_seed8000_ep1"; do
  .venv/bin/python scripts/bl_gifs.py $a
done
echo ALLDONE
