#!/usr/bin/env bash
# L-A: the exact single-env L8/L4 forward test (Play task, 1 env, vx 0.5 held, 1000 steps) for the
# key arms, so CoT is comparable with L8's numbers (MLP 0.15). Single-env episodes are near
# replicates (L8: the MLP gives identical numbers in all 3), so one episode per policy.
set -u
cd /mnt/c/Users/hapos/Desktop/thesis
D=/mnt/c/Users/hapos/Desktop/thesis/data
LA_LOG=/home/hapos/la/walk_l8protocol.log bash scripts/wsl_la.sh la_walktest.py --episodes 1 --force-command 0.5,0,0 \
  --dump-episodes '' --out-json /mnt/c/Users/hapos/Desktop/thesis/archive/LA_cpg_residual/walk_l8protocol.json \
  --spec mlp:mlp:mlp:0:0 --spec mlpcpg_fb:cpg:$D/la_fb_mlp.pt:0:0 \
  --spec snncpg_fb_t3_l0.3:cpg:$D/la_fb_t3_l0.3.pt:3:1 --spec snncpg_fb_t2_l0.3:cpg:$D/la_fb_t2_l0.3.pt:2:1 \
  --spec snncpg_fb_t2_l0.1:cpg:$D/la_fb_t2_l0.1.pt:2:1 --spec direct_t2_l0.1:snn:$D/la_direct_t2_l0.1.pt:2:1 \
  --spec direct_t2_l0.3:snn:$D/la_direct_t2_l0.3.pt:2:1
grep -E '^\[' /home/hapos/la/walk_l8protocol.log | grep -v -E 'INFO|Warn|Info' > archive/LA_cpg_residual/walk_l8protocol.log
