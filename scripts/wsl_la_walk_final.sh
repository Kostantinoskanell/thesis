#!/usr/bin/env bash
# L-A final batched walk test (one Isaac launch): 17 envs per policy =
#   fwd 0.5 x 5 (forward test), fwd 1.0 x 3, diag 0.3/0.3 x 3, arc 0.5+yaw 0.6 x 3, back -0.4 x 3.
# Usage: OUT=walk_final.json bash scripts/wsl_la_walk_final.sh --spec name:kind:path:T:carry ...
set -u
cd /mnt/c/Users/hapos/Desktop/thesis
D=/mnt/c/Users/hapos/Desktop/thesis
CMDS="0.5,0,0;0.5,0,0;0.5,0,0;0.5,0,0;0.5,0,0;1.0,0,0;1.0,0,0;1.0,0,0;0.3,0.3,0;0.3,0.3,0;0.3,0.3,0;0.5,0,0.6;0.5,0,0.6;0.5,0,0.6;-0.4,0,0;-0.4,0,0;-0.4,0,0"
LA_LOG=/home/hapos/la/${OUT%.json}.log bash scripts/wsl_la.sh la_walktest_multi.py --command-list "$CMDS" \
   --dump "${DUMP:-0,11,14}" --out-json $D/archive/LA_cpg_residual/${OUT} "$@"
grep -E '^\[|LA_EXIT|Traceback' /home/hapos/la/${OUT%.json}.log | grep -v -E 'INFO|Warning|Info' > archive/LA_cpg_residual/${OUT%.json}.log
