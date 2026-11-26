#!/usr/bin/env bash
# L-A final evaluation: every arm in one batched Isaac launch (17 envs each, see wsl_la_walk_final.sh).
set -u
cd /mnt/c/Users/hapos/Desktop/thesis
D=/mnt/c/Users/hapos/Desktop/thesis/data
S=""
add() { S="$S --spec $1"; }
add mlp:mlp:mlp:0:0
add cpg_only:cpgonly:$D/la_cpg.pt:0:0
add mlpcpg_osc:cpg:$D/la_final_mlp.pt:0:0
add mlpcpg_fb:cpg:$D/la_fb_mlp.pt:0:0
add snncpg_osc_t3:cpg:$D/la_snn_t3c_r2b.pt:3:1
for a in t3_l0.015:3 t3_l0.1:3 t3_l0.3:3 t2_l0.015:2 t2_l0.1:2 t2_l0.3:2 t1_l0.1:1 t1_l0.3:1; do
  n=${a%%:*}; T=${a##*:}; add snncpg_fb_$n:cpg:$D/la_fb_$n.pt:$T:1
done
for a in t3_l0.015:3 t2_l0.015:2 t2_l0.1:2 t3_l0.1:3 t1_l0.1:1; do
  n=${a%%:*}; T=${a##*:}; [ -f $D/la_direct_$n.pt ] && add direct_$n:snn:$D/la_direct_$n.pt:$T:1
done
for a in t3_carry:3 t2_carry:2 t1_carry:1 t1_carry_sp0.1:1; do
  n=${a%%:*}; T=${a##*:}; add l8_$n:snn:$D/l8_$n.pt:$T:1
done
OUT=${OUT:-walk_final.json} bash scripts/wsl_la_walk_final.sh $S
