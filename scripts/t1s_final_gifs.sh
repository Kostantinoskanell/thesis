#!/usr/bin/env bash
# T1-S final GIFs beyond the per-cell t1s_clips set (rules declared in PROGRESS before rendering):
#  * side-by-side teacher | S_star, k=0 (first recorded episode of the cell, seed 5001), 5 cells;
#  * one FAIL GIF per arm at its hardest failing stairs level (--pick fail = first recorded non-success episode);
#  Archive copies: RARGS="--w 360 --h 270 --stride 5"; full-res copies (default size) are in assets/t1_terrain/t1s_final/gifs_fullres/.
#  * Isaac vs MuJoCo (sim2sim) side-by-side for S_star, first episode, stairs_up_10 / stairs_up_15.
set -u
cd "$(dirname "$0")/.."
PY=C:/Users/hapos/miniconda3/envs/nmc/python.exe
F=assets/t1_terrain/t1s_final; T=$F/traj/t1s_final_5001; TI=$F/tiles_5001.npz
O=${OUT:-archive/T1_terrain_walker/t1s/final_gifs}; mkdir -p $O
export OMP_NUM_THREADS=1 KMP_DUPLICATE_LIB_OK=TRUE PYTHONPATH=src PYTHONIOENCODING=utf-8
for c in stairs_up_10 stairs_up_15 stairs_down_20 rough_08 boxes_15; do
  [ -s $O/sbs_teacher_vs_Sstar_$c.gif ] || $PY scripts/t1_render.py ${RARGS:-} --tiles $TI --panel ${T}_teacher.npz:$c:0:teacher --panel ${T}_S_star.npz:$c:0:S_star-SNN --out $O/sbs_teacher_vs_Sstar_$c.gif
done
for ac in teacher:stairs_up_20 S_star:stairs_up_20 S_star:gap_30 s3a:stairs_down_25 blind_s1:stairs_up_15 blind_s1:stairs_down_25 \
          s4_rma_snn:stairs_down_25 s4_rma_gru:stairs_down_25 s4_plain:stairs_down_25 p_mlp_ref:stairs_up_20; do
  a=${ac%%:*}; c=${ac##*:}
  [ -s $O/fail_${a}_$c.gif ] || $PY scripts/t1_render.py ${RARGS:-} --tiles $TI --pick fail --panel ${T}_$a.npz:$c:0:$a --out $O/fail_${a}_$c.gif
done
for c in stairs_up_10 stairs_up_15; do
  [ -s $O/sim2sim_Sstar_isaac_vs_mujoco_$c.gif ] || $PY scripts/t1_render.py ${RARGS:-} --tiles $TI --panel ${T}_S_star.npz:$c:0:"S_star Isaac" --panel $F/s2s_o/t1s_s2s_S_star_$c.npz:$c:0:"S_star MuJoCo" --out $O/sim2sim_Sstar_isaac_vs_mujoco_$c.gif
done
echo T1S_FINAL_GIFS_DONE
