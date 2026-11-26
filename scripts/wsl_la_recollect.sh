#!/usr/bin/env bash
# L-A: re-collect the five DAgger files with the SAME student checkpoints, settings and seeds as the
# original collections (wsl_la_dagger.sh / the snnfb round), after the originals were accidentally
# overwritten. Two parallel streams. WSL isaac env.
set -u
cd /mnt/c/Users/hapos/Desktop/thesis
D=/mnt/c/Users/hapos/Desktop/thesis
col() {  # name student T carry beta seed
  LA_LOG=/home/hapos/la/recollect_$1.log bash scripts/wsl_la.sh la_collect.py --mode dagger --student $D/data/$2 \
     --T $3 --carry $4 --beta $5 --num-envs 256 --steps 800 --hold 400 --seed $6 --out $D/data/la_dagger_$1.npz
  echo "$1: $(grep 'la_collect\] saved' /home/hapos/la/recollect_$1.log | sed 's/.*terminations/terminations/')" >> archive/LA_cpg_residual/recollect.log
}
( col mlp_r1 la_mlp_r0.pt 0 0 0 101; col mlp_r2 la_mlp_r1.pt 0 0 0 102; col snnfb_r1 la_snnfb_r0.pt 3 1 0 201 ) &
sleep 30
col snn_t3c_r1 la_snn_t3c_r0.pt 3 1 0.3 101; col snn_t3c_r2 la_snn_t3c_r1.pt 3 1 0 102
wait
echo RECOLLECT_DONE >> archive/LA_cpg_residual/recollect.log
