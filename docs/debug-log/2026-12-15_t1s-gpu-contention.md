# 2026-12-15: T1-S. Two Isaac jobs on the 8 GB GPU stalled each other for ~3.5 h (S4 training + the G2 per-level sweep)

**Symptom** (found by the coordinator at 00:30).
* S4 (`t1s_tgrl.py --rma rma-gru-z16`, 2048 envs) went from ≈ 11 s/iteration to ≈ 2,900 s/iteration once the G2 sweep
  (`t1_eval.py`, 2 arms × 32 cells × 16 envs) started on the same GPU. It reached only iteration 38 in about 4 h.
* The sweep's first arm took 13,616 s, against minutes when run alone.
* GPU at 100 %, 7.9 of 8.0 GB used; WSL had about 2 GB of RAM free.

**Cause.** My decision to run the "small" sweep beside S4. Earlier pairings (S1 DAgger + the 512-env lr pilot; S1b +
screens) fitted, so I assumed this one would. With 2048 RMA envs plus a recurrent (GRU) sequential BPTT, plus
a second Isaac Lab instance, GPU memory was oversubscribed. Under WSL this degrades by orders of magnitude rather than
failing cleanly. The earlier "CUDA unknown error" of the spiking-adapter arm (debug-log
2026-12-14_t1s-s4-cuda-crash.md) is probably the same memory pressure.

**Action** (00:35, on the coordinator's instruction).
* S4 killed by PID: both chains `t1s_s4.sh` / `t1s_s4b.sh`, then the trainer. The sweep was left to finish.
* GRU arm: resumes from its iteration-25 checkpoint. Log rows 25–38 were removed from `log.csv`; the full contention
  log is kept as `archive/T1_terrain_walker/t1s/s4_gru_log_contention_it0-38.csv`.
* Spiking-adapter arm: no checkpoint, so it restarts from scratch with the split replay. The plain arm had not started.
* New queue `scripts/t1s_night.sh`:
  1. wait for an exclusive GPU (no Isaac python running);
  2. teacher on the identical g2sweep protocol;
  3. S4;
  - each step waits for the GPU to be free.

**Rule from now on:** one Isaac job on the GPU at a time. CPU-only work (MuJoCo rendering, sim-to-sim, analysis) may
overlap.
