# 2026-12-04 — L-C3: full-stack workers are ~1 GB RSS each; with a 4.1 GB distillation job the 5 GB budget forces gating

**Track:** L-C3 (`archive/LC3_speed_tracking/`), shared machine (AV 4 workers, D-A2 3 workers running).

## Symptom
The L-C3 budget is ≤ 3 CPU workers and ≤ 5 GB total RSS. Measured while calibrating:
* each `lc3_run.py` worker: **1.0–1.06 GB RSS** (the parent is 45 MB);
* PPO candidate training (`lc3_ppo.py`, 256 envs, CUDA): 2.35 GB;
* speed-weighted distillation (`l9_distill.py` on 6 data files): **4.13 GB peak** (`/usr/bin/time -v`).

Running 2 calibration workers next to a distillation job would have meant ≈ 6.2 GB.

## Cause
Every worker imports torch (the SNN v2 navigator controller is a torch module), so each forked worker carries
its own ~0.9 GB of torch/CUDA-library pages after the first episode. The L-C runner's parent does not import torch
before forking, so nothing is shared copy-on-write. The distillation job holds all windows of ~4.6 M states on the
host before moving them to the GPU.

## Fix (execution-only, no result affected)
* Calibration: paused by hand (exact PIDs) while the seed-0 distillation ran, resumed afterwards (the runner is
  resumable: one complete JSON line per finished episode; the file was re-validated, 4200/4200 unique rows, exactly
  the registered (arm, net, seed) set).
* Screening: `archive/LC3_speed_tracking/logs/gate_run.sh`, a scheduler that starts the (resumable) runner with 2
  workers and stops it, by exact PID (parent + its direct children), whenever an `l9_distill.py` process is running.
  Never `pkill -f` / `pgrep -f`.
* Each episode is self-contained (fresh env, freshly seeded navigator and walker), so a stop/resume cannot change any
  row; the runner's parity with archived L-C/L-C2 rows was checked separately (120/120).

## Side note (trivial, caught by the parity check)
The first parity run reported `traj` mismatches on every trajectory row: the live row holds tuples, the archived
JSONL holds lists. Comparing after a `json.loads(json.dumps(row))` round trip gives 120/120 identical.

## Lesson
Budget full-stack workers at ~1 GB each, not ~0.3 GB. On this machine a 5 GB budget means: 3 workers alone, or 2
workers next to a PPO job, or 0 workers next to a distillation job.
