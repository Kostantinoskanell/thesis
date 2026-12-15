# 2026-12-15: I11. Seed range collision with RTMA screening; Go2NavEnv's scan is stale at reset and at a world-shift onset

**1. Seed range.** The first I11 range, units 61000–61199 (env seeds 6,100,000+), passed the CSV / JSONL / npz scan
but the literal grep of scripts and preregistrations found `61000..61019` as RTMA (D34) screening seeds
(`scripts/rtma_collect.py`, `scripts/v31_runner.py` SEED_RANGES_USED_BEFORE, both preregistrations). The CSV scan
missed it because those runs' CSVs are not in `archive/` under a seed column. Moved to **67000–67199** (0 hits; the two
literal hits are not seeds: an F5 `e_vel` value and an I3 tuning number). A pilot unit on 61090 had been run and was
deleted. Lesson: always read the literal-grep list of the seed scan, not only `n_hits`.

**2. Stale LiDAR frames.** The I11 labels are computed by analytic ray casting (`nmc.forecast.range_forecast.raycast`).
On a pilot unit the analytic current scan matched the env's `mj_ray` scan to ≤ 1e-6 m on 99.85 % of frames, but
differed by up to 7 m on two frames per episode:
* t = 0: `Go2NavEnv.reset` calls `mj_forward` after placing the robot but *before* placing the obstacles, so the reset
  observation's LiDAR sees the previous episode's (or parked) geom positions;
* the world-shift onset (t = 3 s, crowd / pursuer): `_inject_world` moves mocap bodies after the walker's last
  `mj_step`, so the onset observation does not yet show the injected movers.
Mocap positions only reach `geom_xpos` at the next `mj_forward` / `mj_step`; during normal steps the two-tick loop
keeps them consistent. This is existing env behaviour that every navigator (SNN v2, T1 student, …) has seen; it is
**not** changed. I11 stores a per-frame `scan_err` and does not score frames with a mismatch > 5 cm (~0.1 % of
frames; PLAN §2). Two frames per episode at most, so it is irrelevant for closed-loop results, but anyone who uses
the reset observation as a "first scan" should know.
