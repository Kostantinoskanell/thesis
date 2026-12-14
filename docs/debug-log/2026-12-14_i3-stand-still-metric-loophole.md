# 2026-12-14 — I3: optimisers on the L9b success metric learn to stand still

**Symptom.**
* On the dead-leg confirmation set, the CMA-tuned cross-leg posture shift (Cross-c1) reached ~50 % `success_up` at RL
  g <= 0.35, with 0-7 % falls. That met conditions 1-3 of the I3 stage-1 criterion.
* Its forward velocity, however, was about 0 m/s.
* The PPO fine-tune with RL dead (c4) behaved the same way: vx ≈ 0 even on the healthy robot, and 46.6 % success_up on
  `none` against 98.2 % for Frozen.

**Cause.**
* L9b task failure = fell OR mean planar velocity error > 0.35 m/s. Yaw tracking is not included.
* A robot that never moves has planar error |v_cmd|. It therefore passes 8 of the 16 suite commands: stop, yawL, yawR,
  fwd0.3, back0.3, arcR0.3, backarc and latyaw.
* So "stand upright and don't fall" scores about 50 %. Any optimiser driven by success_up, or by a tracking reward that
  partly rewards standing, converges there.

**Fix.**
* The pre-registered video gate (fwd0.3 episode: 0.78 m in 20 s against 6 m) voided the pass. The verdict is FAIL.
* Later optimisers use a progress-aware `walk` objective (`deadleg_core.episode_fitness(mode="walk")`).
* The README reports an exploratory `walk_success` column: success_up AND >= 50 % of every commanded component.
* The aborted c3 run is kept in `archive/I3_dead_leg/results/_aborted_resid_RL_successup_fitness/`.

**Lesson.**
* Any locomotion success criterion must require progress, not only "no task failure". Slow commands at or below the
  error threshold are free passes.
* The anti-crouch video gate was essential again. See `archive/I3_dead_leg/README.md` and the 2026-07-17
  quadruped-gait-collapse entry.
