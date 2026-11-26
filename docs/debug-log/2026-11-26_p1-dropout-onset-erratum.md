# 2026-11-26 — P1 dropout onset was documented as "8 s"; it is 0.5 s on beams 8–13

**Found by:** the R4 phase-0 agent while building `scripts/p2_shifts.py`.

**What was wrong.**
* `powered_retest.env_cfg("sensor", 0.2)` sets `sensor_dropout_start=8` and
  `shift_time_s=0.5`.
* `sensor_dropout_start` is the **first dead beam index**, not a time. The fault is injected
  at t = 0.5 s and kills beams 8–13 (6 of 32), the same beams in every episode.
* The P1 README described it as "starting at 8 s".

**Consequence.**
* The mechanism-control analysis split outcomes at 8 s (steps < 200) and called that "pre-fault"
  vs "post-fault". That split was meaningless and has been removed.
* Still valid:
  * the TD-shuffle control (gain = credit assignment);
  * the per-episode-reset control (about two thirds of the gain is within-episode);
  * the no-fault arm (fault-specific);
  * the sensor-bias arm.

**Fix.** Errata in `archive/P1_powered_retest/README.md` and `archive/R1_thesis_review/README.md`.

**Lesson.** Read the config field's semantics in the env code before describing a protocol.
`shift_params` in the new P2 CSV records only explicitly passed parameters, not builder
defaults, so always state the defaults in the README.
