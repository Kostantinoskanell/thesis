# T1 — Teacher v2: privileged sampling-MPC teacher with exact obstacle prediction

**Date:** 2026-11-25 · **Part of:** R2 plan (`archive/R2_literature_2026-11-25/`), D22 · **Status:** **done — MPC teacher adopted**

![outcomes](teacher_outcomes.gif)

## 1. Why

Every navigator in this thesis is a *student*: it is trained by behaviour cloning + DAgger to
copy a privileged teacher. A student can't be better than its teacher.

The D3 record (`archive/D3_go2_nav_env/README.md`, 60 base episodes) put the A* teacher
(`src/nmc/controllers/privileged_expert.py`) at **62%** success:

| failure | share of episodes |
|---|---|
| collisions with moving obstacles | 22% |
| static collisions (turn lag) | 10% |
| timeouts | 7% |

The A* teacher's weaknesses are structural:

1. **It ignores the robot's dynamics.** It plans a geometric path and pure-pursues it, so the
   walked robot's turn lag cuts corners.
2. **Its obstacle prediction is crude.** Moving obstacles are a constant-velocity sweep sampled
   at 0, 0.3 and 0.6 s.
3. **Its only reaction to a crossing obstacle is to brake.** Braking is unsafe when the
   obstacle is heading *at* the robot.

The 2024–2026 literature finds that prediction-aware sampling planners beat geometric planners
with yield heuristics among moving obstacles: DRA-MPPI (IROS 2025), SICNav, DRL-VO and
MPC-SafeGIL (2025). See R2 §1.

**This run's A* baseline is 72%, not 62%.** On the 100 paired seeds 1000–1099 used here, the
A* teacher reached the goal 72/100 times (Wilson 95% CI 62.5–79.9%). D3 measured 37/60 = 62%
on seeds 1000–1059 (Wilson CI 49.0–72.9%), so the two intervals overlap. The difference is
consistent with sampling noise plus a possibly different code state:
* D3 was archived on 2026-07-17;
* the walker and env have been touched since;
* this run used the D3 config again (inflate 0.9, fallbacks 0.9 / 0.7 / 0.55).

We report 72% as the current, like-for-like baseline. Either way, the A* teacher fails about a
quarter of the time.

## 2. System identification of the walked Go2 (`scripts/t1_sysid.py`)

**Why:** the planner has to predict where the robot will be 1–3 s ahead.

**Model:** a unicycle with first-order lags on forward speed and yaw rate:

    v ← v + (dt/τv)(V[a] − v),  ω ← ω + (dt/τω)(W[a] − ω)

**Fit:** random piecewise-constant action sequences in an emptied arena, held 0.2–1.6 s each.
Training set 4 episodes (1,330 steps); held-out test set 2 episodes (1,576 steps).

**Fitted parameters**

| parameter | value |
|---|---|
| τv | 0.19 s |
| τω | 0.05 s |
| V (fwd, left, right, brake) | 0.509, 0.245, 0.242, −0.054 m/s |
| W (fwd, left, right, brake) | −0.002, +1.125, −1.121, +0.019 rad/s |

Commands are 0.6 / 0.3 / 0.3 / 0 m/s and 0 / ±1 rad/s, so the walker under-tracks the forward
command by about 15%.

**Open-loop prediction error on held-out segments**

| horizon | position error, median (p90) | yaw error, median (p90) |
|---|---|---|
| 1 s | 0.05 m (0.10) | 0.03 rad (0.08) |
| 2 s | 0.09 m (0.14) | 0.05 rad (0.12) |
| 3 s | **0.12 m (0.19)** | 0.05 rad (0.12) |

![sysid](sysid.gif)

## 3. The MPC teacher (`src/nmc/controllers/mpc_teacher.py`)

It has the same `act(obs, env)` interface as the A* teacher, so every collector and evaluator
works unchanged.

**Obstacle prediction.** Every moving obstacle is rolled forward with the env's own rule:
constant velocity, velocity reflected when |p| exceeds the bounce boundary (5 − 0.8 m), two
sub-ticks per 40 ms step. Prediction is therefore **exact** over the horizon. The planner is
privileged and clairvoyant by design.

**Candidate plans,** re-planned every 40 ms step:
* **4⁴ = 256 lattice sequences.** First segment 0.32 s, then 3 × 0.96 s, for a 3.2 s horizon.
* **64 random piecewise-constant sequences** with 1–3 switches at random times. The RNG is
  seeded per episode, so runs are reproducible.
* **The previous best plan, shifted by one step** (MPPI-style warm start).

**Rollout.** All candidates are rolled out in parallel with the sysid model (numpy).
The robot footprint is two circles of radius 0.27 m at ±0.17 m along the body axis.

**Cost per sequence**

| term | weight / setting |
|---|---|
| collision (clearance < 0.04 m vs any disc or wall) | 100 × (1 + steps remaining / N): earlier collisions are worse, any collision dominates |
| soft clearance | 4 · (0.45 − clearance)²₊ · dt |
| running cost-to-go | 0.3 · ctg · dt |
| terminal cost-to-go | 1.0 · ctg |
| brake | 0.01 per brake step |
| goal reached inside the horizon | −1 + 0.1 · t, then the sequence stops accruing cost |
| hysteresis | 0.01 bonus for repeating the previous first action, never applied to brake |

**Cost-to-go field.** Dijkstra from the goal on a 0.1 m grid around the **static** obstacles
(inflated by r + 0.62 m) and the walls (0.35 m). It is recomputed only when the static set
changes. Cells inside the inflation get Euclidean fallback plus a penalty, so the gradient still
points outward. This gives global guidance with no local minima. Moving obstacles are handled
by the rollouts, not by the field.

**Outputs:**
* the best first action;
* Q(a) = the best cost of any sequence that starts with action a;
* soft labels softmax(−(Q − min Q) / 0.5), for distillation (Rusu 2016; Czarnecki 2019).

### Two bugs found and fixed while building it (both are "procrastination")

1. **No incentive to move now** (seed 1002).
   * **Symptom:** with a near-zero running cost-to-go (0.02), "brake now, move later" always
     scored about the same as moving now, and the 0.02 hysteresis made braking sticky. The robot
     braked for 1,397 of 1,500 steps: timeout at 60 s, whereas A* reached the goal in 11.9 s.
   * **Fix:** w_run_ctg 0.3, w_brake 0.01, hysteresis 0.01 and never applied to brake.
   * **Result:** reached in 11.5 s.
2. **Segment granularity** (seed 1008; the first 25-episode pass also had timeouts on 1010 and
   1018).
   * **Symptom:** the fixed lattice could not express "turn right for 0.96 s, then go" starting
     *now* (R-R-F-F turns for 1.28 s). It could express it after a 0.32 s brake (B-R-F-F). That
     delayed plan won at every re-plan (total cost 9.60 vs 9.70), so the robot braked forever:
     1,336 of 1,500 steps.
   * **Fix:** add the warm-started, shifted previous plan (a chosen timing survives until it is
     executed) and random switch-time sequences.
   * **Result:** seeds 1008, 1010, 1018 and 1023 reached the goal in 11.3, 17.4, 11.6 and 12.3 s.
   * The 25 rows from the buggy version are kept separately in `teacher_eval_base_v0mpc.csv` and
     excluded from the results.

## 4. Result: 100 paired base episodes (`scripts/t1_eval_teacher.py`)

Base distribution (no mid-episode shift), env seeds 1000–1099. Each seed gives the identical
layout and obstacle motion for both teachers.

| | A* teacher (v1) | **MPC teacher (v2)** |
|---|---|---|
| reached | **72 / 100** [62.5, 79.9] | **98 / 100** [93.0, 99.4] |
| collisions with moving obstacles | 14 | 2 |
| static collisions (obstacles + walls) | 11 | 0 |
| falls | 2 | 0 |
| timeouts | 1 | 0 |
| mean time to goal (successes) | 18.5 s | **13.2 s** |
| compute per decision | 7.4 ms | 71.7 ms (under heavy CPU contention: 16 P1 workers + 3) |

Brackets are Wilson 95% CIs.

**Paired test:**
* discordant episodes: A*-only success = 1, MPC-only success = 27;
* **exact McNemar p = 2.2 × 10⁻⁷**.

The MPC teacher is also faster: its time-to-goal distribution is tighter and about 5 s shorter
(right panel below).

![outcomes](fig_teacher_outcomes.png)

### Side-by-side replays (`scripts/t1_render_compare.py`)

Left: A*. Right: MPC; the dashed purple line is its best predicted 3.2 s plan, and the text
shows Q − min Q per first action.

**Seed 1013:** the A* teacher is hit by a moving obstacle at 6.6 s. In the 166-step episode
it braked 70 times, including **every one of the last 40 steps**: its yield rule held the robot
still in the obstacle's path. The MPC teacher steers around the obstacle's predicted path
and reaches the goal at 10.6 s.

![seed 1013](compare_seed1013.gif)

**Seed 1033:** the A* teacher hits the arena **wall** at 7.6 s. Walls count as static hazards.
Pure pursuit with turn lag carried it into the boundary. The MPC teacher reaches the goal at 11.0 s.

![seed 1033](compare_seed1033.gif)

### The two MPC failures, analysed honestly

**Seed 1045** (A* reached at 31.2 s; MPC collided with a moving obstacle at 15.4 s). This is the
one discordant pair in A*'s favour.

* **What happened:** from about t = 11 s to 13.4 s the MPC robot *shadows* a moving obstacle
  through the top-left region. It travels in roughly the same direction at a centre-to-surface
  gap of 0.55–0.7 m, which is only about 0.1–0.25 m of footprint clearance, with closing speed
  ≈ 0.
* **Why the planner allowed it:** the soft-clearance cost at that distance is small, and the hard
  margin is only 0.04 m.
* **How it ended:**
  * at t = 13.44 s, braking and turning right become collision-certain (ΔQ ≈ 130–170);
  * at t = 13.96 s, every first action is;
  * from t ≈ 14.7 s, every candidate sequence collides (min Q = 200);
  * contact comes at 15.4 s.
* **Interpretation:** the planner accepted plans whose predicted clearance to a moving obstacle
  was a few centimetres. The model's own prediction error is about 5 cm at 1 s and 12 cm at 3 s
  (§2), so there was no buffer for that error, and the robot was boxed in once it accumulated.
* **Fix for v2.1 (not applied in this run):** a margin for moving obstacles that grows with the
  prediction horizon (e.g. 0.04 m + 0.05 m/s · t, matching the measured sysid error growth)
  and/or a higher clearance weight for moving discs.

![seed 1045](compare_seed1045.gif)

**Seed 1056** (both teachers collide at 1.6–1.9 s).

* **Unavoidable from the start:** at t = 0 a moving obstacle is 0.84 m (centre-to-surface)
  from the spawned robot and closing at about 0.37 m/s, while the robot faces away (yaw −1.6).
  The MPC's best plan already predicts a collision at the first step (min Q = 163, rising to 200).
* **This is an env issue, not a teacher issue:** `_sample_free_point` keeps moving obstacles away
  from the spawn by position only, not by velocity.
* **For student evaluation:** episodes like this add the same unavoidable failure to every
  controller. That is harmless in paired comparisons, but it lowers every absolute success rate
  slightly.

![seed 1056](compare_seed1056.gif)

## 5. Limitations

* **Privileged and clairvoyant.** The teacher knows every obstacle's exact future, including ones
  the 32-ray LiDAR student cannot see or whose velocity it cannot infer from one scan. This
  widens the imitation gap (Warrington et al. 2021 A2D; Messikommer et al. ICLR 2025): the
  student may receive labels it cannot realise. Planned mitigations (T2):
  * soft labels;
  * a motion (ΔLiDAR) input channel;
  * optional masking of obstacles that are not visible to the student.
* **About 10× the compute of A*** per decision. Fine for offline data collection; irrelevant at
  deployment, since only the student runs.
* **Base distribution only.** The obstacle-density shift (mid-episode doubling) and the sensor
  faults have not yet been run with this teacher. Sensor faults don't affect a privileged teacher
  by construction, but the density shift does.
* **One seed range, n = 100.** The MPC success CI is still 93–99%.

## 6. Next: T2, student v2

See the R2 plan table in `archive/R2_literature_2026-11-25/README.md`.

1. **Data and labels.** Collect demonstrations and DAgger rollouts with the MPC teacher
   relabelling every visited state from the **clean** ground truth. Labels are its soft
   distribution over the 4 actions; train with a KL loss instead of one-hot cross-entropy.
2. **Fault-aware DAgger.** Inject sensor faults (contiguous dropout, range cut, bias, heading
   drift; random onset and severity) into the **student's input only**, during student-driven
   rollouts. The teacher never sees them (Sensor Dropout 2017; TAME-Nav 2026).
3. **Ablation: ΔLiDAR ON/OFF motion channel.** An event-camera-like temporal-difference encoding
   of the scan, as an extra input (Hart 2021; EEM-SAN 2023).
4. **Ablation: auxiliary head** predicting privileged per-ray obstacle radial velocity or
   time-to-collision, used in training only (Falcon, ICRA 2025).
5. **Re-evaluate** student v2 against the current students with the P1 protocol (3 nets ×
   paired seeds). The base-success exit criterion is ≥ 55%. The fault-family results feed back
   into M10/M11.

## Files

| file | content |
|---|---|
| `sysid.json`, `fig_sysid.png`, `sysid.gif` | system identification |
| `teacher_eval_base.csv`, `teacher_eval_base.log` | 100 paired episodes: A* rows from the first launch, MPC rows from the relaunch with the fixed teacher |
| `teacher_eval_base_v0mpc.csv` | first launch incl. the 25 MPC rows from the pre-fix teacher (excluded) |
| `fig_teacher_outcomes.png`, `teacher_outcomes.gif` | outcome composition, Wilson CIs, McNemar p, time-to-goal |
| `compare_seed{1013,1033,1045,1056}.gif/.png` | side-by-side top-down replays |

Code:
* `src/nmc/controllers/mpc_teacher.py`
* `scripts/t1_sysid.py`
* `scripts/t1_eval_teacher.py`
* `scripts/t1_render_compare.py`
* `scripts/t1_summary_figure.py`

Reproduce:
```
python scripts/t1_sysid.py
python scripts/t1_eval_teacher.py --episodes 100 --workers 3 --tag base
python scripts/t1_summary_figure.py
python scripts/t1_render_compare.py --seeds 1013 1033 1056
python scripts/t1_render_compare.py --seeds 1045 --max-frames 68
```
