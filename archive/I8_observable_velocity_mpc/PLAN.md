# I8 — Observable-velocity MPC: can the moving-obstacle gap be closed from what the robot senses?

_Plan written 2026-12-15, locked 2026-12-16 (Windows laptop, MuJoCo, CPU only, ≤ 6 worker processes). Locked by `PLAN.sha256` before any
evaluation episode is run. Amendments after locking go only in the dated "Amendments" section at the end._

## 1. Question and why

AV (`archive/AV_avoidability/`) showed that Frozen SNN v2's moving collisions are mostly avoidable. The privileged MPC
(the T1 teacher, which knows mover positions **and** velocities) removes 78–96 % of them. The same MPC with positions
only removes 4–12 %. SNN v2 sees only a 32-ray LiDAR. So the open question for M12 is whether the velocity information
the teacher uses can be **recovered from the robot's own scan history**:
* If yes, the student–teacher gap is a fitting problem, and the moving-obstacle line (M12, I11/L2) should continue.
* If no, no scan-only student can match the teacher, and M12 should close honestly.

I8 answers this with the teacher itself. The same MPC plans against mover estimates built only from the 32-ray LiDAR
history.

## 2. Arms (all run fresh on this machine; same env, loop and row fields as AV via `av_runner.run_task`)

| arm | movers given to the planner | units |
|---|---|---|
| **Frozen SNN v2** | (navigator; no planner), AV/E4 code path, nets 0–2 | 3 nets × 40 seeds × 30 eps |
| **Frozen + loom** | Frozen SNN v2 + AV's chosen looming reflex (`choice.json`: auto, TTC 1.0 s, e_thr 0.5) | same |
| **MPC-exact** | AV (a): true positions + velocities, true motion law. Without a pursuer this is T1 itself | 40 seeds × 30 eps |
| **MPC-T1** | AV (c1): true positions + **current** velocities, constant-velocity rule. Pursuer condition only (elsewhere = MPC-exact) | 40 × 30 (pursuer) |
| **MPC-pos** | AV (b): true positions, velocity 0 | 40 × 30 |
| **MPC-obs** (new) | `ObservableMPC("obs")`: positions **and** velocities from `ScanTracker` (scan only, §3) | 40 × 30 |
| **MPC-PA** (new) | `ObservableMPC("pa")`: perfect association. True ray → mover identity, but positions and velocities only from the measured ranges (same fit + KF) | 40 × 30 |
| **MPC-vis** (new, exploratory) | `ObservableMPC("vis")`: **true** state of movers a ray hit within the last 0.6 s (visibility-limited oracle) | 40 × 30 (runs last) |

All MPC arms share T1's planner: sysid unicycle, 256 lattice + 64 random + warm-start candidates, 3.2 s horizon,
25 Hz re-planning, same costs, hysteresis and RNG seeding (`reset(env_seed)`). They also share the robot pose and the
static map (static discs + walls) that every AV MPC arm uses. Only the mover list differs.
* The new arms call T1's own `_costs_vec` / `_obstacle_futures` (constant velocity + wall bounce).
* Plumbing check (done in the pilot, §7): `ObservableMPC("oracle")`, fed the true movers, must reproduce MPC-T1 row by
  row.

**Privileged reference for H1** (`ref`): the privileged MPC with the **same mover model** as MPC-obs (constant
velocity):
* MPC-exact on none / fast / crowd (there it is identical to T1);
* MPC-T1 on the pursuer condition.

This isolates *state information* from *motion-law knowledge*: a scan tracker cannot know the pursuit law. The ratio
against AV's MPC-exact (pursuit law) is reported as a secondary, exploratory number.

## 3. Tracker spec (MPC-obs; `src/nmc/controllers/scan_tracker.py`)

1. **Hit points.** For ray i (robot-frame bearing −π + i·2π/32, the env's layout), range r_i < 7.95 m, the hit point
   goes into the world frame with the robot pose the planner uses. This is the ego-motion compensation. No simulator
   mover state is read.
2. **Static-map segmentation.** A hit within 5 cm of a known static disc surface, or of an arena wall face, is
   background. Everything else is a mover return.
3. **Clusters.** Mover returns on consecutive rays whose hit points are < 0.8 m apart form a cluster. Runs longer than
   one disc (extent > 0.9 m) are split.
4. **Measurement.** Fit a circle of the known radius 0.4 m (Gauss-Newton, far-side solution). A 1-hit cluster gives
   hit + 0.4 m along the ray. Measurement sd: sig1 for 1-hit clusters, 0.06 m for ≥ 2 hits.
5. **Tracking.**
   * Constant-velocity Kalman filter (x, y, vx, vy; white-acceleration noise q).
   * Global-nearest-neighbour association: Hungarian on the Mahalanobis distance, χ² gate 16, Euclidean cap 1.2 m.
   * Birth from unassociated clusters; confirmation after n_confirm hits; deletion after max_coast_s without a hit;
     speed clipped at 2.5 m/s.
   * Confirmed tracks report their KF velocity. Tentative tracks are reported as standing obstacles (velocity 0), so a
     newly seen mover is never ignored.

**MPC-PA** uses the same rays, ranges, circle fit and KF parameters. Segmentation and association come from the ray's
geom id (`mj_ray`, re-cast read-only with the env's exact rays). The check: the re-cast ranges must equal the
observation, logged as `range_mismatch_m`.

**Tuning (pilot only, before locking).** q, sig1, n_confirm and max_coast_s were chosen from a 36-config grid by a
mechanical rule (`scripts/i8_tune.py`):
* data: offline replays of scans logged by MPC-exact on **pilot seeds 84904–84909** (10 eps × 4 conditions);
* rule: minimise the RMSE of |v_est − v_true| over visible movers within 3 m, with a missed or unconfirmed mover counted
  as v_est = 0.

**Chosen** (grid index 9): q = 0.5 m²/s³, sig1 = 0.35 m, n_confirm = 2, max_coast_s = 0.8 s.
* Pilot RMSE: 0.226 m/s for ScanTracker and 0.160 m/s for IdentityTracker with the same parameters. The worst
  ScanTracker configuration scored 0.33.
* The choice lies at the grid edge in q, sig1 and max_coast_s. This is a caveat: a wider grid could do slightly
  better, and MPC-PA bounds that from above.

The parameters are in `tracker_params.json`, hashed in §8. No closed-loop outcome was used for tuning.

## 4. Conditions, seeds, units

* Conditions: E4's hash-locked shifts at onset 3.0 s:
  * no shift;
  * fast movers ×5;
  * pursuer 0.45 m/s;
  * crowd +9.
* **Evaluation seeds: unit seeds 113000–113039** (env seed = seed·100 + ep, ep 0–29 → 11,300,000–11,303,929).
  * Fresh: `seed_scan.json` scans every seed column of every CSV / JSONL under `archive/` and every literal in docs,
    JSON and scripts. 84000–84999 was rejected (used by LC2); see `docs/debug-log/2026-12-15_i8-crlf-hash-check.md`.
* Pilot seeds 84900–84909 are never evaluated.
* E4/AV design ("E4-paired units"):
  * MPC arms are net-independent: 40 seed units × 30 episodes = 1,200 episodes per arm and condition.
  * SNN arms: 3 nets × 40 seeds. Frozen per seed = mean over its 3 nets (90 episodes).
  * All arms meet the same 1,200 env episodes per condition (same maps, start, goal, movers). Caveat: the pursuer spawn
    depends on the robot pose at onset.
* Episodes: 6 MPC/SNN arm-blocks × 4 conditions:
  * MPC-exact / pos / obs / PA: 4 × 4 × 1,200 = 19,200;
  * MPC-T1: 1,200;
  * Frozen + loom: 2 × 4 × 3,600 = 28,800;
  * MPC-vis: 4,800.
  * Total 54,000.

## 5. Outcomes

* **Primary:** moving-collision % = episodes ending in a collision with a mover (`collision_kind == "dynamic"`), as AV.
* 5-way split: success / moving / static / fall / timeout.
* `R(arm) = 1 − M(arm) / M(Frozen)` (seed means, %), seed-bootstrap 95 % CI.
* `ρ(arm) = (M_F − M_arm) / (M_F − M_ref) = R(arm) / R(ref)`, the share of the privileged reduction recovered.
* Tracker quality (logged per decision for every true mover within 4 m; truth read **after** the estimate is formed):
  * recall (matched estimate within 1 m) for movers < 2 m;
  * position error;
  * velocity error of confirmed tracks;
  * |closing-speed error| < 2 m;
  * tracker ms per decision.

## 6. Hypotheses and statistics

Bootstrap: 10,000 resamples of the 40 seeds (all arms resampled jointly, i.e. paired), `numpy.random.default_rng(0)`.
Holm across the 4 conditions within each family.

* **H1 (primary).** ρ(MPC-obs) ≥ 0.5, i.e. the observable MPC removes at least half of the moving collisions the
  privileged MPC removes, relative to Frozen SNN v2.
  * Per condition: p_support = (#{ρ* ≤ 0.5} + 1)/(B + 1) and p_reject = (#{ρ* ≥ 0.5} + 1)/(B + 1), each Holm over 4.
  * Label: **supported** if Holm p_support < 0.05; **rejected** if Holm p_reject < 0.05; else inconclusive.
* **S1 (secondary, tracker ceiling).** The same test for MPC-PA.
* **S2 (secondary).** "The scan velocity helps": moving %(MPC-obs) − moving %(MPC-pos), paired t over seeds, two-sided,
  Holm over 4. Helps if Holm p < 0.05 and diff < 0.
* **S3 (secondary).** "The hand tracker loses information": moving %(MPC-obs) − moving %(MPC-PA), paired t (Holm 4)
  plus TOST ±3 pts (Holm 4). Labels: equivalent / tracker worse / tracker better / inconclusive.
* **S4 (descriptive).** Success and static-collision differences (MPC-obs vs Frozen, vs ref, vs MPC-pos), bootstrap
  CIs.
* **Exploratory.**
  * ρ(MPC-vis), ρ(MPC-pos), ρ(Frozen + loom);
  * on the pursuer condition, ρ against MPC-exact;
  * episode-level avoidance (AV's definition);
  * tracker error vs distance and vs number of rays on the target.

**Decision rule** (fixed now):
* **CONTINUE** (the information is in the scan; the gap is student fitting): H1 supported in ≥ 3 of 4 conditions.
* **CLOSE** (unrealizable from the scan with this planner): H1 rejected in ≥ 3 of 4 **and** S1 (perfect association)
  rejected in ≥ 3 of 4.
* **TRACKER-LIMITED**: H1 rejected in ≥ 3 of 4 but S1 not. The information is present; the hand extraction loses it.
* Otherwise **MIXED**, reported per condition.

**Power.** AV's seed-level SD of moving-% differences was about 8–10 pts. With 40 seeds the CI half-width of ρ is
about ±0.1–0.15 on no shift / crowd and narrower on fast. A true ρ of 0.7 or 0.3 would then be labelled
supported / rejected.

**Interim look (descriptive only).** The task order is seed-major, so an interim analysis
(`i8_analysis.py --interim`) uses only seeds complete for all primary arms in all conditions. It is shown at the
17 Dec meeting as interim. It cannot stop the run or change anything here. The final analysis uses all 40 seeds.

## 7. Pilot (done before locking, pilot seeds only; disclosed)

* Timing smoke (seed 84900, 3 eps, crowd): every new arm runs. Tracker cost about 1 ms/decision; MPC about 15 ms/decision
  on this laptop.
* Tracker-tuning logs (MPC-exact, seeds 84904–84909, 10 eps × 4 conditions) and the offline grid → `tracker_params.json`.
* `oracle_check`: MPC-oracle vs MPC-T1, seed 84900 × none / fast / crowd × 10 eps (shortened after a 3.5 h API pause
  on 15/16 Dec). Must be identical on every row field except timing.
* `pilot`: MPC-exact / pos / obs / PA, seed 84902 × 4 conditions × 10 eps. A closed-loop smoke; its numbers are
  reported as pilot and are not part of any test.
* **Pilot results (seen before locking).**
  * `oracle_check`: 30/30 rows identical (`results/oracle_check/identity.json`).
  * `pilot` (10 eps each), moving-collision episodes, exact / pos / obs / PA:
    * none 0 / 0 / 0 / 0;
    * fast 2 / 4 / 3 / 3;
    * pursuer 0 / 1 / 2 / 2;
    * crowd 0 / 2 / 0 / 0.
  * Tracker 0.9 ms (obs) / 0.7 ms (PA) per decision; re-cast vs observed range mismatch 0.0 m.
  * Median velocity error of confirmed tracks: 0.07 / 0.06 m/s; recall < 2 m: 1.0.
  * MPC ≈ 26 ms/decision with 6 workers loaded.
  * Expected eval wall time is about 13 h (phase 1 about 11 h).

## 8. Locks

Hashes of the files the run depends on are recorded in `PLAN.sha256` (first line = this file). `.gitattributes` pins
PLAN.md and the hashed new scripts as `-text` (byte-exact on every OS).

## 9. Video evidence (rules fixed now)

`scripts/i8_gifs.py`, top-down replays with 4 panels: Frozen SNN v2 net 0 | privileged ref | MPC-obs (tracker estimates
drawn as cyan discs + velocity arrows) | MPC-PA.
* **G1** (per condition): first (seed asc, ep asc) evaluation episode where Frozen net 0 ends in a moving collision and
  the privileged ref succeeds with closest mover distance < 1.2 m (a real encounter avoided).
* **G2** (per condition): first episode where the privileged ref succeeds and MPC-obs ends in a moving collision (the
  tracker's failure mode).

Each panel replay is compared with its logged row. GIFs and 6-frame strips go to `gifs/`. Every strip is inspected,
with a one-line verdict per clip in the README.

## 10. Caveats known in advance

* MPC-obs gets the robot's true pose (as every MPC arm does) and the true static map, which it uses for segmentation.
  So "observable" means *mover state from the scan*, not full SLAM. Odometry drift and an unknown map would make the
  estimate worse.
* A hand tracker can understate the scan's information; MPC-PA bounds that from above (association only).
* The planner (T1) is a privileged-map planner; I8 asks about mover information only.
* The machine differs from AV's (Windows vs Linux), so no row is reused from AV/E4; every arm is re-run on fresh
  seeds.

## Amendments

_(none yet)_

### A1 — 2026-12-16 00:45 (analysis script bug fix; no change to any test, statistic or decision rule)
`scripts/i8_analysis.py` crashed on its first run (interim, 1 seed): the Markdown file was written with the Windows
default code page (cp1253), which cannot encode "→". Fixes:
* write analysis files as UTF-8;
* simplify the success-difference rows of the Markdown table (the old lookup returned the wrong cell on the pursuer
  condition);
* rename two table labels that contained "|" and broke the Markdown table.

The JSON statistics code is unchanged. The new sha256 of `scripts/i8_analysis.py` is recorded here (the locked hash in
`PLAN.sha256` is the pre-fix file): see `logs/amendments.log`.

The same amendment makes `scripts/i8_runner.py`'s lock check amendment-aware. It verifies that everything before
"## Amendments", plus the empty stub the plan was locked with, still hashes to the locked value. Without this a
restart of the runner would refuse to run once an amendment is appended. The running evaluation process loaded the
locked runner; the task list and arm code are untouched. New hashes: `logs/amendments.log`.
