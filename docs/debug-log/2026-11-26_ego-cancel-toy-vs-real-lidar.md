# Ego-motion-cancelled LiDAR events: 96% in the toy, ~30% on the real 32-ray scans

**Milestone:** R3 S3 (event-style motion input for the spiking student,
`archive/T2_student_v2/s3_events/`)

**Symptom.** The R3 toy (`scripts/r3_efco_figure.py`) promised that warping the previous scan by
the robot's own displacement would cut static-world events by 96%. On recorded Go2NavEnv
episodes (`data/t2_s3/heldout.npz`, per-ray MuJoCo ground truth), the first ego-cancelled encoder
(linear or nearest-neighbour re-sampling) removed only ~27% of the static events relative to plain
sigma-delta events at the same threshold.

## Diagnosis
1. **Is the ego-motion estimate wrong?** Three warp sources were compared: measured (v, ω) from the
   observation, the commanded action, and ground-truth pose differences (incl. lateral sway).
   Static events were 6.84 / 7.18 / 6.84 per decision. Measured equals the oracle, so the warp
   input is not the problem.
2. **Where are the residuals?** Static-ray residuals were split by whether the two warped
   neighbours straddle an occlusion edge (nearness jump > 0.1).
   * 35% of all static rays have such an edge bracket. The arena has 8 discs + walls, and the rays
     are 11.25° apart.
   * Those rays produce 90% of the large residuals: 4.6 per decision above 0.01, against 0.5 on
     smooth rays.
   * Cause: an edge's sub-ray position is unknown. While the robot turns (|ω| up to 1.2 rad/s,
     0.05 rad per step ≈ ¼ ray spacing), every edge crosses a ray every ~4 decisions, and the
     reading jumps from near to far. No ego model can predict *when* at 32-ray resolution.
   * The toy drove straight (no rotation) and masked edge rays, which hid the effect.
3. **Masking edges (the toy's fix) hides the mover.** A moving disc covers 1–2 rays, which are all
   edges. At edge thresholds that actually reduce events, 58–63% of mover ray-decisions are masked
   (the toy already reported 36/63 frames hidden).

## Fix
Edge rule `interval` in `src/nmc/encoding/lidar_events.py`. At an edge, the measurement counts as
explained if it lies between the two warped neighbours; the residual is its distance to that
interval.
* No ray is masked.
* A mover still fires when it comes nearer than both neighbours, or appears in front of a smooth
  background.
* Static events: 4.8 per decision at detect@3 = 0.81, against ≈ 6.8 for plain sigma-delta at the
  same detection (−30%).

## Lesson
* Ego-motion cancellation is limited by **angular resolution**, not by odometry. On a 32-ray LiDAR
  in clutter, occlusion edges dominate the change signal. A toy without rotation and with few edges
  overstates the gain by an order of magnitude. Test perception ideas on recorded sim scans with
  per-ray ground truth before training on them.
* The cancelled stream also discards information the policy uses: ego-induced looming of static
  obstacles is a time-to-contact cue.
* The cancelled stream is fragile to range-bias faults: the warp trusts biased ranges, and events
  triple under sensor bias.
* Closed loop, plain sigma-delta events beat ego-cancelled ones by 3.8 pts
  (`archive/T2_student_v2/s3_events/README.md`).
