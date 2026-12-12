# V3 — Closed-loop predictive-coding RMA ("ReS-RMA v3") + residual safety trigger

**Status:** plan written 2026-12-12 (not yet pre-registered). Ideas I6 + I4 from `docs/IDEA_BUCKET.md`.
**Platform:** this PC (Windows, MuJoCo 3.10.0, torch CPU), the same platform as D42 and X3. D42/X3 rows
may be reused only after a bit-check.

## 1. Why

D42's ReS-RMA-v2 and the X3 heuristic are both **open loop**. The shift is estimated from raw sensor
data and a correction is applied, but nothing checks whether the correction worked. In navigation the
clearest limit is LiDAR yaw:
- the warp predictor in `ReafferenceExtractor` scores a fixed hypothesis grid of
  `YAW_PSIS` = −30, −15, 0, +15, +30° on the **raw** scan;
- the estimate is clipped at `e_clip` (1.3 × 30° = 39° in v2).

So yaw ≥ 45° is outside what v2 can represent. X3's heuristic, whose parabolic vertex extrapolates,
beat the SNN on lidar_yaw_45 by +10.

**v3 idea:** compute the reafference error on the **already-corrected** input (the post-correction
residual δ_PC), and integrate it into a held estimate until δ_PC → 0.
Expected properties:
- (a) extrapolates beyond the trained magnitudes;
- (b) the adapter can go quiet once a steady fault is compensated;
- (c) a δ_PC that stays high after saturation means "cannot fix this", which triggers a safe mode (I4).

**Honest prior (from X2/X3):** a plain integrator on δ_PC will probably do as well as any spiking
variant. The primary claim is therefore about **closing the loop**. Spiking-vs-heuristic is a
secondary, equivalence-style question. Nothing is credited to spiking without the matched heuristic
control.

**What closing the loop cannot fix:**
- **Steering bias beyond actuation authority.** The 4 actions turn at ±0.9 rad/s; steer_extreme
  0.95 gives Oracle-TM 16.2 %.
- **Steering is already measured directly.** `b_hat_w` compares measured ω with the commanded
  action's nominal ω, and Pathway B changes the action, not the body. So steer is kept open-loop
  in every v3 arm; it only enters the closed-loop design through the safety trigger.
- **Command latency.** There is no post-correction observable, so it stays as in v2/X3.

## 2. Arms

All arms share the frozen SNN v2 navigator and D42's downstream code (`RTMAController.act`:
Pathway A LiDAR un-rotation, Pathway B Jacobian steer trim, threshold-manifold z). v3 arms are
**additive subclasses** (as in X3); `rtma.py` / `rtma_heuristic.py` are not edited.

| arm | yaw estimate | steer / latency | new? |
|---|---|---|---|
| Frozen | — | — | reuse D42 rows; new rows on new conditions |
| OL-SNN = ReS-RMA-v2 | D42 spiking estimator on the raw scan | D42 | reuse D42 rows; new rows on new conditions |
| OL-Heur = X3 Heuristic-Paths | parabolic vertex on the raw-scan grid | X3 heuristic | reuse X3 rows; new rows on new conditions |
| **CL-Heur** | ψ̂ ← ψ̂ + k_i · ψ_res. ψ_res = parabolic-vertex yaw estimate from a warp grid evaluated on the **un-rotated** scan, i.e. the residual yaw after correction. Deadband τ, anti-windup clip ±ψ_max, optional leak λ. | X3 heuristic (steer, latency) | new |
| **CL-SNN** | ψ̂ ← ψ̂ + k_i · ψ_SNN(post), where ψ_SNN(post) is the **frozen D42 ReS-RMA-v2 spiking estimator fed reafference features computed on the un-rotated scan**. Its output is then the *remaining* yaw and is integrated. **No retraining** (a trained v3 adapter is a later step, only if this works). | v2 spiking estimate (steer, latency) | new |
| Oracle-Paths | true shift | true | reuse X3 rows; new rows on new conditions |
| Safety variants (stage 4) | CL-Heur and CL-SNN + safe mode | | new |

Implementation note: the reafference features must be computed on the **corrected** observation
(the one actually fed to SNN v2). The prev/current scan pair must be warped consistently with the
correction applied at each step; when ψ̂ changes between t−1 and t, un-rotate both scans with the
current ψ̂ so the warp sees only the residual. Write a unit test that, with the true yaw injected as
ψ̂, the post-correction yaw contrasts are ≈ 0 (null residual), and that with ψ̂ = 0 they equal the
v2 raw-scan contrasts exactly (bit-identical).

## 3. Conditions

- **D42 suite (14 conditions)**, for non-inferiority and nominal safety: none, steer ±0.7,
  steer_extreme, lidar_yaw ±30, lidar_yaw_45, cmd_latency, compound_sb_lat, compound_sb_yaw,
  triple_shift, steer_flip, yaw_flip, onset_offset_onset.
- **New out-of-range yaw set (primary)**, implemented as additive conditions in a new runner via
  existing `Go2NavConfig` fields:
  - lidar_yaw +60, −60, +75, −45;
  - yaw_ramp: 0 → +60° linearly over the episode (shift_time to end);
  - yaw_flip_45: +45 → −45 at 12 s.
- **Out-of-manifold faults** (stage 4 / safety only):
  - lidar_yaw 180 (flipped sensor);
  - LiDAR blackout (all rays at max range from onset);
  - lidar_stale with a large delay (existing `lidar_stale`);
  - steer_bias ±1.5 (beyond actuation authority).

  If a fault needs a new env feature, implement it additively in the runner (wrapper or subclass),
  never by editing `go2_nav_env.py`.

## 4. Hypotheses (to be frozen in `preregistration.json` before evaluation)

- **H1 (closing the loop, heuristic):** CL-Heur − OL-Heur > 0 on the mean of the out-of-range yaw
  set. Holm over H1–H2; hierarchical bootstrap CI (nets → units).
- **H2 (closing the loop, spiking):** CL-SNN − OL-SNN > 0 on the same mean.
- **H3 (spiking vs heuristic, closed loop):** CL-SNN − CL-Heur, equivalence within ±5 pts (TOST 90 %
  CI). A significant difference in either direction is reported as such.
- **H4 (no harm):**
  - D42-suite mean-13: CL − OL non-inferior, margin −3 pts, for both CL arms.
  - `none`: TOST ±5 vs Frozen.
- **H5 (safety trigger, stage 4):**
  - AUROC of a δ_PC statistic (e.g. EMA of |ψ_res| plus the saturation flag) separating
    out-of-manifold faults from in-manifold shifts + none, AUROC ≥ 0.85 with CI.
  - In closed loop, the safe mode (slow-down → stop, defined in the prereg) cuts collisions on
    out-of-manifold faults.
  - It costs ≤ 3 pts success on the D42 suite + none (non-inferiority).
  - **Controls:** the same trigger on the raw (pre-correction) error, and on the OL-Heur residual.
- **Exploratory (labelled as such):**
  - steady-fault adapter firing / gating duty (CL-SNN vs OL-SNN), feeding into I1;
  - time-to-compensate after onset;
  - oscillation index (sign changes of ψ̂ per second).

## 5. Protocol

- **Stage 0 — build + verify (no evaluation):**
  - new module `src/nmc/controllers/rtma_closed_loop.py` (subclasses only) and
    `scripts/v3_runner.py` (resumable, append-only CSV, skip done keys, `PROGRESS.md`);
  - unit tests in `tests/test_rtma_closed_loop.py`;
  - bit-check: with k_i = 0 and the post-correction path off, CL-Heur ≡ OL-Heur rows and
    CL-SNN ≡ ReS-RMA-v2 rows on 3 units × 14 conditions;
  - also reproduce 3 units of D42 Frozen / ReS-RMA-v2 and X3 Heuristic-Paths exactly before reusing
    their rows.
- **Stage 1 — screening** on fresh seeds (65000–65009, disjoint from D42 63000+, X3 64000+ and
  X3 probe 64900+). Small grid:
  - k_i ∈ {0.1, 0.2, 0.4};
  - deadband τ ∈ {0.5°, 2°};
  - ψ_max ∈ {90°, 180°};
  - leak λ ∈ {0, 0.002}.

  Pick by the mean of (out-of-range yaw set + D42 yaw conditions) − 2 × max(0, drop on none).
  Lock `choice.json` (sha256) before Stage 2.
- **Stage 2 — main evaluation:**
  - D42 units (60 units × 4 episodes) on the 14 D42 conditions for the new arms;
  - all arms on the new out-of-range set.
  - Expected ≈ 25–30k episodes ≈ 2–3 h of compute at this PC's rate.
- **Stage 3 — analysis** (hierarchical bootstrap, Holm, TOST, MDE), figures (forest plot,
  dose–response yaw 0…75°, ψ̂(t) traces with the true yaw, firing/gating), **≥ 2 GIFs**:
  - an OL vs CL replay on yaw +60 (same seed);
  - an animated dose–response.

  Every replayed GIF panel must equal its logged row.
- **Stage 4 — safety trigger (I4):** separate prereg addendum written **before** Stage 4 runs:
  statistic, threshold chosen on screening seeds, safe-mode definition, AUROC + closed loop.
- **Stage 5 — write-up:**
  - README;
  - ROADMAP row;
  - DIARY_SHORT line;
  - debug-log entries;
  - IDEA_BUCKET I6/I4 status → `done → archive/V3_closed_loop_rma`.

## 6. Rules

- Additive only: no edits to `rtma.py`, `rtma_heuristic.py`, `snn_v2.py`, `go2_nav_env.py`,
  `p2_shifts.py` or the D42/X3 runners.
- Hash the shared sources in the prereg. New files are pinned `-text` in `.gitattributes`.
- **Must survive laptop sleep:**
  - every finished task is appended immediately;
  - restarts skip completed keys;
  - `PROGRESS.md` holds the exact resume command;
  - relaunch from the last completed key if a worker dies.
- Never push. Never commit mp3/mp4. Commit locally only when the parent session says so (the parent
  verifies the numbers first).
- Honest reporting: equivalence ≠ superiority; single-net or selected episodes are labelled;
  anything decided after seeing data is exploratory.
