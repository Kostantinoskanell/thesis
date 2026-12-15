# I11 — Spiking per-ray LiDAR range forecaster vs hand-made forecasters: PLAN (pre-registration)

Written 2026-12-15 (evening), before any test-split data exists and before the main fit. Pilots run before the
lock are listed in §9. Changes after the lock go in a dated **Amendments** section at the end; this text is not
edited. The lock = `PLAN.sha256` (sha256 of this file) + `.gitattributes` (`-text`, byte-exact).

## 1. Question and hypotheses

Can a small int8-friendly spiking network (S_star recipe: direct-current input, current-based LIF, T = 2, no
state carried between decisions, membrane readout) forecast per-ray LiDAR range 0.5 / 1 / 2 s ahead better than
tuned hand-made forecasters, especially on rays that see the moving 0.4 m discs (which cover 1–2 of the 32 rays)?

* **H1 (primary, pre-set bar from lead L2).** On the test split, RMSE on mover-bearing rays at 1 s of the SNN is
  ≥ 15 % below the best heuristic (chosen on validation, §4.5), with the 95 % cluster-bootstrap CI of the
  relative reduction excluding 0.
* **H2 (secondary).** Same comparison for the same-size MLP (non-spiking control). SNN vs MLP: difference with CI
  (is any win spiking-specific or just "learned"?).
* Everything else (all-ray RMSE, per horizon, per condition, MAE, near-hazard detection, energy, int8) is
  reported descriptively, with CIs where stated.

## 2. Data

* **Driver.** Frozen SNN v2 nets 0, 1, 2 (`assets/snn_v2/snn_v2_seed{n}.pt`) in `Go2NavEnv`, built exactly as
  E4/AV build them (`e4_runner.build`, `p2_shifts.make_env_cfg`); the loop is e4_runner's (act → step → observe).
  Logging is read-only. Script `scripts/i11_collect.py`.
* **Conditions** (E4's hash-locked severities, onset 3 s): none (3 movers 0.15–0.4 m/s), fast movers ×5,
  pursuer 0.45 m/s, crowd +9 movers.
* **Seeds** (fresh: `seed_scan.json`, 0 hits in 4,955 CSV / 705 JSONL / 29 npz; the 61xxx range first chosen
  collided with RTMA screening and was dropped): env seed = unit × 100 + ep, ep 0–9, per (unit, condition, net).
  * train units 67000–67023 (2,880 episodes); heuristic tuning uses its first third, 67000–67007;
  * validation units 67040–67047 (960 episodes): learned-model epoch selection, best-heuristic choice;
  * test units 67100–67119 (2,400 episodes): collected **after** this lock, used once.
* **Per decision (25 Hz)**: 32 LiDAR ranges (m) as the navigator sees them, measured v and ω from the
  observation, the executed action, the true robot pose, mover positions.
* **Target: "world-forecast range".** y_{t,h}(i) = range of ray i from the robot's pose at t, with the static
  discs, the arena walls and the movers at their positions at t + h (robot held still), clipped to 8 m.
  * Why this target. It isolates the world's motion (the movers) from the robot's own future motion, so no
    forecaster needs to predict the navigator's future decisions (no policy-prediction confound). A planner
    composes it with its own candidate motion ("control-aligned" use). Static rays are trivially persistent in
    this target, so every difference between methods comes from motion handling.
  * Computed analytically (ray–disc / ray–wall intersection, `nmc.forecast.range_forecast.raycast`). Check:
    analytic current scan vs the env's `mj_ray` scan differs by ≤ 1e-6 m on non-stale frames.
  * After an episode ends, the movers are advanced 50 more decisions with the env's own mover law (robot frozen),
    so every logged decision has all three labels (no censoring before collisions).
* **Horizons**: 12 / 25 / 50 decisions = 0.48 / 1.00 / 2.00 s (called 0.5 / 1 / 2 s).
* **Scored (frame, horizon) pairs ("valid")**: t ≥ 16 (full lag history); the current scan is not stale
  (|measured − analytic| < 5 cm on every ray: the env's scan at reset and at the world-shift onset is computed
  before the mocap bodies move, an existing env quirk, ~0.1 % of frames); no mover was spawned in (t, t + h]
  (crowd / pursuer onset: unforecastable for every method).
* **Mover-bearing ray** (t, h, i): ray i hits a mover now (at t) or in the target world (at t + h). Sub-sets
  reported separately: mover_now, mover_future, near (target < 3 m), all.

## 3. Inputs shared by every forecaster

Only the navigator's own sensor stream: the current and past 32-ray scans, measured v and ω (dead-reckoned
odometry, trapezoidal), past actions. Ego-motion compensation (`warp_lag`): the past scan's hit points are moved
rigidly by the odometry pose change and re-sampled at the 32 ray angles (linear interpolation between angular
neighbours unless they differ by > 0.3 m, then nearest; no-return stays no-return). The looming reflex's warp
(rotation by beam shift with lower envelope + v·T·cos θ translation, `looming_reflex.py`) is a tuned option of
heuristic (b).

## 4. Forecasters

### 4.1 (a) Persistence
ŷ = r_t (no parameters).

### 4.2 (b) Ego-compensated constant-velocity per ray (looming-reflex maths)
ṙ = (r_t − warp(r_{t−L})) / (L·dt), set to 0 where |r_t − warp| > jump, where either reading is no-return, and
(nb = 1) unless a neighbouring ray's ṙ has the same sign; ŷ = clip(r_t + gain·ṙ·min(h, hcap), 0, 8).
Grid (per horizon): warp {point, loom} × L {1, 2, 3, 4, 6, 8, 12, 16} × jump {0.15, 0.3, 0.6, 1.2} m × nb {0, 1}
× gain {0.25, 0.5, 0.75, 1} × hcap {0.25, 0.5, 1, 2} s.

### 4.3 (c) Per-ray Kalman rollout
Per ray, CV Kalman on (r, ṙ) in the current ray frame; each decision the previous posterior is ego-warped
(ranges by `warp`, ṙ and covariance from the angularly nearest source ray), predicted with r += ṙ·dt
(white-acceleration q), updated with the measured range (noise rm); innovation > gate or a no-return resets the
ray (r = z, ṙ = 0, P = diag(rm, pv0)). Rollout ŷ = clip(base + gain·ṙ·min(h, hcap)), base = posterior r or
measured r_t; no-return rays stay no-return.
Grid: q {0.1, 1, 10} × rm {1e-4, 1e-3, 1e-2} × gate {0.2, 0.4, 0.8} × pv0 {0.04, 0.25} × gain {0.25, 0.5, 0.75,
1} × hcap {0.5, 1, 2} × base {measured, posterior}.

### 4.4 (d) Cartesian blob tracker with a disc model (FutureRay's "Cartesian Kalman rollout", adapted)
Segment the scan into blobs (runs of returning rays, neighbour range step < seg); blobs of ≤ max_rays rays are
disc candidates; their hit-point centroid pushed `off` m away from the robot is tracked in the odometry frame
(greedy nearest association < gate, CV Kalman q / rm per axis). Rollout: tracks with age ≥ 3 and speed ≥ vmin
are erased from the scan (their rays take the larger flanking range) and redrawn as a disc of radius rad moved by
gain·v·min(h, hcap). It knows the movers are discs, a prior the learned models do not get.
Tuning (on the first half of the tuning set, units 67000–67003 = 480 episodes, because the tracker is ~10× slower
to run): two passes of coordinate descent per horizon from (seg 0.5, max_rays 3, gate 0.6, q 1, rm 1e-3,
vmin 0.15, rad 0.4, off 0.25, gain 1, hcap 2) over seg {0.3, 0.5, 0.8}, max_rays {2, 3, 4}, gate {0.4, 0.6, 1},
q {0.3, 1, 3}, rm {1e-4, 1e-3, 1e-2}, vmin {0.1, 0.15, 0.25, 0.4}, rad {0.3, 0.4, 0.5}, off {0.1, 0.25, 0.4},
gain {0.5, 0.75, 1}, hcap {0.5, 1, 2}.

### 4.5 Tuning and the "best heuristic"
Every heuristic is tuned **per horizon** on the training tuning set (units 67000–67007) to minimise RMSE on
mover-bearing rays (the primary metric) (`scripts/i11_tune.py`). The best heuristic at each horizon = the tuned
heuristic with the lowest **validation** mover-ray RMSE at that horizon; the 1 s one is the H1 comparator.

### 4.6 Learned forecasters (`scripts/i11_train.py`, CPU only)
* **Features (198)**: nearness 1 − r/8 (32); ego-compensated range rates (r_t − warp(r_{t−L}))/(L·dt) for
  L ∈ {1, 2, 4, 8, 16} (point warp, clipped ±4 m/s, scaled to ±1; 0 at no-return) (160); v/0.6, ω/1 (2);
  previous action one-hot (4). Standardised with train mean / sd (foldable into the first layer for int8).
* **Output (96)**: residual (y − r_t)/4 m per ray and horizon; ŷ = clip(r_t + 4·out, 0, 8).
* **SNN**: `terrain_snn2.DirectSNN(198, 96, hidden=(256, 256), T=2, readout="mem", carry=False)`, current-based
  LIF (no ALIF, no BN), 512 spiking neurons, ≈ 128 k weights.
* **MLP (control)**: 198-256-256-96 ReLU (same weights, same inputs, same outputs, same loss and schedule).
* **Training**: loss = Σ w (out − target)² / Σ w with w = valid · (1 + 4·mover-ray); training frames = every 2nd
  decision of the train split; Adam, OneCycle max lr 2e-3, batch 1024, grad-clip 1, E epochs (E fixed in §9);
  3 training seeds (0, 1, 2) per model. Epoch selection: lowest validation mover-ray RMSE at 1 s.
* No test data is touched until all 6 models and all heuristic choices are frozen (`frozen.json` with sha256 of
  the 6 checkpoints and the 3 tune files).

## 5. Metrics

* **Primary**: RMSE (m) over valid mover-bearing (frame, ray) pairs at h = 1 s, test split, all 4 conditions
  pooled.
* **Secondary** (test): RMSE per horizon × subset (all, mover, mover_now, mover_future, near) × condition; MAE on
  mover rays; near-hazard detection on mover rays: precision / recall / F1 of "ŷ < 1 m" against "y < 1 m" (and
  2 m); the SNN run with int8 fake-quantised weights (per-layer symmetric) at 1 s; the SNN's measured spike rates.
* **Energy per forecast (all 96 outputs)**: E1-v2 45 nm accounting (`nmc.eval.energy_v2` primitives, same
  conventions as `scripts/t1s_energy.direct_snn_nj`: int8 weights, int32 accumulate, int16 state; headline =
  state in registers, SRAM-state variant too), SNN from measured test spike rates; MLP via `mlp_energy` int8;
  heuristics by an op-count estimate at int16 (stated as an estimate). Feature extraction (warps) is common to all
  except persistence and is priced once, separately.

## 6. Statistics

* Clusters = test maps (env seed = unit × 100 + ep; 200 clusters; each holds 3 nets × 4 conditions episodes).
* Cluster bootstrap, 10,000 resamples, percentile 95 % CI, seed 0. In each resample: pooled SSE / count per
  method → RMSE; SNN RMSE = mean of the 3 training seeds' RMSEs (same for MLP).
* Relative reduction ρ = 1 − RMSE_SNN / RMSE_best-heuristic.
* **H1 PASS** iff ρ ≥ 0.15 **and** CI lower bound > 0. Otherwise: "better but below the bar" (CI > 0, ρ < 0.15),
  "no difference" (CI contains 0) or "worse" (CI < 0).
* H2 / SNN-vs-MLP: ρ for the MLP; Δ = RMSE_SNN / RMSE_MLP − 1 with CI. Reported, no bar.
* Per-training-seed ρ is reported (robustness); the bar uses the 3-seed mean.

## 7. Closed loop (only if H1 passes)

Forecast-triggered "auto" reflex on Frozen SNN v2 (AV's chosen response: front threat → turn away, side / rear →
forward; held 0.2 s): a threat is a ray with 1 s forecast < r_thr and forecast < current range − δ. Arms: SNN
forecaster vs the per-ray Kalman forecaster (same reflex, same gate grid), each with its own (r_thr, δ) chosen on
screening units 67150–67157 by max success over the 4 conditions from r_thr {0.8, 1.2, 1.6} m × δ {0.3, 0.6} m.
Evaluation units 67160–67199 × nets 0–2 × 4 conditions × 10 eps. Pre-registered: moving-collision rate ≥ 25 %
relative below the Kalman arm (cluster-bootstrap CI excluding 0) and success TOST-equivalent within ±5 pts or
better. Details may be refined by an amendment before any closed-loop episode runs.

## 8. Visual evidence

Top-down GIF + strip of a test episode with a mover crossing: rays drawn, the true 1 s world-forecast range vs the
SNN and the Kalman forecast; figures: RMSE vs horizon per method (all / mover), mover-ray error by condition.

## 9. Pilots before the lock (all disclosed)

* Pilot collection unit 61090 (crowd, net 0): found the stale-scan frames (§2) and the seed collision; deleted.
* Heuristic smoke test on train unit 67000 (100 episodes), untuned defaults: mover-ray RMSE 0.5 / 1 / 2 s =
  persistence 1.70 / 2.28 / 2.97, cv(L=4) 1.70 / 2.29 / 3.03, Kalman 1.71 / 2.33 / 3.07, blob 1.97 / 2.52 / 3.07.
  Static-scene warp error (point warp, odometry): median 1.0 / 2.1 / 5.1 cm at lag 1 / 4 / 16; true-pose warp is
  no better (odometry is not the limit; 32-ray re-sampling is). The looming-reflex warp is much worse at edges
  (p90 2.6 m: its lower envelope always mixes in the neighbouring beam).
* Training pilots (25 % of train frames, 3 epochs, scored on the last 60 k train frames, not used for selection):
  SNN mover-ray RMSE at 1 s 2.25 → 2.14; MLP 2.01 → 1.91. Both learn; ~10 s (SNN) / ~4 s (MLP) per 92 k frames
  per epoch on one thread. → **E = 40 epochs** for both (≈ 400 k frames per epoch).
* The CV-tuning job (`i11_tune.py --which persistence,cv`, grid exactly as §4.2) was started at 20:08, a few minutes
  before this lock; its output had not been read when the file was hashed.
* Observation recorded before the lock (affects interpretation, not the bar): RMSE on mover rays is dominated by
  range jumps (a ray's range switches between the mover and the background), whose sign / timing is uncertain.
  An MSE-trained model can lower RMSE by predicting intermediate ("hedged") ranges. Heuristics can hedge only
  through gain < 1. MAE and near-hazard F1 (§5) are reported to show whether a win is more than hedging.
