# I11 — Can a small spiking network forecast LiDAR range better than hand-made forecasters?

_2026-12-15 19:40 → 2026-12-16 01:30 EET (agent paused 20:20–00:00 by an API rate limit; detached jobs kept
running) · Windows laptop, CPU only, ≤ 5 worker processes · MuJoCo Go2NavEnv · nothing committed._

## In plain words

We logged what the robot's 32-ray LiDAR sees while the spiking navigator (Frozen SNN v2) walks among moving discs.
Then we asked several forecasters to predict, from the past few scans and the robot's own motion, what each ray will
read 0.5, 1 and 2 seconds later. "Hand-made" forecasters are simple rules:
* (a) assume nothing changes;
* (b) extrapolate each ray's range rate;
* (c) a Kalman filter per ray;
* (d) a tracker that groups rays into blobs, treats each blob as a disc and moves it at its estimated velocity.
Our spiking network (the same recipe as the successful S_star terrain walker) and a same-size normal network (MLP)
were trained on the same data.

**Result: the pre-set bar is not met.**
* The spiking network beats simple rules (a)–(c) by about 19 %.
* The best hand-made forecaster, the disc tracker (d), is much stronger. Against it the spiking network's error on
  mover rays at 1 s is only **10.4 % lower (95 % CI 9.7–11.2 %)**. The bar was 15 %.
* Most of that 10 % is "hedging": the network predicts in-between ranges when unsure, which lowers the squared
  error but does not help to find obstacles:
  * its absolute error on mover rays at 1 s is 2.6 % *worse* than the tracker's;
  * it detects "obstacle closer than 1 m in 1 s" much less often (recall 33 % vs 62 %; F1 0.47 vs 0.65);
  * on all rays it is 9 % *worse* than simply assuming nothing changes.
* The normal MLP is slightly better than the spiking network (by 2.9 % RMSE, CI 2.6–3.1 %). So nothing here is
  spiking-specific.
* The spiking network costs ≈ 511 nJ per forecast (int8, 45 nm model), vs 743 nJ for the int8 MLP. The hand-made
  rules cost ≈ 1 nJ (estimate).

Following the pre-registration, the closed-loop test was **not run** (it was gated on passing the offline bar).

## TL;DR (test split: 2,400 episodes on 200 fresh maps; cluster bootstrap over maps, 10,000 resamples)

1. **H1 (primary): RMSE on mover-bearing rays at 1 s**, SNN (3 training seeds) vs the best heuristic chosen on
   validation (= the blob/disc tracker (d) at every horizon):
   * **ρ = 10.4 % [9.7, 11.2] → "better but below the bar"** (bar: ≥ 15 % with CI > 0);
   * per training seed: 10.1 [9.4, 10.9] / 10.6 [9.9, 11.3] / 10.6 [9.9, 11.4] %.
2. **H2: same-size MLP**: ρ = 12.9 % [12.2, 13.7], also below the bar.
   * SNN RMSE / MLP RMSE − 1 at mover / 1 s = **+2.9 % [2.6, 3.1]**: the spiking net is slightly worse.
3. **Against the lead's three named heuristics** (secondary, `extra_test.json`):
   * SNN beats each of persistence / constant velocity / per-ray Kalman by **19.3 / 19.0 / 19.3 %** (CIs ± 0.5) at
     mover / 1 s. Against these alone it would have cleared 15 %.
   * Tuned on mover-ray RMSE, (b) and (c) collapse to almost-persistence (Kalman gain 0.25). Extrapolating 1–2-ray
     discs does not pay under squared error.
   * Only the disc tracker beats persistence: 2.10 vs 2.33 m.
4. **Hedging check (secondary).** At 1 s on mover rays:
   * MAE: SNN 2.6 % *worse* than the tracker [−3.9, −1.3]; MLP equal (+0.2 [−1.1, 1.5]). At 2 s the SNN is 3.2 %
     better [1.8, 4.5].
   * Near-hazard detection ("ŷ < 1 m" vs "y < 1 m"): F1 tracker 0.65, SNN 0.46–0.48, MLP 0.47–0.49, Kalman 0.55.
     The learned nets are precise (0.79) but miss two thirds of the near hazards (recall 0.33).
   * All rays: SNN 1.109 m vs persistence 1.016 m (9.2 % worse [7.6, 10.9]).
5. **int8.** Fake-quantised int8 weights: identical (1.879 vs 1.879 m).
6. **Energy per forecast** (96 outputs, E1-v2 45 nm, int8 / int32 acc / int16 state):
   * SNN, state in registers: **511 nJ** (SRAM state 529 nJ), at measured spike rates of 33 % (layer 1) and 11 %
     (layer 2) per tick. Dense-equivalent of the same net 1,172 nJ.
   * int8 MLP: **743 nJ**.
   * Heuristics, op-count estimates: Kalman ≈ 0.9 nJ, blob tracker ≈ 0.9 nJ. The shared ego-warp features ≈ 1.4 nJ.
7. **Closed loop: not run.** The pre-registered gate (§7) required H1 to pass. The SNN's low near-hazard recall
   also argues against it as a brake / reflex trigger compared with the tracker.

![rmse](figures/fig_i11_rmse_vs_horizon.png)
![forest](figures/fig_i11_reduction_forest.png)
![conditions](figures/fig_i11_mover_rmse_by_condition.png)

## 1. Why this test

L2 / I11 was proposed as the thesis's first "spiking beats heuristic" test with a mechanism behind it. Small movers
fall on 1–2 rays (11.25° spacing), where hand rules lose them, and a learned forecaster could use the neighbouring rays.
Since X2 / X3 / V3 / V3.1 all ended "spiking ≈ heuristic", the controls had to be strong and tuned. FutureRay
(arXiv 2609.32158) uses persistence and a Cartesian Kalman rollout as baselines; we added a disc-model blob tracker
because the lead's "hand rules lose 1–2-ray movers" claim had to be tested against the best hand rule we could
build. That tracker is what decided H1.

## 2. What was compared (PLAN.md §2–4, locked 2026-12-15 20:17 before the main fit; `PLAN.sha256`)

**Data.** Frozen SNN v2 (nets 0–2) walked the Go2 in `Go2NavEnv` under E4's four mover conditions: no shift, fast
movers ×5, pursuer 0.45 m/s, crowd +9 (onset 3 s). Seeds were fresh, 67000–67199 (`seed_scan.json`). The first
choice, 61xxx, collided with RTMA screening and was dropped.

| split | units | episodes | decisions | used for |
|---|---|---|---|---|
| train | 67000–67023 | 2,880 | 801,301 | learned models; heuristic tuning on 67000–67007 (blob: 67000–67003) |
| val | 67040–67047 | 960 | 259,909 | epoch selection; choice of the best heuristic |
| test | 67100–67119 | 2,400 | 649,884 | scored once, after `frozen.json` |

**Target ("world-forecast range").** For each decision t and horizon h ∈ {0.48, 1.0, 2.0 s}, the target is what each
of the 32 rays would read from the robot's pose at t if the world had moved on to t + h (statics, walls, movers at
t + h).
* This isolates the movers' motion from the robot's own future motion, so no forecaster has to guess what the
  navigator will do next.
* Labels are exact: analytic ray casting, checked against `mj_ray` to ≤ 1e-6 m.
* Movers are advanced 50 decisions past the end of each episode, so frames just before a collision still have labels.

**Scored pairs.**
* t ≥ 16.
* The current scan is not stale. The env computes its reset / onset scans before the mocap bodies move (~0.1 % of
  frames); see debug-log `2026-12-15_i11-seeds-and-stale-scan.md`.
* No mover was spawned in (t, t + h].

**Mover-bearing ray** = the ray hits a mover now (at t) or in the target world (at t + h). Test counts at 1 s:
18.6 M valid ray-pairs, 3.54 M of them mover-bearing.

**Forecasters.** All see only the scan history, the measured v and ω, and past actions.

| forecaster | what | tuned (train, per horizon, on mover-ray RMSE) → chosen at 1 s |
|---|---|---|
| (a) persistence | ŷ = r_t | – |
| (b) constant velocity per ray | ego-compensated range rate (looming-reflex maths; point or looming warp) | point warp, lag 12, jump 0.3 m, gain 1.0, hcap 1 s |
| (c) per-ray Kalman | CV Kalman on (r, ṙ), ego-warped each step | q 10, rm 1e-4, gate 0.4 m, **gain 0.25**, hcap 0.5 s (≈ persistence) |
| (d) blob tracker + disc | blobs ≤ 4 rays → disc centroids, Cartesian CV Kalman, erase + redraw disc | seg 0.3, gate 1.0, q 0.3, rm 1e-2, vmin 0.15, rad 0.5, off 0.25, gain 0.5, hcap 1 s |
| MLP | 198-256-256-96 ReLU | 40 epochs, epoch by val (5–7) |
| **SNN** | `DirectSNN` (S_star recipe): direct-current input, 2 × 256 current-based LIF, T = 2, no carried state, membrane readout of 96 outputs | 40 epochs, epoch by val (22–25) |

Learned inputs (198):
* the current scan;
* ego-warped range rates at lags 1 / 2 / 4 / 8 / 16 (the same warp as (b));
* v and ω;
* the previous action.

Output: the residual to r_t per ray and horizon. Loss: weighted MSE, with mover rays weighted ×5. Full tuning tables
are in `results/tune_*.json`.

## 3. Results (test; `analysis/eval_test.json`, `analysis/extra_test.json`)

**RMSE (m), 95 % cluster-bootstrap CI** (all valid rays / mover-bearing rays):

| method | 0.5 s all | 0.5 s mover | 1 s all | **1 s mover** | 2 s all | 2 s mover |
|---|---|---|---|---|---|---|
| (a) persistence | 0.699 [0.680, 0.717] | 1.729 [1.696, 1.764] | 1.016 [0.989, 1.043] | 2.328 [2.288, 2.371] | 1.404 [1.365, 1.442] | 2.875 [2.832, 2.920] |
| (b) const. velocity | 0.725 | 1.719 | 1.023 | 2.319 [2.279, 2.362] | 1.409 | 2.873 |
| (c) per-ray Kalman | 0.718 | 1.723 | 1.026 | 2.327 [2.287, 2.370] | 1.405 | 2.876 |
| (d) blob tracker + disc | 1.077 | 1.586 [1.559, 1.612] | 1.379 | **2.097 [2.064, 2.132]** | 1.859 | 2.554 [2.520, 2.590] |
| MLP (3 seeds) | 0.771 | 1.441 [1.415, 1.467] | 1.123 | 1.827 [1.799, 1.856] | 1.488 | 2.145 [2.117, 2.175] |
| **SNN (3 seeds)** | 0.770 | 1.474 [1.447, 1.501] | 1.109 | **1.879 [1.850, 1.909]** | 1.477 | 2.207 [2.178, 2.237] |
| SNN int8 (fake-quant) | 0.772 | 1.474 | 1.111 | 1.879 | 1.478 | 2.208 |

**Relative reduction ρ = 1 − RMSE_learned / RMSE_heuristic** (mover rays, %, CI):

| | vs (a) | vs (b) | vs (c) | **vs best = (d)** |
|---|---|---|---|---|
| SNN 0.5 s | 14.8 [14.3, 15.2] | 14.3 | 14.4 | 7.0 [6.1, 7.9] |
| **SNN 1 s** | 19.3 [18.8, 19.8] | 19.0 [18.5, 19.5] | 19.3 [18.7, 19.8] | **10.4 [9.7, 11.2]** |
| SNN 2 s | 23.2 | 23.2 | 23.3 | 13.6 [12.8, 14.3] |
| MLP 1 s | 21.5 | 21.2 | 21.5 | 12.9 [12.2, 13.7] |

On all rays the best heuristic is persistence: SNN −9.2 % [−10.9, −7.6], MLP −10.6 % (both worse).
(`fig_i11_reduction_forest.png` plots ρ against the mover-chosen comparator, the tracker, for every subset. Its large
"all" values reflect the tracker's poor all-ray error, not a strength of the nets.)

**Per condition** (mover / 1 s, ρ vs tracker): no shift 11.1 [9.7, 12.6]; fast ×5 6.6 [5.8, 7.4]; pursuer
15.6 [13.8, 17.6]; crowd 11.4 [10.6, 12.1] %. MLP: 12.9 / 9.5 / 18.9 / 13.0.
* Only on the pursuer does the SNN's point estimate pass 15 %. That is a post-hoc subset, not the pre-registered pool.

**Near-hazard detection on mover rays** (ŷ < 1 m vs y < 1 m; F1 at 0.5 / 1 / 2 s):

| | persistence | Kalman | tracker | SNN (3 seeds) | MLP (3 seeds) |
|---|---|---|---|---|---|
| F1 | 0.74 / 0.54 / 0.34 | 0.76 / 0.55 / 0.34 | **0.81 / 0.65 / 0.55** | 0.63–0.64 / 0.46–0.48 / 0.35–0.37 | 0.63–0.65 / 0.47–0.49 / 0.37–0.39 |
| precision / recall at 1 s | 0.73 / 0.42 | 0.73 / 0.44 | 0.69 / 0.62 | 0.79 / 0.32–0.34 | 0.79–0.81 / 0.33–0.36 |

**MAE on mover rays (m), 0.5 / 1 / 2 s:**
* tracker 0.785 / 1.293 / 1.788;
* SNN 0.87 / 1.32–1.33 / 1.72–1.74;
* MLP 0.86–0.87 / 1.28–1.31 / 1.66–1.68;
* persistence 0.872 / 1.497 / 2.191.

**Energy per forecast** (`analysis/energy.json`):

| | nJ, state in registers | nJ, state in SRAM | notes |
|---|---|---|---|
| SNN (198-256-256 LIF, T = 2, 96 membrane outputs) | **511** | 529 | rates 0.33 / 0.11 per tick; 50.7 k input MACs + 48.5 k SynOps; weight fetches dominate (489 nJ) |
| same SNN at rate 1.0 (dense) | 1,172 | – | |
| int8 MLP 198-256-256-96 | **743** | 743 | |
| ego-warp features (5 lags) | ≈ 1.4 | | op-count estimate |
| Kalman / blob tracker | ≈ 0.9 / ≈ 0.9 | | op-count estimate |

## 4. Clips (`gifs/`, selected mechanically by "a mover 1–3 m ahead crossing at ≥ 0.2 m/s", not by forecast quality)

Each GIF frame:
* **Left: top-down view.**
  * Blue = static discs, orange = movers, dashed = mover 1 s later.
  * × = true 1 s range per ray, green = SNN, red = Kalman.
* **Right: per-ray 1 s forecasts.** Shaded = mover-bearing rays.

* `i11_crossing_0_none.gif` (+ `_strip.png`; no shift, net 0, env 6710000, t 4.9–7.8 s).
  * **Verdict: the clearest case for the SNN.**
  * As the mover enters the front-left rays (t 6.6 s, 7.8 s), the SNN already predicts the drop to ≈ 2 m on one or two
    rays, while Kalman / persistence keep the 4–5 m background.
  * The same strip shows the cost: on far static rays the SNN predicts 0.3–0.6 m too short (e.g. rays at 150–170°).
    That is the hedging that makes it worse than persistence on all rays.
  * Clip mean mover-ray RMSE: SNN 1.06, Kalman 1.35, persistence 1.36 m.
* `i11_crossing_1_crowd.gif` (crowd, net 0, env 6710001, t 0.6–3.4 s).
  * **Verdict: mixed. In close contact the SNN is noisy across neighbouring rays.**
  * The robot starts next to a mover, which sits at 0.6 m across ~6 rays. Within that sector the SNN's forecast
    jumps between 0.7 and 3.7 m from ray to ray, while Kalman = persistence is right on most of them.
  * At the disocclusion edge (true jumps to 8 m) no method is right.
  * From 2.2 s the crowd spawns (frames with a spawn inside the horizon are not scored).
  * Clip mean: SNN 2.20, Kalman 2.32, persistence 2.33 m.
* Neither clip shows the blob tracker. The GIF compares the SNN with the lead's named comparator (Kalman), as
  specified. The tracker's advantage is in the tables.

## 5. Interpretation

* **The mechanism is partly real.** A learned forecaster does extract mover information that per-ray rules (b) and
  (c) cannot: −19 % RMSE, and it anticipates movers entering a ray (clip 0).
* **A hand-written disc tracker gets most of the same benefit.** It uses the same neighbouring-ray context, plus the
  prior that movers are discs. The lead's premise "hand rules lose 1–2-ray movers" holds for per-ray rules but not
  for a blob/disc tracker.
* **What is left of the learned advantage over the tracker is mostly squared-error hedging, not better detection.**
  Equal or worse MAE at 0.5–1 s, much lower near-hazard recall, worse all-ray error.
* **Spiking adds nothing beyond "learned".** The MLP is 2.9 % better; the SNN is 31 % cheaper than the int8 MLP under
  E1-v2, but ~500× more expensive than the heuristics.
* **For the thesis.** This is the fifth "spiking ≈ / < heuristic once the heuristic is good" outcome (X2, X3, V3,
  V3.1, I11). It is also the first where a learned model clearly beats the *simple* heuristics. That should be stated
  together with the stronger control.
* **Link to I8.** I8 (observable-velocity MPC with a scan-only tracker, `archive/I8_observable_velocity_mpc/`) is
  still running (eval launched 16 Dec 00:10); no result to quote yet. If I8 shows a scan tracker gives the MPC most of
  the privileged gain, that agrees with this result: the information is extractable by hand.

## 6. Caveats

* **Target choice.** The world-forecast target holds the robot still (PLAN §2), so the robot's own future motion is
  excluded on purpose. A "true future scan" target would add ego-motion prediction, where a learned model could gain
  for reasons unrelated to movers.
* **RMSE as primary metric** rewards hedging on bimodal range jumps. This was noted before the lock (PLAN §9) and is
  why MAE / hazard F1 are reported. The bar was kept as pre-set.
* **Heuristic tuning.**
  * The blob tracker was tuned on half the tuning set (480 episodes; PLAN §4.4), by two passes of coordinate descent.
    The second pass still improved it, so a fuller search would probably make it stronger, not weaker.
  * Heuristics were tuned on mover-ray RMSE only, which is why (d) is poor on all rays.
* **Learned-model capacity / recipe.**
  * One size (2 × 256), one loss weighting (mover × 5), one input design, 40 epochs.
  * The MLP's best epochs were early (5–7): it overfits, and a regularised or larger model might do better.
  * The SNN's best epochs were 22–25.
* **Single driver.** All data come from Frozen SNN v2 trajectories; the forecasters were not tested on other
  navigators' state distributions.
* **Energy.** The heuristic numbers are op-count estimates. The SNN / MLP numbers use the repo's analytic E1-v2
  model, not hardware.
* **Statistics.** CIs are cluster-bootstrap over the 200 test maps; the three nets × four conditions on a map are
  treated as one cluster.

## 7. Protocol, hashes, deviations

| item | value |
|---|---|
| PLAN | `PLAN.md`, sha256 `62706ad2…ace4e1`, locked 2026-12-15 20:17 (`PLAN.sha256` also hashes 8 code files); `.gitattributes` `-text` for PLAN, `scripts/i11_*.py`, `src/nmc/forecast/*.py` |
| freeze | `frozen.json` (sha256 of the 6 checkpoints, 4 tune files, `best_heuristic.json`), sha in `frozen.sha256`, written before any test forecast |
| seeds | `seed_scan.json`: 0 hits; literal hits are non-seed numbers |
| compute | collection ≈ 25 / 10 / 21 min (train / val / test); tuning cv 33 min, Kalman 14 min, blob 8 min; SNN ≈ 25–45 min / seed, MLP ≈ 9 min / seed (1 thread each) |

**Deviations / disclosures.**
1. The cv-tuning job was started at 20:08, 9 min before the lock, with the grid exactly as in PLAN §4.2. Its output
   was not read before hashing (PLAN §9).
2. The agent was paused 20:20–00:00 (API rate limit). Detached jobs (val collection, cv tuning) finished meanwhile;
   nothing was changed.
3. SNN seed 2 was trained as a separate process in parallel with seed 1 to save time (same command; the chain script
   was told to skip it). Same code, same arguments.
4. `scripts/i11_extra.py` (per-heuristic comparisons, MAE CI, per-condition ρ) was written after the lock and before
   the test was scored. It is exploratory and not hashed.
5. The val evaluation was run twice (heuristics only, then with the learned models). `best_heuristic.json` came out
   byte-identical (sha `9237e869…` = the hash in `frozen.json`).

## 8. Files

* `PLAN.md`, `PLAN.sha256`, `frozen.json`, `frozen.sha256`, `seed_scan.json`, `PROGRESS.md`.
* `results/`: `tune_{persistence,cv,kalman,blob}.json`, `best_heuristic.json`, `train_{snn,mlp}_s{0,1,2}.json`.
* `analysis/`:
  * `eval_val.{json,md}`, `eval_test.{json,md}` (incl. bootstrap);
  * `extra_test.json`;
  * `energy.json`.
* `figures/`: `fig_i11_rmse_vs_horizon.png`, `fig_i11_reduction_forest.png`, `fig_i11_mover_rmse_by_condition.png`.
* `gifs/`: `i11_crossing_0_none.gif` / `_strip.png`, `i11_crossing_1_crowd.gif` / `_strip.png`, `clips.json`.
* `logs/`: every job log, `chains.sh`.
* Code (new files only):
  * `src/nmc/forecast/{range_forecast,data}.py`;
  * `scripts/i11_{collect,features,tune,train,predict,eval,extra,energy,figures,gifs,seed_scan}.py`.
* Data (not in git): `data/i11/` (episodes, features, predictions, checkpoints).
* Debug log: `docs/debug-log/2026-12-15_i11-seeds-and-stale-scan.md`, `docs/debug-log/2026-12-16_i11-result.md`.

**Reproduce:**
```
PYTHONPATH=src python scripts/i11_collect.py --split {train,val,test}
PYTHONPATH=src python scripts/i11_features.py --split {train,val,test}
PYTHONPATH=src python scripts/i11_tune.py --which persistence,cv,kalman,blob
PYTHONPATH=src python scripts/i11_train.py --kind {snn,mlp} --seed {0,1,2} --epochs 40
PYTHONPATH=src python scripts/i11_predict.py --split {val,test}
PYTHONPATH=src python scripts/i11_eval.py --split val
PYTHONPATH=src python scripts/i11_eval.py --split test --boot 10000
PYTHONPATH=src python scripts/i11_extra.py --split test
PYTHONPATH=src python scripts/i11_energy.py
PYTHONPATH=src python scripts/i11_figures.py
PYTHONPATH=src python scripts/i11_gifs.py
```
