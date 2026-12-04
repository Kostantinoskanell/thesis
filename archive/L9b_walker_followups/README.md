# L9b — Follow-ups on the MuJoCo spiking walker (PPO + fall penalty, device-aware fine-tuning, a new L-B gate signal)

> **Errata 2026-12-03 (W2, found by L9c; lead checked H1 against this README's own pooled task-failure rates: 77.9 − 7.9 = −70.0).**
> (1) The "Δ task failures" columns were computed on episodes **both** arms survived (`l9_stats.paired` default), which is wrong for an outcome that includes falls. Corrected (all episodes, L9 held-out set): H1 −23.6 → **−70.0 [−81.7, −55.7]**; H2 −39.5 → **−62.8 [−70.2, −55.2]**; H3 −5.5 → **−8.6 [−23.8, +2.9]**; H4 −25.2 → **−46.9 [−54.4, −39.3]**; R1 +2.1 → **−2.2 [−6.4, +1.8]** (§3b "task failures unchanged" stays qualitatively true); R2 +0.5 → **−3.8 [−8.3, 0.0]**. No verdict changes (all H/R decisions are on falls); pooled task-failure rates in the cell tables were already correct. `docs/debug-log/2026-12-03_l9b-taskfail-both-survived.md`.
> (2) PPO training (PPO-fp, and L9's PPO) suffered a rare GPU-vs-NumPy replay divergence of the spiking actor (~10 % of iterations, PPO ratios up to 9e10): training was noisier than intended; held-out numbers measure the final policies and stand. Fix flag `--pg-mask-diverged` (L9c). `docs/debug-log/2026-12-03_l9-ppo-replay-divergence.md`.

_2026-11-28 04:16 → 06:30 EET · Weekend Track L9b · PC 2 (Linux, MuJoCo 3.17.0, RTX 5060 Ti) · nothing committed (the lead commits)_

Builds on `archive/L9_mujoco_spiking_walker` (the walker `t2c_sp`, its harness, its protocol and its
statistics), D31, `archive/DA_device_plasticity` (the device model) and `archive/F1_fixed_point`.

## TL;DR

* **Device-aware fine-tuning makes the spiking walker usable on 16-level memristors.** This is
  new, and it is the headline (pre-registered, sha256 `51620163…`).
  * Method: fine-tune `t2c_sp` with the D-A device programming in the forward pass (straight-through,
    fresh programming noise and d2d every step) plus one DAgger round collected on a simulated
    chip.
  * Held-out falls under the *same* programming fall:
    * 16 levels: 69.0 % → **7.4 %** (Δ −61.7 pts [−76.4, −42.1]);
    * 16 levels + 2 % write noise + 5 % d2d, 5 chips: 70.4 % → **16.4 %** (Δ −54.0 [−65.7, −42.8]);
    * 32 noisy levels: 51.3 % → 14.4 % (Δ −36.9 [−46.6, −27.0]).
  * H1, H2 and H4 hold. H3 (noise-free L32, base already only 6 % falls) does not.
  * Replicated on a fresh held-out set to within 2 pts.
  * A pre-registered second device-DAgger round (post-hoc recipe) brings 16 levels to **2.4 %**
    and noisy 16 levels to **9.8 %** falls, but tracking gets slightly worse.
  * Not yet float-equivalent: no arm × device meets the "survives" margins (≤ +5 pts falls and
    ≤ +0.03 m/s vs float).
  * The tuned walker is tied to its level count: dq16 in float falls 8.6 %.
  * Energy under the device: 29–32 nJ/step.
* **The pre-registered PPO met its criteria on the verdict set** (sha256 `572260ee…`). PPO-fp
  (decaying BC, asymmetric critic, fall penalty, 12.3 M samples, 3 seeds, final iterate) vs the
  distilled walker:
  * CoT −0.199 [−0.244, −0.154] (−9 %; now 5 % *below* the teacher);
  * planar error −0.024 [−0.033, −0.016] m/s (half the gap to the teacher closed);
  * falls +0.7 [0, +1.9] pts (3/420, non-inferior within 2 pts).
  * **Caveats:**
    * The fall penalty did not remove the 3 falls (same as L9's PPO, all at fwd 0.8–1.0).
    * On the fresh replication set C2 fails: 5 vs 1 falls / 420, upper bound +3.6 pts.
    * Energy rises 26.3 → 32.9 nJ.
    * Part of the CoT gain is walking closer to the commanded speed.
  * Video checked: the trot is preserved.
* **L-B gate:**
  * The pre-registered screen of two more efference-copy signals (fore-aft and leg-deviation
    asymmetry) failed: they close on ≤ 0.3 % of weak-leg steps, so they were not tested on
    held-out. The walker does not compensate in its commands, so efference copies cannot see the
    fault.
  * A post-hoc **reafference** signal (servo tracking error), pre-registered before its held-out
    run:
    * it removes about 80 % of ThreshAdapt's harm under the weak leg: −19.8 pts [−28.6, −11.4]
      vs ThreshAdapt, replicated −17.4;
    * it is still +4.8 [+0.7, +8.6] pts worse than no homeostasis, so G2 fails;
    * verdict: "reduces harm", not "works". D31's "no homeostasis on the walker" stands.
* Proposed D31 amendment (§7): the weight-precision constraint becomes "≥ 64 levels, **or**
  16–32 levels with device-aware fine-tuning for the target level count (residual 2–16 % falls)".
  Also: the pre-registered PPO fine-tune is an optional CoT/tracking upgrade at ~1 % falls at top
  speed and +6.6 nJ.

## 0. Progress log (EET)

| time | event |
|---|---|
| 04:16 | started; read L9 README (all), l9_ppo / l9_variants / l9_walktest / l9_stats / l9_distill / l9_collect / l9_calib, np_popsan, popsan_actor, eprop_device. Machine shared with another track (8 CPU workers); my cap 8 workers, GPU mine. |
| 04:18 | `scripts/l9b_ppo.py` = copy of `l9_ppo.py` + `--fall-penalty`, `--ckpt-every` (additive). 4-iteration smoke test in scratch (3.9 s/it alone at 256 envs; code runs, no performance-based choice). |
| 04:19 | **`prereg_ppo.json` frozen, sha256 `572260ee…a12073`.** PPO-fp launched, 3 seeds × 1000 it × 256 envs × 48 steps (12.3 M samples). |
| 04:20 | `src/nmc/locomotion/l9b_protocol.py` (fresh replication set `heldout_b`, seeds 9200–9359; task-failure threshold 0.35 m/s from the selection set), `scripts/l9b_walktest.py`, `scripts/l9b_qat.py` (straight-through device programming in the forward pass). |
| 04:21 | Selection set, base walker under programming (`results/pilot/sel_base_dev.json`): L16 falls 20–43/50 per seed, **L32 clean only 1–6/50, but L32 s2 d5 4–34/50** — the 2 % programming error is about 60 % of an L32 level step, so the noisy devices matter as much as the level count. |
| 04:21–04:26 | QAT pilot (s0, L16, stage Q1 only; selection set): **falls under L16 36/50 → 3/50**, L16 s2 d5 (chips 0, 1) 23 and 20/50 → 7 and 3/50; float (unprogrammed) 0 → 5/50. |
| 04:23 | `scripts/l9b_gate.py` (fa / ld signals); clean calibration on the selection set. **`prereg_gate.json` frozen, sha256 `e2a5eb60…31cd`.** |
| 04:24 | Gate screening (screening seeds 150–152): fa and ld gates close on ≤ 0.3 % of steps under the weak leg; falls identical to ThreshAdapt (42/90). **Pre-registered rule → no eligible signal; fa/ld held-out test NOT run as confirmatory.** |
| 04:26 | **`prereg_qat.json` frozen, sha256 `51620163…d874`** (recipe frozen after the pilot, unchanged). 6 fine-tuning runs launched (L16/L32 × seeds 0–2, 2 at a time). Base-walker held-out evaluations launched (both sets, all devices; reproduce L9's device numbers fall-for-fall). |
| 04:26–04:27 | Post-hoc third signal pe (servo tracking error, a reafference signal), screened on the same screening seeds: closure 10–21 % under the weak leg, falls 32/90 vs ta 42/90, Frozen 26/90. **`prereg_gate_pe.json` frozen, sha256 `7a229131…c4e7a3`**, before any held-out gate run. |
| 04:30–04:46 | Gate held-out runs (both sets). Frozen / ta / tag reproduce L9 §5c exactly. |
| 04:46 | L9's exploratory PPO checkpoints re-run on both sets (descriptive comparator; 3/420 falls on the L9 set, as in L9). |
| 04:44–05:21 | 6 device-aware fine-tuning runs done (Q1 → device round → Q2, ~19 min per pair on the shared GPU; device-round falls 190–230 per 256 × 1000 with pushes). |
| 04:48 | Debug-log `2026-11-28_l9-calib-import-side-effect.md` (importing `l9_calib.py` runs its calibration on argv; caught, nothing written). |
| 05:21–05:33 | Device held-out evaluation (both sets). **H1, H2, H4 hold; H3 not** (§3). GIF rendered and checked (base tips over at 2.4 s, dq16 walks). |
| 05:35 | **`prereg_qat_r2.json` frozen, sha256 `9ef9a97d…428f`** (second device-DAgger round; recipe post hoc, test pre-registered); runs 05:35–05:53, evaluated 05:53–06:05: R1, R2 hold on the L9 set. |
| 06:17 | PPO-fp 3 × 1000 iterations finished (≈ 2 h each with GPU sharing). Held-out evaluation: **C1–C3 met on the L9 set (SUCCESS); replication fails C2** (5 vs 1 falls). GIFs rendered, strips checked. |
| 06:25 | README, figures. |

## 1. What was asked and what was done

1. **Pre-registered L7-style PPO** on `t2c_sp` with decaying BC, asymmetric critic, a fall penalty and a larger budget (§2).
2. **Device-aware fine-tuning** so the walker survives 16- and 32-level memristive programming (§3). New; links D-A to locomotion.
3. **Exploratory L-B gate on a different efference signal** under the weak-leg shift (§4); it became a pre-registered test of a post-hoc signal after the pre-registered screen failed.

Everything reuses L9's harness, held-out protocol and statistics unchanged
(`scripts/l9_stats.py`: unit = training seed × episode, paired, hierarchical bootstrap 10,000 reps,
95 % percentile CI). Each confirmatory test was frozen by sha256 **before** its held-out run.
Because L9's held-out set had already been looked at (L9's exploratory PPO and device runs
motivated these follow-ups), every test is also run on a **fresh replication set `heldout_b`**
(same structure, 140 episodes, reset seeds 9200–9359 never used before). The verdict is on L9's
held-out set as pre-registered; `heldout_b` is reported next to it.

| lock | file | sha256 | frozen (EET) |
|---|---|---|---|
| PPO | `prereg_ppo.json` | `572260ee356d1633dad1b28e47b270027d7640544ba6ccbd0aefe30ab5a12073` | 04:19 |
| gate (fa/ld) | `prereg_gate.json` | `e2a5eb60dbd7d42ff75a699895b1bf97f9e9528a765897390f529481306a31cd` | 04:23 |
| device fine-tuning | `prereg_qat.json` | `51620163484c6ca0e9b094305cf63a89c29803d4a681b4cd396d4134ad05a874` | 04:26 |
| gate (pe) | `prereg_gate_pe.json` | `7a2291311f48b6a140f3a992f502f7825fa3c3722a72b9ee8552b73d73c4e7a3` | 04:27 |

## 2. Follow-up 1 — pre-registered PPO with a fall penalty (`prereg_ppo.json`)

**Recipe** (`scripts/l9b_ppo.py` = L9's `l9_ppo.py` + an extra terminal reward −5 at a fall;
everything else is L9's):
* actor: distilled `t2c_sp`, carried state, firing penalties kept;
* learned Gaussian std;
* asymmetric privileged MLP critic;
* PPO clip 0.2, lr 3e-5;
* BC to the teacher at the visited states, coefficient decaying linearly 1 → 0;
* Playground joystick reward;
* budget: 1000 iterations × 256 envs × 48 steps = 12.3 M samples per seed (6.8× L9's exploratory
  run), 3 seeds, about 2 h each on the shared GPU;
* evaluated checkpoint: the **final iterate**, with no selection.

**Held-out results** (L9 set; `results/ppo_heldout.md`):

| policy | falls (per seed) | planar err | yaw err | CoT (transl.) | P W (transl.) | jitter | E int8 nJ |
|---|---|---|---|---|---|---|---|
| teacher | 0/140 | 0.083 | 0.059 | 2.152 | 131 | 0.081 | 1143 |
| distilled `t2c_sp` | 0/420 (0/0/0) | 0.129 | 0.132 | 2.240 | 119 | 0.106 | 26.3 |
| **PPO-fp** (this, final iterate) | 3/420 (1/1/1) | **0.105** | 0.126 | **2.045** | 123 | 0.095 | 32.9 |
| L9 exploratory PPO (no fall penalty, 300 × 128) | 3/420 (1/0/2) | 0.121 | 0.125 | 2.137 | 120 | 0.102 | 28.6 |

| pre-registered criterion (PPO-fp − distilled, 95 % CI) | L9 held-out (**verdict set**) | pass | `heldout_b` (replication) | pass |
|---|---|---|---|---|
| C1 CoT (transl.), upper < 0 | **−0.199 [−0.244, −0.154]** | yes | −0.202 [−0.249, −0.150] | yes |
| C2 falls, upper ≤ +2 pts | +0.7 [+0.0, +1.9] (3 vs 0 / 420) | yes | +1.0 [−1.0, +3.6] (5 vs 1 / 420) | **no** |
| C3 planar err, upper ≤ +0.010 m/s | **−0.024 [−0.033, −0.016]** | yes | −0.026 [−0.035, −0.018] | yes |
| **verdict** | **SUCCESS** | | not met (C2) | |

**Descriptive, L9 set:**
* Per-seed Δ CoT: −0.24, −0.16, −0.19. Per-seed Δ planar error: −0.017, −0.025, −0.029.
* Other deltas: yaw error −0.006 [−0.013, +0.002]; jitter −0.010 [−0.013, −0.007].
* CoT vs the teacher: −0.109 [−0.123, −0.093]. That is inside ±10 %, but the spiking gait is now
  **5 % below the teacher's CoT**.
* Vs L9's exploratory PPO (same set): CoT −0.093 [−0.118, −0.054], planar −0.016
  [−0.026, −0.009], falls +0.0 [−1.7, +1.4] pts.

**Reading.**
* The pre-registered PPO met all three criteria on the verdict set:
  * it cut CoT by 9 % (2.24 → 2.05);
  * it cut planar tracking error by 19 % (0.129 → 0.105 m/s), about half of the gap to the
    teacher (0.083);
  * falls were non-inferior within 2 pts.
* Caveats on that result:
  * **The fall penalty did not remove the PPO falls.** The count is unchanged vs L9's exploratory
    PPO (3/420), all at fwd 0.8–1.0, one per seed. On the fresh set, 5/420 falls put C2's upper
    bound at +3.6 pts, so the replication **fails** non-inferiority.
  * "PPO costs ~1 % falls at top speed" is a real, replicated effect. It is small, but not
    negligible for a legged robot.
  * Part of the CoT gain comes from walking **closer to the commanded speed**, not from using less
    power: positive joint power rises 119 → 123 W while the speed error falls. CoT = P / (m g v)
    rewards both.
  * The compute cost rises: 32.9 nJ/step, against 26.3 distilled and 28.6 for L9's PPO. Spike
    rates went up. It is still 3.9× below the int8 MLP (127.4 nJ).
* Video check (`figures/ppofp_fwd1.0.gif`, `ppofp_back0.5.gif`; held-out seed 9003, distilled
  vs PPO-fp side by side; strips checked): both upright at 0.28–0.31 m. PPO-fp keeps the trot, with
  all feet at 1.8–4.3 Hz and no crouch or shuffle (L4's failure mode is absent).

![ppo training](figures/fig_ppo_training.png)
![ppo fwd 1.0](figures/ppofp_fwd1.0.gif)

## 3. Follow-up 2 — device-aware fine-tuning for coarse memristive programming (pre-registered, new)

**Problem (L9 §5b).** Programming every synaptic layer of `t2c_sp` into 16- or 8-level memristors
(D-A device model, write-and-verify to the nearest level) made it fall in 63–81 % of held-out *(corrected 2026-12-03 from "65–81 %": L9 §5b has 63.0 % for L16 s2 d5 r1)*
episodes, while 64 levels was fine. D-A's navigator, by contrast, needs ≥ 32 levels for *learning*.
So the walker was the part of the stack that ruled out 16-level devices.

**Method** (`scripts/l9b_qat.py`, `scripts/l9b_qat_train.sh`, `scripts/l9b_collect_dev.py`).
* The forward pass during fine-tuning uses the weights **as the crossbar would hold them**:
  * per layer Wr = max|W|;
  * nearest of L levels;
  * \+ N(0, 2 %) programming error;
  * d2d 5 % on each device's conductance window.
* Noise and d2d are drawn fresh at every optimiser step (noise injection: the chip is unknown at
  training time).
* A straight-through estimator sends gradients to the float shadow weights. Decoder, biases and
  encoder fields are not programmed, the same as at deployment.
* Loss: L9's sequence BC loss plus the parent's firing penalties (λ 0.3, enc 0.3).
* Recipe per (L, seed):
  1. Q1: 4 epochs on L9's union plus the walker's own DAgger round;
  2. one **device-DAgger round**: 256 envs × 20 s, the Q1 student deployed through
     `dev:L s2 d5@100+k`, a chip never used in evaluation, with pushes; teacher labels;
  3. Q2: 4 more epochs including that round.

  About 20 min per run on the GPU.
* Evaluation chips: noise-free programming is deterministic, so it gets 1 instance. Noisy
  programming gets **5 chips (instances 0–4)**. The *same* chips program the fine-tuned and the
  un-fine-tuned walker, so the comparison is paired by seed × chip × episode.
* Pilot: one selection-set run (s0, L16, Q1 only), falls under L16 36/50 → 3/50. The recipe was
  frozen after it, unchanged.

**Held-out results** (`results/qat_heldout.md`; replication `results/qat_heldout_b.md`). Falls
are counted over 3 seeds × 140 episodes (× 5 chips for the noisy devices).

| policy | float | L64 | L32 | L32 s2 d5 | L16 | L16 s2 d5 | L8 |
|---|---|---|---|---|---|---|---|
| base `t2c_sp` (L9) | 0.0 % | 0.2 % | 6.2 % | 51.3 % | 69.0 % | 70.4 % | 80.5 % |
| **dq16** (fine-tuned at L16 s2 d5) | 8.6 % | 9.8 % | 9.5 % | 21.0 % | **7.4 %** | **16.4 %** | 30.2 % |
| **dq32** (fine-tuned at L32 s2 d5) | 1.7 % | 6.4 % | **2.9 %** | **14.4 %** | 8.1 % | 25.1 % | 51.2 % |
| task failures (fell or planar err > 0.35): base / dq16 / dq32 | 0 / 15.2 / 2.9 % | | 11.4 / 12.4 / 2.9 % | 68.2 / 25.1 / 21.3 % | 77.9 / 7.9 / 14.8 % | 83.4 / 20.6 / 53.0 % | 92.6 / 54.3 / 74.8 % |
| planar err (survived), m/s: base / dq16 / dq32 | 0.129 / 0.181 / 0.159 | | 0.154 / 0.157 / 0.136 | 0.332 / 0.191 / 0.211 | 0.285 / 0.144 / 0.214 | 0.362 / 0.195 / 0.344 | 0.425 / 0.355 / 0.419 |
| int8 energy nJ/step: base / dq16 / dq32 | 26.3 / 27.3 / 27.5 | | 30.5 / 28.5 / 27.8 | 42.0 / 31.7 / 32.1 | 49.7 / 29.0 / 32.7 | 56.4 / 31.7 / 38.9 | 82.6 / 44.5 / 65.2 |

**Pre-registered H1–H4** (fine-tuned − base under the same programming; a hypothesis holds iff the
95 % CI upper bound < 0 **and** the Holm-adjusted p < 0.05):

| H | arm @ device | Δ falls pts, L9 held-out (95 % CI) | Holm p | holds | replication `heldout_b` | Δ task failures (L9 set) |
|---|---|---|---|---|---|---|
| H1 | dq16 @ L16 | **−61.7 [−76.4, −42.1]** | < 1e-4 | **yes** | −60.2 [−82.1, −37.1] | −23.6 [−39.7, −13.7] |
| H2 | dq16 @ L16 s2 d5 | **−54.0 [−65.7, −42.8]** | < 1e-4 | **yes** | −53.8 [−65.1, −42.4] | −39.5 [−49.8, −28.9] |
| H3 | dq32 @ L32 | −3.3 [−10.0, +2.9] | 0.019 | **no** (CI crosses 0) | −1.7 [−7.9, +4.3] | −5.5 [−16.6, 0.0] |
| H4 | dq32 @ L32 s2 d5 | **−36.9 [−46.6, −27.0]** | < 1e-4 | **yes** | −37.6 [−47.4, −27.7] | −25.2 [−35.7, −15.1] |

* Per seed, summed over chips: H1 105→7, 68→11, 117→13; H2 385→77, 459→145, 634→122; H4 317→60,
  261→98, 499→144. Every seed improves under every noisy device.
* Per chip, under L16 s2 d5 (falls / 140): base 32–140 (median 108); **dq16 1–40 (median 23)**.
* H3 fails because there was little to fix: the base walker at noise-free L32 falls only 6 %.
  H3's permutation p alone is < 0.05, but the pre-registered rule also needs the bootstrap CI,
  which includes seed variability.

**"Survives" (descriptive, vs the FLOAT un-fine-tuned walker: falls ≤ +5 pts and planar error ≤ +0.03 m/s): no arm × device passes.**
* Closest: dq32 @ L32, +2.9 [+0.5, +6.2] pts falls and +0.009 m/s (the fall CI upper bound
  exceeds 5); and dq16 @ L16, +7.4 [+3.6, +12.1] pts but only +0.5 pts task failures and
  +0.021 m/s.
* Under the realistic noisy chips: +16.4 pts (dq16 @ L16 s2 d5) and +14.4 pts (dq32 @ L32 s2 d5).
* The residual falls are concentrated:
  * noise-free devices: at **fwd 1.0 / 0.8** (dq16 @ L16: 25 of 31 falls);
  * noisy chips: they also spread to yaw, lateral and switching episodes.

**Side effects (all held-out, descriptive):**
* The fine-tuned weights sit on the training grid. So:
  * dq16 in **float** falls 8.6 % (all at speed);
  * dq32 at L64 falls 6.4 %, more than at its own L32 (2.9 %).

  A device-tuned walker is tied to its level count. Deploy it only on the grid it was trained for.
* Energy stays low: 29–32 nJ/step under the target device, against 26.3 nJ for the float base.
  The base walker's spike rate *rises* under coarse programming (50–56 nJ at L16), because broken
  weights make it fire more.
* Video (`figures/qat_L16_fwd0.6.gif`, strip checked): same held-out episode (fwd 0.6, seed
  9000), both walkers through L16 chip 0.
  * Base: tips sideways and falls at 2.4 s.
  * dq16: walks upright at 0.30 m, all four feet stepping (2.2–4.3 Hz).
* `figures/qat_L16s2d5_back0.5.gif` (dq16 on noisy chip 0, backward 0.5, t = 6–8.4 s): upright
  (0.29–0.31 m), legs cycling. It under-tracks backward (planar error 0.27 m/s on this episode).

![qat](figures/fig_qat_falls.png)
![qat gif](figures/qat_L16_fwd0.6.gif)

**Reading.**
* Device-aware fine-tuning turns 16-level memristive programming from "destroys the walker"
  (69–70 % falls) into "mostly walks" (7–16 % falls).
* It halves-to-quarters the failures at 32 noisy levels too, and the effect replicates on the
  fresh set to within 2 pts.
* With one device-DAgger round it does **not** reach float-level robustness. So D31's hardware
  constraint can be relaxed from "≥ 64 levels" to "≥ 16 levels **if** device-aware fine-tuning
  is done for the target level count, at a residual cost of ~7–16 pts falls" (fwd 1.0 is the
  weak spot).
* The L32 s2 d5 rows show that the **2 % programming error, not only the level count**, is what
  breaks the un-fine-tuned walker: noise-free L32 gives 6 % falls, noisy L32 gives 51 %.

### 3b. A second device-DAgger round (`prereg_qat_r2.json`, sha256 `9ef9a97d…428f`; recipe chosen post hoc, test pre-registered)

dq16's remaining falls motivated one more round:
* collect with dq16 deployed on a fresh noisy chip (`dev:L16 s2 d5@200+k`);
* train 4 epochs on U + own + both device rounds;
* output dq16r2. About 6 min per seed.

| device (L9 held-out) | base | dq16 | **dq16r2** | dq16r2 task failures | dq16r2 planar err |
|---|---|---|---|---|---|
| float | 0.0 % | 8.6 % | 11.9 % | 12.6 % | 0.162 |
| L32 s2 d5 | 51.3 % | 21.0 % | 18.6 % | 22.6 % | 0.183 |
| L16 | 69.0 % | 7.4 % | **2.4 %** | 4.0 % | 0.165 |
| L16 s2 d5 | 70.4 % | 16.4 % | **9.8 %** | 18.3 % | 0.215 |
| L8 | 80.5 % | 30.2 % | 25.7 % | 51.2 % | 0.331 |

| H (dq16r2 − dq16) | L9 held-out | Holm p | holds | `heldout_b` |
|---|---|---|---|---|
| R1 falls @ L16 s2 d5 | −6.6 [−11.0, −2.4] pts | < 1e-4 | **yes** | −6.0 [−10.6, −1.5] (holds) |
| R2 falls @ L16 | −5.0 [−9.5, −0.7] pts | 0.002 | **yes** | −5.0 [−10.7, +0.0] (CI touches 0) |

**What the second round changed:**
* Falls dropped again.
* But the walker now **survives by tracking worse**:
  * task failures are unchanged (+2.1 [−0.4, +5.0] pts);
  * planar error is up +0.009 to +0.015 m/s.
* vs the float base walker, at noise-free L16: falls +2.4 [+0.5, +5.0] pts (≤ +5 holds) but
  planar error +0.037 [+0.025, +0.054] (> +0.03). So "survives" narrowly fails on tracking.
* On noisy 16-level chips it is still +9.8 pts falls.

**Reading.** Extra device-DAgger rounds help with diminishing returns. A fundamentally better fix
(e.g. a learned per-layer range Wr, or programming-noise-aware deployment such as
write-verify-retry on the worst devices) is future work.

## 4. Follow-up 3 — L-B gate with a different signal under the weak rear-left leg

**Background (L9 §5c).** ThreshAdapt raised falls under the weak rear-left leg (kp, kd and torque
× 0.6) by +24.5 pts. L9's efference-copy gate (left/right mirror asymmetry of the walker's own
joint targets) closed on ≤ 1.6 % of steps, so it changed nothing.

**Step 1: pre-registered screen of two other efference signals** (`prereg_gate.json`;
`scripts/l9b_gate.py`). Both are built from the walker's own action:
* fa, fore-aft asymmetry: [a_FR − a_RR, a_FL − a_RL];
* ld, leg deviation: each leg minus the mean leg, with left hips mirrored.

Gate mechanics are L9's, unchanged. The clean RMS and p95 come from the selection set.
* Screening seeds 150–152: both gates closed on **≤ 0.3 %** of steps under the weak leg, and the
  falls were identical to ThreshAdapt (42/90).
* So by the pre-registered rule, **neither signal was eligible and the fa/ld held-out test was
  not run as confirmatory**.
* Descriptively on held-out (run alongside step 2): tagfa 242/420 and tagld 241/420 falls,
  vs ta 242/420. The same null as L9's L/R signal.

**Why** (interpretation): the distilled walker does **not compensate** for the weak leg in its
commands. Its joint targets look the same, and the leg simply fails to track them. So any
efference-copy signal, i.e. a function of the commands only, sees nothing.

**Step 2: post-hoc signal, pre-registered held-out test** (`prereg_gate_pe.json`, frozen before
any held-out gate episode).
* Signal pe, a **reafference** signal: the leg deviation of (previous joint target − measured
  joint angle), i.e. the servo tracking error. It needs joint encoders, which the Go2 has.
* It was designed after step 1 failed and screened on the same screening seeds (closure 10–21 %
  under the weak leg, ≤ 0.8 % clean). So **the signal choice is post hoc**; the held-out test is not.

| test (L9 held-out set, 3 seeds × 140) | Δ falls (95 % CI) | rule | pass | replication `heldout_b` |
|---|---|---|---|---|
| G1 tagpe − ta, weak leg | **−19.8 [−28.6, −11.4] pts** | upper < 0 | **yes** | −17.4 [−24.5, −10.5] |
| G2 tagpe − Frozen, weak leg | +4.8 [+0.7, +8.6] pts | upper ≤ +5 | **no** | +6.9 [+3.3, +11.0] |
| G3 planar err tagpe − Frozen, no shift | +0.074 [+0.062, +0.087] m/s | reported | – | +0.072 |
| G3 planar err tagpe − ta, no shift | +0.000 [−0.001, +0.001] | reported | – | +0.000 |

**Verdict: "reduces harm" (G1), not "works" (G2 fails).**
* The servo-error gate closes on 20.5 % of weak-leg steps (0.3 % with no shift). It removes about
  80 % of ThreshAdapt's harm: falls go from 242/420 with ta to 159/420 with tagpe, vs 139/420
  Frozen. But it still falls more than doing nothing (Frozen).
* With no shift it costs exactly what ThreshAdapt costs (+0.074 m/s tracking), because the gate
  stays open there.

**Descriptive, other shifts** (L9 severities; Δ falls vs Frozen, L9 held-out set):

| shift | ta | tagpe |
|---|---|---|
| payload 7 kg | −6.0 [−13.3, +1.0] | −2.1 [−7.9, +3.8] |
| friction 0.35 | −1.2 [−11.4, +9.0] | −8.1 [−15.0, −1.0] |

The friction effect of tagpe does **not** replicate on `heldout_b` (−3.6 [−13.8, +6.4], where ta
is −6.9). Treat it as noise.

![gate](figures/fig_gate_falls.png)

**Reading.**
* Still no setting in which threshold homeostasis helps the walker.
* A reafference gate is the right *kind* of signal for an actuator fault, because the fault shows
  up in tracking, not in the commands. But gating only stops the harm partway.
* D31's "do not use threshold homeostasis on the walker" stands.

## 5. Caveats, deviations and errata

* **Held-out reuse.** L9's held-out set had been seen (L9's exploratory PPO and device runs) before
  these tests were designed. That is why every verdict is also reported on a fresh set
  (`heldout_b`). The replications agree, except PPO's C2 (falls), which fails there.
* **Post-hoc designs, pre-registered tests.** Two pieces were designed after seeing the
  pre-registered result before them:
  * the reafference gate signal (pe), after the fa/ld screen failed;
  * the second device-DAgger round, after dq16's held-out results.

  Both held-out tests were frozen before any held-out run of those policies. The *choice to run
  them* is still post hoc.
* **Code changed after a freeze.** `scripts/l9b_gate.py` was extended with the pe signal (and a
  precedence bug in its new line was fixed before any pe run) after `prereg_gate.json` was frozen.
  So its hash no longer matches `prereg_gate.json`. It matches `prereg_gate_pe.json`, and the fa/ld
  code path is unchanged. `scripts/l9b_eval_qat.sh` gained an `ARMS` variable (default unchanged).
  `scripts/l9b_analysis.py` and `scripts/l9b_figures.py` were written after the freezes; they
  implement the pre-registered rules as written.
* **H3 rule.** The pre-registered rule needs both the bootstrap CI and the Holm permutation p. H3
  has p = 0.019 but a CI crossing 0. It is reported as "not holding", as pre-registered.
* **Statistics.** 3 training seeds. Device comparisons treat each (seed, chip) as a bootstrap
  "seed" (L9 convention). Noise-free programming is deterministic, so it is 1 chip per seed.
  Planar-error comparisons use episodes where both sides survived. That is biased when one side
  falls much more, so the task-failure metric is also reported.
* **Determinism.** Re-running L9's base walker reproduces L9's float, device and L-B numbers
  episode for episode (falls identical in every L9 cell checked).
* **The fall penalty** was the only reward change. Its size (−5, about 2× the healthy-state value)
  was set a priori, not tuned. Because PPO falls were rare to begin with (0.7 %), a penalty
  cannot have much effect; the falls happen at the edge of the walker's speed range.
* **Device model.** D-A's model (uniform levels, write-and-verify, Gaussian programming error,
  d2d on the window), frozen devices only. Nonlinearity is irrelevant for frozen weights (L9).
  No drift and no read noise in the training-time model, so read noise (L9's r1 config) is untested here.
* **Energy** is E1-v2 (analytical), as in L9.
* **Machine shared** with another track (8 CPU workers). That slowed PPO, but results are
  deterministic per run.

## 6. Reproduce

```bash
cd thesis; export OMP_NUM_THREADS=1; PY=.venv/bin/python
# locks (refuse to overwrite)
$PY scripts/l9b_prereg.py ppo; $PY scripts/l9b_prereg.py gate; $PY scripts/l9b_prereg.py qat
$PY scripts/l9b_prereg.py gate_pe; $PY scripts/l9b_prereg.py qat_r2
# follow-up 1: PPO-fp (3 seeds), evaluation + analysis
for k in 0 1 2; do $PY scripts/l9b_ppo.py --init data/l9_final/t2c_sp_s$k.pt --seed $k --iters 1000 --envs 256 --lr 3e-5 \
   --bc0 1 --bc1 0 --fall-penalty 5 --ckpt-every 250 --out data/l9b_ppo/t2c_sp_s${k}_ppofp.pt & done; wait
bash scripts/l9b_eval_base.sh            # base walker (all devices) + teacher, both sets
bash scripts/l9b_eval_ppo.sh             # PPO-fp, both sets, + l9b_analysis.py ppo
# follow-up 2: device-aware fine-tuning
printf '%s\n' "16 0" "32 0" "16 1" "32 1" "16 2" "32 2" | xargs -P 2 -L 1 bash scripts/l9b_qat_train.sh
bash scripts/l9b_eval_qat.sh; $PY scripts/l9b_analysis.py qat heldout; $PY scripts/l9b_analysis.py qat heldout_b
for k in 0 1 2; do bash scripts/l9b_qat_r2.sh $k; done
ARMS=dq16r2 bash scripts/l9b_eval_qat.sh; $PY scripts/l9b_analysis.py qat_r2 heldout; $PY scripts/l9b_analysis.py qat_r2 heldout_b
# follow-up 3: gates
$PY scripts/l9b_gate.py calib data/l9_final/t2c_sp_s{0,1,2}.pt; $PY scripts/l9b_gate.py calib_pe data/l9_final/t2c_sp_s{0,1,2}.pt
$PY scripts/l9b_gate.py run --set screening --spec ... --variant "" --variant ta --variant tagfa --variant tagld --shift '{"weak_leg":"RL","weak_gain":0.6}' --shift '{}' --out .../results/gate/screen.json
$PY scripts/l9b_gate.py run --set heldout --spec ... --variant "" --variant ta --variant tag --variant tagfa --variant tagld --variant tagpe \
   --shift '{"weak_leg":"RL","weak_gain":0.6}' --shift '{}' --shift '{"payload_kg":7,"payload_x":0.1}' --shift '{"friction":0.35}' --out .../results/gate/gate_heldout.json
$PY scripts/l9b_analysis.py gate heldout   # (and heldout_b)
# figures / GIFs
$PY scripts/l9b_figures.py qat; $PY scripts/l9b_figures.py gate; $PY scripts/l9b_figures.py ppo
$PY scripts/l9_render.py --spec base_s0=data/l9_final/t2c_sp_s0.pt --spec dq16_s0=data/l9b_qat/t2c_sp_s0_dq16.pt --variant "dev:L16@0" --cmd 0.6,0,0 --seed 9000 --t0 0 --t1 124 --every 4 --w 200 --h 150 --out .../figures/qat_L16_fwd0.6.gif
```

## 7. Proposed D31 amendment and ROADMAP lines (not edited here)

**D31 amendment (PROPOSED), "Hardware constraint".** Replace "weights need ≥ 64 levels; 16-level
memristors are not usable" with:
* Weights need ≥ 64 levels for the walker as distilled.
* With **device-aware fine-tuning for the target level count** (L9b), 16-level devices give
  2.4–7.4 % held-out falls noise-free and 9.8–16.4 % with 2 % programming error and 5 % d2d,
  against 69–70 % untuned.
* Not float-equivalent. The tuned walker must be deployed on the grid it was tuned for.
* The 2 % programming error matters as much as the level count: untuned at L32, 6 % falls
  noise-free vs 51 % noisy.

**D31 addition (PROPOSED).** Optional upgrade: the pre-registered PPO fine-tune (decaying BC +
fall penalty) gives CoT −9 % and tracking −19 %, at +0.7 pts falls (fwd ≥ 0.8; not non-inferior on
the replication set) and +6.6 nJ/step.

**D31 "no homeostasis" (unchanged, strengthened).** Efference-copy gates cannot see an actuator
fault. A reafference gate cuts most of the harm but not all of it.

| ROADMAP row | content | status |
|---|---|---|
| L9b | Walker follow-ups: pre-registered PPO + fall penalty; device-aware fine-tuning for 16/32-level memristors; reafference L-B gate | **done** (`archive/L9b_walker_followups`): device-aware FT cuts falls under L16 69 → 7 % (noisy chips 70 → 16 %; 2nd round 2.4 / 9.8 %), not float-equivalent; PPO-fp CoT −9 %, tracking −19 %, falls +0.7 pts (replication fails falls NI); efference gates blind to a weak leg, reafference gate removes ~80 % of ThreshAdapt harm but stays worse than Frozen |
| next | learned per-layer range / write-verify-retry for the device walker; PPO with device programming in the loop (combine 1 + 2); on-chip (D-A) adaptation of the walker | proposed |

## 8. Files

* **New code (additive; no existing module or script modified):**
  * `src/nmc/locomotion/l9b_protocol.py` (fresh `heldout_b` set, task-failure threshold);
  * `scripts/`:
    * PPO: `l9b_ppo.py` (copy of `l9_ppo.py` + fall penalty / checkpoints);
    * device fine-tuning: `l9b_qat.py`, `l9b_qat_train.sh`, `l9b_qat_r2.sh`, `l9b_collect_dev.py`;
    * gate: `l9b_gate.py`;
    * evaluation: `l9b_walktest.py` (L9's walk test + `heldout_b`, ≤ 8 workers), `l9b_eval_base.sh`,
      `l9b_eval_qat.sh`, `l9b_eval_ppo.sh`;
    * analysis and output: `l9b_analysis.py`, `l9b_figures.py`, `l9b_prereg.py`;
  * `docs/debug-log/2026-11-28_l9-calib-import-side-effect.md`.
* **This folder:**
  * locks: `prereg_{ppo,gate,qat,gate_pe,qat_r2}.json` + `.sha256`;
  * `results/`: `ppo_*`, `qat_*`, `qat_r2_*`, `gate_*` (.md/.json); `heldout/` per-episode walk
    tests; `gate/` screening and held-out; `pilot/` selection-set runs;
  * `figures/`: `fig_qat_falls.png`, `fig_gate_falls.png`, `fig_ppo_training.png`, GIFs < 400 KB
    with `_strip.png`;
  * `logs/`: PPO, QAT, evaluation.
* **Data (gitignored):**
  * `data/l9b_ppo/`: PPO-fp final checkpoints, iterations 250/500/750, critics, training logs;
  * `data/l9b_qat/`: dq16 / dq32 / dq16r2, Q1 stages, device-DAgger rounds, pilot;
  * `data/l9b_gate/`: gate calibrations.

## Lead verification (2026-11-28, ~06:20)

* All 5 prereg files match their `.sha256`. Each confirmatory held-out result file is newer than its
  lock: ppo 04:19 → 04:43; qat 04:26 → 05:24/05:31; gate_pe 04:27:53 → 04:37; qat_r2 05:35 → 05:57.
* Recomputed from `results/heldout/*.json`:
  * Device falls: base L16 69.0 / L32 6.2 / noisy L16 70.4 / noisy L32 51.3 %; dq16 L16 7.4, noisy 16.4;
    dq32 L32 2.9, noisy 14.4; dq16r2 L16 2.4, noisy 9.8 %. These match.
  * PPO-fp falls 3/420 (fresh set 5/420 vs base 1/420). Planar error 0.129 → 0.105, power 119.3 → 123.0 W,
    E 26.3 → 32.9 nJ, all with the L9 `summary()` protocol (errors on episodes that did not fall, power on
    translational commands). These match.
  * Gate: G1 = (159 − 242)/420 = −19.8, G2 = (159 − 139)/420 = +4.8. These match.
* Video: the `qat_L16_fwd0.6.gif` frames were checked by eye. It was rendered from the final dq16 s0
  checkpoint (04:44), not from an intermediate one.
* Model checkpoints live in `data/l9b_*` (not committed, by the repo rule).
