# L9c — Memristive-device robustness of the spiking Go2 walker (write-verify, device-in-the-loop PPO, on-chip adaptation)

_2026-12-03 09:58 → 2026-12-03 (EET) · Track L9c · PC 2 (Linux, MuJoCo 3.17.0, RTX 5060 Ti) · shared machine (L-C and DA2 tracks ran in parallel) · nothing committed (the lead commits)_

Builds on `archive/L9_mujoco_spiking_walker` (walker `t2c_sp`, harness, protocol, statistics),
`archive/L9b_walker_followups` (device-aware fine-tuned walkers dq16 / dq32 / dq16r2, PPO-fp recipe) and
`archive/DA_device_plasticity` (device model). Planned on 28 Nov ("Next" in L9b), never run then (W1 crash).

![write-verify](figures/fig_wv_falls.png)

## TL;DR

* **Device-in-the-loop PPO is the headline (pre-registered, sha256 `55588012…`; verdict set `heldout_c`).**
  * Method: PPO starting from L9b's dq16, with a fresh simulated noisy 16-level chip programmed into the
    rollout at every iteration (dPPO16). Otherwise the L9b PPO-fp recipe, 1000 iterations, 3 seeds.
  * Falls on noisy 16-level chips (L16 s2 d5, 5 evaluation chips): 15.9 % → **3.0 %** (P1: Δ −12.9 pts
    [−18.0, −8.2], Holm p < 2e-4). Task failures 20.2 → 7.2 % (Δ −13.0 [−18.2, −7.9], P3 holds).
    Planar error is also lower (−0.030 [−0.039, −0.021] m/s).
  * The control is the same PPO without devices (cPPO16). It walks better in float (0.5 % falls) but
    falls off the device grid: **45.1 %** falls on the same chips. P2: dPPO − cPPO = −42.1 pts
    [−52.5, −31.9]. So the device in the loop is what makes it robust, not the extra training.
  * Per seed (falls / 700, dq16 → dPPO16): 80 → 14, 143 → 20, 111 → 29.
  * dPPO16 also generalises to other devices: noise-free L16 1.2 %, noisy L32 5.1 %, float 2.6 %.
    It stacks with write-verify (k3: 2.2 %).
  * Cost: **+10.1 nJ/step** (31.7 → 41.8; spike rates went up). That is still 3× below the int8 MLP
    (127.4 nJ).
  * Not float-equivalent yet: vs the float base walker, falls are within +5 pts (+2.2 [+0.9, +4.0] at
    k3), but planar error is +0.033–0.045 m/s (> +0.03). At noise-free L16 it misses "survives" by
    0.0003 m/s on the planar upper bound (+0.018 [+0.004, +0.0303]).

* **Write-verify-retry programming (pre-registered, sha256 `d07248c3…`; fresh verdict set `heldout_c`).**
  * Retries pay off where programming noise, not the level count, is what breaks the walker:
    * untuned walker at 32 noisy levels (L32 s2 d5): falls 51.9 % → **19.0 %** with k = 3 retries
      (Δ −32.9 pts [−42.0, −23.6]);
    * dq32 at L32 s2 d5: 14.1 % → **3.5 %** (Δ −10.7 [−18.0, −4.7]). That is TOST-equivalent (±5 pts) to
      noise-free L32 programming (+1.6 [−0.2, +3.4] 90 % CI).
  * Retries do much less at 16 levels:
    * dq16 at L16 s2 d5: 15.9 % → 11.4 % (Δ −4.5 [−8.9, −0.2]). This holds (W1), but it is a small effect
      and not equivalent to noise-free L16 (+3.0 pts, 90 % CI up to +6.5).
    * Untuned walker at L16 s2 d5: 70.0 → 66.0 % (W4 **does not hold**, CI crosses 0). The 16-level grid
      itself breaks it (noise-free L16 also gives 66.4 %).
  * Cost: one-time programming only. 1.11 attempts per device at L16 and 1.67 at L32 (k = 3).
    Energy per step falls slightly (−1 to −8 nJ/step): broken weights make the network fire more, and write-verify fixes some of them.
  * No arm meets the pre-registered "survives vs float" criterion. Closest: dq32 @ L32 s2 d5 k3, with falls
    +3.5 pts [+1.7, +5.7] and planar error +0.024 [+0.016, +0.031] m/s; both upper bounds sit just above
    the margins (+5 pts, +0.03 m/s).
* **On-chip adaptation (EXPLORATORY, not pre-registered).**
  * Method: dq16 on each of its 15 evaluation chips (3 seeds × 5), adapted in situ with one DAgger round
    collected on that chip. The BC gradient is written to the devices as D-A pulses (stochastic rounding,
    2 % write noise); the digital periphery is frozen.
  * Falls 15.9 → 11.3 % (Δ −4.6 pts [−10.8, +1.3], n.s.). The same as write-verify k3, at more energy
    (+2.1 nJ/step) and with a worse CoT (+0.09).
  * It uses only 0.08 write pulses per device. Coarse 16-level steps leave little room for in-situ
    gradient learning, the same conclusion D-A reached for the navigator.
* **Bug found in the inherited PPO code (L9 / L9b / L9c):** rare GPU-vs-NumPy replay divergence of the
  spiking actor gave PPO ratios up to 1e10 in about 10 % of L9b PPO-fp iterations. Fixed additively
  (`--pg-mask-diverged`) and used for the L9c runs. Details in §6 (caveats) and the debug log
  `docs/debug-log/2026-12-03_l9-ppo-replay-divergence.md`.

## 0. Progress log (EET)

| time | event |
|---|---|
| 09:58 | started; read weekend prompt §4/§7/§8, L9 + L9b READMEs, l9_variants / eprop_device / l9b_qat / l9b_walktest / l9b_analysis / l9b_prereg / l9c_ppo / l9c_protocol. |
| 10:05 | pilot field `"ratio": 20.5` vs `ratio_first 1.0` investigated: `ratio_first` is 1 by construction (logp_old from the torch replay); a 4-iteration diagnostic (scratch) reproduced the pilot exactly and showed 1 env of 256 whose torch replay diverges from the NumPy rollout (spike flip) → huge ratios. Same in L9b PPO-fp logs (up to 9e10). Additive fix `--pg-mask-diverged`; default-off verified bit-identical (state dicts equal). Debug-log written. |
| 10:10 | `scripts/l9c_device.py` (write-verify), selftest: k0 bit-identical to `dev:` for 3 configs × 2 chips; K = 1 a prefix of K = 3. `scripts/l9c_walktest.py` (≤ 6 workers, maxtasksperchild=1). Smoke test on pilot_c (base s0, L32 s2 d5 chip 0): 11/30 → 0/30 falls (disclosed in the lock). |
| 10:15 | **`prereg_l9c_wv.json` (`d07248c3…`) and `prereg_l9c_ppo.json` (`55588012…`) frozen** before any heldout_c episode and before any dPPO/cPPO checkpoint. dPPO16 × 3 seeds launched (GPU + 3 CPU). WV heldout_c evaluation launched (3 workers; 396 jobs). |
| 10:46 | WV evaluation done. cPPO × 3 launched; at the first RSS check 6 PPO processes × 2.3 GB = 14 GB > the 10 GB budget → **cPPO killed by PID after ~1 min**, outputs removed, relaunched later (logs in `logs/ppo/aborted/`). |
| 10:47–10:49 | WV analysis + figure; WV GIF rendered and checked; on-chip pilot (s0 chip 0) to test the code path. |
| 12:01 | dPPO16 × 3 finished (1000 iterations each, ~6340 s). |
| ~12:0x–14:42 | session cut off by an API usage limit (no processes of mine ran in that window except the finished dPPO). |
| 14:42 | resumed; cPPO16 × 3 relaunched (3 × 2.3 GB). Exploratory on-chip chain (15 chips, one process at a time) 14:43–14:59; heldout_c evaluation 15:00. |
| 15:02 | **Integrity check:** `src/nmc/controllers/eprop_device.py` had been changed at 14:43 by the parallel DA2 track (additive accumulate-then-write option; the default path is unchanged by the diff). The lock's code hash therefore no longer matches. Re-ran 2 WV jobs with the new file: identical episode by episode to the 10:2x results. |
| 14:43 | resumed tasks above; 15:05–15:20 failure GIFs rendered and diagnosed (per-leg contacts / roll / pitch logs) at the lead's request. |
| 15:59 | cPPO16 × 3 finished. 16:01–16:10 PPO heldout_c evaluation (6 workers; 153 jobs). |
| 16:11 | **Analysis bug caught:** paired Δ task failure used `l9_stats.paired`'s default both-survived filter (also in L9b's analysis). Fixed in `l9c_analysis.py`, all analyses re-run; L9b erratum quantified (debug-log `2026-12-03_l9b-taskfail-both-survived.md`; no L9b verdict changes). |
| 16:15– | PPO figures, dPPO GIFs (success + failure) rendered and checked; README. |

## 1. Question

L9 showed that the distilled spiking walker `t2c_sp` falls in 65–81 % of episodes when its weights are
programmed into 8–17-level memristors. L9b's device-aware fine-tuning (dq16 / dq32) cut this to 7–16 %
and showed that the 2 % programming error matters as much as the level count. L9c asks three questions:
1. Does **write-verify programming with k retries** remove the programming-noise part of the damage, and
   how far does that get each walker?
2. Does **PPO with device programming in the loop** (a fresh noisy chip every iteration) make dq16 more
   robust on noisy 16-level chips than dq16 itself, and than the same PPO without devices?
3. (Exploratory) Can a programmed chip **adapt on chip** (D-A style device writes) to its own errors?

## 2. Design (common)

* **Verdict set `heldout_c`** (`src/nmc/locomotion/l9c_protocol.py`, written 28 Nov). It is fresh: 140
  episodes with L9's structure (10 canonical commands × reset seeds 17000–17009, 6 novel commands ×
  17100–17104, 10 command-switching episodes × 17150–17159), and it was never run before the locks.
  L9/L9b's held-out sets were not used, because they had been seen.
* **Device model.** L9/L9b/D-A (`eprop_device.DeviceArray` via `l9_variants.device`): per layer
  Wr = max|W|; nearest of L uniform levels; N(0, 2 %) programming error; d2d 5 % window clip. Applied to
  every synaptic layer; the decoder, biases and encoder are not programmed. Chips 0–4 are the
  evaluation instances (same seeds as L9b). Every policy and every k is run on the *same* chips, so all
  comparisons are paired by seed × chip × episode.
* **Write-verify** (`scripts/l9c_device.py`; token `devwv:<spec> k<K>@<chip>`):
  * Read each device back; accept it iff |g − g*| ≤ ½ level step.
  * Re-program failing devices from scratch, up to K times, keeping the last attempt.
  * Retry draws come from a dedicated stream per (chip, layer, retry). So K = 1 is a prefix of K = 3,
    and K = 0 is bit-identical to `dev:` (selftest).
  * The tolerance was fixed a priori.
* **Statistics** (`scripts/l9_stats.py`, unchanged; `scripts/l9c_analysis.py`):
  * Units are seed × chip × episode; each (seed, chip) is a bootstrap "seed" (L9b convention).
  * Hierarchical bootstrap, 10,000 replicates, 95 % CI; TOST uses the 90 % CI.
  * Holm correction over the sign-flip permutation p of each pre-declared family.
  * Planar error and CoT are compared on episodes where both sides survived. That is biased when fall
    rates differ, so **task failure** (fell, or planar error > 0.35 m/s) is always reported as well.
  * Energy is E1-v2 int8 nJ/step from closed-loop spike rates.
* 3 training seeds everywhere; no single-seed claims.

| lock | file | sha256 | frozen (EET) | first heldout_c result |
|---|---|---|---|---|
| write-verify | `prereg_l9c_wv.json` | `d07248c31575f23bd4ace107170dc4d3f7a84f7abd39bc9db9d50f37a7f1e7f7` | 10:15:16 | 10:21:59 |
| device-in-the-loop PPO | `prereg_l9c_ppo.json` | `555880120e05685192f6c99d281880491a62d3e178ddac69794af9d8723e28e6` | 10:15:16 | 16:10:16 |

## 3. Experiment 1 — write-verify programming (pre-registered)

Falls on heldout_c. Noisy devices: 3 seeds × 5 chips × 140 = 2100 episodes per cell. Noise-free and
float: 420 episodes. Full table: `results/wv_heldout_c.md`.

| policy | float | L32 | L32 s2 d5 k0 | k1 | **k3** | L16 | L16 s2 d5 k0 | k1 | **k3** |
|---|---|---|---|---|---|---|---|---|---|
| base `t2c_sp` (L9) | 0.0 % | 6.9 % | 51.9 % | 43.0 % | **19.0 %** | 66.4 % | 70.0 % | 68.5 % | **66.0 %** |
| dq16 (L9b) | 7.1 % | 10.0 % | 20.8 % | 13.7 % | **10.5 %** | 8.3 % | 15.9 % | 11.4 % | **11.4 %** |
| dq32 (L9b) | 1.2 % | 1.9 % | 14.1 % | 5.2 % | **3.5 %** | 7.4 % | 25.6 % | 21.4 % | **18.5 %** |
| dq16r2 (L9b, descriptive) | 16.0 % | 10.5 % | 19.6 % | 16.0 % | 12.7 % | 3.8 % | 9.7 % | 6.9 % | 5.6 % |

On the fresh set, the base-walker rows reproduce L9b's numbers (float 0 %, L32 6.9 vs 6.2 %, noisy L32 51.9
vs 51.3 %, L16 66.4 vs 69.0 %, noisy L16 70.0 vs 70.4 %).

**Pre-registered W1–W4** (k3 − k0, same chips; a hypothesis holds iff the 95 % CI upper bound < 0 AND the
Holm p < 0.05):

| H | policy @ device | falls k0 → k3 | Δ falls pts (95 % CI) | Holm p | holds | Δ task failure | Δ planar err | Δ nJ/step |
|---|---|---|---|---|---|---|---|---|
| W1 | dq16 @ L16 s2 d5 | 15.9 → 11.4 % | −4.5 [−8.9, −0.2] | < 2e-4 | **yes** | −6.7 [−10.8, −2.6] | −0.016 [−0.021, −0.010] | −1.0 [−1.4, −0.6] |
| W2 | dq32 @ L32 s2 d5 | 14.1 → 3.5 % | −10.7 [−18.0, −4.7] | < 2e-4 | **yes** | −17.2 [−24.7, −10.3] | −0.062 [−0.083, −0.045] | −3.4 [−3.9, −3.0] |
| W3 | base @ L32 s2 d5 | 51.9 → 19.0 % | −32.9 [−42.0, −23.6] | < 2e-4 | **yes** | −43.3 [−49.5, −37.1] | −0.131 [−0.160, −0.102] | −8.2 [−9.2, −7.3] |
| W4 | base @ L16 s2 d5 | 70.0 → 66.0 % | −4.0 [−11.6, +2.9] | 0.00035 | **no** (CI crosses 0) | −2.3 [−7.6, +2.6] | −0.019 [−0.033, −0.008] | −1.2 [−1.9, −0.5] |

Notes on the table:
* "< 2e-4": none of the 20,000 sign flips was as extreme; the value shown is the resolution × the Holm factor.
* W4 is like L9b's H3: the permutation p is small, but the pre-registered rule also needs the bootstrap CI,
  which includes seed and chip variability.
* Per seed (k0 → k3, summed over 5 chips):
  * W1: 80→67, 143→100, 111→72;
  * W2: 60→29, 83→21, 154→23;
  * W3: 326→71, 261→94, 502→233.
* Every seed improves in W1–W3.

**Pre-registered secondary criteria.**
* E: noisy k3 vs noise-free at the walker's own grid, TOST ±5 pts on falls.
  * dq32 (L32): +1.6 [−0.5, +3.8], 90 % CI [−0.2, +3.4] → **equivalent**.
  * dq16 (L16): +3.0 [−0.9, +7.1], 90 % CI up to +6.5 → **not equivalent**.
  * base (L32): +12.0 [+7.3, +17.7] → **not equivalent**.
* S ("survives" vs the float base walker: falls upper ≤ +5 pts AND planar upper ≤ +0.03 m/s): **no k3 arm
  passes.**
  * dq32 @ L32 s2 d5 k3: +3.5 [+1.7, **+5.7**] pts, +0.024 [+0.016, **+0.031**] m/s; it misses both
    margins by under 1 pt / 0.001 m/s.
  * dq16 @ L16 s2 d5 k3: +11.4 [+7.6, +15.6] pts.
  * Descriptive: dq32 at noise-free L32 does pass (+1.9 [0.0, +4.5], +0.010 [−0.002, +0.022]).

**Programming overhead** (one time; fraction of devices failing verify after pass 0/1/2/3):

| device | after pass 0 | 1 | 2 | 3 | attempts per device (k3) |
|---|---|---|---|---|---|
| L16 s2 d5 | 9.6 % | 0.89 % | 0.09 % | 0.01 % | 1.11 |
| L32 s2 d5 | 42.0 % | 17.7 % | 7.5 % | 3.1 % | 1.67 |

(The ½-step tolerance is 1.67 σ at L16 and 0.81 σ at L32.)

**Reading.**
* Write-verify is a cheap and effective fix for **programming noise** at 32 levels:
  * it brings the device-tuned dq32 to within ±5 pts of noise-free programming;
  * it removes ~60 % of the untuned walker's falls.
* At 16 levels the residual damage is the **grid itself**:
  * the untuned walker falls as often noise-free (66 %) as noisy;
  * dq16's remaining falls at k3 (11.4 %) sit near its noise-free 8.3 %.
  
  Retries cannot fix that.
* For dq16, k1 ≈ k3: after one retry only 0.9 % of devices still fail verify.
* The residual gap to noise-free programming (base @ L32: 19 % vs 6.9 %) comes from the accepted
  devices' errors, which are uniform within ±½ step. Tightening the tolerance would trade attempts for
  accuracy (not tested).
* Video check (`figures/wv_base_L32s2d5_chip3_fwd0.6.gif` and `_strip.png`; base s0, chip 3, heldout_c
  fwd 0.6 seed 17000, k0 left, k3 right). Frames read by eye:
  * k0 tips sideways and is down at 2.4 s (trunk 0.25 m, tilted);
  * k3 stays upright at 0.29–0.31 m, the leg configuration changes from frame to frame, and it trots
    forward (episode: no fall, planar err 0.137, all four feet 2.5–3.5 Hz).

![wv gif](figures/wv_base_L32s2d5_chip3_fwd0.6.gif)

## 4. Experiment 2 — device-in-the-loop PPO (pre-registered)

**Arms** (`scripts/l9c_ppo.py`; 3 seeds each; init dq16_s{k}; final iterate evaluated, no checkpoint selection):
* **dPPO16:** L9b PPO-fp recipe (lr 3e-5, BC 1 → 0, asymmetric critic, fall penalty 5, 1000 × 256 × 48 =
  12.3 M samples). In addition, at every iteration a fresh chip is drawn (L16, 2 % programming error,
  5 % d2d; rng [31337, seed, it], never an evaluation chip). The rollout runs through the programmed
  weights. The update holds the chip's error pattern fixed (W + δ), so the PPO ratio starts at exactly 1
  and the gradient reaches the float weights (straight-through).
* **cPPO16:** identical, without devices.
* Both use the replay-divergence fix `--pg-mask-diverged 1e-3`. It masked 0.05–0.07 % of samples; the
  maximum mean ratio over a whole run was 5.7, against up to 9e10 in L9b.

**Training** (`figures/fig_ppo_training.png`):
* dPPO16: training falls per iteration fell 3.6 → 1.0 (first vs last 100 iterations); reward 0.77 → 0.90.
* cPPO16: falls 1.8 → 0.4; reward 0.96 → 1.07; tracking 0.21 → 0.18 m/s.

![ppo training](figures/fig_ppo_training.png)

**heldout_c** (`results/ppo_heldout_c.md`). Falls / task failures; noisy chips 2100 episodes, others 420:

| policy | float | L16 | L16 s2 d5 | L16 s2 d5 k3 | L32 s2 d5 | planar err @ L16 s2 d5 | CoT @ L16 s2 d5 | nJ/step @ L16 s2 d5 |
|---|---|---|---|---|---|---|---|---|
| dq16 (L9b, start) | 7.1 / 13.3 % | 8.3 / 9.3 % | 15.9 / 20.2 % | 11.4 / 13.5 % | 20.8 / 25.0 % | 0.197 | 2.11 | 31.7 |
| cPPO16 (control) | **0.5** / 0.5 % | 26.7 / 49.5 % | 45.1 / 68.1 % | 31.9 / 57.8 % | 23.5 / 32.4 % | 0.361 | 2.08 | 59.3 |
| **dPPO16** | 2.6 / 8.1 % | **1.2** / 1.2 % | **3.0** / 7.2 % | **2.2** / 3.8 % | **5.1** / 12.3 % | 0.174 | 1.98 | 41.8 |

| H | comparison (L16 s2 d5, chips 0–4) | Δ falls pts (95 % CI) | Holm p | holds | Δ task failure | Δ planar err | Δ CoT | Δ nJ/step |
|---|---|---|---|---|---|---|---|---|
| P1 | dPPO16 − dq16 | **−12.9 [−18.0, −8.2]** | < 2e-4 | **yes** | −13.0 [−18.2, −7.9] | −0.030 [−0.039, −0.021] | −0.120 [−0.208, −0.026] | +10.1 [+9.7, +10.5] |
| P2 | dPPO16 − cPPO16 | **−42.1 [−52.5, −31.9]** | < 2e-4 | **yes** | −60.9 [−68.6, −52.8] | −0.182 [−0.216, −0.150] | −0.121 [−0.245, +0.007] | −17.5 [−18.5, −16.5] |
| P3 (secondary) | dPPO16 − dq16, task failure | −13.0 [−18.2, −7.9] | – | **yes** | | | | |

**Descriptive.**
* dPPO16 − dq16 on other devices:
  * float −4.5 [−9.3, −0.7] pts;
  * noise-free L16 −7.1 [−14.3, −0.7];
  * L16 s2 d5 k3 −9.1 [−13.4, −5.1];
  * L32 s2 d5 −15.7 [−21.8, −10.2].
* "Survives" vs the float base walker: no arm passes.
  * dPPO16 @ L16: +1.2 [0.0, +4.3] pts and +0.018 [+0.004, **+0.0303**] m/s (misses the planar margin by
    0.0003);
  * dPPO16 @ L16 s2 d5 k3: +2.2 [+0.9, +4.0] pts but +0.033 [+0.024, +0.042] m/s.
* Where dPPO16 still falls (L16 s2 d5, 63 falls in total): fwd 1.0 15, arc 0.6 14, yaw R 12, fwd 0.8 6.
  dq16's falls were spread over every command (fwd 1.0 73, yaw L 51, fwd 0.8 38, …).

![ppo falls](figures/fig_ppo_falls.png)

**Reading.**
* Putting the noisy chip into the PPO rollouts removes about 80 % of dq16's falls on unseen noisy chips,
  and it improves tracking at the same time.
* The no-device control shows why. PPO drifts the weights off the 16-level grid that dq16 was tuned for:
  float performance gets *better* (0.5 % falls, planar 0.110), but on chips it collapses (45 %).
  * This is L9b's "tied to its grid" finding, sharpened: **any further float training of a device-tuned
    walker must keep the device in the loop.**
* The price is spike activity: +10 nJ/step (+32 %).
* Videos, each checked frame by frame (strips in `figures/*_strip.png`):
  * `dppo_vs_dq16_L16s2d5_chip4_fwd0.6.gif` (s0, chip 4, fwd 0.6, seed 17001):
    * dq16 (left) under-tracks, pitches nose-down and rolls to its right, ending on the front-right foot
      alone, and is down at 1.6 s;
    * dPPO16 (right) stays at 0.29–0.31 m and trots.
  * `dppo_L16s2d5_chip4_fwd0.6_walk.gif` (same episode, t = 6–9 s): dPPO16 upright at 0.29–0.31 m, all
    four feet stepping at 2.6–2.9 Hz, tracking 0.108 m/s.

![dppo](figures/dppo_vs_dq16_L16s2d5_chip4_fwd0.6.gif)

## 4b. Failure videos — what goes wrong (frames + per-leg contact / roll / pitch logs)

The logs were taken every 0.1 s with `scripts/l9c_render.py`'s episode replayed through a probe:
roll > 0 = left side up, pitch > 0 = nose down; contacts in the order FL, FR, RL, RR.

| GIF | policy / chip / episode | what the frames and logs show |
|---|---|---|
| `wv_base_L32s2d5_chip3_fwd0.6.gif` (k0 left, k3 right) | base s0, L32 s2 d5 chip 3, fwd 0.6, seed 17000 | **k0:** for 1.2–1.7 s it barely moves; roll and pitch creep to +5 to +7° while the RL foot is mostly unloaded. From 1.8 s it pitches nose-down (11 → 36°) and rolls to its right (12 → 49°). The front-right foot is the last contact, with the FR calf extending (−1.5 → −1.25 rad). Down at 2.4 s. **k3** trots upright on the same chip and episode (no fall, 0.30 m). |
| `fail_dq16_L16s2d5_chip3_fwd1.0.gif` (k0 left, k3 right) | dq16 s1, L16 s2 d5 chip 3, fwd 1.0, seed 17000 | **k0:** rolls left from 1.0 s (−8°). The rear feet repeatedly lose contact (only FL down at 1.1, 1.4 and 1.6 s), it pitches nose-down to 30° and goes over the front-left leg at 2.1 s. **k3** is still upright at that point (0.30 m)… |
| `fail_dq16_L16s2d5k3_chip3_fwd1.0_fall.gif` | same, k3, t = 4–5.5 s | …but at 4.6 s k3 develops the **same mode**: left roll −4 → −39°, pitch +5 → +38°, front-left foot the only contact from 5.0 s, RL calf over-flexed (−2.0 to −2.1 rad). Down at 5.5 s. Write-verify delays this fall but does not prevent it. |
| `fail_dppo_L16s2d5_chip2_fwd1.0.gif` | dPPO16 s0, L16 s2 d5 chip 2, fwd 1.0, seed 17001 | A different mode, at top speed: an almost pure **sideways roll to the left** (−10 → −63°) with small pitch. The left legs carry the robot (FL + RL in contact); the FL calf is over-flexed (−2.0 to −2.2 rad), so the left side sags until it tips over at 2.1 s. No nose-dive. (dq16 does not fall on this episode.) |

**Common pattern of device-induced falls** (base, dq16, k0 and k3):
* the walker first under-tracks (barely moves forward);
* then it pitches nose-down while rolling to one side;
* the hind feet unload, and it ends on a single front foot (whose calf over-extends or over-flexes);
* then it tips over that leg within ~0.5–1 s.

The side differs per chip and seed (FR for base chip 3 / dq16 chip 4, FL for dq16 s1 chip 3). That
fits weight errors that are specific to each chip, not a systematic leg bias. dPPO16's rare falls are at
fwd 1.0 and arcs and are lateral rolls instead.



## 5. Experiment 3 — on-chip adaptation (EXPLORATORY; not pre-registered)

**Method** (`scripts/l9c_onchip.py`, `scripts/l9c_onchip_all.sh`).
* For dq16 s{k} on chip c (L16 s2 d5, c = 0–4, the evaluation chips):
  * program the chip exactly as `dev:` (parity asserted);
  * collect one DAgger round on that chip: 128 envs × 20 s, pushes as L9, teacher labels, seeds
    10400000 + 10k + c;
  * minimise L9's sequence BC loss for 4 epochs, with the gradient taken w.r.t. the conductances the
    chip holds;
  * an off-chip Adam (lr 2e-4, the QAT value, fixed a priori) turns the gradient into a desired dW;
  * dW is **written as device pulses** (D-A `DeviceArray.update`: one level step per pulse, stochastic
    rounding, 2 % write noise per pulse).
* Only the 4 crossbars learn; encoder, biases and decoder are frozen.
* The adapted conductances are evaluated directly (no re-programming).

| policy @ L16 s2 d5 (15 chips) | falls | task failures | planar err | CoT | nJ/step |
|---|---|---|---|---|---|
| dq16 programmed (k0) | 15.9 % | 20.2 % | 0.197 | 2.11 | 31.7 |
| dq16 write-verify k3 | 11.4 % | 13.5 % | 0.179 | 2.12 | 30.7 |
| dq16 + on-chip adaptation | 11.3 % | 14.7 % | 0.183 | 2.19 | 33.8 |

Paired comparisons:
* on-chip − k0: falls −4.6 pts [−10.8, +1.3]; task failure −5.5 [−11.9, +0.6]; planar −0.013 [−0.025, −0.002]; CoT +0.094 [+0.005,
  +0.189]; +2.1 nJ.
* on-chip − k3: falls −0.1 [−5.6, +5.4].

On-chip BC validation MSE fell 0.0437 → 0.0412 (0 to −12 % per chip), with 0.08 write pulses per device.

**Reading (exploratory).**
* In-situ learning through 16-level devices moves very few devices: one pulse is 13 % of the weight range.
* It buys about as much as write-verify, which is far cheaper and needs no teacher or data on the robot.
* This agrees with D-A: ≥ 32 levels are needed before on-chip gradient learning pays.
* Not pursued further; it was not pre-registered, so no claim is made.

## 6. Caveats, deviations, errata

* **Locks.** Both locks were frozen before any heldout_c run. The 28 Nov pilots (3 PPO iterations) and
  my 4-iteration diagnostics only exercised code. The pilot_c smoke test of write-verify (11/30 → 0/30)
  was seen before the WV lock and is disclosed in it; nothing was tuned after it.
* **Code hash drift (not mine).** The parallel DA2 track extended `src/nmc/controllers/eprop_device.py`
  additively at 14:43 (accumulate-then-write tokens). Both locks hash the 10:15 version.
  * The default path is unchanged: confirmed by the diff, and by re-running 2 WV jobs that reproduced the
    10:2x results episode for episode.
  * The PPO evaluation and the on-chip runs used the new file.
* **cPPO aborted once** (RSS budget; §0). The relaunch used identical arguments, and nothing from the
  aborted 1-minute runs was kept.
* **Task-failure pairing bug (fixed before archiving).** `l9_stats.paired` restricts every metric except
  falls to episodes both arms survived. For task failure (which includes falls) that is wrong. All L9c Δ
  task failure values use `both_survive=False`. The same bug is in L9b's analysis: its Δ task failure
  columns understate the effect (e.g. H1 −23.6 → corrected −70.0 pts). No L9b verdict changes. Debug-log
  `docs/debug-log/2026-12-03_l9b-taskfail-both-survived.md`; an erratum for the L9b README is proposed there.
* **PPO replay divergence (L9/L9b/L9c).**
  * The PPO update replays the rollout through the torch (GPU) copy of the spiking actor, while the
    actions came from the NumPy (CPU) copy. A float-rounding difference occasionally flips one spike;
    with carried state, that env's replayed mean action then differs for the rest of the 48-step rollout.
    This affects ~1 env in 256, in ~35 % of iterations.
  * Those samples get PPO ratios up to 1e10. The clipped objective does not bound them when the
    advantage is negative, so such a minibatch's (norm-clipped) step follows one off-policy sample.
  * `ratio_first = 1.0` in the pilot logs is 1 by construction and so is no check. The pilot's
    `"ratio": 20.5` was this effect, not a device-path bug: the device path matched the rollout to 1e-9.
  * L9b's PPO-fp logs show it in ~10 % of iterations. Their held-out results are measurements of the
    trained policies and remain valid, but their training was noisier than intended.
  * L9c's runs mask such samples from the policy-gradient term (`--pg-mask-diverged 1e-3`, default off;
    bit-identical when off).
* **Planar error / CoT on both-survived episodes** are biased toward the arm that falls more. Task failure
  is the unbiased companion.
* **Device model** as L9b: no drift, no read noise, uniform levels, exact verify read. Write-verify with a
  noisy read, or tighter tolerances, is untested.
* **PPO evaluation** uses the final iterate (pre-registered; no checkpoint selection). The 250/500/750
  checkpoints are kept in `data/l9c_ppo/` and were not evaluated.
* **Energy** is E1-v2 (analytical), as in L9/L9b. Write-verify's programming energy is a one-time cost
  and is not included in nJ/step.
* **On-chip adaptation (§5)** is exploratory, and its comparison chips are the evaluation chips by
  design (adaptation is per chip).

## 7. Reproduce

```bash
cd thesis; export OMP_NUM_THREADS=1; PY=.venv/bin/python
$PY scripts/l9c_device.py                       # write-verify selftest (k0 == dev:, prefix property)
$PY scripts/l9c_prereg.py wv; $PY scripts/l9c_prereg.py ppo     # locks (refuse to overwrite)
# experiment 1
bash scripts/l9c_eval_wv.sh                     # 4 policies x 3 seeds x 33 variants on heldout_c (W=3 workers)
$PY scripts/l9c_analysis.py wv; $PY scripts/l9c_figures.py wv
# experiment 2 (3 seeds each; GPU; ~1.8 h per run with 3 in parallel)
for k in 0 1 2; do $PY scripts/l9c_ppo.py --init data/l9b_qat/t2c_sp_s${k}_dq16.pt --out data/l9c_ppo/t2c_sp_s${k}_dppo16.pt --seed $k \
  --iters 1000 --envs 256 --lr 3e-5 --bc0 1 --bc1 0 --fall-penalty 5 --ckpt-every 250 --pg-mask-diverged 1e-3 \
  --dev-levels 16 --dev-c2c 0.02 --dev-d2d 0.05 & done; wait          # cPPO16: same with --dev-levels 0, out *_cppo16.pt
bash scripts/l9c_eval_ppo.sh; $PY scripts/l9c_analysis.py ppo; $PY scripts/l9c_figures.py ppo
# experiment 3 (exploratory)
bash scripts/l9c_onchip_all.sh; bash scripts/l9c_eval_onchip.sh; $PY scripts/l9c_analysis.py onchip
# GIFs
$PY scripts/l9c_render.py --spec 'base_k0=data/l9_final/t2c_sp_s0.pt|devwv:L32 s2 d5 k0@3' \
  --spec 'base_k3=data/l9_final/t2c_sp_s0.pt|devwv:L32 s2 d5 k3@3' --cmd 0.6,0,0 --seed 17000 --t0 0 --t1 200 --every 4 \
  --w 200 --h 150 --out archive/L9c_device_walker/figures/wv_base_L32s2d5_chip3_fwd0.6.gif
$PY scripts/l9c_render.py --spec 'dq16=data/l9b_qat/t2c_sp_s0_dq16.pt|dev:L16 s2 d5@4' --spec 'dPPO16=data/l9c_ppo/t2c_sp_s0_dppo16.pt|dev:L16 s2 d5@4' \
  --cmd 0.6,0,0 --seed 17001 --t0 0 --t1 100 --every 3 --w 200 --h 150 --out archive/L9c_device_walker/figures/dppo_vs_dq16_L16s2d5_chip4_fwd0.6.gif
# failure GIFs: see §4b (same tool; dq16 s1 chip 3 fwd 1.0 seed 17000 k0 vs k3, t 0-108 every 4; k3 t 200-276 every 2;
#   dPPO16 s0 chip 2 fwd 1.0 seed 17001 t 40-108 every 2)
```

## 8. Files

* **New code (additive; no existing module or script modified):**
  * `scripts/`:
    * `l9c_device.py` (write-verify), `l9c_walktest.py`, `l9c_render.py`;
    * `l9c_prereg.py`, `l9c_analysis.py`, `l9c_figures.py`;
    * `l9c_eval_wv.sh`, `l9c_eval_ppo.sh`, `l9c_eval_onchip.sh`;
    * `l9c_onchip.py`, `l9c_onchip_all.sh`;
    * `l9c_ppo.py`: already existed from 28 Nov, never used for results. I added the replay diagnostics and
      `--pg-mask-diverged`.
  * `docs/debug-log/2026-12-03_l9-ppo-replay-divergence.md` (+ an index line).
* **This folder:**
  * locks: `prereg_l9c_{wv,ppo}.json` + `.sha256`;
  * `results/`: `wv_heldout_c.{md,json}`, `ppo_heldout_c.{md,json}`, `onchip_heldout_c.{md,json}`;
    `heldout_c/` per-episode walk tests;
  * `figures/`: `fig_wv_falls.png`, `fig_ppo_training.png`, `fig_ppo_falls.png`; GIFs (all < 400 KB, each
    with a `_strip.png`):
    * successes: `wv_base_L32s2d5_chip3_fwd0.6.gif`, `dppo_vs_dq16_L16s2d5_chip4_fwd0.6.gif`,
      `dppo_L16s2d5_chip4_fwd0.6_walk.gif`;
    * failures: `fail_dq16_L16s2d5_chip3_fwd1.0.gif`, `fail_dq16_L16s2d5k3_chip3_fwd1.0_fall.gif`,
      `fail_dppo_L16s2d5_chip2_fwd1.0.gif`;
  * `logs/`: `ppo/` (+ `aborted/`), `onchip/`, eval logs, `pids.txt`.
* **Data (gitignored):**
  * `data/l9c_ppo/`: dPPO16 / cPPO16 final + 250/500/750 checkpoints, critics, training JSON;
  * `data/l9c_onchip/`: chip DAgger rounds and adapted chips;
  * `data/l9c_pilot/`: the 28 Nov smoke pilots.

> *Storage note (lead, 2026-12-03): the per-episode files in `results/heldout_c/` are stored gzip-compressed (`*.json.gz`, 47 MB → see sizes) to keep the repo small; run `gunzip -k results/heldout_c/*.json.gz` before re-running `scripts/l9c_analysis.py`.*
