# T2 S5: on-policy DAgger with the spiking student driving

**Date:** 2026-11-26 · **Part of:** T2 (student v2), R3 plan S5 (first arm: SNN-rollout DAgger,
MPC labels) · **Builds on:** `../carry/README.md`, `../seeds_energy/README.md` · **Status:** done.
Every closed-loop cell has n = 150 paired faulted seeds (30000–30149); rows are in `../eval_r3.csv`.
Full tables: `results.md` (generated).

![success per SNN-driven DAgger round, per seed, vs the MLP](s5_dagger.gif)

## TL;DR

1. **Reset student (T = 5, 3 training seeds): S5 lifts the mean from 73.6% to 77–79%, but it
   misses the plan's +5 pts criterion after 3 rounds.**

   | | round 0 (S1) | round 1 | round 2 | round 3 |
   |---|---|---|---|---|
   | mean ± SD | 73.6 ± 9.5% | 77.6 ± 2.1% | 78.7 ± 1.3% | 77.3 ± 2.4% |

   * Round 3 vs round 0: **+3.8 pts [−0.2, +7.8]**. Round 2 reached +5.1 [+1.1, +9.3], but
     picking round 2 after seeing the evaluation is post hoc. The pre-registered "3 rounds"
     result fails the criterion.
   * Gap to the MLP r9 (81.3%) after S5: −2.7 to −4.0 pts. Every CI now includes 0
     (round 3: −4.0 [−9.6, +1.6]). Before S5 it was −7.8 [−13.3, −2.2].
2. **Most of that gain is not caused by the on-policy data.**
   * A control fine-tunes the same nets for the same epochs on rounds 0–9 only, with no new
     data. It gains +1.8 to +2.9 pts.
   * **S5 minus the control: +2.2 [−0.7, +5.1], +2.2 [−1.8, +6.7] and +2.0 [−1.6, +5.6]** after
     rounds 1 / 2 / 3. That is a consistent ~2-pt edge, but no CI excludes 0.
3. **S5 mostly removes the training-seed spread.** The SD goes from 9.5 to 1.3–2.4 pts.
   * The two weak seeds gain +12.7 pts (seed 0: 65 → 78%) and +8.0 pts (seed 1: 71 → 79%).
   * The lucky seed loses: seed 2 goes 84 → 75%, −9.3 [−16.0, −2.7]. It loses under the
     no-new-data control too (−5.3), so its 84% was partly a fragile, lucky checkpoint.
4. **By fault family** (round 3 − round 0, seed-averaged):

   | family | Δ (pts) [95% CI] |
   |---|---|
   | compass drift | **+13.1 [+4.8, +22.6]** (63 → 76%) |
   | range | +15.8 [+7.0, +26.3] |
   | dropout | +4.9 [−3.9, +13.7] |
   | none | +2.0 [−5.9, +9.8] |
   | sensor bias | **−9.5 [−18.1, −1.9]** |

   * Drift is still the largest gap to the MLP: −16.7 [−26.2, −8.3].
5. **Spike rate is almost unchanged:** 0.047 → 0.050 mean hidden rate (+6%).
6. **Carry test (seed 0, T = 5): on-policy data does rescue a large part of carry, and the
   effect is causal.**
   * Success goes 46.0 → 46.7 → 60.0 → **60.7%**, i.e. +14.7 [+6.0, +24.0] vs round 0.
   * The no-new-data control *drops* to 40.7%, so **S5 minus control = +20.0 [+10.0, +30.0]**.
   * Carry is still not competitive. It is 17.3 pts [−25.3, −9.3] below the same-seed reset
     student after the same 3 rounds (78.0%), and −4.7 [−12.7, +3.3] below the reset student
     before S5.
   * The copycat signature weakens only slightly. The carry driver repeats its previous action
     on 99.0 → 98.0% of steps, against 94% for the teacher. It still ends 21 of 150 episodes in
     static collisions; the reset students end 4–5.

## 1. Design

**Students.**
* The S1 reset students: direct analog input + membrane readout, state reset at every decision,
  T = 5. Seeds 0 / 1 / 2: `assets/t2/carry/seq_T5_reset_dm{,_seed1,_seed2}.pt`.
* The direct + membrane carry student: `seq_T5_carry_dm.pt`, seed 0.

**One DAgger round** (`scripts/t2_s5_chain.sh`):
1. The current SNN drives 100 episodes with β = 0. It goes through `scripts/t2_collect.py
   --student snn:<ckpt>`, which uses the evaluator's `Student` class, so the encoding / readout /
   carry keys behave exactly as in closed-loop evaluation.
2. As in all T2 rounds, every episode samples one sensor fault (p_none = 0.2). The student sees
   the corrupted observation, and the MPC teacher labels the clean privileged state (soft labels
   from its per-action costs).
3. The round is copied to `~/t2data` in WSL.
4. That seed's SNN is fine-tuned on rounds 0–9 plus its own S5 rounds so far.
5. The next round is driven by the updated SNN.

The four arms are fully separate chains: each learns only from its own rollouts.

**Round ids and episode seeds.** The round id is rid = 100 + 10·arm + k, with arm 0/1/2 = reset
seeds 0/1/2, arm 3 = carry, and k = 1..3. That gives rounds 101–103, 111–113, 121–123 and
131–133, stored as `data/t2/round<rid>.npz` (git-ignored).
* The suggested ids 10 + 3·seed + k could not be used. `t2_collect` seeds episodes as
  20000 + 1000·rid + i, so rid 10–21 would give seeds 30000–41099. Those overlap the 150 paired
  **evaluation** seeds (30000–30149): we would have trained on the test layouts and faults.
* With rid ≥ 101 the episode seeds are 121000–153099, disjoint from evaluation (30000–30149),
  from rounds 0–9 (20000–29xxx) and from the smoke test (119000).

**Fine-tune from the checkpoint, not retrain.** Each round fine-tunes the current net.
* Recipe: same loss (soft KL + 0.1 CE), `--detach-reset`, clip 1, K = 16, batch 32, best-val
  epoch, and the same data pipeline. The schedule is shortened to **4 epochs, Adam 2e-4
  cosine** (S1 used 12 epochs at 5e-4).
* Why not retrain from scratch? Training-seed variance at T = 5 is SD 9.5 pts (65–84%), larger
  than the +5 pts effect we are looking for. A retrain re-draws the optimisation trajectory and
  would bury the data effect in seed noise. Fine-tuning holds the weights fixed except for what
  the new data (and the extra epochs) change.
* The extra epochs alone are a confound. The **no-new-data control** (§3) measures them.
* DAgger theory assumes retraining on the aggregate. With ~30k new decisions per round against
  436k, fine-tuning on the aggregate is the practical equivalent. Each training run takes
  about 30 s (reset) or 45 s (carry) on the RTX 4060.

**Validation split while fine-tuning.** This needed a small trainer change,
`--val-base-rounds`. By default the split is drawn from all episodes, so adding rounds would
reshuffle it, and the init checkpoint's training episodes would leak into validation.
`--val-base-rounds 0..9` instead:
* keeps the original split of rounds 0–9 exactly: the same first rng draw over the same episode
  ids;
* holds out 10% of the new on-policy episodes with a second draw.

Consequence: validation accuracy is **not comparable across rounds**, because the validation
set gains harder on-policy episodes each round. The selected epoch was often epoch 0. As in S1,
offline val predicts closed loop poorly:
* reset seed 0: val 0.707 → 0.690 while closed loop went +12.7 pts;
* carry: val_carry 0.695 → 0.657 while closed loop went +14.7 pts;
* the controls kept val at 0.70–0.71 (the same split as round 0) and gained less.

**Evaluation.** `scripts/t2_eval_students.py --students snn:<ckpt> --episodes 150 --tag r3`.
Every round's net and every control net was evaluated (24 new specs × 150 = 3600 rows).

## 2. Results: reset student (T = 5)

Δ = paired difference (pts), percentile bootstrap 95% CI over the 150 evaluation seeds.

| seed | round | success | Δ vs same seed round 0 | Δ vs MLP r9 | hidden rate | on-policy success of the round it drove |
|---|---|---|---|---|---|---|
| 0 | 0 (S1) | 65.3% | — | −16.0 [−24.0, −8.7] | 0.050 | 75% (rid 101) |
| 0 | 1 | 76.0% | +10.7 [+3.3, +18.0] | −5.3 [−12.0, +1.3] | 0.053 | 76% |
| 0 | 2 | 77.3% | +12.0 [+4.0, +20.0] | −4.0 [−10.7, +2.7] | 0.054 | 82% |
| 0 | 3 | **78.0%** | **+12.7 [+5.3, +20.0]** | −3.3 [−10.0, +3.3] | 0.054 | – |
| 1 | 0 (S1) | 71.3% | — | −10.0 [−16.7, −3.3] | 0.045 | 80% (rid 111) |
| 1 | 1 | 80.0% | +8.7 [+2.0, +15.3] | −1.3 [−8.0, +5.3] | 0.046 | 78% |
| 1 | 2 | 80.0% | +8.7 [+2.7, +14.7] | −1.3 [−8.7, +6.0] | 0.047 | 83% |
| 1 | 3 | **79.3%** | **+8.0 [+1.3, +14.7]** | −2.0 [−9.3, +5.3] | 0.047 | – |
| 2 | 0 (S1) | 84.0% | — | +2.7 [−3.3, +9.3] | 0.045 | 85% (rid 121) |
| 2 | 1 | 76.7% | −7.3 [−14.0, −0.7] | −4.7 [−11.3, +2.0] | 0.046 | 78% |
| 2 | 2 | 78.7% | −5.3 [−12.0, +0.7] | −2.7 [−10.0, +4.7] | 0.047 | 77% |
| 2 | 3 | **74.7%** | **−9.3 [−16.0, −2.7]** | −6.7 [−13.3, +0.0] | 0.047 | – |

**3-seed pooled.** Two intervals are given:
* **(a)** paired bootstrap of the seed-averaged success over evaluation seeds (episode noise);
* **(b)** t-interval over the 3 per-seed differences (df = 2; training-seed noise).

| round | per seed | mean ± SD | Δ vs round 0 (a) | Δ vs round 0 (b) | Δ vs MLP r9 (a) | Δ vs MLP r9 (b) | hidden rate |
|---|---|---|---|---|---|---|---|
| 0 | 65.3 / 71.3 / 84.0 | 73.6 ± 9.5% | — | — | −7.8 [−13.3, −2.2] | −7.8 [−31.5, +15.9] | 0.047 |
| 1 | 76.0 / 80.0 / 76.7 | 77.6 ± 2.1% | +4.0 [+0.0, +8.0] | +4.0 [−20.5, +28.5] | −3.8 [−9.1, +1.3] | −3.8 [−9.1, +1.5] | 0.049 |
| 2 | 77.3 / 80.0 / 78.7 | **78.7 ± 1.3%** | **+5.1 [+1.1, +9.3]** | +5.1 [−17.7, +28.0] | −2.7 [−8.9, +3.6] | −2.7 [−6.0, +0.6] | 0.049 |
| 3 | 78.0 / 79.3 / 74.7 | 77.3 ± 2.4% | +3.8 [−0.2, +7.8] | +3.8 [−25.0, +32.6] | −4.0 [−9.6, +1.6] | −4.0 [−10.0, +2.0] | 0.050 |

**Pass criterion (+5 pts over the S1 net): not met after 3 rounds** (+3.8). Two optimistic
readings, both selected on the test seeds and listed only for completeness:
* round 2 alone: +5.1;
* the best round per seed: 80.7%, +7.1 [+3.6, +10.7].

**Success by fault family** (%, seed-averaged; n per family in brackets):

| controller | none (34) | dropout (34) | bias (35) | range (19) | drift (28) | all |
|---|---|---|---|---|---|---|
| MLP r9 + motion | 85 | 76 | 80 | 68 | **93** | 81.3 |
| SNN reset, round 0 (S1) | 77 | 75 | 80 | 68 | 63 | 73.6 |
| SNN reset, round 1 | 83 | 77 | 72 | 79 | 76 | 77.6 |
| SNN reset, round 2 | 84 | 79 | 72 | 82 | 76 | 78.7 |
| SNN reset, round 3 | 79 | 79 | 70 | 84 | 76 | 77.3 |

Round 3 − round 0 by family:

| family | Δ (pts) [95% CI] |
|---|---|
| none | +2.0 [−5.9, +9.8] |
| dropout | +4.9 [−3.9, +13.7] |
| bias | **−9.5 [−18.1, −1.9]** |
| range | **+15.8 [+7.0, +26.3]** |
| drift | **+13.1 [+4.8, +22.6]** |

* Drift remains −16.7 [−26.2, −8.3] vs the MLP, so it is still about the whole remaining gap.
  The MLP has motion channels; the SNN does not (S3 target).

**Outcomes** (of 150, seeds 0 / 1 / 2):

| | round 0 | round 3 | MLP |
|---|---|---|---|
| static collisions | 13 / 6 / 2 | 4 / 4 / 5 | 6 |
| dynamic collisions | 38 / 36 / 21 | 28 / 27 / 30 | 21 |

The remaining failures are mostly moving obstacles.

## 3. Control: the same fine-tuning without the on-policy data

`scripts/wsl_t2_s5_control.sh` runs the identical chain: 3 × (4 epochs, 2e-4 cosine, best val),
from the same S1 checkpoints, but on rounds 0–9 only. Checkpoints are `assets/t2/s5/*_ctrl{1,2,3}.pt`.

| arm | k | control | Δ control vs round 0 | S5 round k | **Δ S5 vs control** |
|---|---|---|---|---|---|
| reset seed 0 | 1 / 2 / 3 | 71.3 / 72.0 / 72.0% | +6.0 / +6.7 / +6.7 | 76.0 / 77.3 / 78.0% | +4.7 [−1.3, +10.7] / +5.3 [−2.0, +12.7] / **+6.0 [+0.7, +12.0]** |
| reset seed 1 | 1 / 2 / 3 | 78.0 / 78.0 / 75.3% | +6.7 / +6.7 / +4.0 | 80.0 / 80.0 / 79.3% | +2.0 / +2.0 / +4.0 [−2.7, +10.7] |
| reset seed 2 | 1 / 2 / 3 | 76.7 / 79.3 / 78.7% | −7.3 / −4.7 / −5.3 | 76.7 / 78.7 / 74.7% | 0.0 / −0.7 / −4.0 [−10.0, +2.0] |
| **reset, 3-seed mean** | 1 / 2 / 3 | 75.3 / 76.4 / 75.3% | +1.8 / +2.9 / +1.8 | 77.6 / 78.7 / 77.3% | **+2.2 [−0.7, +5.1] / +2.2 [−1.8, +6.7] / +2.0 [−1.6, +5.6]** |
| **carry seed 0** | 1 / 2 / 3 | 48.0 / 38.7 / 40.7% | +2.0 / −7.3 / −5.3 | 46.7 / 60.0 / 60.7% | −1.3 [−10.7, +8.0] / **+21.3 [+12.7, +30.0] / +20.0 [+10.0, +30.0]** |

* For the reset students, a few more low-lr epochs explain about half of the S5 gain, and most of
  the seed-spread compression: seed 2 falls in the control too.
* The on-policy-specific edge is a consistent +2 pts on the 3-seed mean, but it is not
  significant at 3 seeds × 150 episodes.
* For carry, the on-policy data is clearly causal.

## 4. Principled carry test (seed 0, T = 5)

| round | success | Δ vs round 0 | Δ vs no-new-data control | static / dynamic coll. | hidden rate | on-policy success of the round it drove |
|---|---|---|---|---|---|---|
| 0 (S1 carry) | 46.0% | — | — | 34 / 40 | 0.024 | 47% (rid 131) |
| 1 | 46.7% | +0.7 [−7.3, +9.3] | −1.3 | 22 / 52 | 0.025 | 37% (rid 132) |
| 2 | 60.0% | +14.0 [+6.7, +22.0] | +21.3 | 23 / 36 | 0.029 | 66% (rid 133) |
| 3 | **60.7%** | **+14.7 [+6.0, +24.0]** | **+20.0 [+10.0, +30.0]** | 21 / 37 | 0.031 | – |

Paired comparisons for carry round 3:
* vs reset seed 0 after the same 3 rounds (78.0%): **−17.3 [−25.3, −9.3]**;
* vs reset seed 0 before S5 (65.3%): −4.7 [−12.7, +3.3].

**Copycat diagnostic on the collected rounds.** P(a_t = a_{t−1}) within episodes, for the
driver and for the MPC label on the same states:

| driver | agreement with MPC | repeat, driver | repeat, teacher | forward, driver / teacher |
|---|---|---|---|---|
| carry r0 / r1 / r2 | 47 / 46 / 46% | **99.0 / 98.9 / 98.0%** | 94.3 / 94.3 / 93.7% | 54/27 · 39/20 · 58/32% |
| reset seeds, r0 | 50–58% | 96–98% | 94% | 62–76 / 33–47% |
| reset seeds, r2 | 58–59% | 95–97% | 94% | 74–77 / 46–48% |

Honest reading:
* **Does on-policy data rescue carry? Partly, and the effect is causal.**
  * Two SNN-driven rounds take it from 46% to 61%, while the same epochs without the new data
    leave it at 39–48%.
  * This supports the copycat / covariate-shift diagnosis: the carried net improves only when it
    is shown the states its own persistence leads into.
  * Round 1 shows nothing. Its own round 132 was its worst (37% on-policy, 60 collisions), and
    the gain arrives with round 2.
* **It does not make carry competitive.**
  * After 3 rounds carry is still 17 pts below the reset student given the same treatment, and
    still below the reset student *before* S5 (−4.7, CI includes 0).
  * The copycat signature is reduced but not gone: action persistence 99 → 98% vs the teacher's
    94%, agreement flat at 46%, and 21 static collisions vs 4–5.
* With one seed and three rounds we cannot tell whether more rounds would close the remaining
  17 pts. The curve flattened from round 2 to round 3 (+0.7).
* On this evidence a carried state is still not worth its cost for the navigator. The learned
  α ≥ 0 carry gain (R3 S2) would be the next principled variant, starting from reset (α = 0).

## 5. Honest reading (reset student)

* **S5 as specified does not pass.** After 3 SNN-driven rounds the 3-seed mean is 77.3%
  (+3.8 [−0.2, +7.8] vs S1); the criterion is +5.
* Against a same-epoch control without new data, the on-policy data adds about +2 pts (CI
  includes 0). The SNN's own covariate shift is real but small. This differs from the MLP's
  first student-driven round (+15 pts, 50 → 65%). That MLP had only seen β-mixed data; here the
  SNN already trained on 7 MLP-driven rounds, whose states are close to its own.
* **What S5 does buy:**
  * **robustness to the training seed.** Every seed ends at 75–80% (SD 2.4, against 9.5). The
    weak S1 checkpoints were fixed and the lucky one regressed to the pack.
  * **The gap to the MLP is no longer significant.** Round 3 is −4.0 [−9.6, +1.6]. Earlier the
    S1 3-seed mean was −7.8 [−13.3, −2.2].
  * **Drift +13 pts.** The family with the largest gap, compass drift, gains the most:
    63 → 76% [+4.8, +22.6].
* **Costs.**
  * Sensor bias loses 9.5 pts [−18.1, −1.9].
  * The hidden rate rises 6% (0.047 → 0.050). The T = 5 energy (801 nJ, `../seeds_energy/energy.md`)
    is dominated by layer-2/3 SynOps, which scale with spikes, so it should rise by at most
    ~5%. This is an estimate; it was not re-measured.
* **The best-val epoch rule predicts closed loop poorly here too.** Val accuracy fell or stayed
  flat in every arm, while closed loop rose by up to 15 pts. Picking the deployment checkpoint
  needs a closed-loop criterion, e.g. the on-policy success of the next round, which is free.
  On that criterion round 2 (78.7%) would be the pick.
* **Caveats.**
  * 3 training seeds and 150 episodes per cell. Per-round curves move ±2–4 pts between rounds,
    which is noise level.
  * The on-policy success during collection is measured on different seeds (100 episodes each)
    and runs higher than the paired evaluation, e.g. 75% vs 65% for seed 0 round 0.
  * Only one fine-tune schedule was tried, and the on-policy data had no extra weight (~7% of the
    aggregate).
  * The plan's MLP-labeller and anchored RL fine-tune arms of S5 are not run here (MPC labels were
    affordable: one round takes ~6–10 min on 3–4 workers).

## 6. Code changes

| file | change |
|---|---|
| `scripts/t2_train_snn_seq.py` | New `--val-base-rounds` (default empty = off, path unchanged). It keeps the validation split of the given leading rounds identical to a run on those rounds alone, plus 10% of the added rounds' episodes in a second rng draw. It asserts that the base rounds lead `--rounds`. |
| `scripts/t2_s5_chain.sh` (new) | One SNN-driven DAgger chain per arm: collect (β = 0, 100 episodes) → copy to WSL → fine-tune → next round. Resumable. |
| `scripts/wsl_t2_s5_control.sh` (new) | No-new-data control chains: reset seeds 0–2, or `carry`. |
| `scripts/t2_s5_report.py` (new) | `results.md`, `fig_s5_dagger.png`, `s5_dagger.gif` (26 KB). |

`scripts/t2_collect.py` and `scripts/t2_eval_students.py` are unchanged; the collector already
accepted `snn:` and wrote to the default `data/t2/round<r>.npz`.

## 7. Verification

* **Trainer default path bit-identical** (`bitcheck_valbase.txt`). The git-HEAD trainer was run
  against the working tree, 1 epoch on round 0, for two configs:
  * the dm recipe at T = 5 (reset);
  * the pure defaults (rate, vote, carry, lr 2e-3).

  All `state_dict` tensors are `torch.equal`, and the loss / val / step-loss / lr histories are
  identical. `--val-base-rounds 0` on round 0 alone is also bit-identical to the default, so the
  base split is the same draw.
* **Split check with added rounds.** Rounds 0–9 + 101 with `--val-base-rounds 0..9` give exactly
  the default 135 validation episodes of rounds 0–9 for seeds 0, 1 and 2, plus 10 new ones.
  The round-1 training logs show 1305 / 145 train / val episodes.
* **No train/test leakage.** S5 episode seeds are 121000–153099; evaluation uses 30000–30149.
* **Eval CSV integrity.** All 24 new specs have exactly 150 rows (3600 appended). Evaluations ran
  one process at a time, so there were no concurrent writers.
* **CPU budget.**
  * Until `run_none.log` showed "done in", only 3 collection workers ran. GPU jobs ran
    alongside (the bit check for ~6 min and the first 30 s fine-tune), 1 CPU thread each.
  * After that, at most 14 workers, except for ~5 min while the 3 control trainings (1 thread
    each) overlapped with up to 10 collectors and a 4-worker eval: up to 17 processes.
* The P1 job and its files were not touched.

## 8. Commands

```bash
# Git Bash (Windows); WSL data dir ~/t2data must already hold round0..9.npz
sed -i 's/\r$//' scripts/t2_s5_chain.sh scripts/wsl_t2_s5_control.sh
C=assets/t2/carry; L=archive/T2_student_v2/s5_dagger
bash scripts/t2_s5_chain.sh seq_T5_reset_dm       0 $C/seq_T5_reset_dm.pt       100 3 reset > $L/chain_seed0.log
bash scripts/t2_s5_chain.sh seq_T5_reset_dm_seed1 1 $C/seq_T5_reset_dm_seed1.pt 110 4 reset > $L/chain_seed1.log
bash scripts/t2_s5_chain.sh seq_T5_reset_dm_seed2 2 $C/seq_T5_reset_dm_seed2.pt 120 3 reset > $L/chain_seed2.log
bash scripts/t2_s5_chain.sh seq_T5_carry_dm       0 $C/seq_T5_carry_dm.pt       130 3 carry > $L/chain_carry.log
# one round, by hand:
python scripts/t2_collect.py --round 101 --beta 0 --episodes 100 --workers 3 --student snn:$C/seq_T5_reset_dm.pt
#   (WSL) python scripts/t2_train_snn_seq.py --seed 0 --tsteps 5 --rounds 0,1,2,3,4,5,6,7,8,9,101 \
#     --val-base-rounds 0,1,2,3,4,5,6,7,8,9 --init $C/seq_T5_reset_dm.pt --epochs 4 --lr 2e-4 --clip 1.0 \
#     --detach-reset --select best --encoding direct --readout membrane --no-carry --out assets/t2/s5/seq_T5_reset_dm_s5r1.pt
# controls (WSL)
MSYS_NO_PATHCONV=1 wsl.exe bash scripts/wsl_t2_s5_control.sh; MSYS_NO_PATHCONV=1 wsl.exe bash scripts/wsl_t2_s5_control.sh carry
# closed loop (Windows nmc env, appends ../eval_r3.csv, resumable)
python scripts/t2_eval_students.py --students snn:assets/t2/s5/seq_T5_reset_dm_s5r3.pt,... --episodes 150 --workers 14 --tag r3
PYTHONIOENCODING=utf-8 python scripts/t2_s5_report.py
```

## 9. Files

| what | where |
|---|---|
| S5 rounds (git-ignored) | `data/t2/round{101..103,111..113,121..123,131..133}.npz` (+ copies in WSL `~/t2data`) |
| checkpoints (git-ignored) | `assets/t2/s5/<S1 name>_s5r{1,2,3}.pt`, controls `<S1 name>_ctrl{1,2,3}.pt` |
| logs | `chain_*.log`, `collect_round1xx.log`, `train_*_s5r*.log`, `train_*_ctrl*.log`, `eval_s5_*.log`, `wsl_control*.log` |
| results | `results.md`, `fig_s5_dagger.png`, `s5_dagger.gif`, `bitcheck_valbase.txt` |

## 10. What this means for the plan (D23)

* S5 (SNN-rollout DAgger, MPC labels) **fails its +5 criterion** (+3.8 after 3 rounds; about +2
  over a same-epoch control). It still leaves a better and much more reproducible student:
  77–79% for every seed, with the gap to the MLP no longer significant.
* The S5 round-2/3 nets are the natural reference students for S3. The 3-seed spread is now small
  enough that a 5-pt effect is detectable with 3 seeds.
* **The remaining gap is compass drift (−17 vs the MLP) and moving obstacles** (dynamic
  collisions 27–30 of 150 vs 21). Both are what S3 (efference-copy event LiDAR + LGMD) targets;
  more DAgger rounds are unlikely to close them.
* Carry: on-policy data is the causal fix for its copycat collapse (+20 pts over control). It is
  still 17 pts behind reset, so carry stays out of the navigator unless a learned carry gain
  (S2) beats reset.
