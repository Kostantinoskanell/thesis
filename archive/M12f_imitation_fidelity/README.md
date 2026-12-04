# M12f — Imitation fidelity of the SNN v2 student on mover-world states (offline; stopped by the pre-registered margin)

_2026-12-04 11:25 → 12:45 EET · follow-up of M12p / D40 · PC 2 (Linux, MuJoCo 3.17.0, Python 3.11.17) · ≤ 4 own CPU
processes incl. diagnostics (D-A2 chain ran 3 others), `OMP_NUM_THREADS=1` (offline evaluation 4 threads, one
process) · peak RSS of all M12f processes 5.6 GB (`logs/rss.log`), GPU ≤ 2.7 GB, **48 GPU-minutes** (budget 2 h) ·
nothing committed._

**Why.** In M12p neither a motion-trace input nor mover-world DAgger changed closed-loop behaviour, and every net
agreed with T1 on only 59–60 % of unseen student-driven mover decisions. M12f asks:
1. How well does the student fit T1 where it matters (time to collision < 2 s), and what is the ceiling?
2. Can a training recipe raise that agreement?
3. Does the trace help once fidelity rises?

Closed loop runs only if a recipe beats Frozen offline by a pre-registered margin.

## TL;DR — pre-registered stop: no recipe beats Frozen offline

1. **Step 0, the fixed unseen validation set** (`data/m12f/valset.npz`, sha256 `24089027…e5f0`, written before
   the prereg):
   * 300 episodes, 94,037 T1-labelled states, fresh env seeds 7,900,000–299;
   * none / fast ×5 / crowd +9 at E4 severities;
   * a β = 0.5 per-decision mixture of Frozen SNN v2 and T1.

   Results:
   * **Ceiling.** An independent T1 re-plan of the same state agrees with T1's label in **89.4 %** of all states
     and **89.0 %** of states with mover time to collision (TTC) < 2 s. T1's top two actions are nearly tied
     (Δq < 0.05) in 16 % of all states and **24 %** of TTC < 2 s states (33 % in the last 2 s before a terminal
     moving collision).
   * **Frozen SNN v2.** 75 % overall but only **45 %** at TTC < 2 s, and 36 % in the last 2 s before impact.
     Tie-tolerant agreement: 54 % / 48 %.
   * In the 0.5–1.5 s TTC bins the students are at 0.31–0.37 (4 actions, chance 0.25) against T1's 0.89–0.92
     (`figures/fig_m12f_agree_vs_ttc.png`).
   * So there is **~45 pts of headroom** exactly where collisions are decided. T1 label noise caps achievable
     agreement near 0.89, not near 0.6.
   * Offline vs online parity: Frozen's offline actions equal the actions the online controller produced during
     collection in **94,037 / 94,037** states.
2. **Step 1, the recipe grid (pre-registered, sha `de35e0b8…b06b`, 11:39:55, before any step-1 training).**
   * Design: 2 inputs (sd = SNN v2; sd + slow trace) × 8 recipes × 3 seeds = 48 nets, all warm-started from SNN v2
     on T2 rounds 0–9 + all M12p mover rounds (1.36 M decisions).
   * Recipes: short (4 ep, 2e-4) / long (16 ep, 5e-4) × mover weight 1 / 4 × soft / sharp-near-collision labels.
   * **Every one of the 48 nets agrees with T1 *less* than Frozen does**, on both halves:
     * selection-half TTC < 2 s: −1.5 to −4.8 pts;
     * confirmation half: −0.0 to −2.6 pts (TTC < 2 s) and −1.9 to −4.7 pts (all states).
   * Longer training is worse; mover weighting and sharp labels change little.
   * No cell is admissible (overall agreement ≥ Frozen − 1 pt), so r* does not exist, stage B (more DAgger rounds
     for r*) has no recipe, and the **offline margin fails**.
   * **Step 2 (closed loop) does not run.** That is the pre-registered result.
3. **Trace factor (pre-registered, descriptive).** Trace − sd on confirmation-half TTC < 2 s agreement over the
   24 recipe × seed pairs: **−0.2 pts [−0.8, +0.3]** (12 / 24 positive). On all states: −0.5 pts [−0.6, −0.4].
   The trace does not help at any fidelity level reached here.
4. **Why the recipes fail (EXPLORATORY, `analysis/diag_train_vs_val.txt`).**
   * The recipes **fit their training data better and the fresh set worse**. The 4-epoch soft recipe raises
     agreement on an M12p student-driven training round from 0.60 to 0.68 (16 epochs: 0.76), but validation drops
     from 0.754 to 0.729 (0.711).
   * The only nets above Frozen offline are M12p's: **+4.4 / +5.3 pts** at TTC < 2 s and +3.2 / +3.3 overall
     (confirmation half). These are the r0 nets (control / motion), trained 1 epoch on the T2 base rounds plus
     teacher-driven mover data, with T2's best-validation-epoch selection, which picked epoch 0, i.e. early
     stopping.
   * Adding the 2,400 student-driven DAgger episodes and training longer moves the student away from what
     generalises.
   * **M12p's final nets are +3.6 / +4.1 pts better offline but were equal to Frozen closed loop.** Offline gains of
     this size did not move behaviour. This is exploratory, not a candidate result.
5. **Citations from M12p verified** (web search): Perez-Nieves et al. 2021 *Nat. Commun.* 12:5791; Fang et al. 2021
   *ICCV* pp. 2661–2671; Clady et al. 2014 *Front. Neurosci.* 8:9. The M12p README is corrected: its Clady sentence
   misdescribed the method, which updates TTC per event.

![agreement vs TTC](figures/fig_m12f_agree_vs_ttc.png)
![grid](figures/fig_m12f_grid.png)

## 1. Design

| item | value |
|---|---|
| validation set | `scripts/m12f_valset.py`; per decision: obs, T1 label + per-first-action costs q, an independent T1 re-plan (`MPCTeacher` reset with seed + 10⁷: other random candidates, own warm start), constant-velocity mover TTC (robot bounding circle 0.45 m vs mover discs, privileged positions / velocities), time to terminal moving collision, driver. Halves by episode parity: selection = even, confirmation = odd |
| inputs | sd = SNN v2 (105 inputs); trace = sd + 64 slow traces λ 0.9 (169; new columns start at 0), as M12p |
| recipes | `scripts/m12f_train.py` (T2 fused forward unchanged): S short 4 ep lr 2e-4 / long 16 ep lr 5e-4 (cosine), W mover-sample weight 1 / 4, L soft (KL T = 0.5 + 0.1 CE) / sharp (critical states' targets re-tempered to 0.05; critical = some first action collides in T1's model; 41,770 of 1.36 M training decisions, 30,879 of them in mover worlds); last epoch saved; batch 512 |
| data | T2 rounds 0–9 with fault re-corruption (436 k) + M12p rounds 1200 (teacher-driven, 600 eps) and 1211–1262 (12 student-driven rounds, 2,400 eps), 1,364,739 decisions |
| selection (mechanical) | `scripts/m12f_choose.py`: M = seed-mean agreement on selection-half TTC < 2 s states; admissible iff selection-half overall ≥ Frozen − 1 pt; ties → simpler cell. Stage A picks r*; stage B = 2 more DAgger rounds of 200 eps for r* × both inputs; final = best admissible of the 16 + 2 cells |
| offline margin | confirmation half: mean over seeds of (chosen − Frozen) at TTC < 2 s ≥ +5 pts, > 0 on all 3 seeds, overall ≥ −1 pt → closed loop (contrasts pre-registered as in M12p) |
| not run | wider / deeper student (needs a trainer change; listed as not run in the prereg) |

## 2. Hashes, timing, deviations

| item | value |
|---|---|
| validation set | 11:32:31–11:38:14 (5.7 min, 4 workers), sha256 `24089027cb4c…98fe5f0` |
| prereg | `preregistration.json` sha256 **`de35e0b8…b06b`**, 11:39:55, 31 files hashed (incl. the validation set) |
| stage A | 11:39:57–12:12:42; 48 nets, 47.9 GPU-min (short ≈ 24 s, long ≈ 95 s each); 6 dataset builds of ≈ 150 s (cached per input × seed) |
| choiceA | `choiceA.json` sha256 `82ad51af…0bc20`, 12:12:42: no admissible cell, r* = None |
| final | `choice.json` sha256 `14a5b13d…ce00`, 12:15:54: chosen = None, pass_margin = False, step2 = False |
| seeds | `seed_scan.json`: 22,478 CSV, 17 JSONL, 120 npz `seeds` arrays, 0 hits for 7,900,000–7,929,999 |

**Deviations.**
* `m12f_choose.py final` would have crashed with no admissible stage-A cell: it tried to build stage-B cells for
  r* = None. I added a guard that skips the non-existent B cells. The rule is unchanged. The locked original is
  `logs/m12f_choose.py.prereg_locked`, and this is the only hashed file that differs from the prereg.
* `scripts/m12f_figures.py` and the diagnostics are not in the prereg (descriptive / exploratory).
* Stage B and step 2 did not run, as the rule prescribes.

## 3. Results

**Ceiling and Frozen** (`analysis/ceiling.json`, `analysis/summary.txt`; agreement / tie-tolerant agreement):

| subset | n | T1 re-plan | Frozen SNN v2 (3 nets) | near-tie rate |
|---|---|---|---|---|
| all | 94,037 | 0.894 / 0.926 | 0.750 / 0.793 | 0.161 |
| TTC < 2 s | 9,572 | 0.890 / 0.920 | 0.455 / 0.539 | 0.239 |
| TTC < 1 s | 5,872 | 0.900 / 0.930 | 0.464 / 0.578 | 0.288 |
| last 2 s before a moving collision | 2,989 | 0.916 / 0.947 | 0.357 / 0.484 | 0.329 |

**Stage-A grid** (confirmation half, Δ vs Frozen of the same seed, pts, seed mean; TTC < 2 s | all):

| recipe | sd | trace |
|---|---|---|
| short W1 soft | −1.1 \| −2.0 | −0.9 \| −2.3 |
| short W1 sharp | −0.6 \| −1.9 | −0.1 \| −2.1 |
| short W4 soft | −0.9 \| −2.6 | −0.8 \| −2.6 |
| short W4 sharp | −0.7 \| −2.4 | −0.0 \| −2.4 |
| long W1 soft | −2.5 \| −3.7 | −2.6 \| −4.4 |
| long W1 sharp | −1.5 \| −3.6 | −2.5 \| −4.4 |
| long W4 soft | −1.2 \| −3.8 | −2.2 \| −4.5 |
| long W4 sharp | −1.3 \| −3.9 | −2.0 \| −4.7 |

Selection half (the rule's metric; `choiceA.json`): every cell is below Frozen, −1.5 to −4.8 pts at TTC < 2 s, and
none is admissible (overall 0.690–0.720 vs Frozen 0.742).

**Agreement vs TTC** (`figures/fig_m12f_agree_vs_ttc.png`, `analysis/agree_vs_ttc.json`; I looked at it).
* T1's re-plan is flat at 0.82–0.92 in every TTC bin.
* Frozen dips to 0.36–0.37 and the 48 grid nets to 0.31–0.35 at TTC 0.5–1.5 s. Far from movers they recover to
  0.76–0.81. The 48 nets lie on or
  just below Frozen everywhere.
* The M12p r0 nets (dashed) are the only curves above Frozen, by 2.7–7.2 pts per bin (largest at 0.5–1.5 s), but
  they also dip to 0.39–0.44 there.
* The deficit is concentrated where the robot must decide around a mover, and no recipe here touches it.

## 4. Exploratory diagnostics (not pre-registered)

* `analysis/diag_train_vs_val.txt` (seed 0): agreement on M12p training round 1200 (teacher-driven) / round 1242
  (student-driven) / validation:

  | net | round 1200 | round 1242 | validation |
  |---|---|---|---|
  | Frozen | 0.816 | 0.595 | 0.754 |
  | M12p ctrl r0 (1 epoch, teacher data) | 0.893 | 0.566 | **0.786** |
  | short W1 soft | 0.810 | 0.682 | 0.729 |
  | long W1 soft | 0.840 | 0.756 | 0.711 |

  * Training on the student-driven rounds is learned (round 1242 0.60 → 0.76) but **does not transfer** to fresh
    episodes; validation falls.
  * The validation drop is the same on T1-driven and SNN-driven validation states, so it is not just a state-
    distribution artefact of the β = 0.5 driver.
  * A likely cause, untested: DAgger labels on student-visited states are T1's re-plans with T1's own warm start
    and hysteresis from a trajectory it did not execute. They are noisier and less consistent across episodes, so
    longer training memorises episode-specific labels.
* `analysis/exploratory_m12p_nets.txt`: confirmation-half Δ vs Frozen (TTC < 2 s | all):

  | net | TTC < 2 s | all |
  |---|---|---|
  | ctrl r0 | +4.4 | +3.2 |
  | motion r0 | +5.3 | +3.3 |
  | ctrl r1 | +3.9 | +2.8 |
  | motion r1 | +4.5 | +2.8 |
  | ctrl final | +4.1 | +2.4 |
  | motion final | +3.6 | +2.4 |

  * The final nets showed no closed-loop gain in M12p.
  * motion r0 would pass the +5-pt mean, but it was not a candidate and was found after the fact.
  * Lesson: a +4-pt offline TTC < 2 s gain is not enough to move closed-loop outcomes, so the pre-registered
    margin of +5 pts is not conservative.

## 5. Caveats

* The validation set is a β = 0.5 mixture driven by Frozen SNN v2. Other state distributions, e.g. purely
  student-driven ones as in the M12p diagnostic (59–60 %), give other absolute levels. The ranking of recipes may
  differ too.
* "Agreement" uses T1's executed action, which includes its hysteresis. Tie-tolerant agreement is reported
  alongside.
* The grid covers fine-tuning recipes on existing data only. Untested:
  * teacher-only data with early stopping;
  * label de-noising (e.g. averaging re-plans);
  * a wider / deeper student;
  * DAgger with consistent teacher state.
* 3 training seeds; selection-half CIs are not computed (the rule uses seed means).
* The TTC is a constant-velocity, robot-bounding-circle estimate (no bounces, no robot turning).

## 6. Files

* `preregistration.json/.sha256`, `choiceA.json/.sha256`, `choice.json/.sha256`, `seed_scan.json`
* `analysis/ceiling.json`, `analysis/offline/*.json` (per-net metrics, all halves and subsets), `summary.txt`,
  `agree_vs_ttc.json`; exploratory: `diag_train_vs_val.txt`, `exploratory_m12p_nets.txt`
* `figures/fig_m12f_agree_vs_ttc.png`, `fig_m12f_grid.png`
* `logs/`: `valset.log`, `trainA_{sd,trace}_seed*.log`, `stageA.log`, `offlineA.log`, `chooseA.log`, `rss.log`,
  `m12f_choose.py.prereg_locked`
* Code (new):
  * `scripts/m12f_{valset,offline,train,choose,collect,figures,seed_scan,prereg}.py`;
  * `scripts/m12f_stage{A,B}.sh`, `scripts/m12f_rss_monitor.sh`.
* Weights (git-ignored): `assets/m12f/A/*.pt` (48 nets). Data (git-ignored): `data/m12f/valset.npz` (sha above),
  `data/m12f/cache/` (6 dataset builds, 4.4 GB; deletable).
* Debug log: `docs/debug-log/2026-12-04_m12f-dagger-overfits-onpolicy-labels.md`.

## 7. Reproduce

```bash
export OMP_NUM_THREADS=1
.venv/bin/python scripts/m12f_seed_scan.py
.venv/bin/python scripts/m12f_valset.py --episodes 300 --workers 4
OMP_NUM_THREADS=4 .venv/bin/python scripts/m12f_offline.py ceiling
OMP_NUM_THREADS=4 .venv/bin/python scripts/m12f_offline.py eval assets/snn_v2/snn_v2_seed{0,1,2}.pt
.venv/bin/python scripts/m12f_prereg.py
bash scripts/m12f_stageA.sh                  # 48 nets, offline eval, choiceA
.venv/bin/python scripts/m12f_choose.py final
OMP_NUM_THREADS=4 .venv/bin/python scripts/m12f_figures.py
```
