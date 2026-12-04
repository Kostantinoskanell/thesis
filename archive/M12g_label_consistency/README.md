# M12g — Consistent T1 labels + early stopping (offline; target not met, no closed loop)

_2026-12-04 12:15 → 14:30 EET · follow-up of M12f / D40 amendment · PC 2 (Linux, MuJoCo 3.17.0, Python 3.11.17) ·
≤ 4 own CPU processes (one 1-s pytest overlapped the 4 relabel workers; disclosed) · peak RSS of all M12g processes
5.4 GB (`logs/rss.log`), GPU ≤ 3.6 GB, about **20 GPU-minutes** (budget 2 h) · nothing committed._

**Why.** M12f found that fine-tuning on M12p's student-driven DAgger rounds *lowers* agreement with T1 on a fresh
validation set. The proposed cause was inconsistent DAgger labels: T1 labelled student-visited states while keeping
its own hysteresis and warm-start state from actions the robot never executed. The proposed lever was consistent
labels + early stopping. Target from the D40 amendment: **≥ +10 pts agreement at TTC < 2 s** on the confirmation
half before any closed-loop test.

## TL;DR

1. **Step 0: the inconsistency is real** (`analysis/step0.json`).
   * The replay is exact: 400 / 400 episodes reproduce M12p's observations and labels bit for bit (all 2,400
     episodes in the end).
   * The criterion was written before the 2-round result: ≥ 5 % of states, `logs/step0_criterion.txt`.
   * On rounds 1211 + 1241 (118,539 states) the M12p label differs from a T1 re-plan with **identical random
     candidates** but with its state following the executed action on **13.0 %** of states (other 10 rounds:
     11.9 %). This difference is due only to the inconsistent state.
   * It is as large as T1's random-candidate noise (two consistent re-plans with different candidates differ on
     13.3 %).
   * It is concentrated in **near-ties** (Δq < 0.05: 31 %). In critical states (some action collides) it is
     7 %.
2. **Step 1 (pre-registered, sha `724b9d60…d8c4`, 12:39:17, before any training).**
   * Design: 8 cells × 3 seeds:
     * input sd / trace;
     * D1 = teacher-driven data only (T2 rounds 0–9 + M12p round 1200);
     * D2 = + the 12 student-driven rounds, with labels L0 (original), La (consistent) or Lb (average of 3
       consistent re-plans);
     * early stopping on 10 % held-out *episodes* of the cell's own mover rounds, never the validation set.
   * **Mechanical choice: sd D1** (teacher data only, early-stopped). Confirmation half vs Frozen:
     **+4.0 pts at TTC < 2 s** (+4.1 / +3.5 / +4.4 by seed) and +2.8 pts overall.
   * **The +10-pt target is not met, so there is no closed loop.**
3. **Effects** (confirmation half, TTC < 2 s, seed means; pre-registered descriptive contrasts):
   * **Consistent labels help:** La − L0 = **+3.8 pts** (sd: +3.7 / +4.0 / +3.5; trace: +3.3 / +4.6 / +3.6).
     Averaging (Lb − L0) gives +3.2 (sd) / +2.2 (trace), no better than (a).
   * **Student-driven DAgger data still hurts:** D2-L0 − D1 = **−6.0 / −6.1 pts**. Even with consistent labels,
     D2-La − D1 = −2.2 / −2.3 pts, so consistency removes about 60 % of the DAgger harm but not all of it.
   * **The trace does not matter:** trace − sd = +0.5 (D1), +0.4 (L0), +0.4 (La), −0.6 (Lb) pts.
   * **Secondary metric** (agreement with *consistent* validation labels, so the metric does not favour the old
     labelling): same ranking. D1 0.526 > D2-La 0.498 > D2-Lb 0.491 > Frozen 0.486 > D2-L0 0.456 at TTC < 2 s
     (sd).
4. **Reading.**
   * The labelling bug was real and fixing it is worth about +4 pts at TTC < 2 s.
   * The best offline student is still only +4 pts above Frozen. That matches M12p's early-stopped r0 nets, which
     were equal to Frozen closed loop.
   * In the 0.5–1.5 s TTC bins every student stays at 0.31–0.42 agreement, against T1's 0.89.
   * This architecture and this data do not fit T1's near-collision decisions. Label hygiene does not close it.
     The remaining levers are capacity, data focused on near-collision states, or a different expert signal
     (README §5).
5. **Housekeeping.** `data/m12f/cache` (4.4 GB) was **kept, not deleted**: M12g trains from it (its 6 files are
   hashed in the prereg). It is regenerable and can be deleted now.

![agreement vs TTC](figures/fig_m12g_agree_vs_ttc.png)
![cells](figures/fig_m12g_cells.png)

## 1. Design

| item | value |
|---|---|
| consistent teacher | `src/nmc/controllers/mpc_teacher_consistent.py`: `ConsistentMPCTeacher` records the best sequence for each first action; `commit(a_exec)` sets the hysteresis action and the warm-start plan from the **executed** action. When T1 drives it is identical to `MPCTeacher` (`tests/test_m12g_consistent.py`, 2/2) |
| relabelling | `scripts/m12g_relabel.py`: exact replay of each M12p student-driven episode (env seed, sampled world, student checkpoint; β = 0, so the trajectory depends only on env + student). Per decision: the original labeller (must reproduce the stored label and q), `cons0` (same seed = same random candidates), `cons1`, `cons2` (other seeds). Variant (a) = cons0 → `data/m12p/round<rid+2000>.npz`; (b) = argmin of the mean q of cons0–2 → `round<rid+3000>.npz` |
| validation | M12f's fixed set (`data/m12f/valset.npz`, sha `24089027…`). **Primary metric unchanged** (stored labels). Secondary = consistent labels of the same states (`scripts/m12g_valset_relabel.py`, exact replay 300/300) |
| cells | sd / trace × {D1, D2-L0, D2-La, D2-Lb} × 3 seeds. Warm start SNN v2 / zero-init trace; cosine lr 2e-4 over 8 epochs; KL(T = 0.5) + 0.1 CE; batch 512; **best of epochs 1–8 by held-out-episode agreement** (10 % of the episodes of every mover round in the cell, rng 777 + s); `scripts/m12g_train.py` on M12f's cached dataset build (only labels swapped; row order asserted) |
| selection / target | `scripts/m12g_choose.py`: best admissible cell on the selection half (TTC < 2 s; overall ≥ Frozen − 1 pt). Target on the confirmation half: mean Δ_TTC<2 s ≥ +10 pts, > 0 on all seeds, overall ≥ −1 pt |
| not run | near-collision augmentation (optional in the brief); a wider student |

## 2. Hashes, timing

| item | value |
|---|---|
| step 0 | relabel of rounds 1211 + 1241, 12:25–12:38 (4 workers, 13 min); criterion file 12:27:38 |
| prereg | `preregistration.json` sha256 **`724b9d60…d8c4`**, 12:39:17 (31 files incl. the validation set and the 6 cache files; all unchanged at the end) |
| rest of relabel | 10 rounds, 2,000 episodes, 12:39–13:47 (replay 2,000 / 2,000 bit-identical) |
| validation relabel | 13:47–14:00, 300 / 300 replays bit-identical |
| training | 24 nets, ≈ 14:00–14:08 (two lanes), 15.2 GPU-min of epochs (+ held-out evals) |
| choice | `choice.json` sha256 `06daae6c…ad31`, 14:09:04: chosen sd D1, target_met = false, closed_loop = false |
| seeds | no new env seeds (all M12g episodes are exact replays of M12p / M12f episodes) |

## 3. Results

**Label agreement** (`analysis/step0.json`, `relabel_all_rounds.txt`, `ceiling_cons.json`):

| comparison (student-driven DAgger states, rounds 1211 + 1241) | all | critical | near-tie |
|---|---|---|---|
| M12p label vs consistent, same candidates (state only) | **13.0 %** | 7.0 % | 30.7 % |
| consistent vs consistent, other candidates (sampling noise) | 13.3 % | 9.6 % | 15.9 % |
| M12p label vs averaged consistent label | 12.3 % | 9.1 % | 28.2 % |

On the validation set (half T1-driven), the stored labels agree with the consistent re-plan on 95.9 % of states
(TTC < 2 s: 91.9 %). The rate is the same on T1-driven and SNN-driven steps (96.0 / 95.8 %): there the stored T1
labeller and its state were partly consistent already.

**Cells** (confirmation half; agreement with the stored labels: TTC < 2 s / all | secondary, agreement with the
consistent label cons0 at TTC < 2 s; seed means):

| cell | sd | trace |
|---|---|---|
| Frozen SNN v2 | 0.437 / 0.757 \| 0.486 | — |
| D1 teacher data, early-stopped | **0.477 / 0.784 \| 0.526** | 0.482 / 0.785 \| 0.531 |
| D2-L0 + DAgger, original labels | 0.417 / 0.731 \| 0.456 | 0.421 / 0.727 \| 0.456 |
| D2-La + DAgger, consistent | 0.455 / 0.765 \| 0.498 | 0.459 / 0.763 \| 0.502 |
| D2-Lb + DAgger, averaged | 0.449 / 0.759 \| 0.491 | 0.443 / 0.752 \| 0.480 |

**Selection half** (the rule): M_sel = 0.5175 (sd D1), 0.5137 (trace D1), 0.479 / 0.477 (La), 0.467 / 0.466 (Lb),
0.441 / 0.437 (L0); Frozen 0.475. The inadmissible cells are both L0 cells and trace Lb.

**Selected epochs:** D1 1–4; D2-La 3–7; D2-Lb 6–8; D2-L0 always 8.
* The held-out DAgger episodes keep improving with training while the validation set gets worse: held-out
  episodes from the same chains behave like training data.
* So early stopping only helps when the training data is itself consistent (D1, La).

**Figures** (I looked at both).
* `fig_m12g_agree_vs_ttc.png`: D1 lies above Frozen in every TTC bin, most at 0.5–1.5 s (0.40–0.41 vs 0.36). D2-L0
  is below Frozen everywhere. La / Lb sit on or just above Frozen. All are far below T1's 0.82–0.92.
* `fig_m12g_cells.png`: the D1 bars at +4.0 / +4.5 pts with all seeds positive; nothing near the +10-pt line.

## 4. Caveats

* Offline only: no closed-loop evidence for any M12g net. M12p's r0 nets, at a similar offline level (+4–5 pts),
  were not better closed loop.
* The validation set is M12f's β = 0.5 mixture. Its labels are partly inconsistent too (95.9 % agree with
  consistent re-plans), so the secondary metric is reported, and it gives the same ranking.
* The trace − sd differences are within ±0.6 pts and noisy. A trace D1 net is +4.5 on the confirmation half but
  lost the selection-half comparison (0.5137 vs 0.5175).
* Early stopping uses held-out episodes from the same DAgger chains. For L0 it never stopped (epoch 8), so the
  harm of inconsistent data is not prevented by this split.
* 3 training seeds; no CIs beyond per-seed values.

## 5. What would be next (not run; for the D40 amendment)

* **Capacity:** a wider student (e.g. 1024-1024 or 3 layers). The int8 / energy cost is 2–4× the layer-2 synapses.
* **Data:** teacher-driven near-collision episodes. T1 drives (labels consistent by construction) from student-like
  perturbed states, i.e. DART-style noise injection instead of student-driven DAgger, so that consistency holds
  without relabelling.
* **Signal:** distil T1's per-action cost differences (regression on q) instead of a temperature-0.5 softmax,
  which is flat in near-ties.

## 6. Files

* `preregistration.json/.sha256`, `choice.json/.sha256`, `logs/step0_criterion.txt`
* `analysis/step0.json`, `relabel_all_rounds.txt`, `ceiling_cons.json`, `summary.txt`, `agree_vs_ttc.json`,
  `offline/*.json` (25 nets: primary + secondary metrics)
* `figures/fig_m12g_agree_vs_ttc.png`, `fig_m12g_cells.png`
* `logs/`: `relabel_step0.log`, `relabel_rest.log`, `valset_relabel.log`, `train_{sd,trace}_seed*.log` (per-epoch
  held-out agreement), `offline.log`, `choose.log`, `ceiling_cons.log`, `pipeline.log`, `rss.log`
* Code (new):
  * `src/nmc/controllers/mpc_teacher_consistent.py`;
  * `scripts/m12g_{relabel,valset_relabel,step0,train,offline,choose,figures,prereg}.py`;
  * `scripts/m12g_pipeline.sh`, `scripts/m12g_rss_monitor.sh`;
  * `tests/test_m12g_consistent.py`.
* Data (git-ignored):
  * `data/m12g/relabel_round*.npz`, `valset_cons.npz`;
  * label-variant rounds `data/m12p/round{3211…3262, 4211…4262}.npz` (263 MB incl. weights);
  * weights `assets/m12g/*.pt` (24 nets).
* No debug-log entry: no new problem arose. The Step 0 result confirms M12f's hypothesis, which is already logged
  (`docs/debug-log/2026-12-04_m12f-dagger-overfits-onpolicy-labels.md`).

## 7. Reproduce

```bash
export OMP_NUM_THREADS=1
.venv/bin/python scripts/m12g_relabel.py --rids 1211,1241 --workers 4 && .venv/bin/python scripts/m12g_step0.py
.venv/bin/python scripts/m12g_prereg.py
bash scripts/m12g_pipeline.sh     # remaining relabel, valset relabel, 24 nets, offline eval, choice
OMP_NUM_THREADS=4 .venv/bin/python scripts/m12g_figures.py
.venv/bin/python -m pytest -q tests/test_m12g_consistent.py
```
