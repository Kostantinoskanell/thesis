# L-C2 — Closed-loop DAgger of the spiking walker on navigator-issued command streams

![teacher | original t2c_sp | LC2, same episode](figures/lc2_3arms_net0_seed86000.gif)

_2026-12-03 · Track L-C2 · PC 2 (Linux, CPython 3.11, MuJoCo 3.17.0, RTX 5060 Ti shared with L9c) · nothing committed (the lead commits)_

## TL;DR

* **Question.** Can DAgger on the command streams the navigator actually issues close the L-C gap? In L-C
  the SNN v2 navigator + spiking walker `t2c_sp` reached the goal 5.9 pts less often than with the MLP
  teacher walker (D33 hypothesis: closed-loop distribution shift). Can it do that without losing the
  energy advantage?
* **Answer (pre-registered, sha256 `9d343dbc…`): no, the gap is not closed.**
  * Success, LC2 vs original `t2c_sp`: **+1.5 pts [+0.1, +3.0]**. The raw p is 0.044, but the Holm p is
    0.087, so **P2 is not supported**.
  * LC2 vs teacher: **−5.0 pts [−6.4, −3.6]**. TOST ±5 fails, so **P1 is not supported**.
  * Gap closure (e − c)/(b − c): 0.23 [0.02, 0.43].
  * Pre-registered verdict: **"does not help"**.
* **What did change** (secondary family, Holm, LC2 − original):
  * yaw-rate tracking error −0.061 rad/s (−17 %);
  * planar tracking error −0.025 m/s (−13 %);
  * falls −1.7 pts (3.6 → 1.9 %);
  * time to goal −0.65 s;
  * energy −3.5 µJ/m.
* **What did not change: moving-obstacle collisions** (+0.5 pts [−0.7, +1.8]). They were the main failure
  in L-C, and they still are (19.9 % vs teacher 16.5 %).
* **Energy advantage kept.** Stack 55.5 µJ/m vs 170.0 µJ/m (ratio 0.327 [0.325, 0.328]). Walker 30.4
  vs 32.9 nJ/step (ratio 0.92). int8 is TOST-equivalent to float on success (−0.7 [−2.0, +0.7]).
* **Isolated walking (L9 held-out, verdict set):** non-inferior on W1–W3. Falls 2/420 vs 0/420, upper
  bound +1.7 pts; tracking unchanged.
  * On the replication set W1 **fails**: 5/420 vs 1/420 falls, upper bound +3.6 pts.
  * All 7 LC2 falls are at fwd 0.8–1.0 m/s, faster than the navigator ever commands (0.6). This looks like
    mild forgetting outside the navigator's command range.
* **Mechanism (exploratory, contradicts the D33 story).** Per second of exposure, moving-obstacle
  collisions are as frequent for the teacher as for the spiking walkers: 1.39 / 1.40 / 1.50 per 100 s for
  b / c / e. The spiking walkers are slower (mean speed 0.40–0.42 vs 0.46 m/s), so they are exposed
  longer. LC2 cut yaw error by 17 %, and collisions did not move.
  * The likelier lever is **forward-speed tracking (time exposed)**, not yaw response.
  * In L-C the original walker took 2.4 s longer per success than the teacher; LC2 still takes 1.7 s longer.

## Progress log (EET)

| time | event |
|---|---|
| 10:0x | read the weekend prompt §4/§7/§8, the L-C, L9 and L9b READMEs, D31, D33, `lc_core.py`, `lc_run(_gc).py`, `l9_collect/distill/final_train`, `l9_stats`, `lc_analysis`, and the env / walker code |
| 10:2x | `lc2_core.py` (additive wrapper: sets `lc_core.WALKER_CKPT` per episode, optional recording adapter, `gc.collect()` per episode). **Parity:** 4 logged L-C rows (arms b, c, d; nets 0–2) are reproduced on every field except `wall_s`, with and without recording |
| 10:30 | pilot collection (env seeds 89900–89939, original walker s0): 40 rollouts in 12 s on 4 workers. **Diagnostic:** student–teacher action MSE is 0.0425 on navigator-driven states vs 0.0175 on the walker's own L9 DAgger round (2.4×). 1-epoch training smoke test: 46 s/epoch, 4.0 GB RSS |
| 10:34 | **pre-registration frozen**, `preregistration.json` sha256 `9d343dbc2a10cd6ed0895eade3c9bf601e2622532a2e2dc915765e9f7303485d` (recipe, seeds, arms, N, criteria, verdict rules, prediction, analysis code + 36 file hashes), before any final-recipe rollout or evaluation episode |
| 10:35–11:58 | training pipeline, seeds 0 → 1 → 2 (R1 collect ~3–4 min, train ~10 min; R2 collect ~3 min, train ~11 min) |
| 10:52–14:42 | agent session cut by an API usage limit; the nohup'd driver finished alone. Resume audit: `docs/debug-log/2026-12-03_lc2-session-cut-resume.md` |
| 14:44–15:15 | prereg hash + code hashes re-verified; evaluation of 12000 episodes (31 min, 4 workers, ~4 GB RSS flat); walking sets (1 min); analyses; figures; GIFs; replay check |

## Design (pre-registered)

**Recipe** (`scripts/lc2_train.sh`; the walker training seed k goes with navigator net k):

1. **R1.**
   * Run the full stack (`lc_core.run_episode` unchanged: frozen SNN v2 net k → `t2c_sp_s{k}`, D3 arena, no
     shift) on env seeds 80000 + 1000k + i, i < 1000.
   * The student always acts (β = 0).
   * Record every 50 Hz walker observation and label it with the Playground MLP teacher on the float64
     obs, as `l9_collect.py` does.
   * Fine-tune `t2c_sp_s{k}` on U + `own_t2c_sp_s{k}` + R1.
2. **R2.** Repeat the rollouts with the R1 walker (seeds 83000+), then fine-tune on U + own + R1 + R2.
   Final walker = R2 (final iterate, no selection).
3. **Fine-tune settings.** `l9_distill.py` unchanged, i.e. L9's stage-C recipe:
   * T 2, carried state, λ 0.3 hidden + 0.3 encoder;
   * 10 epochs, cosine lr 5e-4 → 5e-5;
   * windows 32 / burn-in 8, 32 windows per batch.
   * U = the L9 union (2.56 M states). Each round adds 0.67–0.71 M navigator-driven states.
4. **No hyper-parameter was chosen** (everything comes from L9), so no selection set was needed.

**Evaluation.**
* Arms: (b) teacher, (c) original `t2c_sp`, (e) LC2 float, (f) LC2 int8.
* Episodes: 3 nets × 1000 fresh env seeds (86000 + 1000k + i) = **12000 episodes**, paired by env seed.
* Units: (net, block of 25 seeds) = 120 per arm.
* N: from L-C's unit-level SD of paired success differences (8.2–8.6 pts). TOST ±5 power is 0.98 at a
  true −2 pts; the MDE for (e) − (c) is 2.3 pts at 80 % power and α 0.025.
* Runner: `scripts/lc2_run.py` → `lc2_core.run_episode2`. Hash-locked L-C files are untouched; there is a
  per-episode `gc.collect()` for the D33 leak.

**Criteria.**

| family | id | criterion |
|---|---|---|
| primary (Holm ×2) | P1 | (e) − (b) success TOST ±5 |
| | P2 | (e) − (c) success > 0 (two-sided paired t) |
| energy gate | E1 | stack µJ/m (e)/(b), CI upper < 0.5 |
| | E2 | walker nJ/step (e)/(c), CI upper ≤ 1.25 |
| walking non-inferiority (L9 held-out = verdict; heldout_b = replication) | W1 / W2 / W3 | LC2 − t2c_sp falls ≤ +2 pts / planar err ≤ +0.010 m/s / yaw err ≤ +0.010 rad/s (upper 95 % hierarchical-bootstrap CI) |
| secondary (Holm ×9) | | (e)−(c) dynamic / static collision, fall, yaw / planar tracking, µJ/m, time to goal; (e)−(b) dynamic collision; (f)−(e) success TOST ±5 |

Verdict rules:
* **closes the gap** = P1 ∧ E1 ∧ W1–3;
* **reduces the gap** = P2 ∧ E1 ∧ W1–3, without P1;
* **does not help** = no P2.

Pre-stated prediction: P2 positive and modest (+1 to +3 pts); P1 probably not supported.

## Results

### Training-side rollouts (training seeds, descriptive only)

| seed | R1 rollouts (original walker): reached / coll. / falls of 1000 | action MSE | R2 rollouts (R1 walker) | action MSE |
|---|---|---|---|---|
| 0 | 755 / 202 / 44 | 0.0429 | 793 / 185 / 21 | 0.0344 |
| 1 | 770 / 212 / 18 | 0.0418 | 770 / 212 / 18 | 0.0337 |
| 2 | 775 / 197 / 28 | 0.0431 | 792 / 196 / 12 | 0.0345 |

* One DAgger round cut the action error at navigator-visited states by ~20 %. The L9 val-MSE is ~0.019.
* Final val-MSE (validation including navigator data): R1 0.0225–0.0227, R2 0.0243–0.0259.
* The seed-1 counts are identical in R1 and R2 by coincidence. They are distinct runs; see the debug-log.

![rounds](figures/fig_dagger_rounds.png)

### Full stack (12000 episodes; mean [95 % bootstrap CI over 120 units])

| arm | success % | collision % (static / moving) | fall % | time to goal s | µJ/m | walker nJ/step | track xy m/s | track wz rad/s |
|---|---|---|---|---|---|---|---|---|
| (b) MLP teacher | **81.4** [80.0, 82.8] | 18.0 (1.4 / 16.5) | 0.6 [0.3, 0.9] | 12.67 | 170.0 [169.4, 170.6] | 1143.2 | 0.127 | 0.163 |
| (c) original t2c_sp, float | **74.9** [73.4, 76.3] | 21.6 (2.2 / 19.3) | 3.6 [2.9, 4.3] | 15.05 | 59.0 [58.6, 59.4] | 32.9 | 0.194 | 0.366 |
| (e) **LC2, float** | **76.4** [75.0, 77.9] | 21.8 (1.9 / 19.9) | 1.9 [1.5, 2.3] | 14.40 | 55.5 [55.1, 55.9] | 30.4 | 0.170 | 0.305 |
| (f) LC2, int8 | **75.8** [74.4, 77.1] | 21.9 (2.2 / 19.7) | 2.3 [1.9, 2.8] | 14.69 | 56.5 [56.2, 56.9] | 30.5 | 0.174 | 0.307 |

* Per-net success (nets 0 / 1 / 2):
  * b: 82.0 / 81.1 / 81.2;
  * c: 74.8 / 74.5 / 75.4;
  * e: 78.1 / 74.6 / 76.6;
  * f: 77.4 / 74.5 / 75.4.
* The LC2 gain is carried mostly by net/seed 0 (+3.3); seed 1 shows +0.1.
* **Replication of L-C on fresh seeds:** c − b = −6.5 [−7.8, −5.2] pts (L-C: −5.9). The teacher's
  81.4 % matches 80.9 %.
* Settled tracking (command unchanged ≥ 0.5 s), yaw / planar:
  * b: 0.133 / 0.107;
  * c: 0.290 / 0.175;
  * e: 0.235 / 0.150.

![outcomes and energy](figures/fig_outcomes_energy.png)

**Primary family (Holm over P1, P2)**

| hypothesis | Δ pts [95 % CI] | test p | Holm p | verdict |
|---|---|---|---|---|
| P1 (e) − (b), TOST ±5 | **−5.0** [−6.4, −3.6]; 90 % CI [−6.2, −3.8] | TOST 0.50 (difference p 2.9e-10) | 0.50 | **not supported**: LC2 is still significantly worse than the teacher |
| P2 (e) − (c) | **+1.5** [+0.1, +3.0] | paired t 0.044 (Wilcoxon 0.056) | **0.087** | **not supported** |

* Gap closure: 0.23 [0.02, 0.43].
* The observed +1.5 pts is below the design's MDE (2.3 pts). The study was powered for a ≥ 40 % closure;
  the effect, if real, is about 20 %.

**Energy gate:**
* E1: (e)/(b) = 0.327 [0.325, 0.328] **holds**.
* E2: (e)/(c) walker = 0.923 [0.918, 0.929] **holds**: LC2 fires slightly less (hidden 3.41 vs 3.59 %,
  encoder 2.29 vs 2.62 %).
* Stack (e)/(c) = 0.941: shorter episodes mean fewer navigator decisions per metre.

**Secondary family (Holm over 9)**

| contrast | Δ [95 % CI] | Holm p |
|---|---|---|
| (e)−(c) moving-obstacle collision | +0.5 [−0.7, +1.8] pts | 0.58 |
| (e)−(c) static collision | −0.3 [−0.9, +0.3] pts | 0.58 |
| (e)−(c) fall | **−1.7 [−2.4, −0.9] pts** | 1.4e-4 |
| (e)−(c) yaw-rate tracking | **−0.061 [−0.064, −0.059] rad/s** | 1.5e-78 |
| (e)−(c) planar tracking | **−0.025 [−0.026, −0.024] m/s** | 8.2e-71 |
| (e)−(c) µJ/m | −3.46 [−3.65, −3.28] | 1.7e-65 |
| (e)−(c) time to goal (both reach) | −0.65 [−0.72, −0.57] s | 2.0e-30 |
| (e)−(b) moving-obstacle collision | **+3.3 [+2.0, +4.6] pts** | 6.4e-6 |
| (f)−(e) success, TOST ±5 | −0.7 [−2.0, +0.7] pts | 8.5e-9 (**≡**) |

**Episode concordance:**
* LC2 vs the original walker: 261 episodes rescued vs 215 lost.
  * Rescued from moving-obstacle collisions: 143. Newly lost to them: 136, i.e. a churn with no net effect.
  * Falls: 78 rescued, 45 new.
* LC2 vs the teacher: 301 episodes lost, of which 220 are moving-obstacle collisions, 34 static and 47 falls.

**Exploratory (chosen after seeing the results): collision hazard per unit of exposure**

| arm | moving-obstacle collisions per 100 s in the arena | per 100 m walked | mean speed m/s |
|---|---|---|---|
| (b) teacher | 1.39 | 2.99 | 0.464 |
| (c) original | 1.40 | 3.52 | 0.399 |
| (e) LC2 | 1.50 | 3.60 | 0.418 |
| (f) LC2 int8 | 1.46 | 3.55 | 0.410 |

* The per-second hazard is about the same with and without the teacher. The spiking walkers lose to
  moving obstacles because they are **slower and therefore exposed longer**, not (visibly) because they
  turn late.
* This is a crude Poisson-style normalisation (no hazard model, no CI), and it is post hoc.

![tracking](figures/fig_tracking.png)

### Isolated walking (L9 held-out = verdict set; L9b heldout_b = replication)

| set | criterion | t2c_sp | LC2 | Δ [95 % CI] | margin | holds |
|---|---|---|---|---|---|---|
| L9 held-out | W1 falls | 0/420 | 2/420 | +0.5 [0.0, +1.7] pts | +2 | yes |
| | W2 planar err | 0.1287 | 0.1306 | +0.0019 [−0.0034, +0.0070] | +0.010 | yes |
| | W3 yaw err | 0.1318 | 0.1349 | +0.0032 [−0.0005, +0.0069] | +0.010 | yes |
| heldout_b | W1 falls | 1/420 | 5/420 | +1.0 [−1.0, +3.6] pts | +2 | **no** |
| | W2 planar err | 0.1289 | 0.1300 | +0.0011 [−0.0034, +0.0050] | +0.010 | yes |
| | W3 yaw err | 0.1309 | 0.1347 | +0.0038 [+0.0004, +0.0071] | +0.010 | yes |

* LC2 falls: fwd 1.0 (6 falls) and fwd 0.8 (1 fall). The original walker's single fall is at fwd 0.8.
* int8 nJ/step on held-out: t2c_sp 25.8 / 27.0 / 26.0, LC2 27.5 / 26.4 / 26.4.
* The isolated-walking tracking errors are **unchanged** (vs the teacher, LC2 is +0.048 planar and +0.076
  yaw; the original is +0.046 / +0.073). So the 17 % yaw improvement in the stack is specific to
  navigator command streams. In that narrow sense the distribution-shift hypothesis is right.

### Verdict against the pre-registration
* **P1 not supported, P2 not supported** (Holm p 0.087), so the rule gives **"does not help"**.
* E1 and E2 hold. W1–W3 hold on the verdict set, but W1 fails on replication (falls at speeds the
  navigator never commands).
* The prediction ("P2 +1 to +3, P1 fails") was right on the size of the effect. With the pre-registered
  Holm correction, the effect is not significant.

### Checked by eye
* `figures/frames/chase_strip.png` (8 chase-camera frames over the GIF episode): the robot stands upright
  at 0.29 m, all four legs change configuration between frames, it steers around the cylinders and
  reaches the green goal.
* `3arms_{start,mid,end}.png`: all three arms reach the goal; teacher 18.76 s, original 22.84 s, LC2 21.60 s.
* Every replay matches its logged row on reached / collision / kind / fell / decisions / t / path
  (`replay_check.json`, 4/4). The GIFs are 282 and 285 KB after compression.
* All three figures were checked against `analysis_fullstack.json` / `analysis_walk.json`.

![full stack LC2](figures/lc2_fullstack_net0_seed86000.gif)

## Caveats
1. **3 training seeds.** Each walker seed is confounded with a navigator net (pre-registered, as in L-C).
   Between-seed spread is large: the success gain is +3.3 / +0.1 / +1.2 for seeds 0 / 1 / 2.
2. **Only one recipe was tested:** 2 rounds, L9 stage-C settings, aggregated with U, no reweighting.
   * A larger navigator share, more rounds, or a lower learning rate might do more. Nothing here rules
     that out.
   * The negative is about *this* recipe at 2 × ~0.7 M navigator states.
3. **The mechanism claim is exploratory** (per-second hazard, post hoc). It would need a pre-registered
   test, e.g. a teacher arm slowed down to the spiking walker's speed.
4. **Tracking includes transients** after command switches. The settled variants show the same direction.
5. **Energy is analytical** (E1-v2 int8, L-C accounting). The teacher is priced as int8 although it runs
   in float, which favours (b).
6. **Execution.** No deviation from the pre-registration. The session interruption (debug-log) cost no
   rerun, and hashes were re-verified before the evaluation. `lc2_figures.py` and `lc2_gif_compress.py`
   were written after the freeze; they are output scripts and do not touch the analysis.

## Reproduce
```bash
cd thesis; export OMP_NUM_THREADS=1; PY=.venv/bin/python
cd archive/LC2_closed_loop_dagger && sha256sum -c preregistration.sha256 && cd ../..   # 9d343dbc…
# pilot (smoke only) + pre-registration (refuses to overwrite)
$PY scripts/lc2_collect.py --pilot --walker data/l9_final/t2c_sp_s{k}.pt --net 0 --base 89900 --n 40 --workers 4 \
    --out data/lc2_data/pilot_s0.npz --rows archive/LC2_closed_loop_dagger/pilot/pilot_collect_s0.jsonl
$PY scripts/lc2_prereg.py
# training (R1/R2 collect + fine-tune per seed; ~85 min total)
for k in 0 1 2; do bash scripts/lc2_train.sh $k; done
# evaluation (12000 episodes, ~31 min on 4 workers; resumable)
$PY scripts/lc2_run.py --base 86000 --n 1000 --workers 4 --out archive/LC2_closed_loop_dagger/results/episodes.jsonl
# isolated walking sets
S="--spec teacher=teacher"; for k in 0 1 2; do S="$S --spec t2c_sp_s$k=data/l9_final/t2c_sp_s$k.pt --spec lc2_s$k=data/lc2_final/lc2_s$k.pt"; done
$PY scripts/l9b_walktest.py --set heldout   $S --workers 4 --out archive/LC2_closed_loop_dagger/results/walk/walk_heldout.json
$PY scripts/l9b_walktest.py --set heldout_b $S --workers 4 --out archive/LC2_closed_loop_dagger/results/walk/walk_heldout_b.json
# pre-registered analyses, figures, GIFs
$PY scripts/lc2_analysis.py fullstack; $PY scripts/lc2_analysis.py walk
MUJOCO_GL=egl $PY scripts/lc2_figures.py; $PY scripts/lc2_gif_compress.py
```

## Files
| file | content |
|---|---|
| `preregistration.json`, `.sha256` | pre-registration (sha256 `9d343dbc…`) |
| `results/episodes.jsonl` | 12000 evaluation rows (4 arms × 3 nets × 1000 seeds; 60 with trajectories) |
| `results/collect/r{1,2}_s{k}.jsonl` | 6000 training-side rollout rows (descriptive) |
| `results/walk/walk_{heldout,heldout_b}.json` | per-episode walking tests (teacher, t2c_sp_s0–2, lc2_s0–2) |
| `analysis_fullstack.{json,md}`, `analysis_walk.{json,md}` | pre-registered analyses |
| `replay_check.json` | GIF replays vs logged rows (4/4 match) |
| `figures/` | `fig_outcomes_energy.png`, `fig_tracking.png`, `fig_dagger_rounds.png`, 2 GIFs, `frames/` |
| `logs/` | `train/` (progress, collection and training logs), `eval_run.log`, `walk_eval.log`, analysis and figure logs |
| `pilot/pilot_collect_s0.jsonl` | pilot rollouts (never analysed) |

Scripts (new, additive): `scripts/lc2_core.py`, `lc2_collect.py`, `lc2_train.sh`, `lc2_run.py`,
`lc2_analysis.py`, `lc2_prereg.py` (all hash-locked), `lc2_figures.py`, `lc2_gif_compress.py`.

Data (git-ignored):
* `data/lc2_data/` (pilot, r1/r2 × 3 seeds, ~800 MB);
* `data/lc2_ckpt/` (R1 walkers);
* `data/lc2_final/lc2_s{0,1,2}.pt` (final walkers).

Debug-log: `docs/debug-log/2026-12-03_lc2-session-cut-resume.md`.
