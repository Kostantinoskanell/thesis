# L-C — full neuromorphic stack in MuJoCo: SNN v2 navigator → velocity command → spiking Go2 walker

![four arms, same episode](figures/lc_4arms_net0_seed14000.gif)

## Question
If the frozen SNN v2 navigator drives the **spiking** L9 walker (`t2c_sp`, PopSAN T2) in place of
the MLP teacher walker it was trained and evaluated with (P2), does it still reach the goal as often?
And how much compute energy per metre does the all-spiking stack use? Two references bracket the
answer: a kinematic unicycle (perfect tracking) and the teacher walker.

## Design (pre-registered: `preregistration.json`, sha256 `937b97fe…` in `preregistration.sha256`, written 28 Nov 2026 04:23 UTC before any evaluation episode)
* World: `Go2NavEnv` (D3 arena, 10 m, 8 static + 3 moving cylinders, 32-ray LiDAR via `mj_ray`,
  60 s limit, no shift), unchanged. Navigator decides at 25 Hz, walker runs at 50 Hz (zero-order hold), physics at 250 Hz.
* Arms (same navigator, same episode list):
  **(a)** kinematic unicycle in the same MuJoCo arena; **(b)** Playground MLP teacher walker (= P2
  condition); **(c)** L9 spiking walker `t2c_sp`, float weights; **(d)** the same walker with int8 weights (`q8`).
* Navigators: frozen SNN v2 nets 0, 1, 2. Walker checkpoint `t2c_sp_s{k}` goes with navigator net k.
* Env seeds: net k uses 14000 + 1000k + i, i < 1000. That gives 3000 episodes per arm, **12000 in total**, paired by seed.
* Unit = (net, block of 25 consecutive seeds), so 120 units per arm. Unit metric = mean over the block (rates) or
  ratio of sums (energy per metre).
* Statistics (P1 protocol): paired t on unit means, Wilcoxon as a check, 95 % bootstrap CI (10 000
  resamples of units), TOST / non-inferiority by paired t, Holm within each family.

### Pre-registered criteria
| family | hypothesis | criterion |
|---|---|---|
| primary | **H1** (c) − (b) success | TOST-equivalent at ±5 pts (pre-registered expectation: equivalent) |
| primary | **H2** (c) − (a) success | non-inferior at −10 pts (one-sided paired t, and 95 % CI lower bound > −10) |
| primary | **H3** (d) − (a) success | as H2 |
| secondary (Holm) | (d) − (c) success TOST ±5; (b) − (a) success; (c) − (b) fall, collision, µJ/m, tracking xy, time to goal, path length | p after Holm |

## Results (all 12000 episodes; mean [95 % bootstrap CI over 120 units])

### Outcomes
| arm | success % | collision % (static / dynamic) | fall % | time to goal s (succ.) | path m (succ.) |
|---|---|---|---|---|---|
| (a) kinematic unicycle | **81.8** [80.5, 83.0] | 18.2 [16.9, 19.5] (1.8 / 16.4) | 0.0 | 11.39 [11.27, 11.51] | 6.00 |
| (b) MLP teacher walker | **80.9** [79.5, 82.3] | 18.5 [17.2, 19.9] (1.2 / 17.3) | 0.5 [0.3, 0.8] | 12.70 [12.57, 12.83] | 5.96 |
| (c) spiking walker, float | **75.1** [73.6, 76.5] | 22.3 [20.8, 23.7] (2.2 / 20.1) | 2.7 [2.1, 3.3] | 15.23 [15.04, 15.41] | 6.15 |
| (d) spiking walker, int8 | **75.7** [74.2, 77.2] | 20.2 [18.8, 21.6] (1.9 / 18.3) | 4.1 [3.5, 4.8] | 15.01 [14.82, 15.20] | 6.13 |

Per-net success (nets 0 / 1 / 2): a 83.5 / 80.7 / 81.1; b 82.9 / 79.8 / 80.1; c 75.6 / 75.0 / 74.6;
d 76.4 / 76.5 / 74.2. The (c) − (b) gap is −7.3 / −4.8 / −5.5 pts per net, the same sign for all three nets.
Falls per 1000 episodes: b 5 / 5 / 6, c 24 / 34 / 23, d 40 / 40 / 44. Timeouts: 1 episode in 12000
(arm a, net 0, seed 14430).
The teacher arm's 80.9 % matches the archived P2 SNN v2 success (80.9 %) on fresh seeds. That is a
consistency check: (b) is exactly the P2 condition.

### Energy (E1-v2 int8, analytical) and command tracking
| arm | nav nJ/decision | walker nJ/step | **µJ/m headline** (nav SRAM, walker regs) | nav part | walker part | µJ/m both SRAM | track xy m/s | track wz rad/s |
|---|---|---|---|---|---|---|---|---|
| (a) | 882 | 0 | **42.3** [42.0, 42.7] | 42.3 | 0.0 | 42.3 | 0 | 0 |
| (b) | 871 | 1143.2 | **170.2** [169.5, 170.9] | 47.0 | 123.2 | 170.2 | 0.126 | 0.163 |
| (c) | 877 | 32.9 | **59.2** [58.8, 59.6] | 55.0 | 4.1 | 60.4 | 0.194 | 0.365 |
| (d) | 879 | 33.0 | **58.6** [58.2, 59.0] | 54.5 | 4.1 | 59.8 | 0.193 | 0.370 |

![outcomes and energy](figures/fig_success_energy.png)

### Primary family (Holm over H1–H3)
| hypothesis | Δ pts [95 % CI] | 90 % CI (TOST) | test p | Holm p | verdict |
|---|---|---|---|---|---|
| H1 (c) − (b), TOST ±5 | **−5.9** [−7.4, −4.3] | [−7.2, −4.6] | TOST 0.86 (difference p 1.8e-11) | 0.86 | **not supported**: equivalence not shown; (c) is significantly *worse* than (b) |
| H2 (c) − (a) > −10 | −6.7 [−8.3, −5.1] | | non-inf 4.5e-05 | 8.9e-05 | **supported** (CI lower bound −8.3 > −10) |
| H3 (d) − (a) > −10 | −6.1 [−7.7, −4.5] | | non-inf 1.5e-06 | 4.5e-06 | **supported** (CI lower bound −7.7 > −10) |

### Secondary family (Holm over 8 rows)
| contrast | Δ [95 % CI] | Holm p | reading |
|---|---|---|---|
| (d) − (c) success, TOST ±5 | +0.6 [−0.8, +2.1] pts | 7.1e-08 (TOST) | **int8 ≡ float** on success |
| (b) − (a) success | −0.8 [−2.0, +0.3] pts | 0.17 | the teacher walker costs no detectable success vs perfect tracking |
| (c) − (b) fall | +2.2 [+1.5, +2.8] pts | 4.5e-09 | spiking walker falls more |
| (c) − (b) collision | +3.7 [+2.2, +5.2] pts | 9.9e-06 | and collides more (mostly with moving obstacles) |
| (c) − (b) µJ/m headline | **−111.0** [−111.5, −110.5] µJ/m (−65 %) | 8e-192 | the all-spiking stack uses ~2.9× less compute energy per metre |
| (c) − (b) tracking xy | +0.067 [+0.066, +0.068] m/s | 1.8e-135 | worse velocity tracking |
| (c) − (b) time to goal (both reached, 2079 ep.) | +2.43 [+2.35, +2.51] s | 1.4e-90 | slower |
| (c) − (b) path length (both reached) | +0.19 [+0.17, +0.21] m | 1.2e-35 | slightly longer paths |

Full tables, including the descriptive contrasts outside the families, are in `analysis.md` / `analysis.json`.

### Verdict against the pre-registration
* **H1 fails.** The pre-registered expectation (spiking walker ≡ teacher within ±5 pts) is not met.
  Swapping the teacher for the spiking walker costs **5.9 pts [4.3, 7.4]** of success. The 90 % CI
  [−7.2, −4.6] lies mostly below −5, so the deficit is credibly about the size of the margin. It is
  not "inside" the margin, but the CI also does not lie entirely outside it.
* **H2 and H3 hold.** The spiking stack, float or int8, stays within 10 pts of perfect locomotion
  (−6.7 and −6.1 pts).
* int8 weights do not change success (TOST ±5 equivalent). In an exploratory comparison, not
  pre-registered, int8 falls more: (d) − (c) fall +1.4 [+0.5, +2.4] pts, p = 0.002.
* Energy: the all-spiking stack needs 59 µJ/m against 170 µJ/m for SNN navigator + MLP walker.
  Once the walker is spiking, the navigator dominates (55 of 59 µJ/m). Because the spiking walker
  is slower, the navigator spends more decisions per metre (55 vs 47 µJ/m).
* Mechanism (exploratory): of the 349 episodes that (b) reaches and (c) fails, (c) ends 246 in a
  dynamic-obstacle collision, 40 in a static collision and 63 in a fall. Tracking error is 1.5× (xy)
  and 2.2× (yaw rate) the teacher's, and episodes take 2.4 s longer. The navigator was trained on the
  teacher's closed-loop dynamics, so a sluggish yaw response makes its evasive turns late against
  moving obstacles. This is a hypothesis, not a tested result.

![trajectories](figures/fig_trajectories.png)

Replay (pre-registered GIF episode: net 0, seed 14000): (c) reaches the goal at t = 16.04 s (401
decisions), (b) at 12.0 s, (d) at 17.08 s, and (a) collides with a moving obstacle at 4.24 s. All four
replays match the logged rows on reached / collision / kind / fell / decisions / t / path
(`replay_check.json`). I checked the frames (`figures/frames/`) and the GIF last frames by eye.
Full-stack GIF with chase camera: `figures/lc_fullstack_net0_seed14000.gif`.

## Caveats and deviations
1. **Interrupted execution and an execution-only runner deviation.** The run was done in three parts.
   Part 1 (`lc_run.py`, 8 workers, 28 Nov) ended when the whole session was OOM-killed after 4111 episodes.
   Part 2 (`lc_run.py`, resumed 3 Dec) was stopped by hand at 8567 episodes because the workers were
   again approaching OOM. Part 3 (`lc_run_gc.py`, 6 workers, 3 Dec) ran the remaining 3433 episodes
   in 310 s at ~6 GB total RSS, flat. Cause: a per-episode reference cycle (`bot.step` closure) that
   holds MuJoCo memory. `lc_run_gc.py` runs the hash-locked `lc_run.main()` unchanged and only wraps
   the task so that each worker calls `gc.collect()` after every episode. No episode logic changed,
   and no pre-registered file was edited (all 20 `code_sha256` entries re-verified). Determinism was
   checked: 96 already-logged episodes (3 nets × 8 seeds × 4 arms, including 60 trajectory rows)
   re-run through `lc_run_gc.py` are **identical on every field except `wall_s`**
   (`determinism/check.txt`). The 12000 rows are complete and unique: the exact pre-registered
   (arm, net, seed) set, no duplicates, no truncated line. Resuming is safe because every episode is
   self-contained. Details: `docs/debug-log/2026-12-03_lc-worker-memory-leak.md`.
   A first fix (`lc_run_recycle.py`, `max_tasks_per_child`) hangs on Python 3.11 and was not used.
2. The pre-registration's size rationale ("~15 min on 8 workers") was right about the compute. The
   interruptions came from memory, not time.
3. Two episodes have both `collision` and `fell` set (the robot was knocked over by a moving obstacle
   on the same tick: c net 0 seed 14627, d net 2 seed 16517). The pre-registered analysis counts them in both
   rates. That is 2 of 12000 episodes, with no effect on any conclusion.
4. Energy is an analytical E1-v2 int8 estimate (compute + memory access), not a measurement. The
   teacher walker runs in float but is priced as int8 (as in L9), which favours (b). The kinematic
   arm has no locomotion cost by construction.
5. Tracking metrics include transients after command switches. The "settled" variants are in `analysis.md`.
6. Walker k is paired with navigator k by pre-registration. The 3 nets are 3 navigator *and* 3
   walker seeds, so between-net variation mixes the two.
7. GIFs: `lc_figures.py` writes 4–5 MB GIFs. `lc_gif_compress.py` shrinks them in place to < 400 KB
   (every 2nd/3rd frame at an unchanged playback speed, downscaled, one shared 64-colour palette
   seeded with the trail colours). Under MuJoCo lighting the rendered trail colours of (a)/(c) and
   (b)/(d) look alike already in the uncompressed render. Every panel carries a text label.

## Reproduce
```bash
cd thesis
export OMP_NUM_THREADS=1
# integrity of the pre-registration and every hash-locked file
sha256sum archive/LC_full_stack/preregistration.json   # 937b97fe0413c6acaf36ee62fe61e9d75f4afb0287b03e5a06484340165bc88a
# evaluation (resumable; parts 1-2 used scripts/lc_run.py with the same arguments and --workers 8)
.venv/bin/python scripts/lc_run_gc.py --base 14000 --n 1000 --workers 6 --out archive/LC_full_stack/results/episodes.jsonl
# determinism check of the runner (re-runs 96 logged episodes into a separate file)
.venv/bin/python scripts/lc_run_gc.py --base 14000 --n 8 --nets 0,1,2 --workers 6 --out archive/LC_full_stack/determinism/rerun_episodes.jsonl
.venv/bin/python scripts/lc_determinism_check.py archive/LC_full_stack/determinism/rerun_episodes.jsonl
# pre-registered analysis -> analysis.json / analysis.md
.venv/bin/python scripts/lc_analysis.py
# figures, replays (replay_check.json), GIFs; then shrink the GIFs
MUJOCO_GL=egl .venv/bin/python scripts/lc_figures.py
.venv/bin/python scripts/lc_gif_compress.py
```
Environment: PC 2, Linux, CPython 3.11.17, MuJoCo 3.17.0. Wall time per episode is 0.32–0.52 s in a
single worker. The full evaluation takes ~18 min on 6 workers (part 3: 3433 episodes in 310 s).

## Files
| file | content |
|---|---|
| `preregistration.json`, `.sha256` | pre-registration (design, criteria, code hashes) |
| `results/episodes.jsonl` | 12000 episode rows (60 with decision-rate trajectories: seeds i < 5 per net) |
| `analysis.json`, `analysis.md` | pre-registered analysis output (`scripts/lc_analysis.py`) |
| `replay_check.json` | GIF replays vs logged rows (all match) |
| `figures/fig_trajectories.png` | net 0, seeds 14000–14002, all arms overlaid |
| `figures/fig_success_energy.png` | outcome rates with CIs + energy per metre split |
| `figures/lc_fullstack_net0_seed14000.gif` | arm (c): top-down + chase camera (304 KB) |
| `figures/lc_4arms_net0_seed14000.gif` | same episode, four arms side by side (353 KB) |
| `figures/frames/*.png` | start / mid / end frames (uncompressed) |
| `determinism/rerun_episodes.jsonl`, `check.txt` | runner determinism proof (96/96 identical) |
| `determinism/diagnostics/` | leak probe + ProcessPoolExecutor hang reproducer and their output |
| `logs/eval_run_part1_oom.log` (= `eval_run.log`), `eval_run_part2.log`, `eval_run_part3.log` | evaluation logs |
| `logs/analysis.log`, `logs/figures.log` | analysis / figure run output |
| `pilot/pilot_episodes.jsonl` | pilot (timing/smoke only, never analysed) |

Scripts: `scripts/lc_core.py`, `lc_run.py`, `lc_prereg.py` (hash-locked); `lc_run_gc.py`
(execution-only runner, 3 Dec), `lc_determinism_check.py`, `lc_analysis.py`, `lc_figures.py`,
`lc_gif_compress.py`; `lc_run_recycle.py` (failed attempt, DO NOT USE).
