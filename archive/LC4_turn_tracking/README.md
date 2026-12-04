# L-C4: turn-rate tracking of the spiking walker at navigator commands

![teacher | t2c_sp | LC2 | LC4, same episode](figures/lc4_4arms_improve_net0_seed103011.gif)

_2026-12-04 · Track L-C4 · PC 2 (Linux, CPython 3.11, MuJoCo 3.17.0, RTX 5060 Ti; machine shared with D-A2 amendment 3) · nothing committed (the lead commits)_

## TL;DR

* **Question.** L-C3 proposed yaw-rate tracking at navigator commands as the next lever. Is the yaw deficit real in
  the stack? If so, does fixing it close the success gap to the teacher?
* **Step 0 (pre-registered threshold D ≥ 0.15): the in-stack yaw deficit is real → CONTINUE.**
  * Yaw rate toward the commanded side during turns:

    | walker | yaw toward command (rad/s) | deficit D vs teacher [95 % CI] |
    |---|---|---|
    | teacher | 1.03 | – |
    | t2c_sp | 0.81 | 0.21 [0.20, 0.23] |
    | LC2 | 0.74 | 0.28 [0.27, 0.30] |

  * The deficit is mostly **onset lag**, measured as yaw at ticks 0–1 and 2–4 after a turn command (in rad/s):
    * teacher 0.54 / 1.05;
    * t2c_sp 0.28 / 0.59;
    * LC2 0.22 / 0.55.

    The spiking walkers reach steady state only after 5–9 ticks (100–180 ms). LC2 also has a lower steady state
    (≈ 1.00 vs 1.13).
  * Turn-time forward speed is **not** too high in the stack: teacher 0.284, t2c_sp 0.262, LC2 0.282 m/s (commanded
    0.3). This **corrects the L-C3 reading** from the isolated command-chain test ("the spiking walkers do not slow
    down in turns"): that holds in isolation, not in the stack.
* **Step 1. Candidates:**
  * Y1a / Y1b: PPO on real replayed navigator command streams, with a yaw-error reward and fall penalty 10;
  * Y2: yaw-weighted DAgger.

  The **fall guard was fixed in advance and made reasonable**: no more falls than the deployed original walker
  t2c_sp. It replaces L-C3's "LC2 + 1 pt" guard.
  * The rule picked **Y2**. It is the largest yaw gain and the only candidate that cut onset lag.
  * Both PPO variants improved steady-state yaw only. They mostly sped up and fell slightly more than t2c_sp
    (3.1 / 3.4 vs 2.7 %).
* **Step 2 (pre-registered, 15000 episodes on fresh seeds).** The manipulation worked, but success did not move.
  * Turn yaw for LC4: **+0.130 [+0.123, +0.139] rad/s vs LC2**. Onset at ticks 2–4 improved by +0.31 rad/s
    (0.87 vs 0.56).
  * **P1 LC4 − LC2 success: −0.9 [−2.4, +0.5] pts** (Holm p = 0.29), not supported.
  * **P2 LC4 vs teacher: −4.2 [−5.6, −2.8]**. TOST ±5 is not passed (90 % CI [−5.4, −3.0]; Holm p = 0.29).
  * **Verdict: "does not improve on LC2".**
  * What changed:
    * static collisions −0.6 pts;
    * falls −0.4 pts;
    * moving collisions **+2.0 pts** (20.1 vs 18.1 %).

    LC4 is slower than LC2: 0.396 vs 0.417 m/s, forward vx 0.423 vs 0.450, time to goal +0.6 s. Its per-second
    moving hazard is not lower (1.46 vs 1.37 per 100 s).
* **Reading.** Better turning traded against lost forward speed and gave nothing net. Together with L-C3 (speed
  alone: also nothing net), no single-axis tracking fix of the distilled PopSAN walker closed the gap.
  * LC4 still sits 0.16 rad/s below the teacher in turns. Its onset (0.35 rad/s in the first tick) remains well
    behind the teacher's 0.53.
  * The remaining lag looks architectural (carried LIF state, T = 2), not a data or reward problem. This is a
    hypothesis, not tested here.
* **Speed-matched teacher (reused from L-C3, s = 0.874).** −1.0 [−2.3, +0.3] pts vs the teacher (secondary, n.s.;
  L-C3 found −2.1). Same direction, smaller.
* **Energy.** LC4 uses 58.7 µJ/m (LC2 55.6). The walker runs at 29.2 nJ/step (−1.2 vs LC2); the stack costs a little
  more per metre because LC4 is slower.

## Progress log (EET, 4 Dec)

| time | event |
|---|---|
| 14:05–14:15 | `lc4_core.py`: in-stack turn recorder (class-level wrap of `Go2RLWalker.step` for one episode) + `lc4_run.py`. **Parity: 48/48** archived L-C3 / L-C rows identical on every archived field except `wall_s` |
| 14:16:09 | **step-0 pre-registration** frozen (sha256 `cf37f686…`), then the step-0 probe: 900 episodes, 158 s → **CONTINUE** |
| 14:18–14:24 | real navigator command streams extracted (2993 L-C2 R1 episodes, 2.1 M ticks); yaw-weighted DAgger data; PPO pilot (seed 999, pilot seeds 96600+, net 0): steady-state yaw up, onset unchanged |
| 14:25:55 | **pre-registration** frozen (sha256 `7543ed22…`) before any registered training run, screening or evaluation episode |
| 14:25–15:27 | training: 3 seeds × (Y1a, Y1b PPO 7.7 min each, Y2 5 min). **61.5 min GPU** (budget 2 h). Reference screening arms run at the same time, 2 workers (gated; never needed to pause) |
| 15:27–15:35 | candidate screening (2700 episodes, 3 workers) → **`choice.json` frozen** (sha256 `fe0724f3…`, 13:35:15 UTC): Y2 |
| 15:35–16:18 | evaluation, 15000 episodes (3 workers, 43 min). After that: analysis, re-run check 45/45, figures, GIFs (9/9 replays match) |

## Design (pre-registered, `preregistration.json` sha256 `7543ed228e9688163185c3d041541eac34af9672bbb7113eee8b61f41ed33bec`)

* **Stack and runner.** Same as L-C / L-C2 / L-C3.
  * Chain: `lc4_run.py` → `lc4_core` → `lc3_core.run_raw` → `lc2_core.run_episode2` → `lc_core.run_episode`. The
    hash-locked files are untouched; `gc.collect()` runs per episode.
  * The turn recorder adds `turn_*` / `fwd_*` fields to each row:
    * yaw toward the command on turn ticks (|c_wz| > 0.5);
    * forward speed on turn and on forward ticks;
    * yaw by ticks since turn onset;
    * bout counts.
* **Step 0** (`step0_preregistration.json`, sha256 `cf37f68690c266d229c5c1b32ec500b7bf6dcba80fe152dea9f59cb2d40d704c`).
  * Arms: teacher, t2c_sp, LC2. Seeds 96000+1000k+i, i < 100.
  * D = 1 − Y(arm)/Y(teacher), with a paired seed-bootstrap CI.
  * Rule: continue iff max D ≥ 0.15 and its CI lower bound > 0.05.
* **Candidates.** All start from `lc2_s{k}`, training seed 400+k:
  * **Y1a.** `lc4_ppo.py` = `lc3_ppo.py` plus two additions:
    * open-loop replay of **real** navigator command streams on 75 % of envs: L-C2 R1 full-stack episodes, training
      seeds 80000–82999 (`lc4_streams.py`);
    * a reward −W_yaw |w_z − c_wz| dt, with W_yaw = 2.
    * Other settings: 150 iterations × 256 envs, lr 5e-5, BC 1 → 0.2, **fall penalty 10**, `--pg-mask-diverged 1e-3`.
    * Defaults reproduce `lc3_ppo.py`.
  * **Y1b.** As Y1a, with W_yaw = 4 plus forward-speed weight 1.
  * **Y2.** A fine-tune with L9 stage-C settings on L-C2 R1 + R2. Turn ticks are weighted by
    w = 1 + clip((|c_wz| − w_z sign(c_wz))/0.25, 0, 4) (`lc4_weight_data.py`), plus teacher_0–2 and own data.
* **Screening rule** (900 episodes per arm, seeds 96200+1000k+i, i < 300), fixed before screening:
  1. **Fall guard:** fall % ≤ t2c_sp's fall %. This means no more falls than the walker the stack uses today. It
     replaces L-C3's LC2 + 1 pt guard, which removed every teacher-speed candidate on 7-vs-15 events.
  2. **Manipulation check:** turn yaw ≥ LC2 + 0.03 rad/s.
  3. Among eligible candidates, take the maximum success. Ties within 0.5 pts go to higher yaw, then lower nJ/step.
     Fallbacks are flagged.
* **Evaluation.**
  * Arms: teacher, t2c_sp, LC2, LC4 pick, and the speed-matched teacher (forward × 0.874, L-C3 calibration, reused).
  * Seeds 103000+1000k+i, i < 1000; 15000 episodes, paired by seed.
  * Units are (net, block of 25 seeds), 120 per arm. Statistics follow the P1 protocol.
* **Primary family (Holm × 2):**
  * P1: LC4 − LC2 success, superiority;
  * P2: LC4 vs teacher, TOST ±5 (L-C margin).

  Secondary family (Holm × 9): turn yaw, onset yaw, `track_wz`, falls, moving hazard / 100 s, static collisions,
  µJ/m, LC4 − t2c_sp success, and speed-matched teacher − teacher success.
* **Seeds.** The scan (`logs/seed_scan.txt`, 23,333 files) found nothing in 96000–129999 except P2's 123xxx; 121000 is
  a T2/S5 constant. The eval range starts at 103000 to stay clear of a `100000` constant in `f2_sr_vs_shadow.py`.
* **Prediction.** "Y1a or Y1b chosen; turn yaw +0.05–0.10, mostly steady state, onset largely unchanged; P1 0 to +2,
  likely n.s.; P2 not supported."
  * The choice and onset parts were wrong: Y2 was chosen and it did reduce onset lag.
  * The rest held. P1 came out slightly negative.

## Results

### Step 0 (900 episodes, in-stack)
![step 0](figures/fig_step0.png)

| arm | turn ticks (fraction) | mean turn bout | yaw → cmd in turns | yaw by onset age 0–1 / 2–4 / 5–9 / 10–24 / 25+ ticks | vx in turns (cmd 0.3) | vx forward (cmd 0.6) |
|---|---|---|---|---|---|---|
| teacher | 23.8 % | 13.3 ticks | 1.030 | 0.54 / 1.05 / 1.13 / 1.14 / 1.13 | 0.284 | 0.510 |
| t2c_sp | 28.0 % | 7.8 | 0.814 | 0.28 / 0.59 / 1.06 / 1.13 / 1.08 | 0.262 | 0.429 |
| LC2 | 27.4 % | 8.3 | 0.738 | 0.22 / 0.55 / 0.94 / 1.00 / 0.98 | 0.282 | 0.451 |

The navigator issues more, shorter turn bouts to the spiking walkers (descriptive).

### Screening (900 episodes per arm)
![screening](figures/fig_screening.png)

| arm | success % | fall % | turn yaw | onset 0–1 / 2–4 | fwd vx | guard / yaw check |
|---|---|---|---|---|---|---|
| teacher | 81.8 | 0.44 | 1.026 | 0.54 / 1.05 | 0.510 | ref. |
| t2c_sp | 75.9 | 2.67 | 0.815 | 0.29 / 0.60 | 0.427 | ref. (guard) |
| LC2 | 79.3 | 0.67 | 0.741 | 0.24 / 0.57 | 0.450 | ref. |
| Y1a PPO yaw 2 | 76.7 | 3.44 | 0.823 | 0.28 / 0.60 | 0.478 | ✗ / ✓ |
| Y1b PPO yaw 4 + speed 1 | 77.4 | 3.11 | 0.835 | 0.28 / 0.62 | 0.486 | ✗ / ✓ |
| **Y2 yaw-weighted DAgger** | 76.8 | 2.11 | **0.873** | **0.36 / 0.87** | 0.424 | ✓ / ✓ → **chosen** |

Every candidate screened below LC2 on success. The rule picks the best eligible candidate, not "better than LC2".

### Full stack (15000 episodes; mean [95 % CI over 120 units])
![outcomes and onset](figures/fig_outcomes_turn.png)

| arm | success % | moving / static coll. % | fall % | speed m/s | moving coll. /100 s | turn yaw → cmd | onset 0–1 / 2–4 | µJ/m | walker nJ/step |
|---|---|---|---|---|---|---|---|---|---|
| (b) teacher | **81.4** [80.0, 82.8] | 16.5 / 1.5 | 0.6 | 0.463 | 1.39 | 1.024 | 0.53 / 1.05 | 170.6 | 1143.2 |
| (c) t2c_sp | **75.5** [73.8, 77.2] | 18.5 / 2.6 | 3.4 | 0.399 | 1.35 | 0.806 | 0.29 / 0.58 | 59.0 | 32.9 |
| (e) LC2 | **78.1** [76.5, 79.7] | 18.1 / 2.1 | 1.7 | 0.417 | 1.37 | 0.732 | 0.23 / 0.56 | 55.6 | 30.4 |
| (y) **LC4 = Y2** | **77.2** [75.6, 78.7] | 20.1 / 1.5 | 1.3 | 0.396 | 1.46 | 0.863 | 0.35 / 0.87 | 58.7 | 29.2 |
| (g) teacher × 0.874 | **80.4** [78.7, 82.0] | 18.4 / 0.9 | 0.3 | 0.400 | 1.36 | 1.020 | 0.52 / 1.06 | 196.5 | 1143.2 |

* **5-way split** (reached / moving / static / fall only / timeout):

  | arm | reached | moving | static | fall only | timeout |
  |---|---|---|---|---|---|
  | b | 81.4 | 16.5 | 1.5 | 0.6 | 0.0 |
  | c | 75.5 | 18.5 | 2.6 | 3.4 | 0.0 |
  | e | 78.1 | 18.1 | 2.1 | 1.7 | 0.0 |
  | y | 77.2 | 20.1 | 1.5 | 1.3 | 0.0 |
  | g | 80.4 | 18.4 | 0.9 | 0.3 | 0.0 |

* **Per-net success** (nets 0 / 1 / 2):
  * b 82.6 / 80.1 / 81.5
  * c 74.1 / 75.0 / 77.4
  * e 79.4 / 75.1 / 79.8
  * y 76.9 / 75.4 / 79.2
  * g 79.9 / 78.7 / 82.5
* **Replication:**
  * c − b = −5.9 (L-C −5.9, L-C3 −5.8);
  * e − c = +2.6.

**Primary family (Holm over 2)**

| hypothesis | Δ pts [95 % CI] | p | Holm p | verdict |
|---|---|---|---|---|
| P1 LC4 − LC2 success | **−0.9** [−2.4, +0.5] | t 0.21 (Wilcoxon 0.22) | 0.29 | not supported |
| P2 LC4 − teacher, TOST ±5 | **−4.2** [−5.6, −2.8]; 90 % CI [−5.4, −3.0] | TOST 0.15 | 0.29 | not supported |

Verdict: **"does not improve on LC2"**.

**Secondary family (Holm over 9)**

| contrast | Δ [95 % CI] | Holm p |
|---|---|---|
| LC4 − LC2 turn yaw toward command | **+0.130 [+0.123, +0.139] rad/s** | 9e-60 |
| LC4 − LC2 onset yaw, ticks 2–4 | **+0.305 [+0.295, +0.316] rad/s** | 5e-87 |
| LC4 − LC2 `track_wz` (all ticks, lc_core) | +0.009 [+0.006, +0.011] rad/s | 7e-12 |
| LC4 − LC2 fall | −0.4 [−1.0, +0.2] pts | 0.24 |
| LC4 − LC2 moving collisions / 100 s | +0.09 [−0.00, +0.19] | 0.20 |
| LC4 − LC2 static collision | −0.6 [−1.2, −0.1] pts | 0.15 |
| LC4 − LC2 µJ/m | +3.0 [+2.7, +3.3] | 8e-36 |
| LC4 − t2c_sp success | +1.7 [+0.2, +3.1] pts | 0.15 |
| teacher × 0.874 − teacher success | −1.0 [−2.3, +0.3] pts | 0.24 |

**Descriptive.**
* LC4 vs LC2:
  * speed −0.021 m/s;
  * time to goal +0.64 s (both reached);
  * walker −1.2 nJ/step;
  * moving collisions +2.0 pts.
* LC4 vs teacher:
  * turn yaw −0.16;
  * onset (0–1 ticks) −0.19 rad/s;
  * forward vx −0.087 m/s.
* The overall `track_wz` got slightly *worse* even though turns got better. That metric averages over all ticks,
  forward ones included; this is not resolved here.
* Concordance:
  * LC4 vs LC2: lost 231 (175 moving, 21 static, 35 falls), rescued 203 (127 moving, 37 static, 38 falls);
  * LC4 vs t2c_sp: lost 202, rescued 252.

## GIFs (looked at frame by frame: `figures/frames/*_strip.png`, `*_end.png`, `turn_chase_strip.png`)

The episodes were picked by the pre-registered rule. All 9 replays match their logged rows (`replay_check.json`).

* **`lc4_4arms_improve_net0_seed103011.gif`.** Seed 103011 is the first where LC4 reaches the goal and LC2 fails.
  * The robot starts at the bottom centre; the goal is at the top. The central cylinder cluster is crossed by a yellow
    mover.
  * The teacher goes straight up the middle, is squeezed against a central cylinder as the mover passes, and records
    a static collision at 16.4 s.
  * LC2 takes the same line and is hit by the yellow mover at 17.6 s.
  * t2c_sp and LC4 both veer left around the whole cluster. They reach the goal at 26.0 s and 28.4 s on long paths
    (9.8 / 9.6 m).
  * This is honest about the mechanism: LC4 "avoids" by taking a long detour, not by turning more sharply. The
    original walker did the same.
* **`lc4_4arms_allfail_net0_seed103002.gif`.** Seed 103002: all four fail.
  * The robot spawns top-left facing down and turns right towards the goal on the right. A yellow mover crosses its
    path diagonally.
  * The teacher, LC2 and LC4 complete the turn and are hit by that mover at 4.5–5.1 s.
  * t2c_sp wobbles in place (a tangled trail) and falls at 4.9 s.
* **`lc4_turn_chase_net0_seed103011.gif`** (LC4; top-down + chase camera; first 2 s).
  * The episode starts with a sustained right-turn command. The chase view shows the Go2 rotating on the spot from
    facing left to facing the goal, with all four legs stepping.
  * The labelled yaw rate is mostly −0.6 to −1.5 rad/s, with one +0.44 wobble at 0.6 s. The robot is upright
    throughout.
* After compression the GIFs are 315 / 82 / 214 KB.

## Bit-identity, hashes, timing, resources
* **Additive code only.** The sha256 snapshot of `src/` and `scripts/` before and after
  (`logs/shared_code_sha256_{start,end}.txt`) differs only by the new `lc4_*` files.
  * All 7 step-0 hashes and 36 pre-registration hashes still verify.
  * No shared module was touched, so no `bl_repro_check` units were needed.
* **Recorder parity.** 48/48 archived L-C3 (b, c, e, g; seeds 93000+) and L-C (b, c; 14000+) rows, re-run with the
  recorder, are identical on every archived field except `wall_s` (`parity/parity.json`).
  * There is also a unit test comparing recorder on vs off on one episode.
* **Own-row re-run.** 45/45 identical except `wall_s` (`determinism/rerun_check.json`).
* **Locks (UTC).**
  * Step-0 pre-registration: 12:16:09. Probe rows: 12:16–12:18.
  * Pre-registration: 12:25:55.
  * Choice: 13:35:15.
  * Evaluation: 13:35:15–14:18:40.
* **GPU training:** 61.5 min (budget 2 h).
* **Workers and memory.**
  * ≤ 3 CPU workers at all times; `OMP_NUM_THREADS=1`.
  * Peak RSS of this track: **4.42 GB** (memwatch; PPO + 2 screening workers). Evaluation used about 3.3 GB.
  * Free memory stayed ≥ 20 GB.
  * The RSS gate never had to pause anything, and no process was killed except my own L-C3 memwatch copy, which had
    the wrong pattern (killed by exact PID).
* **Tests.** `tests/test_lc4_turn_tracking.py`, 5 tests, passing:
  * turn metrics;
  * recorder restore;
  * yaw weights;
  * stream replay;
  * recorder on/off episode identity.

## Caveats
1. **Only one recipe per mechanism.** Small PPO budget (150 iterations) and one DAgger weighting.
   * The PPO reward did not reach onset lag at all.
   * Nothing here tests architectural fixes for latency: T = 1, no carried state, faster membranes, or an MLP-like
     readout path.
2. **The stream replay is open-loop.** The streams came from the original walker's closed loop, so the bout
   structure is realistic but not reactive. Two pairs of episodes were merged where an episode began exactly at a
   column boundary of the L-C2 data (2993 of 2995 episodes). This is harmless for replay.
3. **The fall guard is still binding on 900 episodes.** The PPO variants missed it by 0.4–0.8 pts. Both also
   screened below LC2 on success (76.7 / 77.4 vs 79.3), so the guard did not change the picture.
4. **3 walker seeds, confounded with the navigator nets.**
5. **"Turn yaw" is pooled over all turn ticks, so it mixes onset and steady state.** The onset bins separate them.
   Arms experience different turn-bout structures, because the navigator reacts to the walker.
6. **Energy is analytical** (E1-v2 int8, L-C accounting).

## Reproduce
```bash
cd thesis; export OMP_NUM_THREADS=1; PY=.venv/bin/python; A=archive/LC4_turn_tracking
(cd $A && sha256sum -c step0_preregistration.sha256 preregistration.sha256 choice.sha256)
gunzip -k $A/results/episodes.jsonl.gz $A/results/screen/episodes.jsonl.gz
$PY scripts/lc4_parity.py --per-net 3 --out $A/parity                                     # 48/48
$PY scripts/lc4_run.py --base 96000 --n 100 --workers 3 --arms b_teacher,c_snn,e_lc2 --out $A/results/step0/episodes.jsonl
$PY scripts/lc4_step0.py analyze                                                          # CONTINUE
$PY scripts/lc4_streams.py data/lc4_data/navcmd_streams.npz
for k in 0 1 2; do for r in 1 2; do $PY scripts/lc4_weight_data.py data/lc2_data/r${r}_s$k.npz data/lc4_data/yw_r${r}_s$k.npz; done; done
for k in 0 1 2; do bash scripts/lc4_train.sh $k; done                                     # ~62 min GPU
$PY scripts/lc4_run.py --base 96200 --n 300 --workers 3 --no-traj $($PY scripts/lc4_select.py screen-specs) --out $A/results/screen/episodes.jsonl
$PY scripts/lc4_select.py screen                                                          # -> choice.json (refuses to overwrite)
$PY scripts/lc4_run.py --base 103000 --n 1000 --workers 3 --arms b_teacher,c_snn,e_lc2,y_lc4,g_tslow --out $A/results/episodes.jsonl
$PY scripts/lc4_analysis.py; $PY scripts/lc4_rerun_check.py --per-net 3 --out $A/determinism
MUJOCO_GL=egl $PY scripts/lc4_figures.py; $PY scripts/lc4_gif_compress.py
```
The execution chain actually used was `logs/chain_after_training.sh`, with reference screening under
`logs/gate_run.sh`.

## Files
| file | content |
|---|---|
| `step0_preregistration.json/.sha256`, `step0_result.{json,md}` | step 0 lock and result |
| `preregistration.json/.sha256`, `choice.json/.sha256` | locks |
| `results/step0/episodes.jsonl` | 900 probe rows |
| `results/screen/episodes.jsonl.gz` | 5400 screening rows |
| `results/episodes.jsonl.gz` | 15000 evaluation rows (all with turn fields; 75 with trajectories); uncompressed sha256 in `logs/raw_rows_sha256.txt` |
| `analysis_fullstack.{json,md}` | pre-registered analysis |
| `parity/parity.json`, `determinism/rerun_check.json`, `replay_check.json` | identity checks |
| `figures/` | `fig_step0.png`, `fig_screening.png`, `fig_outcomes_turn.png`, 3 GIFs, `frames/` |
| `logs/` | `train/` (progress, 9 training logs, PPO/distil json) |
| | step-0 / screening / evaluation / chain logs |
| | `gate_run.sh`, `memwatch.sh`, `memwatch.log` |
| | seed scan, code snapshots |
| `pilot/` | PPO pilot (seed 999) log + its in-stack check (never evaluated) |

Scripts (new, additive):
* hash-locked by the pre-registration: `scripts/lc4_core.py`, `lc4_run.py`, `lc4_step0.py`, `lc4_parity.py`,
  `lc4_streams.py`, `lc4_ppo.py`, `lc4_weight_data.py`, `lc4_train.sh`, `lc4_select.py`, `lc4_analysis.py`,
  `lc4_prereg.py`;
* output only: `lc4_rerun_check.py`, `lc4_figures.py`, `lc4_gif_compress.py`.

Test: `tests/test_lc4_turn_tracking.py`.

Weights (git-ignored), all in `assets/lc4/`:
* `y1a_ppo_yaw2/`
* `y1b_ppo_yaw4_v1/`
* `y2_dagger_yw/lc4_y2_s{k}.pt` (= LC4 pick)
* `pilot/`

Data: `data/lc4_data/` (streams, yaw-weighted DAgger data; 742 MB).
