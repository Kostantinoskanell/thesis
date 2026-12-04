# L-C3: forward-speed tracking of the spiking walker in the full stack, and a speed-matched teacher control

![teacher | original | L-C3 chosen (S3) | S2a teacher-speed walker (exploratory) | teacher slowed to 0.874, same episode](figures/lc3_5arms_avoid_net0_seed93023.gif)

_2026-12-04 · Track L-C3 · PC 2 (Linux, CPython 3.11, MuJoCo 3.17.0, RTX 5060 Ti; machine shared with AV and D-A2) · nothing committed (the lead commits)_

## TL;DR

* **Question.** L-C2 found, post hoc, that the spiking walkers are slower than the MLP teacher in the full stack
  (0.40–0.42 vs 0.46 m/s). Their moving-collision hazard per second was the same as the teacher's. Two questions follow:
  * (1) Does a spiking walker that tracks forward speed like the teacher close the −5.9-pt success gap?
  * (2) Does slowing the teacher to the spiking walker's speed reproduce the gap? Is the gap "just speed"?
* **The speed-matched teacher (pre-registered, P3): slowing explains about a third of the gap.**
  * The teacher with its forward command scaled by s = 0.874 walks exactly at the original walker's speed:
    0.400 vs 0.399 m/s (TOST ±0.02 p = 4e-57).
  * Its success drops by **−2.1 pts [−3.3, −0.9]** (Holm p = 0.003). All of the drop is extra moving-obstacle
    collisions (+2.4 pts). The per-second hazard is unchanged (1.38 vs 1.37 per 100 s).
  * Reproduction ratio (g − b)/(c − b) = **0.36 [0.17, 0.54]**. Pre-registered reading: "slowing the teacher
    reproduces **part** of the gap".
  * At equal speed, the slowed teacher still beats the original spiking walker by **+3.7 pts [+2.4, +5.0]**. That
    difference is almost entirely falls (3.6 vs 0.2 %) and static collisions (2.1 vs 1.0 %).
* **The speed-tracking fix (pre-registered): "does not help".**
  * The mechanical screening rule chose candidate **S3** (speed-weighted DAgger). S3 was the only candidate that
    passed the fall guard, but it barely sped up: 0.422 m/s vs LC2 0.417.
  * P2 (n − original): **−1.1 pts [−2.7, +0.5]**, Holm p = 0.33.
  * P1 (n vs teacher, TOST ±5): **−6.9 [−8.6, −5.2]**, not equivalent.
  * n − LC2: −3.1 pts [−4.7, −1.6] (secondary, Holm p = 0.001). S3 doubles static collisions (3.6 %).
* **Exploratory (amendment 1, registered before evaluation): two walkers that do reach teacher speed.** These are
  S2a (PPO with a forward-speed reward) and S1 (forward-command input gain). On the same 3000 episodes each:
  * Speed 0.464 / 0.460 m/s, the same as the teacher (0.463).
  * Success 76.8 / 78.0 %, **no better than LC2** (78.5 %): −1.7 [−3.1, −0.3] and −0.5 [−1.8, +0.8] pts. They
    remain −5.5 / −4.3 pts below the teacher.
  * They cut moving collisions (−0.9 / −1.3 pts vs LC2) but fall more (+1.6 / +1.2 pts) and hit more static obstacles.
* **Reading.** The gap is about one-third exposure (speed) and about two-thirds walker quality: falls, and wide
  turns that end in static collisions. Speeding the spiking walker up trades moving collisions for falls and static
  collisions, so the net effect is zero.
  * Isolated chain test (descriptive): every spiking walker yaws at about half the teacher's rate on short turn bouts
    (0.44 vs 0.81 rad/s). The teacher also slows down in turns; the spiking walkers do not.
  * The next lever is therefore turn-rate tracking plus fall robustness at navigator commands, not forward speed alone.
* **Energy.** Unchanged in kind. n (S3) uses 54.7 µJ/m vs the teacher's 170.6 (ratio 0.321). The walker runs at
  29.4 nJ/step vs 32.9 for the original. The speed walkers use 51 µJ/m: shorter episodes mean fewer navigator decisions.

## Progress log (EET, 4 Dec)

| time | event |
|---|---|
| 06:0x | read L-C / L-C2 READMEs, D31/D33, `lc_core`, `lc2_core`, `lc2_collect/train`, `l9_distill`, `l9b/l9c_ppo`, analysis scripts |
| 06:1x | in-stack diagnostic: at the navigator's "forward" (0.6 m/s, 72 % of decisions) the original walker moves at 0.421 m/s. Isolated chain test: teacher 0.460, t2c_sp 0.415, lc2 0.422 |
| 06:2x | `lc3_core.py` + `lc3_run.py`; **parity 120/120** (60 archived L-C/L-C2 rows × 2 code paths, identical except `wall_s`) |
| 06:3x | pilots (seed 999, never evaluated): PPO speed pilot (chain forward vx 0.422 → 0.503), gain pilot, speed-weighted distillation pilot (4.1 GB RSS) |
| 06:39 | **pre-registration frozen** (sha256 `4f605950…`, 04:39:07 UTC), before any registered training run or calibration / screening / evaluation episode |
| 06:39–07:19 | candidate training: 3 seeds × (S2a PPO, S2b PPO, S3 distillation), **40 min GPU total** (stop rule 3 h not reached) |
| 06:39–07:00 | calibration, 4200 episodes (paused by hand during the seed-0 distillation; RSS budget, see debug-log) → `calibration.json` (s* = 0.874; g* = 1.092 / 1.114 / 1.150) |
| 07:06–07:25 | screening, 4200 episodes (gated runner) → **`choice.json` frozen** (sha256 `47fdbfb8…`, 05:25:52 UTC): S3 |
| 07:27 | **amendment 1 frozen** (sha256 `790030f5…`, 05:27:06 UTC): exploratory arms x_s2a, x_s1. Before any evaluation episode |
| 07:27–08:24 | evaluation: 15000 confirmatory (41 min) + 6000 exploratory (16 min) episodes, 3 workers, 3.26 GB peak RSS (memwatch) |
| 08:24–08:30 | analyses, isolated walking (heldout_b), 63/63 re-run check, figures, GIFs (replays 11/11 match), README |

## Design (pre-registered: `preregistration.json`, sha256 `4f605950da0bd73b5a2e0a682fa933af96d248a410d5e17961e20479318032b5`)

* **Stack.** Same as L-C / L-C2, unchanged.
  * Frozen SNN v2 navigator net k drives walker seed k in the D3 arena (8 static + 3 moving cylinders).
  * Rates: navigator 25 Hz, walker 50 Hz, physics 250 Hz; 60 s limit.
  * Runner: `lc3_run.py` → `lc3_core` → `lc2_core.run_episode2` → `lc_core.run_episode`. The hash-locked L-C/L-C2
    files are untouched, and `gc.collect()` runs after every episode.
* **Candidates.** All start from the L-C2 walker `lc2_s{k}`, 3 seeds each:
  * **S1 gain.** A forward-command input gain g_k is folded into the observation normalisation (obs[45]). No weight
    is trained, and the energy model is identical. g_k is calibrated so that the in-stack speed equals the teacher's.
  * **S2a / S2b PPO.** `lc3_ppo.py` = `l9c_ppo.py` plus two additions:
    * 75 % of envs receive the navigator command process: a Markov chain over the 4 SNN v2 actions at 25 Hz,
      estimated from 1.05 M L-C2 decision pairs;
    * an extra reward −W |v_x − c_x| dt, with W = 2 (S2a) or W = 1 (S2b).
    * Other settings: 80 iterations × 256 envs, lr 5e-5, BC 1 → 0.2, fall penalty 5, `--pg-mask-diverged 1e-3`;
      final iterate. Defaults (nav-frac 0, speed-w 0) give the L9c script.
  * **S3 speed-weighted DAgger.** One more L9 stage-C fine-tune on the L-C2 navigator-driven rounds R1 + R2. Each
    tick is weighted by w = 1 + clip((c_x − v_x)/0.1, 0, 4), plus teacher_0–2 and own_t2c_sp_s{k}.
* **Speed-matched teacher g_tslow.** The teacher with every forward command component scaled by s; the yaw-rate
  command is unchanged. s is interpolated on a 0.70–1.00 grid so that the teacher's pooled speed equals the original
  walker's on the calibration seeds.
* **Screening rule** (600 episodes per arm, on seeds disjoint from calibration):
  1. Eligible iff fall % ≤ LC2 fall % + 1.0 pt.
  2. Among eligible candidates, minimise |speed − teacher speed|.
  3. Ties are broken by success, then by walker nJ/step.
* **Seeds.** Calibration 90000+1000k+i (i < 100), screening 90500+1000k+i (i < 200), evaluation 93000+1000k+i
  (i < 1000). Training seeds are 300+k.
  * A scan of 22,413 json/jsonl/csv files under `archive/`, `data/` and `competition/` found no other use of
    89000–129999, apart from the L-C2 pilot (899xx) and P2 (123xxx).
* **Evaluation.** Five arms on fresh seeds:
  * b teacher, c original t2c_sp, e LC2, n chosen, g speed-matched teacher;
  * 3000 episodes per arm, paired by env seed;
  * units = (net, block of 25 seeds), 120 per arm;
  * statistics: P1 protocol (paired t, Wilcoxon, 10 000-resample bootstrap, TOST, Holm).
  * Archived L-C/L-C2 rows were not reused, because the speed-matched question came from the L-C2 evaluation
    episodes. They serve only as the parity reference (120/120).
* **Criteria.**
  * Primary family, Holm over 3:
    * P1: n − b success TOST ±5;
    * P2: n − c success > 0;
    * P3: g − b success < 0.
  * Secondary family, Holm over 9: speed, hazard, falls, µJ/m and success contrasts; see the table below.
  * Verdict rules: "closes the gap" = P1; "reduces the gap" = P2 without P1; otherwise "does not help".
  * Reading of P3: via R = (g − b)/(c − b).
* **Amendment 1** (`preregistration_amendment1.json`, sha256 `790030f5…`). Written after `choice.json` and before
  any evaluation episode.
  * Why: the rule picked S3, which does not reach teacher speed. So the teacher-level-speed candidates of each
    mechanism (S2a PPO, S1 gain) were added as **exploratory** arms on the same seeds.
  * They have their own exploratory Holm family and a separate file. The confirmatory analysis is untouched.
* **Pre-stated prediction:** "S2a or S1 is chosen; P2 +1 to +4; P1 not supported; P3 Δ −1 to −4 with R < 1".
  * The choice part was wrong: the fall guard removed both.
  * P1 and P3 came out as predicted.
  * P2 was wrong: n is no better than the original walker.

## Results

### Calibration and screening (descriptive)

![calibration](figures/fig_calibration.png)

* **Teacher speed vs forward-command scale** (300 episodes per point). Speed is linear in s, from 0.305 m/s at
  s = 0.70 to 0.458 m/s at 1.00.
  * The target, the original walker's speed, is 0.401 m/s, which gives s* = **0.874**.
  * Success falls as s falls: 81.7 → 80.3 → 77.3 → 79.0 → 76.3 → 75.7 → 74.0 % from s = 1.00 to 0.70. Moving
    collisions rise from 15.7 to 25.3 %.
* **S1 gain.** g* = 1.092 / 1.114 / 1.150 for seeds 0 / 1 / 2. Falls rise steeply for g ≥ 1.3 (5–19 %).

![screening](figures/fig_screening.png)

| screening arm (600 ep.) | speed m/s | success % | fall % | moving / static coll. % | eligible |
|---|---|---|---|---|---|
| b teacher | 0.464 | 83.2 | 0.0 | 15.7 / 1.2 | ref. |
| e LC2 | 0.418 | 77.0 | 1.17 | 19.5 / 2.3 | ref. |
| S1 gain | 0.462 | 78.0 | 3.17 | 16.0 / 2.8 | no |
| S2a PPO W2 | 0.464 | 77.3 | 2.50 | 17.0 / 3.2 | no |
| S2b PPO W1 | 0.457 | 74.3 | 2.50 | 18.5 / 4.7 | no |
| **S3 speed-weighted DAgger** | 0.420 | 74.7 | 1.17 | 20.3 / 3.8 | **yes → chosen** |
| g teacher × 0.874 (check) | 0.396 | 77.5 | 0.83 | 20.5 / 0.8 | – |

The rule worked as written, but its outcome defeats the purpose: the fall guard (+1 pt on 600 episodes) removed
every candidate that reached teacher speed. That is why amendment 1 was added.

### Full stack (15000 confirmatory + 6000 exploratory episodes; mean [95 % bootstrap CI over 120 units])

![outcomes and speed](figures/fig_outcomes_speed.png)

| arm | success % | moving / static coll. % | fall % | speed m/s | moving coll. /100 s | time to goal s | µJ/m | walker nJ/step |
|---|---|---|---|---|---|---|---|---|
| (b) MLP teacher | **82.3** [81.0, 83.7] | 16.2 / 0.9 | 0.5 [0.3, 0.8] | 0.463 | 1.37 [1.25, 1.49] | 12.67 | 170.6 | 1143.2 |
| (c) original t2c_sp | **76.5** [75.1, 77.9] | 17.8 / 2.1 | 3.6 [3.0, 4.3] | 0.399 | 1.30 [1.20, 1.39] | 15.07 | 59.1 | 32.9 |
| (e) LC2 | **78.5** [77.0, 79.9] | 18.1 / 1.8 | 1.7 [1.3, 2.2] | 0.417 | 1.37 [1.26, 1.49] | 14.40 | 55.8 | 30.4 |
| (n) L-C3 chosen = S3 | **75.4** [73.7, 77.1] | 19.6 / 3.6 | 1.5 [1.0, 2.0] | 0.422 | 1.49 [1.36, 1.62] | 14.59 | 54.7 | 29.4 |
| (g) teacher, fwd × 0.874 | **80.2** [78.7, 81.7] | 18.6 / 1.0 | 0.2 [0.1, 0.4] | 0.400 | 1.38 [1.26, 1.50] | 14.72 | 196.3 | 1143.2 |
| (x) S2a PPO speed [exploratory] | **76.8** [75.2, 78.3] | 17.2 / 2.7 | 3.4 [2.8, 3.9] | 0.464 | 1.46 [1.33, 1.61] | 13.14 | 51.0 | 32.8 |
| (x) S1 gain [exploratory] | **78.0** [76.5, 79.4] | 16.8 / 2.3 | 3.0 [2.4, 3.6] | 0.460 | 1.41 [1.28, 1.55] | 12.98 | 51.2 | 31.5 |

5-way exclusive outcome split, as % of episodes in the order reached / moving collision / static collision / fall only / timeout:

| arm | reached | moving coll. | static coll. | fall only | timeout |
|---|---|---|---|---|---|
| b | 82.3 | 16.2 | 0.9 | 0.5 | 0.0 |
| c | 76.5 | 17.8 | 2.1 | 3.6 | 0.0 |
| e | 78.5 | 18.0 | 1.8 | 1.7 | 0.0 |
| n | 75.4 | 19.5 | 3.6 | 1.5 | 0.0 |
| g | 80.2 | 18.6 | 1.0 | 0.2 | 0.0 |
| x_s2a | 76.8 | 17.2 | 2.7 | 3.3 | 0.0 |
| x_s1 | 78.0 | 16.8 | 2.3 | 2.9 | 0.0 |

* **Replication.** On fresh seeds the L-C gap is reproduced: c − b = −5.8 [−7.3, −4.3] pts (L-C −5.9, L-C2 −6.5).
  * The L-C2 gain also replicates: e − c = +2.0 [+0.7, +3.3], descriptive (L-C2 +1.5).
* **Per-net success** (nets 0 / 1 / 2):
  * b 83.5 / 82.4 / 81.0
  * c 75.8 / 77.1 / 76.7
  * e 79.2 / 79.1 / 77.2
  * n 76.6 / 74.3 / 75.3
  * g 80.5 / 80.5 / 79.6

**Primary family (Holm over P1–P3)**

| hypothesis | Δ pts [95 % CI] | test p | Holm p | verdict |
|---|---|---|---|---|
| P1 (n) − (b), TOST ±5 | **−6.9** [−8.6, −5.2]; 90 % CI [−8.4, −5.4] | TOST 0.98 (diff p 2e-12) | 0.98 | **not supported** |
| P2 (n) − (c) | **−1.1** [−2.7, +0.5] | t 0.16 (Wilcoxon 0.17) | 0.33 | **not supported** |
| P3 (g) − (b) | **−2.1** [−3.3, −0.9] | t 0.0011 (Wilcoxon 0.0011) | **0.0034** | **supported**: the slowed teacher is worse |

* Gap closure (n − c)/(b − c) = −0.20 [−0.55, +0.07], against LC2's 0.34 [0.14, 0.52].
* Verdict for the speed fix: **"does not help"**.
* Reproduction ratio R = (g − b)/(c − b) = **0.36 [0.17, 0.54]**. Pre-registered reading: **"slowing the teacher
  reproduces part of the gap"**.

**Secondary family (Holm over 9)**

| contrast | Δ [95 % CI] | Holm p |
|---|---|---|
| (n) − (c) speed | +0.023 [+0.021, +0.025] m/s | 6e-45 |
| (n) − (b) speed, TOST ±0.02 | −0.041 [−0.043, −0.039] m/s | 1 (**not** at teacher speed) |
| (g) − (c) speed, TOST ±0.02 | +0.001 [−0.000, +0.002] m/s | 3e-56 (**speed matched**) |
| (n) − (c) fall | −2.1 [−3.0, −1.3] pts | 9e-6 |
| (n) − (c) moving-collision hazard /100 s | +0.20 [+0.09, +0.31] | 0.003 |
| (g) − (b) moving-collision hazard /100 s | +0.00 [−0.10, +0.11] | 1 |
| (n) − (c) µJ/m | −4.36 [−4.60, −4.12] | 2e-63 |
| (n) − (e) success | **−3.1 [−4.7, −1.6] pts** | 0.001 |
| (g) − (c) success, TOST ±5 | +3.7 [+2.4, +5.0] pts | 0.07 (not equivalent; g is better) |

**Exploratory family X (amendment 1, Holm over 6)**

| contrast | Δ pts [95 % CI] | raw p | Holm p |
|---|---|---|---|
| x_s2a − c | +0.3 [−1.3, +1.8] | 0.74 | 1 |
| x_s2a − b, TOST ±5 | −5.5 [−6.9, −4.1] | 0.76 | 1 |
| x_s2a − e | −1.7 [−3.1, −0.3] | 0.023 | 0.14 |
| x_s1 − c | +1.5 [−0.2, +3.1] | 0.084 | 0.42 |
| x_s1 − b, TOST ±5 | −4.3 [−5.5, −3.1] | 0.13 | 0.52 |
| x_s1 − e | −0.5 [−1.8, +0.8] | 0.46 | 1 |

What the extra speed changes, relative to LC2 (exploratory, descriptive):
* moving collisions −0.9 [−2.1, +0.4] (S2a) and −1.3 [−2.5, −0.1] (S1) pts;
* falls +1.6 [+0.8, +2.4] and +1.2 [+0.6, +1.9] pts;
* static collisions +0.9 [+0.3, +1.6] and +0.5 [−0.1, +1.2] pts;
* time to goal −1.1 and −1.3 s.

The hazard per 100 s is unchanged within its CI.

**Decomposition** (exploratory; percentage points of episodes; success, moving, static, fall only):

| step | success | moving | static | fall only |
|---|---|---|---|---|
| teacher → teacher slowed to the spiking speed (b → g) | −2.1 | +2.4 | +0.0 | −0.3 |
| slowed teacher → original spiking walker at the same speed (g → c) | −3.7 | −0.8 | +1.1 | +3.4 |
| LC2 → same walker at teacher speed (e → x_s1) | −0.5 | −1.3 | +0.5 | +1.2 |

**Episode concordance:**
* n vs c: 270 episodes rescued (154 from moving collisions, 81 from falls) and 304 lost (198 moving, 66 static, 40 falls).
* g vs b: 226 lost, 202 of them to moving collisions; 163 rescued.

### Mechanism probes (descriptive)

![navigator command chain](figures/fig_navchain.png)

**Isolated walking under the navigator command chain** (`lc3_navchain_walk.py`; 32 envs × 30 s, no arena):

| walker | forward command: vx m/s | left/right commands: vx m/s | left/right: \|yaw rate\| rad/s |
|---|---|---|---|
| teacher | 0.46 | 0.34 / 0.37 | 0.83 / 0.78 |
| every spiking walker | 0.42–0.48 | 0.35–0.43 | 0.29–0.49 (S3 lowest: 0.35 / 0.29) |

* The teacher slows down in turns and yaws at 0.8 rad/s. The spiking walkers do not slow down and yaw at about half
  the rate, so their turning radius is about 2× larger (≈ 0.8 m vs 0.4 m).
* The speed candidates make this worse: they turn even faster in vx (0.40 vs 0.34 m/s).
* This fits their extra static collisions and falls. Caveat: in the L-C2 R1 in-stack data the original walker's
  mean yaw rate under the 'left' command is 0.85 rad/s, close to the teacher's isolated value. The first-order chain
  has short turn bouts (mean 4 decisions), so it probably exaggerates the yaw deficit; the closed loop has longer
  bouts (hypothesis, not checked).

**Isolated walking on L9b heldout_b** (140 episodes per walker per seed; `analysis_walk.md`, `walk_heldout_b_summary.txt`):

| walker | falls (of 420) | fall commands | planar err | yaw err |
|---|---|---|---|---|
| t2c_sp | 1 | fwd 0.8 | 0.130 | 0.131 |
| LC2 | 5 | fwd ≥ 0.8 | 0.130 | 0.135 |
| **S3 (= n)** | 0 | – | 0.158 | 0.161 |
| x_s2a | 4 | fwd 1.0 / latR 0.4 | 0.111 | 0.132 |
| x_s1 | 6 | all fwd 1.0 | 0.116 | 0.135 |

* S3 does not fall, but it tracks worse (+0.028 planar, +0.030 yaw vs t2c_sp).
* The speed walkers track planar velocity better (−0.019 / −0.014) but fall at 1.0 m/s, faster than the navigator
  ever commands. This is the same pattern as LC2.

### Verdict against the pre-registration
* **P1 not supported, P2 not supported** → the speed-fix verdict is **"does not help"**.
  * The chosen candidate S3 is not even a speed fix: +0.023 m/s, 0.041 m/s short of the teacher.
  * It is worse than LC2 on success.
* **P3 supported.** Slowing the teacher to the spiking walker's speed costs 2.1 pts, R = 0.36 [0.17, 0.54] → **part
  of the gap** is exposure, most of it is not.
* **Exploratory.** Walkers that do run at teacher speed (S2a, S1) recover no success over LC2.
* Overall: forward speed is a real but minor factor (~1/3 of the gap), and fixing it in the walker costs as much as
  it gains.

## GIFs (looked at frame by frame: `figures/frames/*_strip.png`, start / mid / end PNGs, the chase strip, and
frames extracted from the compressed GIFs)

All 11 replays (2 episodes × 5 panels, plus the chase GIF) match their logged rows on reached / collision / kind /
fell / decisions / t / path (`replay_check.json`). The episodes were picked by the pre-registered rule: lowest seed,
net 0 first.

* **`lc3_5arms_avoid_net0_seed93023.gif`.** Seed 93023 is the first where n reaches the goal and the original walker
  hits a mover. Panels: teacher / t2c_sp / n (S3) / S2a [exploratory] / teacher × 0.874.
  * The robot starts at the bottom centre; the goal (green) is at the top.
  * Two yellow movers cross the corridor between the central cylinders.
  * The teacher goes straight up-left, threads past the movers and reaches the goal at 12.3 s.
  * The original t2c_sp takes the same line, but more slowly and with a wigglier trail. At 10.8 s it is next to the
    central yellow mover, which hits it.
  * S3 takes a wider path to the left and passes behind the mover. It reaches the goal at 15.9 s with the longest
    path (6.85 m).
  * S2a follows almost the teacher's line and reaches the goal at 13.6 s.
  * The slowed teacher also reaches the goal, at 13.7 s.
  * At t = 7.9 s the teacher and S2a are visibly ahead of t2c_sp, S3 and the slowed teacher.
* **`lc3_5arms_allfail_net0_seed93011.gif`.** Seed 93011: all four registered arms fail.
  * The robot spawns at the right wall, facing the goal on the left. An orange mover sweeps along the wall towards it
    immediately.
  * The teacher, t2c_sp, S3 and S2a all start a left turn and are hit within 2.6–3.8 s, after ≤ 1.2 m of path.
  * The slowed teacher survives this first encounter: it is slower, so the mover passes in front of it. It then walks
    left towards the goal and is hit by the yellow mover at 11.9 s near the arena centre.
  * This is an episode where being slower helped.
* **`lc3_fullstack_net0_seed93023.gif`** (n = S3; top-down + chase camera; `frames/chase_strip.png`).
  * The Go2 stays upright, and the legs change configuration from frame to frame (a real gait).
  * It passes the blue cylinders; an orange mover crosses close behind it.
  * It ends on the green goal disc.
* After compression the GIFs are 127 / 199 / 262 KB.

## Bit-identity, hashes, timing, resources
* **No shared module was edited.** All new code is additive (`scripts/lc3_*`, a new test file).
  * The sha256 snapshot of `src/` and `scripts/` before and after (`logs/shared_code_sha256_{start,end}.txt`) differs
    only in new `lc3_*` files and in files of other tracks (AV `av_figures.py`, `m12p_*`, two new `src` files).
    None of those is imported here.
  * All 53 code/data hashes in the pre-registration and the 14 in the amendment still verify.
  * The SNN v2 / P1 `bl_repro_check` re-runs were therefore not required.
* **Parity with archived rows.** 60 L-C2 (b, c, e) and L-C (b, c) rows, re-run through both L-C3 code paths (arm and
  spec): **120/120 identical** on every field except `wall_s` (`parity/parity.json`).
* **Determinism of L-C3's own rows.** 63 evaluation rows (7 arms × 3 nets × 3 seeds, all with trajectories), re-run:
  **63/63 identical** except `wall_s` (`determinism/rerun_check.json`).
* **Locks.**
  * `preregistration.json`: 04:39:07 UTC.
  * `calibration.json`: 05:00:52, before screening.
  * `choice.json`: 05:25:52.
  * `preregistration_amendment1.json`: 05:27:06.
  * First evaluation episode: 05:27:12. Last: 06:24:28.
  * Calibration rows were written 04:39–05:00, screening rows 05:06–05:25.
* **GPU training.** 40 min in total (S2a/S2b ≈ 4 min each, S3 ≈ 5 min each, × 3 seeds), far below the 3 h stop rule.
* **Workers and memory.**
  * ≤ 3 CPU workers at all times; `OMP_NUM_THREADS=1`.
  * Peak RSS: 3.26 GB during evaluation (memwatch, 3 workers).
  * ≈ 4.4 GB spot-measured during PPO + 2 calibration workers.
  * Distillation alone: 4.13 GB, run with no workers (gated; `docs/debug-log/2026-12-04_lc3-rss-budget-gating.md`).
  * The free memory check was ≥ 19 GB throughout.
  * Only own PIDs were killed: 2 pause events, by exact PID. The calibration runner was paused 8 s after the
    seed-0 distillation started, and the gate paused the screening runner during the seed-2 distillation. Both
    runners are resumable; the row sets were re-validated as complete, unique and exactly the registered sets.
* **Tests.** `tests/test_lc3_speed_tracking.py`, 9 tests, all passing:
  * gain checkpoint ≡ scaled command;
  * interpolation;
  * the command-scale context manager restores state;
  * speed weights;
  * navigator chain (one draw per 2 ticks, deterministic, forward-dominated, other envs untouched);
  * 5-way split;
  * speed / hazard.

## Caveats
1. **The screening rule's fall guard was too tight for the question.**
   * With 600 episodes, 1.2 % vs 2.5 % falls is 7 vs 15 events.
   * The guard excluded every candidate that reached teacher speed, so the confirmatory n arm (S3) is not a speed
     walker. The speed question is answered only by the **exploratory** arms of amendment 1.
   * The amendment was written before evaluation, but after seeing the screening numbers.
2. **The speed-matched teacher scales only the forward command.** With an unchanged yaw-rate command, turns become
   tighter. "Slower teacher" therefore also means a slightly different path geometry. Its static collisions and falls
   did not rise.
3. **Only one recipe per mechanism.** One PPO budget (80 iterations; 2 speed weights) and one weighting scheme for
   DAgger. A longer PPO run with a fall- or turn-rate term might keep the speed without the falls; this was not tried.
4. **3 walker seeds, confounded with the navigator nets** (as in L-C / L-C2).
5. **The isolated chain test is a first-order Markov approximation** of the navigator's commands. It underestimates
   long turn bouts, so its yaw deficit is an upper bound. The mechanism reading (wide turns → static collisions /
   falls) is exploratory.
6. **Energy is analytical** (E1-v2 int8, L-C accounting).
   * The teacher is priced as int8.
   * The slowed teacher costs more per metre (196 µJ/m) only because it is slower.
   * Tracking errors for g are measured against the scaled command it received.
7. **"Speed"** is Σpath/Σt (the L-C2 definition). The path includes trunk sway, so a walker that sways more looks
   slightly faster.

## Reproduce
```bash
cd thesis; export OMP_NUM_THREADS=1; PY=.venv/bin/python; A=archive/LC3_speed_tracking
(cd $A && sha256sum -c preregistration.sha256 choice.sha256 preregistration_amendment1.sha256)
gunzip -k $A/results/episodes.jsonl.gz $A/results/episodes_exploratory.jsonl.gz      # raw rows are stored gzipped
$PY scripts/lc3_parity.py --per-net 4 --out $A/parity                                   # 120/120 vs archived L-C/L-C2 rows
# speed-weighted DAgger data (from the L-C2 rounds), training (per seed: S2a, S2b, S3; ~13 min/seed on the GPU)
for k in 0 1 2; do for r in 1 2; do $PY scripts/lc3_weight_data.py data/lc2_data/r${r}_s$k.npz data/lc3_data/sw_r${r}_s$k.npz; done; done
for k in 0 1 2; do bash scripts/lc3_train.sh $k; done
# calibration (4200 episodes) -> calibration.json + S1 gain checkpoints
$PY scripts/lc3_select.py gain-ckpts
$PY scripts/lc3_run.py --base 90000 --n 100 --workers 3 --no-traj $($PY scripts/lc3_select.py calib-specs) --out $A/results/calib/episodes.jsonl
$PY scripts/lc3_select.py calibrate
# screening (4200 episodes) -> choice.json (refuses to overwrite)
$PY scripts/lc3_run.py --base 90500 --n 200 --workers 3 --no-traj $($PY scripts/lc3_select.py screen-specs) --out $A/results/screen/episodes.jsonl
$PY scripts/lc3_select.py screen
# evaluation: 15000 confirmatory (~41 min) + 6000 exploratory (~16 min) on 3 workers
$PY scripts/lc3_run.py --base 93000 --n 1000 --workers 3 --arms b_teacher,c_snn,e_lc2,n_lc3,g_tslow --out $A/results/episodes.jsonl
$PY scripts/lc3_run.py --base 93000 --n 1000 --workers 3 --spec x_s2a=c_snn,assets/lc3/s2a_ppo_w2/lc3_ppo_w2_s{k}.pt,1.0 \
    --spec x_s1=c_snn,assets/lc3/s1_gain/lc3_gain_s{k}.pt,1.0 --out $A/results/episodes_exploratory.jsonl
$PY scripts/lc3_rerun_check.py --per-net 3 --out $A/determinism                         # 63/63
# analyses, isolated walking, chain test, figures + GIFs
$PY scripts/lc3_analysis.py fullstack; $PY scripts/lc3_explore.py
S="--spec teacher=teacher"; for k in 0 1 2; do S="$S --spec t2c_sp_s$k=data/l9_final/t2c_sp_s$k.pt --spec lc2_s$k=data/lc2_final/lc2_s$k.pt --spec lc3_s$k=assets/lc3/s3_dagger_sw/lc3_dsw_s$k.pt --spec xs2a_s$k=assets/lc3/s2a_ppo_w2/lc3_ppo_w2_s$k.pt --spec xs1_s$k=assets/lc3/s1_gain/lc3_gain_s$k.pt"; done
$PY scripts/l9b_walktest.py --set heldout_b $S --workers 3 --out $A/results/walk/walk_heldout_b.json; $PY scripts/lc3_analysis.py walk
$PY scripts/lc3_navchain_walk.py --walker teacher --walker data/l9_final/t2c_sp_s0.pt ...  --out $A/results/navchain/navchain_all_candidates.json
MUJOCO_GL=egl $PY scripts/lc3_figures.py; $PY scripts/lc3_gif_compress.py
```
The calibration and screening ran with 2 workers under `logs/gate_run.sh`, an RSS gate. Each episode is
self-contained, so the worker count does not change any row.

## Files
| file | content |
|---|---|
| `preregistration.json/.sha256`, `preregistration_amendment1.json/.sha256`, `choice.json/.sha256`, `calibration.json` | locks and mechanical choices |
| `results/episodes.jsonl.gz` | 15000 confirmatory evaluation rows (5 arms × 3 nets × 1000 seeds; 75 with trajectories) |
| `results/episodes_exploratory.jsonl.gz` | 6000 exploratory rows (x_s2a, x_s1) |
| `results/calib/episodes.jsonl`, `results/screen/episodes.jsonl` | 4200 calibration and 4200 screening rows |
| `results/walk/walk_heldout_b.json`, `walk_heldout_b_summary.txt` | isolated walking, 16 walkers × 140 episodes |
| `results/navchain/navchain_all_candidates.json` | navigator-chain isolated speeds per command |
| `analysis_fullstack.{json,md}` | pre-registered analysis |
| `analysis_exploratory.{json,md}` | amendment-1 analysis |
| `analysis_walk.{json,md}` | isolated walking analysis |
| `parity/parity.json` | parity vs archived rows (120/120) |
| `determinism/rerun_check.json` | own-row re-run check (63/63) |
| `replay_check.json` | GIF replays (11/11 match) |
| `figures/fig_outcomes_speed.png`, `fig_calibration.png`, `fig_screening.png`, `fig_navchain.png` | figures |
| `figures/lc3_5arms_avoid_net0_seed93023.gif`, `lc3_5arms_allfail_net0_seed93011.gif`, `lc3_fullstack_net0_seed93023.gif` | GIFs |
| `figures/frames/` | start / mid / end PNGs, 5-arm strips, chase strip |
| `logs/` | `train/` (progress + 9 training logs) |
| | calibration / screening / evaluation runner logs |
| | `gate_run.sh` |
| | `memwatch.sh`, `memwatch_eval.log` |
| | analysis / figure / walk logs |
| | code sha256 snapshots |
| `pilot/` | exploratory pilots (seed 999): PPO, distillation, gain, chain tests. Never evaluated |

New scripts (additive):
* hash-locked by the pre-registration: `scripts/lc3_core.py`, `lc3_run.py`, `lc3_ppo.py`, `lc3_weight_data.py`,
  `lc3_select.py`, `lc3_analysis.py`, `lc3_parity.py`, `lc3_navchain_walk.py`, `lc3_train.sh`, `lc3_prereg.py`;
* locked by the amendment: `lc3_amend1.py`, `lc3_explore.py`;
* output only: `lc3_rerun_check.py`, `lc3_figures.py`, `lc3_gif_compress.py`.

Test: `tests/test_lc3_speed_tracking.py`.

Weights (git-ignored), all in `assets/lc3/`:
* `s1_gain/lc3_gain_s{k}.pt`
* `s2a_ppo_w2/` and `s2b_ppo_w1/`: PPO weights + critics + logs
* `s3_dagger_sw/lc3_dsw_s{k}.pt` (= n_lc3)
* `calib/`: gain grid
* `pilot/`

Data: `data/lc3_data/sw_r{1,2}_s{k}.npz`, the weighted DAgger data, 751 MB.

Debug log: `docs/debug-log/2026-12-04_lc3-rss-budget-gating.md`.
