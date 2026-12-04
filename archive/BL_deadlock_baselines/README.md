# BL — Do trivial deadlock breakers match the plasticity gains?

_2026-12-03, 15:20 → 21:50 EET · Track BL of W2 · PC 2 (Linux, MuJoCo 3.17.0, Python 3.11) · ≤ 5 workers, ≤ 5.1 GB RSS
(measured) · nothing committed · new scripts `scripts/bl_*.py` only; no shared module or other archive edited._

**Motivation.** The audit (`../AU_experiment_audit/` problem A) found that the two largest plasticity gains are mostly
timeouts turned into successes, and that frozen-net timeouts are often standstill deadlocks:

* ThreshAdapt on the E1 trap maps: +18.6 success, −22.8 timeouts.
* e-prop under P1 sensor dropout 0.20: +10.2 success, of which −7.0 are timeouts.

The frozen net brakes, then gets the same input on every step, so it keeps braking.

**Question.** Does a trivial, non-learning deadlock breaker added to the frozen net match these gains?

## TL;DR

1. **E1 (ThreshAdapt): partly a deadlock effect, but ThreshAdapt adds more.**
   * Frozen + escape reflex gains **+11.5 [+6.2, +17.6]** (Holm p 0.002), which is 62 % [34, 109] of ThreshAdapt's +18.6.
   * ThreshAdapt − escape = +7.1 [−1.0, +15.4]: not significant (Holm p 0.21) and not equivalent (TOST ±5 p 0.68).
     Pre-registered verdict: **inconclusive**.
   * ThreshAdapt − ε-noise = +12.2 [+4.6, +20.1], Holm p 0.018: **plastic better**.
   * Secondary S1 is the decisive result. Adding the same escape reflex on top of ThreshAdapt gives
     **TA+escape − escape = +14.3 [+7.7, +21.3]** (Holm p 3e-4) and TA+escape − TA = +7.3 [+3.6, +12.1].
   * So **ThreshAdapt does more than break deadlocks**. Once deadlocks are broken for both arms, it still adds about
     14 pts, and it is the only arm with a positive learning-curve slope (TA+escape +0.42 pts/episode, vs Frozen p 0.023).
   * Without the 5 sliding-door layouts the picture is the same: escape +15.4, TA − escape +10.1 [−0.5, +21.0],
     TA+escape − escape +19.4.
2. **P1 dropout (e-prop): not a deadlock effect.**
   * The escape reflex removes every deadlock: timeouts −9.8, deadlock timeouts 11.9 → 0 %. But those robots then
     crash into static obstacles (+11.3 pts), so success rises only **+1.4 [+0.1, +2.8]** (Holm p 0.15).
   * ε-noise: +0.9 [−0.5, +2.2].
   * **e-prop − escape = +8.8 [+7.1, +10.4]** and e-prop − noise = +9.3 [+7.7, +11.0], both Holm p < 1e-16:
     **plastic better**.
   * The breakers match only 14 % [0, 27] and 8 % [−6, 20] of the e-prop gain.
   * e-prop also lowers moving-obstacle collisions (−5.1). Its gain is already there in episodes 0–4
     (29.5 vs 18.3 %) and its learning-curve slope is flat.
3. **Other shifts (secondary S4, Holm over 12).**
   * **cmd_latency: ε-noise reproduces ThreshAdapt's pre-registered "adapts" gain.**
     * noise − Frozen = +3.1 [+1.5, +4.6] (Holm p 0.001).
     * ThreshAdapt − noise = +0.5 [−1.0, +2.1], TOST ±5 p 8e-8, so **equivalent**.
     * Escape is inert here: no deadlocks occur under latency (0.4 % timeouts).
     * Caveat: this is a secondary contrast with ±5 bounds, while ThreshAdapt's whole effect is only +3.6.
   * steer_bias: escape is inert (equivalent to Frozen, TOST p 1e-100), as predicted, because "brake" becomes a
     0.7 rad/s spin. Noise costs −11.4.
   * none: escape is bit-for-bit inert in outcomes (Δ 0.0); noise costs −2.6 (more moving collisions).
4. **Deadlock relabel (S3).** A "deadlock timeout" is a timeout containing ≥ 5 s within 0.10 m of one point.
   * Frozen SNN v2 on E1: 16.6 % of episodes, i.e. 61 % of its timeouts. ThreshAdapt: 2.9 %.
   * Frozen old nets under dropout: 11.9 % (62 % of timeouts). e-prop: 6.3 %.
   * So e-prop's −7.0 timeouts are −5.6 deadlock and −1.4 wandering. Escape removes all deadlocks in both families.
5. **Bit-identity.**
   * Before anything else: 180 rows from 3 units (Frozen SNNv2, ThreshAdapt, Frozen SNN, e-prop SNN) were identical
     to the archived PC-2 rows.
   * The S3 re-runs of every reference arm were also identical: **19,800 / 19,800 rows**
     (E1 3600, dropout 7200, cmd_latency 3600, steer_bias 3600, none 1800).
   * All 24 GIF replays match their logged rows.
6. **Analysis-only extras.**
   * D-A noiseless arms with the programmed net as the unit (n = 3): **only the ideal e-prop gain and "e-prop dev
     L64/L32/L16 > Frozen float" survive** at df 2. "L32 linear keeps 101 % of the gain" does not (per-net 30 / 117 /
     149 %, p 0.11), nor does "L8 breaks learning" (−1.8 / −13.1 / −35.3, p 0.23). See §6.
   * The realistic L32 and L16 arms survive the same aggregation in sign (3/3 nets), but only L16 reaches p < 0.05
     at df 2.
   * The 5-way split of every main-archive contrast is in `analysis/split5_archives.md` (§7).

![outcomes](figures/fig_bl_outcomes.png)

## 1. Design (pre-registered)

`preregistration.json` (sha256 `d295e9cc…b6e5`, `preregistration.sha256`) was written at **15:57**. That was before any
evaluation episode of a new arm and before any screening result was read. Only the 3-unit repro re-runs of existing
arms had been done. The selection rule was applied mechanically by `scripts/bl_choose.py` → `choice.json` (sha256
`e17ea4fe…a182`, 16:27). The evaluation started at 16:28.

> **Lead timing check (2026-12-03).** The screening run was launched at 15:55:42, about 80 s *before* the pre-registration file was written (15:57:01). Its CSV was finished at 16:10, so no screening result existed when the pre-registration was written. The selection rule in it is mechanical, and `choice.json` follows it. Read this as 'pre-registered before results', not 'before launch'.

| item | choice |
|---|---|
| escape reflex | Odometry comes only from the robot's own observation: p = −goal_vec (obs[-5:-3]). Trigger: \|p_t − p_{t−k}\| < 0.10 m and ≥ k since the episode start or the last escape. Action: turn left or right (drawn from the breaker's own RNG) for 1 s, then return control. The net keeps receiving every observation. **Chosen k = 2 s, no forward phase** (= the AU proposal). |
| ε-noise | ε-greedy: with probability ε the executed action is uniform over the 4 actions. **Chosen ε = 0.1.** |
| screening | 6 escape configs (k ∈ {1, 2, 4} s × forward 0 / 0.5 s) and 3 noise levels (ε ∈ {0.03, 0.1, 0.3}). SNN v2 on the 12 P3 screening trap layouts with **fresh unit seeds 47000–47011** (env 4,700,000–4,701,129). Old nets under dropout 0.20, **seeds 47100–47101** (env 4,710,000–4,710,129). Disjoint from every range in AU §3.1, P4 collection (9 M+), T2 (20000+, 30000–30149) and P2 (990000+). Score = mean of trap and dropout success. Screening table in `choice.json`: Frozen 48.9 / 15.0; escape k2 53.1 / 20.6; noise 0.1 52.2 / 18.9; noise 0.3 41.7 / 9.4. |
| evaluation units | Identical to the archived PC-2 units, so rows pair with the existing Frozen and plastic rows. E1: `P4_dr_ceiling/ref_pc2/e1`, 60 units. Dropout: D-A `grid_t1`, old nets × seeds 7000–7039, 120 units. cmd_latency / steer_bias: ref_pc2, 120 units each. none: ref_pc2, 60 units. 30 episodes per unit. |
| arms | Frozen+escape and Frozen+noise on every experiment, plus ThreshAdapt+escape on E1 (secondary). |
| primary | 8 contrasts, Holm: E1 escape − Frozen, noise − Frozen, TA − escape, TA − noise. Dropout: the same with Frozen SNN and e-prop. TOST ±5 on the 4 plastic − breaker contrasts, Holm over those 4. |
| secondary | S1: TA+escape vs escape / TA. S2: 5-way split. S3: deadlock relabel (reference arms re-run with the BL runner). S4: other shifts. S5: E1 without sliding doors. S6: learning-curve slopes. |

The outcome split is exclusive, with priority reached > collision (static | moving) > fall > timeout.

## 2. Commands (repo root, `OMP_NUM_THREADS=1`)

```
.venv/bin/python scripts/bl_runner.py --exp e1,cmd_latency,drop --units 1:31000,0:8000,0:7000 \
   --arms-json archive/BL_deadlock_baselines/repro/repro_arms.json --out archive/BL_deadlock_baselines/repro --workers 5
.venv/bin/python scripts/bl_repro_check.py archive/BL_deadlock_baselines/repro e1 cmd_latency drop     # 180/180
.venv/bin/python scripts/bl_runner.py --exp screen_trap,screen_drop --arms-json archive/BL_deadlock_baselines/screen/screen_arms.json \
   --out archive/BL_deadlock_baselines/screen --workers 5                                               # 31 min
.venv/bin/python scripts/bl_choose.py                                                                   # -> choice.json
.venv/bin/python scripts/bl_runner.py --exp e1,drop,cmd_latency,steer_bias,none \
   --arms-json archive/BL_deadlock_baselines/eval/eval_arms.json --out archive/BL_deadlock_baselines/eval --workers 5   # 134 min
.venv/bin/python scripts/bl_runner.py --exp e1,drop,none,cmd_latency,steer_bias \
   --arms-json archive/BL_deadlock_baselines/eval/eval_ref_arms.json --out archive/BL_deadlock_baselines/eval_ref --workers 4  # 181 min
.venv/bin/python scripts/bl_repro_check.py archive/BL_deadlock_baselines/eval_ref e1 drop none cmd_latency steer_bias  # 19800/19800
.venv/bin/python scripts/bl_analysis.py main ; .venv/bin/python scripts/bl_analysis.py extras ; .venv/bin/python scripts/bl_figures.py
MUJOCO_GL=egl .venv/bin/python scripts/bl_gifs.py <exp> <net> <seed> <ep> <name>     # see logs/gifs.sh
```

Episode counts:

| run | episodes |
|---|---|
| repro | 180 |
| screening | 5,400 |
| evaluation (new arms) | 30,600 |
| reference re-runs | 19,800 |
| **total** | **55,980** |

## 3. Results — primary (`analysis/main.md` has everything)

Δ = arm A − arm B in pts of episodes, mean over paired units with a bootstrap 95 % CI.

| contrast | n | Δ success | p (Holm) | TOST ±5 p (Holm) | Δ timeout | Δ static | Δ moving | Δ fall | verdict |
|---|---|---|---|---|---|---|---|---|---|
| E1 escape − Frozen | 60 | **+11.5 [+6.2, +17.6]** | 3e-4 (0.002) | — | −13.7 | +2.0 | −0.1 | +0.3 | breaker helps |
| E1 noise − Frozen | 60 | +6.4 [+2.0, +11.3] | 0.010 (0.041) | — | −17.5 | +8.4 | +1.1 | +1.6 | breaker helps |
| E1 ThreshAdapt − escape | 60 | +7.1 [−1.0, +15.4] | 0.10 (0.21) | 0.68 (1) | −9.1 | +2.8 | −0.2 | −0.6 | **inconclusive** |
| E1 ThreshAdapt − noise | 60 | +12.2 [+4.6, +20.1] | 0.004 (0.018) | 0.96 (1) | −5.3 | −3.7 | −1.4 | −1.8 | **plastic better** |
| dropout escape − Frozen | 120 | +1.4 [+0.1, +2.8] | 0.050 (0.15) | — | −9.8 | **+11.3** | −3.9 | +1.0 | n.s. |
| dropout noise − Frozen | 120 | +0.9 [−0.5, +2.2] | 0.21 (0.21) | — | −2.6 | +1.4 | +0.1 | +0.1 | n.s. |
| dropout e-prop − escape | 120 | **+8.8 [+7.1, +10.4]** | 1e-18 (1e-17) | 1 (1) | +2.8 | −9.3 | −1.2 | −1.1 | **plastic better** |
| dropout e-prop − noise | 120 | **+9.3 [+7.7, +11.0]** | 2e-19 (2e-18) | 1 (1) | −4.4 | +0.6 | −5.2 | −0.2 | **plastic better** |

Reference (archived rows): E1 ThreshAdapt − Frozen +18.6 [+10.9, +26.7]; dropout e-prop − Frozen +10.2 [+8.5, +11.9].
Wilcoxon agrees in direction and significance for every row (`main.json`). MDE80: E1 7–12 pts, dropout 2–2.4 pts.
The E1 TA − escape contrast is therefore under-powered for differences below about 12 pts.

**Fraction of the plastic gain matched by the breaker** (descriptive):

| | escape | noise |
|---|---|---|
| E1 | 0.62 [0.34, 1.09] | 0.34 [0.11, 0.66] |
| dropout | 0.14 [0.00, 0.27] | 0.08 [−0.06, 0.20] |

### Secondary

**S1: ThreshAdapt with the deadlocks already broken (E1, Holm over 2).**
* TA+escape − escape: **+14.3 [+7.7, +21.3]**, p_Holm 3e-4. Timeouts −11.2, static −2.6.
* TA+escape − ThreshAdapt: +7.3 [+3.6, +12.1], p_Holm 0.0015. Static −5.4.
* TA+escape reaches 53.3 % success, the best arm on E1. The ceiling reaches 77.8 %.

**S5: E1 without the 5 sliding-door layouts (45 units, unadjusted).**

| contrast | Δ success |
|---|---|
| escape − Frozen | +15.4 [+8.7, +23.2] |
| noise − Frozen | +10.7 [+6.1, +16.1] |
| TA − escape | +10.1 [−0.5, +21.0] (p 0.079) |
| TA − noise | +14.7 [+4.9, +25.1] |
| TA − Frozen | +25.5 [+16.0, +35.4] |
| TA+escape − escape | +19.4 [+11.1, +28.3] |

The static trap layouts contain no movers (Δ moving ≡ 0).

**S6: learning curves** (unit OLS slope in pts/episode; first 5 → last 5 episodes).

| | arm | slope [95 % CI] | first 5 → last 5 | vs Frozen |
|---|---|---|---|---|
| E1 | Frozen | −0.09 | 31 → 25 | |
| E1 | escape | −0.05 | 43 → 38 | |
| E1 | noise | −0.13 | | |
| E1 | ThreshAdapt | +0.23 [−0.09, +0.56] | 38 → 43 | p 0.13 |
| E1 | TA+escape | **+0.42 [+0.06, +0.80]** | 45 → 56 | **p 0.023** |
| dropout | e-prop | −0.07 | 29.5 → 27.0 | |
| dropout | Frozen | −0.12 | 18.3 → 18.2 | |

On dropout the e-prop gain is present from episode 0. It is a within-episode (fast) effect, not a learning curve
across episodes.

**S3: deadlock relabel** (% of episodes; re-runs bit-identical to the archive).

| exp | arm | success | timeout | deadlock timeout | wandering timeout | any ≥ 5 s standstill | overridden decisions | escapes / ep |
|---|---|---|---|---|---|---|---|---|
| E1 | Frozen | 27.4 | 27.3 | **16.6** | 10.7 | 16.9 | 0 | 0 |
| E1 | ThreshAdapt | 46.0 | 4.6 | 2.9 | 1.6 | 6.9 | 0 | 0 |
| E1 | Frozen+escape | 38.9 | 13.7 | 0.0 | 13.7 | 0.0 | 0.8 % | 0.24 |
| E1 | Frozen+noise | 33.8 | 9.8 | 0.5 | 9.3 | 4.0 | 7.5 % | 0 |
| E1 | TA+escape | 53.3 | 2.4 | 0.0 | 2.4 | 0.0 | 0.3 % | 0.10 |
| dropout | Frozen | 17.5 | 19.3 | **11.9** | 7.4 | 28.4 | 0 | 0 |
| dropout | e-prop | 27.7 | 12.3 | 6.3 | 6.0 | 15.7 | 0 | 0 |
| dropout | Frozen+escape | 18.9 | 9.5 | 0.0 | 9.5 | 0.0 | 4.0 % | 1.12 |
| dropout | Frozen+noise | 18.4 | 16.8 | 9.8 | 7.0 | 24.4 | 7.5 % | 0 |
| cmd_latency / steer_bias / none | all arms | — | ≤ 2.0 | 0.0 | ≤ 2.0 | ≤ 0.1 | — | ≤ 0.01 |

Reading of S3:
* On E1 the escape reflex turns the 16.6 pts of deadlock timeouts into about +11.5 success, +3 wandering timeouts
  and +2 static collisions.
* Under dropout the same reflex turns them almost entirely into static collisions. The old nets stall in front of
  obstacles, and a blind 1 s turn hits them; the GIF shows this happening.
* ThreshAdapt's E1 gain (−22.8 timeouts) is about −13.7 deadlock plus −9.1 wandering. The breakers do not fix
  wandering loops; ThreshAdapt does.

**S4: other shifts (Holm over 12).**

| shift | contrast | Δ success | p (Holm) | TOST ±5 p |
|---|---|---|---|---|
| cmd_latency | escape − Frozen | 0.0 | 1 | <1e-10 |
| cmd_latency | noise − Frozen | **+3.1 [+1.5, +4.6]** | 0.001 | |
| cmd_latency | TA − escape | +3.6 [+2.1, +5.1] | 5e-5 | |
| cmd_latency | TA − noise | **+0.5 [−1.0, +2.1]** | 1 | **8e-8 (equivalent)** |
| steer_bias | escape − Frozen | −0.1 [−0.2, +0.1] | 1 | 1e-100 |
| steer_bias | noise − Frozen | −11.4 | 9e-27 | |
| steer_bias | TA − escape | −25.1 | | |
| steer_bias | TA − noise | −13.8 | | |
| none | escape − Frozen | 0.0 | | |
| none | noise − Frozen | −2.6 [−4.2, −0.9] | 0.02 | |
| none | TA − escape | −0.3 | | equivalent |
| none | TA − noise | +2.3 [+0.4, +4.0] | 0.096 | |

![forest](figures/fig_bl_forest.png)

## 4. Verdicts against the pre-registered criteria

| criterion | verdict |
|---|---|
| E1 escape breaks deadlocks usefully (> Frozen, Holm) | **yes**: +11.5 |
| E1 noise > Frozen | **yes**: +6.4 |
| E1 ThreshAdapt vs escape | **inconclusive**: +7.1, neither different nor equivalent |
| E1 ThreshAdapt vs noise | **plastic better**: +12.2 |
| dropout escape > Frozen | **no**: +1.4, Holm p 0.15 |
| dropout noise > Frozen | **no** |
| dropout e-prop vs escape / noise | **plastic better** (+8.8 / +9.3) |
| S1: TA adds once deadlocks are broken | **yes**: +14.3 |
| S4: steer_bias / none escape ≈ Frozen (predicted) | **confirmed** (TOST) |
| S4: cmd_latency ThreshAdapt ≈ noise | **equivalent** (not predicted) |

**Answer.** The two headline plasticity gains are **not** reproduced by trivial deadlock breakers.
* e-prop on dropout is clearly not a deadlock effect: the breakers give +1 pt against +10.
* About 60 % of ThreshAdapt's E1 gain can be had from a 2 s-stall → 1 s-random-turn reflex. But ThreshAdapt still
  adds +14 pts on top of the same reflex and shows a positive learning-curve slope there. So E1 should be described
  as **"part deadlock escape, part genuine within-unit adaptation"**.
* The small cmd_latency "adapts" gain (+3.6) is matched by 10 % random actions (secondary result). It should no
  longer be attributed to adaptation without a further control.

## 5. GIFs (`gifs/`; < 400 KB; top-down, trails; 4 panels; key frames in `*_strip.png`, inspected)

Each panel replays its arm from episode 0 of the unit, with plastic state and breaker RNG carried. All 24 replays
equal their CSV rows (`gifs/replay_check.json`). The episodes were picked after seeing the rows (exploratory), to
show both wins and failures.

| GIF | Frozen | escape | noise | plastic arm |
|---|---|---|---|---|
| `e1_U116_net0_seed31004_ep0.gif` (U-trap; same episode as AU) | Stops at the U mouth at about 6 s and **brakes motionless until 60 s** (standstill counter 54 s), so the episode times out. | One random right turn at about 8 s; the net then drives **around** the U and **reaches the goal at 26.4 s**. | Drifts into the U and hits the back wall at 16.8 s. | ThreshAdapt also brakes for about 26 s, then creeps into the U and hits the back wall at 38.7 s. |
| `e1_endgap121_net0_seed31006_ep0.gif` (wall with a gap at one end) | **Wandering loop**: it shuttles left and right along the underside of the wall for 60 s and is never still for ≥ 5 s, so it times out. | Never triggers until 59.8 s and times out the same way. The reflex cannot fix loops. | A random action pushes it out of the loop towards the open end; it passes the gap and **reaches at 36.4 s**. | ThreshAdapt drifts out of the loop after about 35 s and **reaches at 46.6 s**. |
| `drop_net2_seed7013_ep0.gif` (P1 dropout, old net 2) | Dithers near the start among obstacles, later drifts towards the goal and times out close to it. | Three escapes in the first 11 s; the third random turn drives it **into the adjacent obstacle (static collision, 11.0 s)**. This is the S3 mechanism. | Wanders, stands still for 14.7 s next to obstacles, then a random "left" drives it into one (53.5 s). | e-prop drives a smooth path through the field and **reaches at 22.7 s**. |
| `cmd_latency_net0_seed8005_ep0.gif` (latency 25 decisions) | Latency-induced zig-zag, loops near the goal, and a mover hits it at 34.7 s. | Same as Frozen (never triggers). | Also zig-zags, but reaches at 24.5 s. | ThreshAdapt drives an almost straight, damped path and reaches at 12.9 s. Qualitatively different from noise, even though the success rates are equivalent. |
| `steer_bias_net1_seed8000_ep3.gif` (steer_bias 0.7) | Curves right along the bottom wall and reaches at 23.2 s. | Same as Frozen. | A random step puts it in a mover's path (hit at 9.6 s). | ThreshAdapt picks "forward" early and curves into a static obstacle at 11.9 s (the known S4′ failure). |
| `none_net0_seed8000_ep1.gif` (no shift) | Reaches at 13.8 s. | Same as Frozen. | Hit by a mover at 10.0 s. | ThreshAdapt reaches at 14.2 s. |

## 6. Analysis-only: D-A noiseless device arms with the programmed net as the unit (`analysis/da_n3.md`)

Per-net Δ is the mean over 40 seeds × 30 episodes. The t-test is over the 3 per-net values (df 2).

| tier-1 claim (grid_t1 README) | per-net Δ (nets 0 / 1 / 2) | n = 3 result | survives? |
|---|---|---|---|
| ideal e-prop − Frozen +10.2 | +9.1 / +12.2 / +9.2 | [+5.8, +14.6], p 0.01 | **yes** |
| L64 linear keeps 74 % | e-prop dev − Frozen dev +9.3 / +7.7 / +5.6; retained 103 / 63 / 60 % | [+2.9, +12.2], p 0.02 | **yes** (gain > 0); retention CI wide |
| **L32 linear keeps 101 %** | +2.8 / +14.3 / +13.8; retained 30 / 117 / 149 % | [−5.9, +26.5], p 0.11 | **no**: 3/3 positive but not significant; "keeps the gain" rests on 2 nets |
| L16 linear +2.3 (23 %) | +3.4 / −1.3 / +4.8 | p 0.33, 2/3 | **no** |
| L8 linear breaks learning (−16.7 vs Frozen dev) | −1.8 / −13.1 / −35.3 | p 0.23 | **no** as a contrast vs Frozen dev (driven by the lucky Frozen dev L8 net 2, +34.3) |
| L8 linear vs Frozen float | −2.7 / −5.0 / −1.0 | [−7.9, +2.1], p 0.13 | **no** at df 2, though 0/3 nets are positive |
| e-prop dev L32 / L16 linear vs Frozen float | +8.0 / +11.6 / +6.3 and +3.4 / +5.1 / +5.2 | p 0.031 / 0.015 | **yes**: device e-prop beats the frozen float net |
| realistic L32 nl2 s2 d5 keeps 91 % (120 device instances) | +4.6 / +12.8 / +10.4 | p 0.063, 3/3 | yes at the instance level (120 draws); sign-consistent across nets |
| realistic L16 +2.4 | +2.9 / +2.0 / +2.4 | [+1.3, +3.6], p 0.012 | **yes** |
| Anchor-only ≈ 0 | −1.3 / −1.9 / 0.0 | p 0.2 | yes |

The deadlock link holds here too. Programming error alone lowers timeouts: Frozen dev L16 − Frozen float timeouts are
−8.0 / −16.9 / −9.8 per net (cf. AU problem A). The D-A "gain retained" numbers should be read against matched
Frozen-dev rows that already have fewer deadlocks.

## 7. Analysis-only: 5-way split of the main archives' contrasts (`analysis/split5_archives.md`, `.json`)

Selected rows. Δ is in pts. The full table (P3 PC-1, P4 ref_pc2 + new arms, P1 PC-1, D-A) is in the file.

| archive | contrast | Δ success | Δ timeout | Δ static | Δ moving | Δ fall |
|---|---|---|---|---|---|---|
| P3 (PC 1) e1 | ThreshAdapt − Frozen | +19.9 | −22.3 | +2.0 | +0.9 | −0.4 |
| P3 mech_e1 | TA epreset − Frozen | +7.0 | −21.6 | **+14.8** | −0.1 | −0.2 |
| P3 mech_e1 | TA shufneuron − Frozen | +2.9 | −3.6 | +1.1 | −0.3 | −0.1 |
| P4 ref_pc2 e1 | ThreshAdapt − Frozen | +18.6 | −22.8 | +4.8 | −0.3 | −0.3 |
| P4 e1 | DR-frozen − Frozen | +8.3 | −13.1 | +7.2 | −2.3 | −0.1 |
| P4 e1 | ceiling − Frozen | +50.4 | −24.2 | −25.1 | −1.3 | +0.2 |
| P4 e1 | TA@DR − Frozen | +13.6 | −25.7 | +15.2 | −2.4 | −0.7 |
| P4 ref_pc2 cmd_latency | ThreshAdapt − Frozen | +3.6 | −0.4 | −1.7 | −1.2 | −0.3 |
| P4 ref_pc2 steer_bias | ThreshAdapt − Frozen | −25.1 | +1.9 | +23.4 | −0.7 | +0.6 |
| P1 (PC 1) sensor 0.2 | e-prop − Frozen | +10.1 | −7.4 | +2.9 | −4.6 | −1.0 |
| P1 sensor 0.2 | e-prop epreset − Frozen | +6.4 | −3.3 | +0.1 | −3.4 | +0.1 |
| P1 sensor 0.2 | DR SNN − Frozen | +2.0 | −5.7 | +8.7 | −5.8 | +0.9 |
| P1 none | e-prop − Frozen | +2.0 | −2.7 | +5.8 | −4.4 | −0.7 |
| D-A L32 linear | e-prop dev − Frozen dev | +10.3 | −6.3 | +1.9 | −6.0 | +0.2 |
| D-A L16 linear | e-prop dev − Frozen dev | +2.3 | +3.0 | −6.9 | +0.9 | +0.7 |

Observations (exploratory):
* Every "timeout reducer" (TA epreset, DR, TA@DR) pays in static collisions, exactly like the escape reflex. Only the
  ceiling and full ThreshAdapt convert timeouts into successes.
* The P3 per-episode-reset control of ThreshAdapt behaves like a deadlock breaker: the same −21.6 timeouts, but most
  become static collisions.
* e-prop's P1 signature is "fewer timeouts **and** fewer moving collisions", which no breaker reproduces.

## 8. Caveats

* The breaker parameters were tuned on screening for success, which is the fair best case. The screening gains were
  small (+4 trap, +5.6 dropout), so the breakers are not straw men. Other breakers might do better: smarter escape
  directions (e.g. turn toward the free LiDAR side), a forward phase, or Gaussian logit noise. Escape+forward was in
  the grid and lost on screening.
* E1 TA − escape is under-powered (MDE80 ≈ 12 pts). "Inconclusive" means the data cannot tell a gap of 0–15 pts
  apart. S1 is the stronger test, but it is secondary.
* cmd_latency equivalence (TA ≈ noise) is a secondary result. The ±5 bound is wider than the whole TA effect
  (+3.6), so "equivalent within ±5" is weak. The point estimate is +0.5, and noise reaches 86 % of TA's gain.
* The deadlock relabel uses obs odometry (goal_vec), the same signal the reflex uses. 0.10 m / 5 s is a definition
  and was not tuned.
* The dropout breakers act on the old ALIF nets, whose encoder is stochastic, so they are not a fixed point. Their
  deadlocks are shorter-lived than SNN v2's (28 % of episodes contain a ≥ 5 s standstill, 11.9 % are deadlock timeouts).
* GIF episodes were picked after seeing the rows.
* PC-1 archives (P3, P1) are distributional, not row-identical, on PC 2 (P4 §2). §7 uses their own rows.
* No debug-log entry: no non-trivial problem occurred. The only fix was a GIF misnamed "U11" (unit 31006 is layout
  121), corrected before archiving.

## 9. Files

* `preregistration.json` / `.sha256`, `choice.json` / `.sha256`
* `repro/` (3-unit repro, `repro_check.json`), `screen/` (screening CSVs + arms)
* `eval/<exp>/episodes_<exp>.csv` (new arms, with the BL columns n_override, n_escape, max_still_s, t_still5,
  final_dist), `eval_ref/<exp>/` (bit-identical reference re-runs with BL columns, `repro_check.json`)
* `analysis/main.{md,json}`, `analysis/split5_archives.{md,json}`, `analysis/da_n3.{md,json}`
* `figures/fig_bl_outcomes.png`, `figures/fig_bl_forest.png`
* `gifs/*.gif`, `*_strip.png`, `replay_check.json`
* `logs/` (`repro.log`, `screen.log`, `eval.log`, `eval_ref.log`, `gifs.log`, chain scripts)
* Scripts: `scripts/bl_runner.py`, `bl_repro_check.py`, `bl_choose.py`, `bl_analysis.py`, `bl_figures.py`, `bl_gifs.py`
