# E5 / E6 — dose-response and onset → offset → second shift for homeostatic threshold adaptation

**Date:** 2026-11-28 · **Track:** H of the weekend run (W1) · **Machine:** PC 2 (Linux, MuJoCo 3.17.0) ·
**Builds on:** `../R4_experiment_design/` (E5 / E6 rows, §5), `../P3_adaptation/` (ThreshAdapt η 2⁻¹⁰),
`../S4_homeostatic_gate/` (gate D30, `gate_choice.json`), `../S4b_gate_heldout/` ·
**Status:** done 2026-11-28 06:13 EET (all pre-registered units complete, 115,200 episodes, 112.7 min on 8 workers).
Nothing here is committed (the lead commits).

![E6 dose-response](fig_e6_dose_response.png)

## TL;DR

Pre-registration sha256 `290f2278…9ca5`, frozen before any episode. Arms: Frozen SNN v2, ThreshAdapt
(TA, M14, η 2⁻¹⁰), and TA with the S4′ efference-copy gate, its parameters locked. Effects are paired Δ in
success-rate points with bootstrap 95 % CIs over 120 units (3 nets × 40 seeds).

1. **E6, steer_bias (0.3 / 0.5 / 0.7 / 0.9 rad/s).**
   * **TA harm vs severity:** −8.2 / −16.4 / **−29.6** / −10.2 pts. Per-unit slope −1.0 [−1.4, −0.5] pts per 0.1 rad/s,
     Holm p 4e-5, so prediction P6.1 is supported.
   * **The curve is not monotone in points.** At 0.9 Frozen is at the floor (10.4 %), so TA can lose at most ~10 pts.
     Relative harm 1 − TA/F does grow monotonically: 0.11 → 0.25 → 0.59 → 0.98, meaning TA solves nothing at 0.9.
     The linear slope is therefore the pre-registered summary, not a good model of the curve.
   * **The gate blocks the harm at every severity** (P6.2 supported). Gated − F: −1.6 / −0.5 / −1.0 / −0.1, all
     TOST-equivalent within ±5 (Holm-4 p ≤ 2e-8).
   * **Leak at the mildest bias.** At 0.3 a small loss remains: −1.6 [−2.8, −0.5], Holm-8 p 0.039. The gate keeps
     20 % of TA's loss (R 0.20 [0.07, 0.32]) because it is closed only 43 % of the time there. This is the same
     partial-block pattern S4b saw on actuator_asym.
2. **E6, cmd_latency (10 / 15 / 25 / 35 steps × 40 ms).**
   * **TA gain grows with latency:** −1.0 / +0.8 / **+4.2** / **+6.9** pts. Slope +3.2 [+2.5, +3.9] pts per 10 steps,
     Holm p 1e-13, so P6.3 is supported. At 10–15 steps Frozen has no deficit and TA does nothing.
   * **The gate gives up most of the gain** (P6.4 supported). Gated − TA is −3.5 at 25 and −5.9 at 35 steps. Only
     15–18 % of the gain is kept, and gated − F is not significant at any latency (+0.8 [−0.8, +2.3] at 25).
   * **Partial non-replication of S4′.** S4′ criterion C2 (gated beats Frozen under latency, +1.4 [+0.1, +2.7]) does
     not replicate here on new units. The two estimates are compatible, but the gated latency benefit is not
     distinguishable from zero.
3. **Gate closure rises with severity on both shifts** (P6.5 supported, Holm p < 1e-90).
   * steer_bias: 0.43 / 0.64 / 0.71 / 0.73.
   * cmd_latency: 0.16 / 0.18 / 0.28 / 0.36.
   * The rise on latency is exactly what eats the latency gain.
4. **E5 (none ×10 → steer_bias 0.7 ×10 → none ×10 → cmd_latency 25 ×10, against a none ×30 → latency control on
   the same units and env seeds).** All four pre-registered predictions hold:
   * **TA, no drift cost after offset:** A − B over episodes 21–30 = −0.9 [−2.8, +1.1], TOST Holm p 1e-4.
   * **Gated, no drift cost:** +0.2 [−1.0, +1.5], TOST Holm p 3e-11.
   * **TA, no transfer to the second shift, positive or negative:** −1.0 [−3.5, +1.5], TOST Holm p 0.001.
   * **Gated, no transfer:** +0.1 [−0.2, +0.4], TOST Holm p 4e-51.
   * **Why:** TA's threshold drift during steer_bias (mean |Δθ| 0.033) returns to its no-shift level (0.019) within
     the first offset episode. Even the first offset episode shows no measurable cost (−1.7 [−10.0, +6.7]).
   * **Reading:** homeostatic adaptation here has a memory of seconds. There is no forgetting or drift cost, and also
     nothing that could transfer.
5. **E5 onset transient (secondary).** In the first steer_bias episode the gated arm loses −9.2 [−16.7, −2.5] vs
   Frozen, then −1.2 [−3.3, +0.9] in episodes 12–20. The likely cause is the EMA lag of the gate (β 2⁻⁶ ≈ 2.6 s)
   together with the Δθ carried from the no-shift phase. This explanation is not tested.

## 0. Progress log (EET)

| time | event |
|---|---|
| 04:14 | started; read R4 design (E5/E6, §5), P3, S4′, S4b READMEs, `gate_choice.json`, `p2_shifts.py`, `p2_runner.py`, `p3_runner.py`, `s4b_runner.py`, R4 severity screen. Wrote `scripts/e56_runner.py` (additive). |
| 04:17 | **Pre-registration frozen** before any E5/E6 episode: `preregistration.json`, sha256 `290f2278422e6800820af0e89c81715edd0e81c8379772897005da22b62a9ca5` (`preregistration.sha256`). (A first hash `e7c0defd…` was taken seconds earlier; the only edit before re-hashing corrected the timestamp inside the `status` string from 04:25 to 04:18. No episode had been run.) |
| 04:18 | **Bit-check:** `e56_runner.py --exp bitcheck` (new block runner, env rebuilt **every** episode as a stress test of the segment logic) reproduces S4′ gated steer_bias net 0 seed 8000, S4b Frozen and S4b ThreshAdapt actuator_asym net 0 seed 9200: **30/30 identical each; weight logs identical** (`bitcheck/bitcheck_result.txt`). |
| 04:18 | main run launched: `e56_runner.py --exp e5,e6 --workers 8` (3,600 tasks, 115,200 episodes), log `logs/main.log`. Analysis / figure / replay scripts written meanwhile and tested on partial E5 data (code only; no decision depended on it). |
| 06:11 | main run done (112.7 min, no errors). `e56_analysis.py` → `results.md/json`, figures (checked by eye; legend overlap in the E6 Δ panel fixed by extending the y-axis). |
| 06:12 | GIF rule applied (`e56_figures.py pick` → net 0, seed 9602, episode 21). A first render used seed 9600 by a typo on the command line; it was deleted, and the rule's unit was rendered (`logs/gif.log`). Replays match the CSV for all 21 episodes, all 3 arms. Frames checked. |

## 1. Design (pre-registered; `preregistration.json`)

| item | setting |
|---|---|
| arms | `Frozen SNNv2`; `ThreshAdapt SNNv2` η 2⁻¹⁰ (P3 `eta_choice.json`); `ThreshAdapt gated SNNv2` with `gate_choice.json` params verbatim (β 2⁻⁶, lo 0.2, hi 0.4, rev 2⁻⁵, gain 1). Runner checks the prereg hash, the gate-choice hash, param equality, and that every param is a number (not bool / str) |
| E6 cells | steer_bias 0.3 / 0.5 / 0.7 / 0.9 rad/s; cmd_latency 10 / 15 / 25 / 35 steps; onset 3 s |
| severity choice | R4 frozen screen (`../R4_shifts/README.md`): steer 0.2: 75 %, 0.35: 73 %, 0.5: 60 %, **0.7: 47 %**, 0.9: 12 %; latency 3–10: ~72 % (no deficit), 15: 62 %, **25: 47 %**, 35: 23 %, 50: 10 %. Levels span mild (≈ no frozen deficit) → R4-chosen → beyond. Latency 50 was not used because it is at the floor |
| E6 units | 3 nets × seeds **9500–9539** = 120 units, the same units in every cell (within-unit slopes); env seeds seed·100 + ep = 950000–953929; 30 episodes, thresholds carried (`p2_runner.run_task`, unchanged) |
| E5 | sequence A: none ×10 → steer_bias 0.7 ×10 → none ×10 → cmd_latency 25 ×10; control B: none ×30 → cmd_latency 25 ×10. Same units and env seeds in A and B (env seed = seed·100 + global episode). Δθ and rate EMAs carried across all 40 episodes; gate EMA reset per episode (as S4′) |
| E5 units | 3 nets × seeds **9600–9639** = 120 units; env seeds 960000–963939 |
| disjointness | S4′/P3 eval 8000–8039, S4b 9200–9219, E1 31000+, screening 50000+/60000+, T2 30000–30149, P1/D-A 7000–7119, P2 9900–9901, P4 env 9,000,000+ |
| size / budget | 86,400 (E6) + 28,800 (E5) = **115,200 episodes**. Sized for ≤ 8 h on 8 workers (estimated 2–5 h from the S4b throughput); actual 112.7 min |
| statistics | per-unit success; paired Δ, bootstrap 95 % CI (10k); paired t; TOST ±5. E6 slope = per-unit OLS slope of Δ on severity, then a t test over 120 units (MixedLM random slope as a robustness check). Holm: E6 slopes (4), closure slopes (2), steer G−F TOST (4), per-cell Holm-8 (secondary); E5 primary family (4) |

**Pre-stated predictions:** P6.1 TA−F slope < 0 on steer_bias; P6.2 G−F TOST-equivalent at all 4 steer
severities (possible leakage at 0.3); P6.3 TA−F slope > 0 on latency (low confidence); P6.4 G−TA < 0 at
latency 25; P6.5 closure rises with severity; P5.1–P5.4 no drift cost and no transfer effect for TA and
gated, because the M14 leak λ = 2⁻⁸ per decision is a ~10 s time constant.

## 2. E6 results (`results.md`, `results.json`; 120 complete units per cell)

| shift | severity | Frozen | TA | gated | Δ TA − F [95 % CI] | Δ gated − F [95 % CI] | G−F TOST p | Δ gated − TA | closed | R |
|---|---|---|---|---|---|---|---|---|---|---|
| steer_bias | 0.3 | 75.7 % | 67.5 % | 74.1 % | −8.2 [−9.9, −6.6] | **−1.6 [−2.8, −0.5]** (Holm-8 p 0.039) | 2e-8 (Holm-4) | +6.6 [+5.0, +8.2] | 0.43 | 0.20 [0.07, 0.32] |
| steer_bias | 0.5 | 65.1 % | 48.7 % | 64.6 % | −16.4 [−18.6, −14.2] | −0.5 [−1.7, +0.8] | 6e-11 (Holm-4) | +15.9 [+13.9, +18.0] | 0.64 | 0.03 [−0.05, 0.10] |
| steer_bias | 0.7 | 50.4 % | 20.8 % | 49.4 % | **−29.6 [−31.2, −28.0]** | −1.0 [−2.3, +0.2] | 2e-8 (Holm-4) | +28.6 [+26.8, +30.4] | 0.71 | 0.03 [−0.01, 0.08] |
| steer_bias | 0.9 | 10.4 % | 0.2 % | 10.3 % | −10.2 [−11.5, −9.0] | −0.1 [−1.0, +0.7] | 2e-21 (Holm-4) | +10.1 [+8.9, +11.3] | 0.73 | 0.01 [−0.07, 0.09] |
| cmd_latency | 10 | 76.9 % | 75.8 % | 76.4 % | −1.0 [−2.3, +0.2] | −0.4 [−1.5, +0.7] | 4e-13 | +0.6 [−0.6, +1.8] | 0.16 | — |
| cmd_latency | 15 | 70.5 % | 71.3 % | 71.2 % | +0.8 [−0.7, +2.2] | +0.7 [−0.6, +2.0] | 3e-9 | −0.1 [−1.3, +1.1] | 0.18 | — |
| cmd_latency | 25 | 52.0 % | 56.2 % | 52.8 % | **+4.2 [+2.7, +5.8]** | +0.8 [−0.8, +2.3] | 1e-7 | **−3.5 [−5.0, −1.9]** | 0.28 | 0.18 [−0.22, 0.49] |
| cmd_latency | 35 | 29.2 % | 36.1 % | 30.2 % | **+6.9 [+5.5, +8.4]** | +1.0 [−0.3, +2.3] | 6e-9 | **−5.9 [−7.4, −4.4]** | 0.36 | 0.15 [−0.04, 0.32] |

R = (G − F)/(TA − F), with a bootstrap CI, reported only where TA − F is significant. "closed" is the fraction of
decisions with gate third factor m < 0.5.

**Slopes (primary family of 4, Holm):**

| contrast | shift | slope [95 % CI] | Holm p | MixedLM | prediction → verdict |
|---|---|---|---|---|---|
| TA − F | steer_bias | **−1.0 [−1.4, −0.5]** pts / 0.1 rad/s | 4e-5 | −0.96 (p 5e-4) | P6.1 < 0 → **supported** (but non-monotone, floor at 0.9) |
| TA − F | cmd_latency | **+3.2 [+2.5, +3.9]** pts / 10 steps | 1e-13 | +3.20 (p 4e-18) | P6.3 > 0 → **supported** |
| G − F | steer_bias | +0.2 [−0.0, +0.4] | 0.19 | +0.20 (p 0.1) | flat (not a pre-stated directional test) |
| G − F | cmd_latency | +0.5 [−0.2, +1.1] | 0.19 | +0.47 (p 0.2) | flat |
| closure | steer_bias | +0.048 / 0.1 rad/s | 6e-96 | — | P6.5 → **supported** |
| closure | cmd_latency | +0.086 / 10 steps | 4e-97 | — | P6.5 → **supported** |

Secondary slopes: G − TA is +1.2 per 0.1 rad/s on steer_bias and −2.7 per 10 steps on cmd_latency. In both
directions the gate's effect grows with severity.

**Failure composition** (% of episodes: static / dynamic collision / timeout / fell):

| shift | sev. | Frozen | TA | gated |
|---|---|---|---|---|
| steer_bias | 0.3 | 5.6 / 18.0 / 0.0 / 0.7 | **12.6** / 19.0 / 0.0 / 0.8 | 6.2 / 19.1 / 0.0 / 0.6 |
| steer_bias | 0.5 | 13.9 / 20.1 / 0.0 / 1.0 | **30.0** / 19.9 / 0.3 / 1.1 | 15.5 / 19.1 / 0.0 / 0.8 |
| steer_bias | 0.7 | 25.2 / 23.5 / 0.2 / 0.8 | **49.4** / 25.6 / 2.4 / 1.7 | 25.6 / 23.8 / 0.2 / 1.0 |
| steer_bias | 0.9 | 52.8 / 30.9 / 4.8 / 1.1 | **71.1** / 26.1 / 1.3 / 1.3 | 53.0 / 31.6 / 4.2 / 1.0 |
| cmd_latency | 10 | 4.1 / 18.3 / 0.0 / 0.7 | 4.8 / 18.8 / 0.0 / 0.7 | 3.9 / 18.9 / 0.0 / 0.8 |
| cmd_latency | 15 | 8.5 / 20.2 / 0.0 / 0.8 | 8.1 / 19.9 / 0.0 / 0.7 | 8.1 / 20.1 / 0.0 / 0.7 |
| cmd_latency | 25 | 20.1 / 26.2 / 0.3 / 1.4 | 19.7 / **23.2** / 0.0 / 0.9 | 20.8 / 25.1 / 0.1 / 1.3 |
| cmd_latency | 35 | 29.4 / 34.9 / 4.6 / 1.9 | 31.2 / **29.8** / 1.6 / 1.3 | 29.4 / 34.4 / 4.3 / 1.8 |

* **steer_bias:** TA's extra failures are always static collisions, the S4′ mechanism. They grow with severity.
* **cmd_latency:** TA's gain comes from fewer dynamic collisions and timeouts. Under 1–1.4 s latency it reacts
  sooner to moving obstacles.
* **Per net:** all 3 nets agree in sign for TA − F on every steer cell and on latency 25 and 35 (`results.md`).
  Exploratory: net 1 is the most bias-sensitive (−14.8 at 0.3, −27.2 at 0.5).

## 3. E5 results

![E5 curves](fig_e5_curves.png)

*Top: success per episode in sequence A (3-episode rolling mean within windows, so no smoothing across a switch;
bootstrap 95 % band). Middle: Δ vs Frozen, A solid with CI, B dashed. Bottom: mean |Δθ| in layer 0 at episode end.*

Determinism check: Frozen has no cross-episode state, and its rows in A and B outside W2 are **3600/3600
identical**.

| question (Holm over 4) | Δ = (arm − F)_A − (arm − F)_B [95 % CI] | two-sided Holm p | TOST ±5 Holm p | verdict | prediction |
|---|---|---|---|---|---|
| Q5.1 drift cost TA (episodes 21–30) | −0.9 [−2.8, +1.1] | 1 | 1e-4 | **no drift cost (equivalent)** | ✔ |
| Q5.2 drift cost gated | +0.2 [−1.0, +1.5] | 1 | 3e-11 | **no drift cost (equivalent)** | ✔ |
| Q5.3 transfer TA (episodes 31–40) | −1.0 [−3.5, +1.5] | 1 | 0.001 | **no transfer effect (equivalent)** | ✔ |
| Q5.4 transfer gated | +0.1 [−0.2, +0.4] | 1 | 4e-51 | **no transfer effect (equivalent)** | ✔ |

| seq | window | Frozen | TA | gated | Δ TA − F | Δ gated − F |
|---|---|---|---|---|---|---|
| A | 1–10 none | 83.2 | 82.5 | 83.2 | −0.7 [−2.2, +0.9] | +0.0 [−1.7, +1.8] |
| A | 11–20 steer_bias 0.7 | 48.2 | 21.4 | 46.2 | **−26.8 [−29.8, −23.8]** | −2.0 [−4.2, +0.1] |
| A | 21–30 none (offset) | 81.8 | 81.5 | 82.6 | −0.3 [−2.4, +1.8] | +0.8 [−0.9, +2.5] |
| A | 31–40 cmd_latency 25 | 50.8 | 52.3 | 52.6 | +1.6 [−1.0, +4.2] | +1.8 [−0.3, +4.1] |
| B | 11–20 none | 82.0 | 82.2 | 82.3 | +0.2 [−1.3, +1.9] | +0.3 [−1.1, +1.8] |
| B | 21–30 none | 81.8 | 82.4 | 82.3 | +0.6 [−1.4, +2.5] | +0.5 [−1.2, +2.3] |
| B | 31–40 cmd_latency 25 | 50.8 | 53.3 | 52.5 | +2.6 [+0.2, +5.1] | +1.8 [−0.4, +4.0] |

**Secondary (pre-stated, descriptive).**
* **Recovery transient.** First offset episode (21), A − B: TA −1.7 [−10.0, +6.7], gated +0.8 [−5.0, +6.7].
  Episodes 21–22: TA −1.7 [−7.1, +3.8]. No visible cost even right after the switch, but single-episode CIs are
  wide (±8 pts).
* **Onset transient.** First steer episode (11), arm − F in A: TA −29.2 [−37.5, −21.7], gated **−9.2 [−16.7, −2.5]**.
  Episodes 12–20: TA −26.5, gated −1.2 [−3.3, +0.9].
  * TA's harm is there in full from the first shifted episode, so it builds within an episode, as in P3.
  * The gate needs about one episode to protect fully.
* **Threshold drift** (mean |Δθ| L0, episode end):
  * TA, A: 0.018 (episode 10) → 0.029 (episode 11) → 0.033 (episode 20) → **0.021 (episode 21)** → 0.019 (episode 22).
    B stays at 0.018 throughout.
  * Gated, A: 0.015 → **0.001** under steer_bias (closed 0.68–0.77) → 0.015 in episode 21.
  * cmd_latency halves the gated drift (0.006–0.009) because the gate is closed 0.26–0.31 of the time.
* **Second-shift latency gain.** TA − F in the latency window is +2.6 (B) and +1.6 (A). Both are smaller than E6's
  +4.2 at latency 25, but the CIs overlap; these windows have 10 episodes, not 30.

**History erasure (exploratory, chosen after seeing the data).** Fraction of units whose episode is
bit-identical (reached, steps) in A and B:
* **Gated:** 0.09 (episode 21) → 0.67 (episode 25) → 0.89 (episode 30) → 0.97 (latency window). Its state forgets
  the steer_bias history completely within ~10 episodes. Under the closed gate the reverse leak drives Δθ to ≈ 0,
  and after the offset it relaxes to the same equilibrium as in B.
* **TA:** stays at 0.06–0.18. Its trajectories never re-synchronise. A − B is still equivalent in success, so this
  is a microscopic divergence (the closed loop amplifies tiny threshold differences) without a performance
  consequence.

**Failure composition, sequence A** (static / dynamic / timeout / fell %):
* W2: Frozen 26.2 / 24.2 / 0.3 / 1.1; TA **50.0** / 24.0 / 2.7 / 1.9; gated 26.6 / 25.8 / 0.5 / 0.9.
* W3: all arms 1.8–2.7 / 14.6–16.0 / 0 / ≤ 0.6.
* W4: Frozen 21.8 / 25.7; TA 22.9 / 23.8; gated 20.8 / 25.1.

| GIF (pre-registered rule): sequence A, net 0, unit seed 9602, episode 21, the first no-shift episode after 10 steer_bias episodes |
|---|
| ![gif](gif_e5_A_net0_seed9602_ep21.gif) |

*Rule:* the first unit in (seed, net) order whose ThreshAdapt outcome in episode 21 differs from Frozen's. That is
net 0, seed 9602 (Frozen goal, TA failure, gated goal).
* Frozen reaches the goal at 9.8 s and gated at 10.0 s, along nearly identical paths.
* TA (carried |Δθ| 0.024) reaches the goal area later and is hit by a moving obstacle at 15.2 s.
* There is no red trail because the episode has no shift.
* All 3 replays reproduce their CSV rows for episodes 1–21 (`logs/gif.log`). Frames were checked (start, mid,
  last). 334 KB.
* **Not representative.** Over all 120 units the first-offset-episode effect is −1.7 [−10.0, +6.7], i.e. no
  measurable drift cost. The rule picks a unit with a TA ≠ F outcome by construction.

## 4. Caveats

* **Linear slope on a non-linear curve.** On steer_bias the TA harm in points peaks at 0.7 and shrinks at 0.9
  because of the Frozen floor (10 %). The pre-registered slope is significant, but the curve is not linear in
  points. The relative-harm row (0.11 → 0.98) is the monotone description. Any curve model is exploratory.
* **Gate leakage at mild bias.** It is small (−1.6) and passes TOST, but it is the second instance after S4b
  actuator_asym. The gate's lo/hi thresholds (screened on steer_bias 0.7) under-close on weaker one-sided pulls.
* **The S4′ gated latency gain did not replicate.** S4′ measured +1.4 [+0.1, +2.7] at latency 25 on seeds
  8000–8039; here it is +0.8 [−0.8, +2.3] on seeds 9500–9539. The estimates are compatible, but S4′'s C2 pass looks
  marginal. The gate's practical latency benefit is ≈ 0 to +1.5 pts.
* **E5 tests one sequence.** It uses one first shift (steer_bias 0.7) and 10-episode windows. A harmful shift with
  longer exposure, or a shift whose adaptation *helps*, could leave more drift. Here the drift memory is set by
  λ = 2⁻⁸ per decision (~10 s), so window length should not matter much, but that was not tested.
* **"No transfer" is structural, not a learning result.** TA's adapted state has relaxed long before episode 31,
  so there is nothing that could transfer. A transfer test only makes sense for a mechanism with longer memory
  (e.g. a slower λ, or the E1 trap carry).
* **No DR-frozen / ceiling arm here.** "Adapts" in the R4 §5 sense is not evaluated. Single platform (PC 2).
* The gate closure metric is the weightlog `gate_closed_frac` (decisions with m < 0.5), as in S4′ / S4b.

## 5. Commands

```bash
cd ~/Bobot_Kanellos/thesis; export OMP_NUM_THREADS=1
.venv/bin/python scripts/e56_runner.py --exp bitcheck                      # -> bitcheck/bitcheck_result.txt
.venv/bin/python scripts/e56_runner.py --exp e5,e6 --workers 8             # resumable; 112.7 min
.venv/bin/python scripts/e56_analysis.py                                   # results.md/json, figures
.venv/bin/python scripts/e56_figures.py pick                               # GIF rule
.venv/bin/python scripts/e56_figures.py replay 0 9602 20                   # GIF + replay check
```

## 6. Files

| file | content |
|---|---|
| `preregistration.json` / `.sha256` | design, predictions, tests, GIF rule, stopping rule (frozen 04:17) |
| `bitcheck/` | 3 reproduced PC-2 units (30/30 each, weight logs identical) |
| `runs/e6/episodes_e6.csv`, `runs/e5/episodes_e5.csv` | episodes (p2_runner columns + `seq`, `window`); `run_*.json` launch metadata (MuJoCo 3.17.0, prereg hash); `weightlog/` per-episode Δθ and gate stats |
| `results.md`, `results.json` | full statistics (per-cell Holm-8, MixedLM, per net, transients, history erasure) |
| `fig_e6_dose_response.png`, `fig_e5_curves.png` | figures (checked by eye) |
| `gif_e5_A_net0_seed9602_ep21.gif` | replay chosen by the pre-registered rule (334 KB) |
| `logs/` | `bitcheck.log`, `main.log`, `gif.log` |
| code (new, additive) | `scripts/e56_runner.py` (block runner; imports `p2_runner.run_task` unchanged), `scripts/e56_analysis.py`, `scripts/e56_figures.py`. No shared module modified |

## 7. Proposed decision / ROADMAP lines (for the lead; not edited here)

* **R4 §6 phase 3, E5 / E6:**
  * **Done 2026-11-28 (Track H, `archive/E56_dose_onset/`, prereg `290f2278…`, 115,200 episodes, PC 2).**
  * **E6, steer_bias.** TA harm scales with steer_bias: slope −1.0 pts per 0.1 rad/s; −8 / −16 / −30 / −10 pts,
    with a floor at 0.9; relative harm 0.11 → 0.98. The gate holds it at ≡ Frozen at all 4 severities, with a
    small leak at 0.3 (−1.6).
  * **E6, cmd_latency.** TA's latency gain scales too: +3.2 per 10 steps, from 0 at ≤ 0.6 s to +6.9 at 1.4 s.
    The gate keeps only 15–18 % of it, so gated ≈ Frozen.
  * **E5.** No drift cost after offset and no transfer, for both TA and gated (all TOST-equivalent). Threshold
    homeostasis has a memory of seconds.
* **D30 amendment.**
  * The gate is a *severity-tracking* safety switch: closure 0.43 → 0.73 on steer_bias and 0.16 → 0.36 on latency.
  * It removes ThreshAdapt's harm at every steer severity, but it also removes most of the latency gain, which
    grows with severity. Net: a protective, not an adaptive, mechanism.
  * The S4′ C2 latency pass did not replicate on new units (+0.8 [−0.8, +2.3]).
  * Open option, as S4b already said: a selective gate, e.g. closing only on *sustained* one-sided steering
    (a slower β or a higher lo). It would need fresh screening units and a new held-out test.
* **Thesis framing.**
  * "Online homeostatic threshold adaptation is a double-edged, severity-dependent mechanism: its benefit under
    actuation delay and its harm under steering bias both grow with severity, and it leaves no lasting trace once
    the shift ends (no drift cost, no transfer)."
  * This is a clean dose-response figure for the results chapter (`fig_e6_dose_response.png`).

## Lead verification (2026-11-28, ~06:15)

* Every E6 cell mean and paired Δ vs Frozen (8 severities × 2 arms), and every E5 window mean
  (A − B contrasts, steer-window Δs), recomputed independently from `runs/*/episodes_*.csv`:
  all match the table above to 0.1 pt (bootstrap CIs within 0.1).
* Pre-registration sha matches and was written (04:17:50) before the first `runs/` directory
  (04:18:15).
* GIF and `fig_e6_dose_response.png` checked by eye.
* The per-episode weight logs (`runs/*/weightlog/`, 21 MB) are not committed (`.gitignore`); they
  can be regenerated with `scripts/e56_runner.py` from the pre-registered seeds.
