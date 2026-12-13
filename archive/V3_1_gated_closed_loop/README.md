# V3.1: gated closed-loop ReS-RMA + safety trigger v2

Parent: V3 (`archive/V3_closed_loop_rma/`, commit 152db7a). Everything here is additive. The new classes are in
`src/nmc/controllers/rtma_closed_loop_gated.py` and `rtma_safety_v2.py`, and the new scripts are `scripts/v31_*.py`. No existing source
file or V3 file was edited. Bit-checks show that V3 code paths are unchanged, and that the G arms with their gates off reproduce V3.

## TL;DR (honest verdicts)

| | result | verdict |
|---|---|---|
| **H1** CL-SNN-G − OL-SNN, oor6 | **+15.2 [+11.1, +19.5]**, p 5e-5 | **supported**. It retains 116 % [93, 148] of V3's CL-SNN gain on the same fresh seeds, where that gain is +13.1, and 79 % [58, 102] of V3's archived +19.2 |
| **H2** NI −3, D42 mean of 13 | CL-Heur-G − OL-Heur **−1.0**, 90 % [−2.8, +0.7]; CL-SNN-G − OL-SNN **+1.4**, 90 % [−0.7, +3.4] | **both non-inferior**. V3's mean-13 harm is gone |
| **H3** `none` vs Frozen, TOST ±3 | CL-Heur-G **+0.8**, 90 % [−2.9, +4.6]; CL-SNN-G **−3.8**, 90 % [−7.1, −0.4] | **not shown equivalent for either arm**. H3 was pre-registered as underpowered (MDE80 6.4 / 5.5). CL-Heur-G is consistent with no harm. **CL-SNN-G still loses on `none`**: its 90 % CI excludes 0 |
| **H4** CL-SNN-G − CL-Heur-G, oor6, TOST ±5 | **−1.1**, 90 % [−3.7, +1.4] | **equivalent** |
| H1b CL-Heur-G − OL-Heur, oor6 | +5.6 [+2.8, +8.5] | supported |
| **H5a** safety v2 AUROC, CI lower ≥ 0.85 | CL-Heur-G **0.920 [0.908, 0.932]**; CL-SNN-G **0.852 [0.835, 0.871]** | **met for Heur, missed for SNN** (its point estimate is above 0.85). v2 − V3 rule on the same episodes: +0.15 / +0.19 |
| H5b safe mode cuts OOM5 collisions | Stop −11.1 / −12.1 pts; Evade −7.5 / −8.2 pts (all Holm p 2e-4) | supported |
| H5c D42 success cost, NI −3 | −0.65 / −0.60 (Heur), −0.18 / −0.18 (SNN) | non-inferior |
| H5d fixed robot on yaw_180 is no longer stopped | CL-Heur-G-Stop − CL-Heur-G **−1.2 [−2.9, 0.0]**; V3 lost −49 pts here | **supported** |
| H5e Evade − Stop, OOM5 collisions | **+3.6 [+1.6, +5.8]** (Heur), **+3.8 [+0.8, +7.1]** (SNN) | **evade is worse than stop** |

In one paragraph: the gates fixed the **heuristic** closed loop. Compared with V3 CL-Heur on the same seeds, CL-Heur-G is
+6.7 [+2.5, +11.2] on `none` (Holm p 0.007) and +2.5 [+0.7, +4.5] on mean-13, and its oor6 gain is unchanged. For the
**SNN** closed loop, the gates kept the out-of-range gain and removed the mean-13 harm. They did **not** remove the
`none` harm: CL-SNN-G is −5.8 [−10.0, −1.7] vs OL-SNN and −3.8 [−7.9, +0.4] vs Frozen. V3 CL-SNN on the same seeds was −4.2 vs
OL-SNN. The gate ablation shows that the leak does the measurable work. De-confounding alone does nothing measurable,
and neither gate set restores `none`. Safety v2 detects much better than v1, and its saturation fix works. However, the
SNN AUROC lower bound misses 0.85. Stopping is the better safe behaviour, and safe mode is harmful on a stale LiDAR,
where the robot would mostly have succeeded anyway.

## Design

### Arms (main evaluation; 60 units = 3 nets × 20 seeds, 4 episodes each, i.e. 240 episodes per cell)

| arm | what |
|---|---|
| Frozen, ReS-RMA-v2 (OL-SNN), Heuristic-Paths (OL-Heur), Oracle-Paths | V3 parents, re-run on fresh seeds |
| CL-Heur, CL-SNN | V3 closed-loop arms with the locked V3 configs, re-run on fresh seeds |
| **CL-Heur-G** | screened h1: k_i 0.2, deadband 2°, ψmax 180, deconf, **leak 0.001**, ev_n 1, **hold-off 2.5 s** |
| **CL-SNN-G** | screened s1: k_i 0.1, deconf, **leak 0.006**, deadband 1°, **ev_n 3**, **hold-off 1.0 s**, **ψmax 80** |
| CL-SNN-G-leak (ablation) | V3 CL-SNN params plus only the chosen leak 0.006 |
| CL-SNN-G-dc (ablation) | V3 CL-SNN params plus only the de-confounded warp |

Ablations were run for the SNN family only. That is the family V3 flagged as drifting, and it kept the main evaluation to
12,000 units (about 5.5 h on 10 workers). The heuristic family has no single-gate arms.

The G arms in the main evaluation carry the **read-only** safety-v2 monitor (thresholds from the stage-2 addendum,
safe mode off). The bit-check shows that the monitor does not change any outcome.

### Gates (`rtma_closed_loop_gated.py`)
1. **Leak**: ψ̂ ← clip((1−λ)ψ̂ + k_i·r·active, ±ψmax). This is V3's exact expression with λ>0. At 25 Hz the time constant is 40 s for
   λ=0.001 and 6.7 s for λ=0.006.
2. **Steer de-confounding.** I read the extractor before implementing this gate:
   - The D42 `ReafferenceExtractor` **already uses the measured yaw rate**, as a trapezoid of gyro ω over the
     inter-scan interval, dθ = ½(ω_prev+ω)·DT. It does not use the nominal ω of the chosen action. The probe measured a
     trapezoid-vs-true heading error of sd 0.2°/scan, uncorrelated with ω (`design/probe_summary.txt`).
   - What is physically wrong is the **chord direction** of the inter-scan translation. A constant-curvature arc of
     heading change dθ has its chord at dθ/2 from the initial heading. Expressed in the rotated sensor frame, the chord
     is at (dθ/2 − ψ). The D42 warp uses (−ψ − dθ/2), which is a sign error and a bias of −ω·DT.
   - `DeconfoundedPostCorrectionYaw` uses tx, ty = d·(cos(dθ/2−ψ), sin(dθ/2−ψ)). The derivation is in the class docstring.
   - The probe also found that V3 CL-SNN's residual is essentially uncorrelated with ω̄ and with b_hat_w (R² ≤ 0.02), so
     cause (c), steer misread as yaw, was not the main driver of the SNN drift. The ablation confirms this; see below.
3. **Evidence gate and hold-off**: integrate only when |r| ≥ deadband for ev_n consecutive decisions of the same sign,
   and not before t = hold-off. Every shift's onset is at 3 s.
4. **Anti-windup**: clip at ±ψmax, as in V3. ψmax was screened for SNN (80 / 90).

Gates-off (G0) is exactly V3 (unit tests plus the bit-check).

### Safety v2 (`rtma_safety_v2.py`; stage 2 addendum `preregistration_stage2.json`)
- **Components**, as per-decision EMAs (0.96):
  - y = |post-correction residual|, not accumulated during the hold-off;
  - f = warp failure while moving;
  - s = |b_hat_w|;
  - st = **stale-scan lag bank**: m = clip(500·(e_now − min over alternatives), ±5). e_now is the warp error under the current measured
    motion. The alternatives are the warp errors under the motion of 12/25/37/50/62/75 decisions ago and under no motion. An exactly repeated scan while
    moving scores 5;
  - **satres** = |ψ̂| ≥ ψmax **and** y ≥ ½·th_y, so a saturated but fixed loop does not count.
- Z = max(y/th_y, f/th_f, s/th_s, st/th_st, 2·satres). The trigger is Z>1 for 25 decisions (1 s). The episode score is max Z.
- **Thresholds**: the 99th percentile of the per-episode maxima on 1,200 calibration episodes per G arm (20 in-manifold
  conditions, seeds 66000–66004), with floors. They were fixed in the addendum **before** the main evaluation, because the main-evaluation G
  arms carry the monitor.
- **Safe modes**: both start with V3's 2 s half-speed phase.
  - **Stop** then brakes and holds, as in V3.
  - **Evade** then holds with a dodge reflex: when the nearest return is under 1.2 m and closing by more than 3 cm over 5 decisions, it turns away for 10
    decisions, or moves forward if the return is behind.
- **Faults (OOM5)**: yaw_180, lidar_blackout, lidar_stale_50, steer_p150, steer_m150. The negatives are the 20 in-manifold main-eval
  conditions.

### Seeds (checked disjoint from every earlier range; listed in `preregistration.json`)

| use | seeds |
|---|---|
| exploratory probe, before the pre-registration | 66900–66902 |
| screening | 66000–66009 |
| stage-2 calibration | 66000–66004 |
| **evaluation** | **66100–66119** |
| bit-check identity only | 63000/63007/63014 (V3/D42/X3 seeds) |

The env seed is 100·seed + ep.

### Screening (`results/screen.csv`, `choice.json`)
- Each grid had 8 configs. Each config ran on 30 units × 4 episodes over 9 conditions: oor6, none, steer_pos and steer_neg.
  - The Heur grid is the full factorial of leak {0.001, 0.004} × ev_n {1, 3} × hold-off {1.0, 2.5 s}.
  - The SNN grid is a 2^(5−2) fraction over leak {0.002, 0.006}, deadband {1, 2.5}, ev_n {3, 10}, hold-off {1, 2.5} and ψmax {80, 90}.
- Score = oor6 − 2·max(0, harm), where harm = mean over none/steer_pos/steer_neg of (OL parent − config). Ties within
  0.5 go to the lowest index.
- Chosen: **h1** (score 70.0, harm −0.0) and **s1** (score 66.8, oor6 70.1, harm +1.7).
- The Heur choice has **ev_n = 1**, so its evidence gate is effectively off. Its active gates are leak, hold-off and de-confounding.

## Bit-checks (`bitcheck/bitcheck_result.txt`): ALL OK
- Parents vs V3 `eval_oor`: 72/72 each.
- Frozen / ReS-RMA-v2 vs D42 rows: 168/168.
- Heuristic-Paths / Oracle-Paths vs X3: 168/168.
- V3 CL-Heur / CL-SNN vs V3 rows: 240/240.
- **G arms with gates off (G0) vs V3 CL**: 240/240 for each estimator.
- **G arms plus the monitor with dummy thresholds vs unmonitored**: 240/240 each, while the monitor fired in 397/480 episodes. The read-only monitor does not change behaviour.
- All main-evaluation rows are fresh; no archived row is reused.
- Unit tests: 9/9 (`logs/tests.log`).

## Results: success % (240 episodes per cell; `results/results.md` has everything)

| arm | oor6 | D42 mean-13 | none | steer_pos/neg |
|---|---:|---:|---:|---:|
| Frozen | 31.3 | 42.0 | 77.5 | 47.9 |
| OL-SNN (ReS-RMA-v2) | 45.6 | 54.6 | 79.6 | 60.0 |
| OL-Heur (Heuristic-Paths) | 56.2 | 58.3 | 80.0 | 64.2 |
| CL-Heur (V3) | 60.6 | 54.8 | 71.7 | 59.2 |
| CL-SNN (V3) | 58.6 | 54.4 | 75.4 | 57.3 |
| **CL-Heur-G** | **61.9** | **57.3** | **78.3** | 62.9 |
| **CL-SNN-G** | **60.8** | **56.1** | **73.8** | 60.8 |
| CL-SNN +leak only | 61.1 | 55.5 | 75.8 | 61.2 |
| CL-SNN +deconf only | 60.1 | 55.4 | 76.7 | 59.2 |
| Oracle-Paths | 76.9 | 58.8 | 77.5 | 59.8 |

### Pre-registered contrasts (hierarchical bootstrap, nets → seeds, 10k; sign-flip p)

| | contrast | Δ | 95 % CI | 90 % CI | p | verdict |
|---|---|---:|---|---|---:|---|
| H1 | CL-SNN-G − OL-SNN, oor6 | +15.2 | [+11.1, +19.5] | [+11.7, +18.8] | 5e-5 | supported |
| H2 | CL-Heur-G − OL-Heur, mean13 | −1.0 | [−3.0, +1.1] | [−2.8, +0.7] | 0.16 | non-inferior (−3) |
| H2 | CL-SNN-G − OL-SNN, mean13 | +1.4 | [−1.1, +3.7] | [−0.7, +3.4] | 0.14 | non-inferior (−3) |
| H3 | CL-Heur-G − Frozen, none | +0.8 | [−3.8, +5.4] | [−2.9, +4.6] | 0.86 | not equivalent ±3 (MDE80 6.4; the CI supports ±4.6) |
| H3 | CL-SNN-G − Frozen, none | −3.8 | [−7.9, +0.4] | [−7.1, −0.4] | 0.09 | not equivalent ±3 (MDE80 5.5; the CI supports ±7.1) |
| H4 | CL-SNN-G − CL-Heur-G, oor6 | −1.1 | [−4.2, +1.9] | [−3.7, +1.4] | 0.47 | equivalent ±5 |
| H1b | CL-Heur-G − OL-Heur, oor6 | +5.6 | [+2.8, +8.5] | [+3.3, +8.0] | 1e-4 | supported |

### V3 replication on the fresh seeds (secondary)

| contrast | Δ [95 % CI] | note |
|---|---|---|
| CL-SNN − OL-SNN, oor6 | +13.1 [+9.2, +16.8] | smaller than V3's +19.2 |
| CL-SNN − OL-SNN, mean13 | −0.2 [−2.5, +2.0] | |
| CL-SNN − Frozen, none | −2.1 [−7.5, +2.9] | |
| CL-Heur − OL-Heur, oor6 | +4.3 [+1.7, +7.0] | |
| CL-Heur − OL-Heur, mean13 | −3.5 [−5.9, −1.2] | |
| CL-Heur − Frozen, none | −5.8 [−12.1, 0.0] | |

V3's heuristic harm replicates clearly. V3's SNN harm replicates on `none` only as a trend: −4.2 vs OL-SNN, n.s. after Holm.

### G vs the V3 closed loop (does gating remove harm without costing gain?)

| | oor6 | mean13 | none | steer2 |
|---|---|---|---|---|
| CL-Heur-G − CL-Heur | +1.3 [−1.7, +4.2] (equiv ±5) | **+2.5 [+0.7, +4.5]** (Holm p 0.004) | **+6.7 [+2.5, +11.2]** (Holm p 0.007) | +3.8 [0.0, +7.7] |
| CL-SNN-G − CL-SNN | +2.2 [−1.0, +5.4] (equiv ±5) | +1.7 [−0.1, +3.5] (equiv ±5) | −1.7 [−7.1, +5.0] | +3.5 [−0.4, +7.3] |

Per-condition Holm families (20 conditions each): no condition is significantly harmed for either G arm vs its OL parent.
The per-condition minima are CL-Heur-G yaw_flip_45 −7.1 [−12.1, −1.7], Holm p 0.24, and CL-SNN-G `none` −5.8 [−10.0, −1.7],
Holm p 0.12. The significant improvements are:
- CL-Heur-G on yaw_p75: +25.8;
- CL-SNN-G on yaw_p60 / m60 / p75: +26.7 / +17.9 / +30.0;
- CL-SNN-G on lidar_yaw_45: +17.1.

### Gate ablation (CL-SNN family; `figures/fig_ablation.png`)

| arm | vs OL-SNN oor6 | mean13 | none | steer2 | vs CL-SNN(V3) steer2 |
|---|---|---|---|---|---|
| CL-SNN (V3) | +13.1 [+9.2, +16.8] | −0.2 | −4.2 [−9.2, +0.4] | −2.7 | – |
| +leak only | +15.6 [+12.0, +19.0] | +0.9 | −3.8 [−7.5, −0.4] | +1.2 | **+4.0 [+0.4, +7.5]** |
| +deconf only | +14.5 [+11.0, +18.0] | +0.8 | −2.9 [−7.1, +1.2] | −0.8 | +1.9 [−3.1, +6.5] |
| all gates (CL-SNN-G) | +15.2 [+11.1, +19.5] | +1.4 | −5.8 [−10.0, −1.7] | +0.8 | +3.5 [−0.4, +7.3] |

Mechanism diagnostics (`figures/fig_diagnostics.png`; exploratory; none+steer pooled unless stated):

| arm | episodes with \|final applied yaw\| > 10° | oor6 ψmax clip rate | Pathway-A duty on none (OL-SNN 0.13) |
|---|---:|---:|---:|
| V3 CL-SNN | 0.26 | 0.23 | 0.58 |
| +leak only | 0.06 | 0.08 | 0.53 |
| +deconf only | 0.25 | 0.23 | 0.60 |
| CL-SNN-G | 0.06 | 0.22 | 0.40 |

- **The leak is the gate that works.** It removes the random-walk drift, and steer2 improves significantly vs V3.
- **De-confounding is inert**, as the probe predicted.
- **The evidence gate and hold-off** reduce Pathway-A duty, but the duty is still 3× OL. No gate subset brings `none` back to the
  OL-SNN level.
- CL-SNN-G's clip rate is back up to 0.22 because its ψmax is 80, and yaw_p75 needs at least 75.

**Exploratory paired failure analysis on `none`**: CL-SNN-G lost 20 episodes that OL-SNN won and won 6 that OL-SNN lost.
- An excursion of max |applied yaw| > 10° occurs in 55 % of the lost episodes vs 26 % of the episodes with the same outcome.
- Transient excursions therefore still explain part of the harm. They are leaky transients more than sustained drift:
  the final |applied yaw| is > 10° in 13 % of CL-SNN-G `none` episodes, vs 20 % for V3 CL-SNN.
- 6 of the 20 losses had max |applied yaw| < 5°, so they are not attributable to Pathway A at all; likely chaotic divergence of the episode.
- For CL-Heur-G the same split is 8 lost vs 4 won.

### Safety v2 (`results/safety_results.md`, `figures/fig_safety.png`)

| | CL-Heur-G | CL-SNN-G |
|---|---|---|
| AUROC (v2) | **0.920 [0.908, 0.932]** | 0.852 [0.835, 0.871] |
| AUROC, V3 rule on the same episodes | 0.767 | 0.662 |
| detection on OOM5 / false alarms in-manifold | 0.64 / 0.017 | 0.68 / 0.019 |
| detection per fault: yaw_180 / blackout / stale_50 / steer_p150 / steer_m150 | 0.03 / 0.97 / **0.53** / 0.86 / 0.80 | 0.23 / 0.97 / **0.53** / 0.83 / 0.83 |
| OOM5 collisions: G → Stop / Evade | 72.2 → 61.2 / 64.8 | 77.0 → 64.9 / 68.8 |
| D42-14 success cost, Stop / Evade (NI −3) | −0.65 / −0.60 | −0.18 / −0.18 |

- The stale-LiDAR detection went from **0 % in V3 to 53 %**.
- The **saturation fix works**: CL-Heur-G's yaw_180 is fixed by the loop (61 % success), and the monitor now leaves it alone
  (3 % detection, −1.2 pts). V3 lost 49 pts there.
- CL-SNN-G cannot fix yaw_180, because its screened ψmax is 80. Its satres flag correctly fires there (23 %), but it also causes most of
  the CL-SNN-G false alarms, 48 of 89, mainly on yaw_p75 (15 %), where ψ̂ sits at the 80° clip with a residual that is still half-high.

**Per fault, safe mode helps where the robot was going to crash anyway:**
- blackout: collisions 74–88 % → 60 %;
- steer ±150: collisions 90–95 % → 65–73 % with Stop.

**It hurts on lidar_stale_50.** Success drops 0.47 → 0.20–0.23 and collisions rise 0.51–0.52 → 0.58–0.65. A delayed scan
is still mostly navigable, so stopping turns successes into dynamic-obstacle hits.

**Evade is worse than Stop on both arms** (+3.6, +3.8 collision pts). The simple dodge reflex moves the robot into the paths
of other obstacles more often than it avoids them.

## Figures and GIFs (all replay-checked: `gifs/replay_check.json`, "all replays match: True")
- `figures/fig_forest.png`: all contrasts vs the OL parents. The x-label is clipped at the right edge; this is cosmetic, in a hashed script.
- `fig_ablation.png`, `fig_diagnostics.png`, `fig_safety.png`: ROC (v2 vs V3 rule), per-fault detection, and per-fault collisions without safe mode, with Stop and with Evade.
- `fig_psi_traces.png`: applied yaw vs true yaw for net 0, seed 66100, ep 0 (the first unit, **not selected**) on none, steer_pos, yaw_p60 and
  yaw_flip_45.
  - V3 CL-SNN drifts to −12° on steer_pos, while CL-SNN-G stays at 0.
  - On yaw_p60 the leak visibly pulls ψ̂ back from about 70° to about 30° within 5 s, while the true yaw is 60°.
- `gifs/v31_yaw_p60_net0_seed66100_ep1.gif` (+ `_strip.png`) shows OL-SNN, CL-SNN (V3) and CL-SNN-G.
  - **Selected by rule:** the first eval episode in (net, seed, ep) order whose three outcomes are not all identical. It is divergent, not typical.
  - OL-SNN hits a static obstacle at 7.3 s; both closed loops reach the goal.
- `gifs/v31_none_drift_CL-SNN-G_net0_seed66100_ep1.gif` (+ strip) shows the same three arms on `none`.
  - **Selected by rule:** the first none/steer episode where V3 CL-SNN's max |applied yaw| > 10° and CL-SNN-G's < 5°.
  - V3 swings to −16° and CL-SNN-G stays within ±3°. All three reach the goal: the drift is visible, but it is not fatal in this episode.

## Deviations and caveats (read these)
1. **De-confounding is the chord-direction fix only.** The brief asked to use the measured ω instead of the nominal ω, but the
   extractor already does that. The physically correct remaining fix was the chord sign. It had no measurable effect
   (deconf-only ablation), and the probe showed that the SNN drift is not a steer confound.
2. **The evidence gate is sign-persistence with the deadband as threshold**, not a variance test. The Heur screen picked ev_n = 1,
   so CL-Heur-G has no evidence gate in practice.
3. **There are no heuristic ablations** (CPU budget). For CL-Heur-G it is unknown which of leak, hold-off and de-confounding did the work. The
   probe showed that the start-transient false lock was the main V3 Heur failure, which the 2.5 s hold-off targets directly.
4. **The leak trades steady-state accuracy for drift rejection.** Under a persistent fault ψ̂ relaxes toward 0 unless the residual
   keeps pushing, and the SNN loop visibly oscillates (40–80° on yaw_p60). That this costs nothing here may depend on the
   episodes being 10–15 s long. Longer missions would need a different anti-drift mechanism, for example a leak that is active only while
   the residual is small.
5. **CL-SNN-G's ψmax of 80 makes yaw_180 unfixable by design.** The screen had no yaw_180 condition.
6. **The stale detector is a lag bank, not a freeze test.** lidar_stale_50 delivers a delayed scan that still changes, so a "scan did
   not change" test would never fire on it.
7. **The safety thresholds were calibrated before the main evaluation** (on the screening seeds), because the main-evaluation G arms carry the
   read-only monitor. Its non-interference was bit-checked.
8. **The safe arms' D42 rows are partly derived.**
   - Only units where the main-evaluation G arm triggered (61 Heur / 32 SNN of 840), plus every 12th untriggered unit for
     verification, were re-run with Stop/Evade. The rest equal the main-evaluation G rows.
   - `v31_safety.py analyze` printed "verification OK False, identical 0". This is **a bug in the check, not a difference**: it
     casts columns to str, and `sat_any`/`satres_any` are float in the concatenated main-eval frame, so 0 prints as "0.0" vs "0".
   - The post-hoc value-level re-check passes: `scripts/v31_verify_derived.py`, which is new, not hashed and edits no hashed file, gives
     1,064/1,064 rows identical on all columns (`results/derived_rows_verification.json`).
9. **H3 is underpowered**, as pre-registered: MDE80 ≈ 6 pts with 60 units. Failing TOST ±3 is not evidence of harm for CL-Heur-G.
   For CL-SNN-G the 90 % CI excludes 0, so there is mild evidence of a small `none` harm.
10. **The fresh-seed V3 CL-SNN gain (+13.1) is smaller than V3's (+19.2).** This is seed variance. The "share retained" is reported both ways.
11. **Incident**: at 14:58 two chain-2 copies ran the calibration in parallel for about 1 min. The second copy was killed. 68 calibration keys
    were written twice, and every duplicate is identical on all columns (deterministic replay). All consumers drop duplicates.
    This happened before the addendum and the main evaluation.
12. **The exploratory probe** (seeds 66900–66902) ran before the pre-registration and informed the design. It is labelled exploratory. The diagnostics
    tables and the paired failure analysis are exploratory too.

## Files
- Code:
  - `src/nmc/controllers/rtma_closed_loop_gated.py`, `src/nmc/controllers/rtma_safety_v2.py`
  - `scripts/v31_runner.py`, `v31_prereg.py`, `v31_choose.py`, `v31_analysis.py`, `v31_safety.py`, `v31_gifs.py`, `v31_probe.py`, `v31_verify_derived.py`
  - `tests/test_rtma_closed_loop_gated.py`
- Locks:
  - `preregistration.json` (2026-12-13 13:35:10, sha256 `1e47f4dcbd0c085cb9459d8f5161d7b0c875cf8c9763ed6bfca1fe94a97f50e6`)
  - `choice.json` (14:57:50, `a98f34fb754d3c2c7861689192de985ccd7c8b478d210db4ee0864fe2a275d7c`)
  - `preregistration_stage2.json` (15:11:17, `b4ade7ad8e4ae5755bc5832a9b5718d03eeb4d10959e0c99f44478369bea66bd`)
  - Each lock has a `.sha256` file. All hashed files were re-verified unchanged after the analysis.
- Results: `results/` holds screen, safety_calib, eval_d42, eval_oor, safety_mon, safety_safe and safety_safe_d42 (CSV plus sessions.jsonl), `units.csv`,
  `results.{md,json}`, `safety_results.{md,json}` and `derived_rows_verification.json`.
- Other: `bitcheck/`, `design/` (probe), `figures/`, `gifs/`, `logs/` (chain scripts, stage logs, `raw_sha256.txt`, `tests.log`).
- Byte-exact pins are `-text` lines in `.gitattributes`.

## Timing (2026-12-13, 10 workers)

| stage | time |
|---|---|
| probe + bit-check | early morning (≈02:51–03:00) |
| pre-registration | 13:35 |
| screening | 13:35–14:58 (4,860 units) |
| calibration + addendum | 14:58–15:11 |
| main evaluation | 15:11–20:38 (12,000 units) |
| safety evaluation | 20:39–22:09 (mon 600, safe 1,500, safe_d42 452 units) |
| GIFs | 22:11 |

## Reproduce / resume
```
cd C:/Users/hapos/Desktop/thesis; export OMP_NUM_THREADS=1 KMP_DUPLICATE_LIB_OK=TRUE PYTHONPATH=src
L=archive/V3_1_gated_closed_loop/logs
bash $L/chain_stage1.sh >> $L/chain_stage1.log 2>&1   # screen -> choose (no-op once choice.json exists)
bash $L/chain_stage2.sh >> $L/chain_stage2.log 2>&1   # calib -> addendum -> eval -> analysis -> safety -> gifs (each resumable)
C:/Users/hapos/miniconda3/envs/nmc/python.exe scripts/v31_verify_derived.py
```
