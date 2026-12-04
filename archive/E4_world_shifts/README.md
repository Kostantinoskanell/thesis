# E4 — World shifts (faster movers, a pursuer, a denser crowd): H1′ and problem B

_2026-12-03 21:50 → 2026-12-04 ~04:30 EET · Track E4 of W2 · PC 2 (Linux, MuJoCo 3.17.0, Python 3.11.17) ·
≤ 4 workers, `OMP_NUM_THREADS=1`, peak RSS ≈ 4.1 GB · nothing committed._

**Why.** R4 lists E4 (world shifts) and the audit (`../AU_experiment_audit/` §2 and §5 item 4) found that it had
never been implemented or run. E4 tests the third clause of R4 H1′: *"neither [synaptic nor homeostatic
plasticity] should fix purely world-level changes, such as faster obstacles"*. It also measures audit problem B
directly: the moving-obstacle collision floor that no controller has been able to move.

## TL;DR

1. **H1′ (E4) is STRONGLY SUPPORTED (pre-registered verdict).**
   * Plastic arms: ThreshAdapt, D30-gated, D34-integral and old-net e-prop. None adapts on any of the 3 world shifts.
   * 10 of the 12 plastic cells are TOST-equivalent to Frozen (±5 pts, Holm over 18). Every |Δ| ≤ 1.7 pts and
     every CI lies inside ±3.4.
   * The other 2 plastic cells are harmful:
     * e-prop (old nets) on crowd: **−5.9 [−8.0, −3.8]** (Holm p < 1e-4);
     * DR-frozen on crowd: −3.2 [−4.6, −1.7] (DR is the training control, not a plastic arm).
2. **HB1 is supported: problem B grows with the world.**
   * Frozen SNN v2 moving collisions rise from 15.5 % (no shift) to:
     * fast ×5: **55.9 %**, +40.4 [+38.7, +42.2];
     * pursuer 0.45 m/s: **43.2 %**, +27.7 [+26.4, +29.0];
     * crowd +9 movers: **37.3 %**, +21.8 [+20.3, +23.5].
   * All Holm p < 1e-4. Per 100 s of post-onset exposure the rate goes 1.74 → 8.8 / 5.9 / 4.6.
   * Moving collisions make up 88 % (no shift) to 98 % (fast) of all SNN v2 failures.
3. **HB2 is NOT supported as worded, but only because of one arm.**
   * For every SNN v2 arm, Δ moving-collision % vs Frozen is TOST-equivalent in all 4 conditions (|Δ| ≤ 1.6).
     That is 20 of 20 cells; DR on no shift is significantly worse, +1.6.
   * The exception is **old-net e-prop**: −6.3 / −9.0 / −5.4 pts moving collisions on fast / pursuer / crowd.
     It does not avoid movers better. It swaps them for **static collisions** (+8.1 / +9.3 / +10.1), so success
     does not improve (−1.4 / −0.7 / −5.9). Under a crowd that swap costs 5.9 pts of success.
   * The moving-obstacle floor is controller-insensitive in the sense that matters: **no arm turns it into success.**
4. **The escape reflex is inert under movers.** Episodes have 0.00–0.01 escapes, there are no standstill
   deadlocks (0.0 % deadlock timeouts for every SNN v2 arm), and Δ success is 0.0 ± 0.2.
   * The robot is never still for long, because the movers hit it first. Problem A does not occur here.
5. **Problem B anatomy, same in every arm.**
   * 76–87 % of SNN v2 moving collisions are side hits (|bearing| 45–135°).
   * In 80–94 % the **mover ran into a robot that was not moving towards it**.
   * The pursuer causes 66–71 % of the moving collisions in its condition.
   * Median time from onset to impact: 4.2 s (fast) to 6.6 s (crowd).
6. **Bit-identity.**
   * Golden digests of scripted rollouts of defaults and existing shifts: 14/14 identical to the pre-E4 env.
   * All 8 arms re-run through the E4 runner on archived units: **270/270 rows identical**. That covers the frozen
     SNN v2 none unit and a P1 unit (Frozen SNN + e-prop SNN, dropout, D-A grid_t1). It was done before the
     pre-registration and again after the run with the final runner.
   * All 36 GIF replays and 3 sanity replays match their logged rows.
7. **Severity screen (fresh seeds, Frozen only).** The user-suggested speed factors ×1.5 / ×2 are at the ceiling
   side (77.5 / 72.9 % success vs 80.1 % with no shift). The pre-registered rule therefore escalated to round 2 and
   chose **×5** (46.1 %). Pursuer 0.45 m/s (55.8 %) and crowd +9 (57.9 %) were chosen in round 1.

![outcomes](figures/fig_e4_outcomes.png)
![forest](figures/fig_e4_forest.png)

## 1. Implementation (additive; defaults bit-identical)

`src/nmc/envs/go2_nav_env.py`:
* New no-op config fields: `mover_speed_scale = 1`, `pursuer_speed_m_s = 0`, `pursuer_spawn_min_m = 3`,
  `crowd_extra_movers = 0`, `world_spawn_min_m = 2`.
* Three new `shift_type`s, all injected at `shift_time_s`, on random maps only (trap layouts raise an error):

| shift (registry name, severity) | what happens at the onset (3.0 s) |
|---|---|
| `fast_movers`, factor | every moving obstacle's velocity × factor (base U(0.15, 0.4) m/s; the robot walks ≈ 0.5 m/s); ×5 → 0.75–2.0 m/s |
| `pursuer`, m/s | one extra obstacle (red) spawned ≥ 3 m from the robot and ≥ 1 m from the goal. Every walker tick it heads straight at the robot's current position (pure pursuit). Like every mover, it passes through static obstacles. |
| `crowd`, n | n extra movers (speed U(0.15, 0.4), random heading, bounce at the arena margin), spawned ≥ 2 m from the robot and ≥ 1 m from the goal. Extra parked mocap slots are added to the XML only when n > 3. |

`scripts/p2_shifts.py`:
* 3 registry entries appended (`fast_movers`, `pursuer`, `crowd`). Nothing else changed.

**File hashes changed.**
* go2_nav_env.py: 9db7294a… → 7ea785b8….
* p2_shifts.py: 1178a823… → a0ef9027….
* The L-C / L-C2 pre-registrations record the old hashes; they have no runtime check.
* Originals: `code_before/*.orig` (+ `SHA256SUMS`).

**Checks.**

| check | result |
|---|---|
| `scripts/e4_golden.py`: digests of obs, reward, qpos, mocap and flags over 150-step scripted rollouts; 7 cases (none, raw default cfg, obstacles shift at 1 s, steer_bias, cmd_latency, sensor, trap 114) × 2 seeds | `code_before/golden_before.json` = `golden_after.json`, 14/14 |
| `scripts/e4_shift_sanity.py` (`shift_sanity.json`): braking robot, throw-away seeds | Observations first differ from `none` at decision 76, the onset. Mover speed ratio after onset is exactly 1.5 / 2 / 3. The pursuer closes at exactly its speed, heading error 0°. Crowd: 3 → 6 / 9 / 12 movers. |
| `tests/test_world_shifts.py` | 11 tests pass: defaults equal the pre-E4 golden digests (6), new fields are no-op, each shift does what it claims with pre-onset observations identical to `none` (3), trap layouts are rejected |

**Visual check of the shifts** (`gifs/sanity/*_strip.png`, screening episodes, Frozen, replay ≡ log):
* **pursuer:** the red disc appears at the onset, its trail points at the robot, it slides through a static disc and
  hits the robot at 6.8 s.
* **crowd:** 3 → 12 orange movers at 3.0 s, none spawned near the robot.
* **fast ×5:** mover trails over 2 s jump from ≈ 0.5 m to ≈ 3 m after the onset, and a mover crossing from the side
  hits the robot 1 s after the onset.

All three shifts do what they claim. No shift was broken, so no debug-log entry was needed. The only problem met
was a trivial pandas `df.shift` attribute clash in the GIF script, fixed before any GIF.

## 2. Design (pre-registered)

| item | value |
|---|---|
| prereg | `preregistration.json`, sha256 **`c5b478af…db09`**, written **21:59:07** |
| screening launch | 21:59:12, Frozen only (5 s after the prereg; no episode existed before it) |
| choice | `choice.json`, sha256 **`43c38c05…3532`**, written **22:27:31** by `scripts/e4_choose.py`, mechanically |
| evaluation launch | **22:28:02** (first row ≈ 22:28:15); finished 03:41 |
| pre-prereg runs | env edit, golden digests, braking-robot sanity on throw-away seeds 5,200,900–2, 270-row bit-check |
| code locks | every file hashed in the prereg (`e4_runner`, `bl_runner`, `p2_runner`, `p2_shifts`, `go2_nav_env`, `thresh_integral`, `powered_retest`, `e4_prereg`) still matches |
| arms (from hash-locked choice files) | Frozen SNN v2; ThreshAdapt (P3 η 2⁻¹⁰); D30-gated (S4 gate_choice); D34 integral (S5 integral_choice); Frozen + escape `esc_k2_t1_f0` (BL choice); DR-frozen (P4 nets, no world shift in their DR distribution); old P1 nets Frozen SNN and e-prop SNN (η 0.005, anchor 0.005) |
| not run | e-prop / R-STDP on SNN v2 (P3 nulls, compute); BL noise arm; offline-retrain ceilings (no world-shift ceiling nets exist, so no % of ceiling) |
| screening | 3 nets × unit seeds 52000–52007 (24 units × 30 eps) per condition; round 2 on 52100–52107 |
| severity rule | band 20–60 % Frozen success; the in-band candidate closest to 40 %; if all > 60 → round 2 |
| evaluation units | SNN v2 arms: 3 nets × 53000–53039 = **120 units**. Old nets: 3 × 53000–53019 = **60 units** (≈ 5× slower). 4 conditions (3 shifts + none) × 30 episodes. Plastic state carried within a unit; env seed = seed·100 + ep, paired across arms and conditions |
| seed freshness | Scanned all 16,650 CSVs in `archive/` + `data/`: unit seeds 52000–54999 and env seeds 5.2–5.5 M are unused. Also disjoint from AU §3.1 ranges and BL 47000–47101. |
| primary | Δ success, 6 contrasts (5 SNN v2 arms vs Frozen; e-prop vs Frozen SNN) × 3 shifts = 18, paired t, Holm. Label helps / hurts (Holm p < 0.05), else equivalent (TOST ±5, Holm) or inconclusive. R4 "adapts" = helps and Δ vs DR ≥ 0 |
| H1′ verdict | SUPPORTED iff no plastic arm adapts; STRONGLY iff, in addition, all 12 plastic cells are equivalent or hurt |
| HB1 | Frozen moving % shift − none, Holm over 3 |
| HB2 | Δ moving % for 6 contrasts × 4 conditions, TOST ±5 Holm over 24 |
| MDE (achieved) | SNN v2: MDE80 1.9–2.9 pts (Holm worst case /18); old nets 4.0–4.2 |

**Episodes.** Screening 7,200 + 4,320; evaluation **100,800**; bit-checks 540.

## 3. Screening (`choice.json`, `figures/fig_e4_screen_dose.png`; Frozen SNN v2, 720 eps each)

| condition | success | moving coll. | moving / 100 s |
|---|---|---|---|
| none | 80.1 | 18.1 | 2.0 |
| fast ×1.5 / ×2 / ×3 | 77.5 / 72.9 / 63.6 | 20.7 / 25.6 / 35.1 | 2.4 / 3.1 / 4.7 |
| fast ×4 / **×5** (round 2) | 50.0 / **46.1** | 48.9 / 53.5 | 7.3 / 8.4 |
| pursuer 0.2 / 0.3 / **0.45** | 76.1 / 68.5 / **55.8** | 21.4 / 29.4 / 43.1 | 2.5 / 3.6 / 5.9 |
| pursuer 0.6 / 0.8 (round 2, unused) | 35.7 / 17.6 | 63.5 / 81.5 | 10.1 / 16.4 |
| crowd +3 / +6 / **+9** | 72.9 / 61.7 / **57.9** | 25.4 / 34.9 / 38.1 | 2.9 / 4.3 / 4.9 |
| crowd +12 / +15 (round 2, unused) | 52.4 / 43.9 | 44.2 / 51.5 | 5.7 / 7.1 |

The pre-registered runner screens every round-2 family, so pursuer and crowd round-2 rows exist. The rule used
only fast's. In every family success falls almost one-for-one with the rise in moving collisions. Timeouts are
0 % throughout.

## 4. Results (`analysis/main.md` / `main.json` have everything)

**5-way outcome split** (% of episodes, unit means). The success / moving pairs are below; static, fall and
timeout are in `main.md`.

| arm | none | fast ×5 | pursuer 0.45 | crowd +9 |
|---|---|---|---|---|
| Frozen SNN v2 | 82.4 / 15.5 | 43.1 / 55.9 | 55.0 / 43.2 | 59.1 / 37.3 |
| ThreshAdapt | 81.6 / 16.0 | 44.1 / 54.6 | 55.3 / 42.7 | 58.3 / 37.8 |
| D30 gated | 82.2 / 15.8 | 43.4 / 55.3 | 55.4 / 42.9 | 59.1 / 37.1 |
| D34 integral | 81.6 / 15.6 | 42.5 / 55.8 | 53.4 / 44.5 | 57.7 / 37.8 |
| Frozen + escape | 82.4 / 15.3 | 43.1 / 55.9 | 55.1 / 43.0 | 58.9 / 37.3 |
| DR-frozen | 79.5 / 17.1 | 43.4 / 54.6 | 54.2 / 42.1 | 55.9 / 38.1 |
| Frozen SNN (old nets, 60 u) | 48.3 / 32.1 | 15.1 / 82.4 | 11.8 / 85.4 | 23.3 / 70.8 |
| e-prop SNN (old nets, 60 u) | 48.9 / 29.0 | 13.7 / 76.1 | 11.1 / 76.4 | 17.3 / 65.4 |

**Primary contrasts** (Δ success vs Frozen, pts, bootstrap 95 % CI; Holm over 18):

| shift | ThreshAdapt | D30 gated | D34 integral | escape | DR-frozen | e-prop (old) |
|---|---|---|---|---|---|---|
| fast ×5 | +1.1 [−0.1, +2.2] ≡ | +0.4 [−0.6, +1.4] ≡ | −0.6 [−1.7, +0.6] ≡ | 0.0 ≡ | +0.4 [−0.8, +1.6] ≡ | −1.4 [−3.4, +0.6] ≡ |
| pursuer 0.45 | +0.3 [−0.9, +1.3] ≡ | +0.3 [−0.7, +1.3] ≡ | −1.7 [−3.1, −0.4] ≡ (raw p 0.017, Holm 0.25) | 0.0 ≡ | −0.8 [−2.0, +0.4] ≡ | −0.7 [−2.9, +1.4] ≡ |
| crowd +9 | −0.8 [−2.0, +0.5] ≡ | −0.0 [−1.2, +1.2] ≡ | −1.4 [−2.8, −0.1] ≡ (raw p 0.044) | −0.2 [−0.3, −0.1] ≡ | **−3.2 [−4.6, −1.7] hurts** (Holm 8e-4) | **−5.9 [−8.0, −3.8] hurts** (Holm < 1e-4; TOST fails) |

How to read the table:
* ≡ = TOST-equivalent, Holm p < 0.05 (all ≤ 0.002; most < 1e-4).
* Wilcoxon agrees in direction and significance everywhere.
* R4 "adapts": **no** for all 12 plastic cells.
* Plastic-arm point estimates vs DR-frozen: −0.9 to +3.2.
* Per-net signs are mixed for every SNN v2 plastic cell except D34 integral, which is negative on all 3 nets for all
  3 shifts (−0.3 to −2.3). This is small, mostly not significant, and exploratory.

**HB1** (Frozen SNN v2, moving %, shift − none, Holm over 3): +40.4 / +27.7 / +21.8, all p < 1e-4. Per 100 s of
exposure: +7.1 / +4.1 / +2.9. **Supported.**

**HB2** (Δ moving % vs Frozen, TOST ±5, Holm over 24):

| arm | none | fast | pursuer | crowd |
|---|---|---|---|---|
| ThreshAdapt / gated / integral / escape | all ≡, \|Δ\| ≤ 1.4 | ≡ | ≡ | ≡ |
| DR-frozen | +1.6 [+0.6, +2.7] (worse, Holm 0.04; still ≡) | ≡ | ≡ | ≡ |
| e-prop (old nets) | −3.1 [−5.4, −0.8] inconclusive | **−6.3 [−8.8, −3.8]** | **−9.0 [−11.7, −6.3]** | **−5.4 [−8.1, −2.9]** |

**Not supported** as worded: e-prop reduces moving collisions by more than 5 pts on all three shifts. Its static
collisions rise by +8.1 / +9.3 / +10.1, so its failures change kind, not number. Every SNN v2 arm leaves the floor
where it was.

**Secondary (unadjusted).**
* *Shift-specific effect* = (arm − Frozen | shift) − (arm − Frozen | none):
  * DR-frozen: fast +3.3 [+1.7, +4.8], pursuer +2.1 [+0.7, +3.4]. This is because DR loses 2.9 pts without a shift
    and loses less under a shift. It is not adaptation.
  * ThreshAdapt: fast +1.8 [+0.2, +3.6] (p 0.036).
  * e-prop: crowd −6.6 [−10.1, −3.1].
* *Deadlocks*:
  * none in any SNN v2 cell: deadlock timeouts 0.0 %, total timeouts ≤ 0.1 %;
  * old nets on no shift: 12.7 % timeouts, 5.9 % deadlock. e-prop lowers them by −4.7 / −3.7, replicating the
    P1/BL pattern.
* *Anatomy* (moving collisions):

  | | no shift | fast | pursuer | crowd |
  |---|---|---|---|---|
  | side hits | 82–87 % | 63–66 % | 81–85 % | 76–84 % |
  | mover ran into a robot not moving towards it | 84–87 % | 91–92 % | 92–94 % | 80–86 % |

  * Pursuer condition: the pursuer causes 1004–1145 of 1517–1603 moving collisions.
  * Crowd condition: injected movers cause 60–65 %.
  * Frozen SNN v2 median time from onset to impact: fast 4.2 s, pursuer 6.0 s, crowd 6.1 s.

## 5. GIFs (`gifs/`, 182–353 KB; 2×3 panels Frozen / ThreshAdapt / D30 / D34 / escape / DR; robot trail in the arm colour, mover trails over the last 2 s; strips `*_strip.png` = 6 key frames × 6 arms, inspected)

Picks follow the pre-registered rules (`picks.json`):
* rule A = first episode where some arm succeeds and some fails;
* rule B = first episode where all fail and Frozen fails by a moving collision (for pursuer: by the pursuer).

All picks are net 0, seed 53000. All 36 replays equal their CSV rows (`replay_check.json`).

| GIF | what I see |
|---|---|
| `fast_movers_B_…_ep1` (all fail) | Identical trajectories for all 6 arms up to the end; no arm deviates. After 3.0 s the three movers leave 2–3 m trails. At 8.0 s a mover coming diagonally from the lower right hits the robot next to the goal disc. Every arm is hit at the same frame. |
| `fast_movers_A_…_ep13` (diverging) | 5 arms take the same path and reach the goal at 14.8–16.0 s. ThreshAdapt's path drifts slightly earlier. At 6.0 s it is caught by a fast mover sweeping horizontally across the lower half, a sweep that the others pass just after. The divergence is timing luck, not avoidance. |
| `pursuer_A_…_ep2` (diverging) | The red pursuer spawns lower right, or upper left for D34 and DR, whose earlier path changes the robot pose at the onset and so the spawn draw. Frozen / TA / gated / escape walk into the pursuer approaching from the side near the goal (11.2–12.2 s). D34 and DR reach the goal at 10.8 / 11.5 s with the pursuer right behind them. The successes come from a more favourable spawn, not from evasive behaviour. |
| `pursuer_B_…_ep7` (all fail) | The pursuer spawns ≈ 3 m away, and its trail points straight at the robot throughout. The robot keeps steering around static obstacles towards the goal, shows no evasive turn, and is hit from the front-side at 8.7–9.4 s in all 6 panels. |
| `crowd_A_…_ep7` (diverging) | 12 movers after 3 s. Frozen, gated, D34 and escape weave through and reach the goal (19.6–23.4 s). ThreshAdapt brakes and hits a static disc at 6.8 s. DR is side-swiped by a mover at 17.5 s. |
| `crowd_B_…_ep0` (all fail) | The crowd surrounds the robot's corridor. Five arms follow nearly identical paths and are hit by movers crossing their path near the goal at 12.7–13.4 s. D34 loops in place (a small circle at 8–10 s) and is hit at 11.9 s. |

Overall reading of the GIFs:
* The arms behave almost identically; divergences come from small timing or pose differences.
* No arm shows evasion of a mover approaching from the side.
* This matches the anatomy numbers: the movers run into robots that do not react to them.

## 6. Caveats (honest)

* **×5 is extreme.** The chosen fast shift makes movers 1.5–4× faster than the robot. ×1.5 / ×2 (the values first
  suggested) barely moved Frozen (−2.6 / −7.2 pts) and were outside the band. The ×5 verdict is "no arm adapts when
  movers are much faster than the robot". At ×2 there was little to adapt to.
* **Avoidability under ×5 / pursuer was not measured.**
  * The AU counterfactual (≥ 0.8 s escape window) was done for base speeds.
  * The 0.45 m/s pursuer is slightly slower than the robot (≈ 0.5 m/s), so it can be outrun, but only when the
    goal does not lie towards it.
  * Part of the floor here may be physically unavoidable for a 0.5 m/s robot.
* **Old nets have 60 units** (TOST power ≈ 0.6 by design). Their e-prop "moves the floor" result is a swap to static
  collisions. Old-net baselines are far below SNN v2 (48 % vs 82 % with no shift).
* **Weak harm signals.** D34 integral is slightly negative on all shifts and all nets (≤ −1.7, not significant after
  Holm). DR-frozen loses 2.9–3.2 on none and crowd; this matches its P4 none deficit.
* **Shift-specific effects are unadjusted secondaries.** That includes ThreshAdapt fast +1.8 (p 0.036).
* **Movers pass through static obstacles, by design.** This includes the pursuer. It is unchanged from the base env
  (AU problem B) and helps the pursuer.
* **The pursuer's spawn draw changes with the robot pose at the onset.** The env RNG is the same, but rejection
  sampling depends on the robot position, so pursuer spawns differ between arms in some episodes (seen in
  `pursuer_A`). The pairing is still by env seed; this adds noise, not bias.
* **Peak RSS.** 3.9–4.1 GB was observed during evaluation (4 workers ≈ 0.95–1.0 GB each + main 67 MB). 3.4 GB was
  measured during the final bit-check. No continuous peak log was kept for the 5 h run.
* **Two bit-checks.** The first bit-check ran with runner sha `07cee62c` (before a scheduling-only edit). The final
  one ran with `cb9d205f`, the hash locked in the prereg and used for every screening and evaluation episode. Both
  gave 270/270.

## 7. Files

* `preregistration.json/.sha256`, `choice.json/.sha256`, `screen_round2_needed.json`
* `code_before/`: pre-E4 env + registry, golden digests before/after
* `shift_sanity.json`
* `bitcheck/bitcheck_result_prelaunch.json`, `bitcheck_result_final.json` (= `bitcheck_result.json`)
* `runs/{screen,screen2,ev_fast_movers,ev_pursuer,ev_crowd,ev_none}/episodes_*.csv` + `run_*.json` + `weightlog/`
  (all < 5 MB, so not gzipped)
* `analysis/main.{md,json}` (and the interim `main_partial.*` from a 3-unit smoke test of the script, not a result)
* `figures/fig_e4_outcomes.png`, `fig_e4_forest.png`, `fig_e4_screen_dose.png`
* `gifs/*.gif`, `*_strip.png`, `picks.json`, `replay_check.json`, `gifs/sanity/`
* `logs/`: bitcheck, screen, screen2, eval, gifs, analysis
* Scripts: `scripts/e4_golden.py`, `e4_shift_sanity.py`, `e4_runner.py`, `e4_prereg.py`, `e4_choose.py`,
  `e4_analysis.py`, `e4_figures.py`, `e4_gifs.py`
* Tests: `tests/test_world_shifts.py`
* Edited (additive): `src/nmc/envs/go2_nav_env.py`, `scripts/p2_shifts.py`

## 8. Reproduce (repo root, `OMP_NUM_THREADS=1`)

```
.venv/bin/python scripts/e4_golden.py --out /tmp/g.json            # compare with code_before/golden_before.json
.venv/bin/python scripts/e4_shift_sanity.py
.venv/bin/python -m pytest -q tests/test_world_shifts.py
.venv/bin/python scripts/e4_runner.py --exp bitcheck --workers 4     # 270/270
.venv/bin/python scripts/e4_runner.py --exp screen --workers 4      # 20 min
.venv/bin/python scripts/e4_runner.py --exp screen2 --workers 4     # 9 min
.venv/bin/python scripts/e4_choose.py
.venv/bin/python scripts/e4_runner.py --exp ev_fast_movers,ev_pursuer,ev_crowd,ev_none --workers 4   # 314 min
.venv/bin/python scripts/e4_analysis.py ; .venv/bin/python scripts/e4_figures.py
MUJOCO_GL=egl .venv/bin/python scripts/e4_gifs.py pick ; MUJOCO_GL=egl .venv/bin/python scripts/e4_gifs.py render
```
