# AV — Are SNN v2's moving-obstacle collisions avoidable? (problem B ceiling)

_2026-12-04 03:20 → 07:25 EET · Track AV of W2 · PC 2 (Linux, MuJoCo 3.17.0, Python 3.11.17) · ≤ 4 workers,
`OMP_NUM_THREADS=1`, peak RSS of all AV processes 4.20 GB (`logs/rss.log`, 60 s samples) · nothing committed._

**Why.** Moving-obstacle collisions are the failure floor of every navigation arm (audit problem B):
* Frozen SNN v2 ends 15.5 % of no-shift episodes in a moving collision, and 37–56 % under the E4 world shifts.
* No plasticity arm moves this floor (`../E4_world_shifts/`).
* E4's open caveat was that nobody had checked whether a 0.5 m/s robot can avoid these collisions at all.

ROADMAP M12 proposes a dynamic-obstacle-aware teacher or navigator. Before anyone invests in that, AV measures
the avoidability ceiling on E4's own evaluation units.

## TL;DR

1. **Most of the floor is avoidable, and the existing teacher already avoids it, except for the pursuer.**
   * The clairvoyant privileged MPC (positions + velocities) removes most moving collisions relative to Frozen
     SNN v2 (R = relative reduction, seed-bootstrap 95 % CI):
     * no shift: **95.7 % [92.7, 98.3]**;
     * fast ×5: **78.1 % [75.2, 80.9]**;
     * pursuer 0.45: **71.8 % [68.0, 75.5]**;
     * crowd +9: **90.2 % [87.6, 92.6]**.
   * H1 (≥ 50 % relative) is supported in all 4 conditions (Holm p = 4e-4 each).
   * On no shift / fast / crowd this controller **is the T1 teacher SNN v2 was distilled from**: same code path,
     checked 180/180 rows identical.
   * So in those conditions problem B is a **student–teacher (imitation) gap**: Frozen − T1 = +14.8 / +43.6 /
     +33.6 pts moving collisions. A better teacher would not close it.
2. **The pursuer is the exception.**
   * T1 extrapolates the pursuer's current velocity in a straight line, which avoids only 26.6 % [22.0, 31.2].
   * Modelling the pursuit law gives 71.8 %: +19.5 pts fewer moving collisions than T1.
   * Even then, 20.5 % of pursuer episodes end in a **static** collision: the robot flees the chaser into a
     wall or a disc (GIF `pursuer_X`).
   * As a result success improves only +11.6 pts (to 66.6 %). Without the static-collision conversion it would be
     +31 pts.
3. **Velocity information is almost everything.**
   * The same MPC with positions only (movers predicted to stand still, re-observed every 40 ms) avoids just
     4.1 % [−7.0, 14.4] / 11.6 / 12.4 / 5.3 % [−1.2, 11.4] of the moving collisions. That is statistically no
     better than Frozen on no shift and crowd.
   * It also gains static collisions (8–11 %), and its success is 0.8 to 8.4 pts lower than Frozen.
   * H2: "velocity helps" in all 4 conditions: +14.2 / +37.2 / +25.7 / +31.7 pts moving collisions without
     velocity, Holm p < 1e-4.
   * Share of the avoidable part that needs velocity: **83–96 %**.
4. **The A* teacher (of the old P1 nets) is no ceiling.**
   * Compared with Frozen SNN v2 it is no better on no shift (−0.4 pts moving collisions, ns).
   * It is worse under every shift: +7.5 / +21.1 / +15.4 pts.
   * Its brake-and-yield rule gets it hit (brake fraction up to 27 % in the crowd).
5. **The LiDAR-only looming reflex recovers only a small part (EXPLORATORY).**
   * The chosen config is "auto": turn away from front threats, keep walking forward for side threats;
     TTC < 1 s, excess closing > 0.5 m/s.
   * Moving collisions fall by 1.9 / 1.9 / 2.4 / 2.1 pts (Holm p ≤ 0.004 each) = **4–13 % of the gap to the
     privileged MPC**.
   * Success changes by +1.2 (Holm 0.004) / −0.7 / +0.4 / +1.0 pts; the last three are TOST-equivalent ±3.
   * The information is in the sensor stream: in a pre-registration sanity run, 6/6 moving collisions had a
     LiDAR threat flagged 2–0.2 s before impact. What a hand-written reflex cannot supply is the right
     escape.
   * Braking reflexes made things **worse**: screening success 29–44 % vs Frozen 59 %.
6. **Geometric unavoidability** (scripted velocity-obstacle test on 465 Frozen moving collisions, net 0, seeds
   53000–53009):
   * **From the state 1 s before impact** (pre-registered primary), the realistic robot (sysid unicycle, its 4
     actions) has **no** collision-free motion in 68 % (no shift), 78 % (fast), 86 % (pursuer) and 62 % (crowd)
     of cases. Pooled 74.8 % [70.7, 78.6].
   * **From 2 s before impact** only 8.9 / 19.6 / 9.8 / 7.4 % (pooled 12.7 % [9.9, 16.1]) remain unavoidable.
   * The optimistic holonomic bound is 3.5 % pooled at 2 s.
   * Reading: the typical Frozen collision becomes unavoidable between 2 s and 1 s before impact. It is a
     late-commitment failure, not a physically unavoidable one. About 10–20 % look unavoidable even 2 s ahead;
     these are mostly fast ×5 movers, or long side-by-side "shadowing" with a mover.
7. **Bit-identity and checks.**
   * Frozen through the AV runner = E4's archived rows: **1440/1440** on all 32 E4 columns, 4 conditions,
     3 nets.
   * MPC-T1 = MPC-exact without a pursuer: **180/180**.
   * GIF replays = logged rows: **36/36**.
   * `tests/test_world_shifts.py` + `tests/test_av_avoidability.py`: 20/20 pass.
   * No shared module was edited; all code is new files, and the env / E4 runner / T1 hashes are unchanged.

![outcomes](figures/fig_av_outcomes.png)
![geometry](figures/fig_av_geometry.png)

## 1. Arms (all on E4's evaluation units, paired by env seed)

| arm | what it knows / does | units |
|---|---|---|
| **Frozen SNN v2** | E4's archived rows (`../E4_world_shifts/runs/ev_*`), nets 0–2 | 3 nets × 40 seeds × 30 eps |
| **MPC-exact** (a) | `MoverModelMPC("exact")`: the T1 MPC (sysid unicycle; 256 lattice + 64 random + warm-start candidates; 3.2 s horizon; re-plan every 40 ms). Normal movers use constant velocity + wall bounce, which **is** the env law, so this is exact. The pursuer uses the env's pure-pursuit law, rolled out against every candidate robot trajectory. Clairvoyant. **Not tuned.** | 40 seeds × 30 eps (net-independent) |
| **MPC-pos** (b) | Same MPC, but every mover is predicted to stay where it is now (no velocity). Movers are still excluded from the static cost-to-go field. | same |
| **T1 teacher** (c1) | `MPCTeacher` unchanged (= `MoverModelMPC("cv")`), the teacher of SNN v2 (T2/P2 DAgger, soft labels). P4's `ShiftAwareMPCTeacher` uses the same `plan()` on world shifts. Without a pursuer it is the same code path as MPC-exact (identity 180/180), so it was run only on the pursuer condition. | same |
| **A\* teacher** (c2) | `PrivilegedExpert` (inflate 0.9, fallbacks 0.9 / 0.7 / 0.55), the teacher of the old P1 nets: constant-velocity sweep at 0 / 0.3 / 0.6 s plus a brake-yield rule | same |
| **Frozen + loom** (exploratory) | Frozen SNN v2 + `LoomingReflex` (LiDAR + v + ω only). Per-beam range rate, ego-motion compensated (rotation by shifting the old scan, translation by v·cos θ). A threat (excess closing > e_thr, TTC < ttc_s, a neighbour beam agrees, not an edge jump) triggers a response held for 0.2 s. The network runs every step and only the executed action is replaced. | 3 nets × 40 seeds × 30 eps |

Conditions (from E4's hash-locked `choice.json`): no shift; fast movers ×5 (0.75–2.0 m/s); pursuer 0.45 m/s; crowd
+9 movers. All shifts start at 3.0 s.

## 2. Design, hashes, timing

| item | value |
|---|---|
| prereg | `preregistration.json`, sha256 **`90b8b00a…84ec`**, written **04:03:07** (`scripts/av_prereg.py`; hashes of 17 code / config files) |
| loom screening | launched 04:03 (2 workers), seeds 55000–55003 × 3 nets × 4 conditions × 30 eps, 12 grid configs + Frozen = 18,720 eps, 71 min |
| choice | `choice.json`, sha256 **`cf2de2a8…246a`**, written **05:15:29** by `scripts/av_choose.py`, mechanical: max mean success over the 4 conditions → grid #9 `auto, ttc 1.0 s, e_thr 0.5 m/s` (screen: 60.1 % vs Frozen 59.2 %) |
| privileged eval | `pv_pursuer,pv_fast_movers` 04:03–06:01 (2 workers); `pv_none` 06:01–06:45; `pv_crowd` + `t1_identity` 06:10–07:08 |
| loom eval | 05:16–06:10 (2 workers), 14,400 eps |
| seed freshness | `seed_scan.json`: 21,720 CSVs under `archive/` + `data/` contain no seed or env seed in 55000–55099 / 5,500,000–5,509,999 |
| episodes | eval 30,000 (privileged 15,600, loom 14,400) + screening 18,720 + bit-checks 1,620 + GIF replays |
| compute | MPC 5–8 ms per decision (median); A* 0.5–1.1 ms; SNN + reflex 0.8 ms |

**Pre-prereg runs (disclosed in the prereg).**
* Unit tests.
* A 5-episode timing smoke on seed 53000 ep 0 (all reached the goal).
* The 1440-row Frozen bit-check: its outcomes were already archived by E4, and it also produced the geometry
  input.
* A reflex shadow-mode sanity run on throw-away env seeds 5,990,000–009. It changed the e_thr grid from
  (0.15, 0.3) to (0.3, 0.5) because 0.15 flagged up to 6 % of decisions in a mover-free world. See
  `reflex_sanity.json` and the debug log.

**Deviation.** `av_choose.py` crashed after the screening on a `numpy.bool_` in `json.dumps`. I wrapped it in
`bool()` and re-ran it 1 min later. The rule and the data are unchanged; the locked original is
`logs/av_choose.py.prereg_locked`, and this is the only file whose hash differs from the prereg. A second,
cosmetic fix: `analysis/geometry.md` had `np.float64(...)` wrappers stripped with sed after generation.
`geometry.json` is untouched.

## 3. Results (`analysis/main.md` / `main.json`: everything, including Wilcoxon and TOST p values)

**5-way outcome split** (% of episodes; success / moving / static; falls ≤ 1 %, timeouts ≤ 0.8 %):

| arm | none | fast ×5 | pursuer 0.45 | crowd +9 |
|---|---|---|---|---|
| Frozen SNN v2 | 82.4 / 15.5 / 1.7 | 43.1 / 55.9 / 0.7 | 55.0 / 43.2 / 1.5 | 59.1 / 37.3 / 3.2 |
| Frozen + loom | 83.6 / 13.6 / 2.2 | 42.3 / 54.0 / 3.1 | 55.4 / 40.8 / 3.4 | 60.1 / 35.2 / 4.2 |
| MPC-pos (b) | 74.0 / 14.8 / 10.5 | 42.2 / 49.4 / 8.0 | 52.8 / 37.8 / 8.8 | 53.0 / 35.3 / 11.0 |
| **MPC-exact (a)** | **98.8 / 0.7 / 0.2** | **87.2 / 12.2 / 0.3** | **66.6 / 12.2 / 20.5** | **95.6 / 3.7 / 0.4** |
| T1 teacher (c1) | = MPC-exact | = MPC-exact | 65.9 / 31.7 / 1.9 | = MPC-exact |
| A* teacher (c2) | 72.9 / 15.1 / 10.2 | 29.4 / 63.4 / 6.1 | 27.2 / 64.2 / 7.8 | 33.7 / 52.7 / 12.8 |

**Avoidable fraction** R = 1 − moving(arm) / moving(Frozen), in % with seed-bootstrap 95 % CI:

| arm | none | fast ×5 | pursuer | crowd |
|---|---|---|---|---|
| MPC-exact (a) | 95.7 [92.7, 98.3] | 78.1 [75.1, 80.9] | 71.8 [68.0, 75.5] | 90.2 [87.6, 92.6] |
| MPC-pos (b) | 4.1 [−7.0, 14.4] | 11.6 [8.2, 15.0] | 12.4 [7.1, 17.5] | 5.3 [−1.2, 11.4] |
| T1 teacher (c1) | 95.7 | 78.1 | 26.6 [22.0, 31.2] | 90.2 |
| A* teacher (c2) | 2.5 [−14.9, 18.6] | −13.5 [−18.6, −8.5] | −48.8 [−56.0, −42.2] | −41.2 [−50.6, −32.4] |
| Frozen + loom | 12.0 [7.7, 16.4] | 3.4 [1.5, 5.3] | 5.5 [3.3, 7.6] | 5.7 [3.0, 8.5] |

**Pre-registered tests.**
* **H1**: supported in all 4 conditions; one-sided bootstrap p(R ≤ 50 %) < 1e-4, Holm 4e-4. Δ moving vs Frozen:
  −14.8 / −43.6 / −31.0 / −33.6 pts.
* **H2**: "velocity helps" in all 4 conditions (Holm p < 1e-4). MPC-pos − MPC-exact = +14.2 [12.1, 16.2] /
  +37.2 [34.5, 39.9] / +25.7 [22.5, 28.8] / +31.7 [28.9, 34.4] pts.
* **H3** (Holm over 8):
  * T1 beats Frozen everywhere: −14.8 / −43.6 / −11.5 / −33.6 pts.
  * A*: none −0.4 [−3.1, +2.4] inconclusive; worse under fast / pursuer / crowd (+7.5 / +21.1 / +15.4).
* **H4** (exploratory, Holm over 8):
  * The reflex lowers moving collisions in all 4 conditions (−1.9 to −2.4 pts, Holm ≤ 0.004).
  * Success: +1.2 [+0.5, +2.0] on none (helps); fast / pursuer / crowd TOST-equivalent ±3.
  * It triggers 3.6–5.3 times per episode and overrides 1.2–4.7 % of decisions.
  * Part of the drop in moving collisions reappears as static collisions (+0.5 to +2.4 pts), which is why success
    barely moves.

**Episode level** (descriptive): in the env episodes where Frozen hit a mover, MPC-exact did **not** end in a
moving collision in 97 % (none), 80 % (fast), 75 % (pursuer) and 94 % (crowd). For MPC-pos the figures are
42 / 22 / 26 / 35 %.

**Anatomy.**
* MPC-exact's own residual moving collisions under fast ×5: 36 % are rear hits, against 16 % for Frozen. These are
  movers faster than the robot catching it from behind.
* Pursuer condition: 136 of MPC-exact's 146 moving collisions come from the pursuer itself.
* MPC-exact's 246 static collisions in the pursuer condition (20.5 % of episodes):
  * 183 against obstacle discs and 63 against the arena walls;
  * median time 11.6 s;
  * median closest pursuer distance in the episode 1.0 m.
  * In other words the robot was fleeing.

**Geometric test** (`analysis/geometry.md`; % with no collision-free motion until t_imp + 1 s):

| condition | n | 0.5 s | **1.0 s (primary)** | 1.5 s | 2.0 s | holonomic, 2.0 s |
|---|---|---|---|---|---|---|
| none | 47 | 91.5 | **68.1 [53.8, 79.6]** | 23.9 | 8.9 [3.5, 20.7] | 8.9 |
| fast ×5 | 170 | 99.4 | **77.6 [70.8, 83.3]** | 49.7 | 19.6 [14.3, 26.3] | 1.8 |
| pursuer | 125 | 96.0 | **86.4 [79.3, 91.3]** | 34.7 | 9.8 [5.7, 16.3] | 2.4 |
| crowd | 123 | 88.6 | **61.8 [53.0, 69.9]** | 23.8 | 7.4 [4.0, 13.5] | 5.0 |
| pooled | 465 | 94.8 | **74.8 [70.7, 78.6]** | 36.2 | 12.7 [9.9, 16.1] | 3.5 |

How the test is set up:
* Collision-model calibration: the model clearance of the logged pose at the impact decision has median −0.10 m
  (p10–p90 −0.12 to −0.06). The two-circle model therefore calls every logged impact a collision, so the
  pre-registered sensitivity margin is 0 and equals the primary analysis.
* I checked the 4 no-shift cases that are "unavoidable at 2 s" by hand. In each, the mover was already within
  0.26–0.36 m of contact 2 s before impact: the robot had been shadowing it.

## 4. GIFs (`gifs/`; panels Frozen net 0 | MPC pos+vel | MPC pos only | Frozen + loom net 0; robot trail in the arm colour, mover trails over 2 s, pursuer red; strips `*_strip.png` = 6 key frames, all inspected; replay ≡ log 36/36, `replay_check.json`)

Picks follow the pre-registered rules (`picks.json`):
* G1 = Frozen hit by a mover, MPC-exact succeeds;
* G2 = both are hit.

All picks are seed 53000.

| GIF | what I see |
|---|---|
| `none_G1_…_ep13` | All four take nearly the same route up the arena. A slow mover drifts across the goal area: pos-only is hit there at 14.8 s, and Frozen and loom are hit at 17.2–17.3 s, a few tenths of a metre from the goal. MPC pos+vel arrives with slightly different timing, passes behind the mover and reaches the goal at 18.0 s. |
| `none_G2_…_ep5` (both hit) | The goal lies beyond a corridor between static discs, and two slow movers converge into it (movers pass through statics). All four robots enter it. MPC pos+vel brakes at 7.6 s and survives to 9.5 s, then is squeezed between the two movers. A genuinely hard case: the only escape would have been to wait outside the corridor. |
| `fast_movers_G1_…_ep1` | After 3 s the three movers sweep 2–3 m trails. Frozen (8.0 s) and pos-only (8.2 s) are hit by a fast diagonal mover just before the goal. MPC pos+vel steers so that the mover passes ahead of it and reaches the goal at 9.4 s. The **loom reflex also escapes**: it turns away (L) at 8.8 s, loops and reaches the goal at 11.0 s. |
| `fast_movers_G2_…_ep26` (both hit) | A ×5 mover crosses right at the goal. Frozen, pos-only and loom walk into it at 8.1–8.4 s (the loom reflex fires at 7.4 s, too late). MPC pos+vel turns aside at 7.4 s and loops to let it pass. At 12.2 s, still near the goal, it is hit by a second fast mover arriving diagonally. With 2 m/s movers bouncing in a 8.4 m box the robot gets no gap in time. |
| `pursuer_G1_…_ep11` | The pursuer spawns just right of the goal. All four walk the same line towards the goal. Frozen (9.2 s) and loom (8.8 s; its reflex fires at 7.8 s on a rear-side threat and pushes it forward) meet the pursuer at the goal. Both MPCs edge left and slip past it into the goal (9.3 / 9.6 s). This is one of the few cases where positions alone suffice: the pursuer barely moves relative to the goal. |
| `pursuer_G2_…_ep7` (both hit) | The red pursuer spawns **next to the goal**. Frozen, pos-only and loom walk straight into it at 9.4–9.7 s. MPC pos+vel turns away, circles the lower-left region for 8 s with the pursuer following, gets pinned against the south wall near a static disc, and is hit at 17.6 s. The robot cannot reach a goal that the pursuer is guarding. |
| `pursuer_X_…_ep2` (exploratory, not pre-registered: first MPC-exact static collision) | The pursuer sits on the goal side. MPC pos+vel flees north-west for 15 s with the pursuer trailing about 1 m behind, and finally hits the north wall at 28.7 s. MPC pos-only hits a static disc next to the goal at 9.8 s. This is the "moving → static" conversion. |
| `crowd_G1_…_ep0` | 12 movers. All four robots take almost the same line to the goal. Near the goal, Frozen, pos-only and loom are hit by a mover crossing from the right (12.7–13.0 s). MPC pos+vel times its last metre so that the mover passes, and reaches the goal at 12.3 s. The difference is timing, not route. |
| `crowd_G2_…_ep22` (both hit) | A long diagonal walk through 12 movers, ending at a goal ringed by movers. All four are side-swiped close to the goal: loom 19.0 s, MPC pos+vel 19.3 s, Frozen 19.7 s, and pos-only, after a wider loop, 22.1 s. |

**Overall reading of the GIFs.**
* The velocity-aware MPC avoids movers mostly through **small timing and heading choices** (it lets a mover pass,
  then goes), not through big detours.
* Without velocity, the same planner walks into the same hits as Frozen.
* The reflex occasionally produces a real dodge (fast G1), but usually reacts too late or in the wrong direction.

## 5. Caveats (honest)

* **"Privileged" means clairvoyant.** MPC-exact gets the true mover velocities and the env's exact motion law,
  including bounces and the pursuit rule, with no estimation noise or latency. A real robot would have to
  estimate velocities from LiDAR or a tracker, so the numbers are a **ceiling**.
* **MPC-pos is a lower bound on what positions can buy.** It assumes movers stand still. A planner that
  differentiates positions over time would effectively have velocity again. So (b) means "no motion model", not
  "a cleverer position-only planner".
* **The T1 = MPC-exact identity** holds because in this env constant velocity + bounce *is* the true law. Under
  a world with accelerating or reactive movers, T1 would also be a mis-specified model, as it is for the pursuer.
* **The student gap is the headline, not a better teacher.** Frozen SNN v2 sits 15–44 pts of moving collisions
  above its own teacher. The likely reasons are:
  * the student sees only LiDAR, with no velocities;
  * it was trained mostly without world shifts;
  * imitation of a clairvoyant teacher is under-determined from one scan.

  These reasons were not tested here. A memory-equipped student (velocity estimates from scan history) or
  shift-world DAgger would be the M12 experiment.
* **Pursuer.** Avoiding the chaser often trades a moving collision for a static one: 20.5 % static and only
  +11.6 success. The pursuer passes through static discs and the robot cannot, so "flee" has a natural end. A
  0.45 m/s pursuer against a 0.25–0.5 m/s robot that must turn is only partly escapable. The pursuer spawn also
  depends on the robot pose at the onset (E4 caveat), so arms do not always face the same spawn.
* **Geometry test.**
  * The sequence set is finite (about 3,000 piecewise-constant sequences per case): "unavoidable" may be
    slightly overstated. The holonomic bound shows the optimistic limit.
  * The robot model is the T1 sysid unicycle with T1's two-circle footprint, not MuJoCo's.
  * The sample covers net 0 only. It counts all moving collisions in 10 seeds, not a random sample of all 3 nets.
  * The 1.0 s primary is "unavoidable from the state 1 s before"; it does not mean the episode was unavoidable.
* **The reflex is a single hand-designed family** with one screening round on 4 seeds. Better reflexes may exist,
  for example ones with object tracking. All H4 results are exploratory.
* **A\* settings are the D3 / collection settings.** They were not re-tuned for shifts.
* **Peak RSS** is from 60 s sampling: 4.20 GB summed over all AV processes. The budget was 5 GB.

## 6. Files

* `preregistration.json/.sha256`, `choice.json/.sha256`, `seed_scan.json`, `reflex_sanity.json`, `.gitignore`
  (git-ignores `runs/bitcheck/traj/`, 25 MB of per-decision trajectories, reproducible in 2 min)
* `runs/{bitcheck,screen,pv_*,lm_*,t1_identity}/episodes_*.csv` + `run_*.json` (all < 5 MB, not gzipped)
* `bitcheck/bitcheck_bitcheck.json` (1440/1440), `bitcheck/t1_identity.json` (180/180)
* `analysis/main.{md,json}`, `analysis/geometry.{md,json}` (per-collision records)
* `figures/fig_av_outcomes.png`, `fig_av_geometry.png`
* `gifs/*.gif`, `*_strip.png`, `picks.json`, `replay_check.json`
* `logs/`: bitcheck, screen, choose, lm, pv_B, pv_none, pv_crowd, analysis, geometry, gifs, reflex_sanity,
  rss.log, chain scripts, `av_choose.py.prereg_locked`
* New code:
  * `src/nmc/controllers/mpc_variants.py`, `src/nmc/controllers/looming_reflex.py`;
  * `scripts/av_runner.py`, `av_prereg.py`, `av_choose.py`, `av_bitcheck.py`, `av_geometry.py`, `av_analysis.py`,
    `av_figures.py`, `av_gifs.py`, `av_seed_scan.py`, `av_reflex_sanity.py`;
  * `tests/test_av_avoidability.py` (9 tests).
* Debug log: `docs/debug-log/2026-12-04_av-looming-reflex-false-closing.md`

## 7. Reproduce (repo root, `OMP_NUM_THREADS=1`)

```
.venv/bin/python -m pytest -q tests/test_av_avoidability.py tests/test_world_shifts.py
.venv/bin/python scripts/av_seed_scan.py ; .venv/bin/python scripts/av_reflex_sanity.py
.venv/bin/python scripts/av_runner.py --exp bitcheck --workers 4 ; .venv/bin/python scripts/av_bitcheck.py bitcheck
.venv/bin/python scripts/av_runner.py --exp screen --workers 4 ; .venv/bin/python scripts/av_choose.py
.venv/bin/python scripts/av_runner.py --exp pv_none,pv_fast_movers,pv_pursuer,pv_crowd,lm_none,lm_fast_movers,lm_pursuer,lm_crowd,t1_identity --workers 4
.venv/bin/python scripts/av_analysis.py ; .venv/bin/python scripts/av_geometry.py ; .venv/bin/python scripts/av_figures.py
MUJOCO_GL=egl .venv/bin/python scripts/av_gifs.py pick ; MUJOCO_GL=egl .venv/bin/python scripts/av_gifs.py render
```
