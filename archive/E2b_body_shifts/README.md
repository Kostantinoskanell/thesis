# E2b — All adaptation arms on the E2 body shifts (actuator_asym, torque_loss, payload, ice)

**Date:** 2026-12-03 19:45 → 2026-12-04 01:30 EET · **Track:** E2b (W2) · **Machine:** PC 2 (Linux, MuJoCo 3.17.0, 5 workers,
peak run RSS 5.1 GB, `logs/mem.log`) · **Builds on:** `../S4b_gate_heldout/` (units, severities), `../R4_shifts/`,
`../P3_adaptation/` (η), `../P4_dr_ceiling/` (DR nets), `../S5_integral_threshold/` (D34), `../BL_deadlock_baselines/` (escape
reflex), `../AU_experiment_audit/` (problems 1/A and 5/E) · **Status:** done. Nothing committed. No shared module edited.

## TL;DR

* **Question.** On the four E2 body shifts, how does every arm compare with Frozen SNN v2? Are D30 (gate) and D34
  (integral) protective on shifts they were never designed or screened on? The shifts are actuator_asym ×0.6,
  torque_loss ×0.57, payload +9 kg and terrain μ 0.2 (ice), all with onset at 3 s.
* **Design.**
  * 8 arms × 4 shifts × 120 units × 30 episodes = **115,200 episodes**.
  * Units: the 60 S4b units (seeds 9200–9219) plus 60 fresh units (9700–9719), on 3 nets.
  * The 21,600 Frozen / ThreshAdapt / gated episodes on the S4b units are a re-run of S4b, and **21,600 / 21,600 of
    them are identical** to the archived rows.
  * Pre-registration sha256 **`99eadb02…a3771`**, frozen at 19:54, before any evaluation episode. Its MDE analysis is
    the reason for 120 units instead of 60.
* **Headline: nothing helps on body shifts, and three arms hurt.** Δ success vs Frozen (pts, 95 % CI, Holm over 28):
  * actuator_asym:
    * ThreshAdapt **−3.7 [−5.6, −1.8]** (Holm p 0.004). It replicates S4b on new units: fresh units alone −3.0.
    * R-STDP **−3.1 [−5.0, −1.2]** (Holm p 0.04).
    * DR-frozen −2.6 [−4.5, −0.6] (Holm p 0.24, n.s.).
  * BL escape reflex: torque_loss **−1.8 [−2.6, −1.0]** (Holm p 0.001) and payload **−1.7 [−2.3, −1.1]** (Holm p 4e-6).
  * All other 22 cells are null, with |Δ| ≤ 1.9.
  * No arm helps on any shift, and none "adapts" by R4 §5.
* **D30 gated and D34 integral are PROTECTIVE (pre-registered verdict).** Both are TOST-equivalent within ±5 on all
  4 shifts (Holm-8 p ≤ 8e-5).
  * D30 gated: actuator_asym −1.2 [−3.2, +0.7], torque_loss +0.2, payload −0.2, terrain +0.1.
  * D34 integral: actuator_asym +0.6 [−1.2, +2.3], torque_loss +0.0, payload +0.3, terrain −0.8.
  * **D34 is not adaptive here.** R7 predicted a gain on actuator_asym; the observed +0.6 is n.s. (MDE 2.6 pts).
  * D34 does beat ungated ThreshAdapt: +4.3 [+2.3, +6.2] (Holm-12 p 5e-4).
* **Why nothing helps: the body shifts make the walker collapse, and the navigator cannot fix that.**
  * Falls make up 20–35 % of episodes. The audit's collapse rule (trunk < 0.20 m for > 1 s) moves 0.2–5.3 % of Frozen's
    episodes into "fall". Example, Frozen on actuator_asym: 146 moving collisions, 26 timeouts and 20 static
    collisions were robots that had already collapsed.
  * **17 % of Frozen's actuator_asym "moving-obstacle collisions" are collapsed robots that a mover ran into**
    (146/842; torque_loss 71/829).
  * After relabelling, timeouts all but vanish (≤ 0.1 %): every body-shift timeout is a collapse-stall, not a
    navigation deadlock.
  * The escape reflex fires on these sagging robots (moved < 0.1 m in 2 s). In those episodes the forced turns raise
    falls from 52 % to 69 % (actuator_asym), hence its loss. *Exploratory.*
* **GIFs.** 8 four-arm replays; all 32 arm replays reproduce their logged rows. They show:
  * the collapse-stall: Frozen sags to 0.17–0.18 m and creeps for 45 s until a mover hits it;
  * crouched limping that ends in sideways roll-overs;
  * ThreshAdapt rolling over after a 20 s collapse.
  * The rule-A picks (episode 0) are **not representative**. There, Frozen fails while the three threshold arms
    reach the goal on one *identical* path (see §6).

## 1. Question and arms

| arm (CSV name) | parameters (from hash-locked files, checked by the runner) | held-out status on body shifts |
|---|---|---|
| Frozen SNNv2 | `assets/snn_v2/` | reference |
| ThreshAdapt SNNv2 | η 2⁻¹⁰ (`P3_adaptation/eta_choice.json`; LF sha 41c216c7…, recorded CRLF sha 242f37b4…, see debug-log 2026-11-27) | S4b units seen before (S4b) |
| ThreshAdapt gated SNNv2 (D30) | `S4_homeostatic_gate/gate_choice.json` (8974246d…) | S4b units seen before; fresh units new |
| ThreshIntegral SNNv2 (D34) | `S5_integral_threshold/integral_choice.json` (6b3f11d3…), I_max 2⁻⁴ | **never run on a body shift → genuine held-out test** |
| Frozen SNNv2@DR | P4 DR nets `assets/snn_v2_dr/`; DR distribution has no body shift | held-out |
| e-prop SNNv2 | P3 chosen (layer η 0.07719 / 0.002694, anchor 0.005) | first body-shift run |
| R-STDP SNNv2 | P3 chosen (η 0.005, anchor 0.005) | first body-shift run |
| Frozen SNNv2+escape | BL `choice.json` (e17ea4fe…): k 2 s, 0.10 m, 1 s random turn | first body-shift run |

Not run: offline-retrain ceilings. No body-shift ceiling nets exist, so no "% of ceiling" can be reported. Sand
(μ 1.6) is also not run: R4 screened it at 65 % success, outside the 20–60 % band, and never chose it.

## 2. Design (pre-registered: `preregistration.json`, sha256 in `preregistration.sha256`)

* **Units.**
  * 3 nets × seeds 9200–9219 ∪ 9700–9719 = 120 per shift. They are the same for every arm and shift.
  * Env seed = seed·100 + ep: 920000–921929 and 970000–971929. Plastic state is carried over the 30 episodes.
  * The fresh range was checked as disjoint from every archive range (list in the prereg). 9790 is a bit-check-only
    seed.
* **Statistics.**
  * Per-unit success. Paired Δ with bootstrap 95 % CI (10k resamples), paired t and Wilcoxon.
  * Primary: Holm over 7 arms × 4 shifts = 28.
  * TOST ±5 for D30 and D34, Holm over 8. NON-HARM / HARM / INCONCLUSIVE uses the S4b rule.
  * PROTECTIVE iff NON-HARM on all 4 shifts.
  * Secondary: Int − gated, Int − TA and gated − TA (Holm-12); every arm vs DR and R4 §5 "adapts"; S4b-unit vs
    fresh-unit estimates; 5-way split (priority success > static > moving > fall > timeout); collapse relabel;
    DiD; weight logs; escape statistics.
* **Sample size.** S4b's unit SD of paired differences is 9.8–12.7 pts.
  * At 60 units the Holm-28 MDE is 5.0–6.5 pts, and TOST power is near 0.
  * At 120 units the MDE is 3.5–4.6 pts, giving 80 % TOST power for |Δ| ≤ 1.1–2.0 pts.
  * Realised MDE (Holm-28, worst case): 3.1–4.5 pts. For the BL arm it is 0.9–1.6 pts, because the arm is
    near-identical to Frozen until an escape fires.
* **Collapse logging.** Additive and read-only: `env.bot.data.qpos[2]` is read every decision, plus BL's odometry
  still-tracker. The extra columns are `h_min, h_final, t_low_s, t_collapse, t_end, max_still_s, t_still5,
  final_dist, n_escape, n_override`.

### Bit-identity (`bitcheck/bitcheck_result.json`, `reuse_check.json`)

| check | result |
|---|---|
| S4b rows: Frozen a_asym n0 s9200, TA torque n1 s9201, gated terrain n2 s9202, gated payload n0 s9203 | 4 × 30/30 identical |
| P4 DR-frozen steer_bias n0 s8000 | 30/30 |
| S5 integral steer_bias n0 s4200 | 30/30 |
| BL escape steer_bias n0 s8000 | 30/30 |
| runner ≡ `p2_runner.run_task` on bit-check seed 9790 (e-prop, R-STDP, integral, DR) | 4 × 10/10 |
| **full reuse check**: all re-run Frozen/TA/gated episodes on the 60 S4b units vs S4b CSVs | **21,600 / 21,600 identical** |

No shared module was edited (`p2_runner.py`, `bl_runner.py`, `thresh_integral.py` hashes recorded in the prereg and
unchanged at the end). For that reason the frozen-SNN-v2 and P1 default re-checks were not needed. The frozen SNN v2
default path is in any case covered by the 7,200 identical Frozen rows.

## 3. Results (`results.md`, `results.json`; 120 complete units per shift)

![forest](fig_forest_e2b.png)

| shift | Frozen % | ThreshAdapt | D30 gated | D34 integral | DR-frozen | e-prop | R-STDP | BL escape |
|---|---|---|---|---|---|---|---|---|
| actuator_asym | 47.3 | **−3.7 [−5.6, −1.8]** ↓ | −1.2 [−3.2, +0.7] | +0.6 [−1.2, +2.3] | −2.6 [−4.5, −0.6] (Holm 0.24) | +1.2 [−0.6, +2.9] | **−3.1 [−5.0, −1.2]** ↓ | −0.9 [−1.4, −0.3] (Holm 0.07) |
| torque_loss | 41.9 | −0.6 [−2.7, +1.5] | +0.2 [−1.6, +2.0] | +0.0 [−1.8, +1.8] | +1.2 [−0.9, +3.3] | −1.2 [−2.8, +0.5] | −1.4 [−3.4, +0.5] | **−1.8 [−2.6, −1.0]** ↓ |
| payload | 43.4 | +1.2 [−0.9, +3.4] | −0.2 [−2.4, +1.9] | +0.3 [−1.9, +2.5] | +1.8 [−0.3, +4.0] | −0.5 [−2.3, +1.4] | −0.2 [−2.2, +1.7] | **−1.7 [−2.3, −1.1]** ↓ |
| terrain (ice) | 49.4 | +0.3 [−1.7, +2.2] | +0.1 [−1.8, +1.9] | −0.8 [−2.7, +1.1] | +1.0 [−1.2, +3.2] | +1.9 [+0.3, +3.4] (Holm 0.42) | −1.4 [−3.3, +0.6] | −0.4 [−0.8, +0.1] |

↓ = "hurts" in the Holm-28 family. There are no "helps" calls. Per-net signs for the four significant cells: TA
a_asym − − −, R-STDP a_asym − − −, BL torque − − −, BL payload − − −.

**Pre-registered non-harm (TOST ±5, Holm-8):**
* D30 gated: actuator_asym p 8e-5, torque_loss 4e-6, payload 5e-5, terrain 4e-6 → NON-HARM ×4 → **PROTECTIVE**.
* D34 integral: 1e-5, 2e-6, 6e-5, 5e-5 → NON-HARM ×4 → **PROTECTIVE**.
* D34 adaptive (helps) on: **no shift**.

**Secondary.**
* Int − gated on actuator_asym: +1.8 [−0.0, +3.7] (Holm-12 0.58).
* Int − TA: **+4.3 [+2.3, +6.2]** (Holm-12 5e-4).
* Gated − TA: +2.5 [+0.7, +4.2] (Holm-12 0.09).
* All other Holm-12 contrasts are null.
* **Fresh units only** (the part D30 had never seen), actuator_asym: TA −3.0 [−5.7, −0.2], gated −0.6 [−3.1, +1.9]
  (TOST p 7e-4), integral +1.1 [−1.4, +3.5].
* S4b units: TA −4.4, gated −1.8, i.e. S4b's numbers exactly.
* DR-frozen's actuator_asym deficit sits on the S4b units (−4.3) and not on the fresh ones (−0.8). Treat it as noise
  at this n.
* Learning curves are flat (`fig_curves_e2b.png`). No DiD vs Frozen is significant except DR (−7.5, p 0.03) and
  R-STDP (−9.3, p 0.03) on terrain, both unadjusted and against 28 descriptive tests. In short, nothing learns across
  episodes.

### Outcome split and collapse relabel

![outcomes](fig_outcomes_e2b.png)

* **ThreshAdapt / R-STDP on actuator_asym lose via static collisions**: TA +3.4 [+2.2, +4.7] and R-STDP +1.4. This is
  the steer_bias signature, as in S4b. Gated shows +1.6; integral −0.7 [−1.9, +0.4].
* **The BL escape reflex loses via falls.** Falls rise by +3.5 / +4.2 / +2.3 pts on actuator_asym / torque_loss /
  payload, while moving collisions fall by 2.1 / 1.8 / 0.5 pts and timeouts by 0.8.
  * It fires in 21 / 30 / 15 / 10 % of episodes. On these shifts a "standstill" is usually a sagging robot: 75 % of
    escape episodes on actuator_asym had a Frozen collapse in the same episode.
  * Within those episodes falls go from 52 → 69 % (a_asym) and from 57 → 71 % (torque_loss).
  * Reading (*exploratory*): forcing a turn on weakened legs tips the robot over.
* **Collapse relabel** (trunk < 0.20 m for > 1 s; secondary):
  * Frozen falls 20.1 → 25.4 % (a_asym), 32.2 → 35.3 % (torque), 34.6 → 34.8 % (payload), 28.7 → 29.2 % (ice).
  * Moved into "fall", Frozen on actuator_asym: 146 moving collisions, 26 of 30 timeouts, 20 static collisions.
    On torque_loss: 71 moving, 32 of 34 timeouts, 7 static.
  * After relabelling, timeouts drop to ≤ 0.1 % in every arm. **The audit's suspicion (problem E) is confirmed at
    scale: body-shift timeouts are collapse-stalls.**
  * 31 / 32 / 12 Frozen episodes on actuator_asym / torque_loss / payload collapsed for > 1 s and still reached the
    goal (they were not relabelled, as pre-registered).
  * No arm's relabelled fall rate differs from Frozen's except R-STDP a_asym (+2.6 [+0.7, +4.6]) and BL escape
    (+1.8 / +2.6 / +2.3).
* **Weight logs.**
  * Gate closure on actuator_asym is 0.21 (S4b 0.21); the integral arm's is 0.23.
  * The integral drive is mean −0.085, i.e. it steers right against the weak left side. |I| is 0.008, about ¼ of its
    steer_bias level (S5: 0.03), and 2 % of neurons sit at the clamp. The trim is too small to change outcomes.
  * R-STDP moves its input weights 4–13 % (dWrel L0 0.04–0.13); e-prop moves them 0.03 %.

## 4. Verdicts

| question | answer |
|---|---|
| Does any arm help on a body shift? | **No** (0/28 "helps"; MDE 3.1–4.5 pts). R4 §5 "adapts": none. |
| Which arms hurt? | ThreshAdapt (a_asym −3.7, replicated on fresh units), R-STDP (a_asym −3.1), BL escape reflex (torque −1.8, payload −1.7) |
| D30 protective on held-out body shifts? | **PROTECTIVE** (pre-registered). Replication + extension; fresh-unit-only also equivalent |
| D34 protective (held-out test)? | **PROTECTIVE** (pre-registered), all 4 shifts TOST-equivalent |
| D34 adaptive on actuator_asym (R7 prediction)? | **No**, +0.6 [−1.2, +2.3] (n.s.). Better than ungated TA (+4.3) but not than gated (+1.8, n.s.) |
| DR-frozen (held out too) | ≡ Frozen everywhere (−2.6 on a_asym, n.s. after Holm) |
| e-prop / R-STDP | e-prop null on all 4 shifts; R-STDP hurts on a_asym |

## 5. Caveats

1. **Fall-dominated shifts.** 20–37 % of episodes end in falls (25–38 % after relabelling), which is a locomotion
   failure the navigator cannot prevent. These shifts test non-harm more than adaptation. That D34 shows no gain on
   actuator_asym may reflect this ceiling rather than the mechanism. Only actuator_asym pulls to one side, and its
   pull is weak (gate closure 0.21 vs 0.70 under steer_bias).
2. **Moving-obstacle floor (AU problem B).** It is 17–24 % of episodes here and dilutes every Δ. Part of it is
   collapsed robots being hit.
3. **D30 is not fully held out.** Half of its units are S4b's. The fresh half gives the same answer.
4. **The collapse threshold (0.20 m, > 1 s) is the audit's proposal and was not validated** against a visual label
   set. 75 collapsed-then-reached Frozen episodes show that low height does not always mean the robot is lost.
5. **The BL escape mechanism reading is exploratory.** The arm was designed for navigation deadlocks; on body shifts
   its trigger confounds sag with standstill.
6. PC 2 only. Units are bit-reproducible on PC 2 only (P4 §2).
7. The terrain shift is ice only (sand not run, §1).

## 6. GIF gallery (`gifs/`; all < 400 KB; replay ≡ log for all 32 arm replays, `gifs/replay_check.json`)

Each GIF has the top-down arena with trails (Frozen blue, ThreshAdapt orange, D30 green, D34 violet) and, below it, a
chase camera per arm. Labels show t, action, trunk height and gate closure. Picks follow the pre-registered rules
(`gifs/picks.json`):
* **A**: the first episode in which at least one arm succeeds and at least one fails;
* **B**: the first episode in which Frozen is relabelled "collapse".

Frames were inspected via `*_strip.png` and per-decision traces (`*_trace.json`).

| GIF | what the robots do |
|---|---|
| `actuator_asym_B_net0_seed9200_ep4.gif` | **Collapse-stall (problem E, seen).** Frozen and ThreshAdapt sag at 6.0 s, right after the shift, to 0.17–0.18 m, crouched with the weak left side low. Frozen then stays collapsed for ~47 s, mostly commanding "right"/"brake" (53 % / 30 %). It moves 6.5 m in total and 0.03 m in its last 10 s, and is finally hit by an orange mover at 53.5 s, so it is logged as a "moving collision". ThreshAdapt, also collapsed, rolls onto its side at 27.7 s (FELL). D30 and D34 stay upright (0.27–0.28 m) and walk straight into a static disc at 8.0 s / 8.5 s. |
| `actuator_asym_A_net0_seed9200_ep0.gif` | Frozen veers left after the shift and hits a static disc at 4.9 s. The three threshold arms take one identical path (ThreshAdapt, D30 and D34 have the same trajectory to the centimetre) and reach the goal at 12.2 s. |
| `torque_loss_A_net0_seed9200_ep0.gif` | **Crouched limp → roll-over.** All arms drop from 0.31 to ~0.25 m at onset and walk crouched. Frozen sinks further (0.21 → 0.18 m) and rolls sideways at 14.9 s. The threshold arms stay at 0.26 m and reach the goal at 18.4 s (identical paths). |
| `torque_loss_B_net0_seed9200_ep6.gif` | Frozen sags to 0.18 m at 12 s and is hit by a mover at 15.6 s (relabelled → fall). ThreshAdapt walks at 0.25 m and reaches the goal at 13.2 s. D30 and D34 are hit by movers at 16.0 s / 16.4 s (D34 had sagged below 0.20 m at 14.8 s). |
| `payload_A_net0_seed9200_ep0.gif` | With +9 kg the trunk sinks to 0.21 m at onset in the adaptive arms, then partly recovers (0.25–0.28 m). Frozen walks at 0.26 m but tips over at 14.3 s. The adaptive arms reach the goal at 16.6–26.1 s; D30 takes a longer, right-curving route. |
| `payload_B_net0_seed9207_ep5.gif` | Frozen sags at 10.8 s to 0.17 m and turns on the spot ("right" 67 %) without progress (0.07 m in the last 10 s) until a mover hits it at 24.9 s. All three threshold arms stay upright and reach the goal at 16.6–18.2 s. |
| `terrain_A_net0_seed9200_ep0.gif` | On ice, Frozen slips and falls at 11.0 s while walking normally (0.29 m until the slip). The threshold arms (identical path) reach the goal at 12.1 s. |
| `terrain_B_net2_seed9203_ep15.gif` | Frozen loses height after a slip (0.24 → 0.18 m) and drifts left while low; a mover hits it at 16.1 s. ThreshAdapt and D30 fall at 8.6 s / 10.3 s. D34 walks upright (0.28–0.30 m) and reaches the goal at 11.1 s. |

**How to read the GIFs.**
* They show *how* the walker fails. They do not show *which arm is better*, and the aggregate Δ is ≈ 0.
* In episode 0 (rule A) the threshold arms share one trajectory. That trajectory diverges from Frozen's because of a
  small within-episode threshold drift, amplified by the walker's contact dynamics, and not because of a corrective
  steering decision. Rule A therefore picked episodes where this divergence happened to favour the adaptive arms. It
  is shown as selected by the pre-stated rule, not because it is typical.
* The GIFs were re-encoded after rendering (every 2nd–3rd frame, 0.75–0.85 scale) to stay under 400 KB.

## 7. Reproduce

```bash
cd ~/Bobot_Kanellos/thesis; export OMP_NUM_THREADS=1
.venv/bin/python scripts/e2b_runner.py --exp bitcheck --workers 5                       # ~4 min
.venv/bin/python scripts/e2b_runner.py --exp actuator_asym,torque_loss,payload,terrain --workers 5   # 313 min, resumable
.venv/bin/python scripts/e2b_analysis.py
MUJOCO_GL=egl .venv/bin/python scripts/e2b_gifs.py pick
MUJOCO_GL=egl .venv/bin/python scripts/e2b_gifs.py render
```

## 8. Timeline (EET)

| time | event |
|---|---|
| 19:45 | read prompt §4/7/8, AU, R4, S4b, S5, P4, BL; wrote `scripts/e2b_runner.py` |
| 19:50 | bit-check ALL OK (11 checks) |
| 19:54 | **prereg frozen** (`99eadb02…`); main run launched (3840 tasks, 5 workers) |
| 19:56 | memory watcher fixed (wrong PGID; debug-log 2026-12-04) |
| 01:07 | run done (312.6 min, no errors, RSS ≤ 5.1 GB, available memory ≥ 14 GB) |
| 01:10–01:30 | analysis, 8 GIFs (32/32 replays ≡ log), figures checked |

## 9. Files

* `preregistration.json/.sha256` · `bitcheck/bitcheck_result.json` · `reuse_check.json`
* `runs/<shift>/episodes_<shift>.csv` (28,800 rows each, p2 columns + collapse/still columns) · `runs/<shift>/run_<shift>.json`
* `runs/<shift>/weightlog/` (git-ignored, `.gitignore`)
* `results.md/.json` · `fig_forest_e2b.png`, `fig_outcomes_e2b.png`, `fig_curves_e2b.png`
* `gifs/*.gif`, `*_strip.png`, `*_trace.json`, `picks.json`, `replay_check.json`
* `logs/` (bitcheck, main, mem, gifs, launch/watch scripts)
* Code (new, additive): `scripts/e2b_runner.py`, `scripts/e2b_analysis.py`, `scripts/e2b_gifs.py`
