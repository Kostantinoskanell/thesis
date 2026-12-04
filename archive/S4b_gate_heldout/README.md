# S4b — Does the S4′ efference-copy gate generalise to held-out shifts?

**Date:** 2026-11-28 · **Track:** C2 of the weekend run (W1) · **Machine:** PC 2 (Linux, MuJoCo 3.17.0) ·
**Builds on:** `../S4_homeostatic_gate/` (gate design, D30), `../P3_adaptation/` (ThreshAdapt η 2⁻¹⁰),
`../R4_shifts/` (shift severities) · **Status:** done 2026-11-28 04:15 EET. Nothing here is committed (the lead commits).

## TL;DR

* **Question.** Track C designed the S4′ gate after diagnosing steer_bias, so it may be tuned to that
  one shift. We tested it, with its parameters locked (`gate_choice.json`, no retuning), on 5 shifts
  that neither S4′ nor P3 ever used. Primary: actuator_asym, torque_loss, payload. Secondary: terrain,
  lidar_stale. Design: 60 units × 30 episodes × 3 arms per shift = 27,000 episodes, all on PC 2.
  Pre-registration sha256 `edbac133…7a`.
* **Verdict under the pre-registered rule: GENERALISES.** This is a weak pass. The gate does no harm
  on any held-out shift: gated − Frozen is TOST-equivalent within ±5 pts on all 3 primary shifts
  (Holm) and on both secondary shifts. The test had little power to tell the gate apart from
  ThreshAdapt, though: ThreshAdapt differs from Frozen on only **one** of the five shifts.
* **actuator_asym is the only informative shift.** It is a physical left-side weakness that makes the
  robot pull to one side.
  * Ungated ThreshAdapt **hurts**: −4.4 [−6.8, −1.9] pts (Holm p 0.003, all 3 nets negative).
    Static collisions rise from 8.8 % to 12.4 %. This is the steer_bias signature, at about ⅙ of
    its size.
  * Gated: −1.8 [−4.7, +1.0] pts. It is TOST-equivalent to Frozen (Holm p 0.016), but the lower CI
    bound sits close to the −5 margin.
  * Gated − ThreshAdapt: +2.6 [−0.1, +5.2] pts (Holm p 0.068, not significant).
  * The gate removed about 58 % of the harm (R = 0.42 [−0.34, 1.04]), with a very wide CI. By the
    pre-registered definition this counts as "harm blocked". In substance the gate blocks the harm
    only partly, and the evidence for even that is borderline.
* **Gate closure fraction:** actuator_asym 0.21, torque_loss 0.19, payload 0.18, lidar_stale 0.18,
  terrain 0.16. For comparison, in S4′ it was 0.14 with no shift and 0.70 under steer_bias.
  * On actuator_asym the gate fired only a little above its no-shift level. This is the pre-stated
    "intermediate" zone (between 0.17 and 0.30), so the gate neither ignores this shift nor treats it
    like steer_bias.
  * Exploratory: the gated controller does steer right persistently (mean end-of-episode EMA
    s = −0.19; |s_end| > 0.2 in 48 % of episodes, 44 % to the right, vs 12 % with no shift in S4′), but less strongly than under
    steer_bias (−0.68).
  * The gate's leak still halves the threshold drift (mean |Δθ| 0.012 vs 0.024 for ThreshAdapt).
* **torque_loss, payload, terrain, lidar_stale:** ThreshAdapt ≈ Frozen ≈ gated (every |Δ| ≤ 1.5 pts).
  As pre-stated, the body shifts fail mainly by **falls** (19–35 % of episodes), and a navigator-level
  threshold rule has no lever on falls.

## 0. Progress log (EET)

| time | event |
|---|---|
| 03:46 | started; read S4′ README (all), P3 README, `p2_shifts.py`, `s4_runner.py`, `s4_analysis.py`, `p3_runner.py`, R4 severities. Checked: none of the 5 shifts appear in S4′ or P3 (so no prior on TA's sign there). |
| **03:48** | **Pre-registration frozen** — `preregistration.json`, sha256 `edbac1339181e818c0e10f5fd2d1ddc6e97e6c558bbecbea5dda2989b9d24d7a` (`preregistration.sha256`), before any S4b episode. (A first hash `14828300…` was computed one minute earlier; the only edit before re-hashing corrected the timestamp in the `status` string from 03:50 to 03:48. No episode had been run.) |
| 03:48 | new additive scripts: `scripts/s4b_runner.py` (verifies the prereg hash, the `gate_choice.json` hash `8974246d…` and that the gate params equal it), `scripts/s4b_analysis.py`, `scripts/s4b_figures.py`. No shared module changed. |
| 03:49 | **Bit-check (PC 2):** `s4b_runner.py --exp bitcheck` re-ran S4′ gated unit steer_bias net 0 seed 8000: **30/30 episodes identical** to `../S4_homeostatic_gate/runs/ev_steer_bias/`, and the gate weight log is identical in every column (`bitcheck/bitcheck_result.txt`). |
| 03:49 | main run launched: 900 tasks (5 shifts × 60 units × 3 arms × 30 eps), 8 workers, log `logs/main.log`. |
| 04:10 | main run done (20.9 min, no errors). `s4b_analysis.py` → `results.md/json`, figures. GIF selected by the pre-registered rule, replays match CSV, frames checked. |

## 1. Design (pre-registered; `preregistration.json`)

| item | setting |
|---|---|
| arms | `Frozen SNNv2`; `ThreshAdapt SNNv2` (η 2⁻¹⁰, P3); `ThreshAdapt gated SNNv2` with `gate_choice.json` params verbatim (β 2⁻⁶, lo 0.2, hi 0.4, rev 2⁻⁵, gain 1) |
| shifts (R4_CHOSEN, onset 3 s, default params) | **primary:** actuator_asym ×0.6 (left legs FL+RL), torque_loss ×0.57, payload +9 kg; **secondary:** terrain μ 0.2 (ice), lidar_stale 30 steps (1.2 s) |
| units | 3 nets × seeds **9200–9219** = 60 per shift (same units for all shifts), 30 episodes, thresholds/gate carried across episodes |
| env seeds | seed·100 + ep = 920000–921929; disjoint from S4′/P3 eval 8000–8039 (800000–803929), E1 31000+ (3.1 M+), screening 50000–50019 / 60000–60029 (and 5 M+ / 6 M+), T2 30000–30149, P1/D-A 7000–7119 |
| statistics | per-unit success; paired Δ, bootstrap 95 % CI (10k); paired t; TOST ±5; Holm over the 3 primary shifts per test type |
| Q0 | TA − F two-sided (Holm) → helps / hurts / null |
| Q1 | gated − F: NON-HARM iff TOST Holm p < 0.05 or significant gain; HARM iff significant loss and not TOST-equivalent; else INCONCLUSIVE |
| Q2 | where TA ≠ F: gated − TA (Holm); TA helps → "gain kept" iff R = (G−F)/(TA−F) ≥ 0.5; TA hurts → "harm blocked" iff Q1 NON-HARM |
| verdict | GENERALISES = NON-HARM on all primary and R ≥ 0.5 wherever TA helps; FAILS = HARM on any primary or R < 0 where TA helps; else PARTIAL |
| pre-stated expectation | body shifts fail by falls → expect TA ≈ F ≈ gated there; non-harm on them is a weak test; lidar_stale is the shift most likely to show a TA effect |

## 2. Results (`results.md`, `results.json`; 60 complete units per shift)

| shift | Frozen | TA | gated | Δ TA − F [95 % CI] (Holm p) | **Δ gated − F** [95 % CI] | TOST ±5 p (Holm) | Q1 | Δ gated − TA (Holm p) | R [95 % CI] | gate closed / m̄ | per-net signs G−F / TA−F |
|---|---|---|---|---|---|---|---|---|---|---|---|
| actuator_asym | 48.6 % | 44.2 % | 46.8 % | **−4.4 [−6.8, −1.9]** (0.003) → TA hurts | **−1.8 [−4.7, +1.0]** | 0.016 | NON-HARM | +2.6 [−0.1, +5.2] (0.068) | 0.42 [−0.34, 1.04] → harm blocked (by rule) | 0.21 / 0.77 | − − − / − − − |
| torque_loss | 43.3 % | 42.7 % | 43.7 % | −0.6 [−3.8, +2.6] (0.71) null | **+0.4 [−2.2, +3.1]** | 0.002 | NON-HARM | +1.0 [−1.8, +3.7] | — | 0.19 / 0.81 | + + − / 0 − − |
| payload | 44.6 % | 46.1 % | 44.8 % | +1.5 [−1.6, +4.5] (0.70) null | **+0.2 [−2.7, +3.0]** | 0.002 | NON-HARM | −1.3 [−4.3, +1.8] | — | 0.18 / 0.81 | + − − / + + 0 |
| terrain (sec.) | 50.1 % | 51.4 % | 50.3 % | +1.3 [−1.2, +3.8] (0.59) null | +0.2 [−2.6, +2.9] | 6e-4 | NON-HARM | −1.2 [−3.3, +0.9] | — | 0.16 / 0.83 | + + − / + + − |
| lidar_stale (sec.) | 60.9 % | 61.1 % | 60.2 % | +0.2 [−1.7, +2.1] (0.86) null | −0.7 [−2.5, +1.1] | 2e-5 | NON-HARM | −0.9 [−2.8, +1.0] | — | 0.18 / 0.81 | + + − / + − − |

The secondary shifts are Holm-adjusted within their own pair. Per-net values are in `results.md`;
for actuator_asym they are G−F −2.2 / −1.2 / −2.2 and TA−F −3.2 / −4.0 / −6.0.

**Verdict: GENERALISES (pre-registered rule).** Qualifications, all of which follow from the numbers above:
1. Only actuator_asym had a ThreshAdapt effect to block. On the other four shifts the "non-harm" pass
   is uninformative about the gate, because ThreshAdapt itself was harmless there.
2. On actuator_asym the gated arm sits between ThreshAdapt and Frozen. Its point estimate (−1.8) is
   still negative, and gated − TA is not significant. Read the result as "the harm is reduced to
   within the ±5 margin", not "removed". The CI is wide, from −4.7 to +1.0 pts.
3. Is the gate merely a steer_bias detector? Partly.
   * It fires on actuator_asym more than on the other held-out shifts (0.21 vs 0.16–0.19), and more
     in failed than in successful episodes (0.28 vs 0.14).
   * But it fires far less than under steer_bias (0.70), because the compensating steering is weaker
     (exploratory: |s_end| > 0.2 in 48 % of actuator_asym episodes vs 94 % under steer_bias).
   * Its lo/hi thresholds (0.2/0.4) were screened on steer_bias. On a milder one-sided pull it is
     only partly closed, which plausibly explains why the harm is only partly blocked. This is an
     exploratory interpretation, not tested here.

**Failure composition** (% of episodes: static / dynamic collision / timeout / fell):

| shift | Frozen | ThreshAdapt | gated |
|---|---|---|---|
| actuator_asym | 8.8 / 22.9 / 0.7 / 19.0 | **12.4** / 20.9 / 0.7 / 21.9 | 9.6 / 22.1 / 1.0 / 20.6 |
| torque_loss | 1.6 / 22.7 / 0.7 / 31.8 | 2.5 / 22.4 / 0.9 / 31.6 | 2.3 / 22.4 / 1.3 / 30.3 |
| payload | 3.9 / 17.3 / 0.0 / 34.2 | 3.6 / 17.6 / 0.0 / 32.9 | 3.1 / 17.7 / 0.1 / 34.5 |
| terrain | 3.9 / 17.3 / 0.1 / 28.8 | 3.7 / 16.1 / 0.2 / 28.7 | 3.5 / 17.3 / 0.1 / 28.9 |
| lidar_stale | 19.1 / 19.5 / 0.0 / 0.5 | 17.6 / 20.6 / 0.0 / 0.8 | 18.9 / 20.3 / 0.0 / 0.6 |

Under actuator_asym, ThreshAdapt's extra failures are **static collisions** (+3.6 pts). This is the
same signature as steer_bias in S4′ (26 → 50 %), at a much smaller scale. The gate brings static
collisions back to 9.6 %. Falls dominate the body shifts and no arm changes them.

**Threshold drift** (mean |Δθ| layer 0 at episode end, TA → gated): actuator_asym 0.024 → 0.012,
torque_loss 0.022 → 0.015, payload 0.019 → 0.013, terrain 0.018 → 0.014, lidar_stale 0.018 → 0.013.

![forest](fig_forest_heldout.png)

`fig_curves_heldout.png`: success per episode (5-episode rolling mean). All curves are flat. No arm
shows learning across episodes on these shifts.

| actuator_asym replay (net 0, unit seed 9200, episode 1) |
|---|
| ![gif](gif_actuator_asym_net0_seed9200_ep1.gif) |

*GIF selection rule (pre-registered).* The rule takes the first actuator_asym unit, in (seed, net)
order, whose TA and gated success rates differ. That is net 0, seed 9200 (Frozen 50 %, TA 53 %,
gated 50 %). It then shows that unit's first episode in which the three arms' outcomes differ, which
is episode 1.
* Frozen hits a static obstacle at 4.9 s, shortly after the 3 s onset.
* Both adaptive arms reach the goal at 12.2 s along the same path.
* All three replays reproduce their CSV rows (`logs/gif_actuator_asym.log`). Frames were checked by
  eye (onset trail, collision frame, goal frames). 253 KB.
* **Not representative of the aggregate.** In this unit TA beats Frozen, while over all 60 units TA
  loses 4.4 pts. In episode 1 the thresholds start at 0, so this episode shows within-episode effects
  only. The rule was fixed before any results were seen, so it is shown as selected.

## 3. Caveats

* **Weak test.** Four of five held-out shifts produced no ThreshAdapt effect. The gate can only be
  judged where ungated homeostasis does something, so the generalisation evidence rests on one shift
  (actuator_asym), and there the harm was small (−4.4) and blocked only in part.
* **Margin.** actuator_asym TOST passes (Holm p 0.016), but the CI lower bound of −4.7 is close to the
  −5 margin. With a ±3 margin it would not pass. That alternative is exploratory and was not
  pre-registered.
* **Retention for a harmful TA effect.** R = 0.42 means the gated arm keeps 42 % of TA's loss. The CI
  [−0.34, 1.04] is compatible with anything from removing all of the harm (and more) to keeping all
  of it.
* **Fall-dominated shifts.** torque_loss, payload and terrain degrade the walker. The navigator
  cannot prevent falls, so these shifts test non-harm and not adaptation.
* **Single platform.** PC 2 only. Single units are platform-sensitive (see S4′ §6.2), so this
  evidence comes from aggregates, not from individual units.
* The closure-fraction thresholds 0.17 / 0.30 in the descriptive sub-question were stated in advance.
  The breakdowns by outcome and of s_end are exploratory.
* `run_<exp>.json` lists two launches. The first is the `--dry` listing at 03:48, which ran no
  episodes.

## 4. Commands

```bash
cd ~/Bobot_Kanellos/thesis; export OMP_NUM_THREADS=1
.venv/bin/python scripts/s4b_runner.py --exp bitcheck --workers 1        # then the compare snippet -> bitcheck/bitcheck_result.txt
.venv/bin/python scripts/s4b_runner.py --exp actuator_asym,torque_loss,payload,terrain,lidar_stale --workers 8
.venv/bin/python scripts/s4b_analysis.py
.venv/bin/python scripts/s4b_figures.py pick actuator_asym
.venv/bin/python scripts/s4b_figures.py replay actuator_asym 0 9200 0
```
All runs are resumable (re-issue the same command). 20.9 min on 8 workers.

## 5. Files

| file | content |
|---|---|
| `preregistration.json` / `.sha256` | design, questions, verdict rule, GIF rule (frozen 03:48) |
| `bitcheck/` | S4′ unit re-run with the S4b runner (30/30 identical; weight log identical) |
| `runs/<shift>/episodes_<shift>.csv`, `run_<shift>.json`, `weightlog/` | episodes (p2_runner columns), launch metadata (MuJoCo 3.17.0, prereg hash), per-episode Δθ / gate duty |
| `results.md`, `results.json` | statistics, Q0–Q2, verdict |
| `fig_forest_heldout.png`, `fig_curves_heldout.png` | forest plot (Δ vs Frozen, ±5 band, closure fraction); success per episode |
| `gif_actuator_asym_net0_seed9200_ep1.gif` | replay (253 KB) |
| `logs/` | `bitcheck.log`, `main.log`, `gif_actuator_asym.log` |
| code (new, additive) | `scripts/s4b_runner.py`, `scripts/s4b_analysis.py`, `scripts/s4b_figures.py` (import `p2_runner`, `p3_runner.spec_of`, `s4_analysis`, `s4_figures`; nothing shared modified) |

## 6. Proposed amendment to D30 (for the lead; `sota_decisions.md` not edited here)

Add to D30:

* **Held-out test (S4b, 2026-11-28, pre-registered sha `edbac133…`, PC 2, 5 shifts × 60 units × 30
  eps, gate parameters locked).**
  * Gated − Frozen is TOST-equivalent (±5) on actuator_asym (−1.8 [−4.7, +1.0]), torque_loss (+0.4),
    payload (+0.2), terrain (+0.2) and lidar_stale (−0.7). By the pre-registered rule the gate
    **generalises** in the sense of **non-harm**.
  * Ungated ThreshAdapt hurts only on actuator_asym (−4.4 [−6.8, −1.9], extra static collisions,
    like steer_bias). There the gate removes about 58 % of the loss (gated − TA +2.6 [−0.1, +5.2],
    n.s.), with closure 0.21 (vs 0.70 under steer_bias).
* **Revised caveat (2).** The gate is not specific to steer_bias. It also fires, more weakly, on a
  physical one-sided body asymmetry, and it reduces the matching harm. Its lo/hi thresholds were
  screened on steer_bias, so on milder one-sided pulls it closes only partly and blocks the harm
  only partly. No held-out shift has yet shown a ThreshAdapt *gain*, so whether the gate keeps gains
  on unseen shifts is still untested (the evidence is E1 and latency only).
* **Status.** Keep as PROPOSED. If safety under milder asymmetries matters, the open option is a
  lower lo (e.g. 0.1). It would have to be screened on non-evaluation units and then tested on a new
  held-out shift (for example actuator_asym at another severity, or a right-side asymmetry), because
  the current actuator_asym units are now spent.
