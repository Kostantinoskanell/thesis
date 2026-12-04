# E7 — Held-out shift family (H1): meta-learned three-factor rule vs DR-frozen on an unseen family

**Date:** 2026-12-03 (W2) · **Track:** E7 · **Machine:** PC 2 (Linux, Python 3.11, MuJoCo 3.17.0, RTX 5060 Ti) ·
**Pre-registration:** `preregistration.json`, sha256 `9e73b3b47aa099c5ebed5746df37660445d99c22165bb7beca19b4e48f185288`
(written before any held-out-family episode; `sha256sum -c preregistration.sha256` → OK) · **Status:** done, 32,400 held-out
evaluation episodes (25,200 pre-registered + 3,600 conditional mechanism control + 3,600 exploratory = 32,400) + 5,400 exploratory sanity episodes + 7,200 BL reference rows
(BL track, same units) · nothing committed.

![outcomes](figures/fig_e7_outcomes.png)

| M10 rule wins (net 0, seed 8013, ep 0; picked after seeing rows) | typical failure, every arm except the ceiling (net 0, seed 8000, ep 0) |
|---|---|
| ![w](gifs/gif_steer_net0_seed8013_ep0_rule_wins.gif) | ![f](gifs/gif_steer_net0_seed8000_ep0_all_fail.gif) |

## TL;DR

1. **Pre-registered H1 criterion met, narrowly. The mechanism is not what H1 means.** On the held-out family (steer_bias 0.7 rad/s),
   the meta-learned ABCD rule on the 3-family DR-frozen nets beats those same nets frozen:
   **+3.4 pts [+2.1, +4.8]**, Holm p = 6e-6. It is positive on 3/3 nets (+2.5 / +5.0 / +2.8). The effect is also
   **equivalent to zero within ±5 pts** (TOST Holm p = 0.049), so it is small.
2. **The gain is not reward-modulated learning.** The pre-registered conditional control (reward entering the
   modulator shuffled in time) keeps the whole gain: shufmod − rule = −0.2 [−1.3, +0.9], TOST-equivalent.
   * The gain is already present in episode 1 (45.0 vs 35.0 %), and there is no cross-episode learning
     (DiD last-10 − first-10, rule vs DR3: −1.6 [−5.0, +1.8]).
   * The meta-ES drove the rule towards a *weak* one: η fell by 10^1.6 (input layer) and 10^0.7 (readout), and the
     anchor κ rose. The weights drift only ≈ 1 % from W0 (‖W − W0‖/‖W0‖ = 0.011 at the end of a unit).
   * Reading: a small, reward-independent, Hebbian-driven weight perturbation helps borderline decisions. It is
     not credit assignment.
3. **The control is weakened, and that makes the "win" relative.** Holding steer_bias out of DR training makes the
   DR net *worse* than plain SNN v2 on steer_bias: DR3 − Frozen = **−5.9 [−7.5, −4.4]**, all of it static
   collisions. The rule recovers ~60 % of that loss but stays **below Frozen SNN v2: −2.5 [−4.1, −0.9]** (Holm
   p 0.003).
   * % of the offline-retrain ceiling (+23.5 pts gap): rule **−11 % [−18, −4]**; DR3 −25 %; ThreshAdapt −107 %;
     D30 gated +4 % [−1, 8]; P4's DR4 (which saw steer_bias) +2 %.
   * Against DR3's own gap: rule 12 % [7, 16].
   * So by the R4 "adapts" criterion (Δ vs Frozen > 0 **and** Δ vs DR ≥ 0) the rule does **not** adapt.
4. **Exploratory.** The same θ applied to plain SNN v2 nets gives **+3.6 [+2.3, +5.0]** vs Frozen (50.0 %), again
   through fewer static collisions. This is the only arm above Frozen besides the ceiling. It is not pre-registered,
   so it must be replicated before it is claimed. Given point 2, it is probably the same reward-free perturbation effect.
5. **Deadlock artefact absent, as predicted.** Under steer_bias, timeouts are ≤ 2 % in every arm and deadlock
   timeouts are ≈ 0. Every difference is static-collision ↔ success.
   * BL escape reflex ≡ Frozen (−0.1, TOST p 1e-100; it never triggers).
   * BL ε-noise harms (−11.4).
   * So no arm's effect here is "breaking standstill".
6. **ES validation (screening, descriptive).** On fresh training-family lifetimes the final θ gains +7.5 ± 3.6 pts
   success over η = 0 (latency +6.3, yaw −1.7, trap +14.0; fitness +0.22 ± 0.11 SE, 24 paired lifetimes × 10 eps).
   So meta-training found something weakly useful in-distribution. Much of it is on traps, where any perturbation breaks
   deadlocks (AU caveat).

**Verdict vs R4 (E7 / H1):** the pre-registered statistical criterion (rule > DR-frozen, Holm p < 0.05) is **met**.
H1's substantive claim is **not supported**: the effect is
* reward-independent (shuffle control),
* immediate rather than learned,
* TOST-equivalent to zero at ±5,
* only measured against a control that holding out the family made worse than the baseline,
* below Frozen SNN v2, at a negative % of the ceiling.

Recommended wording for the thesis: *"meta-learned on-line plasticity did not recover any of the offline-retrain
ceiling on a held-out family; a small reward-independent perturbation effect was found"*.

## 1. Question and design (choices decided autonomously 2026-12-03, revisit)

R4 E7 / H1 (`../R4_experiment_design/README.md` §2, §5): students trained on 3 of 4 families, tested on the 4th.
Criterion: meta-learned rule > DR-frozen on the held-out family (Holm p < 0.05), with the % of the offline-retrain
ceiling reported.

| choice | decision | why |
|---|---|---|
| the 4 families | P4's DR shift families: **steer_bias, cmd_latency, lidar_yaw, training trap layouts** | The original M10/M11 families (dropout / bias / range / drift) are SNN v2's own training fault mix, so holding one out would mean retraining SNN v2 itself. P4's 4 families are the ones SNN v2 never saw. |
| held-out family | **steer_bias 0.7 rad/s, +, onset 3 s** | (1) largest ceiling gap (+23.5); (2) the frozen net spins rather than brakes, so deadlock-breaking cannot pose as adaptation (AU); (3) the hand-designed rule is harmful there (−25), a sharp transfer test; (4) the P3/P4/S4/BL units, ceiling nets and BL arms are all on the same units → pairable. Traps rejected as held-out (out-of-distribution walls, deadlock-dominated). One held-out family done properly instead of a leave-one-out sweep. |
| DR-frozen (3 fam) "DR3" | P4 recipe unchanged with steer_bias removed. Base round 900 = P4 round 400 minus its 78 steer_bias episodes (322 kept, bit-identical). Two own SNN-driven DAgger rounds from the renormalised distribution (clean .1875, faults .1875, latency .25, yaw .25, trap .125). 3 training seeds. | Only the held-out family's data differs from P4's DR4, so DR4 − DR3 measures the value of having seen the family. No steer_bias episode in any E7 round (checked per round). |
| M10 rule base nets | the **DR3 nets** (one shared θ, net drawn per lifetime) | C − B then isolates on-line plasticity: same weights, same data. On SNN v2 it would confound data and plasticity. The SNN v2 version is run as exploratory. |
| M10 port | `src/nmc/controllers/meta_plastic_v2.py`: the M10 ABCD rule (21 params, same θ layout), plastic input layer (105→512) + readout (512→4). Readout "post" = chosen action, as in the SNN v2 R-STDP port. | Frozen path exact; plastic forward checked action-identical to Frozen at η ≈ 0 (`scripts/e7_verify.py`). |
| meta-ES | OpenAI-ES (M10 loop) with pop 24, 3 common lifetimes/gen, K = 5, 80 gens, σ 0.15, Adam lr 0.05. Lifetimes: latency U(10, 30), yaw ±U(10, 36)°, one training trap layout (1000–1153) repeated. Env seeds 20,000,000+ (fresh). Fitness = return, last half ×2. | ≈ 2.9 h at 4 workers. θ = ES mean at gen 79, copied mechanically (`theta_final.json`, sha256 `692acf1f…`). |
| evaluation units | 3 nets × seeds 8000–8039, 30 episodes, plastic state carried (P4 units) | Archived-arm rows reproduce **100 % bit-identically** (Frozen, ThreshAdapt, ceiling, DR4 vs P4; D30 vs S4; `eval/bitcheck_steer_bias.json`). BL rows are on the identical units and BL had finished → included as references. |
| D30 gated | S4 `gate_choice.json` params | **Not a held-out arm here:** the gate was designed from a steer_bias diagnosis on screening units. |

No shared module was edited (new files only: `meta_plastic_v2.py`, `scripts/e7_*.py`; `e7_collect.py` monkey-patches
`p4_collect.DR_P` in-process). So the "re-verify a frozen SNN v2 + P1 unit" rule was not triggered. Frozen SNN v2 still
reproduces bit-identically (3,600/3,600 rows).

## 2. Training results

| net | DR3 offline best-val acc (base → DAgger 2) | on-policy success while collecting (round 1 → 2) | sha256 (final) |
|---|---|---|---|
| seed 0 | 0.764 → 0.734 | 70 → 70 % | `99af5437…` |
| seed 1 | 0.754 → 0.719 | 62 → 67 % | `e8c688b4…` |
| seed 2 | 0.742 → 0.720 | 69 → 57 % | `0de72c14…` |

(DAgger-round val accuracy is on a val split that grows with the DAgger rounds, as in P4; not comparable across rounds.)

Exploratory sanity (no shift and cmd_latency, a training family): DR3 ≡ Frozen ≡ DR4 (§5).

Meta-ES (`figures/fig_e7_meta_es.png`, `es/ho-steer_bias_dr3/log.jsonl`):

![es](figures/fig_e7_meta_es.png)

* The per-generation paired gain is very noisy (3 lifetimes). Its 10-gen means rise from −0.31 / −0.48 (gens 0–19,
  success −9 / −7 pts) to +0.15 / +0.24 (gens 60–79, +3 / +5 pts).
* Meanwhile drift falls from 0.24 to 0.011. **ES "solved" meta-training mainly by turning the rule down.**
* Final θ: L0 a +1.14, b −0.29, c +0.33, d −0.70, log10η −4.62, log10κ −2.20, g0 +0.39, g_r +0.12, g_d +0.96.
  L1 a +1.63, b −0.93, log10η −3.66, log10κ −1.55, g0 +0.10, g_r +0.74. λ_tr ≈ 0.48.
* Both layers keep a positive baseline modulator (g0 > 0). So m stays mostly > 0 regardless of reward timing, which
  matches the shuffle result.

## 3. Held-out results (steer_bias, 120 units × 30 episodes; `analysis/results.md`)

| arm | success [95% CI] | timeout | static coll. | moving coll. | fall |
|---|---|---|---|---|---|
| A Frozen SNN v2 | **46.4** [44.6, 48.2] | 0.1 | 26.9 | 25.6 | 1.0 |
| B DR3-frozen (steer held out) | **40.5** [38.6, 42.3] | 0.5 | 32.2 | 26.0 | 0.8 |
| C M10 rule on DR3 | **43.9** [42.1, 45.6] | 0.8 | 28.5 | 25.9 | 0.9 |
| H C with shuffled modulator (conditional control) | 43.7 [41.9, 45.4] | 0.9 | 28.6 | 26.0 | 0.8 |
| D ThreshAdapt | 21.3 [19.3, 23.2] | 2.0 | 50.2 | 25.0 | 1.5 |
| E D30 gated ThreshAdapt (not held out) | 47.2 [45.4, 49.1] | 0.2 | 26.3 | 25.2 | 1.0 |
| F offline ceiling (P4) | 69.9 [68.2, 71.4] | 0.1 | 5.5 | 23.7 | 0.9 |
| G DR4-frozen (P4, saw steer_bias; expl.) | 46.8 [45.0, 48.4] | 0.2 | 27.6 | 24.6 | 0.9 |
| BL escape reflex (BL track; ref.) | 46.3 [44.5, 48.1] | 0.1 | 26.9 | 25.6 | 1.1 |
| BL ε-noise (BL track; ref.) | 35.0 [33.2, 36.8] | 1.4 | 33.9 | 28.6 | 1.1 |
| M10 rule on SNN v2 (expl.) | 50.0 [48.2, 51.7] | 0.4 | 23.4 | 25.1 | 1.1 |

Deadlock timeouts (≥ 5 s within 0.10 m) are 0.0–0.1 % in every arm.

**Primary family** (paired t on unit success, Holm over 5; TOST ±5 Holm; MDE80 2.0–2.5 pts):

| contrast | Δ success [boot CI] | Holm p | TOST Holm p | Δ timeout | Δ static | Δ moving | Δ fall |
|---|---|---|---|---|---|---|---|
| **C − B (H1)** | **+3.4 [+2.1, +4.8]** | **6e-6** | 0.049 (≡) | +0.3 | −3.7 | −0.1 | +0.1 |
| C − A | −2.5 [−4.1, −0.9] | 0.003 | 0.007 (≡) | +0.7 | +1.6 | +0.3 | −0.1 |
| B − A | −5.9 [−7.5, −4.4] | 5e-11 | 1 | +0.4 | +5.3 | +0.4 | −0.1 |
| D − B | −19.2 [−20.9, −17.5] | 6e-43 | 1 | +1.5 | +18.0 | −1.0 | +0.7 |
| E − B | +6.8 [+5.3, +8.3] | 9e-14 | 1 | −0.3 | −5.9 | −0.8 | +0.2 |

**Mechanism control and exploratory contrasts** (no multiplicity control):
* shufmod − C: −0.2 [−1.3, +0.9] (TOST p 1e-14)
* shufmod − B: +3.2 [+1.9, +4.5]
* C − D: +22.6
* C − E: −3.4 [−4.8, −1.9]
* C − BL escape: −2.4
* C − BL noise: +8.9
* DR4 − DR3: **+6.3 [+4.3, +8.3]** (the value of having seen the family)
* DR4 − A: +0.4 (≡)
* Rule on SNN v2 − A: +3.6 [+2.3, +5.0]

Learning curves (`figures/fig_e7_curves.png`):
* Arms move together over episodes because they share env seeds (paired design).
* Neither the rule nor any other arm shows a cross-episode trend relative to its frozen counterpart.
* Episode 1 already shows C ≈ 45 % vs B 35 %.

![curves](figures/fig_e7_curves.png)

## 4. What the GIFs show (both replays match their logged rows, `gifs/replay_check.json`)

* **`gif_steer_net0_seed8013_ep0_rule_wins`** (picked after seeing rows, a favourable case; exploratory).
  * The bias starts at 3 s. Frozen, DR3, ThreshAdapt and D30 all drive forward and veer right into the same light-blue
    static obstacle at 7.4–9.3 s.
  * The M10 rule diverges at t ≈ 7 s, when its weights have moved only 0.7 %: it turns away (heading up), then takes a long
    arc around the obstacle cluster and reaches the goal at 36 s.
  * The ceiling corrects for the drift early and goes straight, arriving at 20 s.
  * A tiny weight change flipped one borderline decision; there is no visible "compensation" of the bias.
* **`gif_steer_net0_seed8000_ep0_all_fail`** (a typical failure).
  * Every non-ceiling arm drifts right of the direct line under the bias, arcs down and clips the static obstacles at the
    bottom right at 23–27 s. M10 hits at 24.3 s, between Frozen (23.4 s) and the others.
  * The ceiling bends left early, threads between the obstacles, and reaches at 30 s.
  * This is the dominant failure mode (static collisions 26–50 % in every non-ceiling arm).

## 5. Exploratory sanity of the DR3 nets

Exploratory: DR3 with no shift and on cmd_latency (a training family), on P4 units, 5,400 episodes. Paired with the
archived PC-2 rows, which are bit-identical to re-runs (`eval/sanity/`, `analysis/sanity.md`).

| condition | DR3 | Frozen | DR4 | DR3 − Frozen | DR3 − DR4 |
|---|---|---|---|---|---|
| no shift (60 units) | 81.4 | 81.7 | 80.0 | −0.3 [−1.8, +1.1] ≡ | +1.4 [−0.5, +3.2] ≡ |
| cmd_latency 25 (120 units) | 50.8 | 49.8 | 51.2 | +1.1 [−0.4, +2.5] ≡ | −0.4 [−1.7, +1.0] ≡ |

The DR3 nets are not broken: they are equivalent to Frozen and DR4 with no shift and on a training family. Their
−5.9 on steer_bias is therefore **specific negative transfer to the held-out family**. DR data from other families
makes the net worse on steer_bias, unless steer_bias itself is in the data (DR4 ≡ Frozen).

## 6. Caveats

1. **Single held-out family** (steer_bias). No leave-one-out. A rule that helps on latency or traps in-distribution
   (ES validation) may behave differently on other unseen families.
2. **The DR3 control is degraded** below Frozen on the held-out family (−5.9). "Rule > DR-frozen" is therefore a weak bar;
   the rule never reaches Frozen.
3. **ES budget is small** (80 gens × pop 24 × 3 lifetimes × 5 eps ≈ 31 k episodes), with noisy fitness. A larger ES might
   find a rule that really uses reward. The shuffle control applies only to the θ actually found.
4. θ was meta-trained on the DR3 nets and applied to SNN v2 in the exploratory arm. That arm (+3.6) is chosen post hoc
   and must be replicated (e.g. a fresh θ meta-trained on SNN v2, or new units) before it is claimed.
5. D30 gated is not held out on steer_bias (designed from it).
6. The ES's 3 lifetimes/gen with CRN give a noisy gradient. The rule became weaker over training, so "meta-learned rule"
   here is close to "lightly perturbed frozen net".
7. Moving-obstacle collisions (~25 %) are a floor that no arm, including the ceiling, moves (AU problem B).

## 7. Reproduce (repo root, `OMP_NUM_THREADS=1`)

```
.venv/bin/python scripts/e7_collect.py filter --holdout steer_bias              # data/e7/round900.npz
bash scripts/e7_train_chain.sh 0; bash scripts/e7_train_chain.sh 1; bash scripts/e7_train_chain.sh 2   # assets/snn_v2_dr3/
.venv/bin/python scripts/e7_verify.py                                           # plastic path == frozen at eta ~ 0
.venv/bin/python -u scripts/e7_meta_es.py --gens 80 --pop 24 --lifetimes 3 --K 5 --workers 4   # resumable
# theta_final.json = es/ho-steer_bias_dr3/state.json (gen 79); preregistration.json written before the next line
.venv/bin/python -u scripts/e7_runner.py --arms-json archive/E7_heldout_family/eval_arms.json --exp steer_bias --workers 4
.venv/bin/python -u scripts/e7_runner.py --arms-json archive/E7_heldout_family/followup_arms.json --exp steer_bias --workers 4
.venv/bin/python -u scripts/e7_meta_es.py --validate --workers 4                 # screening validation
.venv/bin/python scripts/e7_analysis.py && .venv/bin/python scripts/e7_figures.py
MUJOCO_GL=egl .venv/bin/python scripts/e7_gifs.py 0 8013 0 gif_steer_net0_seed8013_ep0_rule_wins "<arms>"
```

## 8. Files

* `preregistration.json` (+ `.sha256`): design, criteria and file hashes, written before any held-out episode.
* `theta_final.json`
* `eval_arms.json`, `mech_arms.json`, `followup_arms.json`, `sanity_arms.json`, `bitcheck_arms.json`
* `eval/episodes_steer_bias.csv`: all 32,400 E7 held-out rows (BL rows are read from `../BL_deadlock_baselines/eval/steer_bias/`).
* `eval/bitcheck_steer_bias.json`, `eval/bitcheck/`, `eval/sanity/`
* `es/ho-steer_bias_dr3/`: `config.json`, `log.jsonl` (θ per gen), `state.json`, `validation.json`,
  `validation_summary.json`
* `analysis/results.{md,json}`
* `figures/fig_e7_{outcomes,meta_es,curves}.png`
* `gifs/*.gif`, `*_strip.png`, `replay_check.json`
* `logs/`: training chains, collection, ES, evaluation.
* Data: `data/e7/round{900,901,902,911,912,921,922}.npz`. Nets: `assets/snn_v2_dr3/` (not committed).
- E7b follow-up: `e7b/README.md` (2026-12-04): ES with fitness R − max(R_shuf, R_frozen) finds no reward-dependent rule; held-out rule − shuffled +0.1 [−1.0, +1.2] (≡), rule − Frozen −8.6.
