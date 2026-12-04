# E7b — Can a meta-learned rule produce a *reward-dependent* gain on the held-out family?

**Date:** 2026-12-04 (W2) · **Follow-up to:** `../README.md` (E7, D39) · **Machine:** PC 2, MuJoCo 3.17.0, ≤ 4 workers ·
**Stop rule:** `pilot_rule.json`, sha256 `9f0017aa…`, hash-locked before any ES generation ·
**Pre-registration:** `preregistration.json`, sha256 `1104245d0dc6a88cba825bf02f505678d01567f45c6659aa97b3616db6d6c244`,
written before any E7b held-out episode · **Status:** done.
* Held-out episodes: 7,200 new, plus 60 for the bit-identity check of the reused arms.
* Meta-ES: about 26 k episodes on training families only.
* Nothing committed.

![es](figures/fig_e7b_meta_es.png)
![outcomes](figures/fig_e7b_outcomes.png)

| the rule's path diverges (net 2, seed 8016, ep 0; picked after seeing rows) | every arm fails (net 0, seed 8001, ep 1) |
|---|---|
| ![d](gifs/gif_e7b_net2_seed8016_ep0_rule_diverges.gif) | ![f](gifs/gif_e7b_net0_seed8001_ep1_all_fail.gif) |

## TL;DR

**No.** When the ES fitness rewards only the part of the rule's effect that needs correctly timed reward, the ES finds no
such part. It turns the rule down instead.

* **Held-out steer_bias** (120 units × 30 episodes):
  * rule − shuffled-reward rule: **+0.1 [−1.0, +1.2]** pts. Holm p 0.88; **equivalent within ±5** (TOST Holm p 1e-14);
    MDE80 1.6 pts.
  * rule − Frozen SNN v2: **−8.6 [−10.2, −7.1]** (Holm p 1e-19).
  * rule − DR3: **−2.7 [−4.0, −1.4]** (Holm p 1e-4).
  * % of the offline ceiling recovered: **−37 % [−45, −29]**.
  * By the R4 "adapts" rule: does not adapt. No reward-dependent gain.
* **Already null on the training families** (screening validation, 24 fresh lifetimes × 10 episodes): rule − shuffled
  −0.02 ± 0.10 return, +0.8 ± 2.3 pts success.
* **What the ES did.** Population fitness rose from −2.4 to −0.5, but only by making candidates *less harmful*: drift
  peaked at 0.52 (gen 8) and fell to 0.016 (gen 49). The reward-dependent term of the mean θ stayed at ≈ 0 throughout
  (middle panel).
* **Second ES run on plain SNN v2:** stopped after the 15-generation pilot by the locked rule (no signal: S1 p 0.98,
  S2 p 0.14). Not evaluated on the held-out family.
* **The DR3 run passed the pilot by S2 only** (population-fitness slope p 0.005), while S1 (mean-θ fitness) was strongly
  negative (−1.04). The continuation confirmed that the slope only meant "less harm".
* **Relation to E7.** The E7b rule is worse than E7's θ (−6.1, exploratory). E7's +3.4 over DR3 came from a weak,
  reward-free perturbation that happened to help here. Removing the incentive for reward-free perturbation removes the
  gain, and no reward-dependent mechanism takes its place.
* **Outcome split.** Every difference is static collisions: rule vs Frozen +7.4 static collisions, moving +0.9,
  timeouts +0.3. Timeouts ≤ 0.6 % and deadlocks ≈ 0 in every arm.

## 1. Design

| item | setting |
|---|---|
| fitness | F = R(θ) − max(R_shuf(θ), R_frozen) per lifetime (return, last half ×2), on identical env seeds. R_shuf: the same θ with the modulator's reward replaced by a random draw from the last 512 rewards (own RNG). The max(): making the shuffled version destructive is worth nothing unless the true-reward rule also beats frozen; a reward-free perturbation cancels in R − R_shuf. Chosen over plain R − R_shuf in advance (`pilot_rule.json` "why_max"). |
| ES | the E7 loop: pop 16, 3 common lifetimes/gen, K = 5, σ 0.15, Adam lr 0.05, seed 0, initial θ = M10 default. Families cmd_latency / lidar_yaw / training traps only. |
| env seeds | ES: 22,000,000+ (dr3), 23,000,000+ (snnv2). Validation: 24,000,000+. All fresh. |
| runs | `dr3` (DR3 nets, assets/snn_v2_dr3) and `snnv2` (assets/snn_v2). Pilot: 15 generations each, 2 workers each. |
| stop rule | signal iff (S1) mean of the mean-θ fitness over gens 5–14 > 0 with one-sided p < 0.10, or (S2) slope of the population-mean fitness over gens 0–14 > 0 with p < 0.10. A run with signal continues to 50 generations, then validation, pre-registration and held-out evaluation. |
| θ | ES mean after gen 49 of run dr3 → `theta_final_dr3.json`. |
| held-out units | E7's: 3 nets × seeds 8000–8039, steer_bias 0.7 rad/s, onset 3 s, 30 episodes, state carried. |
| new arms | R = rule on DR3; RS = the same θ with shuffled reward. |
| reused arms | Frozen, DR3, ceiling and the E7 rule, from `../eval/episodes_steer_bias.csv`. A re-run of unit (2, 8017) for Frozen and DR3 is 60/60 bit-identical (`eval/bitcheck/`). |
| primary tests | Holm over R − RS, R − Frozen, R − DR3. Reward-dependent gain iff R − RS > 0 (Holm p < 0.05). R4 "adapts" iff R − Frozen > 0 (Holm) and R − DR3 ≥ 0. TOST ±5. |

## 2. Pilot (`analysis/pilot_check.json`)

| run | S1: mean F(mean θ), gens 5–14 (p) | S2: slope of F(pop) (p) | signal | mean θ: R − R_shuf | mean θ: R − R_frozen |
|---|---|---|---|---|---|
| dr3 | −1.04 (0.996) | +0.081 / gen (0.005) | yes (S2) | +0.13 | −0.91 |
| snnv2 | −0.46 (0.98) | +0.046 / gen (0.14) | **no → stopped** | +0.27 | −0.10 |

dr3 continuation, means per 10 generations:

| gens | F pop | F(mean θ) | mean θ: R − R_shuf | mean θ: R − R_frozen | drift | success Δ vs frozen (pts) |
|---|---|---|---|---|---|---|
| 0–9 | −2.37 | −0.84 | +0.22 | −0.72 | 0.31 | −12.0 |
| 10–19 | −1.64 | −0.78 | +0.13 | −0.29 | 0.28 | −2.7 |
| 20–29 | −1.51 | −0.62 | −0.07 | −0.21 | 0.09 | +1.3 |
| 30–39 | −0.77 | −0.55 | −0.16 | −0.14 | 0.04 | −4.0 |
| 40–49 | −0.49 | −0.29 | +0.06 | −0.02 | 0.02 | +6.0 |

Final θ:
* input layer: log10 η −4.41, log10 κ −2.80
* readout: log10 η −3.75, log10 κ −2.61
* modulator: g_r +0.71 / +0.01, g_d +0.96 / +1.31

The rule is again weak (drift ≈ 1.6 %), like E7's.

## 3. Held-out results (`analysis/results.md`)

| arm | success [95% CI] | timeout | static coll. | moving coll. | fall | episode-1 success |
|---|---|---|---|---|---|---|
| Frozen SNN v2 (reused) | 46.4 [44.6, 48.2] | 0.1 | 26.9 | 25.6 | 1.0 | 46.7 |
| DR3-frozen (reused) | 40.5 [38.6, 42.3] | 0.5 | 32.2 | 26.0 | 0.8 | 35.0 |
| E7 rule on DR3 (reused) | 43.9 [42.1, 45.6] | 0.8 | 28.5 | 25.9 | 0.9 | 45.0 |
| **E7b rule on DR3** | **37.8** [36.0, 39.5] | 0.5 | 34.3 | 26.5 | 0.9 | 36.7 |
| E7b rule, shuffled reward | 37.7 [36.0, 39.5] | 0.6 | 35.5 | 25.2 | 1.1 | 38.3 |
| offline ceiling (reused) | 69.9 [68.3, 71.4] | 0.1 | 5.5 | 23.7 | 0.9 | 71.7 |

| contrast | Δ [boot CI] | Holm p | TOST p (Holm) | MDE80 | Δ static | Δ moving | Δ timeout |
|---|---|---|---|---|---|---|---|
| **R − RS** | **+0.1 [−1.0, +1.2]** | 0.88 | 1e-14 (≡) | 1.6 | −1.2 | +1.3 | −0.1 |
| R − Frozen | −8.6 [−10.2, −7.1] | 1e-19 | 1 | 2.2 | +7.4 | +0.9 | +0.3 |
| R − DR3 | −2.7 [−4.0, −1.4] | 1e-4 | 6e-4 (≡) | 1.8 | +2.1 | +0.5 | 0.0 |
| RS − DR3 (expl.) | −2.8 [−4.0, −1.6] | — | — | 1.8 | +3.3 | −0.8 | +0.1 |
| R − E7 rule (expl.) | −6.1 [−7.4, −4.8] | — | — | 2.0 | +5.8 | +0.6 | −0.3 |

Per net (R): 37.7 / 30.9 / 44.8; DR3: 40.3 / 33.4 / 47.7. R is below DR3 on 3/3 nets.

## 4. GIFs (replays match their logged rows, `gifs/replay_check.json`; strips viewed)

* **`gif_e7b_net2_seed8016_ep0_rule_diverges`** (picked after seeing rows).
  * The bias starts at 3 s. All four arms first follow the same path.
  * The shuffled-reward rule and DR3 hit the static obstacle just left of the start at 5.7–5.9 s; Frozen hits it at 7.2 s.
  * The E7b rule, whose weights have moved only 0.4 %, swings slightly wider at about 6 s, passes below the obstacle and
    reaches the goal at 11.4 s.
  * As in E7, a tiny weight difference flips a borderline turn. Over all units this does not favour the true-reward rule
    (R − RS = +0.1).
* **`gif_e7b_net0_seed8001_ep1_all_fail`** (typical).
  * All four arms drift down-right under the bias along almost the same path.
  * They clip the same obstacle cluster at 18–20 s.
  * The rule and its shuffled twin are visually indistinguishable throughout.

## 5. Caveats

1. ES budget: one run of 50 generations × pop 16 × 3 lifetimes. The dr3 run alone was 2.8 h at 2–4 workers; the snnv2
   pilot took 1.3 h. A much larger ES, or a different rule family (e.g. a node-perturbation rule or a learned critic as
   the third factor), might still find reward dependence. The result is about this 21-parameter ABCD family at this budget.
2. The SNN v2 run had only the 15-generation pilot.
3. Fitness uses lifetime return, which is noisy with 3 lifetimes per generation. Since R − R_shuf ≈ 0 already on
   the training families (validation), the held-out null is not a transfer failure. No reward-dependent rule was found at all.
4. Reused arms come from E7 rows; the bit-identity of the runner was re-checked on one unit.

## 6. Reproduce

```
.venv/bin/python -u scripts/e7b_meta_es.py --run dr3 --gens 15 --workers 2 &   # pilot (both runs)
.venv/bin/python -u scripts/e7b_meta_es.py --run snnv2 --gens 15 --workers 2
.venv/bin/python scripts/e7b_pilot_check.py                                   # locked stop rule
.venv/bin/python -u scripts/e7b_meta_es.py --run dr3 --gens 50 --workers 4    # continuation (resumes)
.venv/bin/python -u scripts/e7b_meta_es.py --run dr3 --validate --workers 4
# theta_final_dr3.json from es/dr3/state.json (gen 49); preregistration.json written here
.venv/bin/python -u scripts/e7_runner.py --arms-json archive/E7_heldout_family/e7b/eval_arms.json --exp steer_bias \
    --out archive/E7_heldout_family/e7b/eval --workers 4
.venv/bin/python scripts/e7b_analysis.py && .venv/bin/python scripts/e7b_figures.py
MUJOCO_GL=egl .venv/bin/python scripts/e7b_gifs.py 2 8016 0 gif_e7b_net2_seed8016_ep0_rule_diverges
```

## 7. Files

* `pilot_rule.json` (+ `.sha256`), `preregistration.json` (+ `.sha256`), `theta_final_dr3.json`, `eval_arms.json`,
  `ref_arms.json`
* `es/{dr3,snnv2}/`: `config.json`, `log.jsonl`, `state.json`; dr3 also `validation{,_summary}.json`
* `eval/episodes_steer_bias.csv` (7,200 rows), `eval/bitcheck/`
* `analysis/pilot_check.json`, `analysis/results.{md,json}`
* `figures/fig_e7b_{meta_es,outcomes}.png`
* `gifs/*.gif`, `*_strip.png`, `replay_check.json`
* `logs/`
* Code (new, additive): `scripts/e7b_{meta_es,pilot_check,analysis,figures,gifs}.py`
