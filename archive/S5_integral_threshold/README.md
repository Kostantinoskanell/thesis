# S5: task-signed integral threshold term (D34(e), IWTA-style) on top of the D30 gate

**Date:** 2026-12-03 · **Track:** S5 (W2) · **Machine:** PC 2 (Linux, MuJoCo 3.17.0, ≤ 6 workers) ·
**Builds on:** `../P3_adaptation/` (ThreshAdapt, η 2⁻¹⁰), `../S4_homeostatic_gate/` (D30 gate), `../S4b_gate_heldout/`,
`../E56_dose_onset/`, `../P4_dr_ceiling/` (ceilings), `../R7_literature_2026-12-03/` (D34 proposal) · **Status:** done. Nothing has been committed.

## TL;DR

* **Pre-registered verdict: PROTECTIVE AND ADAPTIVE. C1–C6 all pass.** This is on fresh evaluation units: 63 000 episodes = 420 units × 5 arms × 30 episodes.
  * **steer_bias: +12.9 [+10.9, +14.9] vs Frozen** (Holm p 2e-22). That is 55 % [46, 63] of the P4 ceiling gap.
  * For comparison: D30-gated −0.0 and ThreshAdapt −26.4.
  * The sign-shuffled control gives −1.4, so Integral − control is +14.2 [+12.2, +16.3] (C6).
  * The gain comes from fewer static collisions: −11.9 pts.
* **But it does not keep the latency gain. The arm is worse than Frozen under cmd_latency:** −3.1 [−4.7, −1.6] (Holm p 3e-4).
  * It still passes C4, because the lower CI bound clears the −5 non-inferiority margin.
  * Against the other arms: −3.9 vs gated and −6.3 vs ThreshAdapt. That is −44 % of the ceiling gap.
  * E1 traps: +15.4 [+6.7, +23.9] vs Frozen, which is 3.2 pts below gated (n.s.). The integral arm has **+9.4 pts more E1 timeouts than gated**.
  * Without the sliding-door layouts, Integral ≈ gated on E1: −0.6 [−6.9, +5.3].
  * lidar_yaw: +2.1 (non-inferior). No shift: +0.6 (TOST-equivalent).
* **Answer to the question:** the integral term turns steer_bias from "≡ Frozen" into a large gain, and the sign carries it. It is not a free lunch: it trades away the latency gain (now a small loss) and part of the trap gain.
  * The adaptation acts **within an episode**: the steer_bias gain is present from episode 1, and the DiD is −1.7, n.s.
  * So it is a fast reflexive trim, not learning across episodes.
* The design is post-hoc-motivated (after E5/E6). Screening and evaluation used fresh seeds. One gain grid was screened, and its choice was hash-locked before evaluation.

## 1. Question

ThreshAdapt pulls firing rates back toward clean statistics. That is wrong under a one-sided pull (steer_bias −25.8 in P3). The D30 gate makes it safe (≡ Frozen), but only protective: E6 kept 15–18 % of the latency gain.

Can a task-signed integral threshold term, driven by the D30 steering-asymmetry signal, be protective **and** adaptive? Concretely: turn steer_bias into a gain while keeping the trap and latency gains.

## 2. Design (additive; `src/nmc/controllers/thresh_integral.py`)

Per decision, after the gated M14 update (D30 parameters from `gate_choice.json`, unchanged):

```
s  = D30 efference EMA (β 2⁻⁶, reset per episode); c = clip((|s| − 0.2)/0.2, 0, 1)
d  = sign(s)·c                                       task-signed gate closure ∈ [−1, 1]
I_l ← clip((1 − λ_I) I_l + η_I · d · k_l, ±I_max)    layers 0, 1; carried across episodes
θ_l = v0 + Δθ_l (gated homeostasis) + I_l
```

* **k_j (steering loading).** k_j = max-abs-normalised mean surrogate gradient ∂(vote_left − vote_right)/∂θ_j of the frozen net. It is estimated per net on no-shift screening units (seeds 4180–4181, ≈ 6 000 decisions per net) and stored in `loadings/*.npz` with sha256 values in `loadings/loadings_summary.json`.
* **Static sign check** (`loadings/signcheck.txt`). Fixed θ = 1 + a·k shifts the policy monotonically left for a > 0 and right for a < 0 on all 3 nets.
* **Hardware cost.** One multiply-accumulate per neuron per decision, plus one stored int8 loading per neuron.
* **Control.** `ThreshIntegral signshuf SNNv2` uses k_j → |k_j|·σ_j, with a fixed random sign σ_j per neuron. Magnitudes, drive and timing are identical, but the task sign is destroyed.
* **Defaults.** η_I = 0 gives exactly the gated arm (checked, §4).
* **Runner.** `scripts/s5_runner.py` uses `p2_runner.run_task` unchanged. It adds an execution-only `gc.collect()` per task.
* **Arms (evaluation):** Frozen, ThreshAdapt (η 2⁻¹⁰), D30-gated, Integral, sign-shuffled control.

## 3. Pre-registration

`preregistration.json` was frozen at 15:25 EET, before any loading, screening or evaluation episode. sha256 is **`d1ca8d9a1d9c88e0466f00ea18e29b4772fab7390b2154d3a3a1657a7fad9a9c`** (`preregistration.sha256`). The runner refuses to run if the hash changes.

* **Seeds.** All new, and disjoint from every range in the repo: screening 4100–4161, loadings 4180–4181, evaluation 4200–4239 and 4300–4319, i.e. env seeds 410000–431929.
  * The repo ranges checked were P1 7000s, P3/S4′ 8000–8039, E1 31000s, 50000–50019, 60000–60029, S4b/L9b 9200–9359, E56 9500–9639, T2 30000–30149, t2_collect 20000+ and s3 200000+.
  * E1 reuses the 20 E1 trap layouts with new unit seeds (start jitter and mover phase change).
  * Trap screening used the 12 P3 screening layouts, which have never been used for evaluation, with new seeds.
* **Screening:**
  * Units: steer_bias and cmd_latency 24 units each, traps 12, no shift 12; 20 episodes.
  * Arms: Frozen, gated, and I_max ∈ {2⁻⁴, 2⁻³, 2⁻², 2⁻¹} with η_I 2⁻⁹ and λ_I 2⁻⁸.
  * Rule: drop a variant if no shift < −5 vs Frozen, trap < −10 vs gated, or latency < −5 vs gated. Then pick the best steer Δ vs Frozen.
* **Evaluation:**
  * Units: steer_bias 0.7 and cmd_latency 25: 120 units each. E1: 60 units. lidar_yaw 30° and no shift: 60 units each. 30 episodes each.
* **Criteria:**
  * C1: steer_bias Δ(Int − F) > 0, Holm across the 4 arms.
  * C2: no-shift TOST ±5.
  * C3–C5: E1, latency and yaw non-inferior at −5 (one-sided t, intersection-union).
  * C6: steer Δ(Int − control) > 0.
  * Secondary: Δ vs gated and vs ThreshAdapt, % of the P4 ceiling gap, DiD/GEE, failure mix, per net, weight logs.

## 4. Bit-identity checks (`bitcheck/bitcheck_result.txt`, all OK)

| check | result |
|---|---|
| Frozen SNNv2 steer_bias net 0 seed 8000 vs `P4_dr_ceiling/ref_pc2` | 30/30 identical |
| ThreshAdapt net 1 seed 8001 vs `P4_dr_ceiling/ref_pc2` | 30/30 |
| D30-gated net 0 seed 8000 vs `S4_homeostatic_gate/runs/ev_steer_bias` | 30/30 |
| Integral with η_I = 0 vs the same gated unit | 30/30; the weight log is identical on all 12 shared columns |
| P1 unit (Frozen SNN + e-prop SNN, net 0 seed 7000, sensor 0.20, 6 eps) vs `W1_weekend_2026-11-28/default_check/cur_p1.csv` | byte-identical |

No shared module was edited. The new controllers are registered when `thresh_integral` is imported.

## 5. Screening (`screening.md`, `integral_choice.json` sha256 `6b3f11d3…c224`)

| variant | steer Δ vs F | lat Δ vs gated | trap Δ vs gated | none Δ vs F | admissible |
|---|---|---|---|---|---|
| I_max 2⁻⁴ | **+7.5** | −3.5 | +10.8 | −1.2 | yes → **chosen** |
| I_max 2⁻³ | +5.2 | −8.3 | +5.4 | −3.3 | no |
| I_max 2⁻² | −7.5 | −3.8 | +1.7 | −2.5 | yes |
| I_max 2⁻¹ | −10.4 | −7.3 | +0.4 | −2.1 | no |

The largest clamps over-steer. The latency cost (−3.5) was already visible on the screening units, and it replicated.

## 6. Results (`results.md` / `results.json`; Δ in pts, 95 % bootstrap CI)

| experiment (units) | Frozen % | ThreshAdapt Δ | D30-gated Δ | **Integral Δ** | sign-shuffled Δ | Int − gated | Int % of P4 gap |
|---|---|---|---|---|---|---|---|
| steer_bias (120) | 48.1 | −26.4 [−28.3, −24.5] | −0.0 [−1.2, +1.1] | **+12.9 [+10.9, +14.9]** | −1.4 [−2.7, −0.1] | +12.9 [+11.1, +14.7] | **+55 % [46, 63]** |
| cmd_latency (120) | 51.7 | +3.1 [+1.8, +4.5] | +0.8 [−0.6, +2.2] | **−3.1 [−4.7, −1.6]** | +1.4 [+0.1, +2.8] | −3.9 [−5.6, −2.3] | −44 % [−64, −22] |
| E1 traps (60) | 27.8 | +21.6 [+13.7, +29.8] | +18.6 [+11.2, +26.1] | +15.4 [+6.7, +23.9] | +20.8 [+13.7, +28.1] | −3.2 [−8.6, +1.8] | +31 % [14, 47] |
| lidar_yaw (60) | 53.6 | +3.6 [+1.6, +5.6] | +1.3 [−0.5, +3.1] | +2.1 [+0.2, +4.1] | +1.3 [−0.4, +3.1] | +0.8 [−1.2, +2.8] | +16 % [1, 31] |
| no shift (60) | 80.5 | +0.9 | +0.6 | +0.6 [−1.2, +2.3] | +1.2 | −0.1 | — |

### Criteria

| criterion | statistic | pass |
|---|---|---|
| C1 steer gain | +12.9, Holm p 1.9e-22 | ✔ |
| C2 no-shift TOST ±5 | p 1.9e-6 | ✔ |
| C3 E1 non-inferiority | p 8e-6 | ✔ |
| C4 latency non-inferiority | p 0.0099 (but Δ < 0 significantly, Holm p 3.5e-4) | ✔ (marginal reading) |
| C5 yaw non-inferiority | p 2e-9 | ✔ |
| C6 sign matters | Int − control +14.2, p 5e-26 | ✔ |

MDEs (80 % power): steer_bias 2.8, latency 2.4, E1 13.7, yaw 3.3, no shift 2.8 pts. None of the arms shows a learning-curve effect (DiD/GEE n.s. everywhere) except ThreshAdapt on E1 (DiD +7.2, GEE p 0.03).

### Outcome split (secondary; lead request after the AU audit; unit-mean Δ %)

| experiment | contrast | success | timeout | static coll. | moving coll. | fall |
|---|---|---|---|---|---|---|
| steer_bias | Int − F | +12.9 | +0.2 | **−11.9 [−13.5, −10.4]** | −0.9 | −0.3 |
| steer_bias | TA − F | −26.4 | +2.2 | **+23.6** | −0.1 | +0.7 |
| cmd_latency | Int − F | −3.1 | **+1.5 [+1.1, +2.0]** | −1.0 | **+2.8 [+1.4, +4.1]** | −0.1 |
| E1 | TA − F | +21.6 | **−21.3** | +0.3 | +0.7 | −1.3 |
| E1 | gated − F | +18.6 | **−16.9** | −1.1 | −0.3 | −0.3 |
| E1 | Int − F | +15.4 | −7.6 [−16.6, +1.4] | −5.9 | −0.7 | −1.2 |
| E1 | Int − gated | −3.2 | **+9.4 [+4.5, +15.1]** | −4.8 | −0.4 | −0.9 |
| lidar_yaw | Int − F | +2.1 | +1.0 | −4.2 | +0.9 | +0.1 |

* **E1.** All threshold arms gain on E1 mainly by turning timeouts into goals. This matches the AU audit's finding that frozen E1 timeouts are mostly standstill deadlocks.
  * The integral arm converts fewer timeouts (+9.4 vs gated). A one-sided trim plausibly holds the robot in a turning deadlock (not checked by replay).
* **E1 sensitivity, excluding the 5 sliding-door layouts** (86, 93, 90, 37, 88; 45 units, Frozen 23.5 %):
  * ThreshAdapt +29.0, gated +24.5, Integral +23.9 [+14.0, +33.5].
  * Int − gated −0.6 [−6.9, +5.3]. The integral's E1 deficit sits mostly in the sliding-door layouts.

### Weight logs (mean over episodes)

* **steer_bias:**
  * Gate closed 73 % (gated 70.5 %). Mean drive d = −0.66, i.e. persistent right.
  * |I| ≈ 0.03 (L0) and 0.02 (L1). 20 % / 15 % of neurons sit at the clamp.
  * The sign-shuffled control has the same drive and magnitude (|I| 0.029) and no gain. **It is the sign, not the threshold perturbation, that helps.**
* **cmd_latency:** the gate is closed 31 %; the drive alternates (mean +0.04) and |I| is 0.007.
* **no shift:** |I| is 0.004.

## 7. Episode replays (GIFs; every replay reproduces its CSV rows, `logs/gif.log`; frames inspected)

Picking rules were fixed before any replay was viewed (`scripts/s5_figures.py`).

* **`gif_steer_bias_net2_seed4204_ep1.gif`**: the representative unit (unit Δ +13.3 ≈ mean +12.9), first episode where Frozen and Integral differ. It happens to be an integral *failure*.
  * Frozen and gated make a long right-curving detour and reach the goal at ≈ 44 s and 50 s.
  * ThreshAdapt drifts into a static obstacle in mid-map at 30 s (the known desensitisation failure).
  * The integral arm takes a markedly straighter path down to the goal. It arrives near the goal ≈ 15 s earlier, but a moving obstacle hits it at 28.6 s.
  * The trim visibly cancels the bias. This loss is a timing/mover event, not a steering failure.
* **`gif_steer_bias_net0_seed4200_ep7.gif`**: failure rule (Frozen reaches, Integral fails), first such episode.
  * At 5.6 s the integral arm already heads more directly toward the goal than the others.
  * It enters the central obstacle cluster on a straighter line and hits a static disc at 12.5 s.
  * Frozen and gated arc around the cluster and reach the goal at 19 s. ThreshAdapt collides at 14.8 s.
  * Reading: with a right trim built in, the net has less turning margin left when an obstacle sits on the trimmed side.
* **`gif_cmd_latency_net0_seed4200_ep7.gif`**: failure rule under latency (the arm's real cost).
  * All arms weave, the oscillation that 1 s latency induces.
  * Frozen and ThreshAdapt thread the movers and reach the goal at 21 s and 19 s.
  * Gated and Integral are hit by moving obstacles at 22.6 s and 18.4 s.
  * Weaving pushes |s| over the gate threshold, so the integral injects a lagged, alternating trim. That fits the extra timeouts and moving collisions in the table.

Figures (checked by eye):
* `fig_forest_s5.png`: Δ vs Frozen with CIs, the ±5 band and the P4 ceilings.
* `fig_curves_s5.png`: per-episode success. The steer_bias integral curve sits about 13 pts above Frozen from episode 1 on; there is no upward trend.

## 8. Caveats

1. **Post-hoc motivation.** D34 was designed after seeing E5/E6. Fresh screening and evaluation seeds plus a hash-locked prereg and choice make the test fair, but the steer_bias gain is on the shift that motivated the design.
   * The held-out test (actuator_asym and the S4b set) has not been run. It is the natural next step: R7 predicts a gain there too.
2. **C4 passes by the margin only.** The arm is significantly worse than Frozen under latency. "Keeps the latency gain" is clearly **not** met, and the pre-registered PROTECTIVE AND ADAPTIVE verdict must be read with this. The selection rule would have allowed −3.5 vs gated, which is what was observed.
3. **Not cross-episode learning.** The gain is present from episode 1 (DiD n.s.). It is a within-episode integral trim of a few seconds (λ_I 2⁻⁸ ≈ 10 s), carried weakly across episodes. It should be called adaptive *control*, not plasticity that learns.
4. **The % of ceiling uses P4's PC-2 gaps**, computed on different units, as a fixed denominator. It is descriptive only.
5. **E1.** It reuses the E1 layouts (with new seeds). Per the AU audit, the E1 gains of every threshold arm are mostly timeout → success. A non-learning escape/noise baseline is being run in `../BL_deadlock_baselines/` (not by S5). Until it reports, the E1 numbers here should not be read as "adaptation".
6. **Shift behaviour.** Nothing anomalous was seen. Under steer_bias, ThreshAdapt's static-collision signature (+23.6) replicates P3/S4′ on fresh units.
7. Loadings come from no-shift frozen-net data only. A loading estimated under the shifted distribution was not tried.

## 9. Reproduce

```
.venv/bin/python scripts/s5_runner.py --exp loadings --workers 3
.venv/bin/python scripts/s5_runner.py --exp bitcheck --workers 6
.venv/bin/python scripts/s5_runner.py --exp scr_steer,scr_lat,scr_trap,scr_none --workers 6   # 18 min
.venv/bin/python scripts/s5_choose.py
.venv/bin/python scripts/s5_runner.py --exp ev_steer_bias,ev_cmd_latency,ev_e1,ev_lidar_yaw,ev_none --workers 6   # 151 min
.venv/bin/python scripts/s5_analysis.py
.venv/bin/python scripts/s5_figures.py pick steer_bias; ... pickfail steer_bias; ... pickfail cmd_latency
.venv/bin/python scripts/s5_figures.py replay <net> <seed> <ep0> <shift>
```

Resources: 6 workers, total worker RSS 5.6–5.9 GB, stable with no growth (`logs/mem.log`). Minimum available memory was 10 GB.

## 10. Timeline (EET)

| time | event |
|---|---|
| 15:25 | prereg frozen (sha `d1ca8d9a…`) |
| 15:26 | loadings, sign check |
| 15:28 | bitcheck ALL OK |
| 15:29–15:47 | screening |
| 15:44 | choice frozen (sha `6b3f11d3…`); evaluation started |
| 18:15 | evaluation done (2100/2100 tasks) |
| 19:4x | analysis and GIFs |

## Files

`preregistration.json/.sha256`, `integral_choice.json/.sha256`, `screening.md`, `results.md/.json`, `fig_forest_s5.png`, `fig_curves_s5.png`, 3 GIFs, `loadings/`, `bitcheck/`, `runs/{scr_*,ev_*}/` (episode CSVs, `run_*.json`, weight logs), `logs/`.
Code: `src/nmc/controllers/thresh_integral.py`, `scripts/s5_runner.py`, `s5_choose.py`, `s5_analysis.py`, `s5_figures.py`.

> *Storage note (lead, 2026-12-03): per-unit weight logs (`runs/*/weightlog/`, `bitcheck/weightlog/`, 2 536 files, 13.5 MB) are kept on PC 2 but git-ignored, as in E56/D-A.*
