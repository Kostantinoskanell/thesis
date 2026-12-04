# S4′ — Making threshold adaptation safe: a homeostatic gate + the adaptive sigma-delta encoder

**Date:** 2026-11-27 → · **Track:** C of the weekend plan (`WEEKEND_PROMPT_2026-11-28.md` §6) ·
**Builds on:** `../P3_adaptation/` (ThreshAdapt: traps +19.9, cmd_latency +3.5, steer_bias −25.8),
`../R6_literature_2026-11-28/` (Topic 1, Topic 7, proposals D24 / D27), `../R5_prodromakis_link/`,
`../R3_snn_student_gap/` (S4) · **Machine:** PC 2 (Linux, MuJoCo 3.17.0) · **Status:** done 2026-11-27 21:01 (all pre-registered runs complete; see §0, §6).
Nothing here is committed (the lead commits).

## TL;DR

1. **Mechanism (diagnosis, screening units).** The P3 hypothesis "rotation raises event activity →
   thresholds rise globally" is **refuted**: layer-0 rate and mean signed Δθ are unchanged under
   steer_bias. Instead homeostasis *redistributes* thresholds: it desensitises the neurons that carry
   the persistent steering-correction drive (Δθ_j vs heading-error-OFF input weight r = +0.55), so on
   the identical input the adapted net goes forward where the unadapted one would turn right (15 % of
   decisions vs 1 % with no shift) → static collisions double.
2. **Gate.** A third factor from the controller's own **efference copy** (EMA of left − right
   actions): homeostasis is frozen and reversed while the robot steers persistently to one side.
   A looming gate (proposal D24) was rejected on data: steer_bias collisions are slow.
3. **Pre-registered evaluation (hash `2e0b8972…`), 480 units, PC 2: all four criteria met.** E1
   +19.8 [+13.1, +27.0] vs Frozen (full trap gain kept), cmd_latency +1.4 [+0.1, +2.7] (Holm p 0.02,
   but only 40 % of ThreshAdapt's +3.6 kept), steer_bias +0.9 [−0.3, +2.0] (≡ Frozen, TOST p 1e-10;
   ThreshAdapt −25.1), no shift ≡ (+0.1). Caveat: post-hoc-motivated design; under steer bias the gate
   switches adaptation off rather than adapting.
4. **Adaptive sigma-delta encoder** (TAE / volatile-memristor rule): ≡ fixed encoder on lidar_yaw and
   sensor bias (as pre-stated), inconclusive on the trained faults (−2.2 [−5.8, +1.3]), +4.5 [+3.0,
   +6.0] under range noise (secondary), and **28–40 % fewer input events per decision** everywhere.

## 0. Progress log (timestamped; for resuming)

| time (EET) | event |
|---|---|
| 2026-11-27 17:41 | started; read the design docs, P3, R4, R5, R3 S4, code. |
| 17:44 | **diagnosis run** (screening units only): `scripts/s4_diagnose.py --out archive/S4_homeostatic_gate/diagnosis --workers 2 --eps 10 --seeds 2` (Frozen + ThreshAdapt × {none, steer_bias, cmd_latency} × 3 nets × seeds 50000–50001, + 6 P3 trap-screening layouts; per-decision traces incl. the counterfactual dth = 0 action). Finished ~17:57. Harness check: the diagnosis controller reproduces `p2_runner.run_task` 10/10 episodes (`bitcheck/runner_ta_sb_n1_s50000.json`). |
| 17:50 | literature: lead's R6 sweep (Topic 1, D24, D27) read; own searches (§2). |
| 17:58 | **additive code + PC-2 bit checks** (§4): `ThreshAdaptGatedSNNv2`, `FrozenSNNv2ASD` (snn_v2.py, 0 deleted lines), `src/nmc/encoding/adaptive_sd.py`. Frozen and ThreshAdapt reference units before vs after the change: 10/10 identical; gate gain 0 ≡ ThreshAdapt 10/10; ASD a = 1 ≡ Frozen 10/10 (`bitcheck/bitcheck_result.txt`). |
| **17:59** | **Pre-registration frozen: `preregistration.json` sha256 `2e0b89728bd3bb0608446656cc5a2a5bf8eea242b1e8cc8a3a68ade35f3618dc`** (`preregistration.sha256`), before any gate / encoder screening episode and before any evaluation episode. `scripts/s4_runner.py` refuses to run if the hash changes. |
| 18:00 | screening launched: `python scripts/s4_runner.py --exp scr_steer,scr_trap,scr_lat,scr_none,scr_asd_yaw,scr_asd_none --workers 2` → `runs/scr_*/`, log `logs/screening.log`. |
| 18:31 | gate screening done (`screening_gate.md`). Both variants pass the no-shift and steer rules (steer: Frozen 43.9 %, ThreshAdapt 22.8 %, gate lo 0.3 43.9 %, lo 0.2 46.1 %); objective (mean of trap and latency Δ) lo 0.3 +0.0, lo 0.2 +0.8 → **choice lo 0.2 / hi 0.4** (`gate_choice.json`, sha256 `8974246d…af57`). Note: on these 15-episode screening units ThreshAdapt itself shows no trap gain (−5.0 [−26.7, +16.7]); latency +4.4. |
| 18:33 | gate evaluation chained after the encoder screening: `logs/chain_eval.sh` → `python scripts/s4_runner.py --exp ev_steer_bias,ev_cmd_latency,ev_e1,ev_none,ev_lidar_yaw --workers 2` (gated arm only; references = Track B PC-2 rows), log `logs/eval_gate.log`. |
| 18:39 | encoder screening done (`screening_asd.md`): yaw a = 1 50.6 %, a = 2^{1/8} 51.1 %, a = 2^{1/4} 51.7 %; no shift 88.3 / 89.4 / 88.9 %; input events per decision 12.6 → 8.7 → 7.5 (no shift). **Choice a = 2^{1/4}** (`asd_choice.json`, sha256 `890ffc6e…a761`). Gate evaluation started (18:39). |
| 19:13 | lead: 4 workers allowed. Second lane `logs/chain_asd.sh` (2 workers): re-run 2 Track B E1 units (Frozen net 0 seed 31000, ThreshAdapt net 1 seed 31005, 30 eps each) and compare with `archive/P4_dr_ceiling/ref_pc2/e1/` (→ `bitcheck/verify_trackB.txt`), then `s4_runner.py --exp asd_sensor_bias,asd_lidar_yaw,asd_range_noise`, then `s4_t2faults.py`. Log `logs/chain_asd.log`. |
| 19:20 | Track B reference rows verified: 2 units, 30/30 identical each (`bitcheck/verify_trackB.txt`). |
| 20:30–20:50 | encoder lane done (sensor_bias, lidar_yaw, range_noise, T2 trained faults). GIFs rendered and checked frame by frame (`gif_steer_bias_net0_seed8000_ep3.gif`, `gif_e1_net2_seed31006_ep30.gif`). |
| 21:01 | gate evaluation done (480 tasks, 142.7 min). `python scripts/s4_analysis.py gate` / `asd` → `results_*.md/json`, figures. **All four pre-registered criteria met.** |

## 1. Question

ThreshAdapt (M14 homeostatic per-neuron threshold adaptation, η 2⁻¹⁰, hash-locked in P3) is the only
online mechanism with effects on SNN v2. It helps on E1 trap maps (+19.9) and under command latency
(+3.5), and it costs **−25.8 pts under steer_bias** (static collisions 26 → 50 %, from episode 1).
Can a local, on-chip-cheap **gate** freeze or reverse the threshold drift when it hurts, keeping the
trap and latency gains and removing the steer_bias loss? And (R5 / S4 encoder arm) does an
**adaptive-threshold sigma-delta LiDAR encoder** help under mount yaw, sensor bias or the trained faults?

## 2. Literature (2023–2026; verified sources) and the chosen formulation

(The lead's sweep `../R6_literature_2026-11-28/README.md` Topic 1 gives equation-level summaries of
BDETT, Threshold Modulation, DWAM, EATA, SAR, PeTTA, RDumb, sign-split homeostasis and metaplasticity;
not repeated here. Below: what I checked myself and what decides the design.)

| source | what it says | use here |
|---|---|---|
| Frémaux & Gerstner, *Front. Neural Circuits* 9:85 (2016), doi:10.3389/fncir.2015.00085 | neo-Hebbian **three-factor** rules: a local plasticity term is gated by a global neuromodulatory third factor M(t) (reward, novelty, …) | the gate is a third factor on an **intrinsic** (threshold) rule: Δθ_j = η · M(n) · z_j |
| Bottorff, Padgett, Turrigiano, *PNAS* 121(1) e2317987121 (2024); bioRxiv 10.1101/2023.04.11.536412 | firing-rate homeostasis in rat V1 is **gated by behavioural state** through cholinergic (basal-forebrain) input: upward homeostasis only in active wake; with ACh inhibited it is abolished and intrinsic plasticity shifts toward the opposite sign | biological precedent: homeostasis is not always on; a **state signal decides when it may act** |
| Niu et al., SAR, ICLR 2023 (oral), arXiv 2302.12400 | test-time adaptation skips unreliable samples and **resets to the source model** when a moving statistic signals collapse | "freeze, then reverse" (our fast leak of Δθ toward 0 while the gate is closed) |
| Press et al., RDumb, NeurIPS 2023, arXiv 2306.05401 (via R6) | most continual-TTA methods eventually fall **below** the non-adapting model; periodic reset beats them | ungated adaptation can be harmful; P3's per-episode reset is the K = 1 case (fallback) |
| Rehan et al., FORGE, *TMLR* 2026, arXiv 2609.01683 (§4.6) | a label-free "when to adapt" gate: commit to adaptation only if it *changes* the model's own confidence for the better, else revert; **raw confidence cannot separate helpful from harmful corruptions** | a gate must use a signal that differs between the helpful and the harmful case, not a generic statistic (our diagnosis does exactly this check) |
| Zhao et al., Threshold Modulation, IJCNN 2025, arXiv 2505.05375 | online, source-free SNN threshold re-normalisation; stability through a decaying momentum | the closest SNN TTA rule; a decaying η would not stop harm that starts in episode 1 |
| Ding et al., BDETT, NeurIPS 2022, arXiv 2206.04426 | dynamic thresholds (homeostasis) improve SNN obstacle avoidance under degraded inputs, trained in | threshold homeostasis in SNN robot control; train-time, not a gate |
| Li et al., FireFly-P, ISCAS 2026, arXiv 2601.21222 | FPGA SNN plasticity for adaptive control, ~8 µs per inference + update | hardware context: on-chip plasticity must be cheap; our gate adds 1 register + 1 comparison |
| Wang et al., TAE, arXiv 2407.05310 (2024); Guo, …, Prodromakis, Wang, arXiv 2512.05701 (2025) | threshold-adaptive delta encoding: θ ×a per event (TAE); a volatile memristor raises the ADM threshold with activity ("desensitisation") and relaxes it back ("resensitisation") | encoder arm (§5) |

**What the literature does not give.** No published rule (R6 §1.2, and my own searches) gates
threshold homeostasis on a *task-relevant* local signal; published gates use the network's own
statistics (CV, entropy, divergence) or schedules. So the gate signal has to be chosen from data,
on screening units — which is what the diagnosis (§3) is for.

**Chosen formulation: an efference-copy (motor-state) third factor.** Detailed in §4. It is the
three-factor form (Frémaux & Gerstner) applied to intrinsic plasticity, with a behavioural-state
modulator (Bottorff et al.) and SAR-style reversal. The state signal is the controller's own recent
steering asymmetry — the one signal the diagnosis found that separates the harmful case from the
helpful ones.

**Deviation from the lead's proposal D24 (looming / time-to-collision gate + collision-triggered
carry reset), with the reason.** The diagnosis measured the D24 premise directly and it does not hold
on our data (§3 D): steer_bias static collisions are *slow* (closing speed of the nearest front
obstacle in the last second 0.13 m/s mean, max 0.40, vs 0.27–0.38 m/s before trap static collisions),
and the fraction of decisions with closing speed > 0.25 m/s is *lower* under steer_bias (0.40) than on
traps (0.50–0.57) or with no shift (0.61). A looming gate would close more often where ThreshAdapt helps
than where it hurts. A collision-triggered reset of the cross-episode carry cannot fix a loss that is
present from episode 1 within the episode (P3). Statistics-only gates are ruled out because the
layer-0 rate is essentially unchanged under steer_bias (Frozen 0.0600 vs 0.0597 no shift).
A TD-sign gate was not chosen: the TD critic is a linear function of the raw observation with a
progress reward; P1–P3 found TD-driven rules null on SNN v2, and the existing M14 TD-surprise gate has
no sign.

**Trade-offs and the conventional fallback.**
* The gate is specific to shifts that the net compensates by *asymmetric steering*. A bias that needs
  symmetric compensation would not be caught. A legitimate long one-sided manoeuvre (wall following)
  also closes it, which may cost part of the trap gain; command latency produces one-sided turning
  bursts (screening shows how much).
* It was designed after seeing P3's steer_bias result → the **design is post-hoc-motivated**; what
  makes the evaluation a fair test is that the screening rule, the units and the criteria were fixed
  (hash) before any evaluation episode, and the evaluation units were never used for design.
* Conventional fallback if the gate fails: ThreshAdapt with per-episode reset (RDumb K = 1, P3
  `epreset`: keeps the latency gain and ⅓ of the trap gain), or no threshold adaptation; say that
  safe homeostasis remains open.

## 3. Diagnosis of the steer_bias failure (screening units only; `diagnosis/diagnosis.md`)

Units: 3 nets × seeds 50000–50001 (R4 screen) for none / steer_bias / cmd_latency, and 6 of the 12 P3
trap-screening layouts; 10 episodes per unit, thresholds carried across episodes; Frozen and
ThreshAdapt (η 2⁻¹⁰). Per decision: rates, Δθ, min LiDAR range, actions, and the **counterfactual
action of the same input with Δθ = 0**. 480 episodes.

| (screening, 6 units each) | Frozen | ThreshAdapt | static coll. F → TA |
|---|---|---|---|
| steer_bias | 43.3 % | **6.7 %** | 35 → 60 % |
| cmd_latency | 48.3 % | 65.0 % | 23 → 20 % |
| none | 90.0 % | 85.0 % | 2 → 2 % |
| trap (6 layouts) | 55.0 % | 51.7 % | 25 → 37 % (timeouts 20 → 5 %) |

**The P3 hypothesis — "rotation raises layer-1 event activity → thresholds rise → the net becomes less
responsive to near obstacles" — is refuted in its global form and replaced by a specific mechanism:**

1. **No global rise.** Under steer_bias the frozen net's layer-0 rate is unchanged (0.0600 vs 0.0597
   no shift; events 12.9 vs 12.4 per decision). With ThreshAdapt the *mean signed* Δθ stays ≈ 0
   (−0.0013 layer 0), but the *mean |Δθ|* doubles (0.031 vs 0.017 no shift): a neuron-specific
   redistribution, not a global desensitisation.
2. **Which neurons.** Over the 512 layer-0 neurons, the final Δθ_j correlates with the neuron's input
   weight from the heading-error OFF channel (r = **+0.55**; ≤ 0.2 in the other conditions), from the
   left-side nearness rays (+0.29) and negatively from the right-side rays (−0.34). Under steer_bias
   (the walker curves left) the goal sits persistently to the right (mean heading error −0.73 rad
   Frozen, −1.03 ThreshAdapt) and the frozen net compensates with a sustained right-turn command
   (right 73 % of decisions, vs 12 % with no shift). Homeostasis treats this *persistent corrective
   drive* as an input anomaly and raises the thresholds of exactly the neurons that carry it.
3. **Behavioural consequence, measured on the identical input.** In **15.1 %** of post-onset decisions
   the unadapted thresholds would choose *right* and the adapted ones choose *forward* (no shift 1.2 %,
   latency 3.5 %, trap 3.8 %). Under the bias "forward" means a 0.7 rad/s left curve, so the robot
   drifts into obstacles: static collisions 35 → 60 %. Near obstacles (front < 1 m) the adapted net
   goes forward where the unadapted one turns in 16.6 % of decisions.
4. So the net *is* less responsive — but to its own **steering-correction drive**, not to obstacle
   activity in general. This is the generic failure of ungated homeostasis predicted in R6 §1.2(2):
   it fights a legitimate, persistent change of the input statistics caused by the controller's own
   compensation.

**Gate signal chosen from this.** The controller's steering asymmetry (efference copy)
s = EMA(1[left] − 1[right]) separates the cases cleanly (β = 2⁻⁶, post-onset decisions with |s| > 0.5):
steer_bias 73–77 %, cmd_latency 2–8 %, no shift 3 %, trap 2–4 % (`diagnosis/gate_signals.md`,
`scripts/s4_diag_signals.py`). Looming does not (point above, §2).

Figure: `diagnosis/fig_diag_dth_disagreement.png` (|Δθ| and signed Δθ over episode 0; P(adapted ≠
counterfactual action) by obstacle distance).

## 4. Design (additive code; defaults bit-identical)

**Gated rule** (`ThreshAdaptGatedSNNv2` in `src/nmc/controllers/snn_v2.py`; registry name
`"ThreshAdapt gated SNNv2"`), per decision n, after the M14 rate update:

```
u(n) = +1 (left), −1 (right), 0 (forward/brake)        efference copy of the chosen action
s   ← s + β (u − s)            β = 2⁻⁶ (≈ 2.6 s), s reset to 0 at episode start
c   = gain · clip((|s| − lo) / (hi − lo), 0, 1)        gate closure in [0, 1]
m   = 1 − c                                             third factor
Δθ_j ← clip((1 − λ) Δθ_j + η · m · z_j, ±Δmax)          M14 update, gated (η 2⁻¹⁰, λ 2⁻⁸, Δmax 2⁻²)
Δθ_j ← Δθ_j · (1 − ρ · c)        ρ = 2⁻⁵                reverse: fast leak toward 0 while closed
```
gain = 0 calls the parent's update unchanged. FPGA cost: one 16-bit register (s), one comparison and
one shift-multiply per decision per layer, zero per-neuron additional state. All constants are powers
of two except lo / hi (screened: {0.3, 0.5} and {0.2, 0.4}).

**Adaptive sigma-delta encoder** (`src/nmc/encoding/adaptive_sd.py`, `FrozenSNNv2ASD`, registry
`"Frozen ASD SNNv2"`): per ray, θ_k decays toward θ₀ = 0.01 at rate λθ = 2⁻⁴ and is multiplied by a
per emitted event (cap 4θ₀); output = unchanged event counts (spike-only interface). a ∈ {2^{1/8},
2^{1/4}} screened; a = 1 ≡ the fixed encoder.

**Bit-identity on PC 2** (`bitcheck/`, steer_bias, 10 episodes each, compared within PC 2):
Frozen unit (net 0, seed 50010) before vs after the change 10/10; ThreshAdapt unit (net 1, seed 50010)
before vs after 10/10; gated with gain 0 vs ThreshAdapt 10/10; ASD a = 1 vs Frozen 10/10.

## 5. Pre-registration (`preregistration.json`, sha256 `2e0b8972…18dc`, frozen 17:59 before any screening or evaluation episode)

* **Screening (gate):** P3 trap-screening layouts (seeds 60000–60011), no shift 50000–50003,
  steer_bias and cmd_latency 50004–50007; 15 episodes per unit; arms Frozen, ThreshAdapt, gate lo 0.3
  and lo 0.2. Rule: drop variants > 5 pts below Frozen with no shift; keep those within 5 pts of Frozen
  under steer_bias; pick the best mean of (trap Δ, latency Δ); else flag.
* **Evaluation (gate):** the P3 phase-1 units — E1 60, steer_bias / cmd_latency / lidar_yaw 120 each
  (seeds 8000–8039), no shift 60 (8000–8019); 30 episodes; paired with PC-2 Frozen / ThreshAdapt rows.
* **Success = all of:** C1 E1 Δ(gated − Frozen) > 0 (Holm over C1, C2, p < 0.05); C2 cmd_latency
  likewise; C3 steer_bias TOST ±5 vs Frozen p < 0.05; C4 no shift TOST ±5 p < 0.05. Secondary:
  lidar_yaw, gated − ThreshAdapt, fraction of the gain retained, gate duty cycle, failure mix, per net.
* **Encoder arm:** screening on lidar_yaw (50004–50007) and no shift (50000–50003); evaluation on
  lidar_yaw (120 units), sensor_bias 3.0 m (60 units), the trained-fault T2 protocol (seeds
  30000–30149 × 3 nets), range_noise 1.0 m as secondary if CPU allows. "Helps" iff Δ > 0 with Holm
  over the three; TOST ±5 otherwise; events per decision ratio. **Pre-stated expectation: ≈ frozen on
  yaw and constant bias** (R6 Topic 7).

## 6. Results

### 6.1 Gate screening (`screening_gate.md`; 12 units × 15 episodes per task, screening seeds only)

| task | Frozen | ThreshAdapt | gate lo 0.3 | gate lo 0.2 (chosen) |
|---|---|---|---|---|
| trap (12 non-E1 layouts) | 50.6 % | 45.6 % | 46.7 % | 45.6 % |
| cmd_latency | 47.2 % | 51.7 % | 51.1 % | 53.9 % |
| steer_bias | 43.9 % | 22.8 % | 43.9 % | 46.1 % |
| no shift | 88.3 % | 86.7 % | 88.3 % | 86.7 % |

Rule applied mechanically (`scripts/s4_choose.py gate`): both variants pass; lo 0.2 has the higher
mean of (trap Δ, latency Δ) (+0.8 vs +0.0). Note that ThreshAdapt itself showed no trap gain on these
screening units (−5.0 [−26.7, +16.7]; P3's 30-episode screen had +13), so the screen could not tell
whether the gate keeps the trap gain; that was left to the evaluation.

### 6.2 Gate evaluation (`results_gate.md`, `results_gate.json`; all pre-registered units complete)

Gated rows: `runs/ev_<shift>/`. Frozen / ThreshAdapt rows: Track B's PC-2 re-runs
(`archive/P4_dr_ceiling/ref_pc2/<shift>/`), verified here by re-running two of their units
(E1 Frozen net 0 seed 31000 and ThreshAdapt net 1 seed 31005): **30/30 and 30/30 identical**
(`bitcheck/verify_trackB.txt`). Δ in success-rate points, paired over units, bootstrap 95 % CI.

| shift | units | Frozen | ThreshAdapt | **gated** | Δ TA − F | **Δ gated − F** | p (one-sided) | TOST ±5 p | Δ gated − TA | gate m̄ / frac. closed |
|---|---|---|---|---|---|---|---|---|---|---|
| E1 traps | 60 | 27.4 % | 46.0 % | **47.3 %** | +18.6 [+10.9, +26.7] | **+19.8 [+13.1, +27.0]** | 1e-6 (Holm) | — | +1.3 [−2.3, +5.2] | 0.92 / 0.06 |
| cmd_latency | 120 | 49.7 % | 53.3 % | **51.2 %** | +3.6 [+2.1, +5.1] | **+1.4 [+0.1, +2.7]** | 0.020 (Holm) | 3e-7 | **−2.2 [−3.4, −0.9]** | 0.72 / 0.28 |
| steer_bias | 120 | 46.4 % | 21.3 % | **47.2 %** | −25.1 [−26.9, −23.3] | **+0.9 [−0.3, +2.0]** | — | **1e-10** | +26.0 [+24.4, +27.6] | 0.30 / 0.70 |
| lidar_yaw (secondary) | 120 | 53.9 % | 53.5 % | 55.0 % | −0.4 [−1.8, +1.0] | +1.1 [−0.2, +2.4] | 0.046 (unadj.) | 1e-8 | +1.6 [+0.3, +2.8] | 0.82 / 0.17 |
| no shift | 60 | 81.7 % | 81.4 % | **81.8 %** | −0.3 [−1.8, +1.1] | **+0.1 [−1.2, +1.4]** | — | **2e-10** | +0.4 [−0.8, +1.8] | 0.85 / 0.14 |

**Verdict against the pre-registered criteria: all four met → the gate SUCCEEDS.**
* C1 E1 Δ +19.8, Holm p 1e-6 ✔ — the whole trap gain is kept (107 % of ThreshAdapt's; the gate is
  open 92 % of the time on traps).
* C2 cmd_latency Δ +1.4, Holm p 0.020 ✔ — **but only 40 % of the latency gain is kept**: gated −
  ThreshAdapt = −2.2 [−3.4, −0.9]. Latency produces one-sided turning bursts that close the gate
  28 % of the time. The criterion is met; the latency benefit is small and partly given up.
* C3 steer_bias equivalent to Frozen, TOST p 1e-10 ✔ (−25.1 → +0.9). Static collisions 50.2 → 26.3 %
  (Frozen 26.9 %). The gate is closed 70 % of the time: it does not *adapt* to the bias, it stops
  homeostasis from doing harm (the reverse leak returns Δθ to ≈ 0).
* C4 no shift equivalent, TOST p 2e-10 ✔.
* Per net, Δ gated − Frozen: E1 +22.2 / +27.3 / +10.0; latency +1.3 / +2.4 / +0.5; steer +1.9 / +0.2
  / +0.5; no shift +2.0 / −0.3 / −1.3 (all three nets agree in sign on E1, latency, steer).
* The PC-2 reference rows replicate P3 on new hardware: ThreshAdapt − Frozen E1 +18.6 (P3 +19.9),
  latency +3.6 (+3.5), steer_bias −25.1 (−25.8), lidar_yaw −0.4 (+0.4), no shift −0.3 (+1.5).

Figures: `fig_forest_gate.png` (Δ vs Frozen, ±5 band), `fig_curves_gate.png` (success per episode),
`diagnosis/fig_diag_mechanism.png`, `diagnosis/fig_diag_dth_disagreement.png`.

| steer_bias replay (net 0, unit seed 8000, episode 3) | E1 replay (layout 121, net 2, seed 31006, episode 30) |
|---|---|
| ![steer](gif_steer_bias_net0_seed8000_ep3.gif) | ![e1](gif_e1_net2_seed31006_ep30.gif) |

*GIF selection, stated: steer_bias = the first evaluation unit (net 0, seed 8000) and its first
episode in which ThreshAdapt's outcome differs from Frozen's (episode 3; over the unit's 30 episodes
Frozen 47 %, ThreshAdapt 37 %, gated 50 %). ThreshAdapt hits a static obstacle at 35 s; Frozen and the
gated arm drive nearly identical paths to the goal (gate closed → thresholds ≈ frozen). E1 = the unit
with the **largest** ThreshAdapt − Frozen gain (best case, not typical: Frozen 7 %, ThreshAdapt 90 %,
gated 87 %): Frozen stalls under the wall until the timeout, both adaptive arms escape through the
end gap. Every replay reproduces its CSV rows exactly for all preceding episodes (checked,
`logs/gif_*.log`). P3's PC-1 showcase unit (layout 114, seed 31003, net 2) does **not** replicate on
PC 2 (0 / 30 for all three arms here) — single units are platform-sensitive; the aggregates replicate.
GIFs were rendered at 62 / 70 dpi to stay < 400 KB (280 KB each).*

### 6.3 Adaptive-threshold sigma-delta encoder (`results_asd.md`, `results_asd.json`)

a = 2^{1/4}, λθ = 2⁻⁴, θmax = 4θ₀ (screening choice). Reference = the same controller with a = 1
(bit-identical to Frozen; for lidar_yaw the PC-2 Frozen rows of Track B).

| shift | units | fixed θ | adaptive θ | Δ [95 % CI] | p one-sided (Holm, 3 primary) | TOST ±5 p | input events / decision fixed → adaptive |
|---|---|---|---|---|---|---|---|
| lidar_yaw 30° | 120 | 53.9 % | 55.3 % | +1.3 [−0.0, +2.7] | 0.086 | **3e-7 (≡)** | (adaptive 8.1; θ̄ = 2.27 θ₀) |
| sensor_bias 3.0 m | 60 | 66.1 % | 65.7 % | −0.4 [−2.2, +1.3] | 1 | **2e-6 (≡)** | 11.7 → 7.0 (×0.60 [0.59, 0.60]) |
| trained faults (T2 protocol) | 450 episodes | 81.8 % | 79.6 % | −2.2 [−5.8, +1.3] | 1 | 0.068 (inconclusive) | 12.5 → 7.4 (×0.60 [0.59, 0.61]) |
| range_noise 1.0 m (secondary) | 60 | 71.0 % | 75.5 % | **+4.5 [+3.0, +6.0]** | 1e-7 (not in the Holm family) | 0.26 | 64.3 → 46.2 (×0.72 [0.71, 0.72]) |

**Verdict.** "Helps" is not met on any primary shift (lidar_yaw, sensor_bias, trained faults). It is
**equivalent to the fixed encoder on lidar_yaw and sensor bias** — exactly the pre-stated expectation
(a delta encoder already removes a static offset, a per-ray threshold cannot undo a rotation). On the
trained-fault mix the result is **inconclusive** (−2.2, CI to −5.8; by family: dropout −1.0, bias
−2.9, range −5.3, goal drift −4.8, none +1.0 pts — single episodes, so noisy). The pre-registered
secondary **range_noise** shows a gain of **+4.5 [+3.0, +6.0]** (all noise-driven events are
desensitised; R6/D27 predicted this case). In every condition it emits **28–40 % fewer input events
per decision**, which is its robust effect — an event-rate (energy) knob, with accuracy unchanged where
it is equivalent.

## 6.4 Caveats

* **Post-hoc-motivated design, pre-registered test.** The gate signal was chosen after P3 and after a
  diagnosis on screening units; the screening rule, units and criteria were hash-locked before any
  evaluation episode, and evaluation units were never used for design. The gate is tailored to shifts
  the controller compensates by *asymmetric steering*; it would not catch a harmful drift that leaves
  steering symmetric. A held-out harmful shift (e.g. a body asymmetry such as actuator_asym) would be
  the next test.
* The gate removes the harm by **switching adaptation off** under steer bias (closed 70 %), not by
  adapting usefully; and it gives up ~60 % of the small latency gain.
* "Adapts" in the R4 sense also needs Δ vs DR-frozen ≥ 0 (Track B, pending there).
* Screening used 15 episodes per unit; on these units ThreshAdapt showed no trap gain, so the trap half
  of the screening objective carried little information (noted before evaluation in §0).
* Encoder trained-fault comparison: 450 single episodes (one per seed × net), not the 30-episode units;
  only a one-sided superiority test and TOST were pre-registered, and both are negative/inconclusive.
* The diagnosis is on 6 units per condition (screening); the mechanism figures are descriptive.

## 7. Commands

```bash
. .venv/bin/activate; export OMP_NUM_THREADS=1
python scripts/s4_diagnose.py --out archive/S4_homeostatic_gate/diagnosis --workers 2 --eps 10 --seeds 2
python scripts/s4_diag_analysis.py --dir archive/S4_homeostatic_gate/diagnosis
python scripts/s4_bitcheck.py run --arm "ThreshAdapt SNNv2" --params '{"eta": 0.0009765625}' \
    --shift steer_bias --net 1 --seed 50010 --eps 10 --out <new file>.json      # and: cmp a.json b.json
python scripts/s4_runner.py --exp scr_steer,scr_trap,scr_lat,scr_none,scr_asd_yaw,scr_asd_none --workers 2
python scripts/s4_choose.py gate ; python scripts/s4_choose.py asd
python scripts/s4_runner.py --exp ev_e1,ev_cmd_latency,ev_steer_bias,ev_lidar_yaw,ev_none --workers 2
python scripts/s4_runner.py --exp asd_lidar_yaw,asd_sensor_bias --workers 2
python scripts/s4_t2faults.py --arms "Frozen ASD SNNv2@a1,Frozen ASD SNNv2" --workers 2
python scripts/s4_analysis.py gate ; python scripts/s4_analysis.py asd
python scripts/s4_figures.py replay steer_bias 0 8000 2 ; python scripts/s4_figures.py replay e1 2 31006 29
```
All runs resumable (re-issue the same command).

## 9. Files

| file | content |
|---|---|
| `preregistration.json` / `.sha256` | criteria, units, screening rules (frozen 17:59) |
| `gate_choice.json` / `.sha256`, `screening_gate.md` | gate screening and choice (lo 0.2 / hi 0.4) |
| `asd_choice.json` / `.sha256`, `screening_asd.md` | encoder screening and choice (a = 2^{1/4}) |
| `diagnosis/` | per-decision traces (`trace_*.npz`), `summary.csv`, `diagnosis.md`, `gate_signals.md`, `diag_unit_stats.csv`, `fig_diag_*.png` |
| `runs/scr_*/`, `runs/ev_*/`, `runs/asd_*/` | episode CSVs (p2_runner columns), `run_<exp>.json` (arms, units, MuJoCo version, prereg hash), `weightlog/` (per-episode Δθ stats, gate duty, events/decision, θ/θ₀) |
| `results_gate.md/json`, `results_asd.md/json` | evaluation statistics |
| `fig_forest_gate.png`, `fig_curves_gate.png` | Δ vs Frozen; success per episode |
| `gif_steer_bias_net0_seed8000_ep3.gif`, `gif_e1_net2_seed31006_ep30.gif` | replays (280 KB each) |
| `bitcheck/` | PC-2 bit-identity checks and Track B verification |
| `logs/` | run logs, chain scripts |
| code | `src/nmc/controllers/snn_v2.py` (additive: `ThreshAdaptGatedSNNv2`, `FrozenSNNv2ASD`, 2 registry entries; 0 deleted lines), `src/nmc/encoding/adaptive_sd.py` (new), `scripts/s4_{diagnose,diag_analysis,diag_signals,bitcheck,runner,choose,t2faults,analysis,figures}.py` (new) |

## 8. Proposed decision entry (for the lead to merge into `docs/references/sota_decisions.md`; not edited here)

**D24′. S4′ homeostatic gate: efference-copy (motor-state) third factor instead of looming
(PROPOSED by Track C, 2026-11-27, revisit).**
* **Context.** D24 proposed a looming / time-to-collision gate + collision-triggered carry reset. The S4′
  diagnosis (screening units) measured the premise: steer_bias collisions are slow (closing speed
  0.13 m/s in the last second) and looming is *rarer* under steer_bias than on traps or with no shift.
  The harm is a neuron-specific desensitisation of the persistent steering-correction drive
  (Δθ_j vs heading-error-OFF input weight r = +0.55; adapted net goes forward where the unadapted one
  would turn right in 15 % of decisions).
* **Options.** (a) looming gate (D24); (b) statistics gates (CV / entropy); (c) TD-sign gate;
  (d) efference-copy gate on the controller's own steering asymmetry; (e) per-episode reset (fallback).
* **Choice.** (d): m(n) = 1 − clip((|EMA_β(u)| − lo)/(hi − lo), 0, 1), u = +1 left / −1 right / 0,
  β = 2⁻⁶, plus a fast leak Δθ ← Δθ(1 − 2⁻⁵ c) while closed (SAR-style reversal). lo/hi chosen on
  screening (pre-registered rule).
* **Why.** It is the only candidate signal that separated the harmful from the helpful conditions on
  screening data (|s| > 0.5 in 73–77 % of steer_bias decisions vs 2–8 % latency, 3 % no shift, 2–4 %
  traps). Cost: one register + compare per decision. Three-factor form (Frémaux & Gerstner 2016) with a
  behavioural-state modulator (Bottorff et al. PNAS 2024).
* **Fallback.** Per-episode-reset ThreshAdapt (RDumb K = 1) or no threshold adaptation; state that safe
  homeostasis under unmodelled biases is open. Label: post-hoc-motivated design, pre-registered test.

**D27 (encoder) — adopted with one change:** TAE multiplicative rise (a per event) but passive decay
toward θ₀ (volatile-device behaviour) instead of TAE's division, so θ never drops below the trained
θ₀ (the net never sees more events per unit change than in training).
