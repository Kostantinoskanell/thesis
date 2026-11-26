# R1 — Thesis review (2026-11-18): premise, methodology, SOTA, FPGA, plan

A full audit of everything done so far, before choosing what to build next. Four parallel
literature searches (2024–2026 work; full list with IDs in
[`docs/references/sota_review_2026-11.md`](../../docs/references/sota_review_2026-11.md)),
a re-analysis of our own raw data, and two new experiments started from the audit's
findings (P1 powered re-test, E1 energy model v2).

![evidence](evidence_forest.gif)

---

## 0. Verdict in five lines

1. **The premise is sound; the specific hypothesis was the weak part.** A spiking,
   hierarchical controller for a real-dynamics quadruped with online adaptation and a
   hardware co-design is current, publishable territory. What did not hold is H1 as
   written: *a hand-designed local rule (R-STDP, e-prop) driven by a scalar TD error adapts
   a pretrained policy within ~30 episodes.*
2. **The 2024–2026 literature predicts our null.** Every online-adaptation success found
   uses a **meta-learned** rule (FireFly-P 2026, Hebbian Attractor Networks on a Go1 2026,
   Najarro & Risi 2020), a **vector** learning signal (Synaptic Motor Adaptation 2023), or
   **in-context adaptation through neuron dynamics** (Subramoney et al. 2024 — which is
   exactly our ALIF > LIF result). No paper shows a hand-designed rule beating e-prop or
   R-STDP on closed-loop control. Our results become the motivation chapter, not a dead end.
3. **Our own methodology had real flaws** (one trained network for every comparison;
   unpaired tests on a paired design; no per-episode logs; a recovery metric confounded with
   success level; an energy model without memory access and against an fp32 baseline). Two
   fixes are running now: P1 and E1.
4. **The FPGA idea holds, reframed.** Not "accelerate R-STDP", but "a measured-energy,
   fixed-point, event-driven SNN engine in PL, with a plasticity engine for a meta-learned
   rule (same ABCD datapath as R-STDP)". Speed claims are meaningless at 10–50 Hz; measured
   *dynamic energy per decision* is the honest target.
5. **Next headline experiment:** meta-learn the plasticity rule (ES, ~20–50 shared
   parameters) over a distribution of shifts, test on held-out shift types, against a
   domain-randomised frozen ALIF control. That is the shortest path to a positive,
   defensible online-adaptation result, and it maps directly onto the FPGA.

---

## 1. What exists (inventory)

| track | done | key numbers | status of the claim |
|---|---|---|---|
| Dynamics base (D1–D3) | MuJoCo Go2, PPO walker (Playground), nav env with LiDAR, shifts, A* teacher | teacher 62% success | solid |
| Nav learners (M2–M3) | BC → DAgger (61k steps); MLP 512×512; ALIF SNN 73→512→512→64, T=20, population vote | MLP 37%, SNN 41%, PopEnc SNN 46.7%; SNN fires 1.4–1.5% | solid, modest |
| Online adaptation (M4–M5, D16–D20) | R-STDP (TD third factor, input+readout, anchoring), pure STDP, TM-NORM, online TD(λ) MLP, e-prop; 6 shift types | R-STDP: 0/6 significant; e-prop: +7.3 pts at dropout 0.20 (n.s. after Holm) | **null for hand-designed rules — see §3 for what that null can and cannot claim** |
| Neuron model (M4b-7) | frozen LIF vs frozen ALIF under dropout | +10 pts, p=0.051 | the one positive adaptation-related signal; underpowered |
| Ceiling test | offline retrain on the faulty sensor | recovers ~¾ of the loss | headroom exists → the learning *signal* is the bottleneck |
| Noise (H4) | additive LiDAR noise to σ=0.8 | MLP noise-immune, SNN loses >½ | **refuted** (Poisson sampling compounds noise) |
| Energy (M6, L5) | Horowitz 45 nm fp32 op counts | nav 2.4× (10.4× SynOps-only); per-success parity; loco 1.03× | **incomplete accounting — see E1** |
| Spiking walker (L0–L5) | PopSAN actor; direct PPO → crouch/stand-still; distillation + DAgger walks; T=5 sparse | 3/3×1000 steps, 0 falls, 0.338 m, vx 0.52 | walks, but imitation-only; R-STDP destabilises it |
| Hardware (M7–M8) | not started | — | plan revised in §5 |

---

## 2. Premise audit

**Original hypotheses** (proposal): H1 R-STDP gives faster recovery than a frozen net;
H2 the SNN is more energy-efficient; H3 the FPGA accelerates on-chip learning; H4 the SNN
degrades more gracefully under noise.

| | status | what the evidence actually says |
|---|---|---|
| H1 | not supported for hand-designed rules | R-STDP's 95% CIs exclude large gains on dropout (upper bound +0.7 / +4.0 pts) and sensor range (+1.7); ice / sand / goal drift were too noisy to say (§3). e-prop at dropout 0.20 is the only promising effect. |
| H2 | true per decision at fp32, per-task parity, **not yet tested under fair accounting** | E1 below |
| H3 | untested; as written ("accelerate") it is the wrong question at this size | §5 |
| H4 | refuted, with a mechanism | keep as an honest negative; deterministic encoders (PopEnc) and larger T are the levers |

**Is the premise worth keeping?** Yes, with H1 re-stated. Three reasons:

1. **The gap is real and named in 2026 papers.** No spiking locomotion policy has run on a
   real quadruped; no paper does online adaptation of a spiking quadruped controller; the
   only other spiking *hierarchy* on a legged robot (Steffen et al. 2026) is qualitative.
   FireFly-P (the closest hardware precedent) has no frozen baseline and no recovery metric —
   precisely what our protocol provides.
2. **Our negative results are well-explained, not random.** Frémaux & Gerstner (2016):
   a scalar third factor carries no per-synapse direction and its variance grows with the
   number of plastic synapses; Schmidgall & Hays (2021): plastic nets destabilise locomotion
   (our L4/D13); Subramoney et al. (2024): ALIF networks adapt through state, not weights
   (our D17). These turn the nulls into a coherent chapter.
3. **The ceiling test says there is something to win.** Offline retraining recovers about
   three quarters of the dropout loss. The online learners fail to reach it because of the
   learning signal, which is exactly what meta-learning optimises.

**What must change in the claims:**
- H1 becomes: *a plasticity rule meta-learned across a distribution of shifts recovers a
  significant fraction of the ceiling on held-out shifts, beyond what a domain-randomised
  frozen network achieves.* Hand-designed R-STDP/e-prop are the baselines that motivate it.
- The locomotion story becomes: *teacher-guided training of a spiking actor is the standard
  route (ES-Parkour 2025, Van den Berghe NeurIPS 2025); we document why direct PPO fails
  (crouch/stand-still optima) and then earn the "RL-trained" label with an RL fine-tune.*
- Drop any "first" claims. "First spiking Go2" is a platform claim only (Jiang et al. 2023
  did A1, Cassie, MIT Humanoid).

---

## 3. Methodology audit (our own work)

Ranked by how much each issue could change a conclusion.

| # | issue | evidence | consequence | fix | status |
|---|---|---|---|---|---|
| 1 | **One trained network for every comparison.** M5, D16–D20 all load `assets/snn_seeds/snn_seed0.pt`; the "10 seeds" vary only controller RNG and map layouts. | `scripts/m5_full_comparison.py:27`, `eprop_rigor2.py:31` | conclusions are about *one network*, not *the method*; training-seed variance never sampled | P1 uses all three trained ALIF nets | **running** |
| 2 | **Paired design analysed as unpaired.** All controllers see identical layouts (`env.reset(seed=seed*100+ep)`), but Welch tests were used. | re-analysis of `archive/D1_eprop/raw_success_rates.csv`: e-prop vs frozen at 0.20: Welch p=0.077 → **paired p=0.024**; e-prop vs R-STDP: p=0.019 → 0.013 | power thrown away; e-prop's effect was closer to significance than reported (Holm over 4: 0.072 / 0.052 — still not significant) | P1 uses paired tests, Wilcoxon, cluster bootstrap, GEE | **running** |
| 3 | **Sample size not planned; MDE never stated.** | per-row MDE 4–16 pts (`fig_evidence_forest.png`). ~7 pts of the per-seed SD is pure binomial noise from 30 episodes | "not significant" was over-read as "no effect" on the noisy shifts (ice, sand, goal drift); on dropout/range the CIs *do* rule out large gains | P1: 120 paired units → MDE ≈ 3–4 pts; TOST ±5 pts lets a null be stated positively | **running** |
| 4 | **No per-episode logs** → the most direct test of *learning* (does success rise over the adaptation block?) was never possible. | only per-seed means saved | the plastic controllers were judged on *average* performance during learning, which dilutes late learning | P1 logs every episode; difference-in-differences (late − early, vs frozen) + GEE slope | **running** |
| 5 | **"Recovery time" metric is confounded with success level.** `shift_taxonomy.py:88` = first episode where the 5-ep rolling success ≥ 0.30 (absolute) — a controller that is simply better crosses earlier without learning anything. It also differs from `metrics.recovery_time` (relative to the pre-shift baseline). | sensor_bias table: R-STDP "recovers" in 6.1 vs 14.6 eps (p=0.034) while success differs by only 3.6 pts | the one "significant" recovery-time result is not evidence of learning | replace with the learning-curve DiD of #4; drop the absolute threshold | fixed in P1 analysis |
| 6 | **Energy model omits memory access; MLP baseline is fp32.** | Lemaire 2022 (memory ≈ 99% of energy), Dampfhoffer 2023, Yan 2024, NeuroBench 2025 | an int8 MAC (0.23 pJ) is cheaper than the fp32 AC (0.9 pJ) the SNN was charged; the 2.4× may shrink or invert | E1: memory (sized SRAM, DRAM bound), int8/int16, state in SRAM vs registers, T sweep, NeuroBench metrics, int8 closed-loop check | **running** |
| 7 | **Dynamic obstacles dominate failures.** 70–73% of collisions are with moving obstacles (D18 audit) regardless of shift. | `scripts/m5_collision_kind_audit.py` | adaptation to a *sensor* shift is measured through a noise floor set by an unrelated failure mode | run adaptation studies on the custom static map too; report failure composition (P1 does) | partly (custom map exists) |
| 8 | **Weak base policy** (41% success, teacher 62%). | M2/M3 | floor effects: severities had to be tuned so the frozen SNN stays >5% | improve the teacher (velocity-obstacle aware) or RL fine-tune the navigator; optional | open |
| 9 | **Adaptation budget and safe learning rates.** ~30 episodes, η chosen by a "don't break the base task" guardrail | D19 guardrail | the rules were never given a chance to learn fast — but a fast rule that is safe is exactly what meta-learning designs | meta-learned η / rule (Phase B) | open |
| 10 | **Citation error.** arXiv 2310.05022 is Jiang et al., not "Wang/Wu et al."; Zhao/Espino titles slightly off. | abs page checked by two independent searches | factual error in docs, slides, competition report | fixed in `docs/references/`; report/slides left for your OK | partly |

**What the existing nulls can still claim (with 95% CIs, unpaired, n=10):** R-STDP's upper
bound is +0.7 pts at dropout 0.30, +4.0 at dropout 0.20, +1.7 at sensor range — so on those
shifts it is safe to say *R-STDP gives no gain larger than a few points*. On ice (+16.4),
goal drift (+11.4) and sand (+7.0) the experiment simply could not tell.

---

## 4. SOTA update — what changed since the plan was written

Full references and IDs: [`docs/references/sota_review_2026-11.md`](../../docs/references/sota_review_2026-11.md).

**Online adaptation.** The field moved from hand-designed rules to *learned* rules:
FireFly-P (2026, ES-meta-learned ABCD rule on FPGA, Brax Ant/HalfCheetah, unseen goals),
Hebbian Attractor Networks (Dittrich, van Diggelen, Floreano 2026 — OpenAI-ES on a **Go1 in
MuJoCo-MJX**, recovers from perturbations, beats PPO on unseen damage), SMA (Schmidgall &
Hays 2023 — meta-optimised three-factor rule learning RMA's latent online on a quadruped).
Common recipe: small shared rule (tens of parameters), weight normalisation, meta-training
across a perturbation distribution, held-out perturbations at test. Neuron-dynamics
adaptation (Subramoney et al. 2024) explains our ALIF result.

**Spiking locomotion.** Direct PPO of a spiking quadruped actor *has* been done (Jiang et
al. 2023, A1) with multi-stage temporal shrinking (T → 1–3) and auxiliary losses over ~1.5M
iterations. Teacher-guided spiking RL is mainstream (ES-Parkour 2025; Van den Berghe et al.
NeurIPS 2025: early crashes prevent membrane warm-up, fixed by a privileged guide, decaying
BC, an asymmetric critic and scheduled surrogate slopes). Membrane-voltage readouts
(ILC-SAN 2024) and learnable τ + adaptive thresholds (Huebotter 2025) help continuous control.

**Energy.** SynOps-vs-MAC at fp32 is no longer accepted alone. Count memory, compare to a
quantised ANN, report NeuroBench algorithm metrics, and state results as analytical estimates.

**Statistics.** Training seed = replicate; paired episodes; power analysis; TOST/ROPE for
nulls; rliable-style intervals (Agarwal et al. 2021).

**Hardware.** On-chip learning FPGA designs put forward + learning in PL (FireFly-P,
Spiker-LL on the *same Zynq-7020*, ReckOn-SoC). A 256-neuron e-prop core already fills ~80%
of a Zynq-7020, so our 1,088-neuron network must be time-multiplexed.

---

## 5. Does the FPGA idea still hold?

**Yes — but the chapter's question changes.**

| original plan | problem | revised plan |
|---|---|---|
| ARM runs the SNN forward pass, PL does the R-STDP update | the update needs every tick's spikes and weights; splitting forces per-decision weight sync or stale weights; no recent design does it | whole SNN (forward + plasticity) in PL as a time-multiplexed event-driven core; ARM does UDP I/O, reward/third factor, logging |
| H3 "the FPGA accelerates learning" | at 10–50 Hz decisions nothing is speed-limited (~0.1–0.3 ms on the A9) | H3a measured *dynamic* energy per decision ≥10× below event-driven A9 code; H3b event-driven vs dense update ≥5× (tests the 15.5 vs 0.75 µJ estimate); H3c fixed-point PL matches float success within X% in HIL; H3d ≤5 ms added loop latency; H3e (expected negative) board static power dominates system energy |
| plasticity = R-STDP | R-STDP gives no gain | plasticity engine runs the **meta-learned ABCD rule**; R-STDP is a special case of the same datapath (FireFly-P precedent) |
| energy from Horowitz tables | estimates only | INA226/INA228 on the DC input, ≥1 kHz, back-to-back decisions, minus idle; cross-check with SAIF-driven Vivado power. Arty Z7 has no on-board rail sensing |
| "memristor-inspired" synapse | thin literature | bounded, stochastic-rounding (LFSR) synapse with a device-fitted update curve; the **Antonakopoulos group at Patras** has published FPGA PCM emulators validated on chip data (arXiv 2004.03073, 2510.08257) — the natural collaborator |
| real Go2 with the FPGA on board | `unitree_sdk2` ships aarch64/x86_64 binaries only; Zynq-7000 is ARMv7 | HIL with MuJoCo over UDP is the deliverable; on-robot = bridge through the Go2 EDU Jetson, future work |

**Memory fit (Zynq-7020: 140 BRAM36 ≈ 630 KB):** 332,288 synapses at int8 = 332 KB;
eligibility traces only for the plastic layers (input 37k + readout 33k = 70k at int8 =
70 KB). Fits with ~35% BRAM spare. At 16-bit weights it does not fit — int8 is mandatory,
which E1b checks for closed-loop success.

**Toolflow for a student with HDL experience:** Vitis HLS (ap_fixed, AXI-Stream + AXI-Lite →
free PYNQ drivers) for the first working core; hand-written SystemVerilog only for the
LFSR/stochastic synapse unit; a bit-exact Python fixed-point golden model with cocotb/C-sim
tests. **Effort ≈ 10–14 weeks** (fixed-point study 2, HLS core + DMA 4–5, UDP HIL 2, power rig
2, synapse unit +3).

---

## 6. Plan — what to implement next (ranked)

Every item archives an md record + small GIFs under `archive/<milestone>/` and a decision
entry in `docs/references/sota_decisions.md`, per the documentation practice.

### Phase A — repair the evidence (this week; running now)
| id | what | exit criterion | status |
|---|---|---|---|
| **P1** | powered, paired re-test: Frozen / R-STDP / e-prop × 3 trained nets × 40 seeds × 30 eps, dropout 0.20 and sensor bias 3.0; per-episode CSV | paired effect with CI, TOST ±5, learning-curve DiD, GEE slope, failure composition, MDE ≤ 4 pts | running (`scripts/powered_retest.py`, `powered_analysis.py`) |
| **E1** | energy model v2: memory + precision + T + NeuroBench metrics; int8 closed-loop check | MLP/SNN ratio under 7 accounting scenarios; int8 keeps success | running (`src/nmc/eval/energy_v2.py`, `scripts/energy_v2.py`, `quant_check.py`) |
| A3 | citation fixes in slides/report | Jiang et al. everywhere | docs fixed; report/slides await your OK |

### Phase B — the headline science (≈ 4–6 weeks)
| id | what | why | exit criterion |
|---|---|---|---|
| **M11** | **Domain-randomised frozen ALIF** ("in-context" control): retrain the navigator on a mixture of shifts (masked/perturbed DAgger data, as in the ceiling test), hold out whole shift types | mandatory control — without it any plasticity gain can be "just training on shifts"; also extends the one positive result (ALIF) | held-out-shift success vs frozen baseline and ceiling, paired, P1 protocol |
| **M10** | **Meta-learned three-factor plasticity** (ES): plastic input+readout layers, Δw = η·m·(A·e_pre·e_post + B·e_pre + C·e_post + D) with traces, modulator m = learned mix of [reward, TD error, progress, min-LiDAR], decay toward W0, per-layer shared params (~20–50). Inner loop: K adaptation episodes under a sampled training shift; objective: late-block success + retention on clean maps. Test on **held-out** shift types and masks. | the field's working recipe; directly targets "signal too weak"; same datapath as the FPGA | significant paired gain over frozen AND over M11 on held-out shifts; recovery reported as % of the ceiling |
| M10b | SMA-style vector third factor (privileged shift latent as target) | attacks credit assignment directly | only if M10 plateaus |
| M12 | navigator base improvement: RL fine-tune (PPO + decaying BC) and/or a dynamic-obstacle-aware teacher; adaptation studies also on the static custom map | lifts the floor, removes the dynamic-obstacle confound | base success ≥ 55% |

Compute estimate for M10 on this laptop (CPU MuJoCo, measured ~5 s per 60 s episode,
16 workers): population 32 × 150 generations × 6 shortened episodes ≈ 29k episodes ≈ 3–6 h
per meta-training run. Feasible without porting to MJX.

### Phase C — locomotion (≈ 2–3 weeks)
| id | what | exit criterion |
|---|---|---|
| L7 | PPO fine-tune of the distilled walker **with** decaying BC/DAgger loss, asymmetric privileged MLP critic, scheduled surrogate slope (Van den Berghe 2025); membrane-voltage readout option (ILC-SAN) | walks with RL-improved reward ≥ teacher, verified by video, no crouch |
| L8 | temporal shrinking T 5 → 3 → 1 (Jiang et al. 2023), energy v2 recomputed | energy ratio with memory + int8 at the smallest T that still walks |
| L9 | (only if M10 works) meta-learned plasticity for gait adaptation on ice — Hebbian Attractor Network precedent on Go1 | recovery vs frozen walker |

### Phase D — FPGA (≈ 10–14 weeks, see §5)
D1 fixed-point model + quantisation study → D2 HLS SNN core (forward + ABCD plasticity
engine) → D3 UDP HIL with MuJoCo (latency percentiles) → D4 INA228 power rig, H3a–H3e →
D5 memristor-style synapse unit (bounded, LFSR, device-fitted curve).

### Phase E — writing
The archive READMEs + decision log already map onto chapters. The negative results
(H1 hand-designed, H4, direct PPO) get their own chapter framed by the 2024–2026
literature in §4.

---

## 7. Results of the experiments started by this review

*(filled in as they complete — see `archive/P1_powered_retest/` and `archive/E1_energy_v2/`)*

### 7.1 E1 — energy v2 (done 2026-11-18)

* Under fair int8 accounting with SRAM traffic, the SNN navigator is **1.53× cheaper** per
  decision than the int8 MLP (1327 vs 2037 nJ).
* With neuron state kept in registers it is **1.84× cheaper**. If membrane accumulators are
  read-modify-written in SRAM on every SynOp, the SNN is **0.75×**, i.e. *more expensive*.
* The published 10.4× (per op, fp32) must not be quoted as a system claim.
* int8 post-training quantisation doesn't hurt either controller in closed loop (all
  |Δ| ≤ 3.7 pts, n.s.).
* T = 20 state updates dominate the SNN's cost → **M13** (T = 5/10 retrain) launched on GPU.
* Details: `archive/E1_energy_v2/README.md`.

### 7.2 P1 — powered paired re-test, sensor dropout 0.20 (done 2026-11-25)

120 paired units (3 nets × 40 seeds) × 30 episodes; MDE 2.8 pts.

* **R-STDP** +0.5 pts [−1.0, +1.9]: **equivalent to frozen** (TOST ±5).
* **e-prop** **+10.1 pts** [+8.4, +11.9], p < 1e-10, on all 3 nets.
* The e-prop gain is present from episode 0 and does not grow across episodes
  (DiD +3.5, p = 0.11).
* Forward-pass equivalence with the frozen network was verified, so the gain comes from the
  updates.
* Mechanism controls are queued: shuffled TD, per-episode reset, no-fault, readout-only.
* Details: `archive/P1_powered_retest/README.md`.

### 7.3 T1 — teacher v2 (done 2026-11-25)

* The MPC teacher with exact obstacle prediction reaches the goal in **98%** of episodes,
  vs **72%** for A* (paired, 100 episodes; discordant pairs 27 vs 1; p = 2e-7).
* T2 students trained on it, evaluated under sensor faults (150 paired episodes):

  | student | success |
  |---|---|
  | old MLP (A* teacher) | 43% |
  | old SNN (A* teacher) | 40% |
  | new MLP, DAgger round 3 | 65% |
  | new MLP, round 3 + ON/OFF motion channels | **70%** |

  | new MLP, round 9 + motion | **81%** |
  | new SNN (direct input + membrane readout, 3 seeds, any T from 20 to 1) | **≈ 73%** |

* Details: `archive/T1_teacher_v2/README.md`, `archive/T2_student_v2/` (+ `carry/`).

### 7.4 P1 mechanism controls (done 2026-11-25)

* **TD-shuffled e-prop = frozen**: +0.2 pts, TOST-equivalent. The gain is credit assignment,
  not update noise.
* **e-prop reset at every episode end keeps +6.4 of the +10.1 pts**: about two thirds of
  the gain is within-episode adaptation. (Erratum: the dropout starts at 0.5 s on beams
  8–13, not at 8 s; see the P1 README.)
* **No fault: e-prop +2.0 pts [−0.9, +5.0], equivalent to frozen.** On the same units the
  fault-minus-no-fault difference is +7.6 [+4.0, +11.2], so the gain is fault-specific.
* **Sensor bias 3.0** (60 units): R-STDP −0.2 and e-prop −2.8 [−5.1, −0.6], both equivalent to
  frozen within ±5. The e-prop gain is specific to dropout and does not transfer to a
  distance offset.
* Details: `archive/P1_powered_retest/README.md`.
