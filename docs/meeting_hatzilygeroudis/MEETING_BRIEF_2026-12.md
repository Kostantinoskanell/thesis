# Meeting brief — Prof. Hatzilygeroudis (December 2026)

*Prepared 2026-12-08 from the archives, after an independent audit of Track 3. Every number below
was verified against the raw data (archive paths in brackets). The two audit controls (X1, X2) are done and included.*

---

## 1. The thesis in three sentences

A Unitree Go2 quadruped is controlled end to end by spiking neural networks: an SNN navigator (LiDAR
events → 4 discrete actions) on top of a spiking walker (commands → joint targets), with the goal of
running the stack on neuromorphic-style hardware (FPGA) at low energy. The research question was
whether **online on-chip adaptation** (synaptic plasticity, homeostasis, or learned adaptation
without weight writes) lets the robot cope with faults and shifts it was not trained for. Every
claim is tested pre-registered, paired, with Holm correction and equivalence tests (TOST) for nulls.

## 2. What is solid (verified)

| Result | Number | Source |
|---|---|---|
| SNN v2 navigator, nominal success | ≈ 80–82 % | `archive/E4_world_shifts`, `archive/BL_deadlock_baselines` |
| Spiking walker energy | 26 nJ/step, ≈ 43× below the MLP teacher (4.8× below a size-matched int8 MLP) | `archive/L9_mujoco_spiking_walker` |
| Full spiking stack (navigator + walker) | 59 vs 170 µJ/m (−65 % energy), but −5.9 [−7.4, −4.3] pts success vs the teacher walker | `archive/LC_full_stack` (D33) |
| e-prop under sensor dropout | +10.2 pts; survives the deadlock control (e-prop − escape reflex +8.8 [+7.1, +10.4]) | `archive/P1_powered_retest`, `archive/BL_deadlock_baselines` |
| Memristive devices: accumulate-then-write buffer | 16-level devices keep 95 % [70, 125] of the ideal e-prop gain (per-update writes: 24 %) | `archive/DA2_accumulate_write` (D26) |
| FPGA numerics | int8 forward core equivalent to float; plasticity engine bit-exact in C-simulation (no synthesis yet) | `archive/F1_fixed_point`, `archive/F2_plasticity_engine` |

## 3. What did not work (also results — honestly reported)

* **Synaptic plasticity does not adapt to unseen shifts.** Meta-learned rule on a held-out shift
  family: its +3.4 gain is reward-independent (shuffled-reward twin equal) and it is below the frozen
  net (E7, E7b; D39). Body shifts: 0/28 gains (E2b). World shifts: no arm helps (E4).
  Walker weak leg: online rules hurt, domain-randomised training helps (−15.8 pts task failure) (L-B).
* **Homeostasis is protective, not adaptive.** The D30 gate and D34 integral term never harm (TOST on
  all body shifts) but only D34 gains, on steer_bias (+12.9), at a latency cost (S5, E2b).
* **Main failure mode = moving obstacles.** 72–96 % of those collisions are avoidable by the navigator's
  own teacher (AV); near collisions the SNN student agrees with the teacher on only 45 % of decisions
  vs an 89 % ceiling; three attempts to close this (motion input, fidelity recipes, label fix) fell short
  (M12p/f/g; D40).
* **Walker gap.** Matching the teacher's speed explains about ⅓ of the −5.9; fixing turn rate alone
  does not help (L-C3, L-C4).

**Proposed framing (needs your opinion):** *online synaptic plasticity is at best a safety layer;
headroom exists (offline ceilings +7 to +50 pts) but local rules do not reach it.* This is a negative
but well-controlled result.

## 4. Track 3 (RTMA / L-RTMA) — adaptation **without weight writes**

**Idea.** Instead of changing weights, a small spiking estimator reads "reafference" (prediction
errors of the robot's own sensors and joints) and outputs a shift estimate, which drives
hand-designed corrections (LiDAR un-rotation, threshold trim, torque compensation). This is closer to
RMA (Kumar et al. 2021) than to plasticity.

**What holds after audit:**
* Navigation: ReS-RMA-v2 gains +15.5 pts mean over 13 shift conditions vs frozen (60 units;
  Holm-significant on 11/13, all 3 nets), with **no privileged information at test time**.
* Simulated int8 weights + 24-bit state are equivalent to float within ±5 pts.
* Locomotion: estimator + torque compensation strongly cuts weak-leg failures on the walkers used
  (e.g. front-left leg at 50 %: 80 % → 21 % task failure).

**What was corrected (do not present the old claims):**
* "Beats the CNN baseline on 13/14": numerically ahead on 11, **none significant**; and the CNN was
  trained with a smaller budget, so the comparison is not fair yet.
* "Beats D34 by up to +30.8" and "D34 crashes on latency": the D34 used there was **not the locked D34**.
  Re-baselined (X1): the variant does crash (−11.6), but the locked D34 costs only −2.9 (n.s.) on latency
  and gains +14.2 on steer_pos. Against the locked D34, ReS-RMA-v2 still wins clearly on yaw shifts
  (+21 to +33) and moderately on latency (≈ +12); indirect, cross-platform comparison.
* "INT8 passes TOST ±2": pseudo-replicated; with correct units it passes only ±5.
* "Unseen/zero-shot": the test shifts are new combinations and magnitudes of the three trained shift
  families, not new kinds of shift.
* Locomotion gains act only through a hand-designed torque compensator. Control X2 on the archived
  walkers: a one-line hand-made estimator driving the same compensator cuts task failure by −18.6 pts
  (77 % of the oracle gain), a constant boost gets 64 %, and the spiking adapter got 65 % in D43
  (indirect comparison). **So the locomotion gain is the compensator's; the spiking estimator's extra
  value is not shown** (possible exception: ice, where the heuristic fails). The base walkers were weaker than the
  archived walker (falls 68.8 % vs 32.2 % on the same fault), which inflates the effect sizes.
* Push recovery with the vestibular reflex is **exploratory** (designed after seeing results, same
  seeds); overall it is below the teacher (44 % vs 49 %), not equal.
* Energy ratios vs CNN are analytic estimates (≈3× with a streaming CNN, not 13×); no synthesis.
* Track 3 ran on another PC with MuJoCo 3.10.0 (project pin 3.17.0): comparisons with older
  experiments are cross-platform.

## 5. FPGA status

* Done: int8 forward core (F1), plasticity engine HLS + one RTL lane, bit-exact in C-simulation and
  Verilator (F2). Resource numbers are **estimates**.
* Not done: Vivado synthesis / place-and-route (possible **without a board** on the free licence),
  hardware-in-the-loop, power measurement (needs a board + INA228 rig).
* Fit (estimate): navigator + adapter ≈ 91 BRAM36 → fits a Zynq-7020 (140); the full two-layer stack
  ≈ 148 BRAM36 → does **not** fit a 7020; fits Ultra96-V2 (ZU3EG, 216 BRAM36).

## 6. Likely questions — short honest answers

1. **"Is RTMA still plasticity?"** No: it is learned *state* adaptation with frozen weights (an
   offline-trained estimator + designed corrections). It is our answer to plasticity failing.
2. **"What is new vs RMA (Kumar 2021) / SMA (Schmidgall 2023)?"** A spiking, zero-write estimator on
   reafference signals, int8-ready, and a controlled comparison against synaptic plasticity on the
   same robot. Not the RMA idea itself.
3. **"How much does the SNN do vs the hand-designed parts?"** In navigation: a lot (no simple
   estimator baseline yet, but large yaw gains). In locomotion: X2 shows a hand-made estimator does as
   well, so the honest claim is the compensator, plus a spiking estimator that is int8-ready.
4. **"Sample sizes?"** 3 trained networks/walkers, 60–120 paired units per cell; many smaller effects
   (< 7–10 pts) are below detection power.
5. **"Why no FPGA synthesis yet?"** Prioritised simulation results; synthesis needs no board — propose
   doing it next (see §7).
6. **"Real robot?"** The Go2's Sport Mode replaces our walker; running our walker needs the low-level
   SDK (deferred). The navigator alone could run on the real robot.

## 7. Questions to ask the professor (decisions)

1. Accept the negative plasticity result + "safety layer" framing as the main thesis line, with
   Track 3 as the constructive answer?
2. Scope for the remaining time: (a) FPGA synthesis of the navigator + adapter (no board needed),
   (b) fair CNN baseline + same-walker spiking-vs-heuristic test for Track 3, (c) the moving-obstacle gap (M12) — which first?
3. Is buying/borrowing a board (Ultra96-V2 or KV260 + INA228) realistic, or should the thesis stop at
   synthesis reports?
4. Thesis length and language; deadline.

## 8. What to show (2–3 minutes)

* `archive/AV_avoidability/gifs/crowd_G1_seed53000_ep0.gif` — the teacher threads movers, the SNN is hit
  (the main open problem).
* `archive/BL_deadlock_baselines/gifs/e1_U116_net0_seed31004_ep0.gif` — why controls matter (a trivial
  escape reflex explains much of an "adaptation" gain).
* One Track 3 navigation GIF from `archive/RTMA_v2_heavy/gifs/` — say it is a best-case example.
* Avoid the full-journey video's numeric claims until the slides are corrected.
