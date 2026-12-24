# Thesis diary — the short version (Jul – Dec 2026)

One page. The full day-by-day diary is `docs/THESIS_DIARY.md`; every number below comes from
the audited archives (after the 2026-12-08 audit and X1/X2). Video companion (not in git):
`media/thesis_journey_short.mp4` (2 min, rebuild with `scripts/make_short_journey_video.py`).

## July — platform and a spiking walker
- **17 Jul.** Repo, MuJoCo Go2 with full dynamics, PPO velocity walker (200M steps); MLP
  navigator via DAgger.
- **18 Jul.** First ALIF spiking navigator (41 %, 1.4 % firing). R-STDP pilot looked like a
  "GO" (7 → 30 %), a result that later turned out to be luck.
- **21–24 Jul.** Spiking locomotion. Direct PPO gave a belly-flop, caught only by watching the
  video. Distillation + DAgger walks. Firing penalty + T = 5 → 1.04× cheaper than the MLP.
  Crouch and dragging-leg fixed at the teacher.

## September — rigour kills the easy story
- **M5 (10 seeds, Holm):** R-STDP does not beat the frozen SNN. e-prop is null too. The ALIF
  neuron, not plasticity, gave the robustness. **0 of 6** shift types show a plasticity gain.
- Energy: navigator SNN 10.4× (SynOps) / 2.4× (full) cheaper than the MLP. H4 refuted.
- AI-Hub competition deliverables.

## November — methodology upgrade, SNN v2, devices, FPGA groundwork
- **R1 review** (18 Nov): energy v2, domain-randomised baselines, meta-ES.
- **T1 teacher** (25 Nov): velocity-aware MPC, 98/100.
- **P1 powered controls:** e-prop **+10.1** under dropout on the older nets; it is credit
  assignment (TD-shuffle +0.2).
- **SNN v2** (26 Nov): **80.9 %** (MLP 81.3 %) at **881 nJ/decision**.
- **P2/P3** (26–27 Nov): on SNN v2, e-prop / R-STDP do nothing on any shift. Threshold
  adaptation: traps +19.9, latency +3.5, steer bias −25.8. Later controls showed about 60 % of
  the trap gain is deadlock escape.
- **Weekend 1** (27–28 Nov):
  - S4′ gate keeps the trap gain and removes the steer-bias harm.
  - F1: int8 SNN v2 equals float in closed loop (−0.4); int8 rounding silently freezes plasticity.
  - D-A grid: 32-level devices keep ~91 % of the e-prop gain, 16-level ~24 %.
  - L9: MuJoCo spiking walker, **0/420 falls, 26.3 nJ/step**.
  - P4: DR-frozen and best-case ceilings close phase 1.

## December — audit, the classical walls, and spiking RMA
- **Weekend 2** (3–4 Dec):
  - L-C full spiking stack: −65 % energy per metre, but −5.9 pts success.
  - F2: HLS plasticity engine, bit-exact over 12,781 decisions in C-sim.
  - AU audit: 0 implementation bugs; the interpretation was tightened.
  - S5 integral threshold: steer bias +12.9.
  - D-A2: accumulate-then-write rescues 16-level devices (~95 %).
  - Nulls everywhere else: E7/E7b (meta-ES), E2b (body), E4 (world), L-B (weak leg).
  - Moving-obstacle collisions are mostly avoidable: a student–teacher imitation gap (AV, M12).
- **Track 3** (4–5 Dec), freeze the weights and estimate the shift instead:
  - ReS-RMA-v2: +15.5 pts mean over 13 navigation shifts.
  - L-RTMA: −19 pts weak-leg task failure.
  - VSR push reflex: exploratory.
- **8 Dec**, audit + X1/X2:
  - The "D34 crash" was a wrong comparator (locked D34 −2.9, n.s.).
  - In locomotion a one-line heuristic gets **77 %** of the oracle gain and a fixed stiffness
    boost 64 %, so the credit goes to the hand-designed compensator.
- **10 Dec** (this review), see below.
- **10 Dec**, X3 (navigation X2, pre-registered, 13,440 new episodes, D42 rows reused after
  a bit-exact check):
  - A training-free heuristic estimator driving the same pathways gets **+14.6** (mean of 13
    shifts) vs ReS-RMA-v2's **+15.5**. The difference, +1.0 [−2.4, +4.3], is equivalent
    within ±5.
  - Oracle estimate through the pathways alone: +19.0 (104 % of Oracle-TM).
  - Trained spiking threshold-manifold signal with both pathways off: **+2.1**.
  - So, as in locomotion, the navigation gains come mainly from the hand-designed Pathways A
    and B. The spiking estimator may add something only on command latency (+7.9, n.s.).
  - On the nominal (no-shift) condition the heuristic is −2.9 and not shown equivalent
    (inconclusive).
- **12–13 Dec**, V3 closed-loop ReS-RMA (I6) + safety trigger (I4), pre-registered:
  - Integrating the yaw estimate from the *post-correction* residual lifts out-of-range LiDAR yaw
    (±60°, +75°, flips) from 43.1 % to **62.2 %** for the spiking adapter (+19.2) and 56.2 → 61.0 % for
    the heuristic (+4.8). Spiking and heuristic closed loops are equivalent within ±5.
  - Cost: −2 to −3 pts on the D42 suite and −5.0 on the no-shift case (no leak; steer bias read as
    yaw), so the pre-registered no-harm test fails.
  - Safety trigger: AUROC 0.77 / 0.69, below the 0.85 target; safe mode cuts collisions on unfixable
    faults by 5–10 pts at almost no success cost.
- **13 Dec**, F3 first real FPGA synthesis (Vitis HLS 2026.1, no board): SNN v2 inference fits a Zynq-7020
  at 100 MHz after place-and-route, 173 µs per decision, still bit-exact. The on-chip learning engine (F2)
  does not fit the 7020 (DSP 169 %, LUT 222 %); it fits a KV260 at ≈186 MHz. Hand estimates were 3–10× low
  on DSP/LUT.
- **13 Dec**, F4 narrow integer types (still bit-exact, 0 overflows in the range proof): the on-chip learning
  system now **fits a Zynq-7020** after place-and-route at 100 MHz (BRAM 92 %, DSP 60 %, LUT 48 %) and meets
  200 MHz on a KV260. One learning decision ≈1.1 ms; inference shrank to 7.1k LUT / 25 DSP.
- **13 Dec**, F5 spiking walker + locomotion adapter on FPGA: the integer-only walker still walks (3/216 falls vs
  float 4/216) and is bit-exact in hardware; it needs only 2 DSP and 34.5 BRAM36 (42 µs/step). The adapter is 3 DSP
  (not 0) and 10.5 BRAM36. Whole inference stack just fits a 7020 on paper (139/140 BRAM); with learning it needs a
  ZU3EG or KV260.
- **13 Dec**, V3.1 gated closed loop + safety v2 (pre-registered, all fresh seeds): a leaky integrator keeps the
  out-of-range yaw gain (+15.2 for the spiking loop) and removes the cost on the regular shifts. The heuristic loop
  is now harmless on the no-shift case; the spiking loop still loses ≈4 pts there. Spiking ≈ heuristic again.
  Safety v2 detects unfixable faults with AUROC 0.92 (heuristic) / 0.85 (spiking) at ≈2 % false alarms and cuts
  their collisions by 11–12 pts; stopping beats evading.
- **14 Dec**, I3 dead-leg feasibility (criterion fixed before running): **failed.** With a rear leg at 35 % strength or less, no controller walks. Pushing harder on the weak leg (heuristic or perfect knowledge) does nothing once the motor saturates. Shifting the posture of the three healthy legs stops the falls (83 → 7 %) but the robot only stands or steps in place, which our success metric wrongly counted as half-success (logged as a metric loophole). A residual MLP and a PPO retrain with the dead leg did not get past standing either. The cross-leg adapter idea (I3) is parked.
- **14–15 Dec**, T1 terrain walker (test plan locked before the final run): **the spiking walker works on rough ground and stairs.** A normal teacher learned the terrain in Isaac Lab. The first spiking students (PopSAN-style) fell in about two thirds of episodes. A redesigned spiking network (sensor values in as currents, actions read from membrane voltage, a small spiking height-map encoder, no memory carried between decisions) copied the teacher almost as precisely as a normal network. On fresh seeds it climbs 10 cm stairs 96/96 times, never falls on rough ground or slopes, walks down 25 cm stairs, and matches the teacher's limits on every terrain family, at 329 nJ per step (int8 normal student 528). It fails 20 cm stairs and 20 cm gaps, like the teacher. Longer RL fine-tuning made it worse, and the spiking RMA adapter learned nothing (its terrain code collapsed). Videos confirm real climbing.
- **15 Dec**, checks before the meeting. The terrain walker follows forward, backward and sideways commands like its teacher and almost never falls, but it turns less than asked (T1C). Its true 8-bit integer version walks the same as the float one except on 15 cm stairs (within chance). A fair energy comparison shows spiking sparsity makes it 3× cheaper than the same network run densely. **Under the spiking navigator in MuJoCo (LC5) it reaches the goal 80.8 % of the time, level with the normal teacher walker (81.8 %)**, closing the walker gap that every L9 stack had. It also walks with a weakened leg, but not on ice.

## 16–17 December — seven follow-ups, audited on 24 December

- **Memristor walker (P5):** the terrain walker collapses on memristor-like weights, and a short retraining fixes that (0 of 64 falls at 16 levels). The audit found the price: over 10 s it falls far more on 15 cm stairs (12 of 16 runs, original 0 of 16).
- **4-bit FPGA core:** 40 memory blocks instead of 68.5, timing met, identical to the software.
- **Plasticity (I7, I7v2):** learning rules beat a frozen net but lose to a simple state adapter (I7) or exactly tie a 4-entry table (I7v2).
- **Forecaster (I11v2, I11v3):** ties a dense CNN on the alarm for about 11× less estimated energy. Feeding the alarm to the navigator made it worse overall (−9.4).
- **Quieter adapter (V3.2):** silent when healthy, but it stops correcting large twists. V3.1 stays.
- **Dead leg (I3v2):** walks further, falls more. Exploratory only.
- **Lesson:** every number reproduced; several conclusions did not. Check the claim, not only the table.

## Review 10 Dec — what to improve next
1. **[DONE → X3, see above: the pathways carry the gain.]** **Navigation needs its own X2.** ReS-RMA-v2 also acts through hand-designed paths: LiDAR
   un-rotation by the estimated yaw (`RTMAController.act`, "Pathway A") and a Jacobian
   threshold trim for steering ("Pathway B"). The reafference extractor already computes
   hand-crafted estimates of each shift:
   - `b_hat_w`, a running steering-bias estimate;
   - `yaw_ema`, 5-angle warp residuals whose argmin gives the yaw;
   - `lat_ema`, delay hypotheses.

   A heuristic arm feeding these through the same pathways (plus a constant-correction arm)
   would show how much of the +15.5 (and the +24–33 yaw gains) the spiking estimator itself
   earns. Cheap to build (additive), same units as D42.
2. **Fair CNN-RMA:** retrain it with the v2 recipe (D42 reused v1), then repeat the
   spiking-vs-CNN comparison.
3. **Same-platform comparison:** ReS-RMA-v2 vs locked D34 on one PC (X1 was cross-platform).
4. **Same-walker locomotion test:** L-ReS-RMA on the archived L9 walkers, next to X2's heuristic.
5. **FPGA synthesis** (no board needed, but the student must install Vivado and accept its
   licence).
6. **Repo hygiene:** `docs/meeting_hatzilygeroudis/*.mp4` (2.4 + 13.5 MB) were committed and
   pushed, against the no-mp4 rule. The full-journey video also has numeric claims the meeting
   brief says to avoid until corrected. The new short video uses audited numbers.
