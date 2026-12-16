# Idea bucket

New leads go here before they become experiments. Each idea has a reviewed status, a check of its
claims against the archive, the controls it needs so it doesn't repeat the X2/X3 trap, a rough cost,
and a verdict.

**Before an idea leaves the bucket:**
- write a pre-registration (hypotheses, primary metric, controls, seeds, decision rule);
- open an `archive/<ID>_<name>/` folder;
- add a ROADMAP row;
- move the idea's status here to `→ archive/...`.

**Status values:** `new` (not reviewed) · `reviewed` · `next` (chosen to run next) · `running` ·
`done → archive/...` · `parked` (good, not now) · `dropped` (with reason).

**Standing lesson for every idea (X2, X3):** the spiking adapters' gains in locomotion and navigation
are carried mostly by hand-designed compensation pathways. A training-free heuristic through the same
pathways is equivalent within ±5 pts in navigation (X3: +14.6 vs +15.5), and in locomotion a one-line
heuristic gets 77% of the oracle gain (X2). Any idea that credits the spiking estimator must include
a matched heuristic/hand-crafted control.

---

## Summary

| # | Idea | Added | Status | Priority | Cost |
|---|---|---|---|---|---|
| I1 | Clock-gate the adapter when healthy | 2026-12-12 | reviewed | 2 (merge with I2) | days (FPGA) |
| I2 | 0-DSP shift-add bipolar spiking adapter | 2026-12-12 | reviewed | 2 | a few days (retrain + FPGA) |
| I3 | Cross-leg weight redistribution (3-legged limp) | 2026-12-12 | parked (feasibility FAIL, archive/I3_dead_leg) | – | several days, GPU |
| I4 | Reafference residual as an on-chip safety/anomaly trigger | 2026-12-12 | done → archive/V3_closed_loop_rma (stage 4) | **1** | 1–2 days, CPU |
| I5 | FPGA driving the real lab Go2 (Sport Mode) with physical switches | 2026-12-12 | parked | 4 (needs board + supervisor OK) | 1–2 weeks |
| I6 | v3: closed-loop predictive-coding RMA (post-correction error, integrate to zero) | 2026-12-12 | done → archive/V3_closed_loop_rma | **1 (with I4)** | 2–4 days, CPU |
| I7 | v3: climbing-fiber error-gated plasticity (CF-Re-SMA) | 2026-12-12 | reviewed | 3 (only after I6) | 2–3 days, CPU |
| I8 | Realizable-teacher diagnostic: observable-velocity MPC for moving obstacles | 2026-12-15 | done → archive/I8_observable_velocity_mpc (CONTINUE: H1 3/4) | 1 | 1–2 days, CPU |
| I9 | Diagnose S_star yaw wobble vs classical fixes (EMA, yaw PI) | 2026-12-15 | run by user request, done 2026-12-16: cause = per-step spike jitter on hip-abduction outputs; EMA / PI / carry do not fix the wobble (PI fixes under-turn, 8/26 C1) | `archive/I9_yaw_wobble/` | hours (analysis) + ~1 day GPU |
| I10 | Activity-annotated (SAIF) FPGA power: spiking vs dense twin, gated vs clock-driven | 2026-12-15 | done → archive/I10_activity_power (SURVIVES: 4.50x) | – | 2–3 days, CPU (Vivado) |
| I11 | Learned spiking future-range forecaster vs persistence/Kalman | 2026-12-15 | done → archive/I11_spiking_range_forecaster (offline bar NOT met: −10.4 % vs disc tracker, bar 15 %; closed loop not run) | – | ~6 h CPU |

---

## I1 — Hardware wake-on-reafference clock-gating

**Idea.** A tiny always-on reafference watchdog (< 100 LUTs) clock-gates the adaptation accelerator
(BUFGCE / clock enable) while the reafference error is inside the healthy deadband. Measure board
power with an INA228/INA260 during a HIL run where a shift hits at t = 3 s, to show a measured mW step.
Argument: a streaming CNN-RMA must run every tick, a gated spiking adapter can sleep.

**Claim check:**
- "Wakes up 2.8×" exists: 2.81× is the adapter firing rate, 10.4% nominal vs 29.2% shifted
  (archive/RTMA_v2_heavy). That is neuron activity, so the adapter is **not silent** when healthy.
- Adapter energy is ≈9.54 nJ/decision (analytic). At 25 Hz that is ≈0.24 µW, against a board at
  ≈1.5–2 W dominated by the ARM PS. **A board-level INA sensor cannot see the compute step.**
  What gating would save is the clock-tree/idle power of the gated region (maybe a few mW).
  Measuring that needs a sensor on the PL VCCINT rail.
- If the adapter is gated while healthy, the always-on part must detect the onset. That part is
  the reafference extractor, essentially the X3 heuristic estimator, which X3 shows corrects about
  as well on its own. Reviewer question: "why wake the SNN at all?"

**Needed controls:** the same gating applied to the heuristic estimator and to a streaming CNN-RMA.
Report power from Vivado `report_power` with SAIF activity (healthy vs shifted, gated vs ungated)
before claiming any measured number.

**v3 update (2026-12-12, item 3).** With I6's closed loop, δ_PC → 0 also once a *steady* fault is
compensated (v2 stays at ≈29 % firing under a steady shift). That fixes the main design catch above:
the gate can sleep under compensated faults too, and the comparator is the same as I4's. The
absolute saving is still sub-µW compute plus clock-tree power. The predictor itself (warp, rotation)
must also be shift-add, or it carries the DSPs.

**I10 evidence 2026-12-16 (`archive/I10_activity_power/`, Vivado SAIF estimate, xc7z020 @ 100 MHz, walker cores
not the adapter).** (a) A running but idle core burns 16.4-16.7 mW of PL dynamic power, almost all of it clock net,
the same for every design. Over a 20 ms (50 Hz) period this adds ~330 uJ, against 9-52 uJ per active step, so it
shrinks the spiking/dense ratio from 4.50x to 1.06x. Clock-gating *between steps* therefore matters more than
anything inside the step. (b) Healthy vs faulted walking traces (ice mu 0.15, weak RL leg x0.6) change the event-driven
core's energy per step by only +1.6% to +2.8% (8.31 -> 8.44 / 8.54 uJ). Spike activity barely moves under these faults,
so gating "on healthy" saves next to nothing; only full sleep between steps saves energy. The F4 navigator/adapter
healthy-vs-faulted SAIF run was not done (its IP has an AXI-Lite control port; see I10 PLAN_A1).

**Verdict:** worth doing as a **Vivado power-estimate study**, merged with I2. Drop the "measured
milliwatt step on the board" claim unless a rail-level sensor is available.

## I2 — 0-DSP shift-add bipolar spiking adapter

**Evidence 2026-12-13 (F5, locomotion adapter as built):** 3 DSP, not 0. Recurrent/readout are add/sub/skip, but the
input layer takes real-valued features (3,072 MACs/step), leaks are not powers of 2, and the extractor has products.
All-LUT multipliers reach 0 DSP at +1.6k LUT and ≈78 MHz. True 0-DSP needs model changes (power-of-2 leaks,
spike-coded inputs) and retraining. See `archive/F5_walker_fpga/`.

**Idea.** The ReS-RMA-v2 spikes are ternary {−1, 0, +1}, so synaptic ops are add/sub/skip.
Constrain leak rates to β = 1 − 2⁻ᵏ (bit-shifts) and readout scales to powers of 2. Result:
an online adapter with 0 DSP48 after synthesis.

**Claim check:**
- The inputs are 32 continuous reafference errors, so the first layer still multiplies. Getting to
  0 DSP needs spike-encoded inputs, e.g. our sigma-delta encoder.
- LiDAR un-rotation (Pathway A) interpolates. It is multiplier-free only if snapped to whole ray
  steps (11.25° for 32 rays) or done with a shift-based interpolation.
- The "F2 e-prop: 126 DSP48, 117 BRAM36" figure is the **whole F2 engine including the forward
  core**, and it is an analytic estimate, not synthesis. "CNN-RMA 16–32 DSP" is hard-coded in
  `scripts/rtma_v2_energy.py`. These are not fair comparators.
- "+15.5 pts shift recovery" cannot be credited to the spiking adapter after X3.

**Needed controls:** retrain the constrained adapter and re-evaluate it on the D42 suite against the
unconstrained adapter and the X3 heuristic, with an equivalence test. Run Vivado synthesis for all
three (constrained SNN, unconstrained SNN, heuristic in HLS).

**I10 note 2026-12-16.** In SAIF power for the walker cores, DSPs are a small share: 0.4-2.1 mW of 51-62 mW for
the spiking cores (BRAM 22-36 mW and the clock net ~17 mW dominate), against 9.8 mW of 89.5 mW in the dense twin. Going
to 0 DSP would therefore save little power. Its value is resources and portability (DSP count), not energy. Gating
weight reads that are not shortened in time (I10 D2b, predicated) saved only 1.6%; skipping cycles (D2) saved 5.8x.

**Verdict:** **good hardware co-design contribution.** Claim: "the adapter adds X LUT / 0 DSP / Y BRAM
(synthesised) and keeps accuracy equivalent to the heuristic." Combine with I1 into one hardware
chapter.

## I3 — Cross-leg weight redistribution (true 3-legged limp)

**Status 2026-12-14: parked.** The 1-day feasibility gate failed (`archive/I3_dead_leg/`): at g ≤ 0.35 no privileged controller walks; cross-leg posture prevents falls but only stands in place. Reopen only with a walker trained from scratch with randomised leg faults (GPU).

**Idea.** Where the weak leg is saturated (weak_RL_0.35, a dead leg, ice + weak leg), boosting that
leg cannot work. A tiny spiking residual uses the 96-neuron reafference state and outputs stance and
posture shifts on the three healthy legs, unloading the broken one and moving the centre of mass
away from it.

**Claim check:**
- Correct. At weak_RL_0.35 (8.4 N·m cap vs 24 N·m) task failure is Frozen 85.4% vs L-Oracle-TM
  86.5% (archive/LRTMA_locomotion). Pathway-A-style compensation does not help there.
- This is a **new training problem** (RL of a posture residual), not an add-on. It may turn out
  that nothing walks at 0.35 or with a dead leg in our simulator.
- Fault-tolerant legged locomotion with damaged limbs is an established line (e.g. Cully et al.,
  Nature 2015). The novelty would be the low-energy spiking implementation and the X2-style control.

**Needed controls:** a **hand-crafted cross-leg control** (fixed diagonal CoM/stance shift sized by
the detected weak leg) and an oracle version. The spiking residual only "wins" if it beats the
hand-crafted shift; otherwise this repeats X2.

**v3 update (2026-12-12, item 4).** Test head-to-head **on the archived L9 walkers** against X2's
Heuristic-A and Constant-A. That fixes D43's weak-walker problem and is the right design. Note:
X2's heuristic harmed ice_0.15 (+3.3 [+0.9, +5.8] task failure), through its yaw-slip channel
misfiring during weak-front-leg sprints. A hand-crafted cross-leg shift is still the required control.

**Gate:** a 1-day feasibility test first. Can oracle + hand-crafted shift walk at weak_RL_0.35 (and
0.0) at all? If not, park the idea.

**Verdict:** **the scientifically right answer to X2**, but expensive and risky. Run it only if the
feasibility gate passes.

## I4 — Residual reafference as an on-chip safety / anomaly trigger

**Idea.** Monitor the post-adaptation residual r_post. For a recognised shift r_post drops, so keep
going. For an unprecedented fault (LiDAR unplugged, 90° flipped sensor, dead motor, tangled leg)
r_post stays high, and the system triggers a safe limp-home / slow-down / sit instead of crashing.
"Adapt inside the manifold; degrade safely outside it."

**Claim check:**
- Fits the earlier safety-gate work (S4′/S4b gate) and Track 3.
- It is classical residual-based **fault detection and isolation (FDI)** in a neuromorphic, low-cost
  implementation. Present it as that, not as a new concept.
- It does not depend on the spiking estimator beating a heuristic, so it survives X2/X3.

**Needed controls and metrics:**
- **Separation:** AUROC of r_post for in-manifold shifts (lidar_yaw 30°, steer_bias, weak_RL 0.6)
  vs out-of-manifold faults (lidar_yaw 90°, LiDAR blackout, dead motor).
- **Closed loop:** with the safe mode on, crashes/falls on out-of-manifold faults go down, and
  false stops on in-manifold shifts and nominal stay low.
- **Control:** a plain threshold on the raw (pre-adaptation) error, and the heuristic-estimator
  residual.

**Verdict:** **do first.** Cheap (1–2 days CPU), honest and narrative-strengthening.

## I5 — FPGA driving the real lab Go2 (Sport Mode) with physical switches

**Idea.** SNN v2 + ReS-RMA-v2-INT8 on the FPGA sends high-level Sport-Mode `Move(vx, vy, vyaw)`
commands to the real Go2. Switch 1 injects a software +30° LiDAR twist or steering bias; Switch 2
toggles the adapter, with an LED lit when it wakes. Film a side-by-side lab video.

**Claim check / risks:**
- **Sim-to-real:** SNN v2 is trained only on MuJoCo LiDAR. The real Go2 LiDAR is very different,
  so real-robot navigation likely needs retraining or a simplified task.
- **Processor:** `unitree_sdk2` ships aarch64/x86_64 only, so a Zynq-7000 (ARMv7) cannot run it.
  Needs a Zynq UltraScale+ board (Ultra96-V2 / KV260) or a PC relay.
- Needs the board (not bought), lab time, and **supervisor permission plus a safety protocol**.
- After X3, the demo shows the compensation pathway working, not that spiking adaptation is
  necessary. Frame it that way.

**Verdict:** **parked.** Great defence demo; raise it with the supervisor. Plan it as a 1–2 week stretch
goal after the board is bought and approved. Not a thesis claim.


## I6 — v3: closed-loop predictive-coding RMA ("ReS-RMA v3")

**Added:** 2026-12-12 · **Status:** done → `archive/V3_closed_loop_rma/` (2026-12-13): closed loop +19.2 on out-of-range yaw for the spiking adapter, equivalent to a closed-loop heuristic; no-harm test failed (−2 to −5 pts). Follow-up V3.1 (2026-12-13, `archive/V3_1_gated_closed_loop/`): leaky gated integrator keeps +15.2 and passes mean-13 non-inferiority; spiking loop still −3.8 on `none`; safety v2 AUROC 0.92 / 0.85. · **Source:** student ("4 innovations of v3", item 1)

**Idea.** Feed the adapter's current estimate ê_{t−1} back into the reafference predictor, so the
error it sees is the **post-correction** error δ_PC = measured − predicted(a_{t−1}, ê_{t−1}). An
integrator keeps moving ê until δ_PC → 0. This can extrapolate beyond the training magnitudes
(yaw 60°, steer 1.2), go quiet once a steady fault is compensated, and give a built-in "cannot fix
this" signal (= I4).

**Claim check against the code (`src/nmc/controllers/rtma.py`):**
- **LiDAR yaw: saturation is real.** The warp predictor tests 5 fixed hypotheses
  (`YAW_PSIS` = −30…+30°), and ê is clipped at `e_clip` 1.3 × 30° = 39°. Yaw 45°/60° are outside the
  grid. Computing the warp residual on the **un-rotated** scan and integrating removes that limit.
  This is the strongest part of the idea. (X3 already hints at it: the heuristic's parabolic-vertex
  yaw beat the SNN on lidar_yaw_45 by +10.)
- **Steering: the measurement is already direct.** `b_hat_w` = EMA of (measured ω − nominal ω of the
  chosen action). Pathway B changes which action is chosen, not the body, so b_hat_w already
  estimates the physical bias and does not "stop short". The limits are elsewhere: the clip
  (1.3 × 0.7 = 0.91), the linear Jacobian trim, and **actuation authority**. The 4 discrete actions
  turn at ±0.9 rad/s, so a bias near or above that cannot be cancelled by any estimator
  (steer_extreme: Frozen 0.4 %, Oracle-TM only 16.2 %). Closing the loop cannot fix an actuation limit.
- **Command latency:** not obviously observable post-correction; expect little.
- **"Kumar's RMA is open-loop" is not accurate.** RMA's adaptation module reads the state–action
  history generated under its own z, so it is implicitly closed-loop. The accurate statement is
  "our v2 extractor computes the yaw residual on the raw scan, against a fixed hypothesis grid".
- **"Silent even while the fault is active"** needs the estimate held in a register/integrator,
  not in spiking activity. Then the integrator does the main work, and the SNN at most shapes the gain.
- **Prior art in the thesis:** S5/D34 (integral threshold term) already closed an integral loop on
  steering (+12.9 on steer_bias). Classical counterparts: integral action / disturbance observers,
  model-reference adaptive control.

**Needed controls (the X3 lesson):**
- **Closed-loop heuristic integrator:** same post-correction residual, plain integrator, no SNN.
- Open-loop v2 (D42 rows) and the X3 open-loop heuristic.
- Oracle.
- Primary test set: **out-of-range magnitudes** (yaw ±45/60°, steer beyond training but within
  actuation authority), plus the D42 suite for non-inferiority and `none` for safety (TOST ±5).

**Honest expectation:** closed loop will very likely beat open loop on large yaw. The closed-loop
heuristic will likely match the closed-loop SNN. That is still a clean, publishable algorithmic
result ("post-correction reafference closes the loop and extrapolates"), independent of spiking.

**Cost:** 2–4 days CPU (predictor change, integrator, gain/stability tuning on screening seeds,
pre-registered eval). Watch for **oscillation**: an integrator acting through loop delay (25 Hz, plus
latency shifts) needs gain limits and a deadband.

**Verdict:** **do, together with I4** (same δ_PC signal feeds the safety trigger). Frame the
contribution as closed-loop reafference compensation, with spiking and heuristic variants compared
honestly.

## I7 — v3: climbing-fiber error-gated plasticity (CF-Re-SMA)

**Added:** 2026-12-12 · **Status:** reviewed · **Source:** student (item 2)

**Idea.** Use δ_PC from I6 as the third factor (cerebellar climbing-fiber signal) for Re-SMA's
512–704 plastic synapses. When δ_PC = 0 plasticity stops (no drift, no unnecessary writes). On a
sign flip the error reverses, so weights re-adapt quickly. Weights can grow to fit unseen gains.

**Claim check:**
- This is the classic **Marr–Albus–Ito cerebellar learning rule / adaptive filter** (Dean & Porrill's
  decorrelation control). Its auto-braking is the standard property of an LMS/delta rule: the update
  is proportional to the error. Strong biological framing, not a new rule. Cite it as such.
- **"Zero drift / zero forgetting / zero writes"** only holds if δ_PC is exactly 0. With sensor noise it
  never is, so a **deadband** is needed (cheap, and the same comparator as I1/I4).
- **"2× faster reversals"** is a prediction, not a measured number. Don't quote it before a run.
- Track record in this thesis: plasticity was null on SNN v2 (P3); Re-SMA-v2 trailed ReS-RMA-v2; and
  in locomotion `L-Re-SMA`'s ê was worse than all-zeros on most conditions (generic stiffening). An
  error-gated rule is the right fix in principle, but the prior is not encouraging.
- **Devices:** online writes on memristive devices need ≥32 levels or accumulate-then-write (D-A, D-A2).
  An error-gated rule reduces writes, which is a real plus there.

**Needed controls:** the I6 closed-loop integrator (a one-parameter LMS is essentially an integrator,
so the plastic net must beat it); I6 frozen-weight v3; shuffled-error control; write counts and the
16/32-level device models from D-A.

**Verdict:** **run only after I6**, and only if I6 leaves a gap (e.g. reversals, gains beyond the
integrator's reach). The best angle is "fewer writes at equal accuracy, device-friendly", not "learns
better".

## I8 — Realizable-teacher diagnostic for moving obstacles ("observable-velocity MPC")

**Added:** 2026-12-15 · **Status:** done → `archive/I8_observable_velocity_mpc/` (PLAN locked 2026-12-16 00:10, 40 fresh eval seeds 113000–113039, 54,000 episodes) · **Source:** agent (literature scan `docs/references/leads_2026-12-15.md`, lead L1)

**Result 2026-12-16 (40 seeds, 54,000 episodes; 32/32 GIF replay checks PASS).** Pre-set decision rule: **`CONTINUE` — velocity information IS in the 32-ray LiDAR scan**:
* **Primary (`H1: ρ(MPC-obs) ≥ 0.5`):** Supported in **3 of 4** conditions at Holm `p = 0.0004`: `none` **`0.98 [0.93, 1.02]`** (`98.1%` success, `1.1%` moving hits), `crowd` **`0.77 [0.72, 0.81]`** (`86.8%` success), `pursuer` **`0.86 [0.74, 1.00]`** vs. CV `MPC-T1` (`0.31` vs. pursuit-law `MPC-exact`). `fast_movers` **`0.45 [0.40, 0.50]`** (inconclusive).
* **Why `fast_movers` lags (Phase 2 `MPC-vis`):** Visibility-limited oracle reaches `ρ = 0.92 [0.90, 0.95]` (`82.9%` success) vs. `MPC-PA 0.48` (`65.0%`), proving Kalman filter lag on the ×5 jump/bounces — not visibility or association — causes the gap.
* **Controls:** `S2` (`obs − pos`) significant in **4/4** (`−4.3` to `−25.4 pts`, Holm `p ≤ 0.00086`); `S3` (`obs − PA`) TOST equivalent (`±3 pts`) on `none`/`fast`/`pursuer`, hand tracker loses `+5.8 pts` on `crowd` (`MPC-PA ρ = 0.92`).

**Idea.** Run the T1 MPC teacher with obstacle velocities estimated **only from the student's own 32-ray LiDAR
history**: ego-motion-compensated closing speed as in `looming_reflex.py`, plus a constant-velocity / Kalman tracker.
The true simulator velocities are not used. If this observable-velocity MPC removes about as many moving collisions
as the privileged MPC, the information is in the scan and the gap is student fitting. If it does about as well as the
position-only MPC, the gap is unrealizable for any scan-only student, and M12 should close. Papers: Kim et al.
2505.09546 (already cited), RAIL (Mammadov et al., NeurIPS 2026, arXiv 2611.12251), FutureRay (arXiv 2609.32158).

**Claim check.**
* AV (`archive/AV_avoidability/`): the privileged MPC removes 95.7 / 78.1 / 90.2 % of Frozen's moving collisions
  (none / fast / crowd); velocity information carries 83–96 % of it; the looming reflex gives −2 pts.
* M12f/M12g: the student agrees with T1 on 45 % at TTC < 2 s; 13 % of the labels are inconsistent.
* No AV arm estimated velocities from the scan.
* Unverified: whether a hand tracker can follow 0.4 m discs that cover 1–2 rays at 11.25° spacing.

**Needed controls.** Privileged MPC and position-only MPC (AV arms, same E4-paired units), looming reflex, Frozen SNN
v2. Add a "perfect-association" tracker (true identities, measured ranges only) as an upper bound on tracker quality.
Primary metric: relative moving-collision reduction R vs Frozen. H1: R(observable) ≥ 50 % of R(privileged). This arm
is itself the heuristic; any spiking claim belongs to I11.

**Cost.** 1–2 days, CPU (MuJoCo). No training. Pre-registration can be written before the 17 Dec meeting.

**Verdict.** Not reviewed. Suggested: do first among the navigation leads. It decides whether to continue or close
the longest-open problem with one number.

## I9 — Diagnose S_star's yaw wobble (spiking-specific) against classical fixes

**Added:** 2026-12-15 · **Status:** proposed, not reviewed · **Source:** agent (literature scan `docs/references/leads_2026-12-15.md`, lead L3)

**Idea.** The C1 yaw FAIL is specific to the spiking student: p_mlp_ref, trained on the same data, passes 24/26
cells and S_star 5/26. The main failure is a ≈3.5°/s yaw oscillation when no turn is commanded. Hypothesis: T = 2
stateless spiking layers quantise the small differential hip actions that set yaw, and the errors are
sign-correlated across steps. That is the error-amplification mechanism of CRPI (Xu et al., ICML 2026, already
cited). Test this with per-step action logs, then compare classical fixes with a learned one.

**Claim check.**
* T1C README: S_star's no-turn |yaw-rate error| is 0.058–0.064 rad/s, vs 0.02–0.04 for the teacher and p_mlp_ref.
* In-place turns: +0.38 / +0.90 for +0.5 / +1.0.
* The teacher does not turn at all at −0.5 rad/s (debug-log `2026-12-15_t1c-teacher-yaw-dead-zone.md`).
* `c1_raw.csv` holds per-episode aggregates only, so the per-step autocorrelation needs new evaluation rollouts
  (no training).
* Unverified: whether the cause is output quantisation, the 64-LIF scan encoder, or the scaling of the yaw-command
  input.

**Needed controls.** (a) A heuristic output EMA (action low-pass). (b) A heuristic yaw-rate PI outer loop on the
command, using the IMU gyro. (c) A learned readout-only carry: α initialised at 0, trained by DAgger on the student's
own rollouts. Metric: C1's bar (yaw error ≤ 1.5× teacher, falls ≤ 5 %) plus a TOST on falls. If (a) or (b) passes,
report the fix as classical; claim (c) only if it beats both at equal energy.

**Cost.** Hours for the tables from `c1_raw.csv` (before Thursday). About 1 h GPU for per-step evaluation logs. (a)
and (b) take hours; (c) about 1 day GPU.

**Status 2026-12-16 (run on user request; `archive/I9_yaw_wobble/README.md`).** Steps 1-2 done: the wobble is white,
per-step threshold jitter of the T = 2 no-carry net, concentrated on the hip-abduction outputs (teacher hip outputs
alone remove it); not sign-correlated drift, not the scan encoder, not command scaling. Step 3 (pre-registered EMA /
yaw PI / learned readout carry) done on the main seeds; **no arm removes the wobble**.
* EMA: fails (0.064 vs 0.061 rad/s).
* Yaw PI:
  - fails the wobble bar (1.60x teacher, bar 1.5x);
  - but fixes the under-turn (gain 0.99 vs 0.75 at +0.5 rad/s);
  - best C1 count, 8/26 vs 6/26.
* Carry: not claimed (6/26).
* All arms: no regressions, falls equivalent (TOST), 319-325 nJ/step, float and int8.
* Next lead, untested: higher-precision spiking hip-abduction outputs.

**Verdict.** Not reviewed. Suggested: step 1 before the meeting; the rest after. It turns a pre-registered FAIL into
an explained finding.

## I10 — Activity-annotated FPGA power: does S_star's 3.1× sparsity saving survive the hardware flow?

**Added:** 2026-12-15 · **Status:** done → `archive/I10_activity_power/` (run 15–16 Dec on user request; PLAN locked 2026-12-15 19:40, PLAN_A1 locked 2026-12-16 00:20) · **Source:** agent (literature scan `docs/references/leads_2026-12-15.md`, lead L4)

**Result 2026-12-16 (xc7z020clg400-1 @ 100 MHz, post-route OOC, post-route netlist SAIF, 84–85% nets matched, High confidence, 0 mismatching words across 64 frames).** The pre-set bar (**`R_gated ≥ 2.0×`**) **SURVIVES**:
* **Primary (`R_gated = E(D3)/E(D2)`):** Dense `int8` twin `D3` (`89.5 mW`, `44,958 cyc`, **`40.22 µJ`**) / event-driven `S_star` `D2` (`51.3 mW`, `17,442 cyc`, **`8.94 µJ`**) = **`4.50×`** (agrees with 45 nm analytic `3.04×` at `1.48×`, upper edge of `[0.67, 1.5]`).
* **Clock-driven & predicated controls:** `D1` clock-driven (`52.02 µJ`, `R_clk = 0.77×`) and `D2b` predicated without cycle skip (`51.20 µJ`, `0.79×`) both lose to `D3` — cycle skipping (`E(D1)/E(D2) = 5.82×`), not mere read predication (`−1.6%`), produces the win.
* **50 Hz period caveat (`I1`):** Without clock gating between steps, `~16.7 mW` idle clock dynamic power flattens 20 ms period energy to `361.5 vs 340.8 µJ` (`1.06×`), so inter-step clock gating (`BUFGCE`) is mandatory to realize the 4.50× saving.
* **Fault traces (`PLAN_A1`, descriptive):** `D2` energy stays nearly flat across `flat` (`8.31 µJ`), `weakRL` (`8.44 µJ`), and `ice` (`8.54 µJ`).

**Idea.** For F5's bit-exact integer walker, generate SAIF activity from cosim on real S_star input vectors and run
Vivado `report_power` with it, instead of vectorless, for three designs:
* (i) the current clock-driven design;
* (ii) a zero-skip / MAC-gated first hidden layer;
* (iii) the dense int8 twin with the same layout (C4's analytic 1,015 nJ comparator).

Report PL dynamic power only. Literature: Marostica et al., ISVLSI 2025 (arXiv 2506.13268), compares event- and
clock-driven neurons on an FPGA. hls4ml SNN (already cited) notes that clock-driven designs save nothing on sparse
inputs unless the MACs are gated. FeNN-DMA (arXiv 2511.00732) notes that the KV260 has one power monitor for the whole
SoC.

**Claim check.**
* T1C/C4: sparsity cuts S_star's own dense cost 3.1× (analytic, E1-v2, 45 nm).
* F4/F5 power numbers are vectorless estimates.
* No energy claim in the thesis has yet been checked with an activity-annotated hardware flow.

**Needed controls.** The dense non-spiking twin on the identical HLS/Vivado flow and part. Pre-set bar: dense-twin /
S_star PL dynamic-power ratio ≥ 2× for the gated variant. If both variants give < 1.3×, restate the energy claim as
"ASIC-analytic only".

**Cost.** 2–3 days, CPU (cosim + Vivado). No board.

**Verdict.** Not reviewed. Suggested: merge with I1/I2 as the hardware-energy chapter's core measurement. It answers
the main reviewer objection to analytic SNN energy.

## I11 — Learned (spiking) future-range forecaster vs persistence / Kalman baselines

**Added:** 2026-12-15 · **Status:** done → `archive/I11_spiking_range_forecaster/` (run 15–16 Dec on user request; PLAN locked 2026-12-15 20:17) · **Source:** agent (literature scan `docs/references/leads_2026-12-15.md`, lead L2)

**Result 2026-12-16 (offline, test = 2,400 episodes on 200 fresh maps).** The pre-set bar is **not met**.
* Primary: the SNN's RMSE on mover-bearing rays at 1 s is **10.4 % [9.7, 11.2]** below the best heuristic.
  * The best heuristic, chosen on validation, is a disc-model blob tracker (FutureRay-style Cartesian Kalman).
  * Bar: ≥ 15 % with CI > 0.
* Against the three named per-ray heuristics the SNN is 19 % better. Tuned on this metric, they all collapse to
  near-persistence.
* The remaining edge over the tracker is mostly squared-error hedging:
  * MAE is 2.6 % worse than the tracker;
  * near-hazard recall is 0.33 vs 0.62;
  * all-ray RMSE is 9 % worse than persistence.
* The same-size MLP does slightly better than the SNN (+2.9 % RMSE for the SNN). Energy: SNN 511 nJ, int8 MLP
  743 nJ, heuristics ≈ 1 nJ (estimate).
* Closed loop not run (it was gated on H1).

**Idea.** Offline, train a small SNN with the S_star recipe (direct input, membrane readout, no carried state, int8)
to forecast per-ray LiDAR range at t + 0.5 / 1 / 2 s from k past scans and the robot's own commands. Compare it with
the baselines used by FutureRay (Zang et al., arXiv 2609.32158; 93.3 % vs 75.0 % persistence vs 80.0 % Kalman):
range persistence, ego-compensated constant-velocity extrapolation, and a per-ray Kalman rollout. Feed the forecast to
SNN v2, or to the I8 teacher, in closed loop only if it wins offline. Why learning could beat the heuristic here:
small movers fall on 1–2 edge rays, where hand rules lose them. R3's toy edge rule hid the mover in 36 of 63 frames.

**Claim check.**
* M12p: a slow event-trace input plus mover-world DAgger ≡ control ≡ Frozen. Motion information at the input alone
  did not help.
* AV: the information is useful to the MPC.
* R3 §4: edge-masking trade-off (toy).
* Unverified: whether any forecaster beats the Kalman rollout on our 32-ray scans.

**Needed controls.** Persistence, constant-velocity, per-ray Kalman, and a same-size MLP forecaster; fresh seeds.
* Offline bar: RMSE on mover-bearing rays at 1 s ≥ 15 % below the best heuristic, bootstrap CI excluding 0.
* Closed loop (only if the offline bar passes and I8 shows the information is usable): moving-collision rate −25 %
  relative vs the same pipeline with the Kalman forecast, with TOST ±5 pts on success.

**Cost.** About half a day CPU to log scans; under 1 h GPU to train; 1–2 days CPU closed loop.

**Verdict.** Not reviewed. Suggested: gate on I8. This is the first spiking-vs-heuristic test in the thesis with a
mechanistic reason to expect the learned model to win.
**Verdict after the run (2026-12-16).** Learned > per-ray rules, but a hand-written disc tracker captures most of
the gain. Spiking ≈ / < MLP. Do not continue to the closed loop. If revisited, use a detection-style metric (hazard
F1 / MAE) as the primary, not RMSE.

---

## Template for new ideas

```markdown
## I<n> — <title>

**Added:** YYYY-MM-DD · **Status:** new · **Source:** (student / paper / meeting / agent)

**Idea.** (2–5 lines: what, why, what result would look like)

**Claim check.** (every number checked against archive/<...>; what is wrong or unverified)

**Needed controls.** (heuristic / hand-crafted / oracle / shuffled controls; metric; equivalence margin)

**Cost.** (hours/days; CPU/GPU/FPGA/board)

**Verdict.** (do / gate first / park / drop, with reason)
```
