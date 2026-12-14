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
