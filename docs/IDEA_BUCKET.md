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
| I3 | Cross-leg weight redistribution (3-legged limp) | 2026-12-12 | reviewed | 3 (gated by a 1-day feasibility test) | several days, GPU |
| I4 | Reafference residual as an on-chip safety/anomaly trigger | 2026-12-12 | reviewed | **1** | 1–2 days, CPU |
| I5 | FPGA driving the real lab Go2 (Sport Mode) with physical switches | 2026-12-12 | parked | 4 (needs board + supervisor OK) | 1–2 weeks |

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

**Verdict:** worth doing as a **Vivado power-estimate study**, merged with I2. Drop the "measured
milliwatt step on the board" claim unless a rail-level sensor is available.

## I2 — 0-DSP shift-add bipolar spiking adapter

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
