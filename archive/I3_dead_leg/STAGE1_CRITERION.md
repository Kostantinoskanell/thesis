# I3 stage 1: feasibility criterion (fixed before any oracle was run)

_Written 2026-12-13 22:55 EET (GTB standard time), before any fault-condition episode of any controller was simulated.
The only simulations run before this file were a 64-env x 200-step timing benchmark on nominal physics (seeds 70000-70003,
no outcome recorded) and a model-structure probe (joint axes, geoms). Stage 1 is **exploratory**: no hypothesis claims._

## Question

Can **anything** keep the Go2 walking with a dead or near-dead leg on our walkers? If even a strong privileged
controller (ground-truth fault knowledge, allowed to change all 12 joints / the command) cannot, the I3 idea
(learned cross-leg redistribution) is physically infeasible for this walker and we stop.

## Fixed set-up

* **Walkers.** `assets/lrtma/t2c_sp_s{0,1,2}.pt` (sha256 `65fa1064…`, `1094b7f8…`, `cc174f4b…`), the D43 / F5 walkers.
  The archived L9 walkers used by X2 (`data/l9_final/`) are not on this PC. MuJoCo 3.10.0, PC 1 (Windows).
  These walkers are weaker than the archived L9 ones (D43 audit), so absolute rates are not comparable with X2.
* **Faults.** Fault on one leg from step 0: kp, kd and torque limit of the leg's 3 actuators x g (the existing
  `PerEnvBodyShiftBatch` / D43 weak-leg implementation; g = 0 means kp = kd = 0 and torque limit 0, i.e. a fully limp
  leg with only the passive joint damping 2 N m s/rad).
  * **Primary leg RL**, g in {0.6, 0.35, 0.2, 0.1, 0.0}.
  * Secondary front leg **FL**, same g grid (reported, not part of the gate).
  * Combinations RL g in {0.35, 0.0} + ice mu = 0.15 (reported, not part of the gate). Nominal `none` for reference.
* **Commands / episodes / metric.** X2 / D43 Suite 1: the 16 L9 commands (10 canonical + 6 novel), 1000 steps (20 s),
  Playground reset randomisation from the episode seed. Fall = up_z < 0.5 or trunk height < 0.15 m.
  **Task failure (L9b definition)** = fell OR mean planar velocity error > 0.35 m/s over steps 100..L (all episodes).
* **Seeds** (disjoint from every earlier archive; the X2 scan found nothing in 74000-79999 except 77000-77019 and later
  archives use 47xxx, 53xxx, 55xxx, 63xxx-66xxx, 71000-72014, 95xxx):
  * 78000-78003: tuning of the hand-designed cross-leg oracle (c1/c2);
  * 78200-78999: training episodes of any learned privileged residual (c3/c4);
  * **78100-78107: confirmation set** (8 blocks x 16 commands x 3 walkers = **384 episodes per cell**). Every
    controller in the verdict is evaluated here exactly once, with its parameters frozen before it is run here.
* **Controllers.** (a) Frozen; (b) Heuristic-A (X2's chosen k_w 1.5, k_i 0.6, unchanged) and Oracle-A (true fault into
  Pathway A, = D43 L-Oracle-TM with `use_manifold=False`); (c) privileged cross-leg oracles: c1 posture shift, c2 command
  change (c1 and c2 may be combined), c3 privileged residual policy on top of the frozen walker, c4 (only if cheap)
  a walker re-trained with the fault. Pathway A is applied on top of the native NumPy walker (X2 showed the torch
  adapter path is TOST-parity-equivalent to native).

## Success definitions (per episode)

* `success` = not task failure (L9b).
* **`success_up`** (used for the verdict) = `success` AND mean trunk height over steps 100..L >= **0.20 m** AND
  trunk (base-body geoms) touching the floor on <= **5 %** of control steps. This is the anti-crouch guard: a robot that
  "tracks" while sitting or sliding on its belly does not count. (Nominal trunk height is about 0.27-0.33 m.)
  The dead leg itself is allowed to drag or be held up.

## Feasibility criterion (fixed)

At a given RL torque scale g, a privileged controller **passes** if, on the confirmation set (384 episodes):

1. its `success_up` rate is **>= 50 %** and the lower end of its 95 % hierarchical bootstrap CI (walkers, then blocks;
   10,000 reps) is **>= 40 %**;
2. at least **2 of the 3 walkers** individually reach `success_up` >= 40 %;
3. at the same g, **Frozen and Heuristic-A** both have `success_up` **< 20 %** (otherwise that g is not a hard fault
   and does not count);
4. **video gate:** one GIF of the passing controller is rendered for a pre-specified episode (selection rule: the first
   episode, in order walker 0 -> 2, block 0 -> 7, on command `fwd0.6`, where the controller has `success_up` = 1; if none
   on fwd0.6, then fwd0.3) and replay-checked against the logged row. If the video shows the robot crawling,
   dragging the trunk, or not making visible progress, the pass is void.

**Verdict levels** (on RL, g <= 0.35):

* **PASS-dead**: some privileged controller passes at g <= 0.1 (dead or near-dead leg).
* **PASS-saturated**: passes at g = 0.35 or 0.2, but not at g <= 0.1. The I3 idea is then feasible only for a
  saturated (not dead) leg, and the stage-2 plan is restricted to those scales.
* **FAIL**: no privileged controller passes at any g <= 0.35. The I3 claim is reported as infeasible for this walker
  (with what it would take to resolve, if c4 could not be run).

Secondary reporting (no verdict weight): the same rates for `success` (without the height/belly guard), falls,
distance travelled, forward velocity on forward commands, mechanical CoT, faulty-leg torque-saturation fraction,
the forward-only command subset, FL faults, ice combinations and `none` (harm check).

Anything decided after this file (search ranges, residual architecture, training budget) is selection on the
tuning/training seeds only and is logged in `PROGRESS.md` / the README; the criterion above does not change.
