# Abstract

> Status: **draft**. Weekend (W1) results filled in on 2026-11-28 from verified archives; re-read once the weekend results
> (DR-frozen/ceiling arms, device grid, FPGA golden model) are verified. Every number is from the
> results chapters, which carry the source tags.

Neuromorphic controllers promise sparse, event-driven computation and on-chip learning that adapts
a robot while it operates. This thesis tests both promises on a full-dynamics MuJoCo simulation of a
Unitree Go2 quadruped, using a two-layer architecture: a spiking navigator that turns LiDAR, goal
and velocity into velocity commands, and a learned locomotion policy that walks the robot.

First, we close the gap between a spiking navigator and its MLP counterpart. Under four families of
sensor faults the spiking student initially reached 54 % success against 81 % for an MLP trained on
the same data. Replacing the stochastic rate encoder and spike-count readout with direct analog
input and a membrane readout, adding sigma-delta LiDAR events, and collecting DAgger data with the
spiking student itself raised it to 80.9 ± 1.4 % (MLP 81.3 %; paired difference −0.4 pts,
95 % CI [−5.8, +5.1]) (Chapter 4).

Second, we measure what online plasticity does, with paired, powered designs, equivalence tests and
pre-registered criteria. On weaker networks, e-prop with a temporal-difference third factor improves
success under LiDAR dropout by +10.1 pts [+8.4, +11.9] (120 paired units); controls show the gain
depends on correctly timed credit, is mostly within-episode, and is specific to the fault type.
R-STDP is equivalent to no learning. On the strong navigator, neither synaptic rule learns a repeated
trap map or compensates new body or sensor shifts. Homeostatic threshold adaptation is the only
mechanism with effects, and their sign depends on the shift: +19.9 pts on trap maps, +3.5 under
command latency, −25.8 under a steering bias. Against domain-randomised frozen networks and
offline-retrain ceilings it meets the pre-registered "adapts" criterion under command latency only
(half of the ceiling gap); a gate driven by the controller's own steering asymmetry removes the
steering-bias harm while keeping the trap gain (Chapter 5)

Third, a device-aware model of e-prop on memristive synapses shows, in a powered grid of 120
paired units, that realistic 32-level devices keep the full learning gain (91 %), 16-level devices
keep about a quarter, and harsh 8-level devices break learning (Chapter 6).

Fourth, a spiking Go2 walker obtained by distillation and DAgger (direct PPO converged to non-walking
optima) beats an int8 MLP on estimated compute energy only when trained for sparsity at small T
(80.0 nJ vs 127.4 nJ in a single-seed study), at a higher mechanical cost of transport; a CPG rhythm
prior did not provide the energy win (Chapter 7).

Under memory-aware int8 accounting with measured closed-loop activity, the spiking navigator is
estimated at 881 nJ per decision, 2.7× below a dense and 1.37× below a sparse int8 MLP, but 17 %
above an equally sparse 3-bit quantised twin: the saving comes from sparse, event-driven
computation rather than from spiking per se (Chapter 8). A bit-exact int8 fixed-point model keeps
closed-loop success (TOST-equivalent to float) and an HLS core matches it bit for bit in
C-simulation; plasticity state needs 24-bit or stochastically rounded storage (Chapter 9).

*Keywords:* spiking neural networks, neuromorphic control, quadruped robot, online plasticity,
e-prop, homeostatic threshold adaptation, energy accounting, FPGA, memristive synapses.

*(Word count target for the final abstract: ≤ 300 words; currently over. Trim after W1.)*
