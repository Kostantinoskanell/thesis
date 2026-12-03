# Abstract

> Status: **draft**, rewritten 2026-12-03 with all verified W1 results and trimmed toward the
> ≤ 300-word target (body ≈ 340 words; still ~40 over). Every number is from the results chapters, which carry the
> source tags. Re-read when the W2 runs (full stack L-C, device walker L9c, FPGA plasticity engine F2,
> accumulate-then-write D-A2) are verified.

Neuromorphic controllers promise sparse, event-driven computation and on-chip learning that adapts
a robot while it operates. We test both promises on a full-dynamics MuJoCo simulation of a Unitree
Go2, in which a spiking navigator turns LiDAR, goal and velocity into commands for a learned walker.

Removing a coding bottleneck (direct input, membrane readout, sigma-delta LiDAR events,
spiking-student DAgger) raises the spiking navigator from 54 % to 80.9 ± 1.4 % success under sensor
faults (MLP 81.3 %; paired Δ −0.4 [−5.8, +5.1]).

In powered, paired, pre-registered tests, e-prop improves weak navigators by +10.1 pts
[+8.4, +11.9] under LiDAR dropout through correctly timed credit, but does nothing on the strong
navigator; R-STDP is null throughout. Homeostatic threshold adaptation is the only mechanism with
effects, and they are double-edged and grow with severity: it meets the pre-registered "adapts"
criterion against domain-randomised and retrained controls only under command latency (half of a
small ceiling gap), breaks stalls on unfamiliar trap maps without learning them, and costs 25–30 pts
under a 0.7 rad/s steering bias. A gate driven by the controller's own steering keeps it equivalent
to the frozen net (±5 pts) on all nine shifts tested, but also removes most of the latency gain: it
is protective, not adaptive.

A device-aware model shows that on-chip e-prop keeps its gain on memristive synapses with ≥ 32
conductance levels, keeps a quarter at 16 and breaks at 8 (120 paired units). A distilled spiking
walker covers a held-out command set without falls at 26 nJ per step (int8), 4.8× below a
size-matched int8 MLP but with worse velocity tracking (3 seeds).

Under memory-aware accounting the navigator costs an estimated 881 nJ per decision, 2.7× below a
dense and 1.37× below a sparse int8 MLP but 17 % above an equally sparse 3-bit twin: the saving is
sparsity, not spikes. An int8 fixed-point model is equivalent to float in closed loop and an HLS core
matches it bit for bit in C-simulation; plasticity state needs 24-bit or stochastically rounded
storage. All results are simulated and all energies analytical.

*Keywords:* spiking neural networks, neuromorphic control, quadruped robot, online plasticity,
e-prop, homeostatic threshold adaptation, energy accounting, FPGA, memristive synapses.
