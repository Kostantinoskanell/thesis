# Abstract

> Status: **draft**, rewritten 2026-12-03 with all verified W1 results; **W2 facts added 2026-12-04**
> (L-C, D-A2, BL, E7/E7b, F2), which pushes the body well over the ≤ 300-word target — it must be re-cut
> once the student decides on the proposed W2 framing (paragraph marked below). Every number is from the
> results chapters, which carry the source tags. The plasticity paragraph is the student's framing, kept
> and **marked for revision**.

Neuromorphic controllers promise sparse, event-driven computation and on-chip learning that adapts
a robot while it operates. We test both promises on a full-dynamics MuJoCo simulation of a Unitree
Go2, in which a spiking navigator turns LiDAR, goal and velocity into commands for a learned walker.

Removing a coding bottleneck (direct input, membrane readout, sigma-delta LiDAR events,
spiking-student DAgger) raises the spiking navigator from 54 % to 80.9 ± 1.4 % success under sensor
faults (MLP 81.3 %; paired Δ −0.4 [−5.8, +5.1]).

<!-- FOR REVISION (W2): student's framing, kept; see the proposed W2 framing below -->
In powered, paired, pre-registered tests, e-prop improves weak navigators by +10.1 pts
[+8.4, +11.9] under LiDAR dropout through correctly timed credit (not a deadlock effect), but does
nothing on the strong navigator; R-STDP is null throughout. Homeostatic threshold adaptation is the
only mechanism with effects, and they are double-edged and grow with severity: it meets the
pre-registered "adapts" criterion against domain-randomised and retrained controls only under command
latency (half of a small ceiling gap, a gain that 10 % random actions largely reproduce), breaks stalls on
unfamiliar trap maps without learning them (≈ 60 % of that gain is matched by a non-learning escape
reflex), and costs 25–30 pts under a 0.7 rad/s steering bias. A gate driven by the controller's own
steering keeps it equivalent to the frozen net (±5 pts) on all nine shifts tested (and on three world
shifts added later), but also removes most
of the latency gain: it is protective, not adaptive. A meta-learned local rule tested on a held-out
shift family gave only a reward-independent effect, below the frozen net.

A device-aware model shows that on-chip e-prop keeps its gain on memristive synapses with ≥ 32
conductance levels, keeps a quarter at 16 and breaks at 8 (120 paired units); a 12-bit
accumulate-then-write buffer restores the 16-level gain (95 %). A distilled spiking walker covers a
held-out command set without falls at 26 nJ per step (int8), 4.8× below a size-matched int8 MLP but with
worse velocity tracking (3 seeds). Driven by the spiking navigator, it uses 65 % less compute energy per
metre than the MLP walker but reaches the goal 5.9 pts less often.

Under memory-aware accounting the navigator costs an estimated 881 nJ per decision, 2.7× below a
dense and 1.37× below a sparse int8 MLP but 17 % above an equally sparse 3-bit twin: the saving is
sparsity, not spikes. An int8 fixed-point model is equivalent to float in closed loop and an HLS core
matches it bit for bit in C-simulation, as does a separate plasticity engine; plasticity state needs
24-bit or stochastically rounded storage. All results are simulated and all energies analytical.

<!-- PROPOSED FRAMING (W2), student to confirm -->
*Proposed W2 replacement for the plasticity paragraph (lead's proposal, not adopted):* "Across powered,
pre-registered tests on sensor, body and world shifts and a held-out shift family, online plasticity on
a spiking navigator was protective at best, never adaptive: offline retraining shows large headroom that
local rules do not reach, and the dominant failure, collisions with moving obstacles, is untouched by
every rule."

*Keywords:* spiking neural networks, neuromorphic control, quadruped robot, online plasticity,
e-prop, homeostatic threshold adaptation, energy accounting, FPGA, memristive synapses.
