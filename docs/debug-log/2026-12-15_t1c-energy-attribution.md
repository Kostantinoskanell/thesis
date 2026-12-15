# 2026-12-15: T1C C4. The T1 README's energy attribution ("architecture, not spiking sparsity") is only half right

**Claim being checked.** T1 README §4.3: S_star's 329 nJ/step vs 528 nJ for the MLP student p_mlp_ref "is an
architecture effect, not a spiking-sparsity effect".

**What the fair rows show** (`scripts/t1c_energy.py`, same E1-v2 45 nm int8 accounting, `archive/T1C_walker_checks/c4_energy.json`):

| row | nJ / step | weight fetches |
|---|---|---|
| p_mlp_ref, MLP 235-256-128-128-12 | 528 | 111 k |
| MLP with p_mlp_ref widths + S_star's 187->64 scan compression | 402 | 92 k |
| MLP with S_star's exact layout (187->64, 112-256-256-256-12), dense | 1,015 | 176 k |
| S_star, every neuron spiking every tick (rate 1) | 1,811 | 325 k |
| S_star, measured rates | 329 | 58 k |

**Why the README sentence is misleading.** It compared S_star with a *different, narrower* MLP. S_star's own hidden
layers (3 x 256) are wider than p_mlp_ref's (256-128-128), so its dense twin costs 1,015 nJ, about twice p_mlp_ref.
Against its own dense twin, spiking sparsity saves 686 nJ (0.32x). Against p_mlp_ref, the scan compression alone would
take an MLP from 528 to 402 nJ (126 nJ of the 199 nJ gap); the remaining 73 nJ is the spiking network's advantage over a
scan-compressed MLP of p_mlp_ref's widths.

**Correct statement.** Both effects matter. The scan compression explains most of the gap to p_mlp_ref (about 63 %).
Event-driven sparsity is what makes the wide 256-256-256 spiking body affordable at all: dense, it would cost 3x more.
The accounting is dominated by weight fetches (memory is 93-98 % of every row), so in this model energy is roughly
proportional to the number of weights touched per step.

**Action.** Reported in `archive/T1C_walker_checks/README.md` (C4). The T1 README text is not edited (T1 is closed);
the main session decides whether to amend it.
