# D-A grid tier 1 — interim at 60 units (seeds 7000–7019), 2026-11-27 23:30

**Interim only — not the pre-registered final read-out.** The same run continues to 120 units
(seeds 7020–7039, `../run_grid_t1_b.log`). `grid_t1_analysis.md` here is the script's output on a
frozen snapshot of the CSV.

Lead's checks:
* Frozen-dev learning is off: 0 pulses / 0 programming events in all 420 Frozen-dev weight logs; the
  programmed-vs-float deviation is constant within every file.
* Ideal e-prop gain replicates P1 on PC 2: +9.0 [+6.5, +11.4] (P1 PC 1: +10.1).
* Relative programming error (|ΔW|/|W|, L0 / L2): L64 0.07/0.12, L32 0.13/0.25, L16 0.28/0.54,
  L8 0.63/1.37.

Things to carry into the final write-up (labelled **exploratory**, found after seeing interim data):
1. **Frozen dev L8 = 32.8 % vs Frozen SNN 18.8 %** comes from net 2 alone (55.0 % vs 18.2 %; nets 0/1:
   21.3/22.2 vs 22.0/16.3). Linear programming is deterministic per net, so the device-cost contrast
   has effectively **n = 3 programmed networks**, not 60 units; a heavily perturbed weak net got lucky.
   This also inflates the "e-prop dev L8 − matched Frozen dev L8" deficit (−17.5); vs plain Frozen
   SNN e-prop dev L8 is 15.3 vs 18.8 %.
2. **The pilot's "16-level e-prop +8.8 vs device-programmed frozen" is not reproduced at 60 units:**
   L16 linear +0.6 [−1.8, +3.1] (TOST-equivalent), L16 realistic +2.6 [−0.6, +5.7]. L32 (linear and
   realistic) keeps ≈ 100 % of the gain. If this holds at 120 units the D-A README, thesis §6.4 and
   abstract need an erratum (pilot n = 8 units/arm).
