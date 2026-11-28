# Thesis skeleton — Neuromorphic control for a Unitree Go2 quadruped

Undergraduate thesis (ECE, University of Patras). Working draft in Markdown, one file per
chapter. Created 2026-11-27 (weekend Track G). The archives under `archive/` remain the source of
truth; these chapters only *report* them.

## Outline

| file | chapter | content |
|---|---|---|
| [00_abstract.md](00_abstract.md) | Abstract | draft, with filled (W1, 2026-11-28) slots |
| [01_introduction.md](01_introduction.md) | 1 Introduction | motivation, system, research questions (H1/H1′, H2, HL, H3, D-A, H4), contributions, non-claims |
| [02_background.md](02_background.md) | 2 Background | neurons, training, encodings, plasticity, spiking locomotion, navigation, energy accounting, hardware, statistics; citations from `docs/references/` only |
| [03_platform.md](03_platform.md) | 3 Platform | Go2 in MuJoCo, RL walker, `Go2NavEnv`, shift families and severity screening, A\*/MPC teachers, Isaac Lab testbed, evaluation protocol |
| [04_navigator.md](04_navigator.md) | 4 The spiking navigator | the SNN gap story 54 % → 80.9 % (S1, S2 failure, S5, S3), SNN v2 spec card |
| [05_plasticity.md](05_plasticity.md) | 5 Online plasticity | history → P1 → P2 → P3 → DR-frozen / ceilings (filled W1) → interpretation |
| [06_device_aware_learning.md](06_device_aware_learning.md) | 6 Device-aware learning | memristive e-prop model, verification, pilot, powered grid (filled (W1, 2026-11-28)) |
| [07_locomotion.md](07_locomotion.md) | 7 Spiking locomotion | PPO failure, distillation + DAgger, R-STDP on the gait, L5/L8 energy, L-A CPG residual (1 seed) |
| [08_energy.md](08_energy.md) | 8 Energy | M6 → E1 v2 → QNN twin → SNN v2 881 nJ; cost of learning; locomotion; CIM framing |
| [09_fpga.md](09_fpga.md) | 9 FPGA | reframed H3, architecture, memory budget, H3a–H3e, golden model + HLS (filled (W1, 2026-11-28)) |
| [10_discussion.md](10_discussion.md) | 10 Discussion | answers so far, synthesis, threats to validity, process lessons |
| [11_future_work.md](11_future_work.md) | 11 Future work | M10 meta-ES, E5–E7, S4, L7, L-B, L-C, FPGA D3–D5, real robot |

## Chapter status

| chapter | status | words (approx.) | waiting on |
|---|---|---|---|
| 00 Abstract | draft | 495 | W1 results; trim to ≤ 300 words |
| 01 Introduction | outline + key paragraphs | 1,078 | final contribution list after W1 |
| 02 Background | outline + key paragraphs | 1,657 | key paragraphs §2.5, §2.8; citations of §2.10 to be added to `docs/references/` |
| 03 Platform | outline + draft paragraphs | 1,112 | compute table (§3.8) |
| 04 Navigator | **results draft** | 2,599 | optional TOST SNN v2 vs MLP; side-by-side render |
| 05 Plasticity | **results draft** (§5.1–5.4, 5.6–5.7); filled (W1, 2026-11-28) §5.5 | 4,647 | Track B (`archive/P4_dr_ceiling/`), Track C (`archive/S4_homeostatic_gate/`) |
| 06 Device-aware learning | **results draft** (pilot); filled (W1, 2026-11-28) §6.5 | 2,257 | Track A (D-A tier-1 grid) |
| 07 Locomotion | **results draft** | 2,416 | Track E (blocked on PC 2: no Isaac Lab) |
| 08 Energy | **results draft** | 1,901 | SNN v2 per-task energy; learning-cost re-pricing on SNN v2 |
| 09 FPGA | plan + filled (W1, 2026-11-28) | 1,208 | Track D (`archive/F1_fixed_point/`) |
| 10 Discussion | outline + draft paragraphs | 1,125 | everything above |
| 11 Future work | outline | 495 | — |

*(Word counts measured with `wc -w` on 2026-11-27, including tables and source tags.)*

## Conventions

**Source tags.** Every factual claim carries `[src: <repo-relative path> §<section or heading>]`.
Background/Introduction tag the reference file instead, e.g. `[sota_review_2026-11.md §3]`.
Numbers are copied from the archive README tables; unit means and paired Δ of P1, P2, P3 and the
D-A pilot were additionally recomputed from the episode CSVs (all matched to the reported
precision). Values marked *derived* are arithmetic on archived counts, not archived numbers.

**Placeholders.** `TODO(W1)` slots (weekend results, 27–29 Nov 2026) were all filled on 2026-11-28 from verified archives;
fill only from the corresponding archive after verification, never from memory. Plain `TODO` =
open item not scheduled this weekend. `[cite-TODO]` = a work cited in an archive but not yet in
`docs/references/` (must be added and verified first).

**Statistical language.**
* "pts" = percentage points of success rate; Δ = paired difference (arm − reference) on unit
  means; brackets = 95 % CI (bootstrap over units unless stated).
* "significant" only with the Holm-corrected p of the experiment's family of comparisons.
* "equivalent" / "≡" only when TOST at ±5 pts gives p < 0.05. A non-significant difference whose
  CI exceeds ±5 pts is "no detectable difference", not "equivalent".
* Always give the MDE (80 % power) of a null.
* "**exploratory**" for anything chosen after seeing the results (as labelled in the archive);
  "**pilot**" for small feasibility runs; "**single seed**" for one training seed.
* Distinguish episode-level CIs from training-seed-level CIs when both exist.

**Figures.** Referenced by relative path from this folder (`../../archive/<ID>/<file>`); no
figures are copied here. Captions end with their source tag.

**Terminology.** SNN v2 = the frozen spiking navigator (`archive/P2_snn_v2/`); "old nets" = the
three first-generation ALIF navigators used in P1 and D-A; MLP r9 = the T2 MLP student (round 9 +
motion channels); ThreshAdapt = per-neuron homeostatic threshold adaptation (M14 rule).

## Known archive discrepancies (found while drafting, 2026-11-27)

These do not change any conclusion, but the thesis must quote one consistent value. Paths are
repo-relative.

1. **R-STDP on the gait, "fall rate 25 % → 53 %"** (`README.md`, "L — locomotion layer" table)
   comes from D13's first cut on the **non-walking** PPO policy (friction 0.4), which D13 itself
   later marks ill-posed (`docs/references/sota_decisions.md` D13). The valid result on the walking
   substrate is `archive/L4_gait_check/rstdp_terrain_result.md` (friction 0.06, frozen 0/6 falls,
   R-STDP episodes collapse). Chapter 7 uses the latter.
2. **L5 locomotion energy margin: 1.04× vs 1.03×.** `README.md` ("178.1–181.0 nJ, 1.04×") and
   `archive/M6_energy/README.md` ("1.04×") vs the final v3 walker in `archive/L5_energy/README.md`
   (181.0 nJ, 1.03×) and `archive/R1_thesis_review/README.md` §1 ("loco 1.03×"). 1.04× belongs to
   the first-teacher walker (178.1 nJ); the final walker is 1.03×.
3. **P1 e-prop − Frozen CI:** [+8.4, +11.9] in `archive/P1_powered_retest/analysis_sensor_0.2_P1core.md`
   vs [+8.3, +11.8] in `analysis_sensor_0.2_mech.md` (likewise DiD [−0.7, +7.8] vs [−0.8, +7.6]).
   Bootstrap re-draw; point estimates identical (+10.11 recomputed). Not acknowledged in the P1
   README (the P3 README acknowledges the analogous E1 case).
4. **P3 E1 ThreshAdapt CI:** [+12.4, +27.6] (`criteria_e1.md`) vs [+12.2, +27.8]
   (`criteria_mech_e1.md`) — acknowledged in `archive/P3_adaptation/README.md` §7.
5. **SNN after S1: "74–79 %" in `ROADMAP.md` (row T2)** vs `archive/T2_student_v2/README.md` and
   `archive/R3_snn_student_gap/README.md`: ≈ 73 % (3-seed means 72.7–73.6 %); 74–79 % are
   single-seed values (74.0/76.0 at T = 20, 78.7 at T = 1 seed 0, which did not replicate).
6. **MLP r9 under faults: 81 % vs 81.3 %** (`archive/T2_student_v2/README.md`, `ROADMAP.md` vs
   `archive/P2_snn_v2/README.md`, `WEEKEND_PROMPT_2026-11-28.md`). Same evaluation; rounding.
   Use 81.3 % when comparing to 80.9 %.
7. **Two different "dense int8 MLP" energy references:** 2037 nJ (E1 shape, 37-512-512-4 + value
   head; `archive/E1_energy_v2/README.md`) vs 2376 nJ (MLP r9, 101-512-512-4 with motion front end;
   `archive/P2_snn_v2/README.md` §2). The S1 energy ratios in `archive/T2_student_v2/README.md`
   item 6 ("1.2–2.7× cheaper") use the 2037/980 nJ E1-shape references; the SNN v2 ratios use
   2376/1204. Never mix them in one table.
8. **L8 sparse T = 1 carry walker energy:** 79.2 nJ / 1.61× (`archive/L8_temporal_shrink/README.md`,
   L8 forward-test spike rates) vs 90.8 nJ / 1.40× (`archive/LA_cpg_residual/README.md` §4.1,
   batched-test spike rates). Protocol-dependent; quote with the protocol.
9. **A\* teacher success: 62 % vs 72 %** (`archive/D3_go2_nav_env/README.md` vs
   `archive/T1_teacher_v2/README.md` §1) — acknowledged in T1 (overlapping CIs, different seeds
   and code state).
10. **Frozen SNN v2 on E1: 28.8 % vs 28.3 %** (`archive/R4_shifts/README.md` screening +
    confirmation seeds vs `archive/P3_adaptation/README.md` evaluation seeds). Different seeds;
    not a conflict, but say which.
11. **`archive/P3_adaptation/README.md` §3** says e-prop and R-STDP "leave the failure mix
    unchanged" on E1. Recomputed from `episodes_e1.csv`: timeouts Frozen 26.5 %, e-prop 24.8 %,
    **R-STDP 20.3 %**. The R-STDP shift is small but not nil; soften the wording.
12. **`archive/DA_device_plasticity/README.md`** keeps the superseded interim pilot table
    ("Pilot results so far", 7 Frozen units, e.g. e-prop L64 +7.1, L8 −10.5) above the final table
    (8 units, +6.7, −10.0). Cite only the final table / `pilot_table.md`.
13. **`fpga/README.md`** still describes the superseded "PL does only the R-STDP update" plan
    (R1 §5 replaced it).

## Rules for editing these chapters

* Only this folder is edited by the writing track; archives are not changed from here.
* When a new weekend result lands: copy numbers from its archive README, recheck against the CSV,
  add the source tag, update the status table above.
* Keep negative results in the main text, with their equivalence bounds.
