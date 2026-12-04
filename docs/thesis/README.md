# Thesis skeleton — Neuromorphic control for a Unitree Go2 quadruped

Undergraduate thesis (ECE, University of Patras). Working draft in Markdown, one file per
chapter. Created 2026-11-27 (weekend Track G). The archives under `archive/` remain the source of
truth; these chapters only *report* them.

## Outline

| file | chapter | content |
|---|---|---|
| [00_abstract.md](00_abstract.md) | Abstract | rewritten 2026-12-03 with all W1 results; W2 facts and a **proposed** W2 framing paragraph added 2026-12-04 (now far over length; re-cut after the student's framing decision) |
| [01_introduction.md](01_introduction.md) | 1 Introduction | motivation, system, research questions (H1/H1′, H2, HL, H3, D-A, H4), contributions, non-claims |
| [02_background.md](02_background.md) | 2 Background | neurons, training, encodings, plasticity, spiking locomotion, navigation, energy accounting, hardware, statistics; citations from `docs/references/` only |
| [03_platform.md](03_platform.md) | 3 Platform | Go2 in MuJoCo, RL walker, `Go2NavEnv`, shift families and severity screening, A\*/MPC teachers, Isaac Lab testbed, evaluation protocol, PC 1 / PC 2 table |
| [04_navigator.md](04_navigator.md) | 4 The spiking navigator | the SNN gap story 54 % → 80.9 % (S1, S2 failure, S5, S3), SNN v2 spec card |
| [05_plasticity.md](05_plasticity.md) | 5 Online plasticity | P1 → P2 → P3 → P4 DR-frozen / ceilings → S4′ gate → S4b held-out shifts → E5/E6 dose-response → **§5.6 W2: audit AU, deadlock controls BL, headroom HR, integral threshold S5, body shifts E2b, world shifts E4, H1 test E7/E7b, proposed framing** → interpretation (§5.7) → summary (§5.8) |
| [06_device_aware_learning.md](06_device_aware_learning.md) | 6 Device-aware learning | memristive e-prop model, verification, pilot, powered grid tier 1 (+ W2 net-as-unit re-analysis, pulse erratum), D-A2 accumulate-then-write (W2) |
| [07_locomotion.md](07_locomotion.md) | 7 Spiking locomotion | PPO failure, distillation + DAgger, R-STDP on the gait, L5/L8 energy, L-A (1 seed), L9 MuJoCo walker, L9b follow-ups (+ W2 errata), §7.10 W2: L9c device walker, L-C full stack, L-C2 closed-loop DAgger, L-B weak leg |
| [08_energy.md](08_energy.md) | 8 Energy | M6 → E1 v2 → QNN twin → SNN v2 881 nJ; cost of learning; locomotion incl. L9, L9c; full stack µJ/m (L-C); CIM pointer |
| [09_fpga.md](09_fpga.md) | 9 FPGA | reframed H3, architecture, memory budget, H3a–H3e, golden model + HLS (F1), F2 plasticity engine (W2, C-sim only) |
| [10_discussion.md](10_discussion.md) | 10 Discussion | answers (Table 10.1, W2 rows), synthesis incl. **§10.2(d) proposed W2 reframing**, **limitations (§10.3, 14 items)**, **compute-in-memory (§10.4)**, process lessons, literature |
| [11_future_work.md](11_future_work.md) | 11 Future work | M12 motion-information input to close the student–teacher gap (AV done), different rule family for H1, adaptive gate / latency-aware D34, noise control, stronger DR, walker speed tracking, θ = 1 buffer, tier-2 devices, FPGA synthesis (licence), real robot |

## Chapter status

| chapter | status | words (`wc -w`, 2026-12-04) | waiting on |
|---|---|---|---|
| 00 Abstract | draft, W1 + W2 facts; proposed W2 framing paragraph | 615 (incl. status note) | student's framing decision, then re-cut to ≤ 300 words |
| 01 Introduction | outline + key paragraphs; contributions updated with W2 | 1,651 | framing decision (contribution 2) |
| 02 Background | outline + key paragraphs | 1,657 | key paragraphs §2.5, §2.8; R6/TTAB/TEMPO citations could be added to §2.10 |
| 03 Platform | outline + draft paragraphs; W2 mover/fall-flag notes, E4 shifts | 1,612 | PC 1 RAM / MuJoCo version not recorded |
| 04 Navigator | **results draft** | 2,599 | optional TOST SNN v2 vs MLP; side-by-side render |
| 05 Plasticity | **results draft**; §5.6 W2 added (AU, BL, HR, S5, E2b, E4, E7/E7b) | 12,103 | framing decision (§5.6.8); possibly trim |
| 06 Device-aware learning | **results draft**; §6.5.5 D-A2 filled | 4,312 | SNN v2 re-scope decision |
| 07 Locomotion | **results draft**; §7.10 L9c, L-C, L-C2, L-B filled | 6,496 | — |
| 08 Energy | **results draft**; L-C µJ/m, L9c row | 2,498 | SNN v2 per-task energy; learning-cost re-pricing on SNN v2 |
| 09 FPGA | plan + F1 + F2 results (C-sim only) | 2,321 | synthesis needs a licensed toolchain (student's decision) |
| 10 Discussion | **draft**; Table 10.1, §10.2–§10.5 updated with W2; §10.2(d) proposed framing | 6,308 | framing decision; AV result for §10.2(d) item 3 |
| 11 Future work | outline, updated with W2 | 1,264 | AV result (M12 design) |

## Conventions

**Source tags.** Every factual claim carries `[src: <repo-relative path> §<section or heading>]`.
Background/Introduction tag the reference file instead, e.g. `[sota_review_2026-11.md §3]`.
Numbers are copied from the archive README tables; unit means and paired Δ of P1, P2, P3 and the
D-A pilot were additionally recomputed from the episode CSVs (all matched to the reported
precision). Values marked *derived* are arithmetic on archived counts, not archived numbers.

**Placeholders.** `TODO(W1)` slots (weekend results, 27–29 Nov 2026) were all filled on 2026-11-28
(P4, S4′, D-A grid, F1, L9) and 2026-12-03 (S4b, E5/E6, L9b were added as new sections; no
`TODO(W1)` remains). `TODO(W2)` slots (L-C, L9c, F2, D-A2) were all filled on 2026-12-04 from the
verified, committed W2 archives, together with the other W2 studies (L-C2, HR, AU, S5, BL, E2b, E4,
E7/E7b, L-B); none remains. The D-A2 θ = 1 amendment was filled on 2026-12-04 (no `TODO(W2-amend2)` remains);
fill only from its archive after the lead verifies it, never from memory. The AV avoidability study
(uncommitted on 2026-12-04) is referred to only as "pending". `<!-- PROPOSED FRAMING (W2), student to
confirm -->` marks text that states the lead's proposed W2 reframing ("plasticity = safety layer, not
adaptation"); it is not the thesis's position until the student accepts it, and the student's original
framing text is kept next to it (00, 01 §1.4, 05 §5.6.8, 09 §9.6.1, 10 §10.2(d)). Plain `TODO` = open item not scheduled. `[cite-TODO]` = a work cited in an archive but not yet in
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

## Known archive discrepancies (items 1–13 found while drafting, 2026-11-27; items 14–24 on 2026-12-03; items 25–32 on 2026-12-04)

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
    (R1 §5 replaced it). *(Resolved: F1 rewrote it, see Chapter 9 status.)*

Found 2026-12-03 (W2 Track G), not fixed in the archives:

14. **`archive/P4_dr_ceiling/README.md` line 7** says "103,200 evaluation episodes"; its own §1 table
    and §10 log give 28,800 reference + 32,400 new = 61,200 main episodes (+ 2,700 sanity, + 4,200
    training collection). 103,200 is not explained anywhere. Chapters quote 61,200.
15. **P4 TL;DR 5 / §4.4(3) and D32**: "DR helps on the end gaps, ThreshAdapt on the U cul-de-sacs".
    P4's own per-layout table (`analysis/criteria_p4.md`) and P3 §3 show ThreshAdapt also large on
    end gaps 121 / 120 / 17 (+47 / +53 / +32 pts on PC 2; +48 / +46 / +35 on PC 1); it does nothing
    only on end gaps 75 / 79, which are where DR gains most. Chapter 5 §5.5.2 uses the precise version.
16. **`archive/L9b_walker_followups/README.md` §3** says the untuned walker falls "in 65–81 % of
    held-out episodes" at 16/8 levels; L9 §5b includes L16 s2 d5 r1 at 529/840 = 63.0 % (L9 TL;DR:
    "+63 to +81 pts"). Chapter 7 uses +63 to +81.
17. **`archive/R6_literature_2026-11-28/README.md` Topic 4, implication 1** still reads "Our D-A
    result (16 levels OK, …)"; only the context note at the top carries the 2026-11-28 erratum.
18. **D25's pre-stated prediction** ("DR-frozen absorbs most of the cmd_latency ThreshAdapt gain, less
    of the trap gain") was falsified by P4 (DR +1.4 of +3.6 under latency, +8.3 of +18.6 on E1), but
    neither the P4 README, D25 nor D32 records the outcome. D25's headroom regression was never run.
    Chapter 5 §5.5.2 and Chapter 10 §10.2(a) report it.
19. **D31 main text** still says "16-level memristors are not usable"; the L9b amendment inside the
    same entry revises it (fine-tuned: 7.4 % falls). The main text is not marked as superseded.
20. **D30 "Result" bullet** lists the S4′ latency pass (+1.4 [+0.1, +2.7]) as met; the E5/E6
    amendment in the same entry reports its non-replication (+0.8 [−0.8, +2.3]). Not a conflict, but
    anyone reading only the "Result" bullet gets the wrong picture.
21. **S4b, E56, L9, L9b, P4 README headers** say "Nothing here is committed (the lead commits)"; all
    were committed in W1 (W1 log). Cosmetic.
22. **`docs/references/compute_environments.md`** lacks PC 1's RAM and MuJoCo version, which the
    reproducibility discussion would need.
23. **Frozen SNN v2 at steer_bias 0.7 rad/s** is 46.4 % (P4/S4′, seeds 8000–8039), 50.4 % (E6, seeds
    9500–9539) and 48.2 % (E5 window, seeds 9600–9639); ThreshAdapt − Frozen −25.1 / −29.6 / −26.8.
    Different seeds, all PC 2; not a conflict, but always quote the study with the number.
24. **`competition/`** slides/report may still quote the pilot's "16-level +8.8" (flagged by the W1
    lead, rule 3: not touched; not checked here).

Found 2026-12-04 (W2 Track G2), not fixed in the archives:

25. **Lead's recomputed CIs vs archive READMEs (bootstrap re-draws, point estimates identical).** The W2 log
    (`archive/W2_session_2026-12-03/README.md`) quotes the lead's own recomputations, which differ in the last
    digit from the archive READMEs and `sota_decisions.md`: S5 steer_bias [+10.8, +14.9] vs [+10.9, +14.9],
    latency [−4.6, −1.7] vs [−4.7, −1.6]; D-A2 A1 [7.5, 11.9] vs [+7.5, +11.8], A2 [−0.4, 5.7] vs
    [−0.3, +5.6]; BL escape [6.3, 17.4] vs [+6.2, +17.6], TA − escape [−1.3, 15.1] vs [−1.0, +15.4],
    TA+escape − escape [7.6, 21.7] vs [+7.7, +21.3]; E7 rule − DR3 [2.0, 4.8] vs [+2.1, +4.8], DR3 −
    Frozen [−7.4, −4.3] vs [−7.5, −4.4]; E7b rule − shuffled [−0.9, 1.2] vs [−1.0, +1.2]; E2b ThreshAdapt
    [−5.5, −1.9] vs [−5.6, −1.8]; L-C H1 −5.87 [−7.37, −4.33] vs −5.9 [−7.4, −4.3] (rounding). L-B: the lead's
    unit-level CIs are narrower than the archive's hierarchical ones (acknowledged in the log). **Chapters quote
    the archive README values.**
26. **D-A2 README, A2 CI** differs inside the same README: [−0.3, +5.6] (main results table) vs [−0.4, +5.6]
    (outcome-split table). Ping-pong reversal rate: "88–99 %" in the headline vs 87.5 % (A5 rule) in the §6
    table. Chapter 6 uses the main table and "87.5–99 %".
27. **AU vs D32/BL decomposition of the E1 ThreshAdapt gain:** AU README "−22.7 pts timeouts, +4.8 pts static
    collisions" vs D32 audit amendment / BL "−22.8 timeouts, +4.5 collisions". BL's split5 table gives −22.8 /
    static +4.8 / moving −0.3, so +4.5 is *all* collisions and −22.7 vs −22.8 is rounding. Chapter 5 quotes AU's
    cell rates (27.3 → 4.6 %, 29.9 → 34.7 %).
28. **`archive/L9c_device_walker/README.md` §1** repeats "falls in 65–81 % of episodes … 8–17-level memristors",
    the same imprecision as item 16 (L9 §5b: 63.0 % for L16 s2 d5 r1). Chapters use +63 to +81.
29. **W2 return brief, "offline ceilings are +23 pts (E7, HR, D25 outcome 2)":** +23.5 is the steer_bias
    ceiling gap only; HR / D25 outcome 2 give +7.2 to +50.4 across the four phase-1 shifts. Chapters 5 and 10
    quote the range and give +23.5 as the held-out family's value.
30. **Frozen SNN v2 on steer_bias 0.7 (extends item 23):** S5 48.1 % (fresh seeds 4200–4239 / 4300–4319);
    E7/E7b 46.4 % (the P4 units, consistent with P4/S4′). Not a conflict; always quote the study.
31. **F1 vs F2 BRAM budgets:** F1's memory budget (SR e-prop 72 % of a Zynq-7020) and F2's estimate (SR
    write-back 117 BRAM36 = 84 %) count different things (F2 adds recordings, traces and the anchor copy); the
    F2 README does not reconcile the two. Likewise F1's e-prop LEARN ≈ 82k cycles vs F2's PE_LEARN 101k cycles
    are different designs. Chapter 9 §9.6.1 states the scope difference.
32. **L-C2 vs D33 / ROADMAP speeds:** L-C2 TL;DR "0.40–0.42 vs 0.46 m/s" vs its exploratory table (0.399 /
    0.418 / 0.410 vs 0.464). Rounding; Chapter 7 uses the table.

Thesis numbers that disagreed with their archive source and were corrected on 2026-12-03:
05 §5.5.2 cmd_latency Frozen 49.8 → 49.7 % (the CSV value is exactly 49.75 %, a rounding tie; the
archives print 49.7, so the thesis now does too); 05 §5.5.2 "effects have the same sign on all three
nets" was false for DR-frozen − Frozen (recomputed per net: consistent only on E1 and no shift); 05 §5.5.3 "all three networks agree in
sign" was not true for the no-shift cell (+2.0 / −0.3 / −1.3); 07 §7.8 device falls "+65–81" → "+63 to +81" pts;
07 §7.8 L-C demo fall attributed to the MLP walker → spiking walker; 07 §7.8 PPO ΔCoT sign;
09 §9.3 / Table 9.1 (SNN v2 int8 "not yet checked", e-prop trace memory 55,808) → F1 results;
05 §5.4.7, 10 §10.1/§10.3, 00, 11 stale statements (missing DR/ceilings, "H3 not started",
"locomotion single-seed", E5/E6/PPO/encoder listed as future work); 06 src tag "Proposed powered
grid" → "Powered grid design".

Thesis text that disagreed with an archive and was corrected on 2026-12-04 (W2 Track G2):
06 §6.5.3 and 10 §10.4 "≈ 2×10⁷ write pulses per 30 episodes" → ≈ 1–1.7×10⁶ (D-A tier-1 cumulative-counter
erratum); 06 Table 6.3 / 10 Table 10.1 / 10 §10.3 item 6 "L32 linear keeps 101 %" and device-cost contrasts →
marked n_eff = 3, not significant at net level (BL `da_n3.md`); 05 §5.5.2, 05 §5.6 (now §5.7), 10 §10.2(a),
11 item 6 "the headroom regression has not been run" → run (HR, flat); 10 Table 10.1 "H1 restated: not tested
(M10)" and 10 §10.3 item 12 "M10 was never run" → tested once (E7/E7b), not supported; 10 §10.3 item 2 "L-C
pending" → L-C result; 07 §7.9 "task failures unchanged" now carries the L9b erratum value (−2.2 [−6.4, +1.8]);
07 §7.9 PPO now carries the replay-divergence caveat; 07 §7.8 L-C demo marked superseded; 05 §5.4.1 "second
half pending" → added by P4; 03 §3.3 mover description ("bounce off walls") → movers also pass through static
obstacles; 03 §3.3 fall definition → misses collapsed robots; 03 shift table "used in" columns updated; 11 items
on M10/E7/L-B/L-C/L9c/D-A2 marked done. Flagged, **not** changed (student's text or historical wording):
05 §5.4.3 "ThreshAdapt breaks the oscillation at walls … that otherwise runs to the 60 s timeout" (P3 wording;
the audit found most frozen E1 timeouts are motionless brake deadlocks, 9/16, and 7/16 wandering loops — a W2
pointer was added after it); "all nine shifts tested" for the gate (00, 01, 10 §10.2(b)) now undercounts — the
gate is also ≡ Frozen on the three E4 world shifts (abstract amended, the others left).

## Rules for editing these chapters

* Only this folder is edited by the writing track; archives are not changed from here.
* When a new weekend result lands: copy numbers from its archive README, recheck against the CSV,
  add the source tag, update the status table above.
* Keep negative results in the main text, with their equivalence bounds.
