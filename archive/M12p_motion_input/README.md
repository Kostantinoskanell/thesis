# M12p — Motion-aware SNN v2 input (slow event trace) + DAgger in mover worlds, measured against T1

_2026-12-04 07:20 → 11:40 EET (idle 08:38–11:00, usage-limit pause, see §2) · Track M12p of W2 · PC 2 (Linux,
MuJoCo 3.17.0, Python 3.11.17) · ≤ 4 collection / eval workers, `OMP_NUM_THREADS=1`, peak RSS of all M12p processes
4.1 GB (`logs/rss.log`, 60 s samples), GPU ≤ 1.5 GB, about 3.3 GPU-minutes of training epochs · nothing committed._

**Why.** AV (`../AV_avoidability/`) showed that the moving-obstacle floor of Frozen SNN v2 is mostly a
student–teacher gap:
* Frozen SNN v2 has 15.5 % moving collisions with no shift, and 37–56 % under the E4 shifts.
* Its own T1 teacher avoids 96 / 78 / 90 % of those collisions; velocity information is the key.
* The student commits too late: 75 % of its collisions are unavoidable 1 s before impact, but only 13 % at 2 s.

M12 was re-scoped to give the student motion information and DAgger it in mover worlds. This is the bounded pilot.

## TL;DR — a pre-registered negative result

1. **Design.** Option B′, a slow synaptic trace on SNN v2's existing sigma-delta LiDAR events (§1):
   * 64 extra inputs, tr ← 0.9·tr + ev, τ = 0.38 s;
   * the network is unchanged (ALIF 512-512, T = 5, reset per decision, membrane readout);
   * warm start from SNN v2 with the new weights at exactly 0;
   * 3 DAgger rounds (600 shared teacher-driven + 2 × 200 own on-policy mover-world episodes, T1 labels) for
     3 training seeds;
   * a **same-recipe control** with SNN v2's own input, trained the identical way.
2. **The stop rule fired.** On fresh screening seeds, the pooled in-distribution moving-collision rate was
   motion 40.7 % vs control 40.1 % vs Frozen 40.6 %. Motion was not below the control, so the evaluation ran at
   the pre-registered reduced size: 20 E4 seeds × 3 nets × 30 episodes × 4 conditions per arm.
3. **Primary (Holm over 9; per-seed paired differences, seed-bootstrap 95 % CI).** Nothing helps. The only
   significant cell is harmful:

   | | none | fast ×5 | crowd +9 |
   |---|---|---|---|
   | motion − Frozen, moving % | +1.2 [−0.2, +2.8] n.s. | −1.8 [−3.2, −0.4] n.s. (Holm 0.15) | +0.1 [−1.9, +2.2] n.s. |
   | motion − Frozen, success % | **−2.4 [−3.8, −1.0] hurts (Holm 0.045)** | +0.9 [−0.4, +2.3] n.s. | −2.1 [−3.6, −0.6] n.s. (Holm 0.14) |
   | motion − control, moving % (motion-information effect) | +0.2 [−1.3, +1.8] n.s. | −1.0 [−2.7, +0.7] n.s. | −0.7 [−3.0, +1.7] n.s. |

4. **Gap closed** (Frozen → T1 on moving %): **−8.9 % [−22.8, +1.3]** (none), **+4.1 % [+0.8, +7.0]** (fast),
   **−0.2 % [−6.9, +5.8]** (crowd). The gaps themselves are 13.7 / 44.9 / 32.3 pts.
   * The control closes −7.3 / +1.9 / −2.2 %.
   * Pre-registered verdicts:
     * "motion-information effect": **NOT SUPPORTED**;
     * "closes the gap vs Frozen": **NOT SUPPORTED**;
     * "no-shift non-inferiority (−3 pts)": **NOT SHOWN** for motion (Δ −2.4, 90 % lower bound −3.7, p 0.21).
       The control is non-inferior (Δ −1.2, p 0.02).
5. **Held-out pursuer (secondary).**
   * Motion − Frozen: moving −2.3 [−3.7, −0.8] (Holm 0.083, n.s.), success +0.7 [−0.6, +1.8].
   * Gap closed 22.6 % [8.4, 39.3] of a small 10.3-pt gap. That is a point estimate, not significant after Holm.
   * Motion − control: moving −1.3 [−3.2, +0.7].
6. **Where moving collisions went.** Motion converts a few moving collisions into **static** ones:
   * static +0.8 to +1.7 pts vs Frozen in every condition;
   * on crowd this is Holm-significant (+1.7 [+0.7, +2.7], Holm 0.039).
7. **Why nothing moved (EXPLORATORY diagnostics, §5).**
   * The trace *is* used: its layer-1 current exceeds the fast-event current, and zeroing it changes 9–12 % of
     decisions.
   * But on unseen mover-world data **all three nets agree with T1 on 59–60 % of decisions**. Frozen ≥ control ≈
     motion. The DAgger recipe did not raise imitation fidelity at all.
   * Closed loop, 77–88 % of episode outcomes are identical to Frozen's, and "rescued" episodes roughly equal
     "lost" ones (e.g. fast: 128 vs 121).
   * Reading: in this pilot the limit is fitting T1. Having the input did not help.
8. **Checks.**
   * Bit-identity before the prereg: **360/360** rows. That covers:
     * E4's frozen SNN v2 unit and the P1 unit (Frozen SNN + e-prop SNN);
     * Frozen through `e4_runner` on 3 E4 evaluation units, all 31 E4 columns except the controller name;
     * the zero-init motion controller ≡ E4 Frozen on 2 units;
     * T1 / MPC-exact re-runs ≡ AV rows on 4 units (36 columns, all except timing).
   * `tests/test_world_shifts.py` + `tests/test_m12p_motion.py`: **17/17** pass.
   * GIF replays ≡ logged rows: **32/32**.
   * All 31 files hashed in the prereg are unchanged.

![outcomes](figures/fig_m12p_outcomes.png)
![forest](figures/fig_m12p_forest.png)

## 1. Design note: which motion input? (choice fixed before training in `preregistration.json` "design_choice"; prose written during training)

**What SNN v2 already sees.** 41 analog features (32 nearness values + 9 goal / velocity scalars) plus 64
sigma-delta event channels (ON / OFF per ray, θ = 0.01 nearness = 8 cm). The network state is reset at every
decision. So the only motion signal is **one decision's** event vector. At 25 Hz a 0.15–0.4 m/s mover moves a ray's
range by 0.6–1.6 cm per decision, so a ray fires an event only every ~3–10 decisions: in a single decision the
event vector is mostly zeros and says almost nothing about speed or direction. That fits AV's finding that the
student commits too late (75 % of collisions unavoidable 1 s ahead, 13 % at 2 s).

**Options.**

| option | what | velocity info | neuromorphic / FPGA cost | prior evidence in this repo |
|---|---|---|---|---|
| A. scan history / range rate | stack k past range frames, or near(t) − near(t−k) | direct, dense | dense analog MACs: 32k × 512 per decision, k × 32 registers; not event-based | MLP ON/OFF motion channels helped the MLP (+5 pts T2) but not the rate-coded SNN |
| B. multi-threshold / delayed sd channel | extra slow-θ or delayed event channel | coarse; still a one-decision snapshot | event-driven, cheap | LGMD sectors (−1.1) and ego-cancelled events (+0.9, fragile) failed in T2 S3 |
| **B′. slow synaptic trace of the existing events (chosen)** | tr = 0.9 tr + ev per event channel (τ = 0.38 s), appended as 64 inputs | per-ray range rate (trace magnitude) + bearing direction (spatial ON/OFF wake pattern) over the last ~10 decisions | event-driven: a slow current accumulator per layer-1 neuron, I ← λI + W[:, j] per input event, plus one decay per neuron per decision; no extra sensor processing | sd events themselves were the best S3 input (+4.7) |
| C. stronger recurrence / carried state | carry membrane / adaptation across decisions | implicit | free in hardware | T2 carry failed closed loop (copycat, −19…−43 pts); S5 DAgger only partly rescued it |

**Why B′.**
* It is the smallest additive change that gives a spiking net temporal integration of motion: the same events, a
  second synaptic pathway with a slow time constant.
* Multi-timescale synapses and heterogeneous time constants are a standard SNN tool for temporal tasks:
  * Perez-Nieves, Leung, Dragotti & Goodman 2021, *Nat. Commun.* 12:5791, doi:10.1038/s41467-021-26022-3: per-neuron
    membrane **and synaptic** time constants help on temporally complex tasks;
  * Fang et al. 2021, *ICCV*, pp. 2661–2671, arXiv 2007.05785: learnable membrane time constants (PLIF).
* Event-based time-to-contact can be estimated directly from an event stream, updated per event: Clady et al. 2014,
  *Front. Neurosci.* 8:9, doi:10.3389/fnins.2014.00009 (neuromorphic vision sensor on a wheeled robot, compared with a
  laser range finder).
* *(Verified by web search 2026-12-04 in M12f; the M12p draft had cited them from memory, and the Clady sentence there
  said "integrating event rates over a short window", which misdescribed the method.)*
* `docs/references/` and R6 / R7 contain no specific method for this, only the motivation: Hart et al. 2021, as cited
  by T2 (missing velocity hurts dynamic avoidance), R6's G-TTC looming gate, and `neuromorphic_robotics.md`
  (event-enhanced SNN for dynamic obstacles, arXiv 2310.02361).
* It keeps the network reset per decision. The trace is input-side state like the sd accumulator, so it avoids
  option C's copycat failure mode. Ego-motion events depend on the robot's own past actions, so a weak copycat
  channel remains. On-policy DAgger is the standard remedy, and the pre-registered recipe uses it.
* Warm start: the 64 new input columns start at exactly 0, so the init net *is* SNN v2. Checked: 289 / 289
  decisions with identical `out_sum`, and 60 / 60 closed-loop rows identical to E4's Frozen rows (bit-check).
* λ = 0.9 was fixed a priori; no variant was screened. τ ≈ 10 decisions integrates 1–3 events of a slow mover per
  ray and stays well inside the 1–2 s window in which AV's collisions become unavoidable.

## 2. Protocol, hashes, timing

| item | value |
|---|---|
| prereg | `preregistration.json`, sha256 **`1b454c42…c1ab`**, written **07:34:18** (`scripts/m12p_prereg.py`; 31 code / config / weight files hashed, all unchanged at the end) |
| training lock | `trained.json` (sha256 of the 6 final checkpoints), sha256 `05221476…6960`, written 08:26:45; the runner refuses other files |
| screening | launched 08:27, done 08:37:27: 270 units × 30 = 8,100 eps (motion / control / Frozen × 3 nets × 56000–56009 × none, fast ×5, crowd +9) |
| choice | `choice.json`, sha256 **`06b56958…6160`**, written **11:02:05** by `scripts/m12p_choose.py`, mechanically: M = 40.67 % ≥ C = 40.15 % → **stop rule, n_eval_seeds = 20** |
| evaluation | launched 11:02:11, 20.7 min, 480 units × 30 = **14,400 eps** (motion + control × 3 nets × 53000–53019 × 4 conditions); Frozen (E4 rows) and T1 (AV rows) were reused after the bit-check |
| seeds | `seed_scan.json`: 21,855 CSV, 17 JSONL, 97 npz `seeds` arrays scanned, **0 hits** for collection env seeds 7.70–7.80 M and screening seeds 56000–56019 / 5.600–5.602 M |
| training data | round 1200: 600 teacher-driven eps (T1 96 % success, 5.8 min, 4 workers); 12 on-policy rounds of 200 eps (1.9–2.4 min each); all `data/m12p/` (129 MB, git-ignored; rounds 0–9 are symlinks to `data/p4/`) |
| training compute | 18 fine-tunes × 4 epochs, ≈ 11 s of epochs each (197 s in total) + ~1 min of CPU dataset build each; GPU memory ≤ 1.5 GB (shared with LC3) |
| episodes | screening 8,100 + evaluation 14,400 + bit-check 360 + collection 3,000 + GIF replays |

**Pre-prereg runs (disclosed in the prereg).**
* Unit tests.
* Zero-init check: 289/289 decisions with identical `out_sum`.
* A 4-episode collection smoke on rid 1299 (env seeds 7,799,000–003, discarded) and a 1-epoch training smoke
  into the scratchpad.
* The shared teacher round 1200 (training data only).
* The 360-row bit-check.

**Interruption.** The session hit the usage limit at about 08:38, right after screening finished (08:37:27,
8,100/8,100 rows, 0 duplicates), and resumed at 11:00. No process died mid-run and no row was lost or re-run. The
only effect is that choice.json (11:02) and the evaluation came 2.4 h after screening.

**Deviations.**
* The rule allows ≤ 4 workers. During the evaluation, one extra single-thread diagnostic process (the
  offline-agreement check, about 3 min) ran next to the 4 workers.
* `m12p_figures.py` (not in the prereg list) was edited after the analysis, for layout only.
* Nothing else.

## 3. Training curves (`figures/fig_m12p_training.png`, `analysis/training_curves.json`)

![training](figures/fig_m12p_training.png)

* **Best-val accuracy per round**: motion 0.761 / 0.765 / 0.772 → 0.731 / 0.725 / 0.747; control 0.760 / 0.763 /
  0.772 → 0.727 / 0.734 / 0.734 (seeds 0 / 1 / 2, r0 → r2).
  * **Not comparable across rounds.** The validation set grows with each round's on-policy (failure-rich)
    episodes, so the decline is a harder validation set, not forgetting. See the debug log.
  * Selected epochs were 1–3.
* **On-policy success while collecting** (round 1 driven by r0, round 2 by r1; 200 eps, own seeds, not paired):
  * motion 65.0→68.5 / 71.5→67.0 / 61.5→76.5 %; control 67.0→76.0 / 71.0→68.5 / 67.5→70.0 %.
  * Moving collisions 22–33 % in both arms.
* **Trace weights.** In the final motion nets the trace input weights have mean |w| 0.008–0.009 (max 0.09), against
  0.047 for the fast event weights. The trace inputs are larger (mean 0.72, p99 3.9), so the trace current is not
  negligible (§5).

## 4. Results (`analysis/main.md`, `analysis/main.json`)

**5-way outcome split** (% of episodes: success / moving / static / fall / timeout; 1,800 eps per SNN arm and
condition, 600 for T1):

| arm | none | fast ×5 | crowd +9 | pursuer 0.45 (held out) |
|---|---|---|---|---|
| Frozen SNN v2 | 82.7 / 14.9 / 1.8 / 0.6 / 0.0 | 43.0 / 55.7 / 1.1 / 0.2 / 0.0 | 60.3 / 36.3 / 3.1 / 0.3 / 0.0 | 54.5 / 43.8 / 1.4 / 0.3 / 0.0 |
| **Motion (trace)** | 80.3 / 16.1 / 2.8 / 0.7 / 0.0 | 43.9 / 53.9 / 1.8 / 0.3 / 0.0 | 58.2 / 36.4 / 4.8 / 0.6 / 0.0 | 55.2 / 41.5 / 2.9 / 0.4 / 0.0 |
| Same-recipe control | 81.6 / 15.9 / 1.9 / 0.6 / 0.1 | 43.4 / 54.9 / 0.9 / 0.8 / 0.0 | 59.2 / 37.1 / 3.2 / 0.5 / 0.0 | 54.8 / 42.8 / 2.1 / 0.3 / 0.0 |
| T1 teacher | 98.3 / 1.2 / 0.0 / 0.5 / 0.0 | 88.3 / 10.8 / 0.5 / 0.3 / 0.0 | 95.5 / 4.0 / 0.2 / 0.3 / 0.0 | 63.7 / 33.5 / 2.2 / 0.7 / 0.0 |

(Frozen and T1 on seeds 53000–53019: same rows as E4 / AV, a 20-seed subset. Frozen no-shift 82.7 % vs E4's
82.4 % on 40 seeds.)

**Gap closed on moving %**, G = (Frozen − arm) / (Frozen − T1), seed bootstrap:

| | none | fast ×5 | crowd +9 | pursuer |
|---|---|---|---|---|
| Frozen − T1 (pts) | 13.7 | 44.9 | 32.3 | 10.3 |
| motion | −8.9 % [−22.8, +1.3] | +4.1 % [+0.8, +7.0] | −0.2 % [−6.9, +5.8] | 22.6 % [8.4, 39.3] |
| control | −7.3 % [−16.4, +0.8] | +1.9 % [−1.2, +4.8] | −2.2 % [−7.6, +3.0] | 10.2 % [−4.2, +24.5] |

**Primary** (Holm over 9): see the TL;DR table. Unadjusted, motion − Frozen on fast moving % is −1.8 (p 0.021), and
crowd success is −2.1 (p 0.017); neither survives Holm.

**Secondary** (Holm over 13):
* Static %, motion − Frozen: +1.1 (none, Holm 0.066), +0.8 (fast, 0.17), **+1.7 (crowd, Holm 0.039, hurts)**.
* Static %, motion − control: +0.9 / +0.9 / +1.6, all n.s.
* Success, motion − control: −1.2 / +0.6 / −1.0, all n.s.
* Pursuer: motion − Frozen moving −2.3 [−3.7, −0.8] (Holm 0.083), success +0.7; motion − control moving −1.3,
  success +0.3. All n.s.
* No-shift non-inferiority (margin −3 pts): motion **not shown** (Δ −2.4, 90 % lower bound −3.7, p 0.21);
  control non-inferior (Δ −1.2, lower bound −2.6, p 0.021).

**Descriptive.**
* Control − Frozen: moving +1.0 / −0.8 / +0.7 / −1.1 pts, success −1.2 / +0.4 / −1.1 / +0.3 (none / fast / crowd /
  pursuer), all CIs include 0. "More DAgger in mover worlds" did nothing either.
* Motion − T1: moving +14.9 / +43.1 / +32.4 / +8.0 pts.

**Per net** (`analysis/main.md`): no consistent sign.
* On fast ×5, motion has fewer moving collisions on 3/3 nets (−0.6 to −2.7).
* On none, motion success is lower on nets 0 and 2 (−3.6, −3.8) and equal on net 1.
* Static collisions rise on 2–3 of 3 nets in every condition.

**Hidden spike rate** (cumulative per unit): motion 0.045–0.048 vs control 0.046–0.050. The trace input does not
raise network activity.

## 5. Why it did not work (EXPLORATORY, not pre-registered)

* **The trace is consumed** (`analysis/trace_usage.txt`; motion nets, 16,413 decisions of motion seed 0's
  round-2 mover data).
  * Mean |layer-1 current|: analog 0.22–0.24, fast events 0.077–0.081, **trace 0.095–0.106**.
  * Zeroing the trace changes **9–12 %** of the chosen actions.
* **But imitation fidelity did not improve** (`analysis/offline_teacher_agreement.txt`). Each seed's nets were
  scored on the on-policy rounds of the other seeds' chains, which none of them trained on; ≈ 230k decisions
  each.
  * T1 agreement: motion 0.593 / 0.601 / 0.590, control 0.593 / 0.598 / 0.591, **Frozen 0.595 / 0.598 / 0.601**.
  * The same holds per condition (none / fast / crowd).
  * The recipe moves the policy around without fitting T1 better: the mover data is ~35 % of the training set, at
    4 epochs and lr 2e-4.
* **Closed-loop churn** (`analysis/episode_swaps.txt`; same net, same episode).
  * Episodes where Frozen hits a mover and motion succeeds vs Frozen succeeds and motion collides:
    none 74 vs 133, fast 128 vs 121, crowd 142 vs 197, pursuer 113 vs 111.
  * Control: 57 vs 96, 109 vs 107, 128 vs 163, 98 vs 102.
  * Outcomes are identical to Frozen's in 77–89 % of episodes.
* **Reading.**
  * At 59–60 % offline agreement the student reproduces T1's timing decisions only coarsely. T1's soft labels
    are often nearly tied, so the label signal that would teach "wait for the mover to pass" is weak.
  * An input that carries velocity cannot help until the student can fit those decisions.
  * Candidate next steps: longer / mover-weighted training; hard labels or a lower soft-label temperature on
    near-collision states; more on-policy rounds; a fixed unseen validation set; per-state weighting by time to
    collision. These are untested.

## 6. GIFs (`gifs/`; panels Frozen net 0 | Motion net 0 | control net 0 | T1; robot trail in the arm colour, mover trails over 2 s, pursuer red; `*_strip.png` = 6 frames, all inspected; replay ≡ log 32/32, `gifs/replay_check.json`)

Picks follow the pre-registered rules (`gifs/picks.json`):
* G1 = Frozen hits a mover and Motion reaches the goal;
* G2 = both are hit.

Because rescues ≈ losses (§5), the G1 picks illustrate churn and are not a systematic effect.

| GIF | what I see |
|---|---|
| `none_G1_seed53000_ep13` | All four take nearly the same route north to the goal. A slow mover drifts across the goal area: Frozen is hit at 17.2 s and the control at 17.9 s. Motion is a little ahead on the same line, turns left at the end and reaches the goal at 15.9 s; T1 arrives at 18.0 s. Motion's success is a **timing** difference of ~1 s. It does not wait or yield the way T1 does. |
| `none_G2_seed53000_ep14` | A long diagonal to a goal at the lower left with three slow movers near it. Motion walks straight in and is hit at 18.8 s. Frozen wanders and is hit at 25.5 s. The control makes a loop near the goal and reaches it at 32.6 s. T1 walks a direct line and passes behind a mover (20.7 s). |
| `fast_movers_G1_seed53001_ep4` | After 3 s, ×5 movers sweep long diagonal trails. Frozen and the control are side-swiped at 6.9–7.0 s on identical paths. Motion turned right at ~6.6 s; the fast mover passes ahead of it and it reaches the goal at 11.1 s. T1 brakes at 6.6 s, lets the mover pass, and reaches the goal at 10.2 s. This is the one pick where motion's late turn **resembles a reaction**, but it is a single episode. |
| `fast_movers_G2_seed53000_ep1` | All three SNNs walk identical paths and are hit at 8.0 s just before the goal by a fast mover. T1 adjusts its heading at 5.6 s, times the approach, and reaches the goal at 9.4 s. None of the students anticipate. |
| `crowd_G1_seed53000_ep0` | 12 movers; all four take almost the same line. Frozen (12.7 s) and the control (12.1 s) are hit near the goal; motion reaches it at 13.0 s and T1 at 12.3 s. Again a timing difference, not a route or yield difference. |
| `crowd_G2_seed53000_ep13` | Frozen and motion take nearly identical routes and are side-swiped at 17.0 / 17.1 s. The control is hit earlier, at 11.5 s. T1 detours north through a gap and reaches the goal at 17.2 s. |
| `pursuer_G1_seed53001_ep4` | The red pursuer spawns near the goal and closes on the robots' line. Frozen is hit at 9.9 s; motion, control and T1 reach the goal at 10.0–10.4 s on the same line. They simply arrived a fraction of a second earlier. |
| `pursuer_G2_seed53000_ep7` | The pursuer spawns between robot and goal. All four arms, **T1 included**, are hit at 9.2–10.3 s. |

**Overall reading.**
* The motion net drives like Frozen. Paths are nearly identical, and the outcome differences come from small
  timing offsets.
* In no GIF does the motion net brake and let a mover pass, which is T1's typical behaviour (AV §4).

## 7. Energy / int8 note

* **Parameters.** +64 × 512 = 32,768 input weights: 317,952 → 350,720 (+10.3 %), +32 KB at int8.
* **Event-driven cost.** The slow pathway needs one 512-wide accumulate per input event into a slow current
  register (about 8.5 events per decision measured, so about 4.4k synaptic adds), plus 512 decays per decision.
  Dense, it would be 64 × 512 = 32.8k MACs per decision.
* **Shift-only decay.** λ = 0.9 is not a power of two; 1 − 2⁻³ = 0.875 would make the decay a shift. Not tested.
* **Trace range.** The trace values reach 7.3 (p99 3.9), so they need about a u3.5 fixed-point format. Neither
  the quantisation nor the closed-loop effect of int8 was tested; F1's int8 path covers only SNN v2's 105 inputs.
* **Spike rates.** Hidden rates are unchanged (≈ 0.045). Since the arm has no benefit, none of this matters for D29.

## 8. Caveats (honest)

* **Reduced evaluation.** n = 20 seeds (pre-registered stop rule). MDE80 (2.8 · SD of the per-seed differences / √20,
  unadjusted) is 2.0–3.5 pts for the primary contrasts, roughly 3–5 pts at the Holm-adjusted α. So effects of ±1–2 pts
  cannot be excluded. The +4 % gap closure on fast ×5 (CI excludes 0) is a
  1.8-pt effect that does not survive Holm.
* **One variant, one recipe.** λ was fixed a priori; no other trace constant, input or epoch count was tried. The
  recipe (4 epochs / round, lr 2e-4, 35 % mover data) copies P4's fine-tune and may simply be too weak for any
  input change to show. The control shows the same null, consistent with that reading.
* **The control has its own on-policy rounds** (same procedure, its own rollouts), not motion's data, so
  "same data" holds only for the shared 600-episode round and the base rounds.
* **3 training seeds.** CIs are over env seeds (training-seed variance shows up only in the per-net table).
* **T1 is clairvoyant** (true mover velocities, exact law). Matching it from LiDAR may be impossible in some
  states. Here the student does not even approach T1's offline agreement on its own training distribution.
* **Diagnostics in §5 are exploratory**, chosen after seeing the result.
* Screening (56000–56009) and evaluation (53000–53019) both use E4 severities, onset 3 s. Training used a
  distribution: fast U(1, 6), crowd U{1..11}, onset U(0, 10) s.

## 9. Files

* `preregistration.json/.sha256`, `trained.json/.sha256`, `choice.json/.sha256`, `seed_scan.json`
* `bitcheck/bitcheck_result.json` (360/360)
* `runs/screen/`, `runs/ev_{none,fast_movers,crowd,pursuer}/`: `episodes_*.csv` (E4 columns), `run_*.json`,
  `weightlog/` (per-unit hidden rates)
* `analysis/main.{md,json}` (pre-registered), `training_curves.json`, `trace_usage.txt`,
  `offline_teacher_agreement.txt`, `episode_swaps.txt` (exploratory)
* `figures/fig_m12p_{outcomes,forest,training}.png`
* `gifs/*.gif`, `*_strip.png`, `picks.json`, `replay_check.json`
* `logs/`: collection, training (`train_*_r{0,1,2}_seed*.log`), `train_all.log`, `screen.log`, `eval.log`,
  `gifs.log`, `bitcheck.log`, `tests.log`, `rss.log`
* Code (all new):
  * `src/nmc/encoding/lidar_events_trace.py` (sdtrace encoder + process-local dispatch);
  * `src/nmc/controllers/snn_v2_motion.py` ("Motion SNNv2");
  * `scripts/m12p_{collect,train,make_init,chain.sh,train_all.sh,runner,choose,analysis,figures,gifs,seed_scan,prereg,rss_monitor.sh}.py`;
  * `tests/test_m12p_motion.py`.
* Weights (git-ignored): `assets/m12p/{motion,ctrl}_seed{0,1,2}.pt` (final, hashed in trained.json),
  `*_r{0,1}_seed*.pt` (intermediate), `init_motion_seed*.pt`. Data (git-ignored): `data/m12p/`.
* Debug log: `docs/debug-log/2026-12-04_m12p-dagger-no-fidelity-gain.md`.

## 10. Reproduce

```bash
export OMP_NUM_THREADS=1
.venv/bin/python scripts/m12p_seed_scan.py
.venv/bin/python scripts/m12p_make_init.py --lam 0.9
.venv/bin/python scripts/m12p_collect.py --rid 1200 --beta 1 --episodes 600 --workers 4
.venv/bin/python scripts/m12p_runner.py --exp bitcheck --workers 4
.venv/bin/python scripts/m12p_prereg.py                      # refuses to overwrite
bash scripts/m12p_train_all.sh                               # 6 chains + trained.json
.venv/bin/python scripts/m12p_runner.py --exp screen --workers 4
.venv/bin/python scripts/m12p_choose.py
.venv/bin/python scripts/m12p_runner.py --exp ev_none,ev_fast_movers,ev_crowd,ev_pursuer --workers 4
.venv/bin/python scripts/m12p_analysis.py && .venv/bin/python scripts/m12p_figures.py
MUJOCO_GL=egl .venv/bin/python scripts/m12p_gifs.py pick && MUJOCO_GL=egl .venv/bin/python scripts/m12p_gifs.py render
.venv/bin/python -m pytest -q tests/test_world_shifts.py tests/test_m12p_motion.py
```
