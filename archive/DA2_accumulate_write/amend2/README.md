# D-A2 amendment 2: θ = 1-step hysteresis write threshold (+ write-verify)

**Date:** 2026-12-03 22:30 – 2026-12-04 06:27 · **Machine:** PC 2 (MuJoCo 3.17.0) · 3 workers
· Parent: `../README.md`

![amendment 2](fig_amend2.png)

## Question

D-A2 found two things about the 12-bit accumulate-then-write buffer with a θ = ½-step write
threshold (A1):
* it recovers the full e-prop gain on realistic 16-level devices (95 % [70, 125]);
* but 88–99 % of its writes immediately reverse the previous one ("ping-pong"), at 3× the write
  traffic of per-update stochastic rounding (SR).

**Does a hysteresis threshold (write only when |acc| ≥ 1 nominal step) keep the gain while cutting
the write traffic? If ping-pong was helping, θ = 1 should lose gain.**

## Lock (written before any A7/A8/A9 episode)

`../preregistration_amendment2.json`, sha256 `1177095bdeab9dbe66da886110e134e7f200c22ce7553e0e905c26a78a2699dd`.
* File time 2026-12-03 22:30:38. The first episode of the chain (the A1 bit-identity re-run) began
  after it. The analysis script refuses to run if the hash differs.
* The lock is labelled **post-hoc-motivated** (by the A1/A3 traffic finding). Its arms form their
  own Holm family and cannot change earlier verdicts.

Arms (120 paired units: nets 0–2 × seeds 7000–7039, P1 protocol):

| id | name | role |
|---|---|---|
| A7 | `e-prop dev L16 nl2 s2 d5 acc12 th1 SNN` | primary |
| A8 | `e-prop dev L8 nl3 s5 d5 acc12 th1 SNN` | secondary |
| A9 | `e-prop dev L16 nl2 s2 d5 acc12 th1 wv SNN` | secondary: write-verify |

**What write-verify means here.** It is a *read-back carry*. After each write the buffer subtracts
the change the device actually made, not the nominal n pulses. Nonlinear step sizes, c2c noise and
clipping at the bounds are then corrected by later writes. Token `wv` in
`src/nmc/controllers/eprop_device.py`.

**Pre-registered tests and rules:**
* Primary P1: A7 vs the matched Frozen dev (Holm over A7/A8/A9).
* Primary P2: A7 vs A1, TOST ±5 pts plus two-sided t.
* Secondary: per-unit write-traffic ratio ("cut" = upper CI bound < 0.5), reversal rate, outcome
  split, A8 vs A2, A9 vs A7.
* Verdict rules, in this order of precedence:
  * **PING-PONG WAS HELPING** if A7 − A1 is significantly < 0;
  * **KEEPS GAIN AND CUTS TRAFFIC** if P1, P2 and the traffic criterion all hold;
  * **KEEPS GAIN, TRAFFIC NOT CUT** if P1 and P2 hold;
  * otherwise INCONCLUSIVE.

**Fixed, not tuned:** 12-bit buffer, stochastic rounding into the buffer, θ = 1, nominal carry
(A7/A8).

**Reused rows (PC 2):**
* tier-1 matched Frozen dev and float arms;
* A1/A2 from `../episodes_da2.csv`.

## Bit-identity (before the evaluation; the chain stops on a mismatch)

`bitcheck/bitcheck_amend2_summary.json`, `all_identical: true`. All checks are against archived
PC-2 rows.

| re-run | result |
|---|---|
| tier-1 default unit `e-prop dev L16 nl2 s2 d5 SNN` (net 0, seed 7000) | 30/30 |
| P1 unit `e-prop SNN` (net 0, seed 7000) | 30/30 |
| A1 re-run with the new reversal counter (nets 0–2 × seeds 7000–7001) | 6 × 30/30 vs `../episodes_da2.csv` |

The amendment-2 code (the `wv` token and a reversal counter in the buffered arms' side-car only)
leaves every existing path unchanged. Unit tests: `tests/test_eprop_device_acc.py`, 24/24 with
`tests/test_eprop_device.py`.

## Results (120 units; `amend2_analysis.md`, `amend2_summary.json`)

Ideal gain: e-prop SNN − Frozen SNN = **+10.2 [+8.5, +11.8]** pts.

| arm | success | Δ vs matched Frozen dev [95 % CI] | Holm p | **gain retained [95 % CI]** | vs twin | Δ vs twin [95 % CI] | p | TOST ±5 p |
|---|---|---|---|---|---|---|---|---|
| A1 θ = ½ (earlier lock) | 27.6 % | +9.7 [+7.5, +11.8] | — | 95 % [70, 125] | — | — | — | — |
| **A7 θ = 1** | 21.8 % | +3.8 [+1.7, +5.9] | 6e-4 | **38 % [16, 61]** | A1 | **−5.8 [−7.7, −4.0]** | 2e-8 | 0.81 |
| A9 θ = 1 + write-verify | 23.5 % | +5.6 [+3.3, +7.8] | 7e-6 | 54 % [32, 81] | A7 | +1.7 [−0.0, +3.4] | 0.057 | 2e-4 |
| A2 θ = ½, 8-level (earlier lock) | 22.6 % | +2.7 [−0.3, +5.6] | — | 26 % [−3, 57] | — | — | — | — |
| **A8 θ = 1, 8-level** | 9.1 % | **−10.8 [−13.8, −7.9]** | 1e-10 | −106 % [−144, −74] | A2 | −13.5 [−15.2, −11.7] | 4e-29 | 1 |

Matched Frozen dev: L16 18.0 %, L8 19.9 %. Per-net Δ vs matched Frozen dev:
* A7: +4.4 / +1.8 / +5.3;
* A9: +7.4 / +5.2 / +4.1;
* A8: −3.0 / −15.8 / −13.6.

Learning curve (DiD late − early, vs matched Frozen dev): A7 +4.5, A9 +4.2, A8 +1.7.

**Write traffic and reversals** (pre-registered secondary; both plastic layers, cumulative over 30
episodes):

| arm | pulses per unit | twin pulses | per-unit ratio [95 % CI] | traffic cut (< 0.5)? | reversing writes |
|---|---|---|---|---|---|
| A7 θ = 1 | 1.80×10⁶ | A1 6.81×10⁶ | **0.266 [0.260, 0.271]** | yes | 86.0 % [85.2–86.9] |
| A8 θ = 1, 8-level | 2.52×10⁶ | A2 1.12×10⁷ | 0.228 [0.223, 0.233] | yes | 91.7 % |
| A9 θ = 1 + wv | 2.15×10⁶ | A7 1.80×10⁶ | 1.20 [1.17, 1.23] | no | 84.4 % |
| A1 θ = ½ (6 re-run units) | — | — | — | — | 89.2 % |

For reference, tier-1 per-update SR on L16 realistic: 2.18×10⁶ pulses per unit.

**Outcome split vs matched Frozen dev** (pts [95 % CI]):

| arm | Δ success | Δ timeout | Δ static | Δ moving | Δ fall |
|---|---|---|---|---|---|
| A1 θ = ½ | +9.7 | +2.0 [+0.4, +3.6] | −10.1 [−12.2, −7.8] | +1.8 [−0.3, +4.0] | −3.5 [−4.6, −2.4] |
| A7 θ = 1 | +3.8 | +2.3 [+0.7, +3.8] | −8.8 [−10.9, −6.7] | +3.6 [+1.6, +5.5] | −0.9 [−2.2, +0.4] |
| A9 θ = 1 + wv | +5.6 | +1.3 [−0.5, +3.0] | −7.7 [−9.9, −5.6] | +2.8 [+0.6, +4.9] | −1.9 [−3.1, −0.7] |
| A8 θ = 1, 8-level | −10.8 | +3.4 [+1.0, +5.6] | −1.4 [−4.7, +2.0] | +5.5 [+3.1, +7.9] | +3.3 [+2.3, +4.4] |

## Verdict (pre-registered rules)

**A7: "PING-PONG WAS HELPING".**
* P1 holds: A7 beats its frozen device (Holm p 6e-4, +3.8).
* But A7 is significantly below A1 (−5.8 pts, p 2e-8), and not equivalent to it (TOST p 0.81).
* The traffic criterion is met (ratio 0.27).

The hysteresis threshold trades about three-quarters of the write traffic for about 60 % of the
recovered gain.
* **A8** is significantly *worse* than its frozen device: θ = 1 breaks learning on harsh 8-level
  devices.
* **A9**, write-verify, raises A7 by +1.7 [−0.0, +3.4] pts (p 0.057, n.s.; TOST-equivalent to A7
  within ±5). It costs 20 % more pulses and does not reach A1.

## Reading

* **The exploratory diagnosis was wrong.** It said θ = 1 "removes the ping-pong" (0–0.6 %
  reversals on a 400-decision window of one screening unit). Over 30 episodes θ = 1 still has 86 %
  reversing writes, almost as many as θ = ½ (89 %); the writes are just about 4× rarer. The
  reversals are mostly the genuine sign alternation of the e-prop / anchor updates, not a
  threshold artefact. Debug-log update:
  `docs/debug-log/2026-12-03_da2-accumulator-tie-toggling.md`.
* **The extra writes are useful dither** (exploratory interpretation). With θ = ½ a 16-level
  device spends time on both levels around a target weight, so its time-averaged conductance
  carries more resolution than one level. With θ = 1 the device stays on one level until a full
  step has accumulated.
* Gain tracks write count across all the arms:

  | arm | pulses per unit | gain retained |
  |---|---|---|
  | SR (tier 1) | 2.2×10⁶ | 24 % |
  | θ = 1 | 1.8×10⁶ | 38 % |
  | θ = 1 + wv | 2.2×10⁶ | 54 % |
  | θ = ½ | 6.8×10⁶ | 95 % |

  This is consistent with "write resolution in time" being the resource. It is correlational
  across differently designed arms, so it is exploratory.
* **Hardware consequence.** On 16-level devices the full gain costs about 3× the SR write
  energy/endurance (θ = ½). The cheaper write schemes keep only a quarter to a half of the gain.
  32-level devices with plain SR (tier 1: 91–101 %, 2.4×10⁶ pulses) remain the efficient option.

## Episode replays (pre-registered selection; frames checked by eye)

Net 0, seed 7002, episodes 20–29. Selection rule:
* (a) the latest episode where A1 and A7 differ: **episode 27**;
* (b) the latest A7 failure: **episode 28**.

Replaying from episode 0 matches the CSV rows 6/6 (`replay_gifs.log`). Panels: Frozen dev L16 |
A1 θ = ½ | A7 θ = 1. Red is what the net sees (beams 8–13 dead from 0.5 s); grey is the true scan.

| episode 27 (divergent) | episode 28 (failure) |
|---|---|
| ![ep27](gif_amend2_divergent_net0_seed7002_ep27.gif) | ![ep28](gif_amend2_failure_net0_seed7002_ep28.gif) |

* **Episode 27.** The start is at the right wall, facing south; the goal is lower centre-left.
  * **Frozen device:** goes down the wall, turns back up and hits a static obstacle on the right
    at 8.4 s.
  * **A1:** turns west early, towards the upper left and away from the goal. It wanders around the
    central obstacle cluster with loops for the whole episode: timeout at 60 s.
  * **A7:** drives south along the right wall, then west along the bottom edge, and reaches the
    goal at 10.8 s.
  * So on this unit and episode the hysteresis arm wins. This is one of the episodes where A1's
    adapted policy wanders, a reminder that the 5.8-pt average gap is not visible in every episode.
* **Episode 28 (all three fail).** The start is central; the goal is upper left; two moving
  (orange) obstacles are close to the start.
  * **Frozen device:** hit by a moving obstacle at 4.8 s, almost immediately.
  * **A7:** moves north, makes a small loop next to the obstacle group at the start, and is hit by
    a moving obstacle at 14.8 s.
  * **A1:** gets out north-west towards the goal area. It then loops in the upper centre for about
    30 s and is hit by a moving obstacle at 47.7 s.
  * Every failure here is a moving-obstacle collision, consistent with the rise in moving
    collisions in all plastic arms' outcome split (+1.8 to +3.6 pts).
* Animated key figure: `amend2.gif`. Frame 1 shows the tier-1 SR curve, frame 2 adds θ = ½, and
  frame 3 adds θ = 1, write-verify and the traffic panel.

## Caveats

* A9's write-verify is a read-back *carry*, not an iterative program-and-verify loop. It assumes a
  noiseless read.
* The 12-bit width was chosen on screening seeds for θ = ½; it was not re-screened for θ = 1. The
  integrated-update fidelity criterion does not depend on θ.
* The dither interpretation is exploratory. A direct test would be θ = ½ with the reversing writes
  suppressed only where they cancel within k decisions.
* Single machine (PC 2); 3 trained networks; same anchor in all arms.

## Reproduce

```
archive/DA2_accumulate_write/amend2/run_amend2.sh      # gate + A7/A8 + A9 + replay GIFs (3 workers)
.venv/bin/python scripts/da2_amend2_analysis.py        # read-out, fig_amend2.png, amend2.gif
```

## Files

* `episodes_amend2.csv`: A7, A8, A9, one row per episode.
* `amend2_analysis.md`, `amend2_summary.json`, `weightlog_summary_lastep_amend2.csv`.
* `fig_amend2.png`, `amend2.gif`.
* `gif_amend2_divergent_net0_seed7002_ep27.gif` (356 KB), `gif_amend2_failure_net0_seed7002_ep28.gif`
  (358 KB), `replay_gifs.log`.
* `bitcheck/`, `a1_rerun/` (episodes + weight logs with the reversal counter), `check_bitid.py`.
* `run_amend2.sh`, `run_amend2.log`.
* `weightlog/`, `a1_rerun/weightlog/`: raw side-cars (gitignored; the summary CSV is kept).
* Code: `src/nmc/controllers/eprop_device.py` (`wv`, reversal counter; additive),
  `scripts/da2_amend2_analysis.py`, `scripts/da2_replay_gifs.py --amend2`,
  `tests/test_eprop_device_acc.py`.
