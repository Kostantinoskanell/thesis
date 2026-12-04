# D-A2 amendment 3: is the ½-step buffer's gain due to dither?

**Date:** 2026-12-04 11:04–16:24 · **Machine:** PC 2 (MuJoCo 3.17.0) · 3 workers · Parent:
`../README.md`

![amendment 3](fig_amend3.png)

## Question

Amendment 2 found that a 1-step write threshold (A7) cuts write traffic 4× but keeps only 38 % of
the gain. A1, with the ½-step threshold, keeps 95 %. Most of A1's writes (89 %) undo the previous
write on the same synapse. **Is A1's gain due to those frequent ±1 writes (dither), or merely to the
number and timeliness of state updates?**

## Lock (written before any screening or evaluation episode)

`../preregistration_amendment3.json`, sha256 `8ab5fecf0777b3a6f53b4e23047b9b551cdd650c3281bb6c877506741621f36d`.
It is labelled post-hoc-motivated and has its own Holm family.

**Arms** (realistic L16 nl2 s2 d5, 12-bit buffer, 120 paired units, P1 protocol):

* **A10 (primary), cancel suppression:** `e-prop dev L16 nl2 s2 d5 acc12 cs<k> SNN`.
  * Same as A1, but a write that would reverse the same synapse's previous write within k decisions
    is withheld.
  * The buffer is not debited, so nothing is discarded; the reversal is only delayed.
* **A11 (secondary), random dither:** `e-prop dev L16 nl2 s2 d5 acc12 th1 dith0.0035 SNN`.
  * A7 plus learning-free ±1 writes in zero-mean pairs.
  * The rate is p = 0.0035 per synapse per decision. It was calibrated before the lock as
    (A1 − A7 pulses) ÷ (70,144 synapses × 20,365 decisions), so it restores A1's extra write count.

**How k was chosen.** On screening seeds 6000–6001 (nets 0–2, 10 episodes, never evaluated), using
write traffic only.
* Rule: the smallest k in {1, 2, 5, 10, 20, 50} with mean traffic ratio A10_k / A1 ≤ 0.40; if none
  qualifies, k = 50.
* Screening success was logged and **not** used.

**Primary tests:**
* A10 vs A1: TOST ±5 pts and two-sided t;
* A10 vs the frozen device: Holm over A10/A11;
* traffic ratio A10/A1; "cut" means the upper CI bound is below 0.5.

**Verdict rules for A10:**
* **"DITHER IS NECESSARY":** traffic cut and A10 significantly below A1.
* **"DITHER NOT NECESSARY":** traffic cut, A10 equivalent to A1 (TOST), and A10 significant vs the
  frozen device.
* **Otherwise INCONCLUSIVE.** This includes the case where traffic is not cut: the manipulation
  failed.

**Verdict rules for A11:** "dither alone helps" (A11 significantly above A7), "does not help" (TOST
vs A7), otherwise inconclusive.

## Screening result (`screening/k_choice.json`, sha256 in `k_choice.sha256`)

Traffic ratio A10_k / A1 on the screening units:

| k | 1 | 2 | 5 | 10 | 20 | 50 |
|---|---|---|---|---|---|---|
| ratio | 1.07 | 1.11 | 0.98 | 0.93 | 0.81 | **0.68** |

* No k reached ≤ 0.40, so the pre-registered fallback **k = 50** was used.
* Small windows even *raise* traffic. A withheld reversal keeps the buffer at the threshold, and
  the write goes through anyway a few decisions later.
* **The manipulation is therefore weaker than intended**, and it was visible before the evaluation.

## Bit-identity gate (before the evaluation; the chain stops on a mismatch)

`bitcheck/bitcheck_amend3_summary.json`, all identical (30/30 each):
* tier-1 default unit `e-prop dev L16 nl2 s2 d5 SNN` (net 0, seed 7000);
* P1 unit `e-prop SNN` (net 0, seed 7000);
* A1 unit (net 1, seed 7005) vs its archived rows;
* A7 unit (net 2, seed 7011) vs its archived rows.

The code changes are the additive tokens `cs<k>` and `dith<p>` in
`src/nmc/controllers/eprop_device.py`. Unit tests: 26/26.

## Results (120 units; `amend3_analysis.md`, `amend3_summary.json`)

Ideal gain +10.2 pts. Matched frozen device: 18.0 %.

| arm | success | Δ vs Frozen dev [95 % CI] | Holm p | **gain retained [95 % CI]** | twin | Δ vs twin [95 % CI] | p | TOST ±5 p |
|---|---|---|---|---|---|---|---|---|
| A1 θ = ½ (reference) | 27.6 % | +9.7 | — | 95 % [69, 125] | — | — | — | — |
| **A10 θ = ½ + cancel suppression, k = 50** | 26.7 % | +8.7 [+6.6, +11.0] | 8e-12 | **86 % [62, 115]** | A1 | −0.9 [−2.9, +1.0] | 0.35 | **5e-5** |
| A7 θ = 1 (reference) | 21.8 % | +3.8 | — | 38 % [17, 60] | — | — | — | — |
| **A11 θ = 1 + random dither** | 15.6 % | **−2.4 [−4.4, −0.2]** | 0.03 | −23 % [−46, −3] | A7 | **−6.2 [−7.8, −4.6]** | 2e-11 | 0.93 |

* Per-net Δ vs Frozen dev: A10 +10.5 / +7.0 / +8.7; A11 −1.1 / −4.7 / −1.3.
* Learning curve (DiD late − early vs Frozen dev): A10 +7.1, A11 +1.4.

**Write traffic** (both plastic layers, 30 episodes):

| arm | pulses per unit | ratio vs A1 [95 % CI] | cut (< 0.5)? | reversing writes |
|---|---|---|---|---|
| A1 | 6.81×10⁶ | 1 | — | 89 % (6 re-run units) |
| A10 | 4.24×10⁶ | 0.63 [0.61, 0.64] | **no** | 87.8 % |
| A7 | 1.80×10⁶ | 0.27 | yes | 86 % |
| A11 | 8.47×10⁶ | 1.26 [1.22, 1.29] | no | 25 % of learning writes (dither not counted) |

A10 withheld 5.35×10⁷ write *attempts* per unit. A withheld write is re-evaluated every decision,
so this counts attempts, not distinct writes.

**Outcome split vs Frozen dev** (pts):

| arm | Δ success | Δ timeout | Δ static | Δ moving | Δ fall |
|---|---|---|---|---|---|
| A1 | +9.7 | +2.0 | −10.1 | +1.8 | −3.5 |
| A10 | +8.7 | +0.6 [−1.2, +2.3] | −8.6 [−10.8, −6.3] | +1.0 [−1.0, +3.1] | −1.8 [−3.1, −0.4] |
| A7 | +3.8 | +2.3 | −8.8 | +3.6 | −0.9 |
| A11 | −2.4 | +3.2 [+1.6, +4.9] | −7.4 [−9.7, −5.3] | **+6.2 [+4.2, +8.3]** | +0.3 |

## Verdicts (pre-registered rules)

* **A10: INCONCLUSIVE, because the manipulation failed.** Traffic fell only to 0.63× A1, missing
  the pre-registered 0.5 cut. A10 is TOST-equivalent to A1 (p 5e-5) and keeps 86 % of the gain.
* **A11: INCONCLUSIVE under the rules.** The rules had no "dither hurts" category. A11 is
  significantly *below* A7 (−6.2 pts, p 2e-11) and even below the frozen device (−2.4, Holm
  p 0.03).

## Reading (exploratory, labelled as such)

1. **Learning-free dither hurts.** Adding A1's extra write count as random zero-mean ±1 pairs to A7
   does not move it towards A1; it makes it worse.
   * The damage is mostly more moving collisions (+6.2) and timeouts.
   * On realistic devices each dither pair is not a clean round trip: nonlinear steps and 2 % c2c
     noise make it a random walk of the weights.
   * So **"more writes" by itself is not the resource**. The amendment-2 correlation between write
     count and gain is not causal in that simple form.
2. **Removing a third of A1's writes costs little.** Delaying reversals by up to 50 decisions
   removes 37 % of A1's pulses, mostly short-latency reversals, and A10 stays equivalent to A1
   (−0.9 [−2.9, +1.0]).
   * This argues against "fast reversing writes are necessary". But the cut is smaller than
     pre-registered and 88 % of A10's remaining writes still reverse, so it is not decisive.
3. **The most consistent explanation across A1, A7, A10 and A11** is that what matters is that
   **each learning-signed update reaches the device promptly**. The ½-step threshold writes as
   soon as half a step of *credited* change has accumulated; θ = 1 lags by a full step.
   * The reversals are the natural consequence of a sign-alternating learning signal. They are
     neither needed as dither nor harmful.
   * This is a hypothesis, not a result. A direct test would vary θ in the range ½–1 (e.g. 0.75)
     with traffic matched.
4. **Hardware.** On 16-level devices, about a third of the ½-step write traffic can be removed with
   no detectable loss (cancel window 50 decisions). Learning-free dithering must not be used. The
   efficient route is still ≥ 32 levels with plain SR.

## Episode replays (pre-registered selection; frames checked by eye)

Net 0, seed 7002, episodes 20–29. Selection:
* latest A1-vs-A10 divergent episode: **27** (A1 timeout, A10 static collision);
* latest A10 failure: **28**.

Replays match the CSV rows 6/6 (`replay_gifs.log`). Panels: Frozen dev | A1 | A10.

| episode 27 (divergent) | episode 28 (failure) |
|---|---|
| ![ep27](gif_amend3_divergent_net0_seed7002_ep27.gif) | ![ep28](gif_amend3_failure_net0_seed7002_ep28.gif) |

* **Episode 27.**
  * The frozen device goes down the right wall, turns back and hits a static obstacle at 8.4 s.
  * A1 and A10 start almost identically. Both turn west into the central cluster, and their paths
    still overlap at 11.5 s, so the suppression barely changed the early policy.
  * They then split. A10 hits a static obstacle in the centre at 16.7 s. A1 keeps wandering with
    loops until the 60 s timeout.
  * Neither reaches the goal here; A7 did in amendment 2.
* **Episode 28.** The start is central, with two moving obstacles next to it.
  * The frozen device is hit at 4.8 s and A10 at 3.4 s, both close to the start.
  * A1 escapes north-west and survives until 47.7 s, when a moving obstacle hits it after long
    loops.
  * In this episode A10 behaves like the frozen net, not like A1. That is one episode against an
    average difference of only −0.9 pts.
* Animated key figure: `amend3.gif` (20 KB). Frame 1 shows tier-1 SR, A7 and A1; frame 2 adds A10
  and A11.

## Caveats

* The screening showed before the evaluation that no k ≤ 50 reaches the intended cut. A larger k
  or a different suppression rule (e.g. cancelling pairs inside the buffer) would be needed for a
  decisive test.
* The A11 dither rate matches A1's *extra pulse count*, not its reversal timing statistics.
* The 12-bit width was not re-screened. Single machine, 3 trained networks, the same anchor in all
  arms.

## Reproduce

```
archive/DA2_accumulate_write/amend3/run_amend3.sh   # screening(k) -> gate -> A10 -> A11 -> GIFs (3 workers)
.venv/bin/python scripts/da2_amend3_analysis.py     # read-out, fig_amend3.png, amend3.gif
```

## Files

* `episodes_amend3.csv` (A10, A11)
* `amend3_analysis.md`, `amend3_summary.json`, `weightlog_summary_lastep_amend3.csv`
* `fig_amend3.png`, `amend3.gif`, `gif_amend3_*.gif` (353 / 357 KB), `replay_gifs.log`
* `screening/` (`episodes_screen.csv`, `k_choice.json` / `.sha256`; raw weight logs gitignored)
* `bitcheck/`, `check_bitid.py`, `choose_k.py`, `run_amend3.sh`, `run_amend3.log`
* `weightlog/` (gitignored)
* Code: `src/nmc/controllers/eprop_device.py` (`cs<k>`, `dith<p>`; additive),
  `scripts/da2_amend3_analysis.py`, `scripts/da2_replay_gifs.py --amend3`,
  `tests/test_eprop_device_acc.py`
