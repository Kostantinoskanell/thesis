# D-A2: accumulate-then-write for e-prop on memristive synapses (sota_decisions D26)

**Date:** 2026-12-03 · **Machine:** PC 2 (Linux, MuJoCo 3.17.0) · **Part of:** R4 row D-A, a follow-up
of `archive/DA_device_plasticity/` (tier 1) · **Status:** done. Primary arms A1–A3 and control A4 ran on 120 units each; amendment
arms A5/A6 are in §6.

![retention vs levels](fig_retention_da2.png)

## Headline

* **Yes for 16 levels.** Realistic 16-level devices (ν = 2, 2 % c2c, 5 % d2d) with a **12-bit**
  per-synapse accumulator keep **95 % [70, 125] of the ideal e-prop gain**. Per-update stochastic
  rounding (tier 1) kept 24 % [3, 46].
  * Δ vs the matched frozen device is +9.7 [+7.5, +11.8] pts (Holm p = 4e-14).
  * Accumulate minus SR is +7.2 [+5.2, +9.2] pts.
  * The gain is TOST-equivalent to the ideal gain within ±5 pts (p = 0.001). This meets the
    pre-registered **FULL recovery** criterion.
  * Linear 16-level devices: 81 % [60, 109], also FULL recovery under the criterion.
* **Not for 8 levels.** Harsh 8-level devices (ν = 3, 5 % c2c) go from −125 % with SR to
  **26 % [−4, 56]**. That is +15.4 pts over SR, but the gain vs the matched frozen device
  (+2.7 [−0.3, +5.6]) is not significant (Holm p = 0.08). Verdict: "better than SR, gain vs
  frozen not significant".
* **Cost.** 12 bit/synapse = 0.84 Mbit (103 KiB) for the 70,144 plastic synapses of the old ALIF
  net. This is 3× the bits of the 4-bit device weight it serves.
* **Not a deadlock-escape effect, not dither.** A1's gain is fewer static collisions and falls; it
  has slightly *more* timeouts than its baseline (§ outcome split). The anchor-only control with
  the same buffer (A4) gives +0.7 [−1.5, +2.8], which is TOST-equivalent to 0.
* **Caveat found after the evaluation: write ping-pong.** With θ = ½ step and nominal carry, the
  residual left after a write sits right at the *opposite* threshold. Sign-alternating e-prop and
  anchor updates then make most writes immediate reversals (88–99 % on a screening unit).
  Write traffic per unit:
  * realistic L16: 3× the SR arm (3.9×10⁶ vs 1.3×10⁶ pulses on the input layer);
  * linear L16: **235×** (3.1×10⁸).

  A strict "> ½" threshold (amendment 1, run on 120 units) keeps the gain (88–89 %) but cuts the
  traffic by only 7–24 %.
* **Amendment 2 (θ = 1 hysteresis, 120 units; `amend2/`): the extra writes were helping.**
  * θ = 1 cuts write traffic to 27 % of A1's, but keeps only **38 % [16, 61]** of the gain on
    realistic 16-level devices. A7 − A1 = −5.8 [−7.7, −4.0] pts (p 2e-8); pre-registered verdict
    **"PING-PONG WAS HELPING"**.
  * On harsh 8-level devices θ = 1 collapses to −106 % (below the frozen device).
  * Adding write-verify (read-back carry) recovers part of the gain: 54 % [32, 81].
  * The earlier exploratory claim that θ = 1 "removes the ping-pong" (a 400-decision screening
    window) does **not** hold over 30 episodes. 86 % of θ = 1 writes still reverse the previous one
    (A1: 89 %). Hysteresis makes writes about 4× rarer, not less oscillatory.

## Question

Tier 1 (`../DA_device_plasticity/README.md`, 120 units) wrote every e-prop update to the device as
a stochastically rounded (SR) pulse count. The results:
* realistic 16-level devices kept only ≈ 24 % of the ideal e-prop gain (+2.4 of +10.2 pts);
* 32 levels kept 91–101 %;
* harsh 8-level devices fell below the frozen net.

An exploratory reading of tier 1 was that *update resolution*, not static programming error, is
the limit. D26 proposes **accumulate-then-write**: integrate the e-prop updates in a per-synapse
digital buffer and pulse the device only when the accumulated update reaches a device step.
**Does that recover the 16-level (and 8-level) gain?**

## Design

**Mechanism** (additive, `src/nmc/controllers/eprop_device.py`, tokens `acc<b>` [`th<θ>`] [`rn`] [`gt`]):
* q = (ideal anchored e-prop update) / (nominal device step) is added to a per-synapse buffer `acc`.
* Wherever |acc| ≥ θ (θ = 0.5, fixed a priori from D26), the device gets
  n = sign(acc)·⌊|acc| − θ + 1⌋ pulses, i.e. round-to-nearest.
* The *nominal* amount is carried: acc −= n. This is open loop (no read-back), as in the
  mixed-precision schemes of Nandakumar et al. 2020 and Demirag et al. 2021.
* Buffer format: two's complement, 1 sign + 2 integer + (b − 3) fraction bits, in device steps,
  range [−4, 4), saturating. q is stochastically rounded into the buffer (fixed a priori; D28/F1
  showed that round-to-nearest underflows). `acc0` is a float64 buffer.
* Devices, programming, nonlinearity, c2c, d2d and the RNG streams of the device model are
  identical to tier 1. The buffer RNG is a new stream `mk(5)`. So `Frozen dev <device> SNN` from
  tier 1 is the matched baseline.
* Without the tokens the code path is unchanged (bit-identity below).

**Protocol.** P1 / tier 1 unchanged:
* old ALIF nets 0–2, sensor dropout 0.20 (beams 8–13 dead from t = 0.5 s);
* 30 adaptation episodes per unit, 120 paired units (3 nets × seeds 7000–7039);
* e-prop η 0.005, anchor 0.005, plastic layers 0 and 2.

**Pre-registration.** `preregistration.json`, sha256
`e5825d601a6f4301f39af768981c1776ec48fda576ad2aec6b6856ec04498661`. It was frozen before any
screening or evaluation episode. `scripts/da2_analysis.py` refuses to run if the hash changes.
* Arms:
  * A1 `e-prop dev L16 nl2 s2 d5 acc<b> SNN` and A2 `e-prop dev L8 nl3 s5 d5 acc<b> SNN` (primary);
  * A3 `e-prop dev L16 acc<b> SNN` (linear);
  * A4 `Anchor dev L16 nl2 s2 d5 acc<b> SNN` (η = 0 dither control).
* Primary metric: gain retained = mean(acc − matched Frozen dev) / mean(e-prop SNN − Frozen SNN),
  with a paired bootstrap CI.
* Family 1 (Holm, A1–A3): paired t vs the matched Frozen dev.
* Family 2 (Holm): acc vs the tier-1 SR arm on the same device.
* FULL recovery = family 1 significant **and** TOST ±5 pts on (Δacc − Δideal).
* PARTIAL = family 1 significant and acc > SR (family 2), but not FULL.
* Power: 120 units gives MDE80 = 2.6–4.3 pts per contrast (measured).

**Screening (buffer width only).** Screening units were nets 0–2 × seeds 6000–6001 (10 episodes);
these seeds are never evaluated.
* The float-buffer arm ran in closed loop. The identical update stream was fed to shadow buffers
  of b ∈ {8, 10, 12, 14, 16, 20, 24} bits (`scripts/da2_screen.py`).
* Rule: the smallest b whose integrated-update error vs the float buffer is ≤ 5 % on every unit,
  layer and device.
* Result: **b = 12** (worst error 2.0 %; 10 bit: 5.7 %). `screening/screening_choice.json`,
  sha256 `0824b7a5…7f1a53`.
* Closed-loop success on screening units was logged and not used.
* The L16 input layer shows an error floor of 0.45 % from 4–5 buffer saturations per unit
  (single updates > 4 steps). That is a limit of the format, not of the width.

![screening](fig_screening_bits.png)

**Reused rows and bit-identity** (`bitcheck/`).
* Every reused tier-1 row is from PC 2.
* After the code change, re-runs on this PC gave 30/30 identical episodes vs the tier-1 CSV for:
  * `e-prop dev L16 nl2 s2 d5 SNN` net 0 seed 7000 (the modified module's default learning path);
  * the P1-protocol units `e-prop SNN` and `Frozen SNN` net 0 seed 7000;
  * `Frozen dev L16 nl2 s2 d5`, `Frozen dev L8 nl3 s5 d5` and `Frozen dev L16`, one unit per net
    each (7000/7013/7027).
* The pre-registered reuse condition is therefore met.
* The archived PC-1 P1 CSV matches only 1/30 and 3/30 episodes. This is the known cross-platform
  effect (`docs/debug-log/2026-11-27_cross-platform-nonreproducibility.md`), which is why every
  reference is a PC-2 row.
* After the second code edit (the `gt` token) the check was repeated
  (`bitcheck/bitcheck_after_gt*.json`). `e-prop dev L16 nl2 s2 d5 SNN` and `e-prop SNN`
  (net 0 seed 7000) are again 30/30 vs tier 1. `e-prop dev L16 nl2 s2 d5 acc12 SNN` (net 0 seed
  7000) is 30/30 vs its own evaluation rows.

## Results (120 units; `da2_analysis.md`, `da2_summary.json`)

Ideal gain on these units: e-prop SNN − Frozen SNN = **+10.2 [+8.5, +11.9]** pts (tier-1 rows).

| arm | success | Δ vs matched Frozen dev [95 % CI] | Holm p | **gain retained [95 % CI]** | tier-1 SR retained | acc − SR [95 % CI] (Holm p) | TOST full recovery p | DiD late−early | **verdict** |
|---|---|---|---|---|---|---|---|---|---|
| A1 L16 nl2 s2 d5 acc12 | 27.6 % | +9.7 [+7.5, +11.8] | 4e-14 | **95 % [70, 125]** | 24 % [3, 46] | +7.2 [+5.2, +9.2] (3e-10) | 0.001 | +5.6 | **FULL recovery** |
| A2 L8 nl3 s5 d5 acc12 | 22.6 % | +2.7 [−0.3, +5.6] | 0.083 | **26 % [−4, 56]** | −125 % [−163, −95] | +15.4 [+13.6, +17.2] (7e-33) | 0.92 | +1.1 | better than SR; gain vs frozen n.s. |
| A3 L16 linear acc12 | 28.0 % | +8.3 [+6.5, +10.1] | 2e-14 | **81 % [60, 109]** | 23 % [5, 42] | +6.0 [+4.1, +7.8] (5e-9) | 0.013 | −1.8 | **FULL recovery** (but see tie toggling) |

Matched baselines (tier 1): Frozen dev L16 nl2 s2 d5 18.0 %, Frozen dev L8 nl3 s5 d5 19.9 %,
Frozen dev L16 19.7 %. Float references: Frozen SNN 17.5 %, e-prop SNN 27.7 %. Per-net Δ vs the
matched frozen device:
* A1: +10.2 / +8.8 / +10.0;
* A2: +8.0 / −0.5 / +0.5;
* A3: +7.3 / +4.6 / +12.9.

**Exploratory (not pre-registered).**
* Compared with the float nets:
  * A1 − e-prop SNN = −0.1 [−2.2, +2.1] and A3 − e-prop SNN = +0.3 [−1.7, +2.4]: 16-level
    devices with the buffer match ideal float e-prop;
  * A2 − Frozen SNN = +5.1 [+3.3, +6.9] and A2 − e-prop SNN = −5.1 [−7.1, −3.1]: on harsh 8-level
    devices e-prop with the buffer now beats the *float* frozen net, whereas with SR it was
    10 pts below.
  * A2's comparison with its matched baseline is weak partly because "Frozen dev L8 nl3 s5 d5" is
    itself 2.4 pts above Frozen SNN (per net −3.6 / +6.7 / +4.2). The tier-1 caveat applies: a
    few heavily perturbed programmed networks happen to do better.
* **Tier-1 reading confirmed.** The static programming error is identical between the SR and
  buffered arms (same devices). Only the write path differs, and it moves L16 from 24 % to 95 %.
  The 16-level limit in tier 1 was the per-update write resolution / SR noise, not the levels.
* **A3's flat learning curve** (DiD −1.8, A6 −3.8) together with its massive ping-pong traffic
  suggests that part of the linear arms' gain may be dither (alternating between two adjacent
  levels approximates W0 in time average) rather than learning. A1 (DiD +5.6) shows a learning
  curve, and its anchor-only twin A4 shows no gain.

### Outcome split and per-net view (SECONDARY; requested after the AU audit, not pre-registered)

The AU audit (`../AU_experiment_audit/README.md`, problem A) found that frozen-net timeouts are
mostly standstill deadlocks, and that perturbing the weights alone can break them. The table below
splits each arm's Δ vs its matched frozen device by outcome. Values are paired, in pts, with
bootstrap 95 % CIs over 120 units. Δsuccess = −(Δtimeout + Δstatic + Δmoving + Δfall).

| arm | Δ success | Δ timeout | Δ static collision | Δ moving collision | Δ fall |
|---|---|---|---|---|---|
| A1 L16 realistic acc12 | +9.7 [+7.5, +11.8] | **+2.0** [+0.4, +3.6] | **−10.1** [−12.3, −7.8] | +1.8 [−0.3, +4.0] | −3.5 [−4.6, −2.4] |
| A2 L8 harsh acc12 | +2.7 [−0.4, +5.6] | −1.3 [−3.6, +0.8] | −5.1 [−8.6, −1.7] | +0.4 [−2.0, +2.8] | +3.4 [+2.2, +4.5] |
| A3 L16 linear acc12 | +8.3 [+6.5, +10.1] | −1.9 [−3.2, −0.7] | −5.3 [−7.3, −3.2] | +0.6 [−1.8, +2.9] | −1.6 [−2.8, −0.4] |
| A4 anchor-only L16 realistic acc12 | +0.7 [−1.5, +2.8] | +7.3 [+5.6, +9.0] | −12.9 [−15.2, −10.7] | +7.3 [+5.2, +9.4] | −2.3 [−3.5, −1.2] |

* **None of A1's +9.7 comes from fewer timeouts.** A1 has slightly *more* timeouts than its matched
  frozen device (9.3 → 11.3 %). The gain comes from fewer static collisions (32.0 → 22.0 %) and fewer
  falls. So the deadlock-escape explanation does not account for A1.
* A4 shows what writes without TD credit do. Static collisions fall by 12.9 pts, but timeouts and
  moving collisions each rise by 7.3, so net success is unchanged. A1 converts the
  static-collision reduction into successes; A4 does not.
* A3's success gain is 23 % fewer timeouts and 64 % fewer static collisions.

**Per-net view** (net as the unit, n = 3, t-interval with df = 2):

| arm | per-net Δ (net 0 / 1 / 2) | mean [95 % CI, df = 2] |
|---|---|---|
| A1 L16 realistic | +10.2 / +8.8 / +10.0 | +9.7 [+7.9, +11.5] |
| A2 L8 harsh | +8.0 / −0.5 / +0.5 | +2.7 [−8.9, +14.2] |
| A3 L16 linear | +7.3 / +4.6 / +12.9 | +8.3 **[−2.3, +18.8]** |
| A4 anchor-only | +2.2 / −2.3 / +2.2 | +0.7 [−5.6, +7.0] |

* **A3 (noiseless, linear) has n_eff = 3.** Its programming is deterministic per net, so the
  frozen-device baseline is the same programmed network on all 40 seeds of a net. With net as the
  unit its gain is **not significant** ([−2.3, +18.8]). The 120-unit CI overstates the certainty
  for this arm.
* A1 is consistent across the three nets.
* A1 and A2 realistic devices are seeded per unit (programming noise, d2d), so the unit-level
  analysis is legitimate there. The network-level spread still bounds how far the results
  generalise: they cover 3 trained networks.

### Write traffic and buffer cost

| arm | pulses L0 / L2 per unit (30 eps) | tier-1 SR arm | buffer saturations per unit |
|---|---|---|---|
| A1 L16 nl2 s2 d5 acc12 | 3.95×10⁶ / 2.86×10⁶ | 1.26×10⁶ / 0.92×10⁶ | 15.8 |
| A2 L8 nl3 s5 d5 acc12 | 5.97×10⁶ / 5.18×10⁶ | 1.51×10⁶ / 1.25×10⁶ | 0.3 |
| A3 L16 acc12 | **3.15×10⁸ / 3.12×10⁸** | 1.34×10⁶ / 1.15×10⁶ | 26.4 |

(Counts are cumulative at episode 29. The tier-1 summary's `pulses_total_*` columns summed a
cumulative counter and are ≈ 16× too high; see
`docs/debug-log/2026-12-03_da-tier1-cumulative-pulse-counter.md`.)

**Why the traffic went up (tie toggling).**
* With "≥ θ", θ = 0.5 and a quantised buffer, |acc| = 0.5 exactly is reachable.
* When the buffer sits at +0.5 it fires +1 and carries to −0.5. At the next decision it fires −1
  and returns to +0.5. This repeats until an update knocks it off the tie.
* Most e-prop updates are tiny and the SR into the buffer usually rounds them to 0, so the
  toggling persists.
* On the noiseless linear device each toggle is exactly reversible, so the device alternates
  between two levels every decision (≈ 280 pulses per synapse per episode).
* On realistic devices the c2c noise and nonlinear steps move the state off the tie quickly, so
  traffic is "only" 3×.
* Unit test: `tests/test_eprop_device_acc.py::test_tie_toggling_and_strict_fix`.
* This is a property of the pre-registered rule as written, not a coding slip. It matters for
  endurance and energy. Write-verify, which the arms did not use, would make it worse.

**Memory cost** (FPGA / CIM budget, cf. `../F1_fixed_point/memory_budget.md`):
* 12 bit × 70,144 plastic synapses (73×512 + 512×64) = **0.84 Mbit = 103 KiB ≈ 23 BRAM36** (ideal
  packing) per network.
* For SNN v2's 55,808 plastic synapses: 0.67 Mbit ≈ 18 BRAM36. That is smaller than F1's
  16-guard-bit shadow register (0.89 Mbit). F1's int4 + 16-guard shadow is the same idea one level
  up: a 4-bit device weight with a 12-bit buffer is a 16-bit shadow.
* In a CIM setting the digital buffer needs **3× more bits than the 4-bit analog weight** it
  serves. It must sit in SRAM next to the crossbar, which erodes the density argument for 16-level
  devices. 32-level devices without a buffer (tier 1: 91–101 %) are the cheaper route when
  available. Sharing or sparsifying the buffer is future work.

## Verdict against the pre-registered criteria

| device | criterion | verdict |
|---|---|---|
| L16 realistic (A1) | family 1 Holm p 4e-14, Δ > 0; TOST full recovery p 0.001 | **FULL recovery** |
| L8 harsh (A2) | family 1 Holm p 0.083 (n.s.); family 2 acc > SR p 7e-33 | **better than SR, gain vs matched frozen device not significant** (no recovery) |
| L16 realistic, strict threshold (A5, amendment, secondary) | Holm p 8e-12; TOST p 0.006 | FULL recovery (88 %); write traffic still 2.9× SR |
| L16 linear, strict threshold (A6, amendment, secondary) | Holm p 4e-16; TOST p 0.002 | FULL recovery (89 %); n_eff = 3; traffic 180× SR |
| anchor-only control (A4) | p 0.53; TOST p 9e-5 | passes (no gain without TD credit) |
| L16 linear (A3, secondary) | family 1 Holm p 2e-14; TOST p 0.013 | **FULL recovery** as pre-registered, but flagged: n_eff = 3 programmed nets (net-level CI [−2.3, +18.8], n.s.), tie toggling, no learning curve (DiD −1.8) |

## Caveats

1. **Matched-baseline structure.** The device contrasts rest on how the pretrained weights were
   programmed. For linear devices that is deterministic per net, i.e. 3 programmed networks. For
   realistic devices programming noise and d2d are seeded per unit. The per-net breakdown is given.
2. **Open-loop buffer, no write-verify.** Real devices also drift and need refresh. Neither is
   modelled.
3. **Write ping-pong** inflates write traffic (§ above and §6). The pre-registered rule is
   reported as is. The strict variant is a separate, post-hoc-motivated amendment and does not fix
   the traffic. θ = 1 (amendment 2) cuts traffic 4× but keeps only 38 % of the gain.
4. **Anchor.** The digital W0 anchor is part of every arm. With a buffer, the accumulated anchor
   pull moves devices towards the float W0 more effectively than SR does (e.g. A1 net 0 seed 7000:
   relative drift from W0 0.25 vs 0.41 with SR). Part of the recovery could be this
   "re-programming" rather than TD learning. A4 rules this out for A1: anchor-only with the same
   buffer gives +0.7 [−1.5, +2.8], TOST-equivalent to 0.
5. PC-2 rows only; not comparable episode-by-episode with PC-1 archives.

## Reproduce

```
# unit tests
.venv/bin/python -m pytest -q tests/test_eprop_device_acc.py tests/test_eprop_device.py
# bit-identity / reuse check
.venv/bin/python scripts/da2_bitcheck.py --workers 4 --out archive/DA2_accumulate_write/bitcheck
.venv/bin/python scripts/da2_bitcheck.py --workers 3 --out archive/DA2_accumulate_write/bitcheck --name bitcheck_frozen_L16lin \
  --units "Frozen dev L16 SNN|0|7000;Frozen dev L16 SNN|1|7013;Frozen dev L16 SNN|2|7027"
# screening (buffer width)
.venv/bin/python scripts/da2_screen.py --workers 4 --out archive/DA2_accumulate_write/screening
# evaluation (A1+A2, A3, A4; resumable) and amendment 1 (A5, A6)
archive/DA2_accumulate_write/run_eval.sh ; archive/DA2_accumulate_write/run_eval2.sh
# replay GIFs (runs episodes 0..22 per controller; checks the rows), ping-pong diagnosis
.venv/bin/python scripts/da2_replay_gifs.py --net 0 --seed 7002 --eps 21,22
.venv/bin/python scripts/da2_pingpong_diag.py "e-prop dev L16 acc12 SNN" "e-prop dev L16 acc12 th1 SNN" "e-prop dev L16 nl2 s2 d5 acc12 th1 SNN"
# read-out, figures, GIF
.venv/bin/python scripts/da2_analysis.py ; .venv/bin/python scripts/da2_analysis.py --screening-fig
```

## Files

* `preregistration.json` / `.sha256`, `preregistration_amendment1.json` / `.sha256`,
  `preregistration_amendment2.json` / `.sha256`, `preregistration_amendment3.json` / `.sha256`
* `amend2/`: θ = 1 hysteresis and write-verify arms, with their own README, figures, GIFs and bit-check
* `amend3/`: dither test (cancel suppression, random dither), with lock `../preregistration_amendment3.json`
* `screening/`: `screening_fidelity.csv`, `screening_summary.csv`, `screening_choice.json` /
  `.sha256`, `screening.log`
* `bitcheck/`: `bitcheck.json`, `bitcheck_frozen_L16lin.json`, re-run rows, logs
* `episodes_da2.csv` (A1–A4), `episodes_da2_amend1.csv` (A5, A6): one row per episode
* `da2_analysis.md`, `da2_summary.json`, `weightlog_summary_lastep.csv`
* `fig_retention_da2.png`, `retention_da2.gif`, `fig_screening_bits.png`
* `gif_replay_net0_seed7002_ep22.gif`, `gif_replay_net0_seed7002_ep21.gif`, `replay_gifs*.log`
  (`replay_cache/` is gitignored)
* `pingpong_diag.log` (exploratory)
* `run_eval*.sh`, `run_eval*.log`, `memwatch*.log` (RSS of the run: ≈ 3.6–3.8 GB with 4 workers)
* `weightlog/sensor_0.2/*.csv`: per-episode drift, cumulative pulses and buffer statistics
  (small, ≈ 3 MB)
* Code: `src/nmc/controllers/eprop_device.py` (additive), `scripts/da2_screen.py`,
  `scripts/da2_bitcheck.py`, `scripts/da2_analysis.py`, `scripts/da2_replay_gifs.py`,
  `scripts/da2_pingpong_diag.py`, `tests/test_eprop_device_acc.py`.
  `scripts/powered_retest.py` is unchanged: the existing `" dev L"` branch parses the new tokens.

## 6. Anchor control (A4, pre-registered) and amendment 1 (strict threshold, A5/A6)

**A4 `Anchor dev L16 nl2 s2 d5 acc12 SNN`** (η = 0, so only the anchor pull is accumulated and
written):
* Result vs `Frozen dev L16 nl2 s2 d5`: Δ **+0.7 [−1.5, +2.8]**, p = 0.53, **TOST ±5 p = 9e-5**.
  This **passes**: deterministic accumulated dither towards the float W0 does not produce the gain.
  The A1 recovery needs the TD-credited e-prop term (caveat 4 is answered).
* A4 still issues 3.4×10⁶ / 3.1×10⁶ pulses per unit, about as many as A1 (3.95 / 2.86×10⁶;
  the anchor-only SR arm issued 1.06×10⁶). On realistic devices most of the extra write traffic of
  the buffered arms is therefore the anchor's threshold ping-pong around W0, not learning.

**Amendment 1** (`preregistration_amendment1.json`, sha256 `a4105fe3…e012`, written 2026-12-03
≈ 14:55, before any episode of A5/A6; its runs started ≈ 17:57). It is **post-hoc-motivated**: it
was written after the A1/A2 success results and the pulse counts were seen. It is a separate Holm
family and is SECONDARY; it cannot change the verdicts above.
* A5 `e-prop dev L16 nl2 s2 d5 acc12 gt SNN`
* A6 `e-prop dev L16 acc12 gt SNN`
* Both fire only when |acc| > 0.5.

| arm | Δ vs matched Frozen dev [95 % CI] (Holm p, family of 2) | gain retained [95 % CI] | TOST full recovery p | vs the "≥" arm [95 % CI] (TOST ±5 p) | pulses L0 / L2 per unit |
|---|---|---|---|---|---|
| A5 L16 realistic acc12 gt | +9.0 [+6.6, +11.3] (8e-12) | **88 % [63, 118]** | 0.006 | −0.7 [−2.7, +1.2] (3e-5) | 3.66 / 2.71×10⁶ (A1: 3.95 / 2.86) |
| A6 L16 linear acc12 gt | +9.1 [+7.2, +11.0] (4e-16) | **89 % [68, 116]** | 0.002 | +0.8 [−1.1, +2.7] (1e-5) | 2.41 / 2.37×10⁸ (A3: 3.15 / 3.12) |

* **The strict threshold keeps the gain.** Both arms meet the FULL-recovery criterion, and each is
  TOST-equivalent (±5 pts) to its "≥" twin.
* **But it barely reduces the traffic.** The exact tie is only a small part of the problem. A6's
  per-net view: +9.6 / +4.4 / +13.2, n_eff = 3 (deterministic programming), the same caveat as A3.
* **The mechanism is threshold ping-pong** (exploratory, `scripts/da2_pingpong_diag.py` →
  `pingpong_diag.log`; screening unit net 0 seed 6000, first 400 decisions, input layer).

  | arm | writes per synapse per decision | fraction of writes that reverse the previous one |
  |---|---|---|
  | L16 linear, θ = ½, "≥" (A3 rule) | 0.124 | 99.0 % |
  | L16 linear, θ = ½, ">" (A6 rule) | 0.081 | 98.5 % |
  | L16 realistic, θ = ½, ">" (A5 rule) | 0.011 | 87.5 % |
  | L16 linear, θ = 1 | 0.00002 | 0 % |
  | L16 realistic, θ = 1 | 0.0006 | 0.6 % |

  * After a write at θ = ½, the residual sits within a few LSB of the opposite threshold.
  * The per-decision update |q| ≈ 0.0013 steps is about 0.7 LSB, and its sign alternates with the
    TD error. One or two noisy updates therefore trigger the reverse write.
  * With θ = 1 the residual after a write is ≈ 0, one full step from either threshold. In the
    400-decision screening window the reversals disappeared. **Amendment 2 corrected this:** over
    30 episodes θ = 1 still has 86 % reversing writes. It is 4× rarer, not less oscillatory, and
    it loses most of the gain (§6b).

## 6b. Amendment 2 (θ = 1 hysteresis, write-verify): see `amend2/README.md`

Summary: the hysteresis threshold cuts write traffic about 4× but loses most of the gain.
* A7 (16-level realistic): 38 % [16, 61] retained, vs 95 % for A1.
* A8 (8-level harsh): −106 %.
* A9 (A7 + write-verify): 54 %.

Pre-registered verdict: "PING-PONG WAS HELPING". At 16 levels, the frequent ±1 writes of the θ = ½
buffer act as useful dither: they time-average adjacent levels while learning. They are not just
wasted energy.

## 6c. Amendment 3 (dither test): see `amend3/README.md`

* **Random learning-free dither added to θ = 1 (A11) hurts.** It is −6.2 pts vs A7 and below the
  frozen device, so the extra writes are not useful as dither.
* **Delaying reversals by up to 50 decisions (A10) removes 37 % of A1's writes**, and A10 stays
  TOST-equivalent to A1 (−0.9 [−2.9, +1.0]; 86 % retained).
* Both pre-registered verdicts are **INCONCLUSIVE**. For A10, the traffic cut missed the
  pre-registered 0.5. For A11, the rules had no "hurts" category.
* Exploratory reading: what matters is prompt writing of *credited* updates (½-step threshold), not
  dither.

## 7. Episode replays (same unit, same episode, same devices)

Net 0, seed 7002, the same 16-level realistic devices. Each GIF has two panels on a shared clock:
the matched frozen device (left) and e-prop with the 12-bit buffer (right), after 21–22 adaptation
episodes. Red is the LiDAR as the net sees it (beams 8–13, the right-front sector, read max range
= "free" from 0.5 s). Grey is the true scan. The trail turns red after the fault onset.
* Replaying from episode 0 reproduces the evaluation rows exactly, 4/4 episodes: steps, outcome
  and collision kind (`replay_gifs2.log`).
* Size: 365 KB and 327 KB.

| success for the plastic net (episode 22) | failure for both (episode 21) |
|---|---|
| ![ep22](gif_replay_net0_seed7002_ep22.gif) | ![ep21](gif_replay_net0_seed7002_ep21.gif) |

**What the frames show** (checked frame by frame):
* **Episode 22.** Both robots start at the top centre with the goal at the lower right.
  * The frozen-device net turns right (east) within 4 s. The blue obstacle immediately to its
    right-front lies in the dead sector: the red ray passes straight through it while the grey true
    scan stops at it. The net drives into it: static collision at 5.3 s.
  * The plastic net turns south through the gap between the two obstacles below the start. It
    weaves past the obstacle cluster and reaches the goal at 16.1 s.
  * This is the dominant pattern in the outcome split: fewer static collisions (−10 pts).
* **Episode 21 (honest failure).** The goal is at the upper left.
  * The frozen-device net works its way west but circles slowly next to a static obstacle below the
    goal from ≈ 11 to ≈ 23 s. It hits it at 29.4 s.
  * The plastic net first heads east, *away* from the goal. It loops along the right wall for about
    20 s, then comes back west and is hit by a moving (orange) obstacle near the centre at 44.6 s.
  * So the plastic net is not uniformly better. Here it wasted half the episode wandering, and the
    longer episode exposed it to a moving obstacle. This matches the small rise in moving
    collisions (+1.8 [−0.3, +4.0] pts) and timeouts (+2.0) in A1's outcome split.
* The animated key figure is `retention_da2.gif` (33 KB). Frame 1 shows the tier-1 SR curves;
  frame 2 adds the D-A2 arms.

