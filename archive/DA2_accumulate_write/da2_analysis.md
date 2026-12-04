# D-A2 accumulate-then-write -- pre-registered read-out

Pre-registration sha256 `e5825d601a6f4301f39af768981c1776ec48fda576ad2aec6b6856ec04498661` (verified). Buffer width chosen on screening units: **12 bit**.

Completed units per new arm: `e-prop dev L8 nl3 s5 d5 acc12 SNN` 120/120, `e-prop dev L16 nl2 s2 d5 acc12 SNN` 120/120, `e-prop dev L16 acc12 SNN` 120/120, `Anchor dev L16 nl2 s2 d5 acc12 SNN` 120/120, `e-prop dev L16 nl2 s2 d5 acc12 gt SNN` 120/120, `e-prop dev L16 acc12 gt SNN` 120/120.

Analysis units (all needed arms complete): **120**.

Ideal gain (tier-1 rows on these units): e-prop SNN − Frozen SNN = **+10.2** [+8.5, +11.9] pts.

## 1. Success per arm

| arm | success | 95% CI |
|---|---|---|
| Anchor dev L16 nl2 s2 d5 acc12 SNN | 18.7% | [17.2%, 20.2%] |
| Frozen SNN | 17.5% | [16.1%, 19.0%] |
| Frozen dev L16 SNN | 19.7% | [18.6%, 21.0%] |
| Frozen dev L16 nl2 s2 d5 SNN | 18.0% | [16.1%, 19.8%] |
| Frozen dev L8 nl3 s5 d5 SNN | 19.9% | [17.4%, 22.5%] |
| e-prop SNN | 27.7% | [26.1%, 29.2%] |
| e-prop dev L16 SNN | 22.1% | [20.6%, 23.5%] |
| e-prop dev L16 acc12 SNN | 28.0% | [26.4%, 29.7%] |
| e-prop dev L16 acc12 gt SNN | 28.8% | [27.2%, 30.5%] |
| e-prop dev L16 nl2 s2 d5 SNN | 20.4% | [19.1%, 21.8%] |
| e-prop dev L16 nl2 s2 d5 acc12 SNN | 27.6% | [26.0%, 29.2%] |
| e-prop dev L16 nl2 s2 d5 acc12 gt SNN | 26.9% | [25.3%, 28.6%] |
| e-prop dev L8 nl3 s5 d5 SNN | 7.2% | [6.2%, 8.2%] |
| e-prop dev L8 nl3 s5 d5 acc12 SNN | 22.6% | [21.1%, 24.2%] |

## 2. Accumulate arms vs matched Frozen dev (family 1, Holm over the e-prop acc arms)

| arm | Δ vs matched Frozen dev [95% CI] | Holm p | Wilcoxon p | MDE80 | **gain retained [95% CI]** | tier-1 SR retained [95% CI] | DiD late−early | per net Δ (0/1/2) |
|---|---|---|---|---|---|---|---|---|
| e-prop dev L8 nl3 s5 d5 acc12 SNN | +2.7 [-0.3, +5.6] | 0.083 | 0.077 | 4.3 | **26% [-4%, 56%]** | -125% [-163%, -94%] | +1.1 | +8.0 / -0.5 / +0.5 |
| e-prop dev L16 nl2 s2 d5 acc12 SNN | +9.7 [+7.5, +11.8] | 4.3e-14 | 5.2e-12 | 3.1 | **95% [70%, 125%]** | 24% [3%, 46%] | +5.6 | +10.2 / +8.8 / +10.0 |
| e-prop dev L16 acc12 SNN | +8.3 [+6.5, +10.1] | 1.7e-14 | 3.7e-12 | 2.6 | **81% [60%, 109%]** | 23% [5%, 41%] | -1.8 | +7.3 / +4.6 / +12.9 |
| e-prop dev L16 nl2 s2 d5 acc12 gt SNN | +9.0 [+6.6, +11.3] | 8.2e-12 | 2.6e-10 | 3.3 | **88% [63%, 118%]** | 24% [4%, 46%] | +5.6 | +10.9 / +8.0 / +8.0 |
| e-prop dev L16 acc12 gt SNN | +9.1 [+7.2, +11.0] | 4.3e-16 | 2.6e-13 | 2.7 | **89% [68%, 116%]** | 23% [4%, 41%] | -3.8 | +9.6 / +4.4 / +13.2 |

## 3. Accumulate vs per-update stochastic rounding (family 2, Holm) and full-recovery TOST

| arm | acc − SR [95% CI] | Holm p | TOST ±5 p (vs SR) | (Δacc − Δideal) [95% CI] | TOST ±5 p (full recovery) | **verdict** |
|---|---|---|---|---|---|---|
| e-prop dev L8 nl3 s5 d5 acc12 SNN | +15.4 [+13.7, +17.2] | 7.4e-33 | 1 | -7.5 [-10.9, -4.2] | 0.92 | **better than SR, gain vs frozen not significant** |
| e-prop dev L16 nl2 s2 d5 acc12 SNN | +7.2 [+5.3, +9.2] | 2.7e-10 | 0.98 | -0.5 [-3.4, +2.3] | 0.0013 | **FULL recovery** |
| e-prop dev L16 acc12 SNN | +6.0 [+4.1, +7.9] | 4.5e-09 | 0.85 | -1.9 [-4.6, +0.7] | 0.013 | **FULL recovery** |
| e-prop dev L16 nl2 s2 d5 acc12 gt SNN | +6.5 [+4.4, +8.6] | 1.1e-08 | 0.92 | -1.2 [-4.1, +1.7] | 0.0062 | **FULL recovery** |
| e-prop dev L16 acc12 gt SNN | +6.8 [+4.9, +8.6] | 3.1e-10 | 0.97 | -1.1 [-3.6, +1.5] | 0.002 | **FULL recovery** |

## 3b. Amendment 1 (strict threshold 'gt'; SECONDARY, post-hoc-motivated; Holm family of its own)

| arm | vs pre-registered '>=' arm [95% CI] | p | TOST ±5 p |
|---|---|---|---|
| e-prop dev L16 nl2 s2 d5 acc12 gt SNN vs e-prop dev L16 nl2 s2 d5 acc12 SNN | -0.7 [-2.7, +1.2] | 0.5 | 2.6e-05 |
| e-prop dev L16 acc12 gt SNN vs e-prop dev L16 acc12 SNN | +0.8 [-1.1, +2.7] | 0.4 | 1.3e-05 |

## 4. Anchor-only control (accumulated anchor writes, η = 0)

`Anchor dev L16 nl2 s2 d5 acc12 SNN` vs `Frozen dev L16 nl2 s2 d5 SNN`: Δ +0.7 [-1.5, +2.8], p 0.53, TOST ±5 p 8.9e-05 → passes (no gain from dither)

## 5. Buffer memory cost

12 bit × 70,144 plastic synapses = 103 KiB = 0.84 Mbit per network (23 BRAM36 ideal packing).

## 6. Write pulses per unit (cumulative over 30 episodes, mean over units; energy / endurance proxy)

| arm | pulses L0 | pulses L2 | write events L0 | write events L2 | buffer saturations | tier-1 SR arm pulses L0 / L2 |
|---|---|---|---|---|---|---|
| Anchor dev L16 nl2 s2 d5 acc12 SNN | 3.44e+06 | 3.13e+06 | 3.44e+06 | 3.13e+06 | 0 | 1.06e+06 / 9.4e+05 |
| e-prop dev L16 acc12 SNN | 3.15e+08 | 3.12e+08 | 3.15e+08 | 3.12e+08 | 26.4 | 1.34e+06 / 1.15e+06 |
| e-prop dev L16 acc12 gt SNN | 2.41e+08 | 2.37e+08 | 2.41e+08 | 2.37e+08 | 30.7 | 1.34e+06 / 1.15e+06 |
| e-prop dev L16 nl2 s2 d5 acc12 SNN | 3.95e+06 | 2.86e+06 | 3.94e+06 | 2.86e+06 | 15.8 | 1.26e+06 / 9.17e+05 |
| e-prop dev L16 nl2 s2 d5 acc12 gt SNN | 3.66e+06 | 2.71e+06 | 3.66e+06 | 2.71e+06 | 15.8 | 1.26e+06 / 9.17e+05 |
| e-prop dev L8 nl3 s5 d5 acc12 SNN | 5.97e+06 | 5.18e+06 | 5.97e+06 | 5.18e+06 | 0.267 | 1.51e+06 / 1.25e+06 |

## 7. Outcome split vs matched Frozen dev (SECONDARY, requested after the AU audit; not pre-registered)

Per-unit outcome rates, paired Δ (arm − matched Frozen dev) in pts [bootstrap 95 % CI over units]. timeout = not reached, no collision, no fall (mostly standstill deadlocks per the AU audit). Δsuccess = −(Δtimeout + Δstatic + Δmoving + Δfall).

| arm | Δ success | Δ timeout | Δ static coll. | Δ moving coll. | Δ fall | share of Δsuccess from fewer timeouts |
|---|---|---|---|---|---|---|
| e-prop dev L8 nl3 s5 d5 acc12 SNN | +2.7 [-0.3, +5.7] | -1.3 [-3.6, +0.9] | -5.1 [-8.6, -1.7] | +0.4 [-1.9, +2.9] | +3.4 [+2.2, +4.5] | 49% |
| e-prop dev L16 nl2 s2 d5 acc12 SNN | +9.7 [+7.5, +11.8] | +2.0 [+0.4, +3.6] | -10.1 [-12.3, -7.9] | +1.8 [-0.3, +4.0] | -3.5 [-4.5, -2.4] | -21% |
| e-prop dev L16 acc12 SNN | +8.3 [+6.5, +10.1] | -1.9 [-3.2, -0.6] | -5.3 [-7.3, -3.2] | +0.6 [-1.8, +2.9] | -1.6 [-2.8, -0.4] | 23% |
| Anchor dev L16 nl2 s2 d5 acc12 SNN | +0.7 [-1.5, +2.9] | +7.3 [+5.5, +9.0] | -12.9 [-15.2, -10.7] | +7.3 [+5.2, +9.4] | -2.3 [-3.5, -1.2] | -1048% |
| e-prop dev L16 nl2 s2 d5 acc12 gt SNN | +9.0 [+6.7, +11.3] | +2.0 [+0.4, +3.5] | -10.4 [-12.5, -8.4] | +3.0 [+1.0, +5.0] | -3.5 [-4.6, -2.4] | -22% |
| e-prop dev L16 acc12 gt SNN | +9.1 [+7.2, +10.9] | -1.6 [-2.9, -0.3] | -5.1 [-7.2, -2.9] | -0.1 [-2.2, +1.9] | -2.4 [-3.3, -1.4] | 17% |

Base rates (matched Frozen dev → arm): `e-prop dev L8 nl3 s5 d5 acc12 SNN`: timeout 10.6% → 9.3%, static 31.6% → 26.4%, moving 34.2% → 34.6%; `e-prop dev L16 nl2 s2 d5 acc12 SNN`: timeout 9.3% → 11.3%, static 32.0% → 22.0%, moving 32.9% → 34.7%; `e-prop dev L16 acc12 SNN`: timeout 7.8% → 5.8%, static 32.7% → 27.4%, moving 32.7% → 33.3%; `Anchor dev L16 nl2 s2 d5 acc12 SNN`: timeout 9.3% → 16.6%, static 32.0% → 19.1%, moving 32.9% → 40.2%; `e-prop dev L16 nl2 s2 d5 acc12 gt SNN`: timeout 9.3% → 11.2%, static 32.0% → 21.6%, moving 32.9% → 35.9%; `e-prop dev L16 acc12 gt SNN`: timeout 7.8% → 6.2%, static 32.7% → 27.6%, moving 32.7% → 32.6%.

### Per-net view (net as the unit, n = 3, t-interval df = 2)

Noiseless linear devices are programmed deterministically per net, so their device contrasts have n_eff = 3 programmed networks; realistic devices are seeded per unit (programming noise, d2d).

| arm | per-net Δ (0/1/2) | mean | 95 % CI (df = 2) | per-net gain retained (0/1/2) |
|---|---|---|---|---|
| e-prop dev L8 nl3 s5 d5 acc12 SNN | +8.0 / -0.5 / +0.5 | +2.7 | [-8.9, +14.2] | 88% / -4% / 5% |
| e-prop dev L16 nl2 s2 d5 acc12 SNN | +10.2 / +8.8 / +10.0 | +9.7 | [+7.9, +11.5] | 112% / 72% / 108% |
| e-prop dev L16 acc12 SNN | +7.3 / +4.6 / +12.9 | +8.3 | [-2.3, +18.8] | 81% / 37% / 140% |
| Anchor dev L16 nl2 s2 d5 acc12 SNN | +2.2 / -2.3 / +2.2 | +0.7 | [-5.6, +7.0] | 24% / -18% / 23% |
| e-prop dev L16 nl2 s2 d5 acc12 gt SNN | +10.9 / +8.0 / +8.0 | +9.0 | [+4.8, +13.2] | 120% / 65% / 86% |
| e-prop dev L16 acc12 gt SNN | +9.6 / +4.4 / +13.2 | +9.1 | [-1.9, +20.1] | 106% / 36% / 143% |
