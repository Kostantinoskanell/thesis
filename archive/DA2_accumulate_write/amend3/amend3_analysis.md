# D-A2 amendment 3 (dither test) -- pre-registered read-out

Lock `8ab5fecf0777b3a6f53b4e23047b9b551cdd650c3281bb6c877506741621f36d` and k choice `491eaabae93b07b717afc6589924c3190c25c2f61bdff1f996e4b06fac42140b` verified; **k = 50**. Completed: `e-prop dev L16 nl2 s2 d5 acc12 cs50 SNN` 120/120, `e-prop dev L16 nl2 s2 d5 acc12 th1 dith0.0035 SNN` 120/120. Units: **120**. Ideal gain +10.2 pts.

## 1. Success

| arm | success | 95% CI |
|---|---|---|
| Frozen SNN | 17.5% | [16.1%, 19.0%] |
| Frozen dev L16 nl2 s2 d5 SNN | 18.0% | [16.1%, 19.8%] |
| e-prop SNN | 27.7% | [26.2%, 29.3%] |
| e-prop dev L16 nl2 s2 d5 acc12 SNN | 27.6% | [26.0%, 29.2%] |
| e-prop dev L16 nl2 s2 d5 acc12 cs50 SNN | 26.7% | [25.1%, 28.3%] |
| e-prop dev L16 nl2 s2 d5 acc12 th1 SNN | 21.8% | [20.4%, 23.3%] |
| e-prop dev L16 nl2 s2 d5 acc12 th1 dith0.0035 SNN | 15.6% | [14.3%, 16.9%] |

## 2. vs matched Frozen dev (Holm over A10/A11) and twin comparisons

| arm | Δ vs Frozen dev [95% CI] | Holm p | gain retained [95% CI] | per net | DiD | twin | Δ vs twin [95% CI] | p | TOST ±5 p |
|---|---|---|---|---|---|---|---|---|---|
| e-prop dev L16 nl2 s2 d5 acc12 cs50 SNN | +8.7 [+6.6, +11.0] | 8e-12 | 86% [62%, 115%] | +10.5 / +7.0 / +8.7 | +7.1 | e-prop dev L16 nl2 s2 d5 acc12 SNN | -0.9 [-2.9, +1.0] | 0.35 | 5e-05 |
| e-prop dev L16 nl2 s2 d5 acc12 th1 dith0.0035 SNN | -2.4 [-4.4, -0.2] | 0.03 | -23% [-46%, -3%] | -1.1 / -4.7 / -1.3 | +1.4 | e-prop dev L16 nl2 s2 d5 acc12 th1 SNN | -6.2 [-7.8, -4.6] | 1.6e-11 | 0.93 |

References: `e-prop dev L16 nl2 s2 d5 acc12 SNN` retained 95% [69%, 125%]; `e-prop dev L16 nl2 s2 d5 acc12 th1 SNN` retained 38% [17%, 60%].

## 3. Write traffic and reversals

| arm | pulses/unit | ratio vs A1 [95% CI] | traffic cut (<0.5)? | reversing writes |
|---|---|---|---|---|
| e-prop dev L16 nl2 s2 d5 acc12 th1 SNN | 1.8e+06 | 0.266 [0.26, 0.272] | yes | 86.0% |
| e-prop dev L16 nl2 s2 d5 acc12 cs50 SNN | 4.24e+06 | 0.628 [0.613, 0.644] | no | 87.8% |
| e-prop dev L16 nl2 s2 d5 acc12 th1 dith0.0035 SNN | 8.47e+06 | 1.26 [1.22, 1.29] | no | 25.2% |
| e-prop dev L16 nl2 s2 d5 acc12 SNN (reference) | 6.81e+06 | 1 | — | (89.2 % on 6 re-run units) |

Withheld (suppressed) reversing writes per A10 unit: 5.35e+07; dither pulses per A11 unit: 5.19e+06.

## 4. Outcome split vs Frozen dev

| arm | Δ success | Δ timeout | Δ static | Δ moving | Δ fall |
|---|---|---|---|---|---|
| e-prop dev L16 nl2 s2 d5 acc12 SNN | +9.7 [+7.5, +11.8] | +2.0 [+0.3, +3.7] | -10.1 [-12.3, -7.8] | +1.8 [-0.3, +4.0] | -3.5 [-4.6, -2.4] |
| e-prop dev L16 nl2 s2 d5 acc12 th1 SNN | +3.8 [+1.8, +6.0] | +2.3 [+0.7, +3.8] | -8.8 [-10.9, -6.7] | +3.6 [+1.6, +5.5] | -0.9 [-2.1, +0.3] |
| e-prop dev L16 nl2 s2 d5 acc12 cs50 SNN | +8.7 [+6.6, +10.9] | +0.6 [-1.2, +2.3] | -8.6 [-10.8, -6.3] | +1.0 [-1.0, +3.1] | -1.8 [-3.1, -0.4] |
| e-prop dev L16 nl2 s2 d5 acc12 th1 dith0.0035 SNN | -2.4 [-4.5, -0.2] | +3.2 [+1.6, +4.9] | -7.4 [-9.7, -5.3] | +6.2 [+4.2, +8.3] | +0.3 [-0.9, +1.6] |

## 5. Verdicts (pre-registered rules)

* A10: **INCONCLUSIVE (traffic not cut: manipulation failed)**
* A11: **INCONCLUSIVE**
