# D-A2 amendment 2 (theta = 1 hysteresis) -- pre-registered read-out

Lock sha256 `1177095bdeab9dbe66da886110e134e7f200c22ce7553e0e905c26a78a2699dd` (verified). Completed units: `e-prop dev L16 nl2 s2 d5 acc12 th1 SNN` 120/120, `e-prop dev L8 nl3 s5 d5 acc12 th1 SNN` 120/120, `e-prop dev L16 nl2 s2 d5 acc12 th1 wv SNN` 120/120. Analysis units: **120**. Ideal gain +10.2 [+8.5, +11.8] pts.

## 1. Success per arm

| arm | success | 95% CI |
|---|---|---|
| Frozen SNN | 17.5% | [16.0%, 19.0%] |
| Frozen dev L16 nl2 s2 d5 SNN | 18.0% | [16.1%, 19.8%] |
| Frozen dev L8 nl3 s5 d5 SNN | 19.9% | [17.4%, 22.6%] |
| e-prop SNN | 27.7% | [26.1%, 29.3%] |
| e-prop dev L16 nl2 s2 d5 SNN | 20.4% | [19.0%, 21.8%] |
| e-prop dev L16 nl2 s2 d5 acc12 SNN | 27.6% | [26.0%, 29.2%] |
| e-prop dev L16 nl2 s2 d5 acc12 th1 SNN | 21.8% | [20.3%, 23.3%] |
| e-prop dev L16 nl2 s2 d5 acc12 th1 wv SNN | 23.5% | [22.0%, 25.1%] |
| e-prop dev L8 nl3 s5 d5 SNN | 7.2% | [6.2%, 8.2%] |
| e-prop dev L8 nl3 s5 d5 acc12 SNN | 22.6% | [21.1%, 24.1%] |
| e-prop dev L8 nl3 s5 d5 acc12 th1 SNN | 9.1% | [8.0%, 10.3%] |

## 2. Superiority vs matched Frozen dev (Holm over the completed amendment-2 arms) and the pre-registered twin comparison

| arm | Δ vs matched Frozen dev [95% CI] | Holm p | gain retained [95% CI] | per net Δ | DiD | vs twin | Δ vs twin [95% CI] | p (two-sided) | TOST ±5 p |
|---|---|---|---|---|---|---|---|---|---|
| e-prop dev L16 nl2 s2 d5 acc12 th1 SNN | +3.8 [+1.7, +5.9] | 0.00062 | 38% [16%, 61%] | +4.4 / +1.8 / +5.3 | +4.5 | e-prop dev L16 nl2 s2 d5 acc12 SNN | -5.8 [-7.7, -4.0] | 1.7e-08 | 0.81 |
| e-prop dev L8 nl3 s5 d5 acc12 th1 SNN | -10.8 [-13.8, -7.9] | 1e-10 | -106% [-144%, -74%] | -3.0 / -15.8 / -13.6 | +1.7 | e-prop dev L8 nl3 s5 d5 acc12 SNN | -13.5 [-15.2, -11.7] | 3.6e-29 | 1 |
| e-prop dev L16 nl2 s2 d5 acc12 th1 wv SNN | +5.6 [+3.3, +7.8] | 6.9e-06 | 54% [32%, 81%] | +7.4 / +5.2 / +4.1 | +4.2 | e-prop dev L16 nl2 s2 d5 acc12 th1 SNN | +1.7 [-0.0, +3.4] | 0.057 | 0.00019 |

Reference (earlier locks): `e-prop dev L16 nl2 s2 d5 acc12 SNN` Δ +9.7, retained 95% [70%, 125%]; `e-prop dev L8 nl3 s5 d5 acc12 SNN` Δ +2.7, retained 26% [-3%, 57%].

## 3. Write traffic (pre-registered secondary)

Pulses = both plastic layers, cumulative after 30 episodes. Ratio = per-unit pulses(arm)/pulses(twin), mean with bootstrap CI; 'cuts write traffic' = upper CI bound < 0.5.

| arm | pulses per unit (mean) | twin | twin pulses | mean ratio [95% CI] | traffic cut? |
|---|---|---|---|---|---|
| e-prop dev L16 nl2 s2 d5 acc12 th1 SNN | 1.8e+06 | e-prop dev L16 nl2 s2 d5 acc12 SNN | 6.81e+06 | 0.266 [0.26, 0.271] | **yes** |
| e-prop dev L8 nl3 s5 d5 acc12 th1 SNN | 2.52e+06 | e-prop dev L8 nl3 s5 d5 acc12 SNN | 1.12e+07 | 0.228 [0.223, 0.233] | **yes** |
| e-prop dev L16 nl2 s2 d5 acc12 th1 wv SNN | 2.15e+06 | e-prop dev L16 nl2 s2 d5 acc12 th1 SNN | 1.8e+06 | 1.2 [1.17, 1.23] | no |

**Reversal rate** (fraction of writes opposite in sign to that synapse's previous write):

| arm | units | reversal fraction (mean [range]) |
|---|---|---|
| e-prop dev L16 nl2 s2 d5 acc12 th1 SNN | 120 | 86.0% [85.2%, 86.9%] |
| e-prop dev L8 nl3 s5 d5 acc12 th1 SNN | 120 | 91.7% [91.0%, 92.2%] |
| e-prop dev L16 nl2 s2 d5 acc12 th1 wv SNN | 120 | 84.4% [78.8%, 87.1%] |
| e-prop dev L16 nl2 s2 d5 acc12 SNN (6 re-run units) | 6 | 89.2% [88.9%, 89.4%] |

## 4. Outcome split vs matched Frozen dev (pre-registered secondary)

| arm | Δ success | Δ timeout | Δ static | Δ moving | Δ fall |
|---|---|---|---|---|---|
| e-prop dev L16 nl2 s2 d5 acc12 SNN | +9.7 [+7.5, +11.8] | +2.0 [+0.4, +3.6] | -10.1 [-12.2, -7.8] | +1.8 [-0.3, +4.0] | -3.5 [-4.6, -2.4] |
| e-prop dev L16 nl2 s2 d5 acc12 th1 SNN | +3.8 [+1.7, +5.9] | +2.3 [+0.7, +3.8] | -8.8 [-10.9, -6.7] | +3.6 [+1.6, +5.5] | -0.9 [-2.2, +0.4] |
| e-prop dev L8 nl3 s5 d5 acc12 th1 SNN | -10.8 [-13.8, -8.0] | +3.4 [+1.0, +5.6] | -1.4 [-4.7, +2.0] | +5.5 [+3.1, +7.9] | +3.3 [+2.3, +4.4] |
| e-prop dev L16 nl2 s2 d5 acc12 th1 wv SNN | +5.6 [+3.3, +7.8] | +1.3 [-0.5, +3.0] | -7.7 [-9.9, -5.6] | +2.8 [+0.6, +4.9] | -1.9 [-3.1, -0.7] |

## 5. Verdict (A7, pre-registered rules)

**PING-PONG WAS HELPING** -- P1 Holm p 0.00062 (Δ +3.8); P2 A7 − A1 -5.8 [-7.7, -4.0], TOST p 0.81, two-sided p 1.7e-08; traffic ratio 0.266 [0.26, 0.271].
