# I11v2 — Event-Only Synaptic-Delay Circular Conv-ALIF Range & Hazard Forecaster (Full 3-Seed + Closed-Loop)

_2026-12-16 · WSL2 RTX 4060 GPU (all 9 models: 3 seeds × `snn_delay`, `snn_nodelay`, `cnn_delay`) + Windows CPU (2,160-ep closed-loop test, figures & GIFs) · exact locked `data/i11/` splits (`649,884` test frames, `200` fresh maps `67100–67119`, `10,000`-resample cluster bootstrap) · pre-registrations [`PLAN.md`](PLAN.md) (`570ea3f8…`) & [`PLAN_CL.md`](PLAN_CL.md), locked 9-model [`frozen.json`](frozen.json) · nothing committed._

## In plain words

`I11` v1 failed because its flat stateless MLP-SNN (`198 → 256 → 256 → 96`) burned 96 % of its energy (`489 / 511 nJ`) running dense float multiplies on static walls, hedged its MSE predictions so badly that its absolute error (`MAE`) was worse than the hand-made disc blob tracker, corrupted static walls (`+9.2 %` all-ray RMSE), and missed two thirds of imminent `< 1 m` collisions (recall `33 %`, F1 `0.46`).

`I11v2` combines **three genuinely spiking mechanisms** into one compact `32,256`-weight circular-convolutional spiking architecture:
1. **Event-Only Binary Sigma-Delta Input (`6 × 32` binary `{0, 1}` spikes):** ego-compensated ON/OFF change events (`±0.025 m`, `±0.10 m`), event-gated spatial edges, and event-gated proximity spikes. Static walls emit **zero events**, cutting input-layer energy **25×** (`489 nJ → 19.5 nJ`, `16.4 %` event density).
2. **Learnable Integer-Snapped Synaptic Delays (`DCLS-1D`, 8-step 1-bit shift register `0–280 ms`):** differentiable Gaussian delay kernels during training (Hammouamri et al., ICLR 2024), snapped at inference to **exactly 1 integer shift-register tap per synapse** (zero multipliers).
3. **Recurrent Circular Conv-ALIF (`carry = True` across full 25 Hz episodes) + Anti-Hedging Motion Gate + Dedicated Spiking Hazard Alarm Head (`P(y < 1.0 m)`).**

**Headline 3-seed verdict on the 200 fresh test maps (honest, pre-registered scoring):**
* **Both spiking `I11v2` networks beat the disc blob tracker. Against the matched dense CNN they tie on hazard F1 (`0.710`/`0.720` vs `0.708`), preserve static walls better (all-ray RMSE), are slightly less accurate on mover rays (`−12.5`/`−13.3 %` vs `−15.1 %`), and use an estimated `10.5–11.1×` less energy** _(wording corrected 24 Dec 2026; it previously said they "beat" the CNN on F1 and "fix every failure mode". H1's 15 % accuracy bar is still missed, and energy is an analytic 45 nm estimate)_**:**
  * **3-seed `snn_delay` (Event-Only + Integer Delays + Recurrent Conv-ALIF):**
    * Mover RMSE @ 1 s: **`1.835 ± 0.005 m`** (**`−12.5 % [11.7, 13.3]`** vs. blob `2.097 m`; seeds `1.842 / 1.830 / 1.834`).
    * Mover MAE @ 1 s (hedging fixed!): **`1.199 m`** (**`−7.2 % [6.1, 8.4]`** vs. blob `1.293 m`).
    * All-Ray RMSE @ 1 s: **`1.076 m`** (`s0 = 1.020`, `s1 = 1.016` = persistence `1.016 m`, `s2 = 1.193`) — vs. `blob 1.379 m` (`+36 %`) and dense `cnn_delay 1.266 m` (`+25 %`).
    * **Spiking Hazard Alarm (`< 1 m` @ 1 s):** **`F1 = 0.710`, recall `76.3 %`** — crushes `I11` v1 (`0.464 / 33 %`), beats `blob` (`0.652 / 62 %`), and ties dense `cnn_delay` (`0.708 / 72 %`; CNN seeds span `0.697–0.719`).
    * **`int8` parity (`s0`):** `1.841 m` vs `1.842 m` float, `0.709` HazF1, `347.3 nJ` — **zero quantization degradation**.
    * **Energy (`E1-v2` 45 nm int8, `SC_REGS`):** **`341.8 nJ`** (**`11.1×` cheaper than dense `cnn_delay` `3,796.2 nJ`**, `33 %` cheaper than `I11` v1 `511 nJ`, `25×` cheaper input layer!).
  * **Honest 3-seed ablation (`snn_nodelay` vs. `snn_delay`, H3):**
    * Across all 3 seeds, **`snn_nodelay`** (fixed `d = 0`, using Event-Only Input + Recurrent Circular Conv-ALIF `carry=True` + Spiking Hazard Alarm) **edges out `snn_delay`** on mover RMSE (**`1.818 ± 0.003 m`**, **`−13.3 % [12.5, 14.1]`** vs. blob), mover MAE (**`1.181 m`**, **`−8.6 % [7.5, 9.7]`**), all-ray RMSE (**`1.044 m`**, with `s1 = 1.010` and `s2 = 1.001` **beating persistence `1.016 m`**!), and Hazard F1 (**`0.720`, recall `76.6 %`**), while `snn_delay` uses **`5.1 %` less energy** (`341.8` vs. `360.1 nJ`).
    * **Takeaway:** Once heterogeneous-leak recurrent Circular Conv-ALIF (`carry=True`) is present, it already provides continuous temporal memory without needing DCLS input delay snapping (whose integer-tap rounding adds slight noise).
  * **Closed-Loop MuJoCo Test (`2,160` episodes, [`closed_loop/README.md`](closed_loop/README.md)):**
    * Bolting a reactive turn/brake override (`evade_steer`) onto `Frozen SNN v2` hurts both arms (`snn_delay_reflex`: `46.7 %` vs baseline `58.6 %`, `−11.9 pts`; `blob_reflex`: `32.1 %`, `−26.5 pts`), proving forecast features should be fed into a DAgger-retrained navigator rather than hard overrides.
    * Through the **exact same reflex**, **`I11v2` decisively beats the matched `blob` disc tracker by `+14.6 pts [+9.7, +19.4]` success and `−15.0 pts [−20.1, −9.9]` fewer dynamic collisions (`3.2×` fewer false overrides: `7.5 %` vs `24.1 %`)**.

![comparison](figures/fig_i11v2_comparison.png)
![delays](figures/fig_i11v2_learned_delays.png)

---

## 1. Main 3-Seed Test-Split Results (`2,400` episodes, `200` fresh maps, `649,884` frames, `10,000` bootstrap resamples)

### 1 s World-Forecast Horizon (Primary, 3-Seed Group Means & Individual Seeds)

| Method | Seeds | Mover RMSE 1 s (m) | vs. Blob (`95 %` CI) | Mover MAE 1 s (m) | vs. Blob MAE (`95 %` CI) | All-Ray RMSE 1 s (m) | Hazard `<1 m` F1 (Prec / Rec) | Energy `E1-v2` `SC_REGS` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `persistence` (locked `I11`) | – | `2.328` | — | `1.498` | — | `1.016` | `0.535` `(0.73 / 0.42)` | `0 nJ` |
| `blob` disc tracker (locked `I11`) | – | `2.097` | ref | `1.293` | ref | `1.379` | `0.652` `(0.69 / 0.62)` | `~0.9 nJ` (est.) |
| `I11` v1 `snn_s0` (locked) | 1 | `1.886` | `−10.1 %` | `1.330` | `+2.9 %` (worse) | `1.107` | `0.464` `(0.79 / 0.33)` | `511.0 nJ` |
| **`I11v2 snn_nodelay` (3-seed mean)** | **3** | **`1.818 ± 0.003`** | **`−13.3 % [12.5, 14.1]`** | **`1.181`** | **`−8.6 % [7.5, 9.7]`** | **`1.044`** | **`0.720`** `(0.68 / 0.77)` | **`360.1 nJ`** |
| **`I11v2 snn_delay` (3-seed mean)** | **3** | **`1.835 ± 0.005`** | **`−12.5 % [11.7, 13.3]`** | **`1.199`** | **`−7.2 % [6.1, 8.4]`** | **`1.076`** | **`0.710`** `(0.66 / 0.76)` | **`341.8 nJ`** |
| `I11v2 snn_delay_s0_int8` | 1 | `1.841` | `−12.2 % [11.5, 13.0]` | `1.196` | `−7.5 % [6.4, 8.6]` | `1.021` | `0.709` `(0.67 / 0.76)` | `347.3 nJ` |
| `I11v2 cnn_delay` (dense ctrl, 3-seed) | 3 | `1.780 ± 0.020` | `−15.1 % [14.3, 16.0]` | `1.150` | `−11.0 % [9.9, 12.2]` | `1.266` | `0.708` `(0.70 / 0.72)` | `3,796.2 nJ` |

**Per-seed breakdown (`s0 / s1 / s2`):**
* **`snn_delay`:** mRMSE `1.842 / 1.830 / 1.834 m`, allRMSE `1.020 / 1.016 / 1.193 m`, HazF1 `0.709 / 0.714 / 0.706`, Energy `347.9 / 322.5 / 354.9 nJ`.
* **`snn_nodelay`:** mRMSE `1.822 / 1.815 / 1.817 m`, allRMSE `1.122 / 1.010 / 1.001 m`, HazF1 `0.714 / 0.720 / 0.724`, Energy `374.1 / 347.8 / 358.4 nJ`.
* **`cnn_delay`:** mRMSE `1.782 / 1.803 / 1.755 m`, allRMSE `1.334 / 1.222 / 1.241 m`, HazF1 `0.708 / 0.697 / 0.719`, Energy `3,796.2 nJ`.

---

## 2. Pre-Registered Hypothesis Verdicts (`PLAN.md` §3)

1. **H1 (Accuracy without hedging):** **PARTIAL PASS.** Both 3-seed spiking models decisively reverse `I11` v1's hedging (**MAE `−7.2 %` to `−8.6 %`** vs. blob) and preserve static walls (`snn_nodelay`: `1.028×` persistence, **PASS** `≤ 1.05×`; `snn_delay`: `1.059×`, with `s0/s1` at `1.004×/1.000×`), while mover-ray RMSE (`−12.5 %` / `−13.3 %` vs. blob) stays below the `≥ 15 %` bar (only the `3,796 nJ` dense CNN hits `15.1 %`, at `+24.6 %` static-wall corruption).
2. **H2 (Spiking Hazard Alarm):** **CLEAR PASS.** Both 3-seed spiking models beat `I11` v1 (`0.464`), beat `blob` (`0.652 / 62 %`), and tie the dense CNN control (`0.708 / 72 %`, no significance test was run) at **`F1 = 0.710` (`76 %` recall) for `snn_delay`** and **`F1 = 0.720` (`77 %` recall) for `snn_nodelay`**.
3. **H3 (Synaptic Delay Ablation):** **NOT SUPPORTED ON ACCURACY (`snn_nodelay` wins by `0.92 % [0.75, 1.10]`), SUPPORTED ON ENERGY (`−5.1 %`).** Recurrent Circular Conv-ALIF (`carry=True`) already supplies temporal memory; snapping DCLS delays to integer taps trims energy slightly (`341.8` vs. `360.1 nJ`) at a small `0.9 %` RMSE cost.
4. **H4 (Event-Only Energy Win):** **PARTIAL PASS.** Input layer drops **25×** (`489 → 19.5 nJ`, `0` spikes on static walls). Total 3-seed energy is **`341.8 nJ`** (`snn_delay`) / **`360.1 nJ`** (`snn_nodelay`) — **`11.1× / 10.5×` cheaper than matched dense `cnn_delay` (`3,796.2 nJ`)** and `33 %` cheaper than `I11` v1 (`511 nJ`), though above the `< 100 nJ` sub-target due to the 3-layer 32-ray Conv-ALIF's `1.03 M` spatial synapses.

---

## 3. Visual Verification (`gifs/`) & Closed-Loop (`closed_loop/`)

* Crossing clips: [`gifs/i11v2_crossing_0_none.gif`](gifs/i11v2_crossing_0_none.gif) (+ `_strip.png`), [`gifs/i11v2_crossing_1_pursuer.gif`](gifs/i11v2_crossing_1_pursuer.gif) (+ `_strip.png`).
* Closed-loop 2,160-episode test: [`closed_loop/README.md`](closed_loop/README.md) (`PLAN_CL.md`, `cl_choice.json`, `analysis.json`).
* Code & locks: [`PLAN.md`](PLAN.md), [`PLAN.sha256`](PLAN.sha256), [`frozen.json`](frozen.json), [`scripts/i11v2_spiking_delay.py`](../../scripts/i11v2_spiking_delay.py), [`scripts/i11v2_eval_and_gifs.py`](../../scripts/i11v2_eval_and_gifs.py), [`scripts/i11v2_closed_loop.py`](../../scripts/i11v2_closed_loop.py).
