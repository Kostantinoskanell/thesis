# I11v2 PLAN — Event-Only Synaptic-Delay Circular Conv-ALIF Range & Hazard Forecaster

Written and locked 2026-12-16 before any I11v2 test-set evaluation.  
Reuses the exact locked `data/i11/` train / val / test splits (2,880 / 960 / 2,400 episodes; 200 fresh test maps `67100–67119`), exact world-forecast targets, and exact locked heuristic predictions (`persistence`, `cv`, `kalman`, `blob`) from `I11` (`archive/I11_spiking_range_forecaster/`).

## 1. Motivation (Why I11 v1 Missed the Bar & What Is Genuinely Spiking Here)
`I11` v1's flat `198 → 256 → 256 → 96` stateless SNN had three root weaknesses:
1. **96% dense float input cost (`489 / 511 nJ`):** every static wall ray ran dense analog MACs every step.
2. **No circular geometry and no temporal memory:** flattened 198-d linear layers had zero rotational equivariance and `carry=False`, causing ray-to-ray jitter and early overfitting.
3. **Pure MSE hedging:** lowered mover RMSE (`−10.4%` vs. blob tracker) while making MAE worse (`+2.6%`), all-ray RMSE worse (`+9.2%` vs. persistence), and near-hazard recall `0.33` vs. `0.62` (`F1 0.47` vs. `0.65`).

`I11v2` tests **three genuinely spiking mechanisms** together:
1. **Event-Only Binary Sigma-Delta Input (`6 × 32` binary `{0, 1}` spikes):** ego-compensated ON/OFF change events (`±0.025 m`, `±0.10 m`), event-gated spatial edge spikes, and event-gated proximity spikes. Static walls emit **0 spikes** (zero input MACs on event-driven hardware).
2. **Learnable Synaptic Delays (`DCLS-1D` over an 8-step 1-bit binary shift register, `d ∈ [0..7]`):** differentiable Gaussian-interpolated synaptic delays during training (Hammouamri et al., ICLR 2024), snapped to **exact integer shift-register taps** at inference for zero-multiply spike coincidence velocity detection.
3. **Recurrent Circular Conv-ALIF (`carry = True` across 25 Hz episode sequences) + Anti-Hedging Two-Head Output:**
   * Head A: motion-gated residual range `ŷ = clip(r_t + g · 4 · Δr, 0, 8)` trained with Smooth-L1/Huber + MSE hybrid + static-gate regularization.
   * Head B: dedicated per-ray **Spiking Hazard Alarm** LIF neuron (`P(y < 1.0 m)` trained with weighted BCE/Focal loss, threshold chosen strictly on `val`).

## 2. Models & Controls (All Trained on `data/i11/feat_train`, Selected Strictly on `feat_val`)
1. **`snn_delay` (3 seeds: 0, 1, 2):** Full Event-Only + Learnable Integer-Snapped Delays (`D=8`) + Recurrent Circular Conv-ALIF (`48 → 48`, `k=5`, `dil=1,2`, `carry=True`) + Motion Gate + Spiking Hazard Head. Evaluated both float and int8 fake-quantised + exact integer-snapped delays.
2. **`snn_nodelay` (3 seeds: 0, 1, 2, ablation):** Identical architecture with all synaptic delays fixed at `d = 0` (isolates delay value).
3. **`cnn_delay` (3 seeds: 0, 1, 2, non-spiking control):** Matched Circular Conv1d-GRU (`48 → 48`, same `D=8` delay/temporal span, same binary event input + same loss) to separate spiking-specific vs. architecture-general gains.
4. **Locked `I11` baselines (unchanged files in `data/i11/preds_{val,test}/`):** `persistence`, `cv`, `kalman`, **`blob`** (disc tracker), and `I11` v1 `snn_s0..2` (`511 nJ`).

## 3. Hypotheses & Evaluation Rules (Test Set Scored ONCE After `frozen.json`)
Cluster bootstrap (`10,000` resamples over the 200 fresh test maps, identical to `scripts/i11_eval.py`):
* **H1 (Accuracy without hedging):** On mover-bearing rays at 1 s, `snn_delay` achieves lower **RMSE** (`≥ 15%` reduction vs. `blob` tracker) **AND** lower **MAE** than `blob` tracker (CI excluding 0), while keeping all-ray RMSE `≤ 1.05 ×` persistence.
* **H2 (Spiking Hazard Alarm):** On near-hazard detection (`y < 1 m` on mover rays at 1 s), `snn_delay`'s dedicated spiking hazard head beats `I11` v1 (`F1 0.47`) and is tested head-to-head against the `blob` tracker (`F1 0.65`, recall `0.62`), using threshold locked strictly on `val`.
* **H3 (Synaptic Delay Ablation):** `snn_delay` beats `snn_nodelay` on mover-ray RMSE and/or hazard F1 at 1 s.
* **H4 (Event-Only Energy Win):** Under `E1-v2` 45 nm int8 accounting (counting actual measured input event rates + hidden LIF spike rates), `snn_delay` cuts energy by `≥ 5×` vs. `I11` v1 (`511 nJ` → `< 100 nJ/forecast`) and is cheaper than `cnn_delay`.

## 4. Visual Verification
Render side-by-side clips (`gifs/`) comparing **Ground Truth**, **Disc Blob Tracker (`blob`)**, **`I11` v1 SNN**, and **`I11v2` Spiking Delay-ALIF** (showing both predicted ranges and spiking hazard alarms!) on the exact `I11` crossing clips + a pursuer clip. Nothing committed without review.
