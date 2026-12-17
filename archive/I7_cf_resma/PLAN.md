# I7 PLAN — Climbing-Fiber Error-Gated Local Plasticity (`CF-Re-SMA v3`)

Written and locked 2026-12-16 before any I7 evaluation.  
Directly tests **Idea I7** from `docs/IDEA_BUCKET.md`: upgrading open-loop 3-factor synaptic plasticity (`Re-SMA-v2`, which updated weights on 100 % of steps from uncorrected features and saturated at ~36°) to **closed-loop cerebellar climbing-fiber error-gated plasticity (`CF-Re-SMA`)** where the post-correction prediction error `δ_PC` directly gates `64` local parallel-fiber → Purkinje plastic synapses!

## 1. Architecture (`CFReSMAController`, Purely Spiking, Additive Subclass)
* **Granule-cell ALIF layer (`H = 64` spiking neurons):** driven by onboard mossy-fiber context `(1, v, w, a_onehot)` with fixed sparse random projections (`s_gr ∈ {0,1}^64`, eligibility trace `e_gr(t) = 0.85 e_gr(t-1) + s_gr(t)`).
* **64 local plastic synapses `W_pf ∈ R^64` (initialized at `0`):** exact zero-preservation on nominal (`W_pf = 0 ⇒ φ = 0°`).
* **Climbing-fiber 3rd factor (`δ_PC`):** post-correction yaw residual `r_t` computed by `V3.1`'s `DeconfoundedPostCorrectionYaw` + frozen post-correction spiking adapter (`ReS-RMA-v2` copy).
* **Auto-braking 3-factor local update:**
  `W_pf ← (1 - λ) W_pf + η · (e_gr / (||e_gr||² + ε)) · δ_PC · 1[active]`
  where `active = (|δ_PC| >= db) & (run_len >= ev_n) & (t >= holdoff)`.
  Readout: `ψ_hat = clip(W_pf · e_gr, ±ψ_max)`.
* **Key hardware metric:** **Write-duty %** (fraction of steps where `ΔW_pf ≠ 0`, i.e., actual memristor/SRAM weight writes vs. `100 %` in open-loop `Re-SMA-v2`!).

## 2. Matched Controls (Fresh Disjoint Seeds `198000–198011`, `12` seeds × `3` nets × `4` eps = `144` eps/cond = `864` eps/arm)
1. **`Frozen`:** Frozen SNN v2 baseline.
2. **`ReS-RMA-v2` (OL-SNN):** Open-loop spiking adapter (saturates on OOD yaw).
3. **`CL-SNN-G`:** `V3.1` locked gated closed-loop state-only spiking integrator (zero plastic weights).
4. **`CL-Heur-G`:** `V3.1` locked matched hand-made closed-loop control (zero spikes, zero learning).
5. **`CF-Re-SMA`:** Our climbing-fiber error-gated 64-synapse spiking plasticity controller.

## 3. Conditions (`6` total, exact `V3` / `V3.1` definitions, onset `3 s`)
* **`none`** (nominal no-harm & near-zero synaptic write check)
* **`yaw_p60`, `yaw_m60`, `yaw_p75`** (OOD magnitude extrapolation beyond `ReS-RMA-v2` training range)
* **`yaw_flip_45`** (`+45° → −45°` reversal at `12 s`)
* **`yaw_ramp`** (`0° → +60°` continuous tracking)

## 4. Hypotheses (Paired Bootstrap over `36` `(net, seed)` units, `10,000` resamples)
* **H1 (OOD Extrapolation & Reversal via Plasticity):** `CF-Re-SMA` beats open-loop `ReS-RMA-v2` by `≥ +10 pts` on the 5 OOD/reversal yaw conditions (`oor5`), CI excluding 0.
* **H2 (Equivalence vs. State-Only & Hand-Made Controls):** Head-to-head comparison of `CF-Re-SMA` vs. `CL-SNN-G` and `CL-Heur-G` on `oor5` (TOST `±5 pts`), `yaw_flip_45` settling time, and `none` harm.
* **H3 (Climbing-Fiber Auto-Braking Write Sparsity):** `CF-Re-SMA` cuts synaptic weight writes to `< 15 %` of steps on `none` and `< 50 %` of steps on steady OOD yaw (`yaw_p60`) compared to `100 %` continuous writes in uncorrected `Re-SMA-v2`.
