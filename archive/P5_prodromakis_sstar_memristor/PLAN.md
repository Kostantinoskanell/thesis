# P5 PLAN — Prodromakis Multi-State Metal-Oxide Memristor Emulation on the Stair-Climbing Spiking Walker (`T1 S*`)

Written and locked 2026-12-16 before any P5 MuJoCo episode or Phase 2 training run.  
Every arm is **100% spiking (`DirectSNN`, `T = 2`, no carry, 174,784 weights)** — zero MLP deployment.

## 1. Scientific Motivation & Prodromakis Links
Links the thesis's flagship stair-climbing spiking walker (`T1 S*`: 96/96 on 10 cm stairs, 80.8% `LC5` full stack, 4.50× `I10` Vivado SAIF power win) directly to realistic metal-oxide RRAM/memristor non-idealities studied by Prof. Themis Prodromakis's group (CEF, University of Edinburgh):
* **Multi-state metal-oxide RRAM (100+ levels) & variability:** Serb et al. (*Nat. Commun.* 2016), Stathopoulos et al. (*Sci. Rep.* 2017), Prodromakis et al. (*IEEE TED* 2011).
* **Virtual memristor array evaluation of SNNs:** Huang, Serb, Stathopoulos & Prodromakis (*Neuromorphic Computing and Engineering* 2023).
* **Closed-loop write-and-verify programming:** Alibart, Gao & Strukov (*Nanotechnology* 2012) & ArC Instruments protocol (reusing the exact `DeviceArray` + write-verify semantics of `D-A` and `L9c`).

## 2. Device Model (All 6 Synaptic Matrices of `T1 S*`, 174,784 Devices)
Every synaptic matrix (`enc.fc`, `fuse_p`, `layers[0..2].fc`, `out`) is mapped via NeuroSim offset/reference columns `W = Wr · (2g - 1)`, `Wr = max|W0|` per layer, `g ∈ [a, b]` with fixed chip-instance `d2d` variability (`a ~ N(0, d2d)`, `b ~ N(1, d2d)`):
1. **Finite conductance states (`L`):** target `g* = round((W0/Wr + 1)/2 · (L - 1)) / (L - 1)`.
2. **Programming noise (`s2` = 2% c2c) + Write-and-Verify (`k ∈ {0, 1, 3}` retries):** pass 0 programs `g = clip(g* + N(0, sigma_prog), a, b)`; each verify pass checks `|g - g*| ≤ 0.5 / (L - 1)` and reprograms only failing devices with fresh noise (paired per chip instance across `k`).
3. **Retention drift (`drift ∈ {0, 0.10, 0.20}`):** relaxation toward mid-conductance `g ← g + drift · (0.5 - g)`.
4. **Stochastic read noise (`r ∈ {0, 0.02}`):** fresh `N(0, sigma_read)` added to conductance on every 50 Hz control step.

## 3. Protocol, Terrains, and Fresh Seeds
* **Model:** `assets/t1_terrain/t1s_final/S_star_g1none_it150.pt`, tiles `assets/t1_terrain/t1s_final/tiles_5001.npz`.
* **Terrains (4 cells):** `flat`, `rough_04`, `slope_up_20`, `stairs_up_10` (300 steps = 6.0 s @ 50 Hz, forward command 0.6 m/s, heading 0).
* **Fresh evaluation seeds:** `195000 + 100 * cell_idx + 10 * chip_inst + ep` for `chip_inst ∈ {0,1,2,3}`, `ep ∈ {0,1,2,3}` (**16 paired episodes/terrain = 64 paired episodes/arm**, paired per chip instance & start pose across all arms).
* **Fresh Phase 2 training seeds (disjoint):** `196000–196099` (never evaluated).

## 4. Phase 1 Arms (Zero-Retrain Memristor Characterization)
1. `ideal_float` (baseline)
2. Multi-state sweep (`c2c = 2%, d2d = 5%, k = 0`): `L128_s2_d5_k0`, `L64_s2_d5_k0`, `L32_s2_d5_k0`, `L16_s2_d5_k0`, `L8_s2_d5_k0`
3. Write-verify controls (`k = 1, 3`): `L16_s2_d5_k1`, `L16_s2_d5_k3`, `L8_s2_d5_k3`
4. Read noise & retention drift: `L32_s2_d5_k3_r2`, `L32_s2_d5_k3_drift10`, `L32_s2_d5_k3_drift20`

## 5. Metrics, Hypotheses & Phase 2 Gate
* **Primary metrics:** Fall rate (%, overall and on `stairs_up_10`), forward progress (m), crossing rate (`prog ≥ 2.5 m` & no fall), per-layer spike firing rates (`enc, h0, h1, h2`), and `E1-v2` analytic energy (nJ/step). Paired bootstrap 95% CIs over the 64 paired episodes (and 16 paired episodes per terrain).
* **H1 (Prodromakis multi-state robustness):** At Prodromakis-grade conductance resolution (`L ≥ 64` or `L = 128`, `s2 d5 k0`), `S_star` matches `ideal_float` fall rate within `±5 pts` (TOST) across all 4 terrains including 10 cm stairs, with `≤ 5%` energy inflation.
* **H2 (Write-verify hardware mitigation):** On coarse noisy memristors (`L16` / `L8`), write-verify (`k = 3`, zero retraining) significantly reduces falls / recovers stair progress vs. 1-shot `k = 0`.
* **H3 (Phase 2 — Pure Spiking Memristor-Aware Fine-Tuning Gate):** Triggered if any coarse/noisy regime (`L16_s2_d5_k0`, `L8_s2_d5_k3`, or `r2`/`drift20`) suffers `≥ 10%` falls or `≥ 0.30 m` progress drop on `stairs_up_10`. Fine-tune **only `DirectSNN` (`S_star`)** via pure-spiking self-distillation with straight-through memristor quantization + c2c/d2d/read/drift noise injection on disjoint training seeds `196000+`, then evaluate on the exact locked test seeds `195000+` paired against `ideal_float`, `k = 0`, and `k = 3`.

## 6. Visual Verification
Render side-by-side MuJoCo `stairs_up_10` GIFs + contact strips comparing `ideal_float`, failing noisy memristor `k = 0`, write-verify `k = 3`, and (if Phase 2 runs) memristor-aware spiking `S_star`, verified against logged outcomes. Nothing committed without review.
