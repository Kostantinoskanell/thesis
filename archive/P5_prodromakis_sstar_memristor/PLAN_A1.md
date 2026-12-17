# P5 PLAN Amendment A1 (2026-12-16) — Outlier-Driven Crossbar Collapse & Per-Row / Bounded-Weight Mitigations

Written after Phase 1 (`phase1_episodes.jsonl`, 768 episodes) revealed a dramatic hardware root cause:
* Under per-layer single-scale crossbar mapping (`Wr = max|W0|`, identical to `D-A` / `L9c`), `T1 S*` suffered **90.6%–100% falls** even at `L = 128` levels (`s2 d5 k0`), and its firing energy inflated from `331 nJ` to `484–628 nJ`.
* **Root cause:** `DirectSNN` (`S_star_g1none_it150.pt`) developed extreme weight outliers (`max|W| / std(W) = 20.5x` in `layers.0/out`, `32.3x` in `layers.1`, **`38.6x`** in `layers.2`), so `2%` c2c noise on `Wr = max|W|` amplified into **155% of `std(W)`**, destroying the network and flooding hidden LIF neurons into dense firing.

## Additive Arms (Same Locked Test Seeds `195000+`, Same 4 Chip Instances)
1. **Phase 1b (Hardware Mapping & Ablation, Zero Retraining):**
   * `L128_s0_d0_k0`, `L32_s0_d0_k0`, `L16_s0_d0_k0` (noise-free quantization isolation)
   * `L128_perrow_s2_d5_k0`, `L32_perrow_s2_d5_k0`, `L16_perrow_s2_d5_k3` (per-row TIA/column scaling `Wr_i = max_j |W_ij|`, matching `I10` FPGA scaling)
   * `L32_clip4s_s2_d5_k3`, `L16_clip4s_s2_d5_k3` (clipping outliers at `±4 std` before single-scale crossbar programming)
2. **Phase 2 (Pure-Spiking Memristor-Aware Fine-Tuning — `H3` Triggered!):**
   * Collect pure-spiking `S_star` closed-loop rollouts on disjoint training seeds `196000–196099` across `flat`, `rough_04`, `rough_08`, `slope_up_20`, `slope_down_20`, `stairs_up_10`, `stairs_down_10`.
   * Fine-tune **ONLY `DirectSNN` (`S_star`, 100% spiking)** via self-distillation (matching `ideal_float S_star` actions + sparsity regularization) with **outlier-bounded conductance (`|W| ≤ 3.0 std`) + straight-through `L16` quantization + `s2` programming/read noise injection** on RTX 4060 GPU.
   * Evaluate the resulting **memristor-aware spiking `S*`** on the **exact locked test seeds `195000+`** across single-scale `Wr = max|W|` (`L128`, `L64`, `L32`, `L16 k0/k3`, `L8 k3`, `L32 r2`, `L32 drift10/20`) — proving whether pure-spiking device-aware training restores `0%` stair falls and `~330 nJ` sparsity even on **single-scale noisy 16-level metal-oxide memristors**!
