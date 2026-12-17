# I11v3 PLAN — Hazard-Aware Purely-Spiking Navigator Trained via DAgger on `I8` Observable-Velocity MPC

Written and locked 2026-12-17 before any I11v3 training or evaluation.  
Fixes the `I11v2-CL` finding (hard reactive overrides hurt `Frozen SNN v2` by `−11.9 pts`) by **feeding `I11v2`'s 32-ray Spiking Hazard Alarm directly into a purely-spiking `SNN v2` navigator (`105 + 32 = 137 → ALIF 512 → ALIF 512 → 4`)** warm-started from `snn_v2_seed0.pt` and trained via imitation + DAgger against `I8`'s realizable **Observable-Velocity MPC teacher (`MPC-obs`)**!

## 1. Strictly Matched Arms (Same Teacher Episodes, Same Architecture, Same Training Budget)
1. **`Frozen SNN v2`:** Untouched baseline (`snn_v2_seed0.pt`).
2. **`SNNv2-NoForecast` (`in_dim = 105`, ablation control):** Warm-started from `snn_v2_seed0.pt`, fine-tuned on the exact `MPC-obs` demonstrations (no forecaster input — isolates teacher-only gain!).
3. **`SNNv2 + Blob-Control` (`in_dim = 137`, matched hand-made control):** Warm-started identically (`32` new input cols zero-initialized), fed the `I11` tuned disc `blob` tracker's 32-ray `< 1 m` 1 s hazard flags + 1 s nearness delta.
4. **`SNNv2 + I11v2-Spiking` (`in_dim = 137`, ours — 100 % purely spiking end-to-end!):** Warm-started identically, fed `I11v2 snn_delay_s0`'s 32-ray Spiking Hazard Alarm spikes (`P(y < 1 m) >= 0.575`)!

## 2. Data & Evaluation Splits (Zero Seed Overlap)
* **Training demonstrations (`MPC-obs` + student DAgger round):** Disjoint seeds `201000–201014` (`15` seeds × `4` mover conditions × `4` eps = `240` teacher episodes + `120` DAgger episodes).
* **Locked Test Evaluation:** Fresh disjoint seeds `201500–201519` (`20` seeds × `4` mover conditions `none / fast_movers / pursuer / crowd` × `4` eps = **`320` episodes per arm, `1,280` total**).

## 3. Hypotheses (Paired Bootstrap over `20` test seeds, `10,000` resamples)
* **H1 (Solves the `I11v2-CL` Override Trap):** `SNNv2 + I11v2-Spiking` achieves higher goal success AND lower dynamic collisions than `Frozen SNN v2` (reversing `I11v2-CL`'s `−11.9 pts` loss!).
* **H2 (Forecaster Value Above Teacher Alone):** `SNNv2 + I11v2-Spiking` vs. `SNNv2-NoForecast` isolates the true closed-loop value of the spiking hazard input.
* **H3 (Spiking vs. Matched `blob` Control):** `SNNv2 + I11v2-Spiking` vs. `SNNv2 + Blob-Control` head-to-head on goal success and dynamic collision rate across all 4 mover conditions.
