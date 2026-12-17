# V3.2 PLAN — Zero-Deadzone Post-Correction Spiking Estimator (Eliminating `V3.1` `none` Drift)

Written and locked 2026-12-17 before any V3.2 evaluation.  
Fixes the single remaining flaw of `V3.1 CL-SNN-G`: on nominal (`none`) runs, `V3.1 CL-SNN-G` still lost `−3.8 pts` vs. `Frozen` (`−5.8 pts` vs. `OL-SNN`) and triggered spurious updates on `23 %` of nominal steps because its post-correction spiking estimator reused the open-loop `ReS-RMA-v2` weights without a zero-deadzone objective.

## 1. Method (`V32DeadzoneSNNController`, Purely Spiking)
* Collect post-correction `reaff_post` traces (`DeconfoundedPostCorrectionYaw` contrasts) on disjoint training seeds `199900–199905` across `none`, `steer_pos/neg`, and yaw shifts (`±15/±30/±45/±60/+75`, `yaw_flip_45`).
* Fine-tune each `ReS-RMA-v2` bipolar spiking adapter (`net 0, 1, 2`) strictly as a **post-correction residual estimator** with an explicit **Zero-Output Deadzone + Sparsity Loss**:
  * For `|true_res_deg| < 4.0°` (healthy or already compensated): `8.0 * |30 * e_yaw| + 0.30 * mean(|spk|)` — forces exact silence and zero drift!
  * For `|true_res_deg| >= 4.0°`: `SmoothL1(30 * e_yaw, clip(true_res_deg, ±45°))` — preserves fast closed-loop convergence!
* Deploy as `self.post_adapter` inside `GatedClosedLoopSNNController` (keeping the exact `V3.1 CL-SNN-G` gates, zero test tuning).

## 2. Locked Evaluation (Fresh Disjoint Seeds `199000–199011`, `12` seeds × `3` nets × `4` eps = `144` eps/cond)
* **Arms:** `Frozen`, `CL-Heur-G` (`V3.1` matched control), `CL-SNN-G` (`V3.1` parent), **`CL-SNN-DZ` (`V3.2` zero-deadzone spiking)**.
* **Conditions (`8`):** `none`, `steer_pos`, `steer_neg` (no-harm set `harm3`), plus `yaw_p60`, `yaw_m60`, `yaw_p75`, `yaw_flip_45`, `yaw_ramp` (`oor5`).
* **Hypotheses (paired bootstrap over `36` `(net, seed)` units, `10,000` resamples):**
  * **H1 (Silence & Zero-Drift on `none`):** `CL-SNN-DZ` cuts nominal update duty from `V3.1`'s `~23 %` down to `< 3 %` and achieves `none` success within `±3 pts` of `Frozen` (and beats `CL-SNN-G` on `harm3`).
  * **H2 (Retained OOD Yaw Recovery):** `CL-SNN-DZ` keeps `oor5` success equivalent to `CL-SNN-G` and `CL-Heur-G` (TOST `±5 pts`) while staying quiet once compensated!
