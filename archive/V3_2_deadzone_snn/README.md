# V3.2 — Zero-Deadzone Post-Correction Spiking Adapter (`CL-SNN-DZ`)

**Verdict: PARTIAL WIN / HONEST PARETO TRADE-OFF (`10.7×` LOWER NOMINAL DUTY & BEST `harm3` SCORE OF ALL ARMS, BUT UNDER-GATES EXTREME `OOR5` TWISTS UNDER `V3.1`'S UNCHANGED GATE THRESHOLD).**
Fine-tuning `V3.1`'s post-correction spiking residual estimator with a dedicated zero-deadzone penalty (`±4°`, `w_dz = 25`) and dead-zone spike-sparsity loss (`w_spk = 0.08`) slashed spurious nominal updates **`10.7×`** (`21.48% → 2.00%` on `none`), lifted nominal success **`+3.47 pts`** (`75.0% → 78.5%`, statistically indistinguishable from `Frozen 80.6%` at `−2.08 pts [−5.56, +1.39]`), and achieved the **highest `harm3` score of all four arms (`71.5%`, beating `CL-Heur-G 66.0%` by `+5.56 pts [+0.93, +10.65]` and `CL-SNN-G 68.8%` by `+2.78 pts [+0.23, +5.32]`)**. However, because `V3.2` kept `V3.1`'s locked integrator gate threshold unchanged while dead-zone training attenuated small-to-medium residual outputs, update duty under `yaw_p60` dropped **`5×`** (`49.99% → 9.82%`), starving the closed-loop integrator on extreme OOD twists (`OOR5`: `40.6%` vs. `65.0%` for `CL-SNN-G`).

---

## 1. Setup (Pre-Registered in `PLAN.md`)
- **Residual trace collection:** `144` MuJoCo rollouts (`6` disjoint train seeds `199900–199905` × 8 conditions × 3 `SNN v2` nets).
- **Offline training effect (all 3 `post_snn_dz_net{0,1,2}.pt`):**
  - `net0`: dead-zone MAE `1.239° → 0.055°` (`−95.6%`), dead-zone spike rate `10.98% → 3.75%`, active fault MAE `15.25° → 14.09°`.
  - `net1`: dead-zone MAE `1.282° → 0.336°` (`−73.8%`), dead-zone spike rate `15.78% → 6.06%`, active fault MAE `17.33° → 14.46°`.
  - `net2`: dead-zone MAE `2.534° → 0.192°` (`−92.4%`), dead-zone spike rate `15.94% → 9.37%`, active fault MAE `17.54° → 15.74°`.
- **Closed-Loop MuJoCo Test:** `4,608` fresh episodes (`12` disjoint test seeds `199000–199011` × 3 nets × 4 eps = `144` eps/condition across 8 conditions × 4 arms), analyzed with 10,000-resample paired cluster bootstrap over `(seed, net)` clusters.

---

## 2. Closed-Loop Results (`4,608` Fresh MuJoCo Episodes)

| Arm | `none` | `harm3` | `OOR5` | `steer+` | `steer−` | `yaw+60°` | `yaw−60°` | `yaw+75°` | `yaw_flip` | `yaw_ramp` | Duty `none` | Duty `y+60°` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Frozen` | **80.6%** | 67.4% | 37.1% | 59.7% | 61.8% | 26.4% | 27.1% | 18.1% | 37.5% | 76.4% | 0.00% | 0.00% |
| `CL-Heur-G` | 75.7% | 66.0% | **66.8%** | 65.3% | 56.9% | **66.7%** | **63.9%** | **61.1%** | **66.7%** | 75.7% | 0.50% | 5.12% |
| `CL-SNN-G` (`V3.1`) | 75.0% | 68.8% | 65.0% | **67.4%** | 63.9% | 63.9% | 61.8% | 56.9% | 63.9% | **78.5%** | 21.48% | 49.99% |
| **`CL-SNN-DZ` (`V3.2`)** | **78.5%** | **71.5%** | 40.6% | **67.4%** | **68.8%** | 32.6% | 37.5% | 17.4% | 36.8% | **78.5%** | **2.00%** | 9.82% |

### Key Paired Bootstrap Contrasts (95% CI)
- **`CL-SNN-DZ − Frozen`:** `none`: **`−2.08 pts` (`[−5.56, +1.39]`, no significant harm)**; `harm3`: **`+4.17 pts` (`[−0.00, +8.80]`)**; `OOR5`: **`+3.47 pts` (`[+0.56, +6.67]`)**.
- **`CL-SNN-DZ − CL-SNN-G`:** `none`: **`+3.47 pts` (`[−0.69, +8.33]`)**; `harm3`: **`+2.78 pts` (`[+0.23, +5.32]`, significant win)**; `OOR5`: **`−24.44 pts` (`[−29.44, −19.44]`)**.
- **`CL-SNN-DZ − CL-Heur-G`:** `none`: **`+2.78 pts` (`[−2.78, +9.72]`)**; `harm3`: **`+5.56 pts` (`[+0.93, +10.65]`, significant win!)**; `OOR5`: **`−26.25 pts` (`[−31.11, −20.97]`)**.
- **Nominal spiking sparsity:** post-correction SNN firing rate on `none` dropped to **`5.41%`**.

---

## 3. Mechanistic Diagnosis
1. **Why `none` and `harm3` jumped cleanly:** Eliminating the `1.2°–2.5°` nominal bias cut spurious nominal updates from `21.5%` down to `2.0%` (`10.7×`), stopping the integrator from injecting phantom yaw corrections during healthy navigation and non-yaw shifts (`steer_neg` jumped `63.9% → 68.8%`, beating `CL-Heur-G` by `+11.8 pts`).
2. **Why `OOR5` fell:** Keeping `V3.1`'s fixed gate threshold (`gate_thr`) after dead-zone + sparsity training attenuated residual magnitudes caused `duty_y60` to collapse `50.0% → 9.8%`, preventing the integrator from climbing all the way to `±60° / +75°` (while still tracking slow `yaw_ramp` at `78.5%`!).
3. **Clear next step (for thesis/future work):** Jointly co-calibrate `gate_thr` on a validation split after dead-zone training (since `CL-SNN-DZ` has `10.7×` lower noise floor on `none`, its gate threshold can safely sit `~3×` lower to restore full `OOR5` climb speed while keeping nominal duty `< 3%`).

---

## 4. Files
- Plan: `archive/V3_2_deadzone_snn/PLAN.md` (`PLAN.sha256`)
- Script: `scripts/v32_deadzone_snn.py`
- Results: `archive/V3_2_deadzone_snn/results/analysis.json`, `train_summary.json`, `v32_rows.jsonl`
- Figure (visually verified): `archive/V3_2_deadzone_snn/figures/fig_v32_deadzone.png`

## Videos

Rendered 18 Dec 2026, frames checked by eye 24 Dec. Episodes were picked by rules written before looking (`gifs/PROGRESS_videos.md`, `gifs/picks.json`). Each panel plays to its real end, and every arm's replay matches its logged row (`gifs/replay_check_*.json`). MP4 copies are local only (`media/new_clips/`).

| Clip | Condition | What is visible |
|---|---|---|
| [v32_A.gif](gifs/v32_A.gif) ([strip](gifs/v32_A_strip.png)) | no shift, first test episode | All arms reach the goal. V3.1 keeps updating without a fault; V3.2 stays quiet. |
| [v32_B.gif](gifs/v32_B.gif) ([strip](gifs/v32_B_strip.png)) | yaw +75°, first test episode | All arms reach the goal, but V3.2 corrects only about 5° of the 75°. |
| [v32_L.gif](gifs/v32_L.gif) ([strip](gifs/v32_L_strip.png)) | yaw +60°, first case where V3.1 succeeds and V3.2 fails | **Limitation.** V3.2 never corrects and hits an obstacle, as `Frozen` does; the heuristic and V3.1 reach the goal. |
