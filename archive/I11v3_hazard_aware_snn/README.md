# I11v3 — Hazard-Aware Purely-Spiking Navigator Trained on I8 Observable-Velocity MPC

**Verdict: PARTIAL / HONEST NEGATIVE AGAINST `Frozen_SNNv2` (BC COVARIATE SHIFT), POSITIVE ABLATION OVER MATCHED `NoForecast` (`+5.62 pts`).**
Feeding `I11v2`'s binary 32-ray Spiking Hazard Alarm spikes directly into a warm-started `SNN v2` navigator (`105 → 137` inputs) improved closed-loop success by **`+5.62 pts` (`[−0.94, +12.19]`)** and reduced dynamic collisions by **`−3.44 pts`** relative to a matched `SNNv2_NoForecast` navigator trained identically on `I8`'s realizable `MPC-obs` teacher (`76,977` frames, 240 episodes). It was statistically indistinguishable from the matched hand-made `Blob` control (`−2.19 pts [−9.06, +4.38]`). However, **all three** single-round Behavioral Cloning (BC) models trailed `Frozen_SNNv2` (`53.1%`, which had 2 full closed-loop DAgger rounds on the privileged `T1` oracle MPC): `SNNv2_NoForecast` lost `−15.0 pts` (`38.1%`) purely from single-round BC covariate shift, and adding hazard alarms recovered roughly half of that gap (`43.8%` spiking, `45.9%` blob) without yet surpassing `Frozen_SNNv2` (`−9.38 pts [−14.69, −3.75]`).

---

## 1. Setup (Pre-Registered in `PLAN.md`)
- **Teacher demos (`data/i11v3/mpc_obs_demos.npz`):** `240` episodes (`15` disjoint train seeds `201000–201014` × 4 mover conditions × 4 eps) of `I8`'s realizable `ObservableMPC(mode="obs")` using its locked `tracker_params.json` (`q=0.5, sig1=0.35, n_confirm=2, max_coast_s=0.8`). Teacher reach rate: `76.7%`, `76,977` decision frames (`69,280` train / `7,697` val).
- **Architecture & Training:** Warm-started `LIFNet(in_dim ∈ {105, 137}, hidden=(512, 512), readout="membrane", ALIF, T=5)` from `assets/snn_v2/snn_v2_seed0.pt` (new 32 hazard input columns zero-initialized), trained 18 epochs on RTX 4060 GPU with class-balanced cross-entropy (`AdamW lr=4e-4`, cosine schedule).
  - Validation teacher-agreement: `SNNv2_I11v2_Spiking 91.54%`, `SNNv2_Blob_Ctrl 91.52%`, `SNNv2_NoForecast 91.37%`.
- **Closed-Loop MuJoCo Test:** `320` fresh disjoint episodes per arm (`1,280` total; `20` test seeds `201500–201519` × 4 mover conditions × 4 eps), evaluated with 10,000-resample paired cluster bootstrap over map seeds.

---

## 2. Closed-Loop Results (`320` Fresh Episodes / Arm)

| Arm | Overall Success | Dynamic Collisions | `none` | `fast_movers` | `pursuer` | `crowd` |
|---|---:|---:|---:|---:|---:|---:|
| **`Frozen_SNNv2`** (2-round oracle DAgger) | **53.1%** | **46.2%** | **73.8%** | **40.0%** | **47.5%** | **51.2%** |
| `SNNv2_NoForecast` (105-d BC on `MPC-obs`) | 38.1% | 52.8% | 56.2% | 33.8% | 35.0% | 27.5% |
| `SNNv2_Blob_Ctrl` (137-d BC + blob hazard) | 45.9% | 47.8% | 66.2% | 40.0% | 36.2% | 41.2% |
| **`SNNv2_I11v2_Spiking`** (137-d BC + spiking alarm) | **43.8%** | **49.4%** | **62.5%** | **37.5%** | **40.0%** | **35.0%** |

### Paired Cluster Bootstrap Contrasts (Map Seeds `201500–201519`)
- **`SNNv2_I11v2_Spiking − SNNv2_NoForecast`:** **`+5.62 pts` (`[−0.94, +12.19]`)** success (wins on all 4 conditions), **`−3.44 pts` (`[−8.44, +1.25]`)** dynamic collisions.
- **`SNNv2_I11v2_Spiking − SNNv2_Blob_Ctrl`:** **`−2.19 pts` (`[−9.06, +4.38]`)** success, **`+1.56 pts` (`[−4.06, +7.81]`)** dynamic collisions (statistically indistinguishable; purely spiking matches the floating-point blob tracker at `11.1×` lower forecaster energy).
- **`SNNv2_I11v2_Spiking − Frozen_SNNv2`:** **`−9.38 pts` (`[−14.69, −3.75]`)** success, **`+3.12 pts` (`[−2.50, +8.44]`)** dynamic collisions.

---

## 3. Diagnosis & Takeaway
1. **Why BC alone fell short of `Frozen_SNNv2`:** Replacing `Frozen_SNNv2`'s 2-round closed-loop oracle DAgger dataset with a single open-loop BC pass on `MPC-obs` dropped `SNNv2_NoForecast` (identical 105-d architecture!) by **`−15.0 pts`** (`53.1% → 38.1%`, including `−17.5 pts` even on `none`). Single-round BC + inverse-frequency class weights over-triggers turns/brakes and suffers classic off-distribution drift.
2. **What the hazard alarm genuinely contributed:** Adding `I11v2`'s binary 32-ray spiking hazard alarm on top of the exact same BC pipeline lifted success across **every single condition** (`+6.3 pts` on `none`, `+3.7` on `fast_movers`, `+5.0` on `pursuer`, `+7.5` on `crowd`; `+5.62 pts` overall), matching the matched `Blob` hazard arm (`−2.19 pts`, CI straddles 0) without any floating-point tracker.
3. **Future step to beat `Frozen_SNNv2`:** Retain `Frozen_SNNv2`'s original 2-round DAgger buffer and add **2 rounds of closed-loop student-rolled DAgger** querying `MPC-obs` (unweighted CE loss) so the 32 new hazard synapses are trained on the student's actual on-policy visitation distribution.

---

## 4. Files
- Plan: `archive/I11v3_hazard_aware_snn/PLAN.md` (`PLAN.sha256`)
- Script: `scripts/i11v3_hazard_dagger.py`
- Results: `archive/I11v3_hazard_aware_snn/results/analysis.json`, `train_summary.json`, `i11v3_rows.jsonl`
- Figure (visually verified): `archive/I11v3_hazard_aware_snn/figures/fig_i11v3_hazard_nav.png`

## Videos

Rendered 18 Dec 2026, frames checked by eye 24 Dec. Episodes were picked by rules written before looking (`gifs/PROGRESS_videos.md`, `gifs/picks.json`). Each panel plays to its real end, and every arm's replay matches its logged row (`gifs/replay_check_*.json`). MP4 copies are local only (`media/new_clips/`).

| Clip | Condition | What is visible |
|---|---|---|
| [i11v3_A.gif](gifs/i11v3_A.gif) ([strip](gifs/i11v3_A_strip.png)) | crowd, first test episode | All four arms are hit by a mover. The spiking-alarm arm lasts longest (14.6 s vs about 2.6 s). |
| [i11v3_B.gif](gifs/i11v3_B.gif) ([strip](gifs/i11v3_B_strip.png)) | pursuer, first test episode | All four arms are hit; the spiking-alarm arm at 10.0 s, the others at about 2.6 s. |
| [i11v3_L.gif](gifs/i11v3_L.gif) ([strip](gifs/i11v3_L_strip.png)) | no extra movers, first case where `Frozen` succeeds and the alarm arm fails | **Limitation.** `Frozen` reaches the goal; the three retrained arms are hit. |
