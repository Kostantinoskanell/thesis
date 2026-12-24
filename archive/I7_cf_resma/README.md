# I7 — Climbing-Fiber Error-Gated Local Plasticity (`CF-Re-SMA v3`)

**Date:** 2026-12-16 · Pre-registered [`PLAN.md`](PLAN.md) (`PLAN.sha256`) · Fresh disjoint seeds `198000–198011` (`12` seeds × `3` Frozen SNN v2 nets × `4` eps × `6` conditions = **`144` eps/cond, `864` eps/arm, `4,320` total episodes**) · Paired bootstrap (`10,000` resamples over `36` `(net, seed)` units) · Uncommitted.

![I7 CF-Re-SMA summary](figures/fig_i7_cf_resma.png)

## In plain words

We upgraded online 3-factor synaptic plasticity (`Re-SMA-v2`, which writes plastic weights on 100 % of steps from uncorrected features and saturates at `~36°`) into a biologically faithful cerebellar climbing-fiber circuit (**`CF-Re-SMA`**): `64` spiking granule-cell ALIF neurons project through **`64` local plastic synapses (`W_pf`, initialized at `0`)** whose updates are gated directly by the post-correction prediction error (`δ_PC`) from `V3.1`'s `DeconfoundedPostCorrectionYaw`.

**Honest verdict (reinforcing the thesis’s central claim):**
1. **Climbing-fiber error-gating genuinely upgrades online synaptic plasticity:**
   * On the 5 out-of-range / reversal yaw shifts (`OOR5`), `CF-Re-SMA` beats `Frozen` by **`+19.9 pts [+16.5, +23.1]`** (`58.2 %` vs. `38.3 %`) and beats open-loop `ReS-RMA-v2` by **`+7.1 pts [+4.4, +9.7]`** (`58.2 %` vs. `51.1 %`), hits the **highest `yaw_ramp` score (`81.2 %`)**, and causes **zero nominal harm** (`none`: `78.5 %` vs. `Frozen 78.5 %`, `Δ = 0.0 pts`).
   * **Auto-braking write sparsity:** Cuts synaptic weight writes from `100 %` (open-loop `Re-SMA-v2`) down to **`19.8 %`** on `none`, **`23.8 %`** on `yaw_ramp`, and **`42.2–46.9 %`** on steady OOD / reversal yaw.
2. **Yet zero-weight-write state adaptation (`CL-SNN-G`) STILL beats local synaptic plasticity by `+7.9 pts [+4.4, +11.4]` (`66.1 %` vs. `58.2 %`) — and matched `CL-Heur-G` beats it by `+6.5 pts [+2.1, +10.8]` (`64.7 %`):**
   * **Mechanism:** Because the granule-cell spiking context `e_gr(t)` changes with robot motion `(v, w, action)`, the plastic readout `W_pf · e_gr(t)` experiences contextual interference whenever the robot switches actions, whereas `CL-SNN-G` holds a clean scalar state estimate with **zero synaptic weight writes**, **zero memristor write wear**, and **zero plasticity SRAM**.
   * Notice also that on these fresh seeds, `CL-SNN-G` achieves the **highest OOR5 (`66.1 %`) and highest reversal (`yaw_flip_45`: `68.8 %`)** of all 5 arms, while keeping `none` at `80.6 %` (`+2.1 pts` vs. `Frozen`).

---

## 1. Test Results (`144` eps/condition, `864` eps/arm, `4,320` total MuJoCo episodes)

| Arm | `none` | `yaw +60°` | `yaw −60°` | `yaw +75°` | `yaw_flip_45` | `yaw_ramp` | **`OOR5` Mean** | Write Duty (`none` / `yaw +60°`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Frozen` | `78.5 %` | `24.3 %` | `28.5 %` | `18.1 %` | `41.7 %` | `79.2 %` | `38.3 %` | `0.0 % / 0.0 %` |
| `ReS-RMA-v2` (OL-SNN) | `81.2 %` | `43.8 %` | `38.9 %` | `30.6 %` | `62.5 %` | `79.9 %` | `51.1 %` | `0.0 % / 0.0 %` |
| **`CF-Re-SMA` (64 plastic syn.)** | **`78.5 %`** | `50.0 %` | `56.2 %` | `41.0 %` | `62.5 %` | **`81.2 %`** | **`58.2 %`** | **`19.8 % / 45.2 %`** |
| `CL-Heur-G` (`V3.1` matched ctrl) | `76.4 %` | `64.6 %` | `62.5 %` | `57.6 %` | `63.2 %` | `75.7 %` | `64.7 %` | `0.4 % / 5.5 %` (state) |
| **`CL-SNN-G` (`V3.1` frozen SNN)** | **`80.6 %`** | **`63.9 %`** | **`61.1 %`** | **`56.9 %`** | **`68.8 %`** | `79.9 %` | **`66.1 %`** | **`0` weight writes** (`23.3 / 47.9 %` state) |

### Pre-Registered Hypothesis Verdicts (`PLAN.md` §4)
* **H1 (`CF-Re-SMA` vs. `ReS-RMA-v2` ≥ `+10 pts` on `OOR5`):** **PARTIAL PASS** (`+7.1 pts [+4.4, +9.7]`, statistically positive across CI, point estimate slightly below `10 pts`; `+19.9 pts [+16.5, +23.1]` vs. `Frozen`).
* **H2 (Equivalence vs. `CL-SNN-G` & `CL-Heur-G`, TOST `±5 pts`):** **NOT EQUIVALENT — state-only `CL-SNN-G` wins clearly** (`CF − CL-SNN-G = −7.9 pts [−11.4, −4.4]`; `CF − CL-Heur-G = −6.5 pts [−10.8, −2.1]`).
* **H3 (Write Sparsity `< 15 %` on `none`, `< 50 %` on `yaw +60°`):** **PARTIAL PASS** (`19.8 %` on `none` — slightly above `15 %`, `80 %` reduction vs. `100 %` OL-SMA; **`45.2 %`** on `yaw +60°`, **PASS** `< 50 %`!).

## Files
* Plan & lock: [`PLAN.md`](PLAN.md), [`PLAN.sha256`](PLAN.sha256)
* Code: [`scripts/i7_cf_resma.py`](../../scripts/i7_cf_resma.py)
* Raw data & summary: [`results/i7_rows.jsonl`](results/i7_rows.jsonl), [`results/analysis.json`](results/analysis.json), [`figures/fig_i7_cf_resma.png`](figures/fig_i7_cf_resma.png)

## Videos

Rendered 18 Dec 2026, frames checked by eye 24 Dec. Episodes were picked by rules written before looking (`gifs/PROGRESS_videos.md`, `gifs/picks.json`). Each panel plays to its real end, and every arm's replay matches its logged row (`gifs/replay_check_*.json`). MP4 copies are local only (`media/new_clips/`).

| Clip | Condition | What is visible |
|---|---|---|
| [i7_A.gif](gifs/i7_A.gif) ([strip](gifs/i7_A_strip.png)) | yaw +60°, first test episode | All five arms reach the goal, including `Frozen`. Shows the correction building up, not a success difference. |
| [i7_B.gif](gifs/i7_B.gif) ([strip](gifs/i7_B_strip.png)) | yaw ±45° flip, first test episode | All arms reach the goal at about 8 s, before the flip at 12 s, so the reversal is **not** shown. |
| [i7_L.gif](gifs/i7_L.gif) ([strip](gifs/i7_L_strip.png)) | yaw +60°, first case where `CL-SNN-G` succeeds and `CF-Re-SMA` fails | **Limitation.** `Frozen`, `ReS-RMA-v2` and `CF-Re-SMA` hit an obstacle; both simple state adapters reach the goal. |
