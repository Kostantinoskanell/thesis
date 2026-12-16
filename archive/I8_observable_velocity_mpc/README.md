# I8 — Observable-Velocity MPC: Is the Moving-Obstacle Gap Closable from the 32-Ray LiDAR?

**Date:** 2026-12-15 to 2026-12-16 (Windows 11 laptop, MuJoCo, CPU only, 6 workers)  
**Plan & Lock:** [`PLAN.md`](PLAN.md) (`PLAN.sha256`, locked 2026-12-16 00:10 EET before any evaluation episode; amendment A1 added UTF-8 analysis fix + amendment-aware lock check).  
**Status:** Complete — all **1,800 / 1,800 units (54,000 episodes)** over 40 fresh seeds (`113000–113039`) finished, `oracle_check` (`30/30` exact match with `MPC-T1`) passed, `32/32` GIF replay panels matched the logged rows and all 7 contact strips were inspected visually. Uncommitted (per `PLAN.md`).

![I8 rho plot](figures/fig_i8_rho.png)

---

## TL;DR & Decision-Rule Verdict

* **Question:** AV (`archive/AV_avoidability/`) proved that Frozen `SNN v2`'s moving-obstacle collisions are mostly avoidable by the privileged `T1` MPC teacher (which knows true mover positions and velocities), whereas a position-only MPC removes only ~7–12%. Can the velocity information the teacher uses be **recovered from the robot's own 32-ray LiDAR history**?
* **Decision rule outcome (`PLAN.md` §6):** **`CONTINUE` — the information IS in the 32-ray scan** (`H1: ρ(MPC-obs) ≥ 0.5` supported in **3 of 4** conditions at Holm `p = 0.0004`):
  * **`none`:** `MPC-obs` reaches **`98.1%` success** and **`1.1%` moving collisions** (vs. Frozen `17.9%`, `MPC-exact` `0.7%`) → `R = 93.9% [89.8, 97.2]`, **`ρ = 0.98 [0.93, 1.02]`** (Holm `p = 0.0004` → **supported**).
  * **`crowd (+9)`:** `MPC-obs` reaches **`86.8%` success** and **`11.5%` moving collisions** (vs. Frozen `40.6%`, `MPC-exact` `2.8%`) → `R = 71.7% [67.6, 75.6]`, **`ρ = 0.77 [0.72, 0.81]`** (Holm `p = 0.0004` → **supported**).
  * **`pursuer (0.45 m/s)`:** `MPC-obs` reaches **`63.3%` success** and **`34.5%` moving collisions** (vs. Frozen `44.1%`, constant-velocity `MPC-T1` `32.9%`) → `R = 21.8% [17.4, 26.3]`, **`ρ = 0.86 [0.74, 1.00]`** vs. `MPC-T1` (Holm `p = 0.0004` → **supported**). Against pursuit-law `MPC-exact` (`12.9%` moving), `ρ = 0.31 [0.25, 0.36]` (a scan tracker cannot know the hidden pursuit law).
  * **`fast_movers (×5)`:** `MPC-obs` reaches **`64.0%` success** and **`35.2%` moving collisions** (vs. Frozen `53.4%`, `MPC-exact` `13.1%`) → `R = 34.2% [29.4, 38.4]`, **`ρ = 0.45 [0.40, 0.50]`** (**inconclusive** vs. `0.5`).
* **Why `fast_movers` lags (Phase 2 `MPC-vis` diagnostic):** The visibility-limited oracle (`MPC-vis`, which sees the true state of any mover hit by a LiDAR ray in the last 0.6 s) achieves **`82.9%` success / `16.2%` moving collisions (`ρ = 0.92 [0.90, 0.95]`)**, whereas perfect-association KF (`MPC-PA`) gets only **`65.0%` (`ρ = 0.48 [0.42, 0.52]`)**. Thus the `fast_movers` gap is **not** visibility or data association — it is **Kalman filter lag** on the sudden `×5` velocity jump and wall bounces (visible directly in `gifs/fast_movers_G1_seed113000_ep0_strip.png`).
* **Velocity estimate helps (`S2`, `MPC-obs − MPC-pos`):** Significant in **4 of 4** conditions (`−15.6` none, `−13.5` fast, `−4.3` pursuer, `−25.4 pts` crowd; Holm `p ≤ 0.00086`).
* **Hand tracker vs. perfect association (`S3`, `MPC-obs − MPC-PA`):** **TOST equivalent (`±3 pts`)** on `none` (`+0.3`), `fast_movers` (`+0.9`), and `pursuer` (`+0.5`); on `crowd`, hand association loses **`+5.8 pts [+4.0, +7.6]`** (Holm `p = 8.7e-7`) where `MPC-PA` recovers `ρ = 0.92 [0.89, 0.95]` (`92.9%` success).
* **Implication for the thesis:** The moving-obstacle gap (`M12`) is **not** an information-theoretic dead end — 32-ray LiDAR history carries nearly 100% of the signal needed on `none`, `pursuer` (CV), and `crowd` (with good association). Because `I11` showed that a small per-ray spiking range forecaster does not beat a Cartesian disc tracker, the real engineering path is **object/blob-level motion representation** (or a spiking architecture fed multi-frame egocentric motion features), not raw per-ray prediction.

---

## 1. Main Quantitative Tables (40 Fresh Seeds `113000–113039`, 54,000 Episodes)

### 5-Way Outcomes (% of episodes: `success / moving / static / fall / timeout`)

![I8 moving collisions](figures/fig_i8_moving.png)

| Arm | `none` | `fast_movers` | `pursuer` | `crowd` |
| :--- | :---: | :---: | :---: | :---: |
| **Frozen SNN v2** | `80.0 / 17.9 / 1.6 / 0.5 / 0.0` | `45.1 / 53.4 / 1.0 / 0.5 / 0.0` | `54.0 / 44.1 / 1.6 / 0.3 / 0.0` | `55.5 / 40.6 / 3.3 / 0.6 / 0.0` |
| **Frozen SNN v2 + loom** | `81.4 / 15.5 / 2.6 / 0.4 / 0.0` | `43.5 / 52.8 / 3.2 / 0.5 / 0.0` | `53.8 / 42.4 / 3.3 / 0.5 / 0.0` | `57.1 / 37.1 / 4.8 / 0.9 / 0.0` |
| **MPC-pos** (true pos, `v = 0`) | `72.0 / 16.7 / 10.7 / 0.7 / 0.0` | `44.1 / 48.7 / 7.0 / 0.2 / 0.0` | `51.2 / 38.8 / 9.4 / 0.6 / 0.0` | `49.7 / 36.9 / 13.1 / 0.3 / 0.0` |
| **MPC-obs** (`ScanTracker`) | **`98.1 / 1.1 / 0.2 / 0.6 / 0.0`** | **`64.0 / 35.2 / 0.2 / 0.7 / 0.0`** | **`63.3 / 34.5 / 1.8 / 0.4 / 0.0`** | **`86.8 / 11.5 / 1.1 / 0.5 / 0.1`** |
| **MPC-PA** (perfect assoc.) | `98.5 / 0.8 / 0.1 / 0.7 / 0.0` | `65.0 / 34.2 / 0.2 / 0.5 / 0.0` | `64.4 / 34.0 / 1.1 / 0.5 / 0.0` | `92.9 / 5.8 / 0.7 / 0.6 / 0.1` |
| **MPC-vis** (vis. oracle, expl.) | `98.7 / 0.7 / 0.1 / 0.5 / 0.1` | `82.9 / 16.2 / 0.1 / 0.8 / 0.0` | `65.4 / 32.7 / 1.5 / 0.4 / 0.0` | `95.2 / 3.6 / 0.6 / 0.5 / 0.1` |
| **MPC-exact** (privileged) | `98.6 / 0.7 / 0.1 / 0.5 / 0.2` | `86.2 / 13.1 / 0.1 / 0.7 / 0.0` | `66.3 / 12.9 / 20.2 / 0.2 / 0.2` | `96.3 / 2.8 / 0.5 / 0.4 / 0.0` |
| **MPC-T1** (privileged CV) | – | – | `65.4 / 32.9 / 1.3 / 0.3 / 0.0` | – |

### Relative Moving-Collision Reduction `R` (%) and Share of Privileged Headroom `ρ`

| Test / Arm | `none` | `fast_movers` | `pursuer` | `crowd` |
| :--- | :---: | :---: | :---: | :---: |
| **`R` (MPC-obs vs Frozen)** | `93.9 [89.8, 97.2]` | `34.2 [29.4, 38.4]` | `21.8 [17.4, 26.3]` | `71.7 [67.6, 75.6]` |
| **`R` (MPC-PA vs Frozen)** | `95.8 [93.1, 98.1]` | `35.9 [31.2, 40.2]` | `23.0 [18.8, 27.0]` | `85.8 [82.9, 88.5]` |
| **`R` (MPC-vis vs Frozen)** | `96.3 [93.6, 98.5]` | `69.6 [66.2, 72.8]` | `26.0 [21.1, 30.8]` | `91.2 [88.8, 93.4]` |
| **`R` (Privileged ref)** | `96.3 [93.6, 98.6]` | `75.5 [71.8, 79.1]` | `25.4 [20.6, 30.4]` (`T1`) | `93.2 [90.9, 95.4]` |
| **`H1: ρ(MPC-obs) ≥ 0.5`** | **`0.98 [0.93, 1.02]` (supp.)** | `0.45 [0.40, 0.50]` (incl.) | **`0.86 [0.74, 1.00]` (supp.)** | **`0.77 [0.72, 0.81]` (supp.)** |
| **`S1: ρ(MPC-PA) ≥ 0.5`** | **`1.00 [0.96, 1.03]` (supp.)** | `0.48 [0.42, 0.52]` (incl.) | **`0.90 [0.78, 1.05]` (supp.)** | **`0.92 [0.89, 0.95]` (supp.)** |
| **`X: ρ(MPC-vis)` (expl.)** | `1.00 [0.98, 1.02]` | `0.92 [0.90, 0.95]` | `1.02 [0.95, 1.09]` | `0.98 [0.96, 1.00]` |
| **`X: ρ(MPC-pos)`** | `0.07 [-0.03, 0.16]` | `0.12 [0.06, 0.17]` | `0.47 [0.31, 0.65]` | `0.10 [0.03, 0.15]` |
| **`X: ρ(Frozen + loom)`** | `0.14 [0.10, 0.17]` | `0.01 [-0.01, 0.04]` | `0.15 [0.06, 0.25]` | `0.09 [0.07, 0.12]` |

### Secondary Contrasts (`S2`, `S3`, `S4`, paired seed bootstrap, Holm over 4 conditions)

| Contrast | `none` | `fast_movers` | `pursuer` | `crowd` |
| :--- | :---: | :---: | :---: | :---: |
| **`S2` moving: `obs − pos`** | **`-15.6 [-18.0, -13.4]`** (`p=2.2e-15`) | **`-13.5 [-16.0, -11.0]`** (`p=1.8e-12`) | **`-4.3 [-6.6, -2.0]`** (`p=8.6e-4`) | **`-25.4 [-28.1, -22.6]`** (`p=8.5e-20`) |
| **`S3` moving: `obs − PA`** | `+0.3 [-0.1, +0.8]` (**TOST ≡ ±3**) | `+0.9 [-0.3, +2.2]` (**TOST ≡ ±3**) | `+0.5 [-0.5, +1.5]` (**TOST ≡ ±3**) | **`+5.8 [+4.0, +7.6]`** (`p=8.7e-7`, **tracker worse**) |
| **`S4` success: `obs − Frozen`** | `+18.1 [+15.9, +20.0]` | `+18.9 [+16.1, +21.5]` | `+9.3 [+7.4, +11.2]` | `+31.4 [+28.7, +34.0]` |
| **`S4` success: `obs − pos`** | `+26.1 [+23.8, +28.3]` | `+19.9 [+17.4, +22.2]` | `+12.2 [+10.0, +14.3]` | `+37.2 [+34.3, +39.9]` |

---

## 2. Tracker Accuracy & Verification

![I8 tracker quality](figures/fig_i8_tracker.png)

* **Tracker quality (medians across 40 seeds, movers within 4 m):**
  * Recall within 2 m: **`1.000`** (`none`, `fast_movers`, `pursuer`) and **`0.995`** (`crowd`; `MPC-PA` `0.997`).
  * Median position error: **`3.3 mm`** (`none`), **`7.9 mm`** (`fast_movers`), **`3.7 mm`** (`pursuer`), **`14.8 mm`** (`crowd`).
  * Median confirmed velocity error: **`0.017 m/s`** (`none`), **`0.043 m/s`** (`fast_movers`), **`0.027 m/s`** (`pursuer`), **`0.055 m/s`** (`crowd`).
  * `max |recast − obs|`: **`0.0 m`** everywhere (exact LiDAR ray match).
  * Runtime: `14.3–16.7 ms/decision` total (tracker + MPC) on CPU.
* **Plumbing & replay checks:**
  * `oracle_check`: `MPC-oracle ≡ MPC-T1` on **30/30** rows (`results/oracle_check/identity.json`).
  * `gifs/replay_check.json`: **32/32** panels across 8 picked GIFs (`G1` / `G2` per condition) matched logged outcomes exactly; all 7 unique contact strips inspected visually (`gifs/*_strip.png`).
* **Caveats & scope:**
  * `ScanTracker` uses the known static map (walls + static discs, same as all AV MPC arms), the known mover radius (`0.4 m`), and the simulator's robot pose for ego-motion compensation.
  * Tracker hyperparameters (`q = 0.5`, `sig1 = 0.35`, `n_confirm = 2`, `max_coast_s = 0.8`) sat on the tuning grid edge in `q`, `sig1`, and `max_coast_s` (bounded above by `MPC-PA` and `MPC-vis`).
  * This result proves **observability** (the scan contains the velocity signal); closing the gap with a deployable **spiking** student still requires a motion-aware student architecture and distillation recipe.

---

## 3. Archived Files

* Code: `src/nmc/controllers/{scan_tracker,observable_mpc}.py`, `scripts/i8_{runner,tune,analysis,figures,gifs,checks,lock,seed_scan,explore}.py`, `tests/test_i8_tracker.py` (2/2 pass)
* Plans & tuning: `PLAN.md`, `PLAN.sha256`, `tracker_params.json`, `seed_scan.json`, `results/tune/`, `results/oracle_check/`, `results/pilot/`
* Full 40-seed evaluation & tables: `results/eval/episodes.jsonl` (54,000 rows), `results/eval/track/`, `analysis/`
* Figures: `figures/{fig_i8_moving,fig_i8_rho,fig_i8_tracker,fig_i8_explore_fast}.png`
* Verification GIFs & strips: `gifs/{none,fast_movers,pursuer,crowd}_G{1,2}_*.{gif,png}`, `gifs/{picks,replay_check}.json`
* Debug log: [`docs/debug-log/2026-12-15_i8-crlf-hash-check.md`](../../docs/debug-log/2026-12-15_i8-crlf-hash-check.md)
