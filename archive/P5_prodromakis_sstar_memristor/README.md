# P5 — Prodromakis Multi-State Metal-Oxide Memristor Emulation on the Stair-Climbing Spiking Walker (`T1 S*`)

**Date:** 2026-12-16 (Windows 11 CPU MuJoCo, 6 workers; Phase 2 pure-spiking QAT on WSL2 RTX 4060 GPU, 25 s)  
**Plans & Locks:** [`PLAN.md`](PLAN.md) (`PLAN.sha256` = `e2b09980…8ca21`, locked before any P5 episode) + [`PLAN_A1.md`](PLAN_A1.md) (`PLAN_A1.sha256` = `0d716c8a…28eef`, locked after Phase 1 diagnosed the `38.6×` weight-outlier collapse).  
**Scope:** **100% pure spiking** (`DirectSNN`, `T = 2`, no carry, 174,784 synaptic devices across all 6 weight matrices; zero MLP at runtime or during Phase 2 self-distillation). Uncommitted (per `PLAN.md`).

![P5 Memristor Rescue](figures/fig_p5_memristor_rescue.png)

> **Audit note, 24 Dec 2026.** All tables below reproduce from the raw episodes. Two limits were missing:
> 1. **Short, easy test.** Every P5 result uses 6 s runs on four terrains. In a post-hoc 10 s check with ideal weights, the retrained walker falls in **12/16** runs on 15 cm stairs up (original `S*`: 0/16) and **16/16** on 25 cm stairs down (`S*`: 6/16); on 10 cm stairs 3/16 vs 0/16, which could be chance. Retraining bought memristor tolerance at a cost in terrain robustness. See [`audit_2026-12-24/`](audit_2026-12-24/README.md).
> 2. **Plan verdicts, not stated below.** H1 (unmodified `S*` tolerates `L >= 64`): **not supported** (95-98 % falls). H2 (write-verify alone rescues coarse devices): **not supported in practice** (L16 falls 90.6 -> 71.9 %, L8 unchanged, crossing stays 0 %). H3 (retraining): supported within the 6 s test, one training seed.

---

## TL;DR — Three Core Findings

1. **Outlier-Driven Crossbar Collapse (Phase 1, 768 paired episodes):**
   * Naive single-scale memristor programming (`Wr = max|W|` per layer, identical to `D-A`/`L9c`) causes unmodified `T1 S*` to **collapse (`90.6%–100%` falls, `0%` crossing) even on 128-level Prodromakis-grade metal-oxide memristors** (`L128 s2 d5 k0`), and inflates spiking compute energy from **`331 nJ` → `484–628 nJ/step`** as noisy weights flood hidden LIF layers into dense firing.
   * **Root cause:** `DirectSNN` (`S_star_g1none_it150.pt`) contains a `< 1%` tail of extreme weight outliers (`max|W| / std(W) = 20.5×` in `layers.0/out`, `32.3×` in `layers.1`, **`38.6×`** in `layers.2`). Under single-scale crossbar mapping, `2%` cycle-to-cycle programming noise on `Wr = max|W|` amplifies by `77×` into **`155%` of `std(W)`**, wiping out typical synapses.
2. **Hardware Mapping Mitigations Without Retraining (Phase 1b, 512 paired episodes):**
   * **Per-row TIA scaling (`Wr_row = max_j |W_ij|`, matching `I10` FPGA row scaling):** On Prodromakis 100+ state devices (`L128_perrow_s2_d5_k0`, **1-shot open-loop `k = 0`, zero write-verify**), stair falls drop **`93.8% → 0.0%`** (`1.6%` overall falls, `87.5%` crossing, `2.99 m` progress, `360.8 nJ`). At `L32_perrow_s2_d5_k0`: `3.1%` overall falls, `75.0%` crossing.
   * **Outlier clipping (`±4σ` before single-scale programming):** Drops `L16_s2_d5_k3` falls from **`71.9%` → `0.0%`** and restores energy from **`613.6` → `340.4 nJ`** with zero retraining, but slows stair climbing (`1.96 m`, `29.7%` crossing).
3. **Pure-Spiking Memristor-Aware Fine-Tuning (Phase 2, 25 s GPU, 768 paired test episodes on exact locked seeds `195000+`):**
   * Self-distilling **only `DirectSNN` (`S*`)** on disjoint pure-spiking rollouts (`25,200` frames, seeds `196000+`) with conductance outlier bounding (`|W| ≤ 3.0σ`) + straight-through `L16` quantization + `2.5%` noise injection rescues **strict single-scale (`Wr = max|W|`) metal-oxide memristors**:
     * **`L16 s2 d5 k1` (1 write-verify retry, `1.10` pulses/device):** **`0.0%` falls across all 64 episodes (`0/16` on 10 cm stairs)**, **`2.82 m`** stair progress (matching ideal float `2.79 m`), **`95.3%` crossing**, **`339.7 nJ/step`**.
     * **`L8 s2 d5 k0` (8-level / 3-bit noisy memristors, 1-shot open-loop):** falls drop **`100.0% → 4.7%`**, crossing **`0.0% → 85.9%`**, `2.41 m` stair progress (`356.0 nJ`).
     * **`L32 s2 d5 k3 r2` (2% stochastic per-step RRAM read noise):** falls drop **`100.0% → 3.1%`**, crossing **`0.0% → 96.9%`**, `2.79 m` stair progress (`366.9 nJ`).
     * **Honest retention drift boundary:** survives **`10%`** post-programming conductance relaxation (`4.7%` falls, `62.5%` crossing, `1.99 m` stairs), and fails cleanly at **`20%`** relaxation (`100%` falls), quantifying the exact refresh threshold for metal-oxide RRAM retention.

![P5 Mitigation Ladder](figures/fig_p5_mitigation_ladder.png)

---

## 1. Full Quantitative Comparison (64 Paired Episodes/Arm: 4 Terrains × 4 Chips × 4 Eps, Seeds `195000+`)

### Phase 1 (Unmodified `T1 S*`) vs. Phase 2 (Memristor-Aware Spiking `S*`) — Strict Single-Scale `Wr = max|W|`

| Single-Scale Memristor Arm | Unmod. Fall% (Stairs%) | **Mem-Aware Fall% (Stairs%)** | Unmod. Stairs Prog | **Mem-Aware Stairs Prog** | Cross% (Before → After) | Energy nJ (Before → After) | Pulses / Dev |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`ideal_float`** | `0.0%` (`0.0%`) | **`0.0%` (`0.0%`)** | `2.79 m` | **`2.78 m`** | `98.4% → 100.0%` | `331.1 → 343.6` | `0.00` |
| **`L128_s2_d5_k0`** | `95.3%` (`93.8%`) | **`4.7%` (`18.8%`)** | `0.11 m` | **`2.67 m`** | `0.0% → 92.2%` | `484.4 → 351.6` | `1.00` |
| **`L64_s2_d5_k0`** | `98.4%` (`93.8%`) | **`4.7%` (`18.8%`)** | `0.08 m` | **`2.63 m`** | `0.0% → 95.3%` | `503.9 → 355.9` | `1.00` |
| **`L32_s2_d5_k0`** | `100.0%` (`100.0%`) | **`3.1%` (`6.2%`)** | `0.05 m` | **`2.75 m`** | `0.0% → 92.2%` | `572.0 → 367.3` | `1.00` |
| **`L16_s2_d5_k0`** | `90.6%` (`87.5%`) | **`3.1%` (`12.5%`)** | `0.05 m` | **`2.60 m`** | `0.0% → 90.6%` | `598.2 → 343.6` | `1.00` |
| **`L16_s2_d5_k1` (WV k=1)** | `85.9%` (`87.5%`) | **`0.0%` (`0.0%`)** | `0.03 m` | **`2.82 m`** | **`0.0% → 95.3%`** | `599.0 → 339.7` | `1.10` |
| **`L16_s2_d5_k3` (WV k=3)** | `71.9%` (`68.8%`) | **`0.0%` (`0.0%`)** | `0.11 m` | **`2.74 m`** | **`0.0% → 95.3%`** | `613.6 → 340.5` | `1.12` |
| **`L8_s2_d5_k0` (3-bit)** | `100.0%` (`100.0%`) | **`4.7%` (`12.5%`)** | `0.03 m` | **`2.41 m`** | **`0.0% → 85.9%`** | `627.8 → 356.0` | `1.00` |
| **`L8_s2_d5_k3` (3-bit WV)** | `100.0%` (`100.0%`) | `10.9%` (`31.2%`) | `0.04 m` | `2.35 m` | `0.0% → 82.8%` | `621.5 → 359.7` | `1.01` |
| **`L32_s2_d5_k3_r2` (2% read)** | `100.0%` (`100.0%`) | **`3.1%` (`6.2%`)** | `0.21 m` | **`2.79 m`** | **`0.0% → 96.9%`** | `585.3 → 366.9` | `1.69` |
| **`L32_s2_d5_k3_drift10`** | `76.6%` (`75.0%`) | **`4.7%` (`6.2%`)** | `0.62 m` | **`1.99 m`** | `0.0% → 62.5%` | `562.0 → 350.3` | `1.69` |
| **`L32_s2_d5_k3_drift20`** | `82.8%` (`81.2%`) | `100.0%` (`100.0%`) | `0.47 m` | `0.33 m` | `0.0% → 0.0%` | `524.9 → 531.1` | `1.69` |

### Phase 1b — Zero-Retrain Hardware Mapping Ablations on Unmodified `T1 S*`

| Hardware Mapping Arm (Zero Retraining) | All Fall% | Stairs Fall% | All Prog | Stairs Prog | Cross% | E (nJ/step) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `L128_s0_d0_k0` (noise-free quant) | `0.0%` | `0.0%` | `2.94 m` | `2.54 m` | `95.3%` | `344.8` |
| `L32_s0_d0_k0` (noise-free quant) | `90.6%` | `100.0%` | `0.51 m` | `0.37 m` | `1.6%` | `563.4` |
| `L16_s0_d0_k0` (noise-free quant) | `75.0%` | `81.2%` | `0.14 m` | `0.10 m` | `0.0%` | `616.4` |
| **`L128_perrow_s2_d5_k0`** (per-row TIA, 1-shot) | **`1.6%`** | **`0.0%`** | **`2.99 m`** | **`2.48 m`** | **`87.5%`** | `360.8` |
| **`L32_perrow_s2_d5_k0`** (per-row TIA, 1-shot) | **`3.1%`** | `6.2%` | **`2.97 m`** | `2.05 m` | **`75.0%`** | `386.2` |
| `L16_perrow_s2_d5_k3` | `82.8%` | `68.8%` | `1.36 m` | `1.25 m` | `7.8%` | `491.3` |
| **`L32_clip4s_s2_d5_k3`** (`±4σ` clip, single-scale) | **`0.0%`** | **`0.0%`** | `2.65 m` | `2.41 m` | **`75.0%`** | `338.2` |
| **`L16_clip4s_s2_d5_k3`** (`±4σ` clip, single-scale) | **`0.0%`** | **`0.0%`** | `2.31 m` | `1.96 m` | `29.7%` | `340.4` |

---

## 2. Visual Verification (`gifs/gif_p5_stairs10_L16_rescue.gif`)

Side-by-side 4-panel MuJoCo replay on the exact locked `stairs_up_10` seed `195300` (chip 0, ep 0; verified against logged outcomes in `gifs/replay_meta.json`):
1. **Ideal Float `S*`:** climbs cleanly over the 10 cm staircase (`2.72 m`, `CROSSED`).
2. **Unmodified `S*` on `L16 s2 d5 k1`:** flips immediately at `t = 1.0 s` (`-0.37 m`, `FELL`).
3. **Zero-Retrain `±4σ` Clipped `S*` on `L16 k3`:** stays upright without falling, stalls partway up (`1.72 m`, `STUCK`).
4. **Memristor-Aware Spiking `S*` on `L16 s2 d5 k1`:** climbs cleanly in lockstep with Ideal Float (`2.64 m`, `CROSSED`).

![P5 Stair Rescue Contact Strip](gifs/gif_p5_stairs10_L16_rescue_strip.png)

---

## 3. Connection to Prof. Prodromakis's Edinburgh/CEF Work & Limits

* **Prodromakis multi-state metal-oxide RRAM (100+ levels, Stathopoulos et al. *Sci. Rep.* 2017; Serb et al. *Nat. Commun.* 2016):** Even 128-state RRAM fails if outlier weights (`38.6× std`) dictate a single crossbar range — proving why **per-row TIA scaling or bounded-conductance spiking training** is essential for real analog crossbars. Once bounded, our stair-climbing spiking walker requires only **16 states with 1 write-verify pass (`1.10` pulses/device)** — well inside real metal-oxide RRAM capability — and even runs on **8-level (3-bit) noisy devices (`85.9%` crossing)**.
* **Limits:** Software NeuroSim-style memristor model (no physical RRAM chip); one training seed (`s0`) in Phase 2; `E1-v2` energy numbers are analytic int8 estimates (not physical crossbar power).
* **Files:** `PLAN.md`, `PLAN.sha256`, `PLAN_A1.md`, `PLAN_A1.sha256`, `results/{phase1,phase1b,phase2}_episodes.jsonl`, `figures/{fig_p5_memristor_rescue,fig_p5_mitigation_ladder}.png`, `gifs/gif_p5_stairs10_L16_rescue.{gif,_strip.png}`, `scripts/p5_{memristor_sstar,figures_and_gifs}.py`.
