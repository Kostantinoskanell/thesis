# W1 — Autonomous weekend session, 28–29 Nov 2026 (PC 2)

> **Monday brief:** written Sunday evening, will appear here.

Running, timestamped log. Plan: `../../WEEKEND_PROMPT_2026-11-28.md` §6 (tracks A–G).
Newest entries at the bottom.

## Log

### 2026-11-27 (Fri evening) — Step 0: setup
* Repo at `~/Bobot_Kanellos/thesis`, `git pull` → already up to date (HEAD `df3f98f`).
* `data/` (1.2 GB, 303 files) and `assets/` (200 MB, incl. `snn_v2/`, `t2/`,
  `mujoco_menagerie/`, `snn_dr/`, `ceiling/`) were inside Google-Drive export folders
  (`*-20261127T15020?Z-1-001/`); moved to the repo root.
* **Fixed:** `.gitignore` ignored `/assets/` but not `/data/` (only `*.pt`/`*.npz` inside it),
  so the JSON/CSV files in `data/` were committable. Added `/data/` and `MUJOCO_LOG.TXT`.
* Machine: Ubuntu 26.04, 20 cores, 30 GB RAM, RTX 5060 Ti 16 GB — recorded in
  `docs/references/compute_environments.md` ("PC 2").
* Env: `uv` venv `.venv` (Python 3.11 + CUDA torch). No Isaac Lab → **Track E (locomotion)
  is blocked on this PC** (Isaac Sim needs EULA acceptance, which I may not do).
* `pytest tests/`: **26 passed**.

### 2026-11-27 17:39 — Step 0 verification: archive NOT bit-reproducible on PC 2 (first job, resolved)
* Frozen SNN v2 unit (net 1, seed 7000, dropout 0.20): 4/30 episodes match the archive; P1 unit
  (net 1, seed 7001): 1/30 per arm. PC 2 itself is deterministic (30/30 on re-run).
* Swept torch builds and 12 MuJoCo versions (`repro_check/mujoco_version_sweep.md`): torch has no
  effect; MuJoCo 3.11–3.17 are identical to each other but none matches the Windows archive
  (≤ 5/30). Cause: platform floating point (MSVC vs glibc libm), amplified by contact dynamics.
* **Decision (autonomous, revisit):** pin **MuJoCo 3.17.0**; never pair PC-2 rows with archived
  PC-1 rows; re-run every reference arm on PC 2 (doubles as a distributional replication of P1 and
  P3). Debug log: `docs/debug-log/2026-11-27_cross-platform-nonreproducibility.md`. Env freeze:
  `repro_check/pc2_pip_freeze.txt`.
* Speed: a 30-episode P1 e-prop task takes ≈ 1 min on one worker here (≈ 20 min on PC 1 under load).

### 2026-11-27 17:39 — Tracks launched
| track | what | where / how | resources | ETA |
|---|---|---|---|---|
| A | D-A tier 1 grid: 15 device arms **+ re-run P1 `Frozen SNN`, `e-prop SNN`** (17 arms), seeds 7000–7019 (60 units) | `nohup` `scripts/powered_retest.py` → `archive/DA_device_plasticity/grid_t1/episodes_grid_t1.csv`, log `grid_t1/run_grid_t1_a.log`, arms `grid_t1/arms.txt`. Pre-check: all 15 names parse; Frozen arms `learn=False` (bool, TypeError guard). Resume/extend: same command with `--seeds 40` | 10 CPU | ~3–5 h, then extend to 120 units |
| B | DR-frozen SNN v2 + ceilings, re-run Frozen/ThreshAdapt on phase-1 units | subagent → `archive/P4_dr_ceiling/` | GPU + 8 CPU | ~1 day |
| D | Fixed-point golden model, quantisation study, BRAM budget, HLS C++ + C-sim | subagent → `archive/F1_fixed_point/`, `fpga/` | ≤ 2 CPU | ~1 day |
| F | Literature sweep 2024–2026 (7 topics) | subagent → `docs/references/*.md`, `archive/R6_literature_2026-11-28/` | web | hours |
| G | Thesis skeleton + results chapters drafted from archives | subagent → `docs/thesis/` | — | hours |
| C | homeostatic gate S4′ | waits for Track F's homeostasis findings and free CPU | — | Sat |
| E | locomotion | **blocked**: no Isaac Lab on PC 2 (EULA) | — | — |

### 2026-11-27 17:40 — Track A incident (my error, fixed within minutes)
* `powered_retest.py --weight-log` writes weight logs to `<dir of --out>/weightlog/`. With `--out`
  directly in `archive/DA_device_plasticity/`, the grid's net 0 / seed 7000 logs **overwrote 3
  committed pilot weight-log files** (same unit names). Caught at `git status` ~6 min in.
* Fix: stopped the run, restored the pilot files with `git checkout`, deleted the partial grid
  output, relaunched with `--out archive/DA_device_plasticity/grid_t1/episodes_grid_t1.csv`
  (own subdirectory → own `weightlog/`). Verified: pilot files unmodified, new logs in `grid_t1/`.
* Lesson (already in §8 of the plan, repeated by me): give every run its own output directory.

### 2026-11-27 17:42 — Track C launched; Track A read-out prepared
* Track C (homeostatic gate S4′ + adaptive-threshold sigma-delta encoder) → subagent,
  `archive/S4_homeostatic_gate/`; literature + steer_bias mechanism diagnosis + implementation +
  screening first on ≤ 2 CPU; pairs against Track B's PC-2 Frozen/ThreshAdapt re-runs (B told to
  run them early, in a stable path).
* New `scripts/da_grid_analysis.py` (additive): the pre-registered D-A read-out — e-prop dev vs
  **matched** Frozen dev (Holm), gain retained with paired-bootstrap ratio CI, device cost,
  anchor check, ideal-gain replication of P1 on PC 2, `fig_retention.png` + `retention.gif`.
  Tested on partial data (in scratch, not in the live run directory).
* Track A stage 1 ETA ≈ 4.2 h (log: `grid_t1/run_grid_t1_a.log`).

### 2026-11-27 17:45 — Track G done (thesis skeleton) + 3 errata applied
* `docs/thesis/`: 13 files, ~22.4k words; chapters 04–08 drafted from the archives with
  `[src: …]` tags on every number; `TODO(W1)` slots for DR/ceilings, S4′, D-A grid, FPGA.
  The agent recomputed P1/P2/P3/D-A-pilot unit means from the CSVs (all match). Its list of 13
  cross-archive inconsistencies is in `docs/thesis/README.md`.
* Verified myself and fixed (errata, dated in place):
  1. root `README.md`: "R-STDP on the gait: fall rate 25 % → 53 %" came from D13's run on the
     non-walking PPO policy (D13 itself marks it ill-posed) → replaced by the valid L4 result
     (frozen 0/6 falls, R-STDP progressively collapses).
  2. root `README.md`: locomotion energy 1.04× → final v3 walker is 181.0 nJ = **1.03×**.
  3. `archive/P3_adaptation/README.md` §3: "e-prop and R-STDP leave the failure mix unchanged" —
     recomputed from `episodes_e1.csv`: R-STDP timeouts 20.3 % vs Frozen 26.5 % → corrected.
* Not changed (noted for the student): `archive/M6_energy/README.md` also quotes 1.04×; the D-A
  README still shows the superseded interim pilot table above the final one.
