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
