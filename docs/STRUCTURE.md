# Repository map (where everything is)

_Updated 2026-11-25. Rule of thumb: **code in `src/`, runnable experiments in `scripts/`,
results in `archive/<milestone>/`, literature and decisions in `docs/references/`.**_

```
thesis/
├── README.md, ROADMAP.md      ← start here: overview + the plan/status table (R1 plan section)
├── src/nmc/                   ← the library (imported by every script)
├── scripts/                   ← one script per experiment step (130 files, prefixed by milestone)
├── archive/<milestone>/       ← RESULTS: README.md + figures + GIFs + CSV/logs per milestone
├── docs/                      ← explainer, literature, decision log, debug log (GitHub Pages site)
├── data/                      ← datasets (.npz, git-ignored, 324 MB)
├── assets/                    ← trained networks / checkpoints (git-ignored, 91 MB)
├── fpga/                      ← FPGA work (hdl/, pynq/) — Phase D
├── tests/                     ← pytest unit tests (plasticity, locomotion actor)
├── proposal/                  ← original thesis proposal (tex/pdf)
├── competition/               ← competition report / presentation / video
└── small_presentation/        ← M4 progress presentation (tex/pdf)
```

## `src/nmc/` — the library

| folder | what is inside |
|---|---|
| `envs/` | `go2_nav_env.py` the MuJoCo Go2 navigation world (LiDAR, obstacles, mid-episode shifts); `faults.py` sensor-fault injection for training (T2); `nav_env.py` the old kinematic env |
| `controllers/` | everything that picks an action: `snn.py` (ALIF SNN + R-STDP controller), `eprop_snn.py`, `meta_plastic.py` (meta-learned ABCD rule, M10), `thresh_adapt.py` (threshold adaptation, M14), `mlp.py`, teachers `privileged_expert.py` (old A*) and `mpc_teacher.py` (new MPC teacher, T1) |
| `encoding/` | `spike_encoding.py` observation → spikes (rate + time-to-first-spike) |
| `plasticity/` | `stdp.py`, `eprop.py` — reference learning rules (the "golden model" for the FPGA) |
| `eval/` | `energy.py` (v1), `energy_v2.py` (memory + int8 + QNN twin), `metrics.py` |
| `locomotion/` | spiking walking policies (`spiking_actor.py`, `popsan_actor.py`, rsl_rl glue) |
| `platform/` | Go2 in MuJoCo + the RL walker that executes velocity commands |
| `rl/` | numpy policy export / RL env helpers |

## `scripts/` — how to find a script

Scripts are named after the milestone they belong to:

| prefix | milestone | examples |
|---|---|---|
| `collect_expert*`, `dagger_go2`, `train_mlp_go2`, `train_snn_go2` | M1–M3 original training pipeline | |
| `m4*`, `m5*`, `m6*`, `pilot_m4` | M4–M6 plasticity tests and energy v1 | `m5_full_comparison.py` |
| `powered_retest.py`, `powered_analysis.py` | **P1** powered paired re-test (+ every new arm is evaluated here) | |
| `energy_v2*.py`, `quant_check.py` | **E1** energy model v2, QNN twin, int8 check | |
| `m10_meta_es.py` | **M10** meta-learned plasticity (evolution strategies) | |
| `m11_*`, `wsl_m11_train.sh` | **M11** domain-randomised networks | |
| `wsl_m13_tsweep.sh` | **M13** fewer-timestep networks | |
| `smoke_new_arms.py`, `m14_*` | **M14** new adaptation arms | |
| `t1_*` | **T1** new MPC teacher (sysid, eval, renders) | |
| `t2_*` | **T2** student v2 (collect, data, train MLP/SNN, eval) | |
| `l4_*`, `l5_*`, `l8_*`, `wsl_isaac_*` | locomotion layer (spiking walker) | |
| `wsl_*.sh` | anything run on the GPU inside WSL (Isaac Lab / CUDA) | |
| `render_*`, `watch_*`, `make_figures.py` | videos / figures | |

## `archive/` — results, one folder per milestone

Every folder has a `README.md` (what, why, how, results, honest reading) plus figures/GIFs.

| group | folders |
|---|---|
| foundations | `M0_scaffold`, `M1_env_shift`, `M1b_expert`, `D1_eprop`, `D2_go2_*`, `D3_go2_nav_env`, `D3a_*`, `P1_go2_mujoco`, `P1_quadruped` |
| navigation baselines + plasticity | `M2_mlp_baselines_go2`, `M3_snn_pretrain_go2`, `D4_popenc_snn`, `M4_*`, `M5_*`, `M6_energy`, `shift_taxonomy`, `ceiling_test`, `custom_map_demo` |
| **review + new work (Nov 2026)** | `R1_thesis_review` (the audit and plan), `R2_literature_2026-11-25` (paper review + new literature), `P1_powered_retest`, `E1_energy_v2`, `M10_meta_plasticity`, `M11_dr_alif`, `M13_tsweep`, `M14_new_arms`, `T1_teacher_v2`, `T2_student_v2` |
| locomotion | `L1_spiking_locomotion`, `L4_gait_check`, `L5_energy`, `L8_temporal_shrink` |

Note: `P1_go2_mujoco` / `P1_quadruped` are the early platform milestones; `P1_powered_retest` is
the 2026-11 powered re-test (same letter, different thing).

## `docs/`

| path | content |
|---|---|
| `explainer/README.md` | plain-language explanation of the whole thesis, with animated diagrams |
| `references/sota_decisions.md` | **decision log** D1…D22: every design choice, why, and the evidence |
| `references/sota_review_2026-11.md` | literature review (Nov 2026) + 2026-11-25 update |
| `references/*.md` | topic reading lists (SNN learning, locomotion, FPGA, memristors, …) |
| `debug-log/` | one file per bug found and how it was fixed |
| `concepts.md`, `index.md` | site pages (GitHub Pages) |

## `data/` and `assets/` (not in git)

* `data/imitation_go2*.npz` — old A*-teacher datasets (M2/M3, M11 augmented copies)
* `data/t2/round*.npz` — new MPC-teacher DAgger rounds (T2)
* `assets/snn_seeds/` old ALIF navigators (3 nets) · `assets/snn_dr/` M11 · `assets/snn_tsweep/` M13
  · `assets/t2/` new students · `assets/mlp_frozen_go2.pt` old MLP · walker policies `go2_policy*`

## Housekeeping notes

* `The Ronettes - Be My Baby (Official Audio).mp3` in the root is a personal file; it is never committed.
* `__pycache__/` folders are Python caches — safe to ignore.
