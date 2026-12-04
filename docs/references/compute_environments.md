# Compute Environments

Three isolated environments are used, deliberately kept separate so a change in
one can't break another.

| Env | Where | Stack | Used for |
|-----|-------|-------|----------|
| `nmc` (conda) | Windows | Python 3.11, torch **CPU**, snntorch, mujoco, pybullet | The science stack: Go2NavEnv, MLP/SNN controllers, all closed-loop eval, figures |
| `nmc-rl2` (venv) | WSL2 | Python 3.12, JAX+CUDA, mujoco-playground 0.0.5, mjx 3.4.0, brax 0.12.1 | Go2 RL locomotion-policy training (D2) — GPU |
| `nmc-snn` (venv) | WSL2 | Python 3.12, **torch 2.13.0+cu130 (CUDA)**, snntorch 1.0.0 | **M5** SNN surrogate-gradient training on GPU (≥10 seeds) |

## Why the split
- `nmc-rl2` pins a pre-Warp Playground stack that was hard-won (see debug-log
  `playground-mjx-warp-conflict`); adding torch-CUDA to it risks a CUDA-version clash.
  `nmc-snn` is a clean venv so the RL stack stays untouched.
- Windows `nmc` torch is CPU-only, fine for MLP training (seconds) and closed-loop eval,
  but SNN BPTT is ~45 min/seed on CPU. M3 (few seeds) ran on Windows CPU in parallel
  (20 cores, thread-capped). **M5 (≥10 seeds) uses `nmc-snn` on the RTX 4060** — GPU
  matmul verified 2026-07-17 (~10–30× per-seed speedup expected).

## Data handoff
WSL reaches the repo at `/mnt/c/Users/hapos/Desktop/thesis`; models/datasets in
`assets/` and `data/` are shared across all three envs via the filesystem. Cross-runtime
numerical parity (WSL-trained → Windows-run) is guarded by
`scripts/verify_policy_parity.py` (D3a).

## Gotcha
`conda run -n nmc python -c "<multiline>"` fails ("scripts where arguments contain
newlines not implemented"). Use a script file, or chain single-line `conda run` calls
with `&&`. (Debug-log: `conda-run-inline-newlines`.)

## PC 2 (from 2026-11-27, weekend session W1)

| item | value |
|---|---|
| OS | Ubuntu 26.04.1 LTS (native Linux, no WSL), kernel 7.0 |
| CPU | 20 logical cores (`nproc`) |
| RAM | 30 GiB |
| GPU | NVIDIA GeForce RTX 5060 Ti, 16 GB (Blackwell, sm_120), driver 595.99 |
| Disk | 457 GB, ~121 GB free at setup |
| Toolchains present | g++ (system), `uv`; **no** conda, Isaac Lab, Vivado/Vitis HLS, Verilator, Icarus |

**MuJoCo pinned to 3.17.0** (see debug-log `cross-platform-nonreproducibility`: PC-1 Windows CSVs are not bit-reproducible here; re-run reference arms on PC 2).

**Env:** a single `uv` venv `thesis/.venv` (Python 3.11, torch CUDA cu128 wheel — Blackwell
needs CUDA ≥ 12.8 —, snntorch, mujoco, pybullet, SB3, gymnasium, matplotlib, pytest, scipy,
pandas, statsmodels). It plays the role of both the Windows `nmc` env (closed-loop eval, run
with `OMP_NUM_THREADS=1`) and the WSL `nmc-snn` env (GPU SNN training). No Windows/WSL
gotchas apply (no CRLF, no `MSYS_NO_PATHCONV`). Isaac Lab (L-track) is **not** installed:
Isaac Sim needs an NVIDIA EULA acceptance, which the weekend rules forbid the agent to do.
`data/` and `assets/` were copied by hand from the old PC (Google-Drive export) on 2026-11-27.
