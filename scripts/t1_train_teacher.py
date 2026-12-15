"""T1 teacher training wrapper: registers our T1 tasks, then runs Isaac Lab's stock
rsl_rl train.py unchanged (all its CLI flags work: --task, --num_envs, --max_iterations,
--resume --load_run <dir> --checkpoint model_N.pt, --seed, --headless).

Guard (debug-log 2026-12-14_t1-teacher-negative-std): rsl_rl's per-step `check_nan` only catches NaN.
A +-inf reward/observation silently turns the advantages and then the policy into NaN, which surfaces
an update later as "normal expects all elements of std >= 0.0". We replace it (at runtime, in this
process only; no installed file is edited) with a check that also catches +-inf, zeroes non-finite
entries in place and logs a count, so a single bad env step cannot poison the policy.

  (WSL, via scripts/t1_wsl.sh)  t1_train_teacher.py --task T1-Go2-Rough-Teacher-v0 --headless --num_envs 4096
"""
import os
import runpy
import sys

THESIS = "/mnt/c/Users/hapos/Desktop/thesis"
sys.path.insert(0, f"{THESIS}/src")
import nmc.locomotion.terrain_register  # noqa: E402,F401  (gym ids, no isaaclab import)

LAB = os.environ.get("ISAACLAB", "/home/hapos/IsaacLab")
TRAIN_DIR = f"{LAB}/scripts/reinforcement_learning/rsl_rl"
sys.path.insert(0, TRAIN_DIR)  # train.py imports its sibling cli_args

import torch  # noqa: E402
import rsl_rl.runners.on_policy_runner as _opr  # noqa: E402

_BAD = {"steps": 0, "values": 0}


def _check_finite_sanitize(obs, rewards, dones):
    n_bad = 0
    for k in list(obs.keys()):
        v = obs[k]
        bad = ~torch.isfinite(v)
        if bad.any():
            n_bad += int(bad.sum())
            v.nan_to_num_(nan=0.0, posinf=0.0, neginf=0.0)
    bad_r = ~torch.isfinite(rewards)
    if bad_r.any():
        n_bad += int(bad_r.sum())
        rewards.nan_to_num_(nan=0.0, posinf=0.0, neginf=0.0)
    if n_bad:
        _BAD["steps"] += 1
        _BAD["values"] += n_bad
        if _BAD["steps"] <= 20 or _BAD["steps"] % 100 == 0:
            print(f"[t1_guard] non-finite obs/reward values zeroed: {n_bad} this step "
                  f"(total {_BAD['values']} over {_BAD['steps']} steps)", flush=True)


_opr.check_nan = _check_finite_sanitize

sys.argv = [f"{TRAIN_DIR}/train.py"] + sys.argv[1:]
runpy.run_path(f"{TRAIN_DIR}/train.py", run_name="__main__")
