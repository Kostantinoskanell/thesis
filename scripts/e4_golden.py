"""E4: golden digests of scripted Go2NavEnv rollouts (defaults + existing shifts).

Run once on the PRE-E4 env (archive/E4_world_shifts/code_before/go2_nav_env.py.orig) to record the
digests, and again after the E4 edit: every digest must be identical (defaults bit-identical).
tests/test_world_shifts.py embeds the recorded digests.

  OMP_NUM_THREADS=1 .venv/bin/python scripts/e4_golden.py [--out file.json]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402

# (name, shift, severity, onset) -- every case is built through the p2_shifts registry
CASES = [("none", "none", 0.0, 3.0), ("obstacles_default_cfg", None, 0.0, 30.0),
         ("obstacles_early", None, 0.0, 1.0),
         ("steer_bias", "steer_bias", 0.7, 1.0), ("cmd_latency", "cmd_latency", 25, 1.0),
         ("sensor", "sensor", 0.2, 1.0), ("trap", "trap", 114, 3.0)]
SEEDS = (123, 5_000_000 + 7)
N_STEPS = 150


def actions(n, seed):
    r = np.random.default_rng(seed)
    return r.integers(0, 4, n)


def digest(shift, sev, onset, seed):
    from nmc.envs.go2_nav_env import Go2NavConfig, Go2NavEnv
    if shift is None:   # the raw default config (shift_type 'obstacles'; default onset 30 s is never reached)
        env = Go2NavEnv(Go2NavConfig() if onset >= 30 else Go2NavConfig(shift_time_s=onset))
    else:
        from p2_shifts import make_env_cfg, make_env
        env = make_env(shift, make_env_cfg(shift, sev, onset))
    h = hashlib.sha256()
    obs, _ = env.reset(seed=seed)
    h.update(np.asarray(obs, np.float32).tobytes())
    flags = []
    for a in actions(N_STEPS, seed):
        obs, r, term, trunc, info = env.step(int(a))
        h.update(np.asarray(obs, np.float32).tobytes())
        h.update(np.float64(r).tobytes())
        h.update(env.data.qpos.tobytes())
        h.update(env.data.mocap_pos.tobytes())
        flags.append([bool(term), bool(trunc), bool(info["collision"]), str(info["collision_kind"])])
        if term or trunc:
            break
    h.update(json.dumps(flags).encode())
    env.close()
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    import mujoco
    res = {"mujoco": mujoco.__version__,
           "go2_nav_env_sha256": hashlib.sha256((ROOT / "src/nmc/envs/go2_nav_env.py").read_bytes()).hexdigest(),
           "digests": {}}
    for name, sh, sev, on in CASES:
        for s in SEEDS:
            res["digests"][f"{name}|{s}"] = digest(sh, sev, on, s)
            print(name, s, res["digests"][f"{name}|{s}"], flush=True)
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
