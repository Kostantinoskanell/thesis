"""M12g: ConsistentMPCTeacher == MPCTeacher when it drives (commit of its own label); differs only through state."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))


def _env(seed):
    from p2_shifts import make_env, make_env_cfg
    env = make_env("crowd", make_env_cfg("crowd", 9, 3.0))
    env.reset(seed=seed)
    return env


def test_identity_when_teacher_drives():
    from nmc.controllers.mpc_teacher import MPCTeacher
    from nmc.controllers.mpc_teacher_consistent import ConsistentMPCTeacher
    env = _env(11)
    a, b = MPCTeacher(), ConsistentMPCTeacher()
    a.reset(11); b.reset(11)
    for _ in range(60):
        x, qa = a.plan(env)
        y, qb = b.plan(env)
        b.commit(y)
        assert x == y and np.array_equal(qa, qb)
        _, _, te, tr, _ = env.step(x)
        if te or tr:
            break
    env.close()


def test_commit_sets_state_from_executed_action():
    from nmc.controllers.mpc_teacher_consistent import ConsistentMPCTeacher
    env = _env(12)
    b = ConsistentMPCTeacher(); b.reset(12)
    a, _ = b.plan(env)
    other = (a + 1) % 4
    b.commit(other)
    assert b.prev_action == other
    assert b.prev_plan[0] == other
    env.close()
