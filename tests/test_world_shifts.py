"""E4 world shifts (archive/E4_world_shifts): defaults unchanged + each shift does what it claims.

Run: .venv/bin/python -m pytest -q tests/test_world_shifts.py   (about 1-2 min; builds MuJoCo envs)
"""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from nmc.envs.go2_nav_env import Go2NavConfig  # noqa: E402

# Digests of scripted 150-step rollouts recorded with the PRE-E4 env (go2_nav_env.py sha256 9db7294a...,
# archive/E4_world_shifts/code_before/golden_before.json; scripts/e4_golden.py).
GOLDEN_BEFORE = {
    "none|123": "72aae5c99d065763b5d8f84b337608ee3aa6f6721ebb746d2127e0a09eec539d",
    "obstacles_early|123": "8f4bf6de4941c8c15c134634f619bb87ed2c3f8ce0639851869abc88a1aad8d8",
    "steer_bias|5000007": "0e357cb59d2d603c4659217bafbf24f332ac843c391e4f6e0b281b6845f5e2d7",
    "cmd_latency|123": "e5a554fbc716ccb803ac8543beec38af98c5f391d8381f2a7e48e129d3f69aa5",
    "sensor|5000007": "89f46e772b9f70d911162ff24583c8d29cc6b7e55d4abd90ec707228ff360ec5",
    "trap|123": "39cb476d9829b622f0a436098df0194f44780bce753f5af29fb90c3c6e182a29",
}
SEED = 5200901          # not an evaluation seed (E4 eval env seeds are 5,300,000-5,303,929)


def test_new_config_defaults_are_noop():
    c = Go2NavConfig()
    assert c.mover_speed_scale == 1.0 and c.pursuer_speed_m_s == 0.0 and c.crowd_extra_movers == 0
    assert c.shift_type == "obstacles"


@pytest.mark.parametrize("key", sorted(GOLDEN_BEFORE))
def test_defaults_bit_identical_to_pre_e4_env(key):
    import e4_golden as G
    name, seed = key.split("|")
    case = next(c for c in G.CASES if c[0] == name)
    assert G.digest(case[1], case[2], case[3], int(seed)) == GOLDEN_BEFORE[key]


def _roll(shift, sev, n=110, act=3):
    from p2_shifts import make_env, make_env_cfg
    env = make_env(shift, make_env_cfg(shift, sev, 3.0))
    obs, _ = env.reset(seed=SEED)
    out = {"obs": [obs], "vel": [], "n": [], "pursuer": [], "spawn_dist": None}
    for _ in range(n):
        n_before = len(env._active_d)
        obs, r, term, trunc, info = env.step(act)
        out["obs"].append(obs)
        out["vel"].append({d["name"]: np.array(d["vel"]) for d in env._active_d})
        out["n"].append(len(env._active_d))
        rp, _ = env._robot_pose()
        if len(env._active_d) > n_before:       # injected at this step: distance of the new movers
            out["spawn_dist"] = min(float(np.linalg.norm(env.data.mocap_pos[env._mocap[d["name"]]][:2] - rp))
                                    for d in env._active_d[n_before:])
        pu = [d for d in env._active_d if "pursue" in d]
        if pu:
            p = env.data.mocap_pos[env._mocap[pu[0]["name"]]][:2]
            out["pursuer"].append((p.copy(), rp.copy(), np.array(pu[0]["vel"])))
        assert not (term or trunc), "scripted braking robot must survive 110 steps on this seed"
    env.close()
    return out


@pytest.fixture(scope="module")
def none_roll():
    return _roll("none", 0.0)


def _pre_onset_identical(a, b, k=75):
    return all(np.array_equal(x, y) for x, y in zip(a["obs"][:k], b["obs"][:k]))


def test_fast_movers_scales_speed_at_onset(none_roll):
    r = _roll("fast_movers", 2.0)
    assert _pre_onset_identical(r, none_roll)
    pre, post = r["vel"][60], r["vel"][100]
    for name in pre:
        assert np.linalg.norm(post[name]) == pytest.approx(2.0 * np.linalg.norm(pre[name]), rel=1e-12)
    assert r["n"][-1] == 3


def test_pursuer_chases_robot(none_roll):
    r = _roll("pursuer", 0.3)
    assert _pre_onset_identical(r, none_roll)
    assert r["n"][-1] == 4 and r["spawn_dist"] >= 3.0
    d = [np.linalg.norm(rp - p) for p, rp, _ in r["pursuer"]]
    assert d[-1] < d[0]
    # robot brakes -> closing speed equals the pursuer speed; velocity points at the robot
    assert (d[1] - d[-1]) / ((len(d) - 2) * 0.04) == pytest.approx(0.3, rel=0.05)
    p, rp, v = r["pursuer"][-1]
    assert np.linalg.norm(v) == pytest.approx(0.3, rel=1e-9)


def test_crowd_adds_movers(none_roll):
    r = _roll("crowd", 6)
    assert _pre_onset_identical(r, none_roll)
    assert r["n"][60] == 3 and r["n"][-1] == 9
    assert r["spawn_dist"] >= 2.0
    sp = [np.linalg.norm(v) for v in r["vel"][-1].values()]
    assert min(sp) >= 0.15 - 1e-9 and max(sp) <= 0.4 + 1e-9


def test_world_shift_rejects_trap_layouts():
    from nmc.envs.go2_nav_env import Go2NavEnv
    env = Go2NavEnv(Go2NavConfig(shift_type="crowd", crowd_extra_movers=3, layout_id=114, shift_time_s=0.04))
    env.reset(seed=1)
    with pytest.raises(ValueError):
        env.step(3)
    env.close()
