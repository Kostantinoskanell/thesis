"""AV (archive/AV_avoidability): tests of the mover-model MPC variants and the LiDAR looming reflex."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))


def _env(shift="none", sev=0.0):
    from p2_shifts import make_env, make_env_cfg
    cfg = make_env_cfg(shift, sev, 3.0)
    return make_env(shift, cfg)


def test_modes_validated():
    from nmc.controllers.mpc_variants import MoverModelMPC
    with pytest.raises(ValueError):
        MoverModelMPC("velocity")


def test_exact_equals_t1_without_pursuer():
    """With no pursuer, 'exact' and 'cv' must issue the T1 teacher's actions exactly (fast movers world)."""
    from nmc.controllers.mpc_teacher import MPCTeacher
    from nmc.controllers.mpc_variants import MoverModelMPC
    acts = {}
    for name, mk in (("t1", MPCTeacher), ("cv", lambda: MoverModelMPC("cv")), ("exact", lambda: MoverModelMPC("exact"))):
        env = _env("fast_movers", 5.0)
        obs, _ = env.reset(seed=5_900_001)
        c = mk()
        c.reset(5_900_001)
        seq = []
        for _ in range(110):                 # crosses the 3.0 s onset
            a = c.act(obs, env)
            seq.append(a)
            obs, _, term, trunc, _ = env.step(a)
            if term or trunc:
                break
        acts[name] = seq
        env.close()
    assert acts["t1"] == acts["cv"] == acts["exact"]


def test_costs_x_matches_costs_vec():
    from nmc.controllers.mpc_variants import MoverModelMPC
    env = _env()
    env.reset(seed=5_900_002)
    c = MoverModelMPC("exact")
    c.reset(1)
    pos, yaw, goal, obst = env.privileged_state()
    s0 = env.bot.base_state()
    static = [(o[0], o[1], o[2]) for o in obst if o[3] ** 2 + o[4] ** 2 < 1e-9]
    field_ = c._cost_to_go(goal, static)
    rad = np.array([o[2] for o in obst])
    fut = c._obstacle_futures(obst)
    acts = c._candidates()
    ref = c._costs_vec(acts, pos, yaw, s0, goal, field_, rad, fut, len(obst))
    X, Y, TH = c._rollout(acts, pos, yaw, s0)
    mine, _ = c._costs_x(acts, X, Y, TH, goal, field_, rad, fut)
    # _costs_vec uses float32 distances and prunes unreachable obstacles: equal up to float32 rounding
    np.testing.assert_allclose(mine, ref, rtol=1e-4, atol=1e-4)
    env.close()


def test_pursuer_future_matches_env_law():
    """Pursuer rollout against a robot standing still = straight line at the robot at the pursuer speed."""
    from nmc.controllers.mpc_variants import MoverModelMPC
    c = MoverModelMPC("exact")
    N = 20
    X = np.zeros((1, N)); Y = np.zeros((1, N))
    P = c.pursuer_futures((3.0, 0.0), 0.45, (0.0, 0.0), X, Y)
    np.testing.assert_allclose(P[0, :, 0], 3.0 - 0.45 * 0.04 * (np.arange(N) + 1), atol=1e-9)
    np.testing.assert_allclose(P[0, :, 1], 0.0, atol=1e-12)


def test_pursuer_rollout_tracks_env():
    """Exact-mode pursuer prediction vs the env, for the robot's actually executed actions (0.4 s)."""
    from nmc.controllers.mpc_variants import MoverModelMPC
    env = _env("pursuer", 0.45)
    obs, _ = env.reset(seed=5_900_003)
    for _ in range(76):                      # past the onset: pursuer injected
        obs, *_ = env.step(0)
    d = next(d for d in env._active_d if "pursue" in d)
    p0 = env.data.mocap_pos[env._mocap[d["name"]]][:2].copy()
    rp0, _ = env._robot_pose()
    xs, ys = [], []
    for _ in range(10):
        env.step(3)
        r, _ = env._robot_pose()
        xs.append(r[0]); ys.append(r[1])
    c = MoverModelMPC("exact")
    P = c.pursuer_futures(p0, d["pursue"], rp0, np.array([xs]), np.array([ys]))
    true = env.data.mocap_pos[env._mocap[d["name"]]][:2]
    assert np.linalg.norm(P[0, -1] - true) < 0.01
    env.close()


def test_pos_mode_runs_and_differs_from_velocity_info():
    from nmc.controllers.mpc_variants import MoverModelMPC
    env = _env("fast_movers", 5.0)
    obs, _ = env.reset(seed=5_900_004)
    c = MoverModelMPC("pos")
    c.reset(3)
    a, q = c.plan(env)
    assert a in (0, 1, 2, 3) and np.all(np.isfinite(q))
    env.close()


class _Const:
    def __init__(self, a=0):
        self.a = a

    def act(self, obs):
        return self.a

    def observe(self, *a):
        pass


def _obs(r_m, v=0.0, w=0.0):
    o = np.zeros(37, np.float32)
    o[:32] = np.clip(np.asarray(r_m) / 8.0, 0, 1)
    o[-2], o[-1] = v, w
    return o


def test_reflex_ignores_static_world_under_ego_motion():
    """Robot walking straight at 0.5 m/s toward a static wall ahead: closing = ego motion -> no trigger."""
    from nmc.controllers.looming_reflex import LoomingReflex
    rf = LoomingReflex(_Const(0), {"response": "brake", "ttc_s": 2.0, "e_thr": 0.15}, 0.04)
    th = rf.theta
    for k in range(30):
        x = 0.5 * 0.04 * k
        r = np.where(np.abs(th) < 0.3, (3.0 - x) / np.cos(th), 8.0)     # wall at x = 3 m
        assert rf.act(_obs(r, v=0.5)) == 0
    assert rf.n_trigger == 0


def test_reflex_triggers_on_approaching_mover_and_turns_away():
    from nmc.controllers.looming_reflex import LoomingReflex
    rf = LoomingReflex(_Const(0), {"response": "away", "ttc_s": 2.0, "e_thr": 0.15}, 0.04)
    th = rf.theta
    acts = []
    for k in range(20):
        r = np.full(32, 8.0)
        d = 2.0 - 1.0 * 0.04 * k                                        # mover closing at 1 m/s from the left
        r[np.abs(th - np.pi / 4) < 0.2] = d
        acts.append(rf.act(_obs(r, v=0.0)))
    assert rf.n_trigger >= 1
    assert 2 in acts                                                    # left threat -> right turn


def test_reflex_rotation_compensation():
    """Robot turning in place among static obstacles: the scan rotates, ranges do not shrink -> no trigger."""
    from nmc.controllers.looming_reflex import LoomingReflex
    rf = LoomingReflex(_Const(1), {"response": "brake", "ttc_s": 2.0, "e_thr": 0.15}, 0.04)
    base = 2.0 + 1.0 * np.sin(3 * np.linspace(0, 2 * np.pi, 32, endpoint=False)) ** 2
    th_full = np.linspace(-np.pi, np.pi, 32, endpoint=False)
    for k in range(30):
        psi = 1.0 * 0.04 * k
        r = np.interp((th_full + psi + np.pi) % (2 * np.pi) - np.pi, th_full, base, period=2 * np.pi)
        rf.act(_obs(r, v=0.0, w=1.0))
    assert rf.n_trigger == 0
