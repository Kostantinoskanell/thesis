"""L-B: tests for the weak-leg adaptation wrappers, the per-env-shift DR batch and the task-failure metric."""
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

T2C = os.path.join(ROOT, "data/l9_final/t2c_sp_s0.pt")
CPG = os.path.join(ROOT, "data/l9_final/cpg_t3c_sp_s0.pt")
need_ckpt = pytest.mark.skipif(not (os.path.exists(T2C) and os.path.exists(CPG)), reason="L9 checkpoints not present")


def _run(pol, n_steps=80):
    from nmc.locomotion.mujoco_walker import Episode, Shift, run_episodes
    eps = [Episode(cmd=c, seed=23990 + i, tag=str(i)) for i, c in enumerate([(0.6, 0, 0), (0, 0, 0.8), (0, 0.4, 0)])]
    return run_episodes(pol, eps, n_steps=n_steps, shift=Shift(weak_leg="RL", weak_gain=0.6), record_traj=True)


@need_ckpt
def test_identity_settings_are_bit_identical():
    from nmc.locomotion.l9_io import load_policy
    from nmc.locomotion.lb_adapt import CPGModulator, LegModulator, RMPerturbation, RSTDPPopSAN
    _, ref = _run(load_policy(T2C))
    _, t = _run(LegModulator(load_policy(T2C), ("amp", "phase", "off")))
    assert np.array_equal(ref["act"], t["act"]) and np.array_equal(ref["qpos"], t["qpos"])
    rm = RMPerturbation(LegModulator(load_policy(T2C)), [np.random.default_rng(i) for i in range(3)], sigma=0.0, eta=0.0)
    _, t = _run(rm)
    assert np.array_equal(ref["act"], t["act"])
    _, t = _run(RSTDPPopSAN.from_net(load_policy(T2C), 3, eta=0.0))
    assert np.array_equal(ref["act"], t["act"])
    _, refc = _run(load_policy(CPG))
    _, t = _run(CPGModulator(load_policy(CPG)))
    assert np.array_equal(refc["act"], t["act"])


@need_ckpt
def test_rstdp_learns_and_carries_across_episodes():
    from nmc.locomotion.l9_io import load_policy
    from nmc.locomotion.lb_adapt import RSTDPPopSAN
    pol = RSTDPPopSAN.from_net(load_policy(T2C), 3, eta=0.5)
    _run(pol)
    d1 = float(np.abs(pol.dW[0]).mean())
    assert d1 > 0
    _run(pol)                         # reset() keeps dW (block carry), resets traces
    assert float(np.abs(pol.dW[0]).mean()) > 0
    pol.new_block()
    assert float(np.abs(pol.dW[0]).mean()) == 0.0


def test_rm_rule_climbs_a_synthetic_reward():
    """Antithetic perturbation on a stand-in modulator whose 'tracking error' is |theta - target|."""
    from nmc.locomotion.lb_adapt import RMPerturbation

    target = np.array([0.3, -0.2, 0.1, 0.0])

    class Mod:
        name, kind, n_params = "m", "x", 4

        def __init__(self):
            self.theta = np.zeros((2, 4))

        def set_theta(self, th):
            self.theta = th

        def reset(self, n, mask=None):
            pass

        def on_dead(self, dead):
            pass

        def act(self, obs):
            return np.zeros((2, 12))

    mod = Mod()
    rm = RMPerturbation(mod, [np.random.default_rng(0), np.random.default_rng(1)], sigma=0.05, eta=0.3, win=5, skip=0,
                        bound=1.0)
    rm.reset(2)
    obs = np.zeros((2, 48))
    for _ in range(20000):
        # reward of the previous action is visible in obs: encode the error as forward speed error
        err = np.linalg.norm(mod.theta - target, axis=1)
        obs[:, 0] = err                      # v_x error vs a zero command
        rm.act(obs)
    assert np.all(np.linalg.norm(rm.theta - target, axis=1) < 0.1), rm.theta


def test_rm_eta0_never_moves_theta():
    from nmc.locomotion.lb_adapt import RMPerturbation

    class Mod:
        name, kind, n_params = "m", "x", 3
        theta = None

        def set_theta(self, th):
            self.theta = th

        def reset(self, n, mask=None):
            pass

        def on_dead(self, dead):
            pass

        def act(self, obs):
            return np.zeros((1, 12))

    rm = RMPerturbation(Mod(), [np.random.default_rng(0)], sigma=0.1, eta=0.0, win=3, skip=0)
    rm.reset(1)
    rng = np.random.default_rng(5)
    for _ in range(300):
        rm.act(rng.normal(size=(1, 48)))
    assert np.all(rm.theta == 0.0) and rm.n_updates[0] > 0


def test_per_env_shift_batch_applies_each_env_shift():
    from lb_collect_dr import PerEnvShiftBatch
    from nmc.locomotion.mujoco_walker import Go2Batch, Shift
    sh = [None, dict(weak_leg="RL", weak_gain=0.6)]
    pb = PerEnvShiftBatch(2, sh)
    ref = [Go2Batch(1, shift=(Shift(**s) if s else None)) for s in sh]
    act = np.random.default_rng(0).uniform(-0.5, 0.5, (100, 12))
    for i in range(2):
        pb.reset_env(i, np.random.default_rng(i)); ref[i].reset_env(0, np.random.default_rng(i))
    for t in range(100):
        pb.step(np.stack([act[t], act[t]]))
        for i in range(2):
            ref[i].step(act[t][None])
    for i in range(2):
        assert np.array_equal(pb.datas[i].qpos, ref[i].datas[0].qpos)
    assert np.abs(pb.datas[0].qpos - pb.datas[1].qpos).max() > 1e-4


def test_taskfail_counts_every_episode():
    from lb_stats import ep_metric
    base = dict(tag="fwd0.6", cmd=[0.6, 0, 0], steps=1000, wz_mean=0.0, vx_body=0.5)
    assert ep_metric(dict(base, fell=True, xy_err=0.1), "taskfail") == 1.0
    assert ep_metric(dict(base, fell=True, xy_err=float("nan"), steps=50), "taskfail") == 1.0
    assert ep_metric(dict(base, fell=False, xy_err=0.36), "taskfail") == 1.0
    assert ep_metric(dict(base, fell=False, xy_err=0.2), "taskfail") == 0.0
    assert np.isnan(ep_metric(dict(base, fell=True, xy_err=0.1), "drift_surv"))
