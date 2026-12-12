"""Unit tests for V3 closed-loop LiDAR-yaw RMA (src/nmc/controllers/rtma_closed_loop.py).

  * psi_hat = 0  -> post-correction contrasts bit-identical to the D42 raw-scan contrasts;
  * psi_hat = true yaw -> null residual (exact for a whole-bin rotation; approximately in the MuJoCo env at 60 deg);
  * k_i = 0 / closed_loop=False -> actions bit-identical to the open-loop parents (X3 Heuristic-Paths, D42 ReS-RMA-v2);
  * CL-SNN post-adapter == open-loop adapter output when psi_hat = 0;
  * integrator arithmetic (deadband, leak, anti-windup clip).
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

from nmc.controllers.rtma import RTMAController, ReafferenceExtractor  # noqa: E402
from nmc.controllers.rtma_closed_loop import (  # noqa: E402
    ClosedLoopHeuristicController, ClosedLoopSNNController, PostCorrectionYaw, heuristic_residual_deg)
from nmc.controllers.rtma_heuristic import HeuristicRTMAController  # noqa: E402
from nmc.controllers.snn_v2 import snn_v2_path  # noqa: E402

NET = 0
CKPT = snn_v2_path(NET)
S1 = ROOT / f"assets/rtma/s1_jrtma_net{NET}.pt"
AD = ROOT / f"assets/rtma/s2_res_rma_v2_net{NET}.pt"
X3P = json.loads((ROOT / "archive/X3_nav_heuristic_control/choice.json").read_text())["params"]
CL0 = {"k_i": 0.0, "deadband_deg": 0.5, "psi_max_deg": 180.0, "leak": 0.0}


def _env(shift="none", sev=0.0):
    from p2_shifts import make_env, make_env_cfg
    return make_env(shift, make_env_cfg(shift, sev, 3.0))


@pytest.fixture(scope="module")
def nominal_obs():
    """A nominal obs sequence driven by the open-loop heuristic controller (moves, turns, sees obstacles)."""
    env = _env()
    ctrl = HeuristicRTMAController(CKPT, S1, estimator="heuristic", use_manifold=False, params=X3P, seed=1,
                                   e_clip=1.8)
    obs, _ = env.reset(seed=6500000)
    ctrl.reset_episode()
    seq, acts = [obs.copy()], []
    for _ in range(220):
        a = ctrl.act(obs)
        obs, r, term, trunc, info = env.step(a)
        ctrl.observe(r, obs, term or trunc)
        acts.append(a)
        seq.append(obs.copy())
        if term or trunc:
            break
    env.close()
    return np.array(seq, dtype=np.float32), acts


def test_post_contrasts_bit_identical_at_zero_psi(nominal_obs):
    seq, acts = nominal_obs
    rot = seq.copy()
    rot[:, :32] = np.roll(seq[:, :32], -3, axis=1)   # a 33.75 deg mount yaw (non-zero contrasts)
    for s in (seq, rot):
        ext, post = ReafferenceExtractor(), PostCorrectionYaw()
        n_move = 0
        for t, o in enumerate(s):
            ext.step(o, None if t == 0 else acts[t - 1])
            post.step(o, 0.0)
            n_move += post.last_state == "move"
            assert post.yaw_ema.dtype == ext.yaw_ema.dtype
            assert np.array_equal(post.yaw_ema, ext.yaw_ema), t
        assert n_move > 50


def test_null_residual_whole_bin_rotation_exact(nominal_obs):
    """Mount yaw of k bins: observed[j] = nominal[j + k]. Un-rotating by the true yaw gives the nominal scans,
    so the post-correction contrasts equal the NOMINAL raw contrasts exactly (null residual), while the raw
    contrasts of the rotated scans show the yaw."""
    seq, acts = nominal_obs
    for k in (3, 4, -4):
        rot = seq.copy()
        rot[:, :32] = np.roll(seq[:, :32], -k, axis=1)
        ext_nom, ext_rot, post = ReafferenceExtractor(), ReafferenceExtractor(), PostCorrectionYaw()
        r_rot, r_post = [], []
        for t in range(len(seq)):
            pa = None if t == 0 else acts[t - 1]
            ext_nom.step(seq[t], pa)
            ext_rot.step(rot[t], pa)
            post.step(rot[t], k * 11.25)
            assert np.array_equal(post.yaw_ema, ext_nom.yaw_ema), (k, t)
            if t >= 60:
                r_rot.append(heuristic_residual_deg(ext_rot.yaw_ema, 0.08))
                r_post.append(heuristic_residual_deg(post.yaw_ema, 0.08))
        # the heuristic read-out is gated (0 when the contrast dip is shallow), so compare time-averages
        assert np.sign(k) * np.mean(r_rot) > 15.0, (k, np.mean(r_rot))
        assert np.mean(np.abs(r_post)) < 5.0, (k, np.mean(np.abs(r_post)))


def test_null_residual_in_env_60deg():
    """MuJoCo lidar_yaw +60: with psi_hat held at the true 60 deg the post-correction residual is ~0, while the
    raw-scan read-out sits at the +45 deg clip."""
    env = _env("lidar_yaw", 60.0)
    ctrl = ClosedLoopHeuristicController(CKPT, S1, params=X3P, cl=CL0, closed_loop=True, seed=3)
    obs, _ = env.reset(seed=6500100)
    ctrl.reset_episode()
    raw_r, post_r, post_ema, raw_ema = [], [], [], []
    for _ in range(500):
        if env._shifted:
            ctrl.psi_hat = 60.0
        a = ctrl.act(obs)
        if env.t > 6.0:
            raw_r.append(heuristic_residual_deg(ctrl.reaff_ext.yaw_ema, 0.08))
            post_r.append(ctrl.psi_res)
            post_ema.append(np.abs(ctrl.post.yaw_ema).max())
            raw_ema.append(np.abs(ctrl.reaff_ext.yaw_ema).max())
        obs, r, term, trunc, info = env.step(a)
        ctrl.observe(r, obs, term or trunc)
        if term or trunc:
            break
    env.close()
    assert len(raw_r) > 40
    assert np.mean(np.abs(post_r)) < 8.0, np.mean(np.abs(post_r))
    assert np.mean(raw_r) > 30.0, np.mean(raw_r)
    assert np.mean(post_ema) < 0.5 * np.mean(raw_ema)


def _drive(ctrl_a, ctrl_b, shift, sev, seed, n=260, hook=None):
    env_a, env_b = _env(shift, sev), _env(shift, sev)
    oa, _ = env_a.reset(seed=seed)
    ob, _ = env_b.reset(seed=seed)
    ctrl_a.reset_episode()
    ctrl_b.reset_episode()
    for _ in range(n):
        aa, ab = ctrl_a.act(oa), ctrl_b.act(ob)
        assert aa == ab
        assert torch.equal(ctrl_a._last["out_sum"], ctrl_b._last["out_sum"])
        assert np.array_equal(ctrl_a.last_e_hat, ctrl_b.last_e_hat)
        if hook is not None:
            hook(ctrl_a, ctrl_b)
        oa, ra, ta, tra, _ = env_a.step(aa)
        ob, rb, tb, trb, _ = env_b.step(ab)
        assert np.array_equal(oa, ob)
        ctrl_a.observe(ra, oa, ta or tra)
        ctrl_b.observe(rb, ob, tb or trb)
        if ta or tra:
            break
    env_a.close()
    env_b.close()


def test_cl_heur_open_mode_bit_identical_to_heuristic_paths():
    ref = HeuristicRTMAController(CKPT, S1, estimator="heuristic", use_manifold=False, params=X3P, seed=5, e_clip=1.8)
    cl = ClosedLoopHeuristicController(CKPT, S1, params=X3P, cl=CL0, closed_loop=False, seed=5)
    _drive(cl, ref, "lidar_yaw", 30.0, 6300000)


def test_cl_snn_open_mode_bit_identical_to_res_rma_v2():
    ref = RTMAController(CKPT, S1, AD, adapter_kind="res_rma_v2", seed=5, e_clip=1.8)
    cl = ClosedLoopSNNController(CKPT, S1, AD, cl=CL0, closed_loop=False, seed=5)

    def hook(a, b):
        # k_i = 0 -> psi_hat stays 0 -> the post adapter sees the raw features -> identical estimate
        assert a.psi_hat == 0.0
        assert np.array_equal(a.e_post, a.e_hat_ol)
        assert np.array_equal(a.post_reaff, a.reaff_ext.last_reaff)
        assert a.adapter_spikes_total == b.adapter_spikes_total
    _drive(cl, ref, "lidar_yaw", -30.0, 6300001, hook=hook)


def test_closed_mode_k0_never_corrects():
    env = _env("lidar_yaw", 45.0)
    cl = ClosedLoopHeuristicController(CKPT, S1, params=X3P, cl=CL0, closed_loop=True, seed=2)
    obs, _ = env.reset(seed=6300002)
    cl.reset_episode()
    for _ in range(200):
        a = cl.act(obs)
        assert cl.psi_hat == 0.0 and cl.applied_yaw_deg() == 0.0 and cl.last_e_hat[2] == 0.0
        assert np.array_equal(cl.post.yaw_ema, cl.reaff_ext.yaw_ema)
        obs, r, term, trunc, _ = env.step(a)
        cl.observe(r, obs, term or trunc)
        if term or trunc:
            break
    env.close()


def test_integrator_deadband_leak_clip():
    cl = ClosedLoopHeuristicController(CKPT, S1, params=X3P, seed=0,
                                       cl={"k_i": 0.5, "deadband_deg": 2.0, "psi_max_deg": 90.0, "leak": 0.1})
    seq = iter([1.0, 40.0, 40.0, 40.0, 40.0, 40.0, 40.0, -1.5])
    cl._cl_residual = lambda obs: next(seq)
    obs = np.zeros(37, dtype=np.float32)
    obs[:32] = 0.5
    cl.reset_episode()
    expect, psi = [], 0.0
    for r in [1.0, 40.0, 40.0, 40.0, 40.0, 40.0, 40.0, -1.5]:
        psi = (1 - 0.1) * psi + (0.5 * r if abs(r) >= 2.0 else 0.0)
        psi = float(np.clip(psi, -90, 90))
        expect.append(psi)
    got = []
    for _ in expect:
        cl.act(obs)
        got.append(cl.psi_hat)
    assert np.allclose(got, expect)
    assert max(got) <= 90.0
    # applied correction lags the update by one decision and honours the 2 deg Pathway-A deadzone
    assert cl.cl_trace[1][0] == 0.0 and cl.cl_trace[2][0] == pytest.approx(got[1])
