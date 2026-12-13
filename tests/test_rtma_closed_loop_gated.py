"""Unit tests for V3.1 gated closed-loop LiDAR-yaw RMA and safety trigger v2.

  * every gate disabled + V3 params -> per-decision actions, psi_hat, residuals bit-identical to V3's CL arms;
  * de-confounded warp: identical to V3's post-correction warp when the body does not turn; correct chord sign;
    on a synthetic static world it explains a turning scan pair better than the D42 chord;
  * leak (geometric decay), evidence gate (N same-sign supra-deadband residuals), hold-off, anti-windup clip;
  * safety v2: scan-rotation estimator recovers a known ring rotation; a frozen scan while moving raises the stale
    statistic; saturation with a low residual does not count; the monitor (with firing thresholds) is read-only;
  * evade safe mode turns away from an approaching return.
"""
from __future__ import annotations

import json
import math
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

from nmc.controllers.rtma_closed_loop import (ClosedLoopHeuristicController, ClosedLoopSNNController,  # noqa: E402
                                              PostCorrectionYaw)
from nmc.controllers.rtma_closed_loop_gated import (DeconfoundedPostCorrectionYaw,  # noqa: E402
                                                    GatedClosedLoopHeuristicController, GatedClosedLoopSNNController)
from nmc.controllers.rtma_safety_v2 import MonitoredGatedCLHeur, MonitoredGatedCLSNN, SafetyMonitorV2  # noqa: E402
from nmc.controllers.snn_v2 import snn_v2_path  # noqa: E402
from nmc.encoding.lidar_events import ANG, DT, N_LIDAR  # noqa: E402

NET = 0
CKPT = snn_v2_path(NET)
S1 = ROOT / f"assets/rtma/s1_jrtma_net{NET}.pt"
AD = ROOT / f"assets/rtma/s2_res_rma_v2_net{NET}.pt"
X3P = json.loads((ROOT / "archive/X3_nav_heuristic_control/choice.json").read_text())["params"]
V3CH = json.loads((ROOT / "archive/V3_closed_loop_rma/choice.json").read_text())["params"]
OFF = {"deconf": False, "ev_n": 1, "holdoff_s": 0.0}


def _env(shift="lidar_yaw", sev=60.0):
    from p2_shifts import make_env, make_env_cfg
    return make_env(shift, make_env_cfg(shift, sev, 3.0))


def _drive(ctrl, env, seed, n=260):
    obs, _ = env.reset(seed=seed)
    ctrl.reset_episode()
    out = []
    for _ in range(n):
        a = ctrl.act(obs)
        out.append((a, ctrl.psi_hat, ctrl.psi_res, ctrl._phi_t, ctrl.cl_active))
        obs, r, term, trunc, info = env.step(a)
        ctrl.observe(r, obs, term or trunc)
        if term or trunc:
            break
    return out


@pytest.mark.parametrize("est", ["Heur", "SNN"])
def test_gates_off_bit_identical_to_v3(est):
    for shift, sev, seed in (("lidar_yaw", 60.0, 6610001), ("steer_bias", 0.7, 6610002), ("none", 0.0, 6610003)):
        outs = []
        for gated in (False, True):
            env = _env(shift, sev)
            if est == "Heur":
                p = dict(V3CH["CL-Heur"], **(OFF if gated else {}))
                cls = GatedClosedLoopHeuristicController if gated else ClosedLoopHeuristicController
                ctrl = cls(CKPT, S1, params=X3P, cl=p, closed_loop=True, seed=1, e_clip=1.8)
            else:
                p = dict(V3CH["CL-SNN"], **(OFF if gated else {}))
                cls = GatedClosedLoopSNNController if gated else ClosedLoopSNNController
                ctrl = cls(CKPT, S1, AD, cl=p, closed_loop=True, seed=1, e_clip=1.8)
            outs.append(_drive(ctrl, env, seed))
            env.close()
        assert outs[0] == outs[1], f"{est} {shift}: gated(gates off) differs from V3"
        assert any(abs(x[1]) > 0 for x in outs[0]) or shift == "none"


def _world_scan(pos, yaw, pts, r=0.4, max_range=8.0):
    """Normalised ranges of 32 rays from pos/yaw to a set of discs (radius r)."""
    out = np.ones(N_LIDAR)
    for i, a in enumerate(ANG):
        d = np.array([math.cos(yaw + a), math.sin(yaw + a)])
        best = max_range
        for p in pts:
            m = p - pos
            t = m @ d
            q = m @ m - t * t
            if t > 0 and q < r * r:
                best = min(best, t - math.sqrt(r * r - q))
        out[i] = best / max_range
    return out


def _obs(scan, v, w):
    o = np.zeros(37, dtype=np.float32)
    o[:N_LIDAR] = scan
    o[35], o[36] = v, w
    return o


def test_deconf_equals_v3_without_turning_and_chord_sign():
    rng = np.random.default_rng(3)
    pts = [rng.uniform(-4, 4, 2) for _ in range(25)]
    pts = [p for p in pts if np.linalg.norm(p) > 1.0]
    # straight motion: identical arithmetic
    a, b = PostCorrectionYaw(), DeconfoundedPostCorrectionYaw()
    pos, yaw = np.zeros(2), 0.0
    for k in range(40):
        o = _obs(_world_scan(pos, yaw, pts), 0.48, 0.0)
        ea, eb = a.step(o, 0.0).copy(), b.step(o, 0.0).copy()
        assert np.array_equal(ea, eb)
        pos = pos + 0.48 * DT * np.array([1.0, 0.0])
    # turning left (w > 0): the corrected chord predicts the true scan better at psi = 0
    w, v = 0.9, 0.48
    pos, yaw = np.zeros(2), 0.0
    e_v3, e_dc = [], []
    prev = _world_scan(pos, yaw, pts)
    for k in range(40):
        # exact arc
        R_ = v / w
        cx, cy = pos[0] - R_ * math.sin(yaw), pos[1] + R_ * math.cos(yaw)
        yaw2 = yaw + w * DT
        pos2 = np.array([cx + R_ * math.sin(yaw2), cy - R_ * math.cos(yaw2)])
        cur = _world_scan(pos2, yaw2, pts)
        a, b = PostCorrectionYaw(), DeconfoundedPostCorrectionYaw()
        a.step(_obs(prev, v, w), 0.0), b.step(_obs(prev, v, w), 0.0)
        a.step(_obs(cur, v, w), 0.0), b.step(_obs(cur, v, w), 0.0)
        if a.last_errs is not None and b.last_errs is not None:
            e_v3.append(a.last_errs[2])
            e_dc.append(b.last_errs[2])
        prev, pos, yaw = cur, pos2, yaw2
    assert len(e_dc) > 20
    assert np.mean(e_dc) <= np.mean(e_v3) + 1e-12


def _ctrl_snn(**g):
    p = dict(V3CH["CL-SNN"], **OFF)
    p.update(g)
    return GatedClosedLoopSNNController(CKPT, S1, AD, cl=p, closed_loop=True, seed=1, e_clip=1.8)


def _feed(ctrl, residuals):
    """Drive the integrator with a scripted residual sequence (estimator bypassed)."""
    it = iter(residuals)
    ctrl._cl_residual = lambda obs: next(it)
    obs = np.zeros(37, dtype=np.float32)
    obs[:N_LIDAR] = 0.5
    ctrl.reset_episode()
    hist = []
    for _ in residuals:
        ctrl._infer_latent(obs)
        hist.append(ctrl.psi_hat)
    return np.array(hist)


def test_leak_evidence_holdoff_clip():
    c = _ctrl_snn(leak=0.1, deadband_deg=1.0, k_i=0.5, psi_max_deg=90.0)
    h = _feed(c, [10.0] + [0.0] * 5)
    assert h[0] == pytest.approx(5.0)
    assert np.allclose(h[1:], 5.0 * 0.9 ** np.arange(1, 6))
    c = _ctrl_snn(leak=0.0, deadband_deg=1.0, k_i=1.0, ev_n=3)
    h = _feed(c, [2.0, 2.0, 2.0, 2.0, -2.0, -2.0, 0.5, -2.0, -2.0, -2.0])
    assert list(h) == [0, 0, 2.0, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0, 2.0]
    assert c.ev_blocked == 6
    c = _ctrl_snn(leak=0.0, deadband_deg=1.0, k_i=1.0, holdoff_s=0.2)    # 5 decisions
    h = _feed(c, [3.0] * 8)
    assert list(h) == [0, 0, 0, 0, 0, 3.0, 6.0, 9.0]
    c = _ctrl_snn(leak=0.0, deadband_deg=1.0, k_i=1.0, psi_max_deg=10.0)
    h = _feed(c, [6.0] * 4)
    assert list(h) == [6.0, 10.0, 10.0, 10.0]


def _arc(pos, yaw, v, w):
    if abs(w) < 1e-9:
        return pos + v * DT * np.array([math.cos(yaw), math.sin(yaw)]), yaw
    R_ = v / w
    cx, cy = pos[0] - R_ * math.sin(yaw), pos[1] + R_ * math.cos(yaw)
    y2 = yaw + w * DT
    return np.array([cx + R_ * math.sin(y2), cy - R_ * math.cos(y2)]), y2


def test_stale_lag_bank():
    """Synthetic static world: a 2 s delayed (or frozen) scan stream raises st; the live stream does not."""
    rng = np.random.default_rng(5)
    pts = [p for p in (rng.uniform(-6, 6, 2) for _ in range(60)) if np.linalg.norm(p) > 1.2]
    pos, yaw = np.zeros(2), 0.0
    traj = []
    for k in range(260):
        w = (0.9, 0.0, -0.9, 0.0)[(k // 25) % 4]          # 1 s left, 1 s straight, 1 s right, 1 s straight
        v = 0.25 if w else 0.48
        traj.append((_world_scan(pos, yaw, pts), v, w))
        pos, yaw = _arc(pos, yaw, v, w)
    live, stale, frozen = SafetyMonitorV2(None), SafetyMonitorV2(None), SafetyMonitorV2(None)
    for k in range(60, 260):
        s, v, w = traj[k]
        live.update(_obs(s, v, w), 0.0, False, 0.0, False, k * 0.04)
        stale.update(_obs(traj[k - 50][0], v, w), 0.0, False, 0.0, False, k * 0.04)
        frozen.update(_obs(traj[60][0], v, w), 0.0, False, 0.0, False, k * 0.04)
    assert live.n_rot > 100 and stale.n_rot > 100
    assert stale.mx["st"] > 1.5 * live.mx["st"], (stale.mx["st"], live.mx["st"])
    assert frozen.st > 4.0, frozen.st


def test_saturation_needs_residual():
    th = {"y": 10.0, "f": 1.0, "s": 1.0, "st": 1.0}
    m = SafetyMonitorV2(th, hold=5)
    for k in range(50):
        m.update(_obs(np.ones(N_LIDAR), 0.0, 0.0), 0.5, False, 0.0, True, k * 0.04)
    assert m.sat_any and not m.satres_any and m.t_trig < 0
    m = SafetyMonitorV2(th, hold=5)
    for k in range(80):
        m.update(_obs(np.ones(N_LIDAR), 0.0, 0.0), 8.0, False, 0.0, True, k * 0.04)
    assert m.satres_any and m.t_trig >= 0 and m.trig_comp == "sat"


@pytest.mark.parametrize("est", ["Heur", "SNN"])
def test_monitor_read_only(est):
    th = {"y": 0.5, "f": 0.01, "s": 0.05, "st": 0.3}
    outs, fired = [], []
    for mon in (False, True):
        env = _env("lidar_yaw", 60.0)
        if est == "Heur":
            p = dict(V3CH["CL-Heur"], deconf=True, ev_n=3, holdoff_s=1.0, leak=0.002)
            kw = dict(params=X3P, cl=p, closed_loop=True, seed=1, e_clip=1.8)
            ctrl = MonitoredGatedCLHeur(CKPT, S1, th=th, safe=None, **kw) if mon else \
                GatedClosedLoopHeuristicController(CKPT, S1, **kw)
        else:
            p = dict(V3CH["CL-SNN"], deconf=True, ev_n=3, holdoff_s=1.0, leak=0.002)
            kw = dict(cl=p, closed_loop=True, seed=1, e_clip=1.8)
            ctrl = MonitoredGatedCLSNN(CKPT, S1, AD, th=th, safe=None, **kw) if mon else \
                GatedClosedLoopSNNController(CKPT, S1, AD, **kw)
        outs.append(_drive(ctrl, env, 6610011))
        if mon:
            fired.append(ctrl.monitor.t_trig)
        env.close()
    assert outs[0] == outs[1]
    assert fired[0] >= 0


def test_evade_turns_away():
    p = dict(V3CH["CL-SNN"], deconf=True, ev_n=3, holdoff_s=1.0, leak=0.002)
    c = MonitoredGatedCLSNN(CKPT, S1, AD, th={"y": 1, "f": 1, "s": 1, "st": 1}, safe="evade", cl=p, seed=1, e_clip=1.8)
    c.reset_episode()
    c._phi_t = 0.0
    acts = []
    for k in range(8):           # an obstacle on the LEFT front (bearing ~ +45 deg) approaching 5 cm / decision
        o = np.ones(37, dtype=np.float32)
        i = int(round((45.0 + 180.0) / 11.25))
        o[i] = (1.15 - 0.05 * k) / 8.0
        acts.append(c._evade_action(o))
    assert acts[:5] == [3] * 5 and acts[5] == 2 and c.dodge_steps >= 1
