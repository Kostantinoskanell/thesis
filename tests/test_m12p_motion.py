"""M12p (archive/M12p_motion_input): slow event-trace encoder, motion controller, dispatch fallback."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from nmc.encoding import lidar_events as le  # noqa: E402
from nmc.encoding import lidar_events_trace as lt  # noqa: E402

SPEC = "sdtrace:theta=0.01,nmax=3,leak=1.0,lam=0.9"


def _obs_seq(n=60, seed=0):
    rng = np.random.default_rng(seed)
    o = np.zeros((n, 37))
    base = rng.uniform(0.2, 1.0, 32)
    for k in range(n):
        o[k, :32] = np.clip(base - 0.004 * k * (np.arange(32) % 3), 0, 1)      # some rays approach
        o[k, 32:] = [1.0, 0.5, 0.1, 0.4, 0.0]
    return o


def test_canonical_and_channels():
    assert lt.canonical_trace("sdtrace:lam=0.9") == SPEC
    assert lt.n_channels_any(SPEC) == 128
    assert lt.n_channels_any("sd:theta=0.01") == 64
    with pytest.raises(ValueError):
        lt.parse_trace_spec("sdtrace:lam=1.0")
    with pytest.raises(ValueError):
        lt.parse_trace_spec("sdtrace:edge=0.1")


def test_fast_half_equals_sd_and_trace_is_leaky_sum():
    X = _obs_seq()
    sd = le.encode_episode(X, "sd:theta=0.01,nmax=3,leak=1.0")
    tr = lt.encode_episode_any(X, SPEC)
    assert tr.shape == (len(X), 128)
    np.testing.assert_array_equal(tr[:, :64], sd)                       # bit-identical fast pathway
    ref = np.zeros(64, np.float32)
    for k in range(len(X)):
        ref = (np.float32(0.9) * ref + sd[k]).astype(np.float32)
        np.testing.assert_array_equal(tr[k, 64:], ref)
    assert tr[:, 64:].max() > 0


def test_online_equals_offline_and_reset():
    X = _obs_seq(seed=1)
    off = lt.encode_episode_any(X, SPEC)
    enc = lt.TraceEventEncoder(SPEC)
    for _ in range(2):                                                    # reset restores the episode start
        enc.reset()
        on = np.stack([enc.step(x) for x in X])
        np.testing.assert_array_equal(on, off)


def test_dispatch_falls_back_and_uninstalls():
    X = _obs_seq(seed=2)
    ref = le.encode_episode(X, "ego_lgmd")
    lt.install_dispatch()
    try:
        np.testing.assert_array_equal(le.encode_episode(X, "ego_lgmd"), ref)
        assert le.canonical("sd") == lt._ORIG["canonical"]("sd")
        assert le.n_channels(SPEC) == 128
        assert isinstance(le.LidarEventEncoder(SPEC), lt.TraceEventEncoder)
        assert isinstance(le.LidarEventEncoder("sd"), lt._ORIG["LidarEventEncoder"])
    finally:
        lt.uninstall_dispatch()
    assert le.encode_episode is lt._ORIG["encode_episode"]
    with pytest.raises(ValueError):
        le.LidarEventEncoder(SPEC)


@pytest.mark.skipif(not (ROOT / "assets/m12p/init_motion_seed0.pt").exists(), reason="init checkpoint missing")
def test_zero_init_motion_controller_equals_frozen():
    from nmc.controllers.snn_v2 import SNNv2Controller, CONTROLLERS
    import nmc.controllers.snn_v2_motion as M
    assert CONTROLLERS["Motion SNNv2"] is M.MotionSNNv2Controller
    a = SNNv2Controller(ROOT / "assets/snn_v2/snn_v2_seed0.pt")
    b = M.MotionSNNv2Controller(ROOT / "assets/m12p/init_motion_seed0.pt")
    assert b.net.fc[0].weight.shape[1] == 169
    for x in _obs_seq(n=40, seed=3):
        assert a.act(x) == b.act(x)
        assert bool((a._last["out_sum"] == b._last["out_sum"]).all())
    with pytest.raises(ValueError):                                       # plain SNN v2 refuses an sdtrace ckpt
        SNNv2Controller(ROOT / "assets/m12p/init_motion_seed0.pt")


def test_collect_condition_sampler_excludes_pursuer():
    import m12p_collect as C
    rng = np.random.default_rng(0)
    kinds = [C.sample_condition(rng) for _ in range(3000)]
    assert {k["kind"] for k in kinds} == {"none", "fast_movers", "crowd"}
    fast = [k["sev"] for k in kinds if k["kind"] == "fast_movers"]
    crowd = [k["sev"] for k in kinds if k["kind"] == "crowd"]
    assert 1.0 <= min(fast) and max(fast) <= 6.0
    assert set(crowd) <= set(range(1, 12)) and min(crowd) == 1 and max(crowd) == 11
    assert C.seed_of(1200, 0) == 7_700_000 and C.seed_of(1262, 199) == 7_762_199
