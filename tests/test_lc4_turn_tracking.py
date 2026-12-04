"""L-C4 (archive/LC4_turn_tracking): tests of the additive turn-tracking code."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))


def test_turn_metrics_basic():
    from lc4_core import turn_metrics
    # 3 forward ticks, then a left bout of 4 ticks, then a right bout of 2
    buf = [(0.6, 0.0, 0.5, 0.0)] * 3 + [(0.3, 1.0, 0.25, w) for w in (0.2, 0.6, 1.0, 1.0)] + \
          [(0.3, -1.0, 0.3, -0.4), (0.3, -1.0, 0.3, -0.8)]
    m = turn_metrics(buf)
    assert m["turn_ticks"] == 6 and m["fwd_ticks"] == 3
    assert m["turn_bouts"] == 2 and m["turn_bout_ticks_mean"] == pytest.approx(3.0)
    assert m["turn_wz_signed"] == pytest.approx((0.2 + 0.6 + 1.0 + 1.0 + 0.4 + 0.8) / 6)
    assert m["fwd_vx"] == pytest.approx(0.5)
    # ages: left 0,1,2,3 ; right 0,1 -> bin [0,2): 0.2,0.6,0.4,0.8 ; bin [2,5): 1.0,1.0
    assert m["turn_age_n"][:2] == [4, 2]
    assert m["turn_age_wz_sum"][0] == pytest.approx(2.0) and m["turn_age_wz_sum"][1] == pytest.approx(2.0)


def test_turn_recorder_restores():
    from lc4_core import TurnRecorder
    from nmc.platform import go2_rl_walker as m
    orig = m.Go2RLWalker.step
    with TurnRecorder():
        assert m.Go2RLWalker.step is not orig
    assert m.Go2RLWalker.step is orig


def test_yaw_weights():
    from lc4_weight_data import yaw_weights
    o = np.zeros((4, 48)); o[:, 47] = [1.0, -1.0, 0.0, 1.0]; o[:, 5] = [1.0, 0.0, 0.0, -2.0]
    w = yaw_weights(o, np.ones(4))
    np.testing.assert_allclose(w, [1.0, 5.0, 1.0, 5.0])


def test_nav_streams(tmp_path):
    from lc4_ppo import NAV_CMDS, NavStreams
    ids = np.array([0, 1, 1, 2, 0, 3, 3], np.int8)
    p = tmp_path / "s.npz"
    np.savez(p, ids=ids, starts=np.array([0, 4]), lens=np.array([4, 3]))

    class E:
        cmd = np.zeros((5, 3))

    e = E(); ns = NavStreams(3, 0, str(p))
    for _ in range(50):
        ptr = ns.ptr.copy()
        ns.step(e)
        np.testing.assert_array_equal(e.cmd[:3], NAV_CMDS[ids[ptr]])
        assert np.all(e.cmd[3:] == 0)
        assert np.all(ns.ptr < 7)


@pytest.mark.skipif(not (ROOT / "data/lc2_final/lc2_s0.pt").exists(), reason="walker missing")
def test_recorder_does_not_change_episode():
    """One short full-stack episode with and without the recorder: identical archived fields."""
    from lc4_core import run_raw4
    a = run_raw4("c_snn", 0, 96600, str(ROOT / "data/lc2_final/lc2_s{k}.pt"), 1.0, record=False)
    b = run_raw4("c_snn", 0, 96600, str(ROOT / "data/lc2_final/lc2_s{k}.pt"), 1.0, record=True)
    for k, v in a.items():
        if k != "wall_s":
            assert b[k] == v, k
    assert b["turn_ticks"] + b["fwd_ticks"] <= b["ticks"]
