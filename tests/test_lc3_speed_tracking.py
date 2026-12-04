"""L-C3 (archive/LC3_speed_tracking): tests of the additive speed-tracking code."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

T2C = ROOT / "data" / "l9_final" / "t2c_sp_s0.pt"


@pytest.mark.skipif(not T2C.exists(), reason="walker checkpoint not present")
@pytest.mark.parametrize("g", [1.0, 1.25, 1.5])
def test_gain_checkpoint_equals_scaled_command(g, tmp_path):
    """A gain-g checkpoint fed command c acts like the original fed g*c (forward component only)."""
    from lc3_core import gain_checkpoint
    from nmc.locomotion.l9_io import load_policy
    dst = gain_checkpoint(str(T2C), g, str(tmp_path / "g.pt"))
    a, b = load_policy(str(T2C)), load_policy(dst)
    rng = np.random.default_rng(0)
    a.reset(8); b.reset(8)
    for _ in range(20):
        o = rng.normal(0, 0.3, (8, 48)); o[:, 45] = rng.choice([0.0, 0.3, 0.6], 8)
        og = o.copy(); og[:, 45] *= g
        np.testing.assert_allclose(a.act(og), b.act(o), atol=2e-4)


def test_interp_to_target():
    from lc3_core import interp_to_target
    assert interp_to_target([1.0, 1.1, 1.2], [0.40, 0.44, 0.48], 0.46) == pytest.approx(1.15)
    assert interp_to_target([0.7, 0.8, 0.9, 1.0], [0.30, 0.35, 0.40, 0.45], 0.375) == pytest.approx(0.85)
    assert interp_to_target([1.0, 1.1], [0.40, 0.44], 0.50) == 1.1          # outside -> nearest end
    assert interp_to_target([1.0, 1.1], [0.40, 0.44], 0.30) == 1.0


def test_scaled_command_restores_and_scales():
    from lc3_core import _ScaledCommand
    from nmc.platform import go2_rl_walker as m
    orig = m.Go2RLWalker.set_command

    class Dummy:
        cmd = np.zeros(3)

    d = Dummy()
    with _ScaledCommand(0.8):
        m.Go2RLWalker.set_command(d, 0.6, 0.1, 1.0)
        np.testing.assert_allclose(d.cmd, [0.48, 0.1, 1.0])
    assert m.Go2RLWalker.set_command is orig
    with _ScaledCommand(1.0):
        assert m.Go2RLWalker.set_command is orig


def test_speed_weights():
    from lc3_weight_data import speed_weights
    o = np.zeros((4, 48)); o[:, 45] = [0.6, 0.6, 0.0, 0.3]; o[:, 0] = [0.6, 0.2, -0.5, 0.0]
    w = speed_weights(o, np.array([1.0, 1.0, 1.0, 0.0]))
    np.testing.assert_allclose(w, [1.0, 5.0, 1.0, 0.0])


def test_nav_chain():
    from lc3_ppo import NAV_CMDS, NAV_P, NavChain

    class E:
        cmd = np.zeros((10, 3))

    np.testing.assert_allclose(NAV_P.sum(1), 1.0)
    e = E(); ch = NavChain(6, 0)
    seen = []
    for t in range(4000):
        ch.step(e)
        seen.append(ch.state.copy())
        assert np.all(e.cmd[6:] == 0)                      # envs outside the chain untouched
        assert any(np.allclose(e.cmd[0], c) for c in NAV_CMDS)
    s = np.array(seen)
    assert np.all(s[1::2] == s[0::2][: len(s[1::2])])     # one draw per 2 ticks
    assert 0.6 < np.mean(s == 0) < 0.85                    # forward dominates, as in the navigator data
    e2 = E(); ch2 = NavChain(6, 0)
    ch2.step(e2)
    np.testing.assert_array_equal(seen[0], ch2.state)      # deterministic for a seed


def test_outcome5_exclusive():
    from lc3_analysis import outcome5
    base = dict(reached=0, collision=0, kind="", fell=0)
    assert outcome5(dict(base, reached=1)) == "reached"
    assert outcome5(dict(base, collision=1, kind="dynamic", fell=1)) == "coll_dynamic"
    assert outcome5(dict(base, collision=1, kind="static")) == "coll_static"
    assert outcome5(dict(base, fell=1)) == "fall_only"
    assert outcome5(base) == "timeout"


def test_speed_and_hazard():
    from lc3_core import hazard_dyn_per_100s, speed
    rows = [dict(t=10.0, path_m=4.0, kind="dynamic"), dict(t=30.0, path_m=12.0, kind="")]
    assert speed(rows) == pytest.approx(0.4)
    assert hazard_dyn_per_100s(rows) == pytest.approx(2.5)
