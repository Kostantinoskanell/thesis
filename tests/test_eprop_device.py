"""Unit tests for the D-A memristive-synapse update model (src/nmc/controllers/eprop_device.py).

Run: pytest -q tests/test_eprop_device.py
"""
import numpy as np
import pytest

from nmc.controllers.eprop_device import (DeviceArray, DeviceConfig, parse_device_name,
                                          pulse_response)


def _curve(P, nu_p, nu_d):
    """Full potentiation sweep from Gmin then full depression sweep from Gmax, 1 pulse each."""
    u, up, dn = np.array([0.0]), [0.0], []
    for _ in range(P):
        u = pulse_response(u, np.array([1]), P, nu_p, nu_d); up.append(float(u[0]))
    for _ in range(P):
        u = pulse_response(u, np.array([-1]), P, nu_p, nu_d); dn.append(float(u[0]))
    return np.array(up), np.array(dn)


def test_linear_is_uniform_and_reversible():
    P = 15
    up, dn = _curve(P, 0.0, 0.0)
    assert np.allclose(np.diff(up), 1.0 / P)
    assert np.allclose(up[-1], 1.0) and np.allclose(dn[-1], 0.0)
    u = np.array([0.4])
    u2 = pulse_response(pulse_response(u, np.array([3]), P, 0, 0), np.array([-3]), P, 0, 0)
    assert np.allclose(u2, u)


@pytest.mark.parametrize("nu", [1.0, 2.0, 3.0, 5.0])
def test_nonlinear_saturating_steps(nu):
    P = 15
    up, dn = _curve(P, nu, nu)
    dp, dd = np.diff(up), -np.diff(np.r_[1.0, dn])
    assert np.all(dp > 0) and np.all(np.diff(dp) < 0), "LTP steps must shrink towards Gmax"
    assert np.all(dd > 0) and np.all(np.diff(dd) < 0), "LTD steps must shrink towards Gmin"
    # P pulses still span the full range (NeuroSim definition of the level count)
    assert np.isclose(up[-1], 1.0) and np.isclose(dn[-1], 0.0, atol=1e-12)
    # first/last step ratio = e^{nu (P-1)/P}
    assert np.isclose(dp[0] / dp[-1], np.exp(nu * (P - 1) / P))


def test_asymmetry_state_dependent():
    """For nu>0 one up-pulse and one down-pulse from the same state differ in size:
    near Gmin potentiation is larger, near Gmax depression is larger."""
    P, nu = 15, 2.0
    for u0, bigger in [(0.2, "P"), (0.8, "D")]:
        u = np.array([u0])
        dup = pulse_response(u, np.array([1]), P, nu, nu)[0] - u0
        ddn = u0 - pulse_response(u, np.array([-1]), P, nu, nu)[0]
        assert (dup > ddn) == (bigger == "P")


def test_distinct_P_D_nonlinearity():
    P = 31
    up_a, dn_a = _curve(P, 1.0, 4.0)
    up_b, _ = _curve(P, 1.0, 1.0)
    assert np.allclose(up_a, up_b)                       # nu_D does not affect LTP
    d = -np.diff(np.r_[1.0, dn_a])
    assert d[0] / d[-1] > np.exp(3.5)                    # strongly nonlinear LTD


def test_multi_pulse_equals_repeated_single():
    P, nu = 31, 2.5
    u = np.array([0.33])
    one = u.copy()
    for _ in range(5):
        one = pulse_response(one, np.array([1]), P, nu, nu)
    assert np.allclose(pulse_response(u, np.array([5]), P, nu, nu), one)


def _array(cfg, W0=None, seed=0):
    W0 = np.linspace(-1, 1, 41)[None, :].repeat(50, 0) if W0 is None else W0
    r = [np.random.default_rng([seed, k]) for k in range(4)]
    return DeviceArray(W0, cfg, *r), W0


def test_programming_quantisation_bound():
    for N in (8, 16, 64):
        arr, W0 = _array(DeviceConfig(levels=N))
        step = 2 * arr.Wr / (N - 1)
        assert np.abs(arr.read() - W0).max() <= step / 2 + 1e-12
        assert len(np.unique(np.round(arr.read(), 12))) <= N


def test_continuous_ideal_is_exact():
    arr, W0 = _array(DeviceConfig(levels=None, range_scale=2.0))
    assert np.allclose(arr.read(), W0, atol=1e-15)
    dW = np.random.default_rng(1).normal(0, 0.01, W0.shape)
    arr.update(dW)
    assert np.allclose(arr.read(), W0 + dW, atol=1e-14)


def test_stochastic_rounding_unbiased_linear():
    cfg = DeviceConfig(levels=16, range_scale=1.0)
    arr, _ = _array(cfg, W0=np.zeros((200, 200)) + 1e-9)   # tiny offset -> Wr>0
    arr.Wr = 1.0
    arr.g[...] = 0.5
    g0 = arr.g.copy()
    dW = 0.03                                              # 0.225 of one level (2/15)
    arr.update(np.full(arr.shape, dW))
    realised = (arr.read() - arr.Wr * (2 * g0 - 1)).mean()
    assert abs(realised - dW) < 0.003
    assert arr.n_events > 0 and arr.n_events < arr.g.size


def test_c2c_noise_scales_sqrt_pulses():
    cfg = DeviceConfig(levels=1001, c2c=0.02, range_scale=1.0)
    arr, _ = _array(cfg, W0=np.zeros((300, 300)) + 1e-9)
    arr.Wr = 1.0
    for n in (1, 4):
        arr.g[...] = 0.5
        arr.update(np.full(arr.shape, n * 2 * arr.Wr / 1000))
        dg = arr.g - (0.5 + n / 1000)
        assert np.isclose(dg.std(), 0.02 * np.sqrt(n), rtol=0.05)


def test_d2d_fixed_per_seed_and_bounds():
    cfg = DeviceConfig(levels=16, nl_p=2, nl_d=2, c2c=0.02, d2d=0.05)
    a1, _ = _array(cfg, seed=3)
    a2, _ = _array(cfg, seed=3)
    a3, _ = _array(cfg, seed=4)
    assert np.array_equal(a1.g, a2.g) and np.array_equal(a1.nu_p, a2.nu_p)
    assert not np.array_equal(a1.a, a3.a)
    for _ in range(20):
        a1.update(np.random.default_rng(0).normal(0, 0.3, a1.shape))
        assert np.all(a1.g >= a1.a - 1e-15) and np.all(a1.g <= a1.b + 1e-15)


def test_parse_names():
    mode, c = parse_device_name("e-prop dev L16 nl2 s2 d5 SNN")
    assert mode == "e-prop" and c.levels == 16 and c.nl_p == c.nl_d == 2 and c.c2c == 0.02 and c.d2d == 0.05
    mode, c = parse_device_name("Frozen dev Linf w2 SNN")
    assert mode == "Frozen" and c.levels is None and c.range_scale == 2.0 and c.prog_sigma == 0
    _, c = parse_device_name("e-prop dev L32 nl1-4 s1 r1 p0.5 SNN")
    assert (c.nl_p, c.nl_d, c.read, c.prog) == (1.0, 4.0, 0.01, 0.005)
    assert parse_device_name("Anchor dev L16 SNN")[0] == "Anchor"
    assert parse_device_name("e-prop SNN") is None
    with pytest.raises(ValueError):
        parse_device_name("e-prop dev L16 zz3 SNN")
