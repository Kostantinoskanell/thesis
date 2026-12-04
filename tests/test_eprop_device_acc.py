"""Unit tests for the D-A2 accumulate-then-write buffer (src/nmc/controllers/eprop_device.py,
archive/DA2_accumulate_write/README.md).

Run: pytest -q tests/test_eprop_device_acc.py
"""
import numpy as np
import pytest

from nmc.controllers.eprop_device import DeviceArray, DeviceConfig, parse_device_name


def _arr(cfg, shape=(50, 40), seed=0):
    W0 = np.random.default_rng(seed).uniform(-1, 1, shape)
    W0[0, 0] = 1.0                                   # Wr = 1 -> one step = 2 / (N - 1)
    mk = lambda k: np.random.default_rng([seed, k])
    return DeviceArray(W0, cfg, mk(1), mk(2), mk(3), mk(4), rng_acc=mk(5))


def test_parse_tokens():
    m, c = parse_device_name("e-prop dev L16 nl2 s2 d5 acc16 SNN")
    assert m == "e-prop" and c.acc_bits == 16 and c.acc_theta == 0.5 and c.acc_round == "stochastic"
    assert (c.levels, c.nl_p, c.c2c, c.d2d) == (16, 2.0, 0.02, 0.05)
    _, c = parse_device_name("e-prop dev L8 acc0 th1 SNN")
    assert c.acc_bits == 0 and c.acc_theta == 1.0
    _, c = parse_device_name("e-prop dev L16 acc24 rn SNN")
    assert c.acc_round == "nearest"
    # no tokens -> buffer off (the tier-1 code path)
    _, c = parse_device_name("e-prop dev L16 nl2 s2 d5 SNN")
    assert c.acc_bits is None
    for bad in ("e-prop dev L16 th1 SNN", "e-prop dev L16 rn SNN", "e-prop dev Linf acc0 SNN",
                "e-prop dev L16 acc2 SNN", "e-prop dev L16 foo SNN"):
        with pytest.raises(ValueError):
            parse_device_name(bad)


def test_float_buffer_tracks_ideal_within_half_step():
    """Linear noiseless device + float buffer, theta = 0.5: the device follows the integral of
    the requested updates to within half a step (error feedback), with no clipping."""
    cfg = DeviceConfig(levels=16, acc_bits=0)
    arr = _arr(cfg)
    step = 2 * arr.Wr / 15
    rng = np.random.default_rng(1)
    W_start = arr.read().copy()
    total = np.zeros(arr.shape)
    for _ in range(400):
        dW = rng.normal(0, 0.03 * step, arr.shape) + 0.004 * step
        total += dW
        arr.update(dW)
    # keep away from the bounds for the check
    inside = (np.abs(W_start + total) < arr.Wr - step)
    err = (arr.read() - W_start - total)[inside] / step
    assert np.abs(err).max() <= 0.5 + 1e-9
    assert np.allclose(err, -arr.acc[inside], atol=1e-9)    # residual is exactly what is held back


def test_threshold_one_truncates():
    cfg = DeviceConfig(levels=16, acc_bits=0, acc_theta=1.0)
    mk = lambda k: np.random.default_rng(k)
    arr = DeviceArray(np.array([[1.0, 0.0, 0.0]]), cfg, mk(1), mk(2), mk(3), mk(4), rng_acc=mk(5))
    arr.g[...] = 0.4                     # mid-range, away from the bounds
    step = 2 * arr.Wr / 15
    g0 = arr.g.copy()
    arr.update(np.array([[0.9, 1.0, -2.7]]) * step)
    assert np.allclose((arr.g - g0) * 15, [0, 1, -2])
    assert np.allclose(arr.acc, [[0.9, 0.0, -0.7]])


def test_fixed_point_sr_is_unbiased_below_lsb():
    """Updates of 0.3 LSB: the stochastically rounded 16-bit buffer keeps them in expectation."""
    cfg = DeviceConfig(levels=16, acc_bits=16)
    arr = _arr(cfg, shape=(200, 200))
    lsb_w = 2 ** -13 * 2 * arr.Wr / 15
    for _ in range(100):
        arr.update(np.full(arr.shape, 0.3 * lsb_w))
    mean_acc_lsb = (arr.acc / 2 ** -13).mean()
    assert abs(mean_acc_lsb - 30.0) < 0.5
    assert np.allclose(arr.acc / 2 ** -13, np.round(arr.acc / 2 ** -13))   # on the grid


def test_fixed_point_nearest_has_deadband():
    """Round-to-nearest into the buffer silently drops updates below LSB/2 (the D28 failure)."""
    cfg = DeviceConfig(levels=16, acc_bits=16, acc_round="nearest")
    arr = _arr(cfg, shape=(20, 20))
    lsb_w = 2 ** -13 * 2 * arr.Wr / 15
    for _ in range(1000):
        arr.update(np.full(arr.shape, 0.4 * lsb_w))
    assert np.all(arr.acc == 0) and arr.n_pulses == 0


def test_fixed_point_saturates():
    cfg = DeviceConfig(levels=16, acc_bits=8, acc_theta=8.0)   # threshold above range: never fires
    arr = _arr(cfg, shape=(2, 2))
    step = 2 * arr.Wr / 15
    arr.update(np.full(arr.shape, 10 * step))
    assert np.all(arr.acc <= 4 - 2 ** -5) and arr.n_acc_sat == 4


def test_buffer_off_is_untouched():
    cfg = DeviceConfig(levels=16)
    arr = _arr(cfg)
    assert arr.acc is None


def test_tie_toggling_and_strict_fix():
    """Documents the D-A2 finding: '>=' at theta = 0.5 toggles +-1 pulse every update once the
    buffer sits exactly on the tie; the strict 'gt' variant does not."""
    for strict, expect in ((False, 10), (True, 1)):
        cfg = DeviceConfig(levels=16, acc_bits=12, acc_strict=strict)
        mk = lambda k: np.random.default_rng(k)
        arr = DeviceArray(np.array([[1.0, 0.0]]), cfg, mk(1), mk(2), mk(3), mk(4), rng_acc=mk(5))
        step = 2 * arr.Wr / 15
        arr.update(np.array([[0.0, 0.5 + 2 ** -9 * strict]]) * step)     # reach the tie (or just past it)
        for _ in range(9):
            arr.update(np.zeros((1, 2)))
        assert arr.n_pulses == expect
    _, c = parse_device_name("e-prop dev L16 nl2 s2 d5 acc12 gt SNN")
    assert c.acc_strict


def test_theta_one_hysteresis_and_reversal_count():
    """theta = 1: after a write the residual is ~0, so +-small jitter cannot trigger a reverse write
    (theta = 0.5 ping-pongs). Reversals are counted per synapse."""
    res = {}
    for th in (0.5, 1.0):
        cfg = DeviceConfig(levels=16, acc_bits=0, acc_theta=th)
        mk = lambda k: np.random.default_rng(k)
        arr = DeviceArray(np.array([[1.0, 0.0]]), cfg, mk(1), mk(2), mk(3), mk(4), rng_acc=mk(5))
        arr.g[...] = 0.5
        step = 2 * arr.Wr / 15
        arr.update(np.array([[0.0, th + 0.01]]) * step)          # first write
        for k in range(40):                                      # sign-alternating jitter
            arr.update(np.array([[0.0, (0.03 if k % 2 else -0.03)]]) * step)
        res[th] = (arr.n_events, arr.n_reversals)
    assert res[1.0] == (1, 0)
    assert res[0.5][1] >= 1


def test_write_verify_carries_realised_change():
    """Nonlinear device: with wv the buffer holds (requested - realised) so the device converges
    to the requested total; without wv the nominal carry forgets the step-size error."""
    out = {}
    for wv in (False, True):
        cfg = DeviceConfig(levels=16, nl_p=3.0, nl_d=3.0, acc_bits=0, acc_theta=1.0, acc_verify=wv)
        mk = lambda k: np.random.default_rng(k)
        arr = DeviceArray(np.array([[1.0, 0.0]]), cfg, mk(1), mk(2), mk(3), mk(4), rng_acc=mk(5))
        arr.g[...] = 0.8                                         # potentiation steps are small here
        step = 2 * arr.Wr / 15
        g0 = arr.g[0, 1]
        for _ in range(30):
            arr.update(np.array([[0.0, 0.1]]) * step)            # request +3 steps in total
        out[wv] = (arr.g[0, 1] - g0) * 15
    assert abs(out[True] - 3.0) < abs(out[False] - 3.0)
    assert abs(out[True] - 3.0) < 1.0
    _, c = parse_device_name("e-prop dev L16 nl2 s2 d5 acc12 th1 wv SNN")
    assert c.acc_verify and c.acc_theta == 1.0


def test_cancel_suppression_delays_reversals():
    """cs<k>: a write reversing the previous one within k decisions is withheld (buffer kept), so
    a +-jitter that ping-pongs at theta = 1/2 writes far less often; the integral is preserved."""
    out = {}
    for k in (0, 5):
        cfg = DeviceConfig(levels=16, acc_bits=0, acc_cancel_k=k)
        mk = lambda j: np.random.default_rng(j)
        arr = DeviceArray(np.array([[1.0, 0.0]]), cfg, mk(1), mk(2), mk(3), mk(4), rng_acc=mk(5))
        arr.g[...] = 0.5
        step = 2 * arr.Wr / 15
        arr.update(np.array([[0.0, 0.51]]) * step)
        for j in range(40):
            arr.update(np.array([[0.0, (0.03 if j % 2 else -0.03)]]) * step)
        out[k] = (arr.n_events, arr.n_suppressed, float((arr.g[0, 1] - 0.5) * 15 + arr.acc[0, 1]))
    assert out[5][0] < out[0][0] and out[5][1] > 0
    assert abs(out[5][2] - out[0][2]) < 1e-9          # requested integral identical (nothing lost)


def test_dither_is_zero_mean_pairs():
    cfg = DeviceConfig(levels=16, acc_bits=0, acc_theta=1.0, dither_p=0.2)
    mk = lambda j: np.random.default_rng(j)
    W0 = np.zeros((30, 30)); W0[0, 0] = 1.0              # all other devices programmed mid-range
    arr = DeviceArray(W0, cfg, mk(1), mk(2), mk(3), mk(4), rng_acc=mk(5))
    g0 = arr.g.copy()
    for _ in range(200):
        arr.update(np.zeros((30, 30)))
    assert arr.n_dither > 0
    # linear noiseless device: after closing open pairs the state returns exactly
    open_ = arr.dith_state != 0
    mid = np.ones_like(open_); mid[0, 0] = False          # [0,0] sits at Gmax (clipping)
    assert np.allclose(((arr.g - g0) * 15)[~open_ & mid], 0, atol=1e-9)
    assert np.allclose(np.abs(((arr.g - g0) * 15)[open_ & mid]), 1.0, atol=1e-9)
    _, c = parse_device_name("e-prop dev L16 nl2 s2 d5 acc12 cs5 SNN")
    assert c.acc_cancel_k == 5
    _, c = parse_device_name("e-prop dev L16 nl2 s2 d5 acc12 th1 dith0.0035 SNN")
    assert c.dither_p == 0.0035
