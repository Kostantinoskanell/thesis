"""Tests of the F2 plasticity-engine golden model (src/nmc/fpga/plasticity_engine.py) and of the
HLS C-simulation against it (archive/F2_plasticity_engine)."""
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from nmc.fpga import fixed_point as fx
from nmc.fpga import plasticity_engine as pe

ROOT = Path(__file__).resolve().parents[1]
CKPT = ROOT / "assets" / "snn_v2" / "snn_v2_seed0.pt"
TV = ROOT / "fpga" / "hls" / "tv_f2"
needs_ckpt = pytest.mark.skipif(not CKPT.exists(), reason="SNN v2 checkpoint (git-ignored) missing")


def _toy_model(seed=0):
    rng = np.random.default_rng(seed)
    W = [rng.normal(0, 0.15, (512, 105)), rng.normal(0, 0.06, (512, 512)), rng.normal(0, 0.06, (4, 512))]
    return fx.FxpSNNv2(fx.build_params(W, fx.PRESETS["int8"])), rng


# --------------------------------------------------------------------------- RNG
def _xs_scalar(x):
    x ^= (x << 13) & 0xFFFFFFFF
    x ^= x >> 17
    x ^= (x << 5) & 0xFFFFFFFF
    return x


def test_xorshift32_reference_and_period_start():
    # Marsaglia (2003) xorshift32 (13, 17, 5): first outputs from state 1
    seq, x = [], 1
    for _ in range(3):
        x = _xs_scalar(x)
        seq.append(x)
    assert seq == [270369, 67634689, 2647435461]
    assert int(pe.xorshift32(np.array([1], np.uint64))[0]) == 270369


def test_lane_rng_visiting_order():
    seeds = pe.lane_seeds(3)
    assert (seeds > 0).all() and len(set(seeds.tolist())) == pe.LANES
    g = pe.LaneRNG(seeds)
    rows, cols = 3, 21                                  # 21 = 16 + 5: lanes 5..15 idle in chunk 2
    d = g.draw(rows, cols)
    st = [int(s) for s in seeds]
    for r in range(rows):                               # sequential reference = the HLS loop
        for c in range(cols):
            k = c % pe.LANES
            st[k] = _xs_scalar(st[k])
            assert int(d[r, c]) == st[k]
    assert [int(s) for s in g.s] == st                 # idle lanes did not advance


# --------------------------------------------------------------------------- SR write-back
def test_sr_writeback_unbiased_and_anchor_survives():
    """Sub-LSB updates and the sub-LSB anchor pull both survive the shadow-free SR write-back;
    F1's round_mode="stochastic" loses the anchor (rounded to nearest at int8 resolution)."""
    m, _ = _toy_model(1)
    eng = pe.EPropSRInt(m, eta=(0.005, 0.005), anchor=0.0)
    G = eng.c.guard_bits
    W = m.p.Wq[0].copy()
    eng._round_apply(0, np.full(W.shape, int(0.25 * 2 ** G)))   # +0.25 LSB everywhere
    inc = (m.p.Wq[0] - W)[np.abs(W) < 120]
    assert abs(inc.mean() - 0.25) < 0.01 and set(np.unique(inc)) <= {0, 1}
    # anchor: weights 10 LSB above their anchor, anchor 0.005 -> expected pull -0.05 LSB / step
    m2, _ = _toy_model(2)
    sr = pe.EPropSRInt(m2, anchor=0.005)
    W0 = m2.p.Wq[0].copy()
    m2.p.Wq[0] = np.clip(W0 + 10, -127, 127)
    sel = np.abs(W0) < 100
    sr._round_apply(0, np.zeros_like(W0))
    pull = (m2.p.Wq[0] - np.clip(W0 + 10, -127, 127))[sel].mean()
    assert abs(pull - (-0.05)) < 0.01
    m3, _ = _toy_model(2)
    old = fx.EPropInt(m3, anchor=0.005, cfg=fx.EPropIntConfig(round_mode="stochastic"))
    m3.p.Wq[0] = np.clip(W0 + 10, -127, 127)
    old._round_apply(0, np.zeros_like(W0))
    assert (m3.p.Wq[0] == np.clip(W0 + 10, -127, 127)).all()   # F1 SR: anchor deadband (never pulls)


def test_sr_zero_update_at_anchor_is_identity():
    m, _ = _toy_model(3)
    eng = pe.EPropSRInt(m, anchor=0.005)
    W = m.p.Wq[0].copy()
    eng._round_apply(0, np.zeros_like(W))
    assert (m.p.Wq[0] == W).all() and eng.n_changed[0] == 0


# --------------------------------------------------------------------------- engine
def test_engine_counts_from_recordings_and_ta_matches_f1():
    m, rng = _toy_model(4)
    rs = [rng.uniform(0, 0.1, 512), rng.uniform(0, 0.1, 512)]
    sg = [rng.uniform(0.05, 0.3, 512), rng.uniform(0.05, 0.3, 512)]
    eng = pe.PlasticEngineInt(m, rs, sg, eta=(0.0, 0.0), anchor=0.0)
    m_ref, _ = _toy_model(4)
    ta_ref = fx.ThreshAdaptInt(m_ref, rs, sg)
    for n in range(20):
        xq = rng.integers(0, 256, 105)
        out = m.forward(xq, record=True)
        out_ref = m_ref.forward(xq)
        assert (out["S"] == out_ref["S"]).all()
        w = eng.learn(out, xq, np.zeros(4, np.int64), ta=True, ep=False)
        ta_ref.update(out_ref["counts"])
        assert all((eng.ta.D[l] == ta_ref.D[l]).all() for l in range(2))
        assert w[0] == pe.chk(ta_ref.D[0]) and w[4] == w[5] == 0
    assert np.abs(eng.ta.D[0]).max() > 0


def test_lout_q16_saturates_and_sums_to_zero():
    L = pe.lout_q16(0.5, np.array([0.1, 0.4, -0.2, 0.0]), 1)
    assert L[1] > 0 and (L[[0, 2, 3]] <= 0).all() and abs(int(L.sum())) <= 2
    big = pe.lout_q16(1e9, np.zeros(4), 0)
    assert big.max() == 2 ** 31 - 1


# --------------------------------------------------------------------------- vectors / C-sim
@needs_ckpt
@pytest.mark.skipif(not (TV / "ol" / "expected.bin").exists(), reason="F2 vectors not exported (make tv_f2)")
def test_golden_model_reproduces_exported_f2_vectors():
    sys.path.insert(0, str(ROOT / "scripts"))
    import f2_export_vectors as ev
    assert ev.verify(TV, sets=["ol", "cl"], limit=60) == 0


@pytest.mark.skipif(shutil.which("g++") is None or shutil.which("make") is None, reason="no g++/make")
@pytest.mark.skipif(not (TV / "cl" / "expected.bin").exists(), reason="F2 vectors not exported (make tv_f2)")
def test_hls_csim_f2_bit_exact():
    r = subprocess.run(["make", "-s", "-C", str(ROOT / "fpga" / "hls"), "csim_f2"], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    assert "F2 C-SIM PASS" in r.stdout
