"""Tests of the D1 integer golden model (src/nmc/fpga/fixed_point.py, archive/F1_fixed_point)."""
from pathlib import Path

import numpy as np
import pytest

from nmc.fpga import fixed_point as fx

ROOT = Path(__file__).resolve().parents[1]
CKPT = ROOT / "assets" / "snn_v2" / "snn_v2_seed0.pt"
REC = ROOT / "archive" / "F1_fixed_point" / "recorded_obs.npz"
needs_ckpt = pytest.mark.skipif(not CKPT.exists(), reason="SNN v2 checkpoint (git-ignored) missing")


# --------------------------------------------------------------------------- primitives
def test_rsr_round_half_up_and_floor_shift():
    x = np.array([5, 6, 7, -5, -6, -7, 8, -8])
    # /4 -> 1.25 1.5 1.75 -1.25 -1.5 -1.75 2 -2 ; round-half-up -> 1 2 2 -1 -1 -2 2 -2
    assert fx.rsr(x, 2).tolist() == [1, 2, 2, -1, -1, -2, 2, -2]
    assert fx.rsr(x, 0).tolist() == x.tolist()
    assert fx.rsr(np.array([3]), -2).tolist() == [12]


def test_sat_counts():
    c = [0]
    y = fx.sat(np.array([-200, -128, 127, 300]), 8, c)
    assert y.tolist() == [-128, -128, 127, 127] and c[0] == 2


def test_quantise_weights_symmetric_range():
    rng = np.random.default_rng(0)
    W = rng.normal(size=(16, 8))
    for b in (2, 4, 6, 8):
        q, s = fx.quantise_weights(W, b)
        qmax = 2 ** (b - 1) - 1
        assert q.dtype == np.int64 and np.abs(q).max() == qmax
        assert np.abs(q * s[:, None] - W).max() <= s[0] / 2 + 1e-12
        qc, sc = fx.quantise_weights(W, b, per_channel=True)
        assert (np.abs(qc).max(1) == qmax).all()


def test_hash_deterministic_uint32():
    a = fx.hash_u32(np.arange(10), 3, 7)
    b = fx.hash_u32(np.arange(10), 3, 7)
    assert (a == b).all() and a.min() >= 0 and a.max() < 2 ** 32 and len(set(a.tolist())) == 10


# --------------------------------------------------------------------------- encoder
def test_sigma_delta_int_matches_float_encoder():
    from nmc.encoding.lidar_events import LidarEventEncoder
    rng = np.random.default_rng(1)
    agree, n = 0, 0
    for _ in range(20):
        enc_f = LidarEventEncoder("sd:theta=0.01,nmax=3,leak=1.0")
        enc_i = fx.SigmaDeltaInt(k=8, nmax=3)
        lid = np.clip(0.5 + np.cumsum(rng.normal(0, 0.01, size=(50, 32)), 0), 0, 1)
        for t in range(50):
            obs = np.concatenate([lid[t], np.zeros(5)])
            enc_f.step(obs)
            ev = enc_i.step(fx.quantise_nearness(obs))
            agree += int((ev == enc_f.last_events).sum())
            n += 64
    assert agree / n > 0.995          # differences only within theta/256 of an event boundary


def test_sigma_delta_first_step_silent_and_reanchor():
    e = fx.SigmaDeltaInt(k=8, nmax=3)
    q = np.full(32, 10000)
    assert e.step(q).sum() == 0
    q2 = q.copy(); q2[0] += 256 * 2 + 10          # +2.04 theta on ray 0 -> 2 ON events
    ev = e.step(q2)
    assert ev[0] == 2 and ev.sum() == 2 and e.acc[0] == 0
    q3 = q2.copy(); q3[1] -= 256 * 5              # -5 theta -> saturates at nmax OFF
    ev = e.step(q3)
    assert ev[32 + 1] == 3 and ev.sum() == 3


# --------------------------------------------------------------------------- network
def _toy_weights(rng, scale=1.0):
    return [rng.normal(0, 0.15, (512, 105)) * scale, rng.normal(0, 0.06, (512, 512)) * scale,
            rng.normal(0, 0.06, (4, 512)) * scale]


def test_threshold_folding_scale_invariance():
    """Per-tensor quantisation folds the scale into the threshold: scaling all weights AND
    v_th / beta_a by 2 leaves every integer quantity identical (same Wq, TH0, KA)."""
    rng = np.random.default_rng(2)
    W = _toy_weights(rng)
    cfg = fx.PRESETS["int8"]
    a = fx.build_params(W, cfg)
    b = fx.build_params([w * 2 for w in W], cfg, v_th=2.0, beta_a=3.0)
    for l in range(3):
        assert (a.Wq[l] == b.Wq[l]).all()
    for l in range(2):
        assert (a.TH0[l] == b.TH0[l]).all() and (a.KA[l] == b.KA[l]).all()


def test_toy_network_matches_float_reference_at_high_precision():
    """A float64 numpy ALIF reference vs the int16 preset on random inputs."""
    rng = np.random.default_rng(3)
    W = _toy_weights(rng)
    p = fx.build_params(W, fx.PRESETS["int16"])
    m = fx.FxpSNNv2(p)
    W = [p.Wq[l] * p.scale[l][:, None] for l in range(3)]     # dequantised: isolate the datapath
    agree, errs = 0, []
    for _ in range(50):
        x = rng.uniform(0, 1, 105)
        xq = np.rint(x * 65535).astype(np.int64)
        xr = xq / 65535.0
        # float reference
        mem = [np.zeros(512), np.zeros(512)]; a = [np.zeros(512), np.zeros(512)]
        o = np.zeros(4); S = np.zeros(4); z = None
        for t in range(5):
            for l in range(2):
                I = W[0] @ xr if l == 0 else W[1] @ z
                mem[l] = 0.95 * mem[l] + I
                thr = 1.0 + 1.5 * a[l]
                z = (mem[l] > thr).astype(float)
                mem[l] -= z * thr
                a[l] = 0.98 * a[l] + z
            o = 0.95 * o + W[2] @ z
            S += o
        out = m.forward(xq)
        agree += out["action"] == int(np.argmax(S))
        errs.append(np.abs(out["logits"] - S / 5).max() / max(1.0, np.abs(S / 5).max()))
    # exact except for rare spike flips of neurons within one LSB of threshold
    assert np.median(errs) < 1e-4 and np.mean(np.array(errs) < 1e-3) >= 0.9
    assert agree >= 49


def test_events_exact_in_input_units():
    p = fx.build_params(_toy_weights(np.random.default_rng(4)), fx.PRESETS["int8"])
    assert p.ev_unit * 3 == 255
    with pytest.raises(ValueError):
        fx.build_params(_toy_weights(np.random.default_rng(4)), fx.FxpConfig(x_bits=7))
    with pytest.raises(ValueError):     # threshold does not fit a 12-bit membrane
        fx.build_params(_toy_weights(np.random.default_rng(4)), fx.FxpConfig(mem_bits=12))
    with pytest.raises(ValueError):     # int64 overflow of the leak product
        fx.build_params(_toy_weights(np.random.default_rng(4)), fx.FxpConfig(mem_bits=48, leak_bits=24))


def test_saturation_narrow_membrane_counts():
    rng = np.random.default_rng(5)
    p = fx.build_params(_toy_weights(rng, 4.0), fx.FxpConfig(mem_bits=16, out_bits=24))
    m = fx.FxpSNNv2(p)
    m.forward(np.full(105, 255))
    assert m.sat_count[0] > 0


# --------------------------------------------------------------------------- ThreshAdapt
def test_thresh_adapt_int_matches_float_rule():
    rng = np.random.default_rng(6)
    p = fx.build_params(_toy_weights(rng), fx.PRESETS["int8"])
    m = fx.FxpSNNv2(p)
    rs = [rng.uniform(0, 0.1, 512), rng.uniform(0, 0.1, 512)]
    sg = [rng.uniform(0.05, 0.3, 512), rng.uniform(0.05, 0.3, 512)]
    ta = fx.ThreshAdaptInt(m, rs, sg)
    T = 5
    sig = [np.maximum(s, 1 / T) for s in sg]
    rbar = [r.copy() for r in rs]; dth = [np.zeros(512), np.zeros(512)]
    for n in range(300):
        counts = [rng.binomial(T, 0.3 if n > 50 else 0.05, 512), rng.binomial(T, 0.02, 512)]
        ta.update(counts)
        for l in range(2):
            rbar[l] += 2 ** -3 * (counts[l] / T - rbar[l])
            z = np.clip((rbar[l] - rs[l]) / sig[l], -3, 3)
            dth[l] = np.clip((1 - 2 ** -8) * dth[l] + 2 ** -8 * z, -0.25, 0.25)
    for l in range(2):
        assert np.abs(ta.dth_real(l) - dth[l]).max() < 2e-3
        assert np.abs(ta.dth_real(l)).max() > 0.05                  # it actually moved
        # thresholds written into the network in membrane LSB
        assert np.abs(m.thresholds(l) * p.unit[l] - (1 + ta.dth_real(l))).max() < 1e-3


# --------------------------------------------------------------------------- ABCD / e-prop
def test_abcd_update_special_cases():
    post = np.array([4, -8]); pre = np.array([1, 2, 3])
    assert (fx.abcd_update(post, pre) == np.outer(post, pre)).all()
    d = fx.abcd_update(post, pre, A=0, B=2, C=0, D=0, coef_frac_bits=1)
    assert (d == np.broadcast_to(pre, (2, 3))).all()


def test_psi_lut_monotone():
    lut = fx.psi_lut(fx.EPropIntConfig())
    assert lut[0] <= 65536 and (np.diff(lut) <= 0).all() and lut[-1] < 20


@needs_ckpt
def test_eprop_rank1_factorisation_equals_float_controller():
    """The rank-1 form of the SNN v2 e-prop update equals EPropSNNv2._update (float64)."""
    import sys
    sys.path.insert(0, str(ROOT / "scripts"))
    from f1_golden_check import _CaptureEProp, rank1_float
    c = _CaptureEProp.make(0)
    rng = np.random.default_rng(7)
    for _ in range(3):
        obs = np.concatenate([rng.uniform(0.1, 1, 32), rng.normal(0, 1, 5)])
        c.act(obs)
        c._update(0.7)
        r1, _ = rank1_float(c, 0.7)
        for l in (0, 2):
            ref = c.captured[l]
            assert np.linalg.norm(r1[l] - ref) <= 1e-10 * max(np.linalg.norm(ref), 1e-30)


@needs_ckpt
def test_eprop_int_tracks_float_at_high_precision():
    import sys
    sys.path.insert(0, str(ROOT / "scripts"))
    from f1_golden_check import _CaptureEProp, rank1_float
    c = _CaptureEProp.make(0)
    m = fx.FxpSNNv2(fx.params_from_checkpoint(CKPT, fx.PRESETS["int16"]))
    eng = fx.EPropInt(m, eta=(0.005, 0.005), anchor=0.0)
    rng = np.random.default_rng(8)
    coss = []
    for _ in range(5):
        obs = np.concatenate([rng.uniform(0.1, 1, 32), rng.normal(0, 1, 5)])
        c.enc.reset(); c._pending_reset = False
        c.act(obs); c._update(1.0)
        _, Lout = rank1_float(c, 1.0)
        enc = fx.SigmaDeltaInt(m.cfg.sd_frac_bits)
        xq = m.make_input(fx.quantise_direct(obs, 16), enc.step(fx.quantise_nearness(obs, 0.01, m.cfg.sd_frac_bits)))
        out = m.forward(xq, record=True)
        eng.step(out, xq, np.rint(Lout * 65536).astype(np.int64), apply=False)
        dw = eng.dW_real()
        for l in (0, 2):
            ref = c.captured[l]
            if np.linalg.norm(ref) > 0 and np.linalg.norm(dw[l]) > 0:
                coss.append(float((dw[l] * ref).sum() / np.linalg.norm(dw[l]) / np.linalg.norm(ref)))
    assert np.median(coss) > 0.99


@needs_ckpt
def test_eprop_shadow_vs_nearest_rounding():
    """At P1's eta and a realistic TD error the per-decision INPUT-layer update is far below
    one int8 LSB: nearest rounding drops all of it, a 24-guard-bit shadow register keeps it."""
    m = fx.FxpSNNv2(fx.params_from_checkpoint(CKPT, fx.PRESETS["int8"]))
    eng = fx.EPropInt(m, eta=(0.005, 0.005), anchor=0.0, cfg=fx.EPropIntConfig(guard_bits=24))
    W0 = m.p.Wq[0].copy()
    xq = np.full(105, 100)
    out = m.forward(xq, record=True)
    delta = 0.05
    Lout = np.rint(delta * np.array([0.7, -0.1, -0.3, -0.3]) * 65536).astype(np.int64)
    eng.step(out, xq, Lout, apply=True)
    G = eng.c.guard_bits
    assert np.abs(eng.last["dW0_sh"]).max() > 0                       # kept in the shadow
    assert np.abs(fx.rsr(eng.last["dW0_sh"], G)).max() == 0             # all sub-LSB
    assert (m.p.Wq[0] == W0).all()                                      # forward weights unchanged


# --------------------------------------------------------------------------- real network
@needs_ckpt
@pytest.mark.skipif(not REC.exists(), reason="recorded observations not generated")
def test_int16_agrees_with_float_on_recorded_observations():
    d = np.load(REC)
    ctrl = fx.FxpSNNv2Controller(CKPT, "int16")
    sel = np.flatnonzero(d["net"] == 0)
    eps = d["ep_id"][sel]
    agree, n = 0, 0
    for e in np.unique(eps)[:2]:
        ctrl._pending_reset = True
        for i in sel[eps == e]:
            agree += ctrl.act(d["obs"][i]) == d["action"][i]
            n += 1
    assert agree / n > 0.99


@needs_ckpt
@pytest.mark.skipif(not (ROOT / "fpga" / "hls" / "tv" / "expected.bin").exists(), reason="test vectors not exported")
def test_golden_model_reproduces_exported_vectors():
    import sys
    sys.path.insert(0, str(ROOT / "scripts"))
    import f1_export_vectors as ev
    assert ev.verify(ROOT / "fpga" / "hls" / "tv") == 0


# --------------------------------------------------------------------------- plasticity state width
def _ta_run(cfg, eta_sh, steps=400, seed=9):
    import dataclasses
    rng = np.random.default_rng(seed)
    p = fx.build_params(_toy_weights(rng), fx.PRESETS["int8"])
    m = fx.FxpSNNv2(p)
    rs = [np.full(512, 0.04), np.full(512, 0.04)]
    sg = [np.full(512, 0.1), np.full(512, 0.1)]
    ta = fx.ThreshAdaptInt(m, rs, sg, dataclasses.replace(cfg, eta_shift=eta_sh))
    T = 5
    rbar = [r.copy() for r in rs]; dth = [np.zeros(512), np.zeros(512)]
    crng = np.random.default_rng(seed + 1)
    for n in range(steps):
        # mild shift: rate 0.04 -> 0.06 (0.1 sigma*-floor units -> |z| ~ 0.5 or less)
        counts = [crng.binomial(T, 0.06, 512), crng.binomial(T, 0.04, 512)]
        ta.update(counts)
        for l in range(2):
            rbar[l] += 2 ** -3 * (counts[l] / T - rbar[l])
            z = np.clip((rbar[l] - rs[l]) / np.maximum(sg[l], 1 / T), -3, 3)
            dth[l] = np.clip((1 - 2 ** -8) * dth[l] + 2 ** -eta_sh * z, -0.25, 0.25)
    return ta.dth_real(0), dth[0]


def test_thresh_adapt_8bit_state_underflows_16bit_tracks_sr_restores():
    for eta_sh in (8, 10):
        i16, f = _ta_run(fx.ThreshAdaptConfig(dth_frac_bits=16), eta_sh)
        i8, _ = _ta_run(fx.TA_STATE8, eta_sh)
        sr, _ = _ta_run(fx.TA_STATE8_SR, eta_sh)
        sr11, _ = _ta_run(fx.TA_DTH8_SR, eta_sh)
        assert abs(i16.mean() - f.mean()) < 0.05 * abs(f.mean()) + 1e-4       # 16 bit tracks
        assert abs(i8.mean() - f.mean()) > 0.5 * abs(f.mean())                # 8 bit RTN: sub-LSB steps lost
        if eta_sh == 10:
            assert (i8 == 0).all()                                            # ... completely
        assert abs(sr.mean() - f.mean()) < 0.35 * abs(f.mean())               # SR restores the drift (r* bias left)
        assert abs(sr11.mean() - f.mean()) < 0.06 * abs(f.mean())             # SR + 8 rate fraction bits tracks


def test_stochastic_rounding_unbiased_for_sub_lsb_updates():
    x = np.full(20000, 37)                     # 37 / 2^8 = 0.1445 LSB
    r = fx.hash_u32(np.arange(20000), 1, 2)
    y = fx.sr_shift(x, 8, r)
    assert abs(y.mean() - 37 / 256) < 0.01 and fx.rsr(x, 8).max() == 0
