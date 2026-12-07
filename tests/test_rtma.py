"""Unit tests for RTMA (Reafferent Threshold-Manifold Adaptation)."""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import torch

from nmc.controllers.rtma import (
    CNNRMA,
    PrivEncoder,
    ReafferenceExtractor,
    ReSMA,
    ReSMAv2,
    ReSRMA,
    ReSRMAv2,
    ThresholdManifoldSNNv2,
    extract_episode_reafference,
    REAFF_DIM,
)
from nmc.controllers.snn_v2 import load_snn_v2, snn_v2_path


def test_zero_latent_bit_identical_to_frozen():
    ckpt = snn_v2_path(0)
    net_ref, _ = load_snn_v2(ckpt)
    rng = np.random.default_rng(123)
    x = torch.from_numpy(rng.normal(0.0, 0.5, size=(5, 16, 105)).astype(np.float32))
    # held-current input: identical across T ticks, just like SNN v2
    x = x[0:1].repeat(5, 1, 1)
    with torch.no_grad():
        ref_out, _ = net_ref(x)
        ref_logits = ref_out / 5.0

    z0 = torch.zeros(16, 8, dtype=torch.float32)
    for mode in ("threshold", "film", "film_in"):
        tm = ThresholdManifoldSNNv2(ckpt, latent_dim=8, mode=mode)
        tm.eval()
        with torch.no_grad():
            logits = tm.forward_logits(x, z0)
        assert torch.equal(logits, ref_logits), f"mode={mode}: max diff {(logits - ref_logits).abs().max().item()}"


def test_priv_encoder_zero_preservation():
    pe = PrivEncoder(3, 32, 8)
    z = pe(torch.zeros(4, 3))
    assert torch.equal(z, torch.zeros(4, 8))


def test_base_weights_frozen_and_manifold_grads_flow():
    ckpt = snn_v2_path(0)
    for mode in ("threshold", "film", "film_in"):
        tm = ThresholdManifoldSNNv2(ckpt, latent_dim=8, mode=mode)
        pe = PrivEncoder(3, 32, 8)
        w0_before = [fc.weight.detach().clone() for fc in tm.net.fc]

        x = torch.randn(1, 8, 105).repeat(5, 1, 1)
        e = torch.randn(8, 3)
        z = pe(e)
        logits = tm.forward_logits(x, z)
        loss = logits.pow(2).mean()
        loss.backward()

        for fc, wb in zip(tm.net.fc, w0_before):
            assert fc.weight.grad is None
            assert torch.equal(fc.weight, wb)
        assert any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in tm.u_th.parameters())
        assert pe.fc1.weight.grad.abs().sum().item() > 0


def test_stage2_adapters_grad_and_step_seq_parity():
    torch.manual_seed(0)
    x = torch.randn(3, 20, REAFF_DIM)

    # 1. ReSRMA
    m1 = ReSRMA(in_dim=REAFF_DIM, hidden=32, latent_dim=8)
    z_seq, e_seq, _ = m1.forward_seq(x)
    (z_seq.pow(2).mean() + e_seq.pow(2).mean()).backward()
    assert m1.fc_in.weight.grad.abs().sum().item() > 0
    assert m1.fc_rec.weight.grad.abs().sum().item() > 0

    # Step vs seq parity
    with torch.no_grad():
        st = m1.init_state(3)
        zs = []
        for t in range(20):
            zt, _, _, st = m1.step(x[:, t], st)
            zs.append(zt)
        assert torch.allclose(torch.stack(zs, 1), z_seq, atol=1e-6)

    # 2. ReSMA (differentiable 3-factor plasticity)
    m2 = ReSMA(in_dim=REAFF_DIM, hidden=32, latent_dim=8)
    z_seq2, e_seq2, _ = m2.forward_seq(x)
    (z_seq2.pow(2).mean() + e_seq2.pow(2).mean()).backward()
    for nm in ("raw_eta", "raw_lam", "coef_A", "coef_B", "mod_fc1.weight", "mod_fc2.weight"):
        p = dict(m2.named_parameters())[nm]
        assert p.grad is not None and p.grad.abs().sum().item() > 0, f"zero grad on {nm}"

    # Zero-preservation at x == 0 for ReSMA: mod_fc is bias-free => m == 0 => W stays 0 => z == 0
    with torch.no_grad():
        z0, _, _ = m2.forward_seq(torch.zeros(2, 10, REAFF_DIM))
        assert torch.equal(z0, torch.zeros(2, 10, 8))

    # 3. CNNRMA
    m3 = CNNRMA(in_dim=REAFF_DIM, latent_dim=8, win=25)
    z_seq3, e_seq3, _ = m3.forward_seq(x)
    (z_seq3.pow(2).mean() + e_seq3.pow(2).mean()).backward()
    assert m3.c1.weight.grad.abs().sum().item() > 0


def test_reafference_online_offline_parity():
    rng = np.random.default_rng(7)
    obs = rng.uniform(0.1, 0.9, size=(30, 37)).astype(np.float32)
    obs[:, 35] = 0.45
    obs[:, 36] = 0.2
    acts = rng.integers(0, 4, size=30)
    r_off, raw_off = extract_episode_reafference(obs, acts)
    ext = ReafferenceExtractor()
    for t in range(30):
        pa = None if t == 0 else int(acts[t - 1])
        r_on, raw_on = ext.step(obs[t], pa)
        assert np.allclose(r_on, r_off[t], atol=1e-6)
        assert np.allclose(raw_on, raw_off[t], atol=1e-6)


def test_resrma_v2_and_resma_v2_symmetry_zero_grad_int8():
    torch.manual_seed(42)
    x = torch.randn(3, 25, REAFF_DIM) * 0.8
    x0 = torch.zeros(2, 12, REAFF_DIM)

    # 1. ReSRMAv2: zero-preservation, exact odd symmetry, grad flow, step/seq parity, INT8 mode
    m1 = ReSRMAv2(in_dim=REAFF_DIM, hidden=48, latent_dim=8)
    with torch.no_grad():
        z0, e0, s0 = m1.forward_seq(x0)
        assert torch.equal(z0, torch.zeros_like(z0))
        assert torch.equal(e0, torch.zeros_like(e0))
        assert torch.equal(s0, torch.zeros_like(s0))
        zp, ep, sp = m1.forward_seq(x)
        zn, en, sn = m1.forward_seq(-x)
        assert torch.allclose(zp, -zn, atol=1e-6), f"z odd err {(zp + zn).abs().max().item()}"
        assert torch.allclose(ep, -en, atol=1e-6), f"e odd err {(ep + en).abs().max().item()}"
        assert torch.equal(sp, -sn)
        # Step vs seq parity
        st = m1.init_state(3)
        es = []
        for t in range(25):
            _, et, _, st = m1.step(x[:, t], st)
            es.append(et)
        assert torch.allclose(torch.stack(es, 1), ep, atol=1e-6)

    z_g, e_g, _ = m1.forward_seq(x)
    (z_g.pow(2).mean() + e_g.pow(2).mean()).backward()
    for nm in ("fc_in.weight", "fc_rec.weight", "fc_z.weight", "fc_e.weight", "raw_beta_e", "raw_beta_z"):
        p = dict(m1.named_parameters())[nm]
        assert p.grad is not None and p.grad.abs().sum().item() > 0, f"zero grad on {nm}"

    # INT8 quantization keeps finite, odd-symmetric outputs and exact zero at x==0
    m1.quantize_int8_()
    with torch.no_grad():
        zq0, eq0, sq0 = m1.forward_seq(x0)
        assert torch.equal(zq0, torch.zeros_like(zq0))
        assert torch.equal(eq0, torch.zeros_like(eq0))
        zqp, eqp, _ = m1.forward_seq(x)
        zqn, eqn, _ = m1.forward_seq(-x)
        assert torch.allclose(zqp, -zqn, atol=1e-4)
        assert torch.allclose(eqp, -eqn, atol=1e-4)

    # 2. ReSMAv2: zero-preservation, exact odd symmetry, decoupled W_z vs W_e, grad flow
    m2 = ReSMAv2(in_dim=REAFF_DIM, hidden=32, latent_dim=8)
    with torch.no_grad():
        z0, e0, s0 = m2.forward_seq(x0)
        assert torch.equal(z0, torch.zeros_like(z0))
        assert torch.equal(e0, torch.zeros_like(e0))
        assert torch.equal(s0, torch.zeros_like(s0))
        zp, ep, sp = m2.forward_seq(x)
        zn, en, sn = m2.forward_seq(-x)
        assert torch.allclose(zp, -zn, atol=1e-5), f"ReSMAv2 z odd err {(zp + zn).abs().max().item()}"
        assert torch.allclose(ep, -en, atol=1e-5), f"ReSMAv2 e odd err {(ep + en).abs().max().item()}"
        assert torch.equal(sp, -sn)
        # Zeroing mod_z weights must leave e_hat strictly unchanged (complete decoupling!)
        m2.mod_z2.weight.zero_()
        z_dec, e_dec, _ = m2.forward_seq(x)
        assert torch.equal(z_dec, torch.zeros_like(z_dec))
        assert torch.allclose(e_dec, ep, atol=1e-6)

    m2 = ReSMAv2(in_dim=REAFF_DIM, hidden=32, latent_dim=8)
    z2, e2, _ = m2.forward_seq(x)
    (z2.pow(2).mean() + e2.pow(2).mean()).backward()
    for nm in ("fc_in.weight", "mod_e1.weight", "mod_e2.weight", "mod_z1.weight", "mod_z2.weight",
               "raw_eta", "raw_lam", "coef_A", "coef_B"):
        p = dict(m2.named_parameters())[nm]
        assert p.grad is not None and p.grad.abs().sum().item() > 0, f"zero grad on {nm}"

