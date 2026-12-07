"""Unit tests for L-RTMA (Locomotion Reafferent Threshold-Manifold Adaptation)."""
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

from nmc.locomotion.lrtma import (
    E_BODY_DIM,
    L_REAFF_DIM,
    LocoCNNRMA,
    LocoPrivEncoder,
    LocoReafferenceExtractor,
    LocoReSMA,
    LocoReSRMA,
    extract_batch_reafference,
    physics_compensate_action,
)


def test_loco_reafference_online_offline_parity():
    rng = np.random.default_rng(123)
    S, E = 40, 4
    obs = rng.normal(0.0, 0.3, size=(S, E, 48)).astype(np.float32)
    obs[:, :, 8] = -1.0
    first = np.zeros((S, E), dtype=bool)
    first[0, :] = True
    first[20, 1] = True
    r_off, raw_off = extract_batch_reafference(obs, first)

    ext = LocoReafferenceExtractor(E)
    for t in range(S):
        if t > 0 and np.any(first[t]):
            ext.reset(E, mask=first[t])
        r_on, raw_on = ext.step(obs[t])
        assert np.allclose(r_on, r_off[t], atol=1e-6)
        assert np.allclose(raw_on, raw_off[t], atol=1e-6)


def test_physics_comp_exact_zero_preservation():
    rng = np.random.default_rng(7)
    a_nom = rng.uniform(-0.8, 0.8, size=(5, 12))
    obs = rng.normal(0.0, 0.2, size=(5, 48))
    e0 = np.zeros((5, E_BODY_DIM), dtype=np.float32)
    a_out = physics_compensate_action(a_nom, obs, e0)
    assert np.array_equal(a_out, a_nom)


def test_loco_priv_encoder_and_adapters_zero_grad_int8():
    torch.manual_seed(0)
    pe = LocoPrivEncoder(E_BODY_DIM, 32, 8)
    assert torch.equal(pe(torch.zeros(4, E_BODY_DIM)), torch.zeros(4, 8))

    x = torch.randn(3, 25, L_REAFF_DIM) * 0.7
    x0 = torch.zeros(2, 12, L_REAFF_DIM)

    # 1. LocoReSRMA
    m1 = LocoReSRMA(in_dim=L_REAFF_DIM, hidden=48, latent_dim=8)
    with torch.no_grad():
        z0, e0, s0 = m1.forward_seq(x0)
        assert torch.equal(z0, torch.zeros_like(z0))
        assert torch.equal(e0, torch.zeros_like(e0))
        assert torch.equal(s0, torch.zeros_like(s0))
        z_seq, e_seq, _ = m1.forward_seq(x)
        st = m1.init_state(3)
        es = []
        for t in range(25):
            _, et, _, st = m1.step(x[:, t], st)
            es.append(et)
        assert torch.allclose(torch.stack(es, 1), e_seq, atol=1e-6)

    zg, eg, _ = m1.forward_seq(x)
    (zg.pow(2).mean() + eg.pow(2).mean()).backward()
    for nm in ("fc_in.weight", "fc_rec.weight", "fc_z.weight", "fc_e.weight", "raw_beta_e", "raw_beta_z"):
        p = dict(m1.named_parameters())[nm]
        assert p.grad is not None and p.grad.abs().sum().item() > 0, f"zero grad on {nm}"

    m1.quantize_int8_()
    with torch.no_grad():
        zq0, eq0, _ = m1.forward_seq(x0)
        assert torch.equal(zq0, torch.zeros_like(zq0))
        assert torch.equal(eq0, torch.zeros_like(eq0))

    # 2. LocoReSMA (decoupled 3-factor plastic synapses)
    m2 = LocoReSMA(in_dim=L_REAFF_DIM, hidden=32, latent_dim=8)
    with torch.no_grad():
        z0, e0, s0 = m2.forward_seq(x0)
        assert torch.equal(z0, torch.zeros_like(z0))
        assert torch.equal(e0, torch.zeros_like(e0))
        zp, ep, _ = m2.forward_seq(x)
        m2.mod_z2.weight.zero_()
        z_dec, e_dec, _ = m2.forward_seq(x)
        assert torch.equal(z_dec, torch.zeros_like(z_dec))
        assert torch.allclose(e_dec, ep, atol=1e-6)

    m2 = LocoReSMA(in_dim=L_REAFF_DIM, hidden=32, latent_dim=8)
    z2, e2, _ = m2.forward_seq(x)
    (z2.pow(2).mean() + e2.pow(2).mean()).backward()
    for nm in ("fc_in.weight", "mod_e1.weight", "mod_e2.weight", "mod_z1.weight", "mod_z2.weight",
               "raw_eta", "raw_lam", "coef_A", "coef_B"):
        p = dict(m2.named_parameters())[nm]
        assert p.grad is not None and p.grad.abs().sum().item() > 0, f"zero grad on {nm}"

    # 3. LocoCNNRMA
    m3 = LocoCNNRMA(in_dim=L_REAFF_DIM, latent_dim=8, win=25)
    z3, e3, _ = m3.forward_seq(x)
    (z3.pow(2).mean() + e3.pow(2).mean()).backward()
    assert m3.c1.weight.grad.abs().sum().item() > 0
