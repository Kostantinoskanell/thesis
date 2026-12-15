"""T1-S int8 quantisation-aware training (QAT) for the deployed spiking actor (PLAN §8.4; debug-log
2026-12-14_t1s-tgrl-smoke-lr follow-up: post-training int8 shifts the T=2 SNN's actions ~6x more than an MLP's).

Every 2-D weight (Linear) gets a parametrisation: per-output-row symmetric fake quantisation to `bits` with a
straight-through estimator (forward = quantised, backward = identity). `bake_qat` removes the parametrisation and
leaves the quantised float weights in place, so the saved actor loads with the normal loader and *is* the int8 model
(up to the per-row float scale, which the FPGA flow folds into the threshold / readout scale as in F4/F5).
"""
from __future__ import annotations

import copy

import torch
import torch.nn as nn
from torch.nn.utils import parametrize


class FakeQuantRow(nn.Module):
    def __init__(self, bits=8):
        super().__init__()
        self.q = 2 ** (bits - 1) - 1

    def forward(self, w):
        sc = w.detach().abs().amax(1, keepdim=True).clamp(min=1e-8) / self.q
        wq = (w / sc).round().clamp(-self.q, self.q) * sc
        return w + (wq - w).detach()     # STE


def enable_qat(module: nn.Module, bits: int = 8, skip=("encoder",)):
    """Register fake-quant on every 2-D weight except in sub-modules whose name starts with one of `skip`
    (the RMA privileged encoder is training-only and never deployed)."""
    n = 0
    for name, m in module.named_modules():
        if any(name.startswith(s) for s in skip):
            continue
        w = getattr(m, "weight", None)
        if isinstance(w, nn.Parameter) and w.dim() == 2 and not parametrize.is_parametrized(m, "weight"):
            parametrize.register_parametrization(m, "weight", FakeQuantRow(bits))
            n += 1
    return n


def bake_qat(module: nn.Module) -> nn.Module:
    """Copy with the quantised weights baked in (parametrisations removed)."""
    out = copy.deepcopy(module)
    for m in out.modules():
        if parametrize.is_parametrized(m, "weight"):
            parametrize.remove_parametrizations(m, "weight", leave_parametrized=True)
    return out
