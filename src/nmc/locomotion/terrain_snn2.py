"""T1-S spiking actor v2 ("direct SNN"): attacks the precision floor of the T = 2 PopSAN rate code
(T1 gates A/B, PLAN §7-8). Every hidden unit spikes; inputs and output follow the SNN-RL state of the art:

* direct current input (DIET-SNN, Rathi & Roy, arXiv 2008.03658): the first spiking layer receives the
  normalised analog observation as synaptic current (W x, computed once per control step, held for the T ticks);
  no population encoder, fan-in = input dimension, not 10 x input dimension;
* optional small spiking scan encoder (`scan<n>`): the 187-ray height scan drives n LIF neurons by direct
  current; their spikes (not the raw scan) are fused with the proprio current in the first hidden layer, so that
  layer's fan-in is 48 + n;
* membrane-potential readout (ILC-SAN / non-spiking interneurons, Chen et al., arXiv 2401.05444): the action is
  the membrane of 12 non-spiking leaky integrators driven by the last hidden layer's spikes (accumulate-only,
  no spike-count quantisation). `cnt` switches to a PopSAN spike-count population decoder (10 / action) instead;
* current-based LIF (PopSAN dynamics: c <- d_c c + I; v <- d_v v (1 - s) + c; s = H(v - theta)) with per-layer
  learnable leak and threshold (DIET-SNN); `alif` adds an adaptive threshold theta = th + b_a * a,
  a <- rho a + s (Bellec et al. 2020);
* `bn`: batch norm on each layer's synaptic current (tdBN-style; folds into weights / bias at inference);
* surrogate: fast-sigmoid (SuperSpike, Zenke & Ganguli 2018), slope 5 on (v - theta) / theta;
* carried state across control steps (as L9 t2c_sp); T ticks per control step; `nc` = no carry (state reset
  every control step).

State is a flat dict of tensors (mask / detach generically). `step(x, state, record)` follows the
TerrainStudent contract: (action, state, hidden_activity, encoder_activity[, counts]).
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn


class _FastSigmoidSpike(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, slope):
        ctx.save_for_backward(x)
        ctx.slope = slope
        return (x >= 0).to(x.dtype)

    @staticmethod
    def backward(ctx, g):
        (x,) = ctx.saved_tensors
        return g / (1.0 + ctx.slope * x.abs()) ** 2, None


def spike(x, slope=5.0):
    return _FastSigmoidSpike.apply(x, slope)


def _inv_sigmoid(p):
    return math.log(p / (1.0 - p))


class SpikingLayer(nn.Module):
    """Linear synapses -> current-based LIF / ALIF with learnable leak and threshold."""

    def __init__(self, n_in, n_out, alif=False, bn=False, d_c=0.5, d_v=0.75, th=0.5, gain=1.0):
        super().__init__()
        self.fc = nn.Linear(n_in, n_out)
        with torch.no_grad():
            self.fc.weight.mul_(gain)
        self.bn = nn.BatchNorm1d(n_out) if bn else None
        self.n = n_out
        self.p_dc = nn.Parameter(torch.full((n_out,), _inv_sigmoid(d_c)))
        self.p_dv = nn.Parameter(torch.full((n_out,), _inv_sigmoid(d_v)))
        self.p_th = nn.Parameter(torch.full((n_out,), math.log(math.expm1(th))))  # softplus^-1
        self.alif = alif
        if alif:
            self.rho, self.b_a = 0.9, 0.2

    def current(self, x):
        i = self.fc(x)
        if self.bn is not None:
            i = self.bn(i)
        return i

    def tick(self, i, st, key):
        d_c, d_v = torch.sigmoid(self.p_dc), torch.sigmoid(self.p_dv)
        th = nn.functional.softplus(self.p_th) + 1e-3
        c = d_c * st[key + "c"] + i
        v = d_v * st[key + "v"] * (1.0 - st[key + "s"]) + c
        if self.alif:
            thr = th + self.b_a * st[key + "a"]
        else:
            thr = th
        s = spike((v - thr) / thr)
        st[key + "c"], st[key + "v"], st[key + "s"] = c, v, s
        if self.alif:
            st[key + "a"] = self.rho * st[key + "a"] + s
        return s

    def state_keys(self, key):
        return [key + k for k in ("c", "v", "s")] + ([key + "a"] if self.alif else [])


class DirectSNN(nn.Module):
    def __init__(self, in_dim, act_dim=12, hidden=(256, 256, 256), T=2, alif=False, bn=False, readout="mem",
                 scan_enc=0, proprio_dim=48, out_pop=10, carry=True):
        super().__init__()
        self.carry = carry
        self.in_dim, self.act_dim, self.T = in_dim, act_dim, T
        self.scan_enc, self.proprio_dim = scan_enc, proprio_dim
        self.readout = readout
        self.layers = nn.ModuleList()
        if scan_enc:
            self.enc = SpikingLayer(in_dim - proprio_dim, scan_enc, alif=alif, bn=bn)
            self.fuse_p = nn.Linear(proprio_dim, hidden[0], bias=False)
            first_in = scan_enc
        else:
            self.enc = None
            first_in = in_dim
        dims = [first_in] + list(hidden)
        for a, b in zip(dims[:-1], dims[1:]):
            self.layers.append(SpikingLayer(a, b, alif=alif, bn=bn, gain=1.5))
        if readout == "mem":
            self.out = nn.Linear(hidden[-1], act_dim)
            self.p_do = nn.Parameter(torch.full((act_dim,), _inv_sigmoid(0.5)))
            self.out_pop = 0
        elif readout == "cnt":
            self.out_layer = SpikingLayer(hidden[-1], act_dim * out_pop, alif=False, bn=False, gain=1.5)
            self.dec = nn.Linear(act_dim * out_pop, act_dim)
            self.out_pop = out_pop
        else:
            raise ValueError(readout)

    # ------------------------------------------------------------------ state
    def _keys(self):
        ks = []
        if self.enc is not None:
            ks += self.enc.state_keys("e_")
        for k, L in enumerate(self.layers):
            ks += L.state_keys(f"h{k}_")
        if self.readout == "cnt":
            ks += self.out_layer.state_keys("o_")
        return ks

    def _sizes(self):
        sz = {}
        if self.enc is not None:
            for k in self.enc.state_keys("e_"):
                sz[k] = self.enc.n
        for i, L in enumerate(self.layers):
            for k in L.state_keys(f"h{i}_"):
                sz[k] = L.n
        if self.readout == "cnt":
            for k in self.out_layer.state_keys("o_"):
                sz[k] = self.out_layer.n
        else:
            sz["u"] = self.act_dim
        return sz

    def zero_state(self, B, device, dtype=torch.float32):
        return {k: torch.zeros(B, n, device=device, dtype=dtype) for k, n in self._sizes().items()}

    def layer_sizes(self):
        """Spiking populations in count order: [scan enc], hidden..., [out pop]."""
        s = ([self.enc.n] if self.enc is not None else []) + [L.n for L in self.layers]
        if self.readout == "cnt":
            s.append(self.out_layer.n)
        return s

    # ------------------------------------------------------------------ step
    def step(self, x, state=None, record=False):
        B = x.shape[0]
        st = dict(state) if (state is not None and self.carry) else self.zero_state(B, x.device, x.dtype)
        if self.enc is not None:
            i_enc = self.enc.current(x[:, self.proprio_dim:])
            i_p = self.fuse_p(x[:, :self.proprio_dim])
        else:
            i0 = self.layers[0].current(x)
        n_pop = len(self.layer_sizes())
        counts = [0.0] * n_pop
        act_sum, act_n, enc_sum = 0.0, 0, x.new_zeros(())
        out_acc = None
        for _t in range(self.T):
            ci = 0
            if self.enc is not None:
                s_e = self.enc.tick(i_enc, st, "e_")
                enc_sum = enc_sum + s_e.mean()
                if record:
                    counts[ci] += float(s_e.detach().sum())
                ci += 1
                i = self.layers[0].current(s_e) + i_p
            else:
                i = i0
            s = None
            for k, L in enumerate(self.layers):
                if k > 0:
                    i = L.current(s)
                s = L.tick(i, st, f"h{k}_")
                act_sum = act_sum + s.sum()
                act_n += s.numel()
                if record:
                    counts[ci] += float(s.detach().sum())
                ci += 1
            if self.readout == "mem":
                d_o = torch.sigmoid(self.p_do)
                st["u"] = d_o * st["u"] + self.out(s)
            else:
                so = self.out_layer.tick(self.out_layer.current(s), st, "o_")
                out_acc = so if out_acc is None else out_acc + so
                if record:
                    counts[ci] += float(so.detach().sum())
        if self.readout == "mem":
            a = st["u"]
        else:
            a = self.dec(out_acc / float(self.T))
        act = act_sum / float(act_n)
        enc = enc_sum / float(self.T)
        if record:
            return a, st, act, enc, counts
        return a, st, act, enc
