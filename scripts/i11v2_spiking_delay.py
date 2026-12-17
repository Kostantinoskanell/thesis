"""I11v2 — Event-Only Synaptic-Delay Circular Conv-ALIF Range & Hazard Forecaster.

Combines three genuinely spiking mechanisms on the exact locked data/i11/ splits:
  1. Event-Only Binary Sigma-Delta Input (6 x 32 binary {0,1} spikes; 0 on static walls -> zero input MACs).
  2. Learnable Synaptic Delays (DCLS-1D Gaussian kernel over an 8-step 1-bit shift register,
     snapped to exact integer shift-register taps at inference).
  3. Recurrent Circular Conv-ALIF (carry=True across 25 Hz episode sequences) + Motion-Gated Range
     Readout + Dedicated Spiking Hazard Alarm Head (P(y < 1.0 m)).

Controls:
  - snn_delay   : full model (learnable integer-snapped synaptic delays + recurrent Conv-ALIF)
  - snn_nodelay : ablation (delays fixed to 0)
  - cnn_delay   : non-spiking Circular Conv-GRU control (same binary event input, same loss, matched size)

Usage (GPU in WSL2 or CPU on Windows):
  PYTHONPATH=src python scripts/i11v2_spiking_delay.py selftest
  PYTHONPATH=src python scripts/i11v2_spiking_delay.py train --kind snn_delay --seed 0 --epochs 25 --device cuda
  PYTHONPATH=src python scripts/i11v2_spiking_delay.py eval --split val --device cuda
  PYTHONPATH=src python scripts/i11v2_spiking_delay.py eval --split test --boot 10000 --device cuda
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from nmc.forecast.data import CONDS, DATA  # noqa: E402
from nmc.forecast.range_forecast import HNAMES, OUT_SCALE, RMAX  # noqa: E402

ARCH = ROOT / "archive" / "I11v2_spiking_delay_forecaster"
RES_DIR = ARCH / "results"
MOD_DIR = ROOT / "data" / "i11v2" / "models"
PRED_DIR = ROOT / "data" / "i11v2" / "preds"

N_RAYS = 32
N_EVT_CH = 6
D_MAX = 8  # 8-step 1-bit binary shift register (0..0.28 s)


class _FastSigmoid(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, slope):
        ctx.save_for_backward(x)
        ctx.slope = slope
        return (x >= 0.0).to(x.dtype)

    @staticmethod
    def backward(ctx, g):
        (x,) = ctx.saved_tensors
        return g / (1.0 + ctx.slope * x.abs()) ** 2, None


def spike_fn(x: torch.Tensor, slope: float = 5.0) -> torch.Tensor:
    return _FastSigmoid.apply(x, slope)


def build_event_tensor(X_np: np.ndarray, R_np: np.ndarray) -> np.ndarray:
    """Convert ego-warped lag-1 rate X[:, 32:64] and current scan R[:, 32] into 6 binary {0, 1} event channels.

    Static walls (|dr_ego| <= 0.025 m per 40 ms step) emit IDENTICALLY 0 across all 6 channels!
      ch 0: ON_fine   (dr_ego < -0.025 m: approaching / entering obstacle)
      ch 1: ON_fast   (dr_ego < -0.100 m: fast looming / sudden entry)
      ch 2: OFF_fine  (dr_ego > +0.025 m: receding / exiting obstacle)
      ch 3: OFF_fast  (dr_ego > +0.100 m: fast disocclusion)
      ch 4: EDGE_evt  (neighbor jump > 0.35 m AND ON/OFF event within +-1 circular ray)
      ch 5: PROX_evt  (r < 2.2 m AND ON/OFF event within +-2 circular rays)
    Returns uint8 array (F, 6, 32) in {0, 1}.
    """
    # X[:, 32:64] is clip((R_t - R_warp(t-1)) / (0.04 * 4.0), -1, 1) -> multiply by 0.16 to get metres per step
    dr = X_np[:, 32:64].astype(np.float32) * 0.16
    r = R_np.astype(np.float32)

    on_f = dr < -0.025
    on_s = dr < -0.100
    off_f = dr > 0.025
    off_s = dr > 0.100
    any_evt = on_f | off_f

    # Event-gated spatial discontinuity (circular roll +-1)
    jump_l = np.abs(r - np.roll(r, 1, axis=1)) > 0.35
    jump_r = np.abs(r - np.roll(r, -1, axis=1)) > 0.35
    evt_nb1 = any_evt | np.roll(any_evt, 1, axis=1) | np.roll(any_evt, -1, axis=1)
    edge_evt = (jump_l | jump_r) & evt_nb1

    # Event-gated proximity (circular roll +-2)
    evt_nb2 = evt_nb1 | np.roll(any_evt, 2, axis=1) | np.roll(any_evt, -2, axis=1)
    prox_evt = (r < 2.2) & evt_nb2

    return np.stack([on_f, on_s, off_f, off_s, edge_evt, prox_evt], axis=1).astype(np.uint8)


def load_episodes_packed(split: str):
    """Load data/i11/feat_<split> grouped into contiguous episodes with binary event tensors."""
    d = DATA / f"feat_{split}"
    X = np.load(d / "X.npy", mmap_mode="r")
    R = np.asarray(np.load(d / "R.npy"), dtype=np.float32)
    Y = np.asarray(np.load(d / "Y.npy"), dtype=np.float32)
    V = np.asarray(np.load(d / "valid.npy"), dtype=bool)
    M = np.asarray(np.load(d / "mover.npy"), dtype=bool)
    meta = np.asarray(np.load(d / "meta.npy"), dtype=np.int64)

    E = build_event_tensor(X, R)
    # Episode boundaries where meta[:, 0] changes
    ep_ids = meta[:, 0]
    cuts = np.flatnonzero(np.diff(ep_ids) != 0) + 1
    starts = np.concatenate([[0], cuts])
    ends = np.concatenate([cuts, [len(ep_ids)]])
    return dict(E=E, R=R, Y=Y, V=V, M=M, meta=meta, starts=starts, ends=ends)


class CircularConv1d(nn.Module):
    def __init__(self, c_in: int, c_out: int, k: int = 5, dilation: int = 1, bias: bool = True):
        super().__init__()
        self.pad = (k // 2) * dilation
        self.conv = nn.Conv1d(c_in, c_out, kernel_size=k, dilation=dilation, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.pad > 0:
            x = F.pad(x, (self.pad, self.pad), mode="circular")
        return self.conv(x)


class DCLSDelayCircularConv(nn.Module):
    """Differentiable Learnable Synaptic Delays (DCLS-1D) over an 8-step 1-bit binary shift register.

    At training: Gaussian kernel interpolation over m = 0..D-1 with annealed sigma.
    At inference (snap=True): exact integer shift-register tap m* = round(d) (zero extra MACs).
    """

    def __init__(self, c_in: int, c_out: int, k: int = 5, d_max: int = D_MAX, learn_delays: bool = True):
        super().__init__()
        self.c_in, self.c_out, self.k, self.d_max = c_in, c_out, k, d_max
        self.learn_delays = learn_delays
        self.weight = nn.Parameter(torch.empty(c_out, c_in, k))
        nn.init.kaiming_normal_(self.weight, nonlinearity="relu")
        with torch.no_grad():
            self.weight.mul_(2.2)
        self.bias = nn.Parameter(torch.zeros(c_out))
        # Initialize delays spread across [0, d_max - 1]
        if learn_delays:
            init_d = torch.empty(c_out, c_in, k).uniform_(-2.0, 2.0)
            self.delay_logit = nn.Parameter(init_d)
        else:
            self.register_buffer("delay_logit", torch.full((c_out, c_in, k), -10.0))
        self.register_buffer("taps", torch.arange(d_max, dtype=torch.float32).view(1, 1, d_max, 1))

    def effective_kernel(self, sigma: float = 0.5, snap: bool = False) -> torch.Tensor:
        """Build 2D kernel (c_out, c_in, d_max, k) where axis 2 is causal delay reversed for conv2d."""
        if not self.learn_delays:
            # Delay 0 sits at index d_max - 1 in causal conv2d!
            g = torch.zeros(self.c_out, self.c_in, self.d_max, self.k, device=self.weight.device)
            g[:, :, -1, :] = 1.0
        else:
            # Continuous delay d in [0, d_max - 1]; d=0 means current step (kernel index d_max-1)
            d = (self.d_max - 1.0) * torch.sigmoid(self.delay_logit)  # (O, I, K)
            pos = (self.d_max - 1.0) - d  # conv2d temporal index
            if snap:
                idx = torch.round(pos).long().clamp(0, self.d_max - 1)
                g = F.one_hot(idx, num_classes=self.d_max).permute(0, 1, 3, 2).to(self.weight.dtype)
            else:
                diff = self.taps - pos.unsqueeze(2)  # (O, I, D, K)
                g = torch.softmax(-0.5 * (diff / max(sigma, 0.15)) ** 2, dim=2)
        return self.weight.unsqueeze(2) * g  # (O, I, D, K)

    def forward(self, E_seq: torch.Tensor, sigma: float = 0.5, snap: bool = False) -> torch.Tensor:
        """E_seq: (B, T, C_in, 32) -> currents (B, T, C_out, 32)."""
        x = E_seq.permute(0, 2, 1, 3)  # (B, C_in, T, 32)
        pad_r = self.k // 2
        # Circular pad along ray dim (last), causal zero pad along time dim (second to last)
        x = F.pad(x, (pad_r, pad_r, 0, 0), mode="circular")
        x = F.pad(x, (0, 0, self.d_max - 1, 0), mode="constant", value=0.0)
        w2d = self.effective_kernel(sigma=sigma, snap=snap)
        y = F.conv2d(x, w2d, bias=self.bias)  # (B, C_out, T, 32)
        return y.permute(0, 2, 1, 3)


class SpikingDelayForecaster(nn.Module):
    """Event-Only + Learnable Synaptic Delays + Recurrent Circular Conv-ALIF (carry=True) + Two-Head Output."""

    def __init__(self, c_hid: int = 48, learn_delays: bool = True):
        super().__init__()
        self.c_hid = c_hid
        self.learn_delays = learn_delays
        self.delay_in = DCLSDelayCircularConv(N_EVT_CH, c_hid, k=5, d_max=D_MAX, learn_delays=learn_delays)
        self.rec1 = CircularConv1d(c_hid, c_hid, k=3, dilation=1, bias=False)
        self.conv2 = CircularConv1d(c_hid, c_hid, k=5, dilation=1, bias=True)
        self.conv3 = CircularConv1d(c_hid, c_hid, k=5, dilation=2, bias=True)

        # Scale hidden convs so initial sparse spike rates sit cleanly in 10-25% surrogate-gradient zone
        with torch.no_grad():
            self.conv2.conv.weight.mul_(2.0)
            self.conv3.conv.weight.mul_(2.0)

        # Learnable heterogeneous membrane leaks + adaptive threshold parameters per channel
        self.p_bv1 = nn.Parameter(torch.linspace(-0.5, 2.0, c_hid).view(1, c_hid, 1))
        self.p_bv2 = nn.Parameter(torch.linspace(-0.5, 2.0, c_hid).view(1, c_hid, 1))
        self.p_bv3 = nn.Parameter(torch.linspace(-0.5, 2.0, c_hid).view(1, c_hid, 1))
        self.p_th1 = nn.Parameter(torch.full((1, c_hid, 1), -1.2))
        self.p_th2 = nn.Parameter(torch.full((1, c_hid, 1), -1.2))
        self.p_th3 = nn.Parameter(torch.full((1, c_hid, 1), -1.2))
        self.p_ba1 = nn.Parameter(torch.full((1, c_hid, 1), -1.5))
        self.p_ba2 = nn.Parameter(torch.full((1, c_hid, 1), -1.5))
        self.p_ba3 = nn.Parameter(torch.full((1, c_hid, 1), -1.5))

        # Two-head membrane readouts (from concatenated sparse spikes s2 + s3 -> 1x1 circular conv)
        self.head_res = nn.Conv1d(c_hid * 2, 3, kernel_size=1)
        self.head_gate = nn.Conv1d(c_hid * 2, 3, kernel_size=1)
        self.head_haz = nn.Conv1d(c_hid * 2, 3, kernel_size=1)
        self.p_bo = nn.Parameter(torch.zeros(1, 3, 1))
        with torch.no_grad():
            self.head_gate.bias.fill_(-1.5)  # start conservative (mostly persistence on static walls)
            self.head_haz.bias.fill_(-2.0)

    def forward(self, E_seq: torch.Tensor, R_seq: torch.Tensor, sigma: float = 0.5, snap: bool = False):
        """E_seq: (B, T, 6, 32) binary events; R_seq: (B, T, 32) current ranges.
        Returns: pred_range (B, T, 3, 32), gate (B, T, 3, 32), haz_logit (B, T, 3, 32), spike_rates [r1, r2, r3].
        """
        B, T, _, N = E_seq.shape
        dev = E_seq.device
        I1_seq = self.delay_in(E_seq, sigma=sigma, snap=snap)  # (B, T, C, 32)

        bv1, bv2, bv3 = torch.sigmoid(self.p_bv1), torch.sigmoid(self.p_bv2), torch.sigmoid(self.p_bv3)
        th1, th2, th3 = F.softplus(self.p_th1) + 0.1, F.softplus(self.p_th2) + 0.1, F.softplus(self.p_th3) + 0.1
        ba1, ba2, ba3 = F.softplus(self.p_ba1) * 0.5, F.softplus(self.p_ba2) * 0.5, F.softplus(self.p_ba3) * 0.5
        bo = torch.sigmoid(self.p_bo) * 0.5  # fast readout leak (0..0.5)

        v1 = torch.zeros(B, self.c_hid, N, device=dev)
        a1 = torch.zeros_like(v1)
        s1 = torch.zeros_like(v1)
        v2 = torch.zeros_like(v1)
        a2 = torch.zeros_like(v1)
        v3 = torch.zeros_like(v1)
        a3 = torch.zeros_like(v1)
        u_res = torch.zeros(B, 3, N, device=dev)
        u_gate = torch.zeros(B, 3, N, device=dev)
        u_haz = torch.zeros(B, 3, N, device=dev)

        outs_pred, outs_gate, outs_haz = [], [], []
        sum_s1 = sum_s2 = sum_s3 = 0.0

        for t in range(T):
            # Layer 1: Delayed event coincidence + recurrent circular feedback (ALIF, carry=True)
            v1 = bv1 * v1 + I1_seq[:, t] + self.rec1(s1)
            thr1 = th1 + ba1 * a1
            s1 = spike_fn((v1 - thr1) / thr1)
            v1 = v1 - s1 * thr1
            a1 = 0.85 * a1 + s1

            # Layer 2: Circular Conv-ALIF (k=5, dil=1)
            v2 = bv2 * v2 + self.conv2(s1)
            thr2 = th2 + ba2 * a2
            s2 = spike_fn((v2 - thr2) / thr2)
            v2 = v2 - s2 * thr2
            a2 = 0.85 * a2 + s2

            # Layer 3: Dilated Circular Conv-ALIF (k=5, dil=2 -> +-7 ray receptive field)
            v3 = bv3 * v3 + self.conv3(s2)
            thr3 = th3 + ba3 * a3
            s3 = spike_fn((v3 - thr3) / thr3)
            v3 = v3 - s3 * thr3
            a3 = 0.85 * a3 + s3

            cat = torch.cat([s2, s3], dim=1)
            u_res = bo * u_res + self.head_res(cat)
            u_gate = bo * u_gate + self.head_gate(cat)
            u_haz = bo * u_haz + self.head_haz(cat)

            g = torch.sigmoid(u_gate)
            pred = (R_seq[:, t].unsqueeze(1) + g * OUT_SCALE * u_res).clamp(0.0, RMAX)
            outs_pred.append(pred)
            outs_gate.append(g)
            outs_haz.append(u_haz)

            sum_s1 = sum_s1 + s1.mean()
            sum_s2 = sum_s2 + s2.mean()
            sum_s3 = sum_s3 + s3.mean()

        return (
            torch.stack(outs_pred, dim=1),
            torch.stack(outs_gate, dim=1),
            torch.stack(outs_haz, dim=1),
            (sum_s1 / T, sum_s2 / T, sum_s3 / T),
        )


class CNNDelayControl(nn.Module):
    """Non-spiking matched control: same 6x32 binary event input, same circular Conv + GRU + Two-Head Output."""

    def __init__(self, c_hid: int = 48):
        super().__init__()
        self.c_hid = c_hid
        self.delay_in = DCLSDelayCircularConv(N_EVT_CH, c_hid, k=5, d_max=D_MAX, learn_delays=True)
        self.conv2 = CircularConv1d(c_hid, c_hid, k=5, dilation=1)
        self.conv3 = CircularConv1d(c_hid, c_hid, k=5, dilation=2)
        self.gru = nn.GRU(c_hid, c_hid, batch_first=True)
        self.head_res = nn.Conv1d(c_hid * 2, 3, kernel_size=1)
        self.head_gate = nn.Conv1d(c_hid * 2, 3, kernel_size=1)
        self.head_haz = nn.Conv1d(c_hid * 2, 3, kernel_size=1)
        with torch.no_grad():
            self.head_gate.bias.fill_(-1.5)
            self.head_haz.bias.fill_(-2.0)

    def forward(self, E_seq: torch.Tensor, R_seq: torch.Tensor, sigma: float = 0.5, snap: bool = False):
        B, T, _, N = E_seq.shape
        h1 = F.relu(self.delay_in(E_seq, sigma=sigma, snap=snap))  # (B, T, C, 32)
        # Apply circular conv2 across all (B*T) frames in parallel
        h2 = F.relu(self.conv2(h1.reshape(B * T, self.c_hid, N))).reshape(B, T, self.c_hid, N)
        # Temporal GRU per ray
        g_in = h2.permute(0, 3, 1, 2).reshape(B * N, T, self.c_hid)
        g_out, _ = self.gru(g_in)
        g_out = g_out.reshape(B, N, T, self.c_hid).permute(0, 2, 3, 1)  # (B, T, C, 32)
        h3 = F.relu(self.conv3(g_out.reshape(B * T, self.c_hid, N))).reshape(B, T, self.c_hid, N)
        cat = torch.cat([h2, h3], dim=2).reshape(B * T, self.c_hid * 2, N)
        res = self.head_res(cat).reshape(B, T, 3, N)
        gate = torch.sigmoid(self.head_gate(cat).reshape(B, T, 3, N))
        haz = self.head_haz(cat).reshape(B, T, 3, N)
        pred = (R_seq.unsqueeze(2) + gate * OUT_SCALE * res).clamp(0.0, RMAX)
        z0 = torch.tensor(1.0, device=E_seq.device)
        return pred, gate, haz, (z0, z0, z0)


def build_model(kind: str):
    if kind == "snn_delay":
        return SpikingDelayForecaster(c_hid=48, learn_delays=True)
    if kind == "snn_nodelay":
        return SpikingDelayForecaster(c_hid=48, learn_delays=False)
    if kind == "cnn_delay":
        return CNNDelayControl(c_hid=48)
    raise ValueError(kind)


def make_chunks(data: dict, chunk_len: int = 96, stride: int = 64):
    """Build fixed-length temporal chunks strictly within episodes for fast GPU batch training."""
    starts, ends = data["starts"], data["ends"]
    chunks = []
    for s, e in zip(starts, ends):
        L = int(e - s)
        if L < 24:
            continue
        pos = int(s)
        while pos + chunk_len <= e:
            chunks.append((pos, pos + chunk_len))
            pos += stride
        if e - chunk_len > s and (not chunks or chunks[-1][1] < e):
            chunks.append((int(e - chunk_len), int(e)))
        elif L < chunk_len:
            chunks.append((int(s), int(e)))
    return chunks


def pad_batch(data: dict, batch_slices: list[tuple[int, int]], device: torch.device):
    max_t = max(e - s for s, e in batch_slices)
    B = len(batch_slices)
    E = np.zeros((B, max_t, N_EVT_CH, N_RAYS), dtype=np.float32)
    R = np.zeros((B, max_t, N_RAYS), dtype=np.float32)
    Y = np.zeros((B, max_t, 3, N_RAYS), dtype=np.float32)
    V = np.zeros((B, max_t, 3), dtype=np.float32)
    M = np.zeros((B, max_t, 3, N_RAYS), dtype=np.float32)
    for bi, (s, e) in enumerate(batch_slices):
        L = e - s
        E[bi, :L] = data["E"][s:e]
        R[bi, :L] = data["R"][s:e]
        Y[bi, :L] = data["Y"][s:e]
        V[bi, :L] = data["V"][s:e]
        M[bi, :L] = data["M"][s:e]
    return (
        torch.from_numpy(E).to(device),
        torch.from_numpy(R).to(device),
        torch.from_numpy(Y).to(device),
        torch.from_numpy(V).to(device),
        torch.from_numpy(M).to(device),
    )


@torch.no_grad()
def predict_split(model: nn.Module, data: dict, device: torch.device, batch_eps: int = 32, snap: bool = True):
    """Run full-episode inference (carry=True across full episode length, exact integer-snapped delays)."""
    model.eval()
    F_tot = len(data["R"])
    pred_out = np.empty((F_tot, 3, N_RAYS), dtype=np.float32)
    haz_out = np.empty((F_tot, 3, N_RAYS), dtype=np.float32)
    starts, ends = data["starts"], data["ends"]
    # Sort episodes by length for efficient zero-waste batching
    order = np.argsort(ends - starts)
    rate_sums = np.zeros(3, dtype=np.float64)
    ev_sum = 0.0
    n_frames_cnt = 0

    for i in range(0, len(order), batch_eps):
        idxs = order[i:i + batch_eps]
        slices = [(int(starts[j]), int(ends[j])) for j in idxs]
        E_t, R_t, _, _, _ = pad_batch(data, slices, device)
        pred, _gate, haz, rates = model(E_t, R_t, sigma=0.2, snap=snap)
        pred_np = pred.cpu().numpy()
        haz_np = torch.sigmoid(haz).cpu().numpy()
        for bi, (s, e) in enumerate(slices):
            L = e - s
            pred_out[s:e] = pred_np[bi, :L]
            haz_out[s:e] = haz_np[bi, :L]
            ev_sum += float(data["E"][s:e].mean()) * L
            rate_sums += np.array([float(r) for r in rates]) * L
            n_frames_cnt += L

    return pred_out, haz_out, (ev_sum / n_frames_cnt), (rate_sums / n_frames_cnt).tolist()


def score_predictions(pred: np.ndarray, haz_prob: np.ndarray, data: dict, haz_thr: float | None = None):
    """Exact I11 metrics (all RMSE, mover RMSE, mover MAE, near-hazard F1/prec/rec at 1 m)."""
    Y, V, M = data["Y"], data["V"], data["M"]
    out = {}
    for hi, hn in enumerate(HNAMES):
        va = np.broadcast_to(V[:, hi:hi + 1], (len(Y), N_RAYS))
        mm = va & M[:, hi]
        err = pred[:, hi] - Y[:, hi]
        out[f"all_rmse_{hn}"] = float(np.sqrt((err[va] ** 2).mean()))
        out[f"mover_rmse_{hn}"] = float(np.sqrt((err[mm] ** 2).mean()))
        out[f"mover_mae_{hn}"] = float(np.abs(err[mm]).mean())
        # Range-based hazard (< 1 m)
        yt = Y[:, hi][mm] < 1.0
        pt_r = pred[:, hi][mm] < 1.0
        tp = int((pt_r & yt).sum()); fp = int((pt_r & ~yt).sum()); fn = int((~pt_r & yt).sum())
        out[f"range_haz_f1_{hn}"] = (2 * tp) / max(2 * tp + fp + fn, 1)
        # Dedicated Spiking Hazard Head (< 1 m)
        hp = haz_prob[:, hi][mm]
        if haz_thr is None and hi == 1:
            best_f1, best_t = -1.0, 0.5
            for thr in np.linspace(0.20, 0.80, 25):
                p_b = hp >= thr
                tp2 = int((p_b & yt).sum()); fp2 = int((p_b & ~yt).sum()); fn2 = int((~p_b & yt).sum())
                f1 = (2 * tp2) / max(2 * tp2 + fp2 + fn2, 1)
                if f1 > best_f1:
                    best_f1, best_t = f1, float(thr)
            out["best_haz_thr_1s"] = best_t
        thr_use = haz_thr if haz_thr is not None else out.get("best_haz_thr_1s", 0.5)
        p_b = hp >= thr_use
        tp2 = int((p_b & yt).sum()); fp2 = int((p_b & ~yt).sum()); fn2 = int((~p_b & yt).sum())
        out[f"spk_haz_f1_{hn}"] = (2 * tp2) / max(2 * tp2 + fp2 + fn2, 1)
        out[f"spk_haz_prec_{hn}"] = tp2 / max(tp2 + fp2, 1)
        out[f"spk_haz_rec_{hn}"] = tp2 / max(tp2 + fn2, 1)
    return out


def compute_i11v2_energy(kind: str, evt_rate: float, hid_rates: list[float]) -> dict:
    """Analytic 45 nm int8 E1-v2 energy per forecast (comparing directly with I11 v1's 511 nJ / 743 nJ)."""
    # Exact op counts per 32-ray forecast step:
    # Layer 1 (DCLS delay conv): 32 rays * 48 out * 6 in * 5 k = 46,080 synapses (binary event-only!)
    # Recurrent 1: 32 * 48 * 48 * 3 = 221,184 synapses (sparse s1!)
    # Conv 2:      32 * 48 * 48 * 5 = 368,640 synapses (sparse s1!)
    # Conv 3:      32 * 48 * 48 * 5 = 368,640 synapses (sparse s2!)
    # Readouts (res+gate+haz): 32 * 9 * 96 = 27,648 synapses (sparse s2,s3!)
    # E1-v2 45 nm int8 register-state constants (from src/nmc/eval/energy_v2.py):
    #   int8 add + SRAM read (per SynOp): ~5.2 pJ (weight fetch 5.0 pJ + int8 add 0.2 pJ)
    #   int8 MAC + SRAM read (dense):     ~5.4 pJ (weight fetch 5.0 pJ + int8 mult-add 0.4 pJ)
    #   LIF/ALIF neuron update:           ~4.0 pJ/neuron
    r1, r2, r3 = hid_rates
    n_neurons = 32 * 48 * 3 + 32 * 9  # 4,896 neurons
    if kind.startswith("snn"):
        synops = (
            46080.0 * evt_rate
            + 221184.0 * r1
            + 368640.0 * r1
            + 368640.0 * r2
            + 27648.0 * 0.5 * (r2 + r3)
        )
        e_syn_nj = synops * 5.2e-3
        e_neu_nj = n_neurons * 4.0e-3
        e_tot = e_syn_nj + e_neu_nj
        return dict(evt_rate=round(evt_rate, 4), hid_rates=[round(x, 4) for x in hid_rates],
                    synops=round(synops, 1), e_syn_nj=round(e_syn_nj, 1), e_neu_nj=round(e_neu_nj, 1),
                    total_nj=round(e_tot, 1))
    else:
        # Dense CNN + GRU: conv1 (46k) + conv2 (368.6k) + GRU (32 * 3 * 48 * 96 = 442.4k) + conv3 (368.6k) + heads (27.6k)
        macs = 46080.0 + 368640.0 + 442368.0 + 368640.0 + 27648.0
        e_tot = macs * 5.4e-3
        return dict(macs=round(macs, 1), total_nj=round(e_tot, 1))


def cmd_train(args):
    device = torch.device(args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    print(f"Loading train & val splits for {args.kind} s{args.seed} on {device}...", flush=True)
    tr = load_episodes_packed("train")
    va = load_episodes_packed("val")
    chunks = make_chunks(tr, chunk_len=96, stride=64)
    print(f"Train event density: {tr['E'].mean()*100:.2f}% | Chunks: {len(chunks)} | Val eps: {len(va['starts'])}", flush=True)

    model = build_model(args.kind).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model {args.kind} params: {n_params:,}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    n_batches = math.ceil(len(chunks) / args.bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.epochs * n_batches, pct_start=0.1)

    MOD_DIR.mkdir(parents=True, exist_ok=True)
    RES_DIR.mkdir(parents=True, exist_ok=True)
    ckpt_path = MOD_DIR / f"{args.kind}_s{args.seed}.pt"

    best_score = 1e9
    best_info = {}
    hist = []
    t0 = time.time()

    for ep in range(1, args.epochs + 1):
        model.train()
        # Anneal DCLS delay Gaussian width from 1.5 -> 0.25 over training
        sigma = 1.5 * ((0.25 / 1.5) ** ((ep - 1) / max(1, args.epochs - 1)))
        perm = np.random.permutation(len(chunks))
        tot_loss = 0.0
        for b in range(n_batches):
            b_idx = perm[b * args.bs:(b + 1) * args.bs]
            slices = [chunks[i] for i in b_idx]
            E_t, R_t, Y_t, V_t, M_t = pad_batch(tr, slices, device)

            pred, gate, haz_logit, (r1, r2, r3) = model(E_t, R_t, sigma=sigma, snap=False)
            v_mask = V_t.unsqueeze(-1)  # (B, T, 3, 1)
            # Hybrid anti-hedging loss: Huber (reduces mean-blurring -> improves MAE!) + MSE (RMSE)
            w_reg = v_mask * (1.0 + 5.0 * M_t)
            err = pred - Y_t
            loss_huber = (w_reg * F.smooth_l1_loss(pred, Y_t, reduction="none", beta=0.4)).sum() / w_reg.sum().clamp_min(1.0)
            loss_mse = (w_reg * (err ** 2)).sum() / w_reg.sum().clamp_min(1.0)

            # Static-ray gate preservation: penalize opening gate on non-mover static rays!
            static_mask = v_mask * (1.0 - M_t)
            loss_gate = (static_mask * (gate ** 2)).sum() / static_mask.sum().clamp_min(1.0)

            # Dedicated Spiking Hazard Head BCE (y < 1.0 m) with positive weighting to fix recall!
            haz_tgt = (Y_t < 1.0).float()
            w_haz = v_mask * (1.0 + 4.0 * M_t)
            bce = F.binary_cross_entropy_with_logits(haz_logit, haz_tgt, reduction="none", pos_weight=torch.tensor(3.0, device=device))
            loss_haz = (w_haz * bce).sum() / w_haz.sum().clamp_min(1.0)

            # Gentle sparsity regularization on spiking hidden layers (keep event-driven energy ultra-low!)
            loss_sp = 0.04 * (r1 + r2 + r3) if args.kind.startswith("snn") else 0.0

            loss = 0.55 * loss_mse + 0.45 * loss_huber + 0.35 * loss_gate + 0.40 * loss_haz + loss_sp

            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tot_loss += float(loss.item())

        # Validate with EXACT integer-snapped delays!
        if ep % 2 == 0 or ep == 1 or ep == args.epochs:
            vp, vh, ev_r, hid_r = predict_split(model, va, device, batch_eps=48, snap=True)
            vm = score_predictions(vp, vh, va, haz_thr=None)
            en = compute_i11v2_energy(args.kind, ev_r, hid_r)
            # Composite validation selector: mover_rmse_1s (primary)
            cur = vm["mover_rmse_1s"]
            hist.append(dict(ep=ep, loss=round(tot_loss / n_batches, 4), sigma=round(sigma, 3), **vm, energy=en))
            print(
                f"  ep {ep:2d}/{args.epochs} ({time.time()-t0:4.0f}s) | mRMSE1={vm['mover_rmse_1s']:.3f} "
                f"mMAE1={vm['mover_mae_1s']:.3f} allRMSE1={vm['all_rmse_1s']:.3f} "
                f"spkHazF1={vm['spk_haz_f1_1s']:.3f}(rec={vm['spk_haz_rec_1s']:.2f}) "
                f"E={en['total_nj']:.1f}nJ",
                flush=True,
            )
            if cur < best_score:
                best_score = cur
                best_info = dict(ep=ep, val_metrics=vm, energy=en, haz_thr_1s=vm["best_haz_thr_1s"])
                torch.save(dict(kind=args.kind, seed=args.seed, state_dict=model.state_dict(), best=best_info), ckpt_path)

    (RES_DIR / f"train_{args.kind}_s{args.seed}.json").write_text(json.dumps(dict(best=best_info, history=hist), indent=1))
    print(f"DONE {args.kind} s{args.seed} -> best val mover_rmse_1s={best_score:.4f} @ ep {best_info['ep']} | ckpt={ckpt_path}", flush=True)


def cmd_selftest():
    m = build_model("snn_delay")
    E = (torch.rand(2, 20, N_EVT_CH, N_RAYS) < 0.08).float()
    R = torch.rand(2, 20, N_RAYS) * 6.0 + 1.0
    p1, g1, h1, r1 = m(E, R, sigma=0.5, snap=False)
    p2, g2, h2, r2 = m(E, R, sigma=0.2, snap=True)
    assert p1.shape == (2, 20, 3, 32) and h2.shape == (2, 20, 3, 32)
    # Check snapped kernel has exactly 1 nonzero delay tap per (o, i, k)
    k_snap = m.delay_in.effective_kernel(snap=True)
    nz = (k_snap != 0).sum(dim=2)
    assert int(nz.max()) == 1, f"Expected 1 tap per synapse, got {nz.max()}"
    print(f"I11v2 SELFTEST PASS! params={sum(p.numel() for p in m.parameters()):,}, rates={[round(float(x.detach()),3) for x in r2]}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("selftest")
    tr = sub.add_parser("train")
    tr.add_argument("--kind", choices=("snn_delay", "snn_nodelay", "cnn_delay"), required=True)
    tr.add_argument("--seed", type=int, default=0)
    tr.add_argument("--epochs", type=int, default=20)
    tr.add_argument("--lr", type=float, default=3e-3)
    tr.add_argument("--bs", type=int, default=64)
    tr.add_argument("--device", default="cuda")
    args = ap.parse_args()
    if args.cmd == "selftest":
        cmd_selftest()
    elif args.cmd == "train":
        cmd_train(args)


if __name__ == "__main__":
    main()
