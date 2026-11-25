"""Fused (Triton) ALIF time loop for fast GPU training of LIFNet(neuron="alif").

Training-only accelerator for scripts/t2_train_snn_seq.py. The per-tick PyTorch loop of
LIFNet launches ~15 kernels per layer per tick; with windows of L decisions x T ticks
(carry training, up to ~400 ticks) the step became kernel-launch bound (~9 s/step on the
busy host). Because the network is feed-forward, the synaptic input of a layer for ALL
ticks is one matmul of the previous layer's spike train; only the ALIF membrane recursion
is sequential, and that is elementwise per neuron. This module runs that recursion (and
its exact BPTT adjoint) in one Triton kernel per layer.

Dynamics are exactly ALIFCell.step (src/nmc/controllers/snn.py):
    u_t   = beta * m_{t-1} + I_t
    th_t  = v_th + beta_adapt * a_{t-1}
    s_t   = H(u_t - th_t)             (surrogate: fast sigmoid, slope k = 25)
    m_t   = u_t - s_t * th_t
    a_t   = rho * a_{t-1} + s_t
State is reset to rest before tick t whenever `period > 0 and t % period == 0`
(period = T  -> every decision starts at rest = no carry; period = 0 -> carried).
`aperiod = T` resets only the adaptation variable a at every decision (membrane-only carry,
an ablation; the reference equivalent is LIFNet.step(..., carry_adapt=False)).

Adjoint (gS_t = dL/ds_t from the next layer, gm/ga = dL/dm_t, dL/da_t from the future):
    ds = gS_t - gm * th_t + ga
    dx = ds * k'(x_t),   k'(x) = 1 / (k|x| + 1)^2
    dI_t = du = gm + dx
    dth  = -gm * s_t - dx
    gm  <- beta * du ;  ga <- rho * ga + beta_adapt * dth     (zeroed at a reset)
The forward can differ from the PyTorch cell by float rounding (FMA contraction), i.e.
an occasional spike flip; the evaluator always uses the reference PyTorch path.
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _alif_fwd(I_ptr, S_ptr, U_ptr, A_ptr, m0_ptr, a0_ptr, mT_ptr, aT_ptr,
              n_t, M, period, aperiod, beta, rho, gam, vth, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    msk = offs < M
    m = tl.load(m0_ptr + offs, mask=msk, other=0.0)
    a = tl.load(a0_ptr + offs, mask=msk, other=0.0)
    for t in range(n_t):
        if period > 0:
            if t % period == 0:
                m = m * 0.0
                a = a * 0.0
        if aperiod > 0:
            if t % aperiod == 0:       # adaptation-only reset (membrane carried)
                a = a * 0.0
        i = tl.load(I_ptr + t * M + offs, mask=msk, other=0.0)
        u = beta * m + i
        th = vth + gam * a
        s = tl.where(u - th > 0.0, 1.0, 0.0)
        tl.store(U_ptr + t * M + offs, u, mask=msk)
        tl.store(A_ptr + t * M + offs, a, mask=msk)
        tl.store(S_ptr + t * M + offs, s, mask=msk)
        m = u - s * th
        a = rho * a + s
    tl.store(mT_ptr + offs, m, mask=msk)
    tl.store(aT_ptr + offs, a, mask=msk)


@triton.jit
def _alif_bwd(gS_ptr, U_ptr, A_ptr, gmT_ptr, gaT_ptr, gI_ptr,
              n_t, M, period, aperiod, gperiod, detach_reset, beta, rho, gam, vth, slope,
              BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    msk = offs < M
    gm = tl.load(gmT_ptr + offs, mask=msk, other=0.0)
    ga = tl.load(gaT_ptr + offs, mask=msk, other=0.0)
    for k in range(n_t):
        t = n_t - 1 - k
        gs = tl.load(gS_ptr + t * M + offs, mask=msk, other=0.0)
        u = tl.load(U_ptr + t * M + offs, mask=msk, other=0.0)
        ap = tl.load(A_ptr + t * M + offs, mask=msk, other=0.0)
        th = vth + gam * ap
        x = u - th
        s = tl.where(x > 0.0, 1.0, 0.0)
        den = slope * tl.abs(x) + 1.0
        if detach_reset > 0:
            ds = gs                      # spike treated as constant in reset / adaptation
        else:
            ds = gs - gm * th + ga
        dx = ds / (den * den)
        du = gm + dx
        dth = -gm * s - dx
        tl.store(gI_ptr + t * M + offs, du, mask=msk)
        gm = beta * du
        ga = rho * ga + gam * dth
        if period > 0:
            if t % period == 0:
                gm = gm * 0.0
                ga = ga * 0.0
        if aperiod > 0:
            if t % aperiod == 0:
                ga = ga * 0.0
        if gperiod > 0:
            if t % gperiod == 0:     # truncate BPTT at decision boundaries (state still carried)
                gm = gm * 0.0
                ga = ga * 0.0


_BLOCK = 512


class FusedALIF(torch.autograd.Function):
    @staticmethod
    def forward(ctx, I, m0, a0, period, beta, rho, gam, vth, slope, gperiod=0, detach_reset=0,
                aperiod=0):
        I = I.contiguous()
        n_t, M = I.shape
        S = torch.empty_like(I)
        U = torch.empty_like(I)
        A = torch.empty_like(I)
        mT = torch.empty_like(m0)
        aT = torch.empty_like(a0)
        grid = (triton.cdiv(M, _BLOCK),)
        _alif_fwd[grid](I, S, U, A, m0.contiguous(), a0.contiguous(), mT, aT, n_t, M, int(period), int(aperiod),
                        float(beta), float(rho), float(gam), float(vth), BLOCK=_BLOCK)
        ctx.save_for_backward(U, A)
        ctx.cfg = (int(period), float(beta), float(rho), float(gam), float(vth), float(slope),
                   int(gperiod), int(detach_reset), int(aperiod))
        return S, mT, aT

    @staticmethod
    def backward(ctx, gS, gmT, gaT):
        U, A = ctx.saved_tensors
        period, beta, rho, gam, vth, slope, gperiod, detach_reset, aperiod = ctx.cfg
        n_t, M = U.shape
        gS = torch.zeros_like(U) if gS is None else gS.contiguous()
        gmT = torch.zeros(M, device=U.device, dtype=U.dtype) if gmT is None else gmT.contiguous()
        gaT = torch.zeros(M, device=U.device, dtype=U.dtype) if gaT is None else gaT.contiguous()
        gI = torch.empty_like(U)
        grid = (triton.cdiv(M, _BLOCK),)
        _alif_bwd[grid](gS, U, A, gmT, gaT, gI, n_t, M, period, aperiod, gperiod, detach_reset,
                        beta, rho, gam, vth, slope, BLOCK=_BLOCK)
        return gI, None, None, None, None, None, None, None, None, None, None, None


def fused_lifnet_ticks(net, x, period: int, state=None, slope: float = 25.0,
                       gperiod: int = 0, detach_reset: bool = False, aperiod: int = 0,
                       return_hidden: bool = False):
    """Run LIFNet(neuron='alif') over a continuous tick sequence x (S, B, in_dim).

    period = T resets the state at every decision (old behaviour); period = 0 carries it
    through all S ticks. `state` (list of (mem, a), each (B, N)) = initial state (rest if
    None); gradients do not flow into it. Returns (output-layer spikes (S, B, out_dim) --
    or, for readout='membrane', the per-tick output membrane (S, B, n_pops) -- and the
    final state list). Training-gradient options (forward unchanged): gperiod = T cuts the
    BPTT at every decision boundary while the state is still carried forward; detach_reset
    treats the spike as a constant in the reset and adaptation updates (Zenke & Vogels 2021
    style), leaving only the leak / threshold paths for gradients through time.
    return_hidden=True additionally returns the list of hidden-layer spike trains
    [(S, B, N_l), ...] (with their surrogate gradients), e.g. for feature distillation;
    the default return value is unchanged."""
    assert net.neuron == "alif"
    n_t, B, _ = x.shape
    cur = x
    new_state = []
    hidden = []
    for li, (fc, cell) in enumerate(zip(net.fc, net.lif)):
        N = fc.out_features
        I = fc(cur.reshape(n_t * B, -1)).view(n_t, B * N)
        if state is None:
            m0 = torch.zeros(B * N, device=x.device, dtype=I.dtype)
            a0 = torch.zeros_like(m0)
        else:
            m0 = state[li][0].detach().reshape(-1).to(I.dtype)
            a0 = state[li][1].detach().reshape(-1).to(I.dtype)
        S, mT, aT = FusedALIF.apply(I, m0, a0, period, cell.beta, cell.rho, cell.beta_adapt,
                                    cell.v_th, slope, int(gperiod), int(bool(detach_reset)),
                                    int(aperiod))
        cur = S.view(n_t, B, N)
        hidden.append(cur)
        new_state.append((mT.view(B, N), aT.view(B, N)))
    if getattr(net, "readout", "vote") == "membrane":
        # non-spiking leaky-integrator readout: m_t = beta * m_{t-1} + W h_t (reset with
        # `period`, never by `aperiod`); returns the per-tick membrane (S, B, n_out)
        # Linear recursion -> one matmul with a lower-triangular decay matrix
        # D[t, k] = beta^(t-k) for k <= t in the same reset segment (no per-tick loop).
        fc = net.fc[len(net.lif)]
        I = fc(cur.reshape(n_t * B, -1)).view(n_t, -1)
        D, g0 = _decay_matrix(n_t, period, net.out_beta, I.device, I.dtype)
        mem = D @ I                                                   # (n_t, B * n_out)
        if state is not None and period == 0:
            m0 = state[len(net.lif)]
            if torch.is_tensor(m0):
                mem = mem + g0[:, None] * m0.detach().to(I.dtype).reshape(1, -1)
        cur = mem.view(n_t, B, -1)
        new_state.append(cur[-1])
    if return_hidden:
        return cur, new_state, hidden[:-1] if getattr(net, "readout", "vote") != "membrane" else hidden
    return cur, new_state


_DECAY_CACHE = {}


def _decay_matrix(n_t, period, beta, device, dtype):
    """D (n_t, n_t) with D[t, k] = beta^(t-k) if k <= t and k, t lie in the same reset
    segment (segments of length `period`; one segment if period == 0), plus the decay of
    the initial state g0[t] = beta^(t+1) (only used when period == 0)."""
    key = (n_t, period, float(beta), str(device), dtype)
    if key not in _DECAY_CACHE:
        t = torch.arange(n_t, device=device, dtype=torch.float64)
        diff = t[:, None] - t[None, :]
        D = torch.where(diff >= 0, float(beta) ** diff.clamp(min=0), torch.zeros_like(diff))
        if period > 0:
            seg = torch.div(torch.arange(n_t, device=device), period, rounding_mode="floor")
            D = D * (seg[:, None] == seg[None, :])
        g0 = float(beta) ** (t + 1)
        _DECAY_CACHE[key] = (D.to(dtype), g0.to(dtype))
    return _DECAY_CACHE[key]
