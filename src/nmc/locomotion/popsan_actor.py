"""PopSAN-style population-coded spiking actor (L-track, L2b).

Implements the population-coded spiking actor network of Tang et al. 2020
(arXiv:2010.09635; legged validation Wang/Wu 2023, arXiv:2310.05022) in pure
PyTorch (no snnTorch -- the Isaac Sim env has torch only). This SUPERSEDES the
plain firing-rate readout in spiking_actor.py, which is PopSAN's own "RateSAN"
baseline shown to under-represent continuous actions (sota_decisions D11).

Three learnable stages (paper Algorithm 1 / eqs 1-5):
  1. Population encoder: each observation dim -> a population of P_in neurons with
     LEARNABLE Gaussian receptive fields. Stimulation A_E = exp(-1/2 ((s-mu)/sig)^2)
     drives deterministic soft-reset IF neurons -> input spike train over T steps.
  2. Current-based LIF hidden layers (current decay d_c, voltage decay d_v, hard reset).
  3. Population decoder: each action dim -> a population of P_out neurons; action =
     W_d . (spike_count / T) + b_d, with LEARNABLE W_d, b_d.

Outputs the action MEAN; the RL algorithm (rsl_rl PPO) supplies the Gaussian std
and the clipped-surrogate loss, exactly as PopSAN integrates PPO. The hidden and
population weight matrices are the R-STDP plasticity sites for the later gait-
recovery experiment (L4).
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

class _RectSurrogateSpike(torch.autograd.Function):
    """PopSAN's hidden/output-layer surrogate (Tang et al. 2020 code, PseudoSpikeRect):
    a WIDE rectangular gradient window, constant magnitude 1 inside +-`window` of
    threshold, 0 outside. Diffing our first attempt (fast-sigmoid, slope=25) against
    this reference showed ours is ~36x weaker at a typical |v-thr|=0.2 -- through a
    3-layer x T-step unrolled graph that compounds into near-vanishing gradients,
    the likely dominant cause of the L3 performance plateau (D12)."""

    @staticmethod
    def forward(ctx, x, window):
        ctx.save_for_backward(x)
        ctx.window = window
        return (x > 0).to(x.dtype)

    @staticmethod
    def backward(ctx, grad_output):
        (x,) = ctx.saved_tensors
        mask = (x.abs() < ctx.window).to(x.dtype)
        return grad_output * mask, None


def rect_spike(x: torch.Tensor, window: float = 0.5) -> torch.Tensor:
    return _RectSurrogateSpike.apply(x, window)


class _StraightThroughSpike(torch.autograd.Function):
    """PopSAN's ENCODER surrogate (PseudoEncoderSpikeRegular): forward = hard
    threshold, backward = pure pass-through (grad_input = grad_output, no gating at
    all). Only the mu/sigma params need gradient here, so an unconditional
    straight-through estimator is what the reference uses."""

    @staticmethod
    def forward(ctx, x):
        return (x > 0).to(x.dtype)

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output.clone()


def encoder_spike(x: torch.Tensor) -> torch.Tensor:
    return _StraightThroughSpike.apply(x)


class PopSpikingActorNet(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, hidden=(256, 256),
                 in_pop: int = 10, out_pop: int = 10, T: int = 5,
                 d_c: float = 0.5, d_v: float = 0.75, v_th: float = 0.5,
                 enc_min: float = -3.0, enc_max: float = 3.0,
                 enc_sigma: float = 0.3872983,   # sqrt(0.15) -- PopSAN reference (Tang et al. 2020 code)
                 surrogate_window: float = 0.5,  # PopSAN's SPIKE_PSEUDO_GRAD_WINDOW (rect surrogate, D12)
                 weight_gain: float = 3.0,
                 actor_lr_scale: float = 0.1,    # PopSAN uses actor_lr=1e-5 vs critic_lr=1e-4 (10x gap);
                 decoder_tanh: bool = True, dec_out_scale: float = 1.0,  # PopSAN squashes mu via tanh (D12)
                 **_ignored):                    # emulate via a backward-hook gradient scale (D12)
        super().__init__()
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.in_pop = in_pop
        self.out_pop = out_pop
        self.T = T
        self.surrogate_window = surrogate_window
        self.decoder_tanh = decoder_tanh
        self.dec_out_scale = dec_out_scale
        self.d_c = d_c
        self.d_v = d_v
        self.v_th = v_th

        # --- learnable Gaussian input populations (mu, sigma per obs dim x neuron) ---
        # mu init: evenly spread across the (normalized) obs range so the populations
        # tile the input space. sigma init = PopSAN's tuned value (was a spacing-derived
        # guess ~1.7x too wide, over-smoothing/overlapping the receptive fields -- D12).
        mu0 = torch.linspace(enc_min, enc_max, in_pop).unsqueeze(0).repeat(obs_dim, 1)
        self.mu = nn.Parameter(mu0)                                    # (N, P_in)
        raw_sigma0 = math.log(math.exp(enc_sigma) - 1.0)                # invert softplus
        self._raw_sigma = nn.Parameter(torch.full((obs_dim, in_pop),
                                                   float(raw_sigma0)))  # softplus -> sigma>0
        self._actor_lr_scale = actor_lr_scale

        # --- current-based LIF hidden layers (bias-free = R-STDP plastic sites) ---
        dims = [obs_dim * in_pop, *hidden, act_dim * out_pop]
        self.fc = nn.ModuleList(nn.Linear(dims[i], dims[i + 1], bias=False)
                                for i in range(len(dims) - 1))
        # SNNs are silent at init if weights are too small -> no output spikes ->
        # firing_rate=0 -> the population decoder (grad ~ firing rate) can't learn.
        # Scale up the input weights so ~10-30% of neurons fire from step 1.
        with torch.no_grad():
            for fc in self.fc:
                fc.weight.mul_(weight_gain)
        # bias current per hidden/output layer (paper's b^(k))
        self.bias = nn.ParameterList(nn.Parameter(torch.zeros(dims[i + 1]))
                                     for i in range(len(dims) - 1))

        # --- learnable population decoder: action_i = W_d^i . fr^i + b_d^i ----------
        self.dec_w = nn.Parameter(torch.randn(act_dim, out_pop) * 0.1)  # (M, P_out)
        self.dec_b = nn.Parameter(torch.zeros(act_dim))                 # (M,)

        # PopSAN's reference PPO hyperparameters use actor_lr=1e-5 vs critic_lr=1e-4 --
        # a deliberate 10x-gentler step for the spiking actor (surrogate gradients are
        # noisier than true gradients). rsl_rl/Isaac Lab PPO has ONE shared optimizer
        # LR for actor+critic, so we emulate the ratio via a backward-hook gradient
        # scale on every spiking-actor parameter -- framework-agnostic, no optimizer
        # surgery needed, and it composes with whatever LR schedule PPO applies (D12).
        if actor_lr_scale != 1.0:
            for p in self.parameters():
                p.register_hook(lambda g, s=actor_lr_scale: g * s)

    @property
    def sigma(self) -> torch.Tensor:
        return F.softplus(self._raw_sigma) + 1e-3

    def _encode_currents(self, obs: torch.Tensor) -> torch.Tensor:
        """obs (B, N) -> Gaussian stimulation A_E (B, N*P_in) in [0,1]."""
        s = obs.unsqueeze(-1)                                   # (B, N, 1)
        ae = torch.exp(-0.5 * ((s - self.mu) / self.sigma) ** 2)  # (B, N, P_in)
        return ae.reshape(obs.shape[0], -1)                    # (B, N*P_in)

    # ------------------------------------------------------------------------------
    # L8: carried membrane state (CRPI-style, Xu et al. ICML 2026). By default every
    # control step starts from zero membrane state (v_enc, cur, volt, spk_prev); with
    # carry the residual state of the previous control step is kept, so the T inner
    # steps continue integrating instead of restarting. At small T (1-3) this is what
    # lets the rate code accumulate information across control steps.
    # ------------------------------------------------------------------------------
    def zero_state(self, B: int, device=None, dtype=None):
        device = device or self.mu.device
        dtype = dtype or self.mu.dtype
        z = lambda n: torch.zeros(B, n, device=device, dtype=dtype)
        return {"v_enc": z(self.obs_dim * self.in_pop),
                "cur": [z(fc.out_features) for fc in self.fc],
                "volt": [z(fc.out_features) for fc in self.fc],
                "spk": [z(fc.out_features) for fc in self.fc]}

    def step(self, obs: torch.Tensor, state=None, record: bool = False):
        """One control step from an explicit membrane state (None = zeros).
        Returns (action, new_state, mean_activity[, per-layer spike counts]).
        mean_activity is differentiable via the surrogate (firing penalty).
        record=True also returns hard spike counts per layer: [enc, fc0, fc1, ...]
        summed over batch and the T inner steps (for SynOp/energy accounting)."""
        B = obs.shape[0]
        if state is None:
            state = self.zero_state(B, obs.device, obs.dtype)
        a_e = self._encode_currents(obs)
        v_enc = state["v_enc"]
        cur, volt, spk_prev = list(state["cur"]), list(state["volt"]), list(state["spk"])
        out_spike_sum = torch.zeros(B, self.fc[-1].out_features, device=obs.device, dtype=obs.dtype)
        spike_accum, spike_slots = 0.0, 0
        enc_accum = 0.0
        counts = [0.0] * (len(self.fc) + 1)
        thr_enc = 1.0 - 0.01
        for _t in range(self.T):
            v_enc = v_enc + a_e
            enc_spk = encoder_spike(v_enc - thr_enc)
            v_enc = v_enc - enc_spk * thr_enc
            x = enc_spk
            enc_accum = enc_accum + enc_spk.mean()
            if record:
                counts[0] += float(enc_spk.detach().sum())
            for k, fc in enumerate(self.fc):
                cur[k] = self.d_c * cur[k] + fc(x) + self.bias[k]
                volt[k] = self.d_v * volt[k] * (1.0 - spk_prev[k]) + cur[k]
                s_k = rect_spike(volt[k] - self.v_th, self.surrogate_window)
                spk_prev[k] = s_k
                x = s_k
                spike_accum = spike_accum + s_k.sum()
                spike_slots += s_k.numel()
                if record:
                    counts[k + 1] += float(s_k.detach().sum())
            out_spike_sum = out_spike_sum + x
        fr = (out_spike_sum / float(self.T)).view(B, self.act_dim, self.out_pop)
        action = (fr * self.dec_w).sum(-1) + self.dec_b
        if self.decoder_tanh:
            action = torch.tanh(action) * self.dec_out_scale
        new_state = {"v_enc": v_enc, "cur": cur, "volt": volt, "spk": spk_prev}
        activity = spike_accum / float(spike_slots)
        # encoder firing (straight-through differentiable wrt mu/sigma); exposed for an
        # optional encoder-sparsity penalty (L8), not part of `activity`
        self._last_enc_activity = enc_accum / float(self.T)
        if record:
            return action, new_state, activity, counts
        return action, new_state, activity

    def reset_carry(self, mask: torch.Tensor | None = None):
        """Zero the carried state (all envs, or only rows where mask is True)."""
        st = getattr(self, "_carry", None)
        if st is None or mask is None:
            self._carry = None
            return
        keep = (~mask).to(st["v_enc"].dtype).unsqueeze(-1)
        st["v_enc"] = st["v_enc"] * keep
        for key in ("cur", "volt", "spk"):
            st[key] = [s * keep for s in st[key]]

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        """obs (B, N) -> action mean (B, M)."""
        if getattr(self, "carry_state", False):
            st = getattr(self, "_carry", None)
            if st is not None and st["v_enc"].shape[0] != obs.shape[0]:
                st = None
            action, new_state, _ = self.step(obs, st)
            self._carry = {"v_enc": new_state["v_enc"].detach(),
                           "cur": [s.detach() for s in new_state["cur"]],
                           "volt": [s.detach() for s in new_state["volt"]],
                           "spk": [s.detach() for s in new_state["spk"]]}
            return action
        B = obs.shape[0]
        dev, dt = obs.device, obs.dtype
        a_e = self._encode_currents(obs)                       # (B, N*P_in) constant current

        # encoder IF neuron state (soft reset), one per input-population neuron
        v_enc = torch.zeros_like(a_e)
        # hidden/output current + voltage states
        cur = [torch.zeros(B, fc.out_features, device=dev, dtype=dt) for fc in self.fc]
        volt = [torch.zeros(B, fc.out_features, device=dev, dtype=dt) for fc in self.fc]
        spk_prev = [torch.zeros(B, fc.out_features, device=dev, dtype=dt) for fc in self.fc]
        out_spike_sum = torch.zeros(B, self.fc[-1].out_features, device=dev, dtype=dt)

        eps = 0.01
        thr_enc = 1.0 - eps
        for _t in range(self.T):
            # 1) encoder: deterministic soft-reset IF driven by constant A_E
            v_enc = v_enc + a_e
            enc_spk = encoder_spike(v_enc - thr_enc)
            v_enc = v_enc - enc_spk * thr_enc
            x = enc_spk                                        # (B, N*P_in)
            # 2) current-based LIF hidden + output layers
            for k, fc in enumerate(self.fc):
                cur[k] = self.d_c * cur[k] + fc(x) + self.bias[k]
                volt[k] = self.d_v * volt[k] * (1.0 - spk_prev[k]) + cur[k]
                s_k = rect_spike(volt[k] - self.v_th, self.surrogate_window)
                spk_prev[k] = s_k
                x = s_k
            out_spike_sum = out_spike_sum + x                  # accumulate output spikes
        # 3) population decoder
        fr = out_spike_sum / float(self.T)                     # (B, M*P_out) firing rate
        fr = fr.view(B, self.act_dim, self.out_pop)            # (B, M, P_out)
        action = (fr * self.dec_w).sum(-1) + self.dec_b        # (B, M)
        if self.decoder_tanh:
            # PopSAN's reference decoder squashes the action MEAN through tanh
            # ("Squashed Gaussian ... Spike Actor") -- an unbounded mean can get
            # pushed to an extreme value early (weak/noisy spiking gradients) and
            # get stuck there, since the escaping gradient is itself weak at
            # extremes. Bounding removes that failure mode (D12).
            action = torch.tanh(action) * self.dec_out_scale
        return action

    def forward_with_activity(self, obs: torch.Tensor):
        """Like forward(), but also returns a DIFFERENTIABLE mean spike activity
        (fraction of hidden/output spikes, via the surrogate) so distillation can add
        a firing-rate penalty for energy efficiency (L5/H2). Dense firing kills the
        SNN's energy advantage; penalizing this term drives the net sparse."""
        B = obs.shape[0]
        dev, dt = obs.device, obs.dtype
        a_e = self._encode_currents(obs)
        v_enc = torch.zeros_like(a_e)
        cur = [torch.zeros(B, fc.out_features, device=dev, dtype=dt) for fc in self.fc]
        volt = [torch.zeros(B, fc.out_features, device=dev, dtype=dt) for fc in self.fc]
        spk_prev = [torch.zeros(B, fc.out_features, device=dev, dtype=dt) for fc in self.fc]
        out_spike_sum = torch.zeros(B, self.fc[-1].out_features, device=dev, dtype=dt)
        spike_accum = 0.0
        spike_slots = 0
        eps = 0.01
        thr_enc = 1.0 - eps
        for _t in range(self.T):
            v_enc = v_enc + a_e
            enc_spk = encoder_spike(v_enc - thr_enc)
            v_enc = v_enc - enc_spk * thr_enc
            x = enc_spk
            for k, fc in enumerate(self.fc):
                cur[k] = self.d_c * cur[k] + fc(x) + self.bias[k]
                volt[k] = self.d_v * volt[k] * (1.0 - spk_prev[k]) + cur[k]
                s_k = rect_spike(volt[k] - self.v_th, self.surrogate_window)
                spk_prev[k] = s_k
                x = s_k
                spike_accum = spike_accum + s_k.sum()
                spike_slots += s_k.numel()
            out_spike_sum = out_spike_sum + x
        rate = out_spike_sum / float(self.T)
        fr = rate.view(B, self.act_dim, self.out_pop)
        action = (fr * self.dec_w).sum(-1) + self.dec_b
        if self.decoder_tanh:
            action = torch.tanh(action) * self.dec_out_scale
        mean_activity = spike_accum / float(spike_slots)   # differentiable via surrogate
        return action, mean_activity

    def forward_with_traces(self, obs: torch.Tensor, plastic_layers: list[int]):
        """Like forward(), but also returns per-timestep pre/post spike traces for the
        requested self.fc layer indices, for R-STDP eligibility-trace accumulation
        (L4). pre[i] = input to fc[i] at each of the T steps (encoder spikes for i=0,
        previous layer's spikes otherwise); post[i] = fc[i]'s own output spikes. Kept
        separate from forward() so ordinary (non-plastic) training/inference pays no
        extra bookkeeping cost."""
        B = obs.shape[0]
        dev, dt = obs.device, obs.dtype
        a_e = self._encode_currents(obs)

        v_enc = torch.zeros_like(a_e)
        cur = [torch.zeros(B, fc.out_features, device=dev, dtype=dt) for fc in self.fc]
        volt = [torch.zeros(B, fc.out_features, device=dev, dtype=dt) for fc in self.fc]
        spk_prev = [torch.zeros(B, fc.out_features, device=dev, dtype=dt) for fc in self.fc]
        out_spike_sum = torch.zeros(B, self.fc[-1].out_features, device=dev, dtype=dt)
        pre_trace = {i: [] for i in plastic_layers}
        post_trace = {i: [] for i in plastic_layers}

        eps = 0.01
        thr_enc = 1.0 - eps
        for _t in range(self.T):
            v_enc = v_enc + a_e
            enc_spk = encoder_spike(v_enc - thr_enc)
            v_enc = v_enc - enc_spk * thr_enc
            x = enc_spk
            for k, fc in enumerate(self.fc):
                if k in pre_trace:
                    pre_trace[k].append(x.detach())
                cur[k] = self.d_c * cur[k] + fc(x) + self.bias[k]
                volt[k] = self.d_v * volt[k] * (1.0 - spk_prev[k]) + cur[k]
                s_k = rect_spike(volt[k] - self.v_th, self.surrogate_window)
                spk_prev[k] = s_k
                x = s_k
                if k in post_trace:
                    post_trace[k].append(x.detach())
            out_spike_sum = out_spike_sum + x
        fr = out_spike_sum / float(self.T)
        fr = fr.view(B, self.act_dim, self.out_pop)
        action = (fr * self.dec_w).sum(-1) + self.dec_b
        if self.decoder_tanh:
            action = torch.tanh(action) * self.dec_out_scale
        return action, pre_trace, post_trace

    @torch.no_grad()
    def firing_rate(self, obs: torch.Tensor) -> float:
        """Mean hidden+output spike rate (H2 energy proxy), hard-threshold count."""
        B = obs.shape[0]
        dev, dt = obs.device, obs.dtype
        a_e = self._encode_currents(obs)
        v_enc = torch.zeros_like(a_e)
        cur = [torch.zeros(B, fc.out_features, device=dev, dtype=dt) for fc in self.fc]
        volt = [torch.zeros(B, fc.out_features, device=dev, dtype=dt) for fc in self.fc]
        spk_prev = [torch.zeros(B, fc.out_features, device=dev, dtype=dt) for fc in self.fc]
        tot, slots = 0.0, 0
        eps = 0.01; thr_enc = 1.0 - eps
        for _t in range(self.T):
            v_enc = v_enc + a_e
            enc_spk = (v_enc >= thr_enc).to(dt)
            v_enc = v_enc - enc_spk * thr_enc
            x = enc_spk
            for k, fc in enumerate(self.fc):
                cur[k] = self.d_c * cur[k] + fc(x) + self.bias[k]
                volt[k] = self.d_v * volt[k] * (1.0 - spk_prev[k]) + cur[k]
                s_k = (volt[k] >= self.v_th).to(dt)
                spk_prev[k] = s_k
                x = s_k
                tot += float(s_k.sum()); slots += s_k.numel()
        return tot / max(slots, 1)
