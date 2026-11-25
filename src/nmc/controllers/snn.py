"""LIF-SNN controller with online (R-)STDP (proposal Sec. 3.2).

Weights are pretrained via surrogate-gradient BPTT to match the MLP-DNN, then
"released" to online plasticity at evaluation.  The plasticity step delegates
to nmc.plasticity.stdp.STDPLearner (the golden reference the FPGA mirrors).

The frozen-SNN ablation (proposal Sec. 3.1, controller 3) is just this class
with `plasticity_enabled=False`: same LIF dynamics, no weight updates.  It
isolates LIF temporal filtering (H4) from online plasticity (H1).
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

try:
    import snntorch as snn
    from snntorch import surrogate
    _HAS_SNNTORCH = True
except ImportError:  # allow import without the backend for offline testing
    _HAS_SNNTORCH = False

from nmc.plasticity.stdp import STDPConfig, STDPLearner


if _HAS_SNNTORCH:
    class _LeakyCell(nn.Module):
        """Thin wrapper giving snn.Leaky a uniform (init_state, step) interface."""

        def __init__(self, beta: float, spike_grad):
            super().__init__()
            self.cell = snn.Leaky(beta=beta, spike_grad=spike_grad)

        def init_state(self):
            return self.cell.init_leaky()

        def step(self, inp, state):
            spk, mem = self.cell(inp, state)
            return spk, mem


    class ALIFCell(nn.Module):
        """Adaptive LIF neuron (Bellec et al. 2020, e-prop): a leaky membrane plus a
        spike-triggered threshold that decays back to baseline. The adaptive
        threshold gives the neuron longer temporal memory than vanilla LIF, which
        is exactly the temporal structure rate-coded LiDAR otherwise lacks for
        STDP to exploit (proposal open risk). snnTorch has no built-in ALIF
        (Leaky.learn_threshold is a *learnable fixed* threshold, not adaptive),
        so this is a compact custom implementation using the same fast-sigmoid
        surrogate gradient.

            mem[t]   = beta * mem[t-1] + input[t]        (leaky integration)
            thr[t]   = v_th + beta_adapt * a[t]          (adaptive threshold)
            spk[t]   = surrogate(mem[t] - thr[t])        (spike)
            mem[t]  -= spk[t] * thr[t]                    (subtract reset)
            a[t+1]   = rho * a[t] + spk[t]               (threshold adaptation)
        """

        def __init__(self, beta: float = 0.95, rho: float = 0.98,
                     beta_adapt: float = 1.5, threshold: float = 1.0,
                     spike_grad=None):
            super().__init__()
            self.beta = beta
            self.rho = rho
            self.beta_adapt = beta_adapt
            self.v_th = threshold
            self.spike_grad = spike_grad or surrogate.fast_sigmoid()

        def init_state(self):
            return (0.0, 0.0)          # (mem, adaptation) -- broadcast on first step

        def step(self, inp, state):
            mem, a = state
            mem = self.beta * mem + inp
            thr = self.v_th + self.beta_adapt * a
            spk = self.spike_grad(mem - thr)
            mem = mem - spk * thr      # subtract reset
            a = self.rho * a + spk
            return spk, (mem, a)


class LIFNet(nn.Module):
    """Fully-connected spiking net, 3-4 layers (proposal Sec. 3.2).

    neuron="lif"  -> vanilla leaky integrate-and-fire (snn.Leaky).
    neuron="alif" -> adaptive-LIF (D2 SOTA upgrade): adaptive threshold for
                     longer temporal memory. Same weights/decode; drop-in.

    readout="vote"     (default) spiking output layer of n_pops x pop_size neurons,
                       action = population with most spikes (unchanged behaviour).
    readout="membrane" (optional, T2 readout study) n_pops NON-spiking leaky-integrator
                       output neurons (mem = beta * mem + W h); out_sum = sum over ticks of
                       their membrane potential, logits = out_sum / T (time-averaged
                       membrane; Van den Berghe et al. NeurIPS 2025 style), action = argmax.
    """

    def __init__(self, in_dim: int, hidden=(512, 512), n_pops: int = 4,
                 pop_size: int = 16, beta: float = 0.95, neuron: str = "lif",
                 readout: str = "vote"):
        super().__init__()
        if not _HAS_SNNTORCH:
            raise ImportError("snntorch is required to instantiate LIFNet")
        spike_grad = surrogate.fast_sigmoid()
        self.out_dim = n_pops * pop_size
        self.n_pops = n_pops
        self.pop_size = pop_size
        self.neuron = neuron
        self.readout = readout
        if readout == "membrane":
            self.out_dim = n_pops
            self.pop_size = 1
            self.out_beta = beta
            n_cells = len(hidden)               # spiking cells for the hidden layers only
        elif readout == "vote":
            n_cells = len(hidden) + 1
        else:
            raise ValueError(f"unknown readout {readout!r} (use 'vote' or 'membrane')")

        dims = [in_dim, *hidden, self.out_dim]
        self.fc = nn.ModuleList(nn.Linear(dims[i], dims[i + 1], bias=False)
                                for i in range(len(dims) - 1))
        if readout == "membrane":
            dims = dims[:n_cells + 1]           # -> cell lists below cover hidden layers only
        if neuron == "alif":
            self.lif = nn.ModuleList(ALIFCell(beta=beta, spike_grad=spike_grad)
                                     for _ in range(len(dims) - 1))
        elif neuron == "lif":
            self.lif = nn.ModuleList(_LeakyCell(beta=beta, spike_grad=spike_grad)
                                     for _ in range(len(dims) - 1))
        else:
            raise ValueError(f"unknown neuron type {neuron!r} (use 'lif' or 'alif')")

    def forward(self, x_seq: torch.Tensor, return_mem: bool = False):
        """x_seq: (T, B, in_dim). Returns (out_spike_sum (B, out_dim), spikes list).
        If return_mem=True, returns (out_sum, spikes, mems) where mems contains the
        membrane potentials at each layer for each timestep.
        """
        if self.readout == "membrane":
            out_sum, all_spikes, _ = self._run_membrane(x_seq, None, True)
            return (out_sum, all_spikes, None) if return_mem else (out_sum, all_spikes)
        states = [cell.init_state() for cell in self.lif]
        out_sum = 0
        all_spikes = []
        all_mems = [] if return_mem else None
        for t in range(x_seq.shape[0]):
            cur = x_seq[t]
            step_spikes = []
            step_mems = [] if return_mem else None
            for i, (fc, cell) in enumerate(zip(self.fc, self.lif)):
                cur, states[i] = cell.step(fc(cur), states[i])
                step_spikes.append(cur)
                if return_mem:
                    # states[i] is (mem, a) for ALIF, or just mem for LIF
                    mem = states[i][0] if isinstance(states[i], tuple) else states[i]
                    step_mems.append(mem)
            out_sum = out_sum + cur
            all_spikes.append(step_spikes)
            if return_mem:
                all_mems.append(step_mems)
        if return_mem:
            return out_sum, all_spikes, all_mems
        return out_sum, all_spikes

    # ---- optional membrane-state carry across decisions (CRPI-style, M13/T2 carry) ----
    # forward() above always starts every decision from the resting state and is left
    # untouched. step() runs the same T ticks but starts from a given state and returns
    # the state after the last tick, so a caller can carry membrane potential (and the
    # ALIF threshold adaptation) from one decision's last tick into the next decision's
    # first tick, resetting only at episode start (state=None or zero_state()).

    def zero_state(self, batch: int, device=None, dtype=torch.float32):
        """Explicit resting state: per layer (mem, a) for ALIF, mem for LIF, all zeros."""
        device = device if device is not None else self.fc[0].weight.device
        st = []
        for i, fc in enumerate(self.fc):
            z = torch.zeros(batch, fc.out_features, device=device, dtype=dtype)
            is_readout = self.readout == "membrane" and i == len(self.fc) - 1
            st.append((z, z.clone()) if (self.neuron == "alif" and not is_readout) else z)
        return st

    def step(self, x_seq: torch.Tensor, state=None, carry_adapt: bool = True):
        """Run one decision window x_seq (T, B, in_dim) from `state`.

        state=None reproduces forward() exactly (same init, same op order).
        carry_adapt=False (ablation, ALIF only): the membrane is carried but the threshold
        adaptation restarts from 0 at every decision.
        Returns (out_spike_sum (B, out_dim), spikes list [T][layer], new_state).
        """
        if self.readout == "membrane":
            return self._run_membrane(x_seq, state, carry_adapt)
        states = ([cell.init_state() for cell in self.lif] if state is None
                  else list(state))
        if state is not None and not carry_adapt and self.neuron == "alif":
            states = [(s[0], 0.0) for s in states]
        out_sum = 0
        all_spikes = []
        for t in range(x_seq.shape[0]):
            cur = x_seq[t]
            step_spikes = []
            for i, (fc, cell) in enumerate(zip(self.fc, self.lif)):
                cur, states[i] = cell.step(fc(cur), states[i])
                step_spikes.append(cur)
            out_sum = out_sum + cur
            all_spikes.append(step_spikes)
        return out_sum, all_spikes, states

    def _run_membrane(self, x_seq, state, carry_adapt=True):
        """readout='membrane': spiking hidden layers + leaky-integrator output layer.
        The spikes list holds the hidden spikes and a zero tensor for the (non-spiking)
        output layer, so spike accounting stays meaningful. State = hidden cell states +
        output membrane (carried like the rest when the caller carries the state)."""
        nh = len(self.lif)
        if state is None:
            states = [cell.init_state() for cell in self.lif] + [0.0]
        else:
            states = list(state)
            if not carry_adapt and self.neuron == "alif":
                states = [(s[0], 0.0) for s in states[:nh]] + [states[nh]]
        out_sum = 0
        all_spikes = []
        for t in range(x_seq.shape[0]):
            cur = x_seq[t]
            step_spikes = []
            for i in range(nh):
                cur, states[i] = self.lif[i].step(self.fc[i](cur), states[i])
                step_spikes.append(cur)
            states[nh] = self.out_beta * states[nh] + self.fc[nh](cur)
            step_spikes.append(torch.zeros_like(states[nh]))
            out_sum = out_sum + states[nh]
            all_spikes.append(step_spikes)
        return out_sum, all_spikes, states

    def decode(self, out_sum: torch.Tensor) -> int:
        """Population vote -> discrete action (proposal Sec. 3.2, step 3).
        (readout='membrane': pop_size = 1, i.e. argmax of the integrated membrane.)"""
        votes = out_sum.view(-1, self.n_pops, self.pop_size).sum(-1)
        return int(votes.argmax(-1).item())


class SNNController:
    def __init__(self, net: "LIFNet", plasticity_enabled: bool = True,
                 stdp_cfg: STDPConfig | None = None, device: str = "cpu",
                 reward_mode: str = "raw", rpe_alpha: float = 0.02,
                 gate_threshold: float = 0.0, critic_lr: float = 0.05,
                 gamma: float = 0.97, plastic_layers=None, anchor: float = 0.0):
        self.net = net.to(device)
        self.device = device
        self.plasticity_enabled = plasticity_enabled
        # Which linear layers get online R-STDP. Default = readout only (index
        # n-1). To let R-STDP re-map corrupted INPUTS (e.g. sensor dropout, which
        # readout-only plasticity provably cannot fix -- M4 finding), include the
        # input layer (index 0). Each plastic layer gets its own weight copy,
        # STDPLearner, and pretrained anchor W0.
        n_layers = len(net.fc)
        if plastic_layers is None:
            plastic_layers = [n_layers - 1]
        self.plastic_layers = [i % n_layers for i in plastic_layers]
        import dataclasses
        cfg = stdp_cfg or STDPConfig()
        self.layer = {}
        for i in self.plastic_layers:
            w = net.fc[i].weight.detach().cpu().numpy().astype(np.float64)
            # Per-layer saturation bounds from THIS layer's weight scale (layers
            # differ in magnitude); shared bounds would clip some layers wrongly.
            b = 2.0 * float(np.abs(w).max()) if w.size else 1.0
            lcfg = dataclasses.replace(cfg, w_min=-b, w_max=b)
            self.layer[i] = {
                "W": w,
                "W0": w.copy(),          # pretrained anchor (stability)
                "learner": STDPLearner(n_pre=w.shape[1], n_post=w.shape[0], cfg=lcfg),
            }
        # Stabilization: after each consolidation, pull weights back toward the
        # pretrained anchor by `anchor` (elastic weight anchoring). Counters the
        # over-adaptation collapse seen in M4 (online adaptation recovers early
        # then drifts off). 0 = no anchoring.
        self.anchor = anchor
        self._win_pre = None
        self._win_post = None
        # Third-factor signal. "raw" = env reward directly. "rpe" = reward-
        # prediction error r - r_bar (r_bar an EMA), i.e. dopamine-style
        # baseline subtraction: potentiate only BETTER-than-expected outcomes,
        # depress worse. Necessary because the env's progress reward is almost
        # always slightly positive (raw reward -> uniform potentiation). Also
        # puts R-STDP on the same baseline-subtracted footing as the online-MLP's
        # advantage update (fair comparison). See sota_decisions D8.
        self.reward_mode = reward_mode
        self.rpe_alpha = rpe_alpha
        self.gate_threshold = gate_threshold
        self._r_bar = 0.0
        # "td" third factor: a linear critic V(obs) provides a value estimate so the
        # modulator becomes the TD error delta = r + gamma*V(s') - V(s) -- what
        # dopamine actually encodes (Schultz), and the signal quality the online-MLP
        # gets from its critic. The critic is a separate value system (keeps the
        # R-STDP weight update local); learned online by semi-gradient TD. See D8.
        self.critic_lr = critic_lr
        self.gamma = gamma
        self._wv = None      # critic weights, lazily sized to the observation
        self._bv = 0.0
        self._cur_obs = None
        # Diagnostics: how often the gate opens.
        self.n_learn = 0
        self.n_gate_open = 0

    def _value(self, obs):
        if self._wv is None:
            self._wv = np.zeros(obs.shape[0], dtype=np.float64)
        return float(self._wv @ obs + self._bv)

    def act(self, x_seq: torch.Tensor, obs=None) -> int:
        self._cur_obs = None if obs is None else np.asarray(obs, dtype=np.float64)
        out_sum, all_spikes = self.net(x_seq)
        self._last_spikes = all_spikes      # exposed for energy accounting (M6)
        # For each plastic layer i cache the full within-window pre/post spike
        # trains: pre = the encoded input (layer 0) or the previous layer's spikes,
        # post = layer i's spikes. Lets learn() replay the T timesteps with real
        # spike timing. B=1 in closed loop.
        self._win_pre = {i: [] for i in self.plastic_layers}
        self._win_post = {i: [] for i in self.plastic_layers}
        for t, step in enumerate(all_spikes):
            for i in self.plastic_layers:
                pre = x_seq[t] if i == 0 else step[i - 1]
                self._win_pre[i].append(pre.detach().cpu().numpy().ravel())
                self._win_post[i].append(step[i].detach().cpu().numpy().ravel())
        return self.net.decode(out_sum)

    def learn(self, reward: float = 0.0, next_obs=None, done: bool = False):
        """One R-STDP decision update: accumulate the Hebbian eligibility across the
        T-step window (reward=0, weights unchanged), then consolidate the whole
        accumulated eligibility with the global third factor. Faithful three-factor
        rule (proposal Eq. rstdp); pure STDP (reward_modulated=False) applies the
        Hebbian term per step."""
        if not self.plasticity_enabled or not self._win_post:
            return
        # Third factor: raw reward | reward-prediction error | TD error.
        if self.reward_mode == "td":
            s = self._cur_obs
            if s is not None and self._wv is None:
                self._wv = np.zeros(s.shape[0], dtype=np.float64)
            v_s = self._value(s) if s is not None else 0.0
            if done or next_obs is None:
                v_ns = 0.0
            else:
                v_ns = self._value(np.asarray(next_obs, dtype=np.float64))
            modulator = reward + self.gamma * v_ns - v_s
            if s is not None:                        # semi-gradient TD critic update
                self._wv += self.critic_lr * modulator * s
                self._bv += self.critic_lr * modulator
        elif self.reward_mode == "rpe":
            modulator = reward - self._r_bar
            self._r_bar += self.rpe_alpha * (reward - self._r_bar)
        else:
            modulator = reward
        # Neuromodulatory GATE ("learn only when surprised"): while the policy is
        # doing about as expected (|RPE| small), suppress the weight update so
        # plasticity doesn't drift a good policy (stability-plasticity dilemma).
        # A real perturbation (shift -> collisions / lost progress) produces a
        # large |RPE| that opens the gate. gate_threshold=0 disables gating.
        self.n_learn += 1
        if self.gate_threshold > 0.0 and abs(modulator) < self.gate_threshold:
            modulator = 0.0
        else:
            self.n_gate_open += 1
        # Apply the three-factor rule to every plastic layer, then anchor.
        for i in self.plastic_layers:
            L = self.layer[i]
            W, learner = L["W"], L["learner"]
            for pre, post in zip(self._win_pre[i], self._win_post[i]):
                learner.step(W, pre, post, reward=0.0)          # accumulate eligibility
            if learner.cfg.reward_modulated:
                learner.step(W, np.zeros(W.shape[1]), np.zeros(W.shape[0]),
                             reward=modulator)                   # consolidate
            if self.anchor > 0.0:
                W += self.anchor * (L["W0"] - W)                # pull toward pretrained
            with torch.no_grad():
                self.net.fc[i].weight.copy_(
                    torch.as_tensor(W, dtype=self.net.fc[i].weight.dtype))


class SNNNavController:
    """Closed-loop navigation controller around a LIFNet.

    Encodes the 37-dim nav observation into a spike raster (encode_nav_obs),
    runs the LIF-SNN, and decodes a discrete action by population vote -- the
    same act(obs)->int / observe(reward, next_obs, done) interface as OnlineMLP,
    so it plugs straight into the M2 evaluation loop.

    plasticity_enabled=False -> the frozen-SNN ablation (proposal controller 3)
      and the M3 pretrained controller before release to plasticity.
    plasticity_enabled=True  -> R-STDP online adaptation (M4), delegating the
      weight update to the STDPLearner golden reference via SNNController.
    """

    def __init__(self, net: "LIFNet", n_steps: int = 20,
                 plasticity_enabled: bool = False, stdp_cfg: "STDPConfig | None" = None,
                 device: str = "cpu", seed: int = 0,
                 reward_mode: str = "raw", rpe_alpha: float = 0.02,
                 gate_threshold: float = 0.0, plastic_layers=None, anchor: float = 0.0,
                 carry_state: bool = False, carry_adapt: bool = True):
        import numpy as _np
        self.net = net.to(device)
        # carry_state=True: membrane/adaptation state persists across act() calls
        # (LIFNet.step); call reset_state() at episode start. Frozen nets only.
        if carry_state and plasticity_enabled:
            raise ValueError("carry_state is only implemented for the frozen controller")
        self.carry_state = carry_state
        self.carry_adapt = carry_adapt
        self._state = None
        self.net.eval()
        self.device = device
        self.n_steps = n_steps
        self.plasticity_enabled = plasticity_enabled
        self.rng = _np.random.default_rng(seed)
        self.core = (SNNController(net, plasticity_enabled=True, stdp_cfg=stdp_cfg,
                                   device=device, reward_mode=reward_mode,
                                   rpe_alpha=rpe_alpha, gate_threshold=gate_threshold,
                                   plastic_layers=plastic_layers, anchor=anchor)
                     if plasticity_enabled else None)
        # Spike-activity accounting (energy proxy / H2, M6): totals plus the
        # PER-LAYER and encoder-input rates SynOps needs (SynOps of layer l is
        # driven by the rate of its *presynaptic* population, so a single global
        # firing rate is not enough to cost the network out).
        self.total_spikes = 0.0
        self.total_neuron_steps = 0
        self.n_decisions = 0
        n_layers = len(net.fc)
        self.layer_spikes = [0.0] * n_layers
        self.layer_slots = [0] * n_layers
        self.enc_spikes = 0.0
        self.enc_slots = 0
        self.decision_rates: list[float] = []   # per-decision mean hidden rate

    def _account(self, raster, all_spikes) -> None:
        """Accumulate encoder + per-layer spike statistics for one decision."""
        self.enc_spikes += float(raster.sum())
        self.enc_slots += int(raster.size)
        dec_spikes = 0.0
        dec_slots = 0
        for step in all_spikes:
            for li, layer_spk in enumerate(step):
                s = float(layer_spk.detach().sum())
                n = layer_spk.numel()
                self.layer_spikes[li] += s
                self.layer_slots[li] += n
                dec_spikes += s
                dec_slots += n
        self.total_spikes += dec_spikes
        self.total_neuron_steps += dec_slots
        self.decision_rates.append(dec_spikes / max(dec_slots, 1))
        self.n_decisions += 1

    def act(self, obs) -> int:
        from nmc.encoding.spike_encoding import encode_nav_obs
        raster = encode_nav_obs(obs, self.n_steps, rng=self.rng)     # (T, F)
        x_seq = torch.as_tensor(raster, device=self.device).unsqueeze(1)  # (T, 1, F)
        if self.plasticity_enabled:
            a = self.core.act(x_seq, obs=obs)
            self._account(raster, self.core._last_spikes)
            return a
        with torch.no_grad():
            if self.carry_state:
                out_sum, all_spikes, self._state = self.net.step(x_seq, self._state,
                                                                 carry_adapt=self.carry_adapt)
            else:
                out_sum, all_spikes = self.net(x_seq)
        self._account(raster, all_spikes)
        return self.net.decode(out_sum)

    def reset_state(self) -> None:
        """Episode start: back to the resting membrane state (carry mode)."""
        self._state = None

    def spike_stats(self) -> dict:
        """Sparsity / energy numbers over all decisions so far (H2 / M6).

        `layer_rates[l]` is the firing rate of layer l's own neurons; `enc_rate`
        is the encoder output (= layer 0's presynaptic) rate.
        """
        if self.n_decisions == 0:
            return {"spikes_per_decision": 0.0, "firing_rate": 0.0,
                    "enc_rate": 0.0, "layer_rates": []}
        return {"spikes_per_decision": self.total_spikes / self.n_decisions,
                "firing_rate": self.total_spikes / max(self.total_neuron_steps, 1),
                "enc_rate": self.enc_spikes / max(self.enc_slots, 1),
                "layer_rates": [s / max(n, 1) for s, n in
                                zip(self.layer_spikes, self.layer_slots)],
                "decision_rates": list(self.decision_rates)}

    def observe(self, reward: float, next_obs, done: bool):
        """No-op when frozen; one R-STDP update when plasticity is enabled (M4)."""
        if self.plasticity_enabled:
            self.core.learn(reward, next_obs=next_obs, done=done)
