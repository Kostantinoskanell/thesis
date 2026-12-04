"""SNN v2 navigator (archive/P2_snn_v2): closed-loop controllers and plasticity ports.

SNN v2 = direct analog input (41 features) + sigma-delta LiDAR motion events (64 channels,
theta = 0.01) -> ALIF 512 -> ALIF 512 -> 4 non-spiking leaky-integrator outputs (membrane
readout, logits = time-averaged membrane), T = 5 ticks per decision, state reset at every
decision, 2 SNN-driven DAgger rounds (checkpoints assets/snn_v2/snn_v2_seed{0,1,2}.pt).

Every controller here has the act(obs) -> int / observe(reward, next_obs, done) interface of
SNNNavController / EPropNavController, and additionally reset_episode(). The sigma-delta event
encoder (nmc.encoding.lidar_events, input preprocessing state) is held across decisions and
reset at every episode start, exactly like the evaluator's Student
(scripts/t2_eval_students.py), which builds a fresh encoder per episode. The reset happens
(i) when observe(..., done=True) is called (the next act() starts a new episode), and
(ii) when the caller calls reset_episode() explicitly (idempotent; p2_runner does both).

Forward pass. `_forward` runs the same torch ops, in the same order and dtype, as
LIFNet._run_membrane (the evaluator's path), and additionally records per tick the input of
every layer and the pre-threshold distance v = (beta*m + I) - (v_th + beta_adapt*a) of the
hidden ALIF neurons (used only for the e-prop pseudo-derivative). With every learning rate at
0 each controller is bit-identical to the evaluator (scripts/p2_verify_controllers.py).

Controllers
  SNNv2Controller        frozen (baseline)
  EPropSNNv2             e-prop, TD third factor, linear critic, elastic anchor, plastic
                         layers configurable (default input layer + readout, as in P1)
  EPropSNNv2ShufTD       control: TD error replaced by a random draw from the last 512
  EPropSNNv2EpReset      control: weights, critic and traces reset at every episode end
  RSTDPSNNv2             reward-modulated STDP (STDPLearner golden reference), TD third factor
  ThreshAdaptSNNv2       M14 homeostatic per-neuron threshold adaptation (weights frozen)

e-prop for this architecture (derivation; see archive/P2_snn_v2/README.md section 3)
-------------------------------------------------------------------------------------
Hidden ALIF neuron j of layer l, tick t (exactly ALIFCell.step):
    u_t = beta m_{t-1} + I_t,  I_t = sum_i W_ji x_{t,i}
    th_t = v_th + beta_a a_{t-1};  z_t = H(u_t - th_t);  m_t = u_t - z_t th_t;  a_t = rho a_{t-1} + z_t
With the reset treated as a constant (as the trainer's --detach-reset), the e-prop
eligibility vectors are
    eps^v_{t,ji} = beta eps^v_{t-1,ji} + x_{t,i}  =: zbar_{t,i}          (includes the CURRENT input,
                                                                         because I_t enters u_t)
    e_{t,ji}     = psi_{t,j} (zbar_{t,i} - beta_a eps^a_{t-1,ji})       (dz_t / dW_ji)
    eps^a_{t,ji} = psi_{t,j} zbar_{t,i} + (rho - psi_{t,j} beta_a) eps^a_{t-1,ji}
psi = 1 / (25 |u - th| + 1)^2 (the trainer's fast-sigmoid surrogate). All traces start at 0
at every decision because the network state is reset per decision (no credit crosses
decisions). `adapt_trace=False` drops the eps^a term (= the trainer's detach-reset gradient).

Non-spiking leaky readout k (m^o_t = beta_o m^o_{t-1} + sum_j W^o_kj z_t,j; logits
y_k = (1/T) sum_t m^o_{t,k}) is linear in its weights, so its eligibility is EXACT:
    dy_k / dW^o_kj = (1/T) sum_t zbar^o_{t,j},   zbar^o_t = beta_o zbar^o_{t-1} + z_t
and the readout's leak distributes the output error over the ticks of a decision:
    dy_k / dz_{t,j} = W^o_kj c_t,   c_t = (1/T) sum_{t'=t}^{T-1} beta_o^(t'-t)
so the hidden eligibility is accumulated with weight c_t (exact w.r.t. the readout leak).

Learning signal (actor-critic on the network's own softmax policy, membrane logits):
    pi = softmax(y),  L^o_k = delta (1[k = a] - pi_k)        (= delta * d log pi(a) / dy_k)
    delta = r + gamma V(s') - V(s)   (linear TD critic on the raw 37-d observation, as P1)
    L^2_j = sum_k W^o_kj L^o_k                     (last hidden layer; symmetric feedback)
    L^1_{t,i} = sum_j W^1_ji psi^2_{t,j} L^2_j     (hidden_feedback="pd": through the next
                layer's pseudo-derivative, the one-step e-prop chain rule; "symmetric" = P1's
                W^T broadcast without psi, time-independent)
    dW^o = eta L^o (x) ebar^o;  dW^l_ji = eta sum_t c_t L^l_{t,j} e_{t,ji}
then the elastic anchor W += anchor (W0 - W) and clipping to +-w_bound_scale max|W0|, as P1.
The old vote-readout credit (+delta chosen, -delta/3 others) is the special case pi = uniform.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from nmc.controllers.snn import LIFNet
from nmc.encoding.lidar_events import LidarEventEncoder
from nmc.encoding.spike_encoding import encode_nav_obs_direct

ROOT = Path(__file__).resolve().parents[3]
SNN_V2_DIR = ROOT / "assets" / "snn_v2"


def snn_v2_path(net: int) -> Path:
    return SNN_V2_DIR / f"snn_v2_seed{net}.pt"


def load_snn_v2(path):
    """(LIFNet, checkpoint dict). A fresh network object per call (controllers own theirs)."""
    ck = torch.load(Path(path), weights_only=False)
    net = LIFNet(in_dim=ck["in_dim"], hidden=tuple(ck["hidden"]), n_pops=ck["n_pops"],
                 pop_size=ck["pop_size"], neuron=ck.get("neuron", "lif"),
                 readout=ck.get("readout", "vote"))
    net.load_state_dict(ck["state_dict"])
    net.eval()
    if ck.get("encoding") != "direct" or ck.get("readout") != "membrane" or ck.get("carry"):
        raise ValueError("SNN v2 controllers need a direct-input, membrane-readout, reset checkpoint")
    return net, ck


def pseudo_derivative(v: np.ndarray, slope: float = 25.0) -> np.ndarray:
    """snnTorch fast_sigmoid backward (the trainer's surrogate) at v = u - th."""
    return 1.0 / (slope * np.abs(v) + 1.0) ** 2


class SNNv2Controller:
    """Frozen SNN v2 (the baseline); base class of the plastic ports."""

    record = False          # plastic subclasses set True -> per-tick recordings in act()

    def __init__(self, ckpt_path, seed: int = 0, device: str = "cpu"):
        torch.set_num_threads(1)
        self.net, ck = load_snn_v2(ckpt_path)
        self.ckpt_path = str(ckpt_path)
        self.T = int(ck["tsteps"])
        self.n_pops = int(ck["n_pops"])
        self.events_spec = ck.get("events")
        self.enc = LidarEventEncoder(self.events_spec) if self.events_spec else None
        self.seed = seed
        self.rng = np.random.default_rng(seed)      # not used by the deterministic forward
        self._pending_reset = True
        nl = len(self.net.fc)
        self.n_layers = nl
        self.nh = len(self.net.lif)
        # accounting (same fields as SNNNavController.spike_stats + inputs for energy)
        self.total_spikes = 0.0
        self.total_neuron_steps = 0
        self.n_decisions = 0
        self.layer_spikes = [0.0] * nl
        self.layer_slots = [0] * nl
        self.enc_spikes = 0.0
        self.enc_slots = 0
        self.decision_rates: list[float] = []
        self.input_events = 0            # sigma-delta events (integer counts) emitted
        self.input_event_channels = 0    # nonzero event channels (of 64), summed over decisions
        self.analog_nonzero = 0          # nonzero analog features (of 41), summed
        self.silent_frac_sum = [0.0] * self.nh   # per-decision fraction of silent hidden units
        self.episode_index = 0
        self._last = None

    # ------------------------------------------------------------------ episode handling
    def reset_episode(self) -> None:
        """Episode start: fresh sigma-delta encoder state (idempotent)."""
        if self.enc is not None:
            self.enc.reset()
        self._pending_reset = False
        self._on_episode_start()

    def _on_episode_start(self) -> None:
        pass

    # ------------------------------------------------------------------ input + forward
    def _encode(self, obs) -> np.ndarray:
        if self._pending_reset:
            self.reset_episode()
        r = encode_nav_obs_direct(obs, self.T)                 # (T, 41) constant current
        self.analog_nonzero += int(np.count_nonzero(r[0]))
        if self.enc is not None:
            ev = self.enc.step(obs)
            self.input_events += int(self.enc.last_events.sum() + self.enc.last_lgmd.sum())
            self.input_event_channels += int(np.count_nonzero(ev))
            r = np.concatenate([r, np.repeat(ev[None], self.T, axis=0)], axis=1)
        return r

    def _forward(self, x: torch.Tensor):
        """Same ops/order/dtype as LIFNet._run_membrane (state=None). Returns
        (out_sum, all_spikes, rec) with rec = {"pre": [layer][t] input tensors,
        "v": [hidden layer][t] pre-threshold distances} (None unless self.record)."""
        net = self.net
        nh = self.nh
        states = [cell.init_state() for cell in net.lif] + [0.0]
        rec = {"pre": [[] for _ in range(nh + 1)], "v": [[] for _ in range(nh)]} if self.record else None
        out_sum = 0
        all_spikes = []
        for t in range(x.shape[0]):
            cur = x[t]
            step_spikes = []
            for i in range(nh):
                cell = net.lif[i]
                inp = net.fc[i](cur)
                if rec is not None:
                    mem, a = states[i]
                    rec["pre"][i].append(cur)
                    rec["v"][i].append((cell.beta * mem + inp) - (cell.v_th + cell.beta_adapt * a))
                cur, states[i] = cell.step(inp, states[i])
                step_spikes.append(cur)
            if rec is not None:
                rec["pre"][nh].append(cur)
            states[nh] = net.out_beta * states[nh] + net.fc[nh](cur)
            step_spikes.append(torch.zeros_like(states[nh]))
            out_sum = out_sum + states[nh]
            all_spikes.append(step_spikes)
        return out_sum, all_spikes, rec

    def _account(self, raster, all_spikes) -> None:
        self.enc_spikes += float(raster.sum())
        self.enc_slots += int(raster.size)
        dec_spikes, dec_slots = 0.0, 0
        for step in all_spikes:
            for li, layer_spk in enumerate(step):
                s = float(layer_spk.detach().sum())
                n = layer_spk.numel()
                self.layer_spikes[li] += s
                self.layer_slots[li] += n
                dec_spikes += s
                dec_slots += n
        for li in range(self.nh):
            cnt = torch.stack([st[li] for st in all_spikes]).sum(0)
            self.silent_frac_sum[li] += float((cnt == 0).float().mean())
        self.total_spikes += dec_spikes
        self.total_neuron_steps += dec_slots
        self.decision_rates.append(dec_spikes / max(dec_slots, 1))
        self.n_decisions += 1

    def act(self, obs) -> int:
        r = self._encode(obs)
        x = torch.as_tensor(r).unsqueeze(1)                    # (T, 1, F)
        with torch.no_grad():
            if self.record:
                out_sum, spikes, rec = self._forward(x)
            else:
                out_sum, spikes = self.net(x)                  # the evaluator's exact call
                rec = None
        self._account(r, spikes)
        a = self.net.decode(out_sum)
        self._last = {"obs": np.asarray(obs, dtype=np.float64), "out_sum": out_sum,
                      "spikes": spikes, "rec": rec, "action": a}
        self._after_act()
        return a

    def _after_act(self) -> None:
        pass

    def observe(self, reward: float, next_obs, done: bool) -> None:
        if self._last is not None:
            self._learn(float(reward), next_obs, bool(done))
        if done:
            self._episode_end()
            self._pending_reset = True
            self.episode_index += 1

    def _learn(self, reward, next_obs, done) -> None:
        pass

    def _episode_end(self) -> None:
        pass

    # ------------------------------------------------------------------ diagnostics
    def logits(self) -> np.ndarray:
        """Membrane logits of the last decision (out_sum / T)."""
        return (self._last["out_sum"][0] / self.T).double().numpy()

    def spike_stats(self) -> dict:
        if self.n_decisions == 0:
            return {"spikes_per_decision": 0.0, "firing_rate": 0.0, "enc_rate": 0.0, "layer_rates": []}
        n = self.n_decisions
        return {"spikes_per_decision": self.total_spikes / n,
                "firing_rate": self.total_spikes / max(self.total_neuron_steps, 1),
                "enc_rate": self.enc_spikes / max(self.enc_slots, 1),
                "layer_rates": [s / max(k, 1) for s, k in zip(self.layer_spikes, self.layer_slots)],
                "layer_spikes_per_decision": [s / n for s in self.layer_spikes],
                "silent_frac": [s / n for s in self.silent_frac_sum],
                "input_events_per_decision": self.input_events / n,
                "input_event_channels_per_decision": self.input_event_channels / n,
                "analog_nonzero_per_decision": self.analog_nonzero / n,
                "decision_rates": list(self.decision_rates)}

    def mean_hidden_rate(self) -> float:
        """The evaluator's `rate` column: mean of the hidden layers' per-neuron-tick rates."""
        lr = self.spike_stats()["layer_rates"]
        return float(np.mean(lr[:-1])) if len(lr) > 1 else 0.0

    def weight_norms(self) -> dict:
        return {}


# ====================================================================== TD critic
class _TDCritic:
    """Linear value function on the raw observation, semi-gradient TD(0) (P1's critic)."""

    def __init__(self, lr: float = 0.05, gamma: float = 0.97):
        self.lr, self.gamma = lr, gamma
        self.w, self.b = None, 0.0

    def value(self, s):
        if self.w is None:
            self.w = np.zeros(s.shape[0])
        return float(self.w @ s + self.b)

    def td(self, s, reward, next_obs, done) -> float:
        v_s = self.value(s)
        v_ns = 0.0 if (done or next_obs is None) else self.value(np.asarray(next_obs, dtype=np.float64))
        d = reward + self.gamma * v_ns - v_s
        self.w += self.lr * d * s
        self.b += self.lr * d
        return d

    def reset(self):
        self.w, self.b = None, 0.0


class _PlasticMixin:
    """float64 master copies of the plastic weights, anchor + clipping, torch write-back."""

    def _init_plastic(self, plastic_layers, w_bound_scale):
        nl = self.n_layers
        self.plastic_layers = sorted({int(i) % nl for i in plastic_layers})
        self.W, self.W0, self.wb = {}, {}, {}
        for i in self.plastic_layers:
            w = self.net.fc[i].weight.detach().cpu().numpy().astype(np.float64)
            self.W[i] = w.copy()
            self.W0[i] = w.copy()
            self.wb[i] = w_bound_scale * float(np.abs(w).max())

    def _apply(self, i, dW):
        W = self.W[i]
        W += dW
        if self.anchor > 0.0:
            W += self.anchor * (self.W0[i] - W)
        np.clip(W, -self.wb[i], self.wb[i], out=W)
        with torch.no_grad():
            self.net.fc[i].weight.copy_(torch.as_tensor(W, dtype=self.net.fc[i].weight.dtype))

    def _reset_weights(self):
        for i in self.plastic_layers:
            self.W[i][...] = self.W0[i]
            with torch.no_grad():
                self.net.fc[i].weight.copy_(torch.as_tensor(self.W0[i], dtype=self.net.fc[i].weight.dtype))

    def weight_norms(self) -> dict:
        d = {}
        for i in self.plastic_layers:
            n = float(np.linalg.norm(self.W[i] - self.W0[i]))
            d[f"dW_L{i}"] = n
            d[f"dWrel_L{i}"] = n / max(float(np.linalg.norm(self.W0[i])), 1e-12)
        return d


# ====================================================================== e-prop
class EPropSNNv2(_PlasticMixin, SNNv2Controller):
    record = True

    def __init__(self, ckpt_path, seed: int = 0, eta: float = 0.005, anchor: float = 0.005,
                 gamma: float = 0.97, critic_lr: float = 0.05, plastic_layers=(0, -1),
                 w_bound_scale: float = 2.0, adapt_trace: bool = True,
                 hidden_feedback: str = "pd", eta_layers: dict | None = None,
                 log_updates: bool = False, device: str = "cpu"):
        super().__init__(ckpt_path, seed=seed, device=device)
        if self.net.neuron != "alif":
            raise ValueError("EPropSNNv2 expects ALIF hidden layers")
        if hidden_feedback not in ("pd", "symmetric"):
            raise ValueError(hidden_feedback)
        self.eta, self.anchor = eta, anchor
        self.adapt_trace, self.hidden_feedback = adapt_trace, hidden_feedback
        self.critic = _TDCritic(critic_lr, gamma)
        self._init_plastic(plastic_layers, w_bound_scale)
        # optional per-layer learning rates {layer index (negative ok): eta}; default = eta
        self.eta_l = {l: float(eta) for l in self.plastic_layers}
        for k, v in (eta_layers or {}).items():
            self.eta_l[int(k) % self.n_layers] = float(v)
        self.log_updates = log_updates
        self.update_log: list[dict] = []          # per decision ||dW||_F / ||W0||_F per layer
        cell = self.net.lif[0]
        self.beta, self.rho, self.beta_a = float(cell.beta), float(cell.rho), float(cell.beta_adapt)
        self.beta_o = float(self.net.out_beta)
        T = self.T
        # c_t = (1/T) sum_{t'=t}^{T-1} beta_o^(t'-t): readout-leak weight of tick t
        self.c = np.array([sum(self.beta_o ** (tp - t) for tp in range(t, T)) / T for t in range(T)])
        self.n_learn = 0
        self.td_trace: list[float] = []
        self._elig = None

    def _after_act(self):
        """Eligibilities of the decision just taken (traces start at 0: state reset per decision)."""
        rec = self._last["rec"]
        T, nh = self.T, self.nh
        el = {"psi": {}}
        need_psi = set(l for l in self.plastic_layers if l < nh)
        if self.hidden_feedback == "pd":
            need_psi |= set(range(1, nh)) if any(l < nh - 1 for l in self.plastic_layers) else set()
        for l in range(nh):
            if l in need_psi or l in self.plastic_layers:
                el["psi"][l] = np.stack([pseudo_derivative(rec["v"][l][t][0].double().numpy())
                                         for t in range(T)])          # (T, n_post)
        for l in self.plastic_layers:
            pre = np.stack([rec["pre"][l][t][0].double().numpy() for t in range(T)])   # (T, n_pre)
            if l == nh:                                    # leaky readout: exact eligibility
                zbar = np.zeros(pre.shape[1])
                acc = np.zeros(pre.shape[1])
                for t in range(T):
                    zbar = self.beta_o * zbar + pre[t]
                    acc += zbar
                el[l] = acc / T                            # (n_pre,), same for every output k
                continue
            psi = el["psi"][l]
            n_post, n_pre = psi.shape[1], pre.shape[1]
            zbar = np.zeros(n_pre)
            eps_a = np.zeros((n_post, n_pre))
            per_t = []
            for t in range(T):
                zbar = self.beta * zbar + pre[t]
                h = psi[t][:, None]
                if self.adapt_trace:
                    e_t = h * (zbar[None, :] - self.beta_a * eps_a)
                    eps_a = h * zbar[None, :] + (self.rho - h * self.beta_a) * eps_a
                else:
                    e_t = h * zbar[None, :]
                per_t.append(self.c[t] * e_t)              # readout-leak weighting
            el[l] = per_t                                  # list of (n_post, n_pre)
        self._elig = el

    def _td(self, reward, next_obs, done):
        return self.critic.td(self._last["obs"], reward, next_obs, done)

    def _learn(self, reward, next_obs, done):
        d = self._td(reward, next_obs, done)
        self.n_learn += 1
        self.td_trace.append(d)
        if all(v == 0.0 for v in self.eta_l.values()) and self.anchor == 0.0:
            return
        self._update(d)

    def _update(self, delta):
        nh, T = self.nh, self.T
        y = self.logits()
        p = np.exp(y - y.max()); p /= p.sum()
        onehot = np.zeros_like(p); onehot[self._last["action"]] = 1.0
        L_out = delta * (onehot - p)                                 # (4,)
        Wo = self.W[nh] if nh in self.W else self.net.fc[nh].weight.detach().double().numpy()
        # learning signals per hidden layer, per tick: list over t of (n_l,)
        L = {nh: L_out}
        L_last = Wo.T @ L_out                                        # (n_{nh-1},) time-independent
        L[nh - 1] = [L_last] * T
        for l in range(nh - 2, -1, -1):
            Wn = self.W[l + 1] if (l + 1) in self.W else self.net.fc[l + 1].weight.detach().double().numpy()
            if self.hidden_feedback == "pd":
                L[l] = [Wn.T @ (self._elig["psi"][l + 1][t] * L[l + 1][t]) for t in range(T)]
            else:
                L[l] = [Wn.T @ L[l + 1][t] for t in range(T)]
        dWs = {}
        for l in self.plastic_layers:
            if l == nh:
                dWs[l] = self.eta_l[l] * np.outer(L_out, self._elig[l])
            else:
                dW = np.zeros_like(self.W[l])
                for t in range(T):
                    dW += L[l][t][:, None] * self._elig[l][t]
                dWs[l] = self.eta_l[l] * dW
        if self.log_updates:
            self.update_log.append({l: float(np.linalg.norm(dW) / np.linalg.norm(self.W0[l]))
                                    for l, dW in dWs.items()})
        for l, dW in dWs.items():                  # all signals computed from pre-update weights
            self._apply(l, dW)


class EPropSNNv2ShufTD(EPropSNNv2):
    """Control: same updates but the TD error is a random draw from the last 512 TD errors
    (magnitudes kept, timing/state association destroyed); the critic learns normally."""

    def __init__(self, *a, shuffle_buf: int = 512, shuffle_seed: int = 12345, **kw):
        super().__init__(*a, **kw)
        self._buf: list[float] = []
        self._buf_n = shuffle_buf
        self._srng = np.random.default_rng(shuffle_seed)

    def _td(self, reward, next_obs, done):
        d = super()._td(reward, next_obs, done)
        self._buf.append(d)
        self._buf = self._buf[-self._buf_n:]
        return float(self._buf[self._srng.integers(len(self._buf))])


class EPropSNNv2EpReset(EPropSNNv2):
    """Control: plastic weights and the critic are reset at every episode end (eligibility
    traces are per decision anyway). weight_norms() also reports the norms reached just
    before the last reset (keys pre_reset_*)."""

    def _episode_end(self):
        self._pre_reset = super().weight_norms()
        self._reset_weights()
        self.critic.reset()

    def weight_norms(self) -> dict:
        d = super().weight_norms()
        d.update({f"pre_reset_{k}": v for k, v in getattr(self, "_pre_reset", {}).items()})
        return d


# ====================================================================== R-STDP
class RSTDPSNNv2(_PlasticMixin, SNNv2Controller):
    """Reward-modulated STDP (nmc.plasticity.stdp.STDPLearner, the FPGA golden reference)
    with the TD third factor, input layer + readout plastic, anchor -- P1's R-STDP recipe.

    Port notes. Layer-0 presynaptic activity is the analog direct input + event channels
    (graded, constant over the T ticks; the STDP pre-trace integrates the graded value).
    The readout is non-spiking, so its post-synaptic 'spike' is the CHOSEN action's output
    unit at every tick of the decision (the analogue of the chosen vote population firing)."""
    record = True

    def __init__(self, ckpt_path, seed: int = 0, eta: float = 0.05, tau_e_ms: float = 200.0,
                 anchor: float = 0.005, gamma: float = 0.97, critic_lr: float = 0.05,
                 plastic_layers=(0, -1), w_bound_scale: float = 2.0, device: str = "cpu"):
        import dataclasses
        from nmc.plasticity.stdp import STDPConfig, STDPLearner
        super().__init__(ckpt_path, seed=seed, device=device)
        self.anchor = anchor
        self.critic = _TDCritic(critic_lr, gamma)
        self._init_plastic(plastic_layers, w_bound_scale)
        base = STDPConfig(reward_modulated=True, eta=eta, tau_e_ms=tau_e_ms)
        self.learner = {}
        for i in self.plastic_layers:
            cfg = dataclasses.replace(base, w_min=-self.wb[i], w_max=self.wb[i])
            self.learner[i] = STDPLearner(n_pre=self.W[i].shape[1], n_post=self.W[i].shape[0], cfg=cfg)
        self.n_learn = 0

    def _learn(self, reward, next_obs, done):
        d = self.critic.td(self._last["obs"], reward, next_obs, done)
        self.n_learn += 1
        rec, spikes, nh = self._last["rec"], self._last["spikes"], self.nh
        for i in self.plastic_layers:
            W, lr = self.W[i], self.learner[i]
            for t in range(self.T):
                pre = rec["pre"][i][t][0].double().numpy()
                if i == nh:
                    post = np.zeros(W.shape[0]); post[self._last["action"]] = 1.0
                else:
                    post = spikes[t][i][0].double().numpy()
                lr.step(W, pre, post, reward=0.0)                       # accumulate eligibility
            lr.step(W, np.zeros(W.shape[1]), np.zeros(W.shape[0]), reward=d)   # consolidate
            self._apply(i, np.zeros_like(W))                            # anchor + clip + write back


# ====================================================================== threshold adaptation
def calib_path(ckpt_path) -> Path:
    p = Path(ckpt_path)
    return p.with_name(p.stem + "_calib.npz")


class ThreshAdaptSNNv2(SNNv2Controller):
    """M14 homeostatic per-neuron ALIF threshold adaptation, ported to SNN v2 (weights frozen).
    Same rule and defaults as nmc.controllers.thresh_adapt (sigma_floor = 1/T); the clean
    target rates r*, sigma* are stored source statistics of THIS network
    (<ckpt>_calib.npz, written by scripts/p2_freeze_snn_v2.py --calib from fault-free T2
    training-set episodes)."""

    def __init__(self, ckpt_path, seed: int = 0, layers=(0, 1), alpha: float = 2.0 ** -3,
                 eta: float = 2.0 ** -8, lam: float = 2.0 ** -8, dmax: float = 2.0 ** -2,
                 z_clip: float = 3.0, sigma_floor: float | None = None, device: str = "cpu"):
        super().__init__(ckpt_path, seed=seed, device=device)
        self.layers = sorted({int(l) % self.nh for l in layers})
        self.alpha, self.eta, self.lam, self.dmax, self.z_clip = alpha, eta, lam, dmax, z_clip
        self.sigma_floor = sigma_floor if sigma_floor is not None else 1.0 / self.T
        cz = np.load(calib_path(ckpt_path))
        self.r_star = {l: cz[f"r_star_L{l}"].astype(np.float64) for l in self.layers}
        self.sigma = {l: np.maximum(cz[f"sigma_L{l}"].astype(np.float64), self.sigma_floor)
                      for l in self.layers}
        self.rbar = {l: self.r_star[l].copy() for l in self.layers}
        self.v0 = {l: float(self.net.lif[l].v_th) for l in self.layers}
        self.dth = {l: np.zeros_like(self.r_star[l]) for l in self.layers}
        self.n_updates = 0
        self._set_thresholds()

    def _set_thresholds(self):
        for l in self.layers:
            self.net.lif[l].v_th = torch.as_tensor(self.v0[l] + self.dth[l], dtype=torch.float32)

    def _learn(self, reward, next_obs, done):
        spikes = self._last["spikes"]
        for l in self.layers:
            r = torch.stack([s[l][0] for s in spikes]).sum(0).double().numpy() / self.T
            self.rbar[l] += self.alpha * (r - self.rbar[l])
            z = np.clip((self.rbar[l] - self.r_star[l]) / self.sigma[l], -self.z_clip, self.z_clip)
            self.dth[l] = np.clip((1.0 - self.lam) * self.dth[l] + self.eta * z, -self.dmax, self.dmax)
        self._set_thresholds()
        self.n_updates += 1

    def weight_norms(self) -> dict:
        d = {}
        for l in self.layers:
            d[f"dth_l2_L{l}"] = float(np.linalg.norm(self.dth[l]))
            d[f"dth_absmean_L{l}"] = float(np.abs(self.dth[l]).mean())
            d[f"frac_saturated_L{l}"] = float(np.mean(np.abs(self.dth[l]) >= self.dmax - 1e-12))
        return d


class ThreshAdaptSNNv2EpReset(ThreshAdaptSNNv2):
    """Control (archive/P3_adaptation): as ThreshAdaptSNNv2, but the threshold shifts and the
    running rate estimates are reset to their initial values (dth = 0, rbar = r*) at every
    episode end -> no memory across episodes. weight_norms() also reports the values reached
    just before the last reset (keys pre_reset_*)."""

    def _episode_end(self):
        self._pre_reset = super().weight_norms()
        for l in self.layers:
            self.rbar[l] = self.r_star[l].copy()
            self.dth[l] = np.zeros_like(self.r_star[l])
        self._set_thresholds()

    def weight_norms(self) -> dict:
        d = super().weight_norms()
        d.update({f"pre_reset_{k}": v for k, v in getattr(self, "_pre_reset", {}).items()})
        return d


class ThreshAdaptSNNv2ShufNeuron(ThreshAdaptSNNv2):
    """Control (archive/P3_adaptation): the M14 rule runs unchanged, but the threshold shift
    computed for neuron j is applied to neuron perm(j) (one fixed random permutation per layer,
    drawn from `shuffle_seed`). Same magnitudes, same timing and the same coupling to overall
    activity; the neuron-specific homeostatic mapping is destroyed (the threshold analogue of
    e-prop's TD-shuffle)."""

    def __init__(self, *a, shuffle_seed: int = 12345, **kw):
        rng = np.random.default_rng(shuffle_seed)
        self._perm = None
        self._perm_rng = rng
        super().__init__(*a, **kw)

    def _set_thresholds(self):
        if self._perm is None:
            self._perm = {l: self._perm_rng.permutation(self.r_star[l].shape[0]) for l in self.layers}
        for l in self.layers:
            shifted = np.empty_like(self.dth[l])
            shifted[self._perm[l]] = self.dth[l]
            self.net.lif[l].v_th = torch.as_tensor(self.v0[l] + shifted, dtype=torch.float32)


CONTROLLERS = {
    "Frozen SNNv2": SNNv2Controller,
    "ThreshAdapt epreset SNNv2": ThreshAdaptSNNv2EpReset,
    "ThreshAdapt shufneuron SNNv2": ThreshAdaptSNNv2ShufNeuron,
    "e-prop SNNv2": EPropSNNv2,
    "e-prop shufTD SNNv2": EPropSNNv2ShufTD,
    "e-prop epreset SNNv2": EPropSNNv2EpReset,
    "R-STDP SNNv2": RSTDPSNNv2,
    "ThreshAdapt SNNv2": ThreshAdaptSNNv2,
}



# ====================================================================== S4' (additive, archive/S4_homeostatic_gate)
class ThreshAdaptGatedSNNv2(ThreshAdaptSNNv2):
    """S4': ThreshAdapt with an efference-copy (motor-asymmetry) gate -- a third factor that
    freezes, then reverses, the threshold drift while the controller is persistently steering
    to one side (archive/S4_homeostatic_gate/README.md: design, diagnosis, pre-registration).

    Diagnosis (screening units): under steer_bias the frozen net compensates the drift with a
    sustained one-sided turn command; homeostasis treats the persistent corrective drive (heading
    error / one-sided obstacle channels) as an anomaly and normalises it away, so the adapted net
    goes forward where the unadapted one would turn. The gate's local signal is the controller's
    OWN action history (an efference copy, no privileged information):
        u(n) = +1 (left), -1 (right), 0 (forward / brake)
        s   <- s + gate_beta * (u(n) - s)                        reset to 0 at every episode start
        c(n) = gate_gain * clip((|s| - gate_lo) / (gate_hi - gate_lo), 0, 1)
        m(n) = 1 - c(n)                                          (three-factor modulator)
        dth  <- clip((1 - lam) dth + eta * m(n) * z, +-dmax)     (M14 update, gated)
        dth  <- dth * (1 - gate_rev * c(n))                      (reverse: fast leak toward 0)
    gate_gain = 0 -> exactly ThreshAdaptSNNv2 (the parent's update is called; checked bit-identical).
    The rate EMA rbar keeps tracking in all cases (only the threshold drift is gated).
    """

    def __init__(self, ckpt_path, seed: int = 0, gate_gain: float = 1.0,
                 gate_beta: float = 2.0 ** -6, gate_lo: float = 0.3, gate_hi: float = 0.5,
                 gate_rev: float = 2.0 ** -5, **kw):
        for nm, v in (("gate_gain", gate_gain), ("gate_beta", gate_beta), ("gate_lo", gate_lo),
                      ("gate_hi", gate_hi), ("gate_rev", gate_rev)):
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                raise TypeError(f"{nm} must be a number, got {v!r} ({type(v).__name__})")
        if not (0.0 <= gate_gain <= 1.0 and 0.0 < gate_beta <= 1.0 and 0.0 <= gate_rev <= 1.0
                and 0.0 <= gate_lo < gate_hi):
            raise ValueError("bad gate parameters")
        self.gate_gain, self.gate_beta = float(gate_gain), float(gate_beta)
        self.gate_lo, self.gate_hi, self.gate_rev = float(gate_lo), float(gate_hi), float(gate_rev)
        self.s_motor = 0.0
        self._g_n = 0
        self._g_msum = 0.0
        self._g_closed = 0
        super().__init__(ckpt_path, seed=seed, **kw)

    def _on_episode_start(self) -> None:
        self.s_motor = 0.0
        self._g_n, self._g_msum, self._g_closed = 0, 0.0, 0

    def _learn(self, reward, next_obs, done):
        if self.gate_gain == 0.0:
            return super()._learn(reward, next_obs, done)       # bit-identical to ThreshAdapt
        a = int(self._last["action"])
        u = 1.0 if a == 1 else (-1.0 if a == 2 else 0.0)
        self.s_motor += self.gate_beta * (u - self.s_motor)
        c = self.gate_gain * min(1.0, max(0.0, (abs(self.s_motor) - self.gate_lo)
                                          / (self.gate_hi - self.gate_lo)))
        m = 1.0 - c
        spikes = self._last["spikes"]
        for l in self.layers:
            r = torch.stack([s[l][0] for s in spikes]).sum(0).double().numpy() / self.T
            self.rbar[l] += self.alpha * (r - self.rbar[l])
            z = np.clip((self.rbar[l] - self.r_star[l]) / self.sigma[l], -self.z_clip, self.z_clip)
            self.dth[l] = np.clip((1.0 - self.lam) * self.dth[l] + self.eta * m * z, -self.dmax, self.dmax)
            if c > 0.0:
                self.dth[l] = self.dth[l] * (1.0 - self.gate_rev * c)
        self._set_thresholds()
        self.n_updates += 1
        self._g_n += 1
        self._g_msum += m
        self._g_closed += int(m < 0.5)

    def weight_norms(self) -> dict:
        d = super().weight_norms()
        n = max(self._g_n, 1)
        d.update({"gate_m_mean": self._g_msum / n, "gate_closed_frac": self._g_closed / n,
                  "s_motor_end": self.s_motor})
        return d


class FrozenSNNv2ASD(SNNv2Controller):
    """S4' encoder arm: frozen SNN v2 with the ADAPTIVE-threshold sigma-delta LiDAR encoder
    (nmc.encoding.adaptive_sd.AdaptiveSDEncoder: per-ray threshold rises x a per emitted event,
    relaxes back to theta0 with rate lam_theta, capped at theta_max_mult * theta0; spike-count
    output unchanged). a = 1 -> thresholds fixed at theta0 -> bit-identical to Frozen SNNv2
    (checked). weight_norms() reports per-episode input events per decision and mean theta/theta0."""

    def __init__(self, ckpt_path, seed: int = 0, a: float = 2.0 ** 0.125,
                 lam_theta: float = 2.0 ** -4, theta_max_mult: float = 4.0, device: str = "cpu"):
        from nmc.encoding.adaptive_sd import AdaptiveSDEncoder
        for nm, v in (("a", a), ("lam_theta", lam_theta), ("theta_max_mult", theta_max_mult)):
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                raise TypeError(f"{nm} must be a number, got {v!r}")
        super().__init__(ckpt_path, seed=seed, device=device)
        if self.enc is None:
            raise ValueError("checkpoint has no event encoder")
        self.enc = AdaptiveSDEncoder(self.events_spec, a=float(a), lam_theta=float(lam_theta),
                                     theta_max_mult=float(theta_max_mult))
        self._ev0, self._nd0 = 0, 0

    def _on_episode_start(self) -> None:
        self._ev0, self._nd0 = self.input_events, self.n_decisions

    def weight_norms(self) -> dict:
        nd = max(self.n_decisions - self._nd0, 1)
        return {"input_events_per_decision": (self.input_events - self._ev0) / nd,
                "theta_rel_mean": self.enc.theta_sum / max(self.enc.n_steps, 1)}


CONTROLLERS.update({
    "ThreshAdapt gated SNNv2": ThreshAdaptGatedSNNv2,
    "Frozen ASD SNNv2": FrozenSNNv2ASD,
})


def build_controller(name: str, ckpt_path, seed: int = 0, **params):
    if name not in CONTROLLERS:
        raise ValueError(f"unknown controller {name!r}; one of {sorted(CONTROLLERS)}")
    return CONTROLLERS[name](ckpt_path, seed=seed, **params)
