"""M10 -- SNN navigator with a META-LEARNED three-factor plasticity rule.

Motivation (review R1): hand-designed R-STDP and e-prop gave no significant online
recovery across six shift types, while an offline-retrained network recovers ~3/4 of
the loss (ceiling test). Every 2024-2026 online-adaptation success in the literature
uses a rule whose coefficients are META-LEARNED across a distribution of perturbations
(FireFly-P 2026, Hebbian Attractor Networks 2026, Najarro & Risi 2020, SMA 2023). This
controller exposes such a rule with a small, shared parameter vector theta so an outer
evolution strategy (scripts/m10_meta_es.py) can optimise it.

Rule, per plastic layer l (input 73->512 and readout 512->64, as R-STDP in M4/M5):
  traces      x_pre(t) = lam_tr * x_pre(t-1) + s_pre(t)      (same for post)
  Hebbian     H = a * sum_t s_post(t) x_pre(t)^T        (pre-before-post, LTP-like)
                + b * sum_t x_post(t) s_pre(t)^T        (post-before-pre, LTD-like)
                + c * 1 n_pre^T     (presynaptic-activity term, n = spike counts)
                + d * n_post 1^T    (postsynaptic-activity term)
  eligibility E <- lam_e * E + H / T                    (persists across decisions)
  modulator   m = tanh(g0 + g_r * r + g_d * (r - r_bar))  r_bar = EMA of reward
  update      W <- W + eta * m * E + kappa * (W0 - W),   clipped to +/-2 max|W0|
This is the ABCD family (Najarro & Risi; FireFly-P) with an eligibility trace and a
learned neuromodulator; R-STDP is the special case a=1, b=-1, c=d=0, g=(0,0,1).
With eta = 0 the controller is exactly the frozen SNN.

theta layout (PARAM_NAMES): per-layer [a, b, c, d, log10_eta, logit_lam_e, log10_kappa,
g0, g_r, g_d] for each plastic layer, then one shared logit_lam_tr. 21 numbers.

M14 controls (all OFF by default; defaults reproduce the M10 controller exactly):
  eta_scale    multiplies every layer's eta. eta_scale=0 -> "Meta SNN eta0": the
               meta-learned theta is loaded but no weight ever moves (identical to
               frozen=True, i.e. the M10 ES "frozen (eta=0)" reference).
  mod_shuffle  "perm": the reward entering the modulator (and r_bar) is replaced by a
               uniformly drawn sample of the last `shuffle_buf` rewards -- same marginal
               reward distribution, temporal alignment with the eligibility destroyed.
               "sign": the current reward with a random sign. -> "Meta SNN shufmod".
               Uses its own RNG, so the encoder spike rasters are unchanged.
  log_weights  append ||W - W0||_F (absolute and relative to ||W0||_F) of every plastic
               layer to self.weight_log at the end of every episode.
"""
from __future__ import annotations

from collections import deque

import numpy as np
import torch

from nmc.controllers.snn import LIFNet, SNNNavController

LAYER_KEYS = ["a", "b", "c", "d", "log10_eta", "logit_lam_e", "log10_kappa", "g0", "g_r", "g_d"]


def param_names(n_layers: int = 2) -> list[str]:
    names = [f"L{l}.{k}" for l in range(n_layers) for k in LAYER_KEYS]
    return names + ["logit_lam_tr"]


def default_theta(n_layers: int = 2) -> np.ndarray:
    """R-STDP-like starting point: LTP - LTD, RPE modulator, small eta, mild anchor."""
    per = [1.0, -1.0, 0.0, 0.0, -3.0, 2.0, -3.0, 0.0, 0.0, 1.0]
    return np.array(per * n_layers + [0.0], dtype=np.float64)


def _sig(x):
    return 1.0 / (1.0 + np.exp(-x))


class MetaPlasticSNNController(SNNNavController):
    def __init__(self, net: LIFNet, theta: np.ndarray, n_steps: int = 20, seed: int = 0,
                 plastic_layers=(0, -1), rbar_alpha: float = 0.05, frozen: bool = False,
                 eta_scale: float = 1.0, mod_shuffle: str | None = None,
                 shuffle_buf: int = 512, log_weights: bool = False):
        super().__init__(net, n_steps=n_steps, plasticity_enabled=False, seed=seed)
        if mod_shuffle not in (None, "perm", "sign"):
            raise ValueError(mod_shuffle)
        if eta_scale == 0.0:      # eta = 0: weights can never move -> exact frozen path
            frozen = True
        n = len(net.fc)
        self.pl = [i % n for i in plastic_layers]
        self.theta = np.asarray(theta, dtype=np.float64)
        self.frozen = frozen
        self.lam_tr = float(_sig(self.theta[-1]))
        self.L = []
        for k, i in enumerate(self.pl):
            p = dict(zip(LAYER_KEYS, self.theta[k * len(LAYER_KEYS):(k + 1) * len(LAYER_KEYS)]))
            W0 = net.fc[i].weight.detach().cpu().numpy().astype(np.float32).copy()
            self.L.append({
                "i": i, "W": W0.copy(), "W0": W0, "E": np.zeros_like(W0),
                "bound": 2.0 * float(np.abs(W0).max()),
                "a": p["a"], "b": p["b"], "c": p["c"], "d": p["d"],
                "eta": eta_scale * 10.0 ** p["log10_eta"], "lam_e": float(_sig(p["logit_lam_e"])),
                "kappa": min(10.0 ** p["log10_kappa"], 1.0),
                "g0": p["g0"], "g_r": p["g_r"], "g_d": p["g_d"],
            })
        self.r_bar = 0.0
        self.rbar_alpha = rbar_alpha
        self._win = None
        self.max_dw = 0.0
        self.mod_shuffle = mod_shuffle
        self._rbuf = deque(maxlen=shuffle_buf)
        self._shuf_rng = np.random.default_rng([seed, 0x5F])   # separate from encoder RNG
        self.log_weights = log_weights
        self.weight_log: list[dict] = []
        self._ep = 0
        self._ep_steps = 0

    # ---- forward: run the net once, keep per-tick spikes of the plastic layers ----
    def act(self, obs) -> int:
        from nmc.encoding.spike_encoding import encode_nav_obs
        raster = encode_nav_obs(obs, self.n_steps, rng=self.rng)
        x_seq = torch.as_tensor(raster, device=self.device).unsqueeze(1)
        with torch.no_grad():
            out_sum, all_spikes = self.net(x_seq)
        self._account(raster, all_spikes)
        if not self.frozen:
            win = {}
            for k, L in enumerate(self.L):
                i = L["i"]
                pre = (raster if i == 0 else
                       np.stack([s[i - 1][0].numpy() for s in all_spikes]))
                post = np.stack([s[i][0].numpy() for s in all_spikes])
                win[k] = (pre.astype(np.float32), post.astype(np.float32))
            self._win = win
        return self.net.decode(out_sum)

    def _traces(self, s: np.ndarray) -> np.ndarray:
        x = np.empty_like(s)
        acc = np.zeros(s.shape[1], dtype=np.float32)
        lam = self.lam_tr
        for t in range(s.shape[0]):
            acc = lam * acc + s[t]
            x[t] = acc
        return x

    # ---- plasticity: eligibility + neuromodulated consolidation ----
    def _shuffled(self, reward: float) -> float:
        if self.mod_shuffle == "perm":
            self._rbuf.append(reward)
            return float(self._rbuf[int(self._shuf_rng.integers(len(self._rbuf)))])
        return float(reward) * (1.0 if self._shuf_rng.random() < 0.5 else -1.0)

    def observe(self, reward: float, next_obs, done: bool):
        if self.log_weights:
            self._ep_steps += 1
        self._observe(reward, next_obs, done)
        if self.log_weights and done:
            self.weight_log.append({"ep": self._ep, "steps": self._ep_steps, **self.weight_norms()})
            self._ep += 1
            self._ep_steps = 0

    def weight_norms(self) -> dict:
        """||W - W0||_F per plastic layer, absolute and relative to ||W0||_F."""
        d = {}
        for L in self.L:
            n = float(np.linalg.norm(L["W"] - L["W0"]))
            d[f"dW_L{L['i']}"] = n
            d[f"dWrel_L{L['i']}"] = n / max(float(np.linalg.norm(L["W0"])), 1e-12)
        return d

    def _observe(self, reward: float, next_obs, done: bool):
        if self.frozen or self._win is None:
            return
        if self.mod_shuffle is not None:
            reward = self._shuffled(reward)
        delta = reward - self.r_bar
        self.r_bar += self.rbar_alpha * (reward - self.r_bar)
        T = float(self.n_steps)
        for k, L in enumerate(self.L):
            pre, post = self._win[k]
            if post.any() or pre.any():
                xpre, xpost = self._traces(pre), self._traces(post)
                H = (L["a"] * (post.T @ xpre) + L["b"] * (xpost.T @ pre)
                     + L["c"] * pre.sum(0)[None, :] + L["d"] * post.sum(0)[:, None])
                L["E"] *= L["lam_e"]
                L["E"] += H / T
            else:
                L["E"] *= L["lam_e"]
            m = np.tanh(L["g0"] + L["g_r"] * reward + L["g_d"] * delta)
            dW = (L["eta"] * m) * L["E"] + L["kappa"] * (L["W0"] - L["W"])
            L["W"] += dW
            np.clip(L["W"], -L["bound"], L["bound"], out=L["W"])
            self.max_dw = max(self.max_dw, float(np.abs(dW).max()))
            with torch.no_grad():
                self.net.fc[L["i"]].weight.copy_(torch.from_numpy(L["W"]))
        self._win = None
        if done:  # eligibility does not carry across episode boundaries
            for L in self.L:
                L["E"][:] = 0.0

    def drift(self) -> float:
        """Relative weight change from the pretrained anchor (diagnostic)."""
        num = sum(float(np.linalg.norm(L["W"] - L["W0"])) for L in self.L)
        den = sum(float(np.linalg.norm(L["W0"])) for L in self.L)
        return num / max(den, 1e-12)


def load_net(ckpt_path: str):
    ck = torch.load(ckpt_path, weights_only=True)
    net = LIFNet(in_dim=ck["in_dim"], hidden=tuple(ck["hidden"]), n_pops=ck["n_pops"],
                 pop_size=ck["pop_size"], neuron=ck.get("neuron", "lif"))
    net.load_state_dict(ck["state_dict"])
    net.eval()
    return net, ck["tsteps"]
