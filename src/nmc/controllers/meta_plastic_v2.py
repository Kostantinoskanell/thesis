"""E7 / M10 on SNN v2: the meta-learned ABCD three-factor rule of nmc.controllers.meta_plastic,
ported to the SNN v2 architecture (archive/E7_heldout_family/). Additive module; nothing else changed.

Rule (identical in form and theta layout to MetaPlasticSNNController, 21 numbers):
  per plastic layer l (default: input layer fc[0] 105->512 and readout fc[-1] 512->4)
    traces      x(t) = lam_tr x(t-1) + s(t)   (pre and post, reset at every decision because the
                SNN v2 state is reset per decision)
    Hebbian     H = a post^T x_pre + b x_post^T pre + c 1 n_pre^T + d n_post 1^T   (sums over the T ticks)
    eligibility E <- lam_e E + H / T                (persists across decisions, zeroed at episode end)
    modulator   m = tanh(g0 + g_r r + g_d (r - r_bar)),  r_bar = EMA(r, 0.05)
    update      W <- clip(W + eta m E + kappa (W0 - W), +-2 max|W0|)
Port conventions (as the SNN v2 R-STDP port, nmc.controllers.snn_v2.RSTDPSNNv2):
  * layer 0 presynaptic activity = the graded direct input + sigma-delta event channels (constant over
    the T ticks); postsynaptic = hidden-1 spikes;
  * the readout is non-spiking: its 'postsynaptic spike' is the CHOSEN action's unit at every tick;
    presynaptic = last hidden layer spikes.
frozen=True or eta_scale=0 -> no weight is ever written -> exactly the frozen forward path of
SNNv2Controller (the plastic forward re-implements LIFNet._run_membrane op for op; checked
bit-identical by scripts/e7_verify.py).
"""
from __future__ import annotations

import numpy as np
import torch

from nmc.controllers.meta_plastic import LAYER_KEYS, default_theta, param_names  # noqa: F401
from nmc.controllers.snn_v2 import SNNv2Controller


def _sig(x):
    return 1.0 / (1.0 + np.exp(-x))


class MetaPlasticSNNv2(SNNv2Controller):
    record = True

    def __init__(self, ckpt_path, seed: int = 0, theta=None, plastic_layers=(0, -1),
                 rbar_alpha: float = 0.05, frozen: bool = False, eta_scale: float = 1.0,
                 mod_shuffle: str | None = None, shuffle_buf: int = 512, device: str = "cpu"):
        if isinstance(frozen, str) or not isinstance(frozen, bool):
            raise TypeError(f"frozen must be bool, got {frozen!r}")
        if mod_shuffle not in (None, "perm"):
            raise ValueError(mod_shuffle)
        super().__init__(ckpt_path, seed=seed, device=device)
        if theta is None:
            raise ValueError("theta (21 numbers) is required")
        self.theta = np.asarray(theta, dtype=np.float64)
        if self.theta.shape != (len(param_names()),):
            raise ValueError(f"theta must have {len(param_names())} entries")
        if float(eta_scale) == 0.0:
            frozen = True
        self.frozen = frozen
        self.record = not frozen
        self.lam_tr = float(_sig(self.theta[-1]))
        nl = self.n_layers
        self.L = []
        for k, i in enumerate(sorted({int(j) % nl for j in plastic_layers})):
            p = dict(zip(LAYER_KEYS, self.theta[k * len(LAYER_KEYS):(k + 1) * len(LAYER_KEYS)]))
            W0 = self.net.fc[i].weight.detach().cpu().numpy().astype(np.float32).copy()
            self.L.append({"i": i, "W": W0.copy(), "W0": W0, "E": np.zeros_like(W0),
                           "bound": 2.0 * float(np.abs(W0).max()),
                           "a": p["a"], "b": p["b"], "c": p["c"], "d": p["d"],
                           "eta": float(eta_scale) * 10.0 ** p["log10_eta"],
                           "lam_e": float(_sig(p["logit_lam_e"])),
                           "kappa": min(10.0 ** p["log10_kappa"], 1.0),
                           "g0": p["g0"], "g_r": p["g_r"], "g_d": p["g_d"]})
        self.rbar_alpha = rbar_alpha
        self.r_bar = 0.0
        self.mod_shuffle = mod_shuffle
        self._rbuf = []
        self._shuf_buf = int(shuffle_buf)
        self._shuf_rng = np.random.default_rng([int(seed), 0x5F])
        self.max_dw = 0.0

    def _traces(self, s):
        x = np.empty_like(s)
        acc = np.zeros(s.shape[1], dtype=np.float32)
        for t in range(s.shape[0]):
            acc = self.lam_tr * acc + s[t]
            x[t] = acc
        return x

    def _learn(self, reward, next_obs, done):
        if self.frozen:
            return
        if self.mod_shuffle == "perm":       # control: temporal alignment of reward destroyed
            self._rbuf.append(reward)
            if len(self._rbuf) > self._shuf_buf:
                self._rbuf.pop(0)
            reward = float(self._rbuf[int(self._shuf_rng.integers(len(self._rbuf)))])
        rec, spikes, nh = self._last["rec"], self._last["spikes"], self.nh
        delta = reward - self.r_bar
        self.r_bar += self.rbar_alpha * (reward - self.r_bar)
        T = float(self.T)
        for L in self.L:
            i = L["i"]
            pre = np.stack([rec["pre"][i][t][0].numpy() for t in range(self.T)]).astype(np.float32)
            if i == nh:
                post = np.zeros((self.T, L["W"].shape[0]), np.float32)
                post[:, int(self._last["action"])] = 1.0
            else:
                post = np.stack([spikes[t][i][0].numpy() for t in range(self.T)]).astype(np.float32)
            L["E"] *= L["lam_e"]
            if post.any() or pre.any():
                xpre, xpost = self._traces(pre), self._traces(post)
                H = (L["a"] * (post.T @ xpre) + L["b"] * (xpost.T @ pre)
                     + L["c"] * pre.sum(0)[None, :] + L["d"] * post.sum(0)[:, None])
                L["E"] += (H / T).astype(np.float32)
            m = np.tanh(L["g0"] + L["g_r"] * reward + L["g_d"] * delta)
            dW = (L["eta"] * m) * L["E"] + L["kappa"] * (L["W0"] - L["W"])
            L["W"] += dW.astype(np.float32)
            np.clip(L["W"], -L["bound"], L["bound"], out=L["W"])
            self.max_dw = max(self.max_dw, float(np.abs(dW).max()))
            with torch.no_grad():
                self.net.fc[i].weight.copy_(torch.from_numpy(L["W"]))
        if done:
            for L in self.L:
                L["E"][:] = 0.0

    def drift(self) -> float:
        num = sum(float(np.linalg.norm(L["W"] - L["W0"])) for L in self.L)
        den = sum(float(np.linalg.norm(L["W0"])) for L in self.L)
        return num / max(den, 1e-12)

    def weight_norms(self) -> dict:
        d = {"drift": self.drift(), "max_dw": self.max_dw}
        for L in self.L:
            d[f"dWrel_L{L['i']}"] = float(np.linalg.norm(L["W"] - L["W0"])) / max(
                float(np.linalg.norm(L["W0"])), 1e-12)
        return d


def register():
    """Add the E7 arms to snn_v2.CONTROLLERS in THIS process (no shared file edited)."""
    from nmc.controllers import snn_v2
    snn_v2.CONTROLLERS.setdefault("Meta SNNv2", MetaPlasticSNNv2)
