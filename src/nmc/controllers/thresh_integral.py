"""S5 (archive/S5_integral_threshold) -- task-signed integral threshold term on top of the D30-gated
ThreshAdapt (proposal D34(e), IWTA-style; Stroobants et al. 2023).

ADDITIVE: a new module; nothing in snn_v2.py / thresh_adapt.py is modified. Importing this module
registers the new controller names in nmc.controllers.snn_v2.CONTROLLERS (so build_controller and
scripts/p2_runner.run_task can build them); existing names and defaults are untouched.

Rule (per decision n, after the parent's gated M14 update; s, c are the D30 efference-copy signals):
    s  <- s + beta (u - s)            u = +1 left / -1 right / 0 otherwise (parent, reset per episode)
    c  = clip((|s| - lo) / (hi - lo), 0, 1)                         (parent's gate closure)
    d  = sign(s) * c                                                 task-signed closure in [-1, 1]
    I_l <- clip((1 - lam_i) I_l + eta_i * d * k_l, +-i_max)          per neuron, layers 0 and 1
    theta_l = v0 + dth_l (gated homeostasis) + I_l
k_l (|k| <= 1) is the neuron's steering loading, fixed per net from screening data:
    k_j  ∝  E_obs[ d(vote_left - vote_right) / d theta_j ]   (surrogate gradient of the frozen net)
so the step I += eta_i d k moves the (left - right) vote in the direction of the persistent steering
the controller is already producing (an adaptive trim, i.e. integral action on the controller's own
command). I is carried across episodes (leak only), s is reset per episode (as in D30).

Control "sign-shuffled" (k_sign = "shuffled"): k_j -> |k_j| * sigma_j with one fixed random sign
sigma_j = +-1 per neuron (seed `shuffle_seed`): same magnitudes, timing and drive, task sign destroyed.

eta_i = 0 -> exactly ThreshAdaptGatedSNNv2 (I stays 0; checked bit-identical in the archive).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from nmc.controllers.snn_v2 import CONTROLLERS, SNNv2Controller, ThreshAdaptGatedSNNv2

ROOT = Path(__file__).resolve().parents[3]
LOADING_DIR = ROOT / "archive" / "S5_integral_threshold" / "loadings"


def loading_path(ckpt_path) -> Path:
    """Loadings file for a SNN v2 checkpoint (net index parsed from the checkpoint name)."""
    return LOADING_DIR / f"{Path(str(ckpt_path)).stem}_loading.npz"


class ThreshIntegralSNNv2(ThreshAdaptGatedSNNv2):
    def __init__(self, ckpt_path, seed: int = 0, eta_i: float = 2.0 ** -9, lam_i: float = 2.0 ** -8,
                 i_max: float = 2.0 ** -3, k_sign: str = "true", shuffle_seed: int = 4242,
                 loading_file: str | None = None, **kw):
        for nm, v in (("eta_i", eta_i), ("lam_i", lam_i), ("i_max", i_max)):
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                raise TypeError(f"{nm} must be a number, got {v!r} ({type(v).__name__})")
        if k_sign not in ("true", "shuffled"):
            raise ValueError(f"k_sign must be 'true' or 'shuffled', got {k_sign!r}")
        if not (eta_i >= 0.0 and 0.0 <= lam_i <= 1.0 and i_max >= 0.0):
            raise ValueError("bad integral parameters")
        self.eta_i, self.lam_i, self.i_max = float(eta_i), float(lam_i), float(i_max)
        self.k_sign = k_sign
        self.I = None
        super().__init__(ckpt_path, seed=seed, **kw)
        lf = Path(loading_file) if loading_file else loading_path(ckpt_path)
        z = np.load(lf)
        self.k = {l: z[f"k_L{l}"].astype(np.float64) for l in self.layers}
        if k_sign == "shuffled":
            rng = np.random.default_rng(shuffle_seed)
            self.k = {l: np.abs(self.k[l]) * rng.choice([-1.0, 1.0], size=self.k[l].shape)
                      for l in self.layers}
        self.I = {l: np.zeros_like(self.r_star[l]) for l in self.layers}
        self._i_dsum = 0.0
        self._set_thresholds()

    def _set_thresholds(self):
        if self.I is None:                       # during the parent's __init__
            return super()._set_thresholds()
        for l in self.layers:
            self.net.lif[l].v_th = torch.as_tensor(self.v0[l] + self.dth[l] + self.I[l], dtype=torch.float32)

    def _on_episode_start(self) -> None:
        super()._on_episode_start()
        self._i_dsum = 0.0

    def _learn(self, reward, next_obs, done):
        super()._learn(reward, next_obs, done)   # gated M14 (updates s_motor, dth, sets thresholds)
        if self.eta_i == 0.0:
            return                               # bit-identical to the gated arm
        c = min(1.0, max(0.0, (abs(self.s_motor) - self.gate_lo) / (self.gate_hi - self.gate_lo)))
        d = float(np.sign(self.s_motor)) * c
        for l in self.layers:
            self.I[l] = np.clip((1.0 - self.lam_i) * self.I[l] + self.eta_i * d * self.k[l],
                                -self.i_max, self.i_max)
        self._i_dsum += d
        self._set_thresholds()

    def weight_norms(self) -> dict:
        d = super().weight_norms()
        n = max(self._g_n, 1)
        for l in self.layers:
            d[f"I_absmean_L{l}"] = float(np.abs(self.I[l]).mean())
            d[f"I_kproj_L{l}"] = float(self.I[l] @ self.k[l] / max(np.abs(self.k[l]).sum(), 1e-12))
            d[f"I_frac_sat_L{l}"] = float(np.mean(np.abs(self.I[l]) >= self.i_max - 1e-12))
        d["i_drive_mean"] = self._i_dsum / n
        return d


class FrozenRecorderSNNv2(SNNv2Controller):
    """Frozen SNN v2 that keeps the encoded input of every decision (for the loading estimate)."""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.recorded: list[np.ndarray] = []

    def _encode(self, obs):
        r = super()._encode(obs)
        self.recorded.append(np.asarray(r, dtype=np.float32).copy())
        return r


def steering_loading(ckpt_path, inputs: np.ndarray, batch: int = 256) -> dict:
    """Mean surrogate gradient of (vote_left - vote_right) w.r.t. each hidden threshold, over recorded
    encoded inputs (N, T, F). Returns {l: g_l} (raw, unnormalised)."""
    from nmc.controllers.snn_v2 import load_snn_v2
    torch.set_num_threads(1)
    net, _ = load_snn_v2(ckpt_path)
    for p in net.parameters():
        p.requires_grad_(False)
    ths = []
    for i, cell in enumerate(net.lif):
        th = torch.full((net.fc[i].out_features,), float(cell.v_th), dtype=torch.float32, requires_grad=True)
        cell.v_th = th
        ths.append(th)
    g = [torch.zeros_like(t) for t in ths]
    n = 0
    for i in range(0, len(inputs), batch):
        x = torch.as_tensor(inputs[i:i + batch]).permute(1, 0, 2).contiguous()   # (T, B, F)
        out_sum, _ = net(x)
        votes = out_sum.view(out_sum.shape[0], net.n_pops, net.pop_size).sum(-1)
        obj = (votes[:, 1] - votes[:, 2]).sum()
        grads = torch.autograd.grad(obj, ths)
        for k, gr in enumerate(grads):
            g[k] += gr.detach()
        n += x.shape[1]
    return {l: (g[l] / n).double().numpy() for l in range(len(ths))}


class ThreshIntegralSignShufSNNv2(ThreshIntegralSNNv2):
    """Control: the integral arm with sign-shuffled loadings (k_sign = 'shuffled')."""

    def __init__(self, ckpt_path, seed: int = 0, **kw):
        kw.setdefault("k_sign", "shuffled")
        if kw["k_sign"] != "shuffled":
            raise ValueError("the sign-shuffled control must use k_sign='shuffled'")
        super().__init__(ckpt_path, seed=seed, **kw)


CONTROLLERS.update({
    "ThreshIntegral SNNv2": ThreshIntegralSNNv2,
    "ThreshIntegral signshuf SNNv2": ThreshIntegralSignShufSNNv2,
})
