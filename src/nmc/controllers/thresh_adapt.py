"""M14 -- "ThreshAdapt SNN": test-time adaptation of ALIF firing THRESHOLDS, weights frozen.

Motivation. Synaptic online plasticity (R-STDP, e-prop, the meta-learned rule) has to
move O(10^4-10^5) weights through a scalar reward channel; it gave no significant
recovery in P1/M5. The 2025 SNN test-time-adaptation literature adapts something far
lower-dimensional instead: Threshold Modulation (Zhao et al., IJCNN 2025,
arXiv:2505.05375) adapts firing thresholds online through a neuronal-dynamics-inspired
normalisation, source-free and neuromorphic-friendly; SPACE (Luo et al., NeurIPS 2025,
arXiv:2504.02298) adapts single test instances by making spike-based feature maps
consistent. Both treat the *operating point of the neurons*, not the synapses, as the
thing a distribution shift breaks. This controller is the closed-loop, label-free,
FPGA-cheap version of that idea: per-neuron homeostatic intrinsic plasticity
(Triesch 2005; Zhang & Li 2019 for SNNs) that pulls every hidden neuron's firing rate
back to the rate it had on CLEAN data.

Mechanism, per adapted ALIF layer l and neuron j, once per decision n (T=20 ticks):
  r_j(n)    = (spikes of j in the decision window) / T             instantaneous rate
  rbar_j   <- rbar_j + alpha * (r_j(n) - rbar_j)                    slow rate (EMA)
  z_j       = clip((rbar_j - r*_j) / max(sigma*_j, sigma_floor), -z_clip, z_clip)
  dth_j    <- (1 - lam) * dth_j + eta * m(n) * z_j                  leaky integrator
  dth_j    <- clip(dth_j, -dmax, +dmax)
  v_th_j    = v_th0 + dth_j          (ALIF: thr = v_th_j + beta_adapt * a_j, subtract reset)
r*_j, sigma*_j = mean / std of the per-decision rate of neuron j on CLEAN observations:
  calib="dataset" (default): 512 observations of the network's own clean training set
                  (data/imitation_go2_dagger.npz, fixed sample, fixed encoder RNG) --
                  "stored source statistics", like BatchNorm running stats; no env
                  interaction, no privileged knowledge of when/what the fault is.
  calib="online":  the first `calib_decisions` decisions of the controller's lifetime
                  (episode 0). With P1's shift at 0.5 s and 25 Hz that is <= 13 clean
                  decisions -- noisy and biased toward the start pose; kept as an option.
m(n) = 1 (gate="none", default: pure homeostasis), or a TD-surprise gate
  (gate="surprise"): m = min(1, |delta| / (2 * EMA|delta|)), delta from the same linear
  TD critic R-STDP / e-prop use -- adapt mostly when outcomes are surprising.
Weights are never touched. Threshold offsets persist across episodes (like the weights
of the plastic arms) and decay back to 0 with time constant 1/lam once rates are normal.

Default hyper-parameters (powers of two -> shift-only arithmetic on the FPGA; chosen
by reasoning, NOT tuned -- see archive/M14_new_arms/README.md):
  alpha = 2^-3   rate EMA over ~8 decisions (0.3 s): faster than the adaptation itself,
                 slower than single-decision Poisson noise.
  eta   = 2^-8   a 1-sigma systematic deviation saturates dth in 0.25/eta = 64 decisions
                 (2.6 s), a 3-sigma one in ~21 decisions -- recovery well inside a
                 60 s episode, but slow enough to average over the 10-50-decision
                 correlation time of natural (fault-free) rate fluctuations.
  lam   = 2^-8   decay time 256 decisions (10 s); lam = eta gives equilibrium
                 dth = z (threshold units) for a constant deviation z.
  dmax  = 2^-2   +-0.25 on v_th0 = 1.0: <= 25% for quiet neurons (a ~ 0, thr ~ 1),
                 ~5-10% of the effective ALIF threshold of active ones (thr ~ 2.5-5).
                 Bounded so a mis-calibrated neuron can never be silenced or made
                 tonic -- the most consequential knob; check `frac_saturated`.
  sigma_floor = 1/T (one spike per decision) -- neurons silent on clean data still get
                 a finite z and are pushed back toward silence if the fault drives them.
  z_clip = 3     outlier saturation.
  layers = (0, 1) the two 512-unit hidden layers; the 64-unit readout is NOT adapted
                 (its rates encode the action vote, which a fault may legitimately
                 change).
FPGA cost: per adapted neuron 3 registers (rbar, dth, r*) + 1 constant (1/sigma*), one
spike counter (already present for the vote/energy accounting), and per decision
~4 add/shift ops -- 1024 neurons x 4 x 16 bit = 8 KB, zero per-synapse state (the
synaptic arms need an eligibility register per plastic synapse: 70k for (0,-1)).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from nmc.controllers.snn import LIFNet, SNNNavController
from nmc.encoding.spike_encoding import encode_nav_obs

ROOT = Path(__file__).resolve().parents[3]
CALIB_DATA = ROOT / "data" / "imitation_go2_dagger.npz"


def clean_rate_stats(net: LIFNet, n_steps: int, layers, n_obs: int = 512,
                     data_path: Path = CALIB_DATA, seed: int = 12345):
    """Per-neuron mean/std of the per-decision firing rate on clean observations.

    Uses its OWN RNGs (fixed seed) so it does not consume the controller's encoder RNG
    -> the controller's spike rasters stay identical to the Frozen SNN's on the same seed.
    """
    obs = np.load(data_path)["obs"]
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(obs), size=min(n_obs, len(obs)), replace=False)
    enc_rng = np.random.default_rng(seed + 1)
    raster = np.stack([encode_nav_obs(obs[i], n_steps, rng=enc_rng) for i in idx], axis=1)
    with torch.no_grad():
        _, spikes = net(torch.as_tensor(raster))          # spikes[t][l]: (B, n_l)
    out = {}
    for l in layers:
        cnt = torch.stack([s[l] for s in spikes]).sum(0).numpy() / n_steps   # (B, n_l)
        out[l] = (cnt.mean(0).astype(np.float64), cnt.std(0).astype(np.float64))
    return out


class ThreshAdaptSNNController(SNNNavController):
    def __init__(self, net: LIFNet, n_steps: int = 20, seed: int = 0, layers=(0, 1),
                 alpha: float = 2.0 ** -3, eta: float = 2.0 ** -8, lam: float = 2.0 ** -8,
                 dmax: float = 2.0 ** -2, z_clip: float = 3.0, sigma_floor: float | None = None,
                 calib: str = "dataset", calib_decisions: int = 12, gate: str = "none",
                 critic_lr: float = 0.05, gamma: float = 0.97, log: bool = False):
        super().__init__(net, n_steps=n_steps, plasticity_enabled=False, seed=seed)
        if getattr(net, "neuron", "lif") != "alif":
            raise ValueError("ThreshAdaptSNNController needs an ALIF network (per-neuron v_th)")
        if gate not in ("none", "surprise"):
            raise ValueError(gate)
        if calib not in ("dataset", "online"):
            raise ValueError(calib)
        nl = len(net.fc)
        self.layers = sorted({l % nl for l in layers})
        self.alpha, self.eta, self.lam, self.dmax = alpha, eta, lam, dmax
        self.z_clip = z_clip
        self.sigma_floor = sigma_floor if sigma_floor is not None else 1.0 / n_steps
        self.gate, self.critic_lr, self.gamma = gate, critic_lr, gamma
        self.calib, self.calib_decisions = calib, calib_decisions
        self.v0 = {l: float(net.lif[l].v_th) for l in self.layers}
        sizes = {l: net.fc[l].out_features for l in self.layers}
        self.dth = {l: np.zeros(sizes[l]) for l in self.layers}
        if calib == "dataset":
            st = clean_rate_stats(net, n_steps, self.layers)
            self.r_star = {l: st[l][0] for l in self.layers}
            self.sigma = {l: np.maximum(st[l][1], self.sigma_floor) for l in self.layers}
            self.calibrated = True
        else:
            self.r_star = {l: np.zeros(sizes[l]) for l in self.layers}
            self.sigma = {l: np.full(sizes[l], self.sigma_floor) for l in self.layers}
            self._calib_buf = {l: [] for l in self.layers}
            self.calibrated = False
        self.rbar = {l: self.r_star[l].copy() for l in self.layers}   # no start transient
        self._rates = None
        self._cur_obs = None
        self._wv, self._bv, self._abs_td = None, 0.0, None
        self.n_updates = 0
        self.log = log
        self.trace: list[dict] = []
        self._apply()

    # ---- thresholds -> network ----
    def _apply(self):
        for l in self.layers:
            self.net.lif[l].v_th = torch.as_tensor(self.v0[l] + self.dth[l], dtype=torch.float32)

    def act(self, obs) -> int:
        raster = encode_nav_obs(obs, self.n_steps, rng=self.rng)
        x_seq = torch.as_tensor(raster, device=self.device).unsqueeze(1)
        with torch.no_grad():
            out_sum, all_spikes = self.net(x_seq)
        self._account(raster, all_spikes)
        self._rates = {l: torch.stack([s[l][0] for s in all_spikes]).sum(0).numpy()
                       .astype(np.float64) / self.n_steps for l in self.layers}
        self._cur_obs = np.asarray(obs, dtype=np.float64)
        return self.net.decode(out_sum)

    def _gate(self, reward, next_obs, done) -> float:
        if self.gate == "none":
            return 1.0
        s = self._cur_obs
        if self._wv is None:
            self._wv = np.zeros(s.shape[0])
        v_s = float(self._wv @ s + self._bv)
        v_ns = 0.0 if (done or next_obs is None) else float(
            self._wv @ np.asarray(next_obs, dtype=np.float64) + self._bv)
        td = reward + self.gamma * v_ns - v_s
        self._wv += self.critic_lr * td * s
        self._bv += self.critic_lr * td
        a = abs(td)
        self._abs_td = a if self._abs_td is None else self._abs_td + 0.01 * (a - self._abs_td)
        return float(min(1.0, a / (2.0 * self._abs_td + 1e-8)))

    def observe(self, reward: float, next_obs, done: bool):
        if self._rates is None:
            return
        if not self.calibrated:                     # "online" calibration phase
            for l in self.layers:
                self._calib_buf[l].append(self._rates[l])
            if len(self._calib_buf[self.layers[0]]) >= self.calib_decisions:
                for l in self.layers:
                    R = np.stack(self._calib_buf[l])
                    self.r_star[l] = R.mean(0)
                    self.sigma[l] = np.maximum(R.std(0), self.sigma_floor)
                    self.rbar[l] = self.r_star[l].copy()
                self.calibrated = True
            self._rates = None
            return
        m = self._gate(reward, next_obs, done)
        for l in self.layers:
            self.rbar[l] += self.alpha * (self._rates[l] - self.rbar[l])
            z = np.clip((self.rbar[l] - self.r_star[l]) / self.sigma[l], -self.z_clip, self.z_clip)
            self.dth[l] = np.clip((1.0 - self.lam) * self.dth[l] + self.eta * m * z,
                                  -self.dmax, self.dmax)
        self._apply()
        self.n_updates += 1
        if self.log:
            rec = {"gate": m}
            for l in self.layers:
                rec[f"rate_L{l}"] = float(self._rates[l].mean())
                rec[f"dth_mean_L{l}"] = float(self.dth[l].mean())
                rec[f"dth_absmean_L{l}"] = float(np.abs(self.dth[l]).mean())
                rec[f"sat_L{l}"] = float(np.mean(np.abs(self.dth[l]) >= self.dmax - 1e-12))
            self.trace.append(rec)
        self._rates = None

    def weight_norms(self) -> dict:
        """Adapted-state norms (weights are frozen): ||dth||_2 and mean |dth| per layer."""
        d = {}
        for l in self.layers:
            d[f"dth_l2_L{l}"] = float(np.linalg.norm(self.dth[l]))
            d[f"dth_absmean_L{l}"] = float(np.abs(self.dth[l]).mean())
            d[f"frac_saturated_L{l}"] = float(np.mean(np.abs(self.dth[l]) >= self.dmax - 1e-12))
        return d
