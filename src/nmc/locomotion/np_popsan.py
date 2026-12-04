"""L9: NumPy deployment of the PopSAN spiking walker (and of the small MLP student).

Same maths as `PopSpikingActorNet.step` (population Gaussian encoder -> soft-reset IF encoder
neurons -> current-based LIF layers with hard reset -> population decoder), batched, float32,
with explicit per-layer / per-neuron thresholds, optional carried state and hard spike
counting for energy accounting. Kept torch-free so the deployed walker is a plain array
program whose weights / thresholds / state precision can be transformed (fixed point,
memristive programming, threshold homeostasis) without touching the training code.

Torch parity (same checkpoint, same observation stream) is checked by `scripts/l9_parity.py`.
"""
from __future__ import annotations

import numpy as np

THR_ENC = 1.0 - 0.01


def _softplus(x):
    return np.log1p(np.exp(-np.abs(x))) + np.maximum(x, 0.0)


class NpPopSAN:
    """obs (B, D_in) raw -> action (B, A). Normalisation (obs - mean) / (std + 0.01) as in L8."""

    kind = "snn"

    def __init__(self, sd: dict, T: int, carry: bool, obs_mean, obs_std,
                 d_c: float = 0.5, d_v: float = 0.75, v_th: float = 0.5, out_pop: int = 10,
                 extra_in=None, name: str = "snn"):
        if not isinstance(carry, bool):
            raise TypeError(f"carry must be bool, got {carry!r}")
        if not isinstance(T, int) or T < 1:
            raise TypeError(f"T must be a positive int, got {T!r}")
        f = lambda k: np.asarray(sd[k], np.float32)
        self.name = name
        self.T, self.carry = T, carry
        self.mu = f("mu")                                         # (N, P)
        self.sigma = (_softplus(f("_raw_sigma").astype(np.float64)) + 1e-3).astype(np.float32)
        self.N, self.P = self.mu.shape
        k = 0
        self.W, self.b = [], []
        while f"fc.{k}.weight" in sd:
            self.W.append(f(f"fc.{k}.weight").T.copy())            # (in, out)
            self.b.append(f(f"bias.{k}"))
            k += 1
        self.dec_w, self.dec_b = f("dec_w"), f("dec_b")
        self.A = self.dec_w.shape[0]
        self.out_pop = self.dec_w.shape[1]
        self.d_c, self.d_v = np.float32(d_c), np.float32(d_v)
        self.vth = [np.full(w.shape[1], v_th, np.float32) for w in self.W]   # per-neuron thresholds
        self.mean = np.asarray(obs_mean, np.float32)
        self.std = np.asarray(obs_std, np.float32)
        self.sizes = [self.N * self.P] + [w.shape[1] for w in self.W]
        self.state_quant = None          # optional callable(name, array) -> array (fixed point)
        self.reset(1)

    # -- bookkeeping -------------------------------------------------------------------
    def fc_dims(self):
        return [(w.shape[0], w.shape[1]) for w in self.W]

    def _zero_state(self, n: int):
        z = lambda m: np.zeros((n, m), np.float32)
        self.v_enc = z(self.N * self.P)
        self.cur = [z(w.shape[1]) for w in self.W]
        self.volt = [z(w.shape[1]) for w in self.W]
        self.spk = [z(w.shape[1]) for w in self.W]
        self._n = n

    def reset(self, n: int, mask=None):
        if mask is None or getattr(self, "_n", None) != n:
            self._zero_state(n)
            self._alive = None
            self.counts = np.zeros(len(self.W) + 1)        # hard spikes per layer (enc, fc0..)
            self.slots = 0                                  # env-steps counted
            self.last_rates = [np.zeros(s, np.float32) for s in self.sizes[1:]]
        else:
            keep = (~mask).astype(np.float32)[:, None]
            self.v_enc *= keep
            for L in (self.cur, self.volt, self.spk):
                for i in range(len(L)):
                    L[i] *= keep

    def rates(self):
        """Mean hard spike rate per neuron per tick, per layer [enc, fc0, fc1, ...]."""
        denom = np.array(self.sizes, np.float64) * self.T * max(self.slots, 1)
        return (self.counts / denom).tolist()

    def normalise(self, obs):
        return (np.asarray(obs, np.float32) - self.mean) / (self.std + np.float32(0.01))

    # -- forward -------------------------------------------------------------------------
    def forward_norm(self, x: np.ndarray, alive=None) -> np.ndarray:
        B = x.shape[0]
        if self.v_enc.shape[0] != B:
            self.reset(B)
        if not self.carry:
            self._zero_state(B)
        ae = np.exp(-0.5 * ((x[:, :, None] - self.mu[None]) / self.sigma[None]) ** 2).reshape(B, -1)
        q = self.state_quant
        v_enc = self.v_enc
        cur, volt, spk = self.cur, self.volt, self.spk
        out_sum = np.zeros((B, self.W[-1].shape[1]), np.float32)
        am = np.ones(B, bool) if alive is None else alive
        layer_sum = [np.zeros((B, w.shape[1]), np.float32) for w in self.W]
        for _ in range(self.T):
            v_enc = v_enc + ae
            e = (v_enc - THR_ENC > 0).astype(np.float32)
            v_enc = v_enc - e * np.float32(THR_ENC)
            if q is not None:
                v_enc = q("v_enc", v_enc)
            self.counts[0] += e[am].sum()
            xk = e
            for k, w in enumerate(self.W):
                cur[k] = self.d_c * cur[k] + xk @ w + self.b[k]
                volt[k] = self.d_v * volt[k] * (1.0 - spk[k]) + cur[k]
                if q is not None:
                    cur[k] = q(f"cur{k}", cur[k]); volt[k] = q(f"volt{k}", volt[k])
                s = (volt[k] - self.vth[k] > 0).astype(np.float32)
                spk[k] = s
                xk = s
                self.counts[k + 1] += s[am].sum()
                layer_sum[k] += s
            out_sum += xk
        self.slots += int(am.sum())
        self.v_enc, self.cur, self.volt, self.spk = v_enc, cur, volt, spk
        self.last_layer_rates = [ls / self.T for ls in layer_sum]   # (B, n_k) per-neuron rate this step
        fr = (out_sum / self.T).reshape(B, self.A, self.out_pop)
        return (fr * self.dec_w[None]).sum(-1) + self.dec_b

    def act(self, obs: np.ndarray) -> np.ndarray:
        return self.forward_norm(self.normalise(obs), alive=getattr(self, "_alive", None)).astype(np.float64)

    def on_dead(self, dead: np.ndarray):
        self._alive = ~dead


class NpMLP:
    """ELU MLP student (48-128-128-128-12, L8 teacher topology), NumPy float32."""

    kind = "mlp"

    def __init__(self, sd: dict, obs_mean, obs_std, name: str = "mlp"):
        self.name = name
        ks = sorted({int(k.split(".")[0]) for k in sd if k.endswith(".weight")})
        self.W = [np.asarray(sd[f"{k}.weight"], np.float32).T.copy() for k in ks]
        self.b = [np.asarray(sd[f"{k}.bias"], np.float32) for k in ks]
        self.mean = np.asarray(obs_mean, np.float32)
        self.std = np.asarray(obs_std, np.float32)

    def fc_dims(self):
        return [(w.shape[0], w.shape[1]) for w in self.W]

    def reset(self, n, mask=None):
        pass

    def act(self, obs):
        x = (np.asarray(obs, np.float32) - self.mean) / (self.std + np.float32(0.01))
        for i, (w, b) in enumerate(zip(self.W, self.b)):
            x = x @ w + b
            if i < len(self.W) - 1:
                x = np.where(x > 0, x, np.expm1(np.minimum(x, 0)))
        return x.astype(np.float64)
