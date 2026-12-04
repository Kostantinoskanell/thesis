"""L-B: online weak-leg adaptation for the MuJoCo spiking walker (new module; nothing else changed).

Three adaptive mechanisms, all deployable as policy wrappers for `mujoco_walker.run_episodes`
(they keep learned state across `reset()` calls, so a block of consecutive episodes can carry
what was learned; per-episode network state is still reset):

1. `LegModulator` (non-CPG walker, e.g. t2c_sp): a few per-leg output parameters applied to the
   walker's action a (FR, FL, RR, RL x hip/thigh/calf; targets = q0 + 0.5 a):
       amp   : a_leg <- exp(u_leg) * a_leg                        (amplitude, log-gain)
       phase : a_leg <- a_leg + k_leg * (a_leg - a_leg_prev)       (first-order phase lead/lag)
       off   : thigh and calf targets + o_leg * (+1 thigh, -1 calf)  (crouch / extend posture)
   theta = 0 is the identity, bit for bit (exp(0) = 1, 0 * x = 0, x + 0 = x).

2. `CPGModulator` (the L9 CPG + spiking residual walker): per-leg CPG amplitude offset d_alpha
   (added to the walker's own alpha) and per-leg CPG phase offset d_phi (added to the trot
   offsets), the literal "CPG amplitude / phase modulation" of the R4 L-B design. theta = 0 is
   the identity, bit for bit.

3. `RSTDPPopSAN` (weight plasticity, L4 style): a batched NumPy port of
   `nmc.locomotion.popsan_rstdp.PopSpikingRSTDPController` for the deployed NpPopSAN. Pair-based
   STDP traces per tick -> eligibility (tau_e) -> dW = eta * modulator * e, elastic anchor to the
   pretrained weights, weights clipped to +-2 max|W0| (L4's bounds), input + readout layers (D9).
   Modulator = reward prediction error (L4's 'rpe' mode) of the same reward as the CPG rule.
   Per-env weight deltas; dW = 0 is bit-identical to the frozen walker.

The reward-modulated rule for 1 and 2 is `RMPerturbation`: antithetic node/weight perturbation
(three-factor: perturbation x reward difference). Per env, a perturbation xi ~ N(0, sigma^2) is
held for one window of W control steps with sign +1 and the next window with sign -1;
the windows' mean rewards R+, R- give theta <- clip(theta + eta * (R+ - R-)/2 * xi/sigma).
The first `skip` steps of every episode (reset transient) use theta without perturbation and do
not learn. Reward, from proprioception / odometry only (IMU velocimeter + gyro + the command):
       r_t = -( |v_xy - c_xy| + w_yaw * |w_z - c_wz| )
eta = 0 gives the perturbation-only control (same exploration noise, no learning).

Index conventions as in mujoco_walker: actions FR, FL, RR, RL; obs: linvel 0:3, gyro 3:6, cmd 45:48.
"""
from __future__ import annotations

import numpy as np

from nmc.locomotion.np_popsan import THR_ENC, NpPopSAN

LEGS = ["FR", "FL", "RR", "RL"]             # action / actuator order
ACT_LEG = np.repeat(np.arange(4), 3)        # action index -> leg (FR0 FL1 RR2 RL3)
THIGH = np.array([1, 4, 7, 10])
CALF = np.array([2, 5, 8, 11])
# CPG leg indices (mujoco_cpg.LEG_ACT: FL0 FR1 RL2 RR3) of the action-order legs FR, FL, RR, RL
ACT_TO_CPG_LEG = np.array([1, 0, 3, 2])


def tracking_reward(obs: np.ndarray, w_yaw: float = 0.5) -> np.ndarray:
    obs = np.asarray(obs, np.float64)
    v_err = np.linalg.norm(obs[:, 0:2] - obs[:, 45:47], axis=1)
    w_err = np.abs(obs[:, 5] - obs[:, 47])
    return -(v_err + w_yaw * w_err)


# ----------------------------------------------------------------------------- modulators
class LegModulator:
    """Per-leg output modulation of a (non-CPG) walker policy. theta (B, 4, K), K = len(kinds)."""

    def __init__(self, pol, kinds=("amp", "phase")):
        for k in kinds:
            if k not in ("amp", "phase", "off"):
                raise ValueError(f"unknown modulation kind {k!r}")
        self.pol = pol
        self.kinds = tuple(kinds)
        self.name, self.kind = getattr(pol, "name", "pol"), getattr(pol, "kind", "")
        self.K = len(self.kinds)
        self.n_params = 4 * self.K
        self.theta = None
        self.a_prev = None

    # delegation
    def fc_dims(self):
        return self.pol.fc_dims()

    def rates(self):
        return self.pol.rates()

    @property
    def sizes(self):
        return self.pol.sizes

    @property
    def T(self):
        return self.pol.T

    def on_dead(self, dead):
        self.pol.on_dead(dead)

    def reset(self, n, mask=None):
        self.pol.reset(n, mask)
        if self.theta is None or self.theta.shape[0] != n:
            self.theta = np.zeros((n, 4, self.K))
        self.a_prev = None

    def set_theta(self, theta_flat: np.ndarray):
        self.theta = np.asarray(theta_flat, np.float64).reshape(-1, 4, self.K)

    def act(self, obs):
        a = self.pol.act(obs)
        out = a.copy()
        th = self.theta
        for j, k in enumerate(self.kinds):
            p = th[:, ACT_LEG, j] if k != "off" else th[:, :, j]
            if k == "amp":
                out = out * np.exp(p)
            elif k == "phase":
                prev = a if self.a_prev is None else self.a_prev
                out = out + p * (a - prev)
            elif k == "off":
                out[:, THIGH] = out[:, THIGH] + p
                out[:, CALF] = out[:, CALF] - p
        self.a_prev = a
        return out


class CPGModulator:
    """Per-leg amplitude / phase offsets of the CPG inside an NpCPGResidual walker.
    theta (B, 4, 2): [:, leg, 0] = d_alpha, [:, leg, 1] = d_phi (rad), legs in action order."""

    kinds = ("d_alpha", "d_phi")

    def __init__(self, pol):
        if getattr(pol, "kind", "") != "cpg_snn":
            raise TypeError("CPGModulator needs an NpCPGResidual walker")
        self.pol = pol
        self.name, self.kind = pol.name, pol.kind
        self.K, self.n_params = 2, 8
        self.theta = None
        base_nominal = pol.nominal
        mod = self

        def nominal(phi, c, alpha):
            th = mod.theta
            d_alpha = np.zeros((phi.shape[0], 4))
            d_alpha[:, ACT_TO_CPG_LEG] = th[:, :, 0]
            d_phi = np.zeros((phi.shape[0], 4))
            d_phi[:, ACT_TO_CPG_LEG] = th[:, :, 1]
            # same maths as NpCPGResidual.nominal with alpha + d_alpha and offs + d_phi
            u = pol._u(c)
            coef = np.einsum("jbf,nf->njb", pol.W, u)
            offs = pol.offs[None, :] + d_phi[:, pol.leg]
            p = phi[:, None] + offs
            o = np.zeros_like(p)
            for k in range(1, pol.K + 1):
                o += coef[..., 2 * k - 1] * np.cos(k * p) + coef[..., 2 * k] * np.sin(k * p)
            return coef[..., 0] + (alpha + d_alpha)[:, pol.leg] * o

        self._base_nominal = base_nominal
        pol.nominal = nominal

    def fc_dims(self):
        return self.pol.fc_dims()

    def rates(self):
        return self.pol.rates()

    @property
    def sizes(self):
        return self.pol.sizes

    @property
    def T(self):
        return self.pol.T

    def on_dead(self, dead):
        self.pol.on_dead(dead)

    def reset(self, n, mask=None):
        self.pol.reset(n, mask)
        if self.theta is None or self.theta.shape[0] != n:
            self.theta = np.zeros((n, 4, 2))

    def set_theta(self, theta_flat):
        self.theta = np.asarray(theta_flat, np.float64).reshape(-1, 4, 2)

    def act(self, obs):
        return self.pol.act(obs)


# ----------------------------------------------------------------------------- the rule
class RMPerturbation:
    """Reward-modulated antithetic perturbation learning of a modulator's theta (per env).

    rngs: one np.random.Generator per env (seeded per unit, so results do not depend on which
    other units share the batch). theta carries across episodes (blocks); call new_block() to
    zero it. eta = 0 -> perturbation-only control.
    """

    def __init__(self, mod, rngs, sigma=0.05, eta=1.0, win=25, skip=50, bound=0.5, w_yaw=0.5,
                 theta0=None):
        self.mod = mod
        self.name, self.kind = mod.name, mod.kind
        self.rngs = list(rngs)
        self.B = len(self.rngs)
        self.P = mod.n_params
        self.sigma, self.eta, self.win, self.skip = float(sigma), float(eta), int(win), int(skip)
        self.bound = np.broadcast_to(np.asarray(bound, np.float64), (self.P,)).copy() \
            if np.ndim(bound) else np.full(self.P, float(bound))
        self.w_yaw = float(w_yaw)
        self.theta = np.zeros((self.B, self.P)) if theta0 is None else np.array(theta0, np.float64)
        self.xi = np.zeros((self.B, self.P))
        self.n_updates = np.zeros(self.B, int)
        self.log_dtheta = []
        self._ep_reset()

    # delegation
    def fc_dims(self):
        return self.mod.fc_dims()

    def rates(self):
        return self.mod.rates()

    @property
    def sizes(self):
        return self.mod.sizes

    @property
    def T(self):
        return self.mod.T

    def on_dead(self, dead):
        self.mod.on_dead(dead)
        self.alive = ~dead

    def new_block(self):
        self.theta[:] = 0.0
        self.n_updates[:] = 0

    def _ep_reset(self):
        self.t = 0
        self.acc = np.zeros((self.B, 2))
        self.cnt = np.zeros((self.B, 2))
        self.prev_half = -1
        self.alive = np.ones(self.B, bool)

    def reset(self, n, mask=None):
        if n != self.B:
            raise ValueError(f"RMPerturbation built for {self.B} envs, got {n}")
        self.mod.reset(n, mask)
        self._ep_reset()

    def _half(self, t):
        if t < self.skip:
            return -1
        return ((t - self.skip) // self.win) % 2

    def act(self, obs):
        t = self.t
        # 1) credit the reward observed now to the window of the previous action
        if self.prev_half >= 0:
            r = tracking_reward(obs, self.w_yaw)
            al = self.alive
            self.acc[al, self.prev_half] += r[al]
            self.cnt[al, self.prev_half] += 1
        h = self._half(t)
        # 2) a pair (+ window, - window) just ended -> update, then draw a new perturbation
        pair_start = h == 0 and (t - self.skip) % (2 * self.win) == 0
        if pair_start:
            done = (self.cnt[:, 0] > 0) & (self.cnt[:, 1] > 0) & self.alive
            if done.any() and self.eta != 0.0:
                Rp = self.acc[:, 0] / np.maximum(self.cnt[:, 0], 1)
                Rm = self.acc[:, 1] / np.maximum(self.cnt[:, 1], 1)
                step = self.eta * 0.5 * (Rp - Rm)[:, None] * self.xi / self.sigma
                step[~done] = 0.0
                self.theta = np.clip(self.theta + step, -self.bound, self.bound)
                self.log_dtheta.append(float(np.abs(step[done]).mean()))
            self.n_updates += done
            for i in range(self.B):
                self.xi[i] = self.rngs[i].normal(0.0, self.sigma, self.P)
            self.acc[:] = 0.0
            self.cnt[:] = 0.0
        # 3) effective parameters for this step
        if h < 0:
            th = self.theta
        else:
            th = np.clip(self.theta + (1.0 if h == 0 else -1.0) * self.xi, -2 * self.bound, 2 * self.bound)
        self.mod.set_theta(th)
        self.prev_half = h
        self.t += 1
        return self.mod.act(obs)

    def extra_stats(self):
        return dict(theta_abs_mean=float(np.abs(self.theta).mean()), n_updates_mean=float(self.n_updates.mean()))


# ----------------------------------------------------------------------------- R-STDP (L4)
class RSTDPPopSAN(NpPopSAN):
    """NpPopSAN with batched per-env R-STDP on `layers` (fc indices; default input + readout).

    Built from an existing NpPopSAN (`RSTDPPopSAN.from_net(net, ...)`). L4 defaults: a+ 0.008,
    a- 0.009, tau+ = tau- = 20 ms, tau_e 200 ms, anchor 0.005 per decision, bounds +-2 max|W0|.
    Time per spiking tick = 20 ms / T (one control step = T ticks). Modulator = r - r_bar,
    r_bar <- r_bar + 0.02 (r - r_bar) (L4 'rpe'), r = tracking_reward. Learning happens at every
    control step (L4: one consolidation per decision), only for alive envs. dW carries across
    episodes; traces and eligibility are reset per episode.
    """

    @classmethod
    def from_net(cls, net: NpPopSAN, B: int, eta=0.05, layers=None, a_plus=0.008, a_minus=0.009,
                 tau_pm_ms=20.0, tau_e_ms=200.0, anchor=0.005, rbar_beta=0.02, w_yaw=0.5):
        obj = cls.__new__(cls)
        obj.__dict__.update(net.__dict__)
        n = len(obj.W)
        obj.plastic = sorted({l % n for l in (layers if layers is not None else [0, n - 1])})
        obj.eta, obj.a_plus, obj.a_minus = float(eta), float(a_plus), float(a_minus)
        dt = 20.0 / obj.T
        obj.dec_pm = np.float32(np.exp(-dt / tau_pm_ms))
        obj.dec_e = np.float32(np.exp(-dt / tau_e_ms))
        obj.anchor, obj.rbar_beta, obj.w_yaw = float(anchor), float(rbar_beta), float(w_yaw)
        obj.B = int(B)
        obj.bnd = {k: np.float32(2.0 * np.abs(obj.W[k]).max()) for k in obj.plastic}
        obj.dW = {k: np.zeros((B,) + obj.W[k].shape, np.float32) for k in obj.plastic}
        obj.rbar = np.zeros(B)
        obj.rbar_init = np.zeros(B, bool)
        obj.n_learn = 0
        obj.log_dw = []
        obj._reset_traces(B)
        obj.reset(B)
        return obj

    def _reset_traces(self, B):
        self.x_pre = {k: np.zeros((B, self.W[k].shape[0]), np.float32) for k in self.plastic}
        self.y_post = {k: np.zeros((B, self.W[k].shape[1]), np.float32) for k in self.plastic}
        self.elig = {k: np.zeros((B,) + self.W[k].shape, np.float32) for k in self.plastic}
        self._have_elig = False
        self._ep_alive = np.ones(B, bool)

    def new_block(self):
        for k in self.plastic:
            self.dW[k][:] = 0.0
        self.rbar[:] = 0.0
        self.rbar_init[:] = False

    def reset(self, n, mask=None):
        NpPopSAN.reset(self, n, mask)
        if hasattr(self, "plastic") and mask is None:
            self._reset_traces(n)

    def on_dead(self, dead):
        self._alive = ~dead
        self._ep_alive = ~dead

    def _learn(self, obs):
        r = tracking_reward(obs, self.w_yaw)
        al = self._ep_alive
        first = al & ~self.rbar_init
        self.rbar[first] = r[first]
        self.rbar_init |= first
        m = np.where(al, r - self.rbar, 0.0).astype(np.float32)
        self.rbar = np.where(al, self.rbar + self.rbar_beta * (r - self.rbar), self.rbar)
        if self.eta == 0.0 or not self._have_elig:
            return
        tot = 0.0
        for k in self.plastic:
            d = self.dW[k]
            d += np.float32(self.eta) * m[:, None, None] * self.elig[k]
            if self.anchor > 0:
                d -= np.float32(self.anchor) * d * al[:, None, None]
            np.clip(self.W[k][None] + d, -self.bnd[k], self.bnd[k], out=d)
            d -= self.W[k][None]
            tot += float(np.abs(d[al]).mean()) if al.any() else 0.0
        self.n_learn += 1
        self.log_dw.append(tot / len(self.plastic))

    def act(self, obs):
        self._learn(obs)
        return self.forward_norm(self.normalise(obs), alive=getattr(self, "_alive", None)).astype(np.float64)

    def forward_norm(self, x, alive=None):
        """NpPopSAN.forward_norm + per-env dW on plastic layers + STDP traces / eligibility."""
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
        learn = self.eta != 0.0
        for _ in range(self.T):
            v_enc = v_enc + ae
            e = (v_enc - THR_ENC > 0).astype(np.float32)
            v_enc = v_enc - e * np.float32(THR_ENC)
            if q is not None:
                v_enc = q("v_enc", v_enc)
            self.counts[0] += e[am].sum()
            xk = e
            for k, w in enumerate(self.W):
                if k in self.dW:
                    cur[k] = self.d_c * cur[k] + xk @ w + self.b[k] + np.einsum("bi,bio->bo", xk, self.dW[k])
                else:
                    cur[k] = self.d_c * cur[k] + xk @ w + self.b[k]
                volt[k] = self.d_v * volt[k] * (1.0 - spk[k]) + cur[k]
                if q is not None:
                    cur[k] = q(f"cur{k}", cur[k]); volt[k] = q(f"volt{k}", volt[k])
                s = (volt[k] - self.vth[k] > 0).astype(np.float32)
                if learn and k in self.dW:
                    xp, yp = self.x_pre[k], self.y_post[k]
                    xp *= self.dec_pm
                    yp *= self.dec_pm
                    hebb = np.float32(self.a_plus) * xp[:, :, None] * s[:, None, :] \
                        - np.float32(self.a_minus) * xk[:, :, None] * yp[:, None, :]
                    xp += xk
                    yp += s
                    el = self.elig[k]
                    el *= self.dec_e
                    el += hebb
                    self._have_elig = True
                spk[k] = s
                xk = s
                self.counts[k + 1] += s[am].sum()
                layer_sum[k] += s
            out_sum += xk
        self.slots += int(am.sum())
        self.v_enc, self.cur, self.volt, self.spk = v_enc, cur, volt, spk
        self.last_layer_rates = [ls / self.T for ls in layer_sum]
        fr = (out_sum / self.T).reshape(B, self.A, self.out_pop)
        return (fr * self.dec_w[None]).sum(-1) + self.dec_b

    def extra_stats(self):
        return dict(dw_abs_mean=float(np.mean([np.abs(self.dW[k]).mean() for k in self.plastic])),
                    n_learn=int(self.n_learn))
