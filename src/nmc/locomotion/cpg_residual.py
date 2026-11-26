"""CPG + residual policy wrapper and DAgger labeller (R4 experiment L-A).

Policy output (17 values, "scaled units"):
    out[0:12]  residual joint targets r (Isaac action units, target = default + 0.25 a)
    out[12]    frequency modulation   df    = DF_SCALE * out[12]          (Hz)
    out[13:17] per-leg amplitude      alpha = 1 + ALPHA_SCALE * out[13:17]
Applied action:  a = nominal(phi, c, alpha) + r ;  phi advances with f0(c) + df.
Policy input (50): the 48-d Isaac proprioceptive obs, standardised with the training
mean/std, + [sin phi, cos phi] of the CPG master phase.

The network is either a PopSAN spiking actor (L8 recipe, `PopSpikingActorNet`, obs_dim 50,
act_dim 17, optional carried membrane state) or an MLP 50-128-128-128-17 ELU (the
"MLP + CPG residual" control that separates the CPG prior from spiking).
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn

from nmc.locomotion.cpg import TrotCPG, load_cpg
from nmc.locomotion.popsan_actor import PopSpikingActorNet

DF_SCALE = 0.5
ALPHA_SCALE = 0.5
N_OUT = 17
N_IN = 50


def make_mlp(n_in=N_IN, n_out=N_OUT, hidden=(128, 128, 128)):
    dims = [n_in, *hidden]
    layers = []
    for i, o in zip(dims[:-1], dims[1:]):
        layers += [nn.Linear(i, o), nn.ELU()]
    layers.append(nn.Linear(dims[-1], n_out))
    return nn.Sequential(*layers)


def make_snn(T, hidden=(128, 128, 128), in_pop=10, out_pop=10):
    return PopSpikingActorNet(obs_dim=N_IN, act_dim=N_OUT, hidden=hidden, in_pop=in_pop,
                              out_pop=out_pop, T=T, decoder_tanh=False, actor_lr_scale=1.0)


def decode(out):
    r = out[:, :12]
    df = DF_SCALE * out[:, 12]
    alpha = (1.0 + ALPHA_SCALE * out[:, 13:17]).clamp(0.0, 2.0)
    return r, df, alpha


def encode_label(r, df, alpha):
    return torch.cat([r, (df / DF_SCALE)[:, None], (alpha - 1.0) / ALPHA_SCALE], dim=1)


def phase_feat(phi):
    return torch.stack([torch.sin(phi), torch.cos(phi)], dim=1)


class CPGResidualPolicy:
    """Stateful closed-loop wrapper: call reset(mask) at episode starts, act(raw_obs)."""

    def __init__(self, path, T=None, carry=False, device="cuda:0", kind=None):
        blob = torch.load(path, map_location=device, weights_only=False)
        self.kind = kind or blob["kind"]
        self.T = int(T if T is not None else blob.get("T", 0))
        self.carry = bool(carry)
        self.mean = blob["obs_mean"].to(device)
        self.std = blob["obs_std"].to(device)
        self.cpg = TrotCPG(K=blob["cpg"]["K"]).to(device)
        self.cpg.W.copy_(blob["cpg"]["W"]); self.cpg.wf.copy_(blob["cpg"]["wf"])
        self.cpg.fb_k = float(blob["cpg"].get("fb_k", 0.0))
        self.cpg.fb_offset = float(blob["cpg"].get("fb_offset", 0.0))
        self.s_mean = None
        hidden = tuple(blob.get("hidden", (128, 128, 128)))
        if self.kind == "snn":
            self.net = make_snn(self.T, hidden=hidden, in_pop=blob.get("in_pop", 10)).to(device)
        else:
            self.net = make_mlp(hidden=hidden).to(device)
        self.net.load_state_dict(blob["state_dict"])
        self.net.eval()
        self.device = device
        self.phi = None
        self.state = None
        self.last = {}

    def reset(self, n_envs, mask=None):
        if self.phi is None or mask is None:
            self.phi = torch.zeros(n_envs, device=self.device)
            self.s_mean = torch.zeros(n_envs, device=self.device)
            self.state = None
            return
        self.phi = torch.where(mask, torch.zeros_like(self.phi), self.phi)
        self.s_mean = torch.where(mask, torch.zeros_like(self.s_mean), self.s_mean)
        if self.state is not None:
            keep = (~mask).float().unsqueeze(-1)
            self.state["v_enc"] = self.state["v_enc"] * keep
            for k in ("cur", "volt", "spk"):
                self.state[k] = [s * keep for s in self.state[k]]

    def net_input(self, raw):
        return torch.cat([(raw - self.mean) / (self.std + 1e-2), phase_feat(self.phi)], dim=1)

    @torch.no_grad()
    def act(self, raw, record=False):
        """raw (B, 48) obs with the held command already written into raw[:, 9:12]."""
        x = self.net_input(raw)
        counts = None
        if self.kind == "snn":
            if record:
                out, st, _, counts = self.net.step(x, self.state if self.carry else None, record=True)
            else:
                out, st, _ = self.net.step(x, self.state if self.carry else None)
            self.state = st if self.carry else None
        else:
            out = self.net(x)
        r, df, alpha = decode(out)
        c = raw[:, 9:12]
        nom = self.cpg.nominal(self.phi, c, alpha)
        action = nom + r
        self.last = dict(phi=self.phi.clone(), r=r, df=df, alpha=alpha, nominal=nom)
        phi_meas = None
        if self.cpg.fb_k > 0:
            f = (self.cpg.freq(c) + df).clamp(self.cpg.f_min, self.cpg.f_max)
            phi_meas, self.s_mean = self.cpg.measured_phase(raw, self.s_mean, f)
        self.phi = self.cpg.advance(self.phi, c, df, phi_meas)
        return action, counts


class CPGLabeller:
    """Online DAgger labels relative to the CPG's ACTUAL phase phi (per env):
      phase error e = wrap(phi_hat - phi), phi_hat = projection of the teacher action onto
      the fitted CPG; running mean z of exp(i e) (rate beta); teacher phase velocity f_est
      (running mean of d phi_hat / dt);  df* = f_est + angle(z) / (2 pi tau) - f0(c)
      (frequency that re-locks the CPG to the teacher's gait within ~tau seconds);
      alpha* = running least-squares per-leg amplitude at phi; r* = a_T - nominal(phi, c, alpha*).
    """

    def __init__(self, cpg: TrotCPG, n_envs, device, beta=0.125, tau=0.3, df_max=1.5):
        self.cpg, self.beta, self.tau, self.df_max = cpg, beta, tau, df_max
        self.n, self.dev = n_envs, device
        self.reset(None)

    def reset(self, mask):
        z = lambda *s: torch.zeros(*s, device=self.dev)
        if mask is None:
            self.zr, self.zi = z(self.n), z(self.n)
            self.f_est = self.cpg.freq(torch.zeros(self.n, 3, device=self.dev)).clone()
            self.prev_hat = None
            self.num, self.den = z(self.n, 4), z(self.n, 4)
            self.fresh = torch.ones(self.n, dtype=torch.bool, device=self.dev)
            return
        for t in (self.zr, self.zi):
            t[mask] = 0.0
        self.num[mask] = 0.0; self.den[mask] = 0.0
        self.fresh |= mask

    @torch.no_grad()
    def label(self, a_teacher, phi, c):
        cpg, b = self.cpg, self.beta
        phi_hat, _, _ = cpg.project(a_teacher, c)
        e = torch.remainder(phi_hat - phi + math.pi, 2 * math.pi) - math.pi
        self.zr = (1 - b) * self.zr + b * torch.cos(e)
        self.zi = (1 - b) * self.zi + b * torch.sin(e)
        if self.prev_hat is not None:
            d = torch.remainder(phi_hat - self.prev_hat + math.pi, 2 * math.pi) - math.pi
            f_inst = (d / (2 * math.pi * cpg.dt)).clamp(0.0, 5.0)
            f0 = cpg.freq(c)
            f_inst = torch.where(self.fresh, f0, f_inst)
            self.f_est = (1 - b) * self.f_est + b * f_inst
        self.prev_hat = phi_hat
        self.fresh[:] = False
        e_mean = torch.atan2(self.zi, self.zr)
        df = (self.f_est + e_mean / (2 * math.pi * self.tau) - cpg.freq(c)).clamp(-self.df_max, self.df_max)
        _, num, den = cpg.leg_alpha(a_teacher, phi, c)
        self.num = (1 - b) * self.num + b * num
        self.den = (1 - b) * self.den + b * den
        reg = 0.05 * self.den.mean(0, keepdim=True).clamp(min=1e-6)
        alpha = ((self.num + reg) / (self.den + reg)).clamp(0.2, 1.6)
        r = a_teacher - cpg.nominal(phi, c, alpha)
        return encode_label(r, df, alpha), dict(phase_err=e_mean, df=df, alpha=alpha)


def save_policy(path, net, kind, T, mean, std, cpg: TrotCPG, **extra):
    blob = dict(kind=kind, T=T, obs_mean=torch.as_tensor(mean), obs_std=torch.as_tensor(std),
                cpg=dict(K=cpg.K, W=cpg.W.cpu(), wf=cpg.wf.cpu(), fb_k=float(getattr(cpg, "fb_k", 0.0)),
                         fb_offset=float(getattr(cpg, "fb_offset", 0.0))),
                state_dict={k: v.cpu() for k, v in net.state_dict().items()}, **extra)
    torch.save(blob, path)
