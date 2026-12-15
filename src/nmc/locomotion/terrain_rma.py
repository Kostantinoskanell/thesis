"""T1-S spiking RMA, ROA-style (Fu, Cheng & Pathak, CoRL 2022, arXiv 2210.10044; PLAN §8.4).

RMAStudent = spiking base policy (DirectSNN via TerrainStudent with a latent input z) + adaptation module that
estimates z online from proprioception (deployment), + a privileged encoder e -> z (training only, never deployed).

  base    : TerrainStudent(<base arm> + "+z<k>"): the latent enters as direct input current next to the proprio
            features (input order [proprio(-stack), z, scan]); initialised from a distilled actor with zero weights
            on the z inputs (behaviour unchanged at init).
  adapter : "snn" = ReS-RMA-style bipolar spiking estimator: the newest normalised proprio frame (48: base vel,
            ang vel, gravity, command, joint pos / vel, last action = reafference) split into ON / OFF channels
            [relu(x), relu(-x)] (96 currents) -> ALIF 128 (carried state = the memory over the proprio history)
            -> non-spiking membrane readout -> z_hat (k). Every hidden unit spikes.
            "gru" = non-spiking control: GRU(48 -> 48) -> Linear(k), ~ the same parameter count and training budget.
  encoder : MLP(e -> 128 -> 64 -> k) on the privileged 'extrinsics' group (friction, mass offset, noise-free scan,
            foot contacts). Training only.
ROA losses (t1s_roa.py): adapter  ||z_hat - sg(z)||^2 ;  regulariser  lambda_r * ||z - sg(z_hat)||^2 on the encoder
(pulls the privileged latent towards what is estimable from proprioception).
"""
from __future__ import annotations

import torch
import torch.nn as nn

from nmc.locomotion.terrain_snn2 import DirectSNN
from nmc.locomotion.terrain_students import PROPRIO, TerrainStudent, _mlp


class SpikingAdapter(nn.Module):
    def __init__(self, z_dim, hidden=(128,), T=2):
        super().__init__()
        self.net = DirectSNN(2 * PROPRIO, act_dim=z_dim, hidden=hidden, T=T, alif=True, readout="mem",
                             scan_enc=0, carry=True)

    def zero_state(self, B, device):
        return self.net.zero_state(B, device)

    def step(self, p, st):
        x = torch.cat([p.clamp(min=0), (-p).clamp(min=0)], dim=-1)
        z, st, act, _ = self.net.step(x, st)
        return z, st, act


class GRUAdapter(nn.Module):
    def __init__(self, z_dim, hidden=48):  # 48 -> ~14.9k params = the spiking adapter (14.9k): equal size
        super().__init__()
        self.gru = nn.GRUCell(PROPRIO, hidden)
        self.head = nn.Linear(hidden, z_dim)
        self.h = hidden

    def zero_state(self, B, device):
        return {"h": torch.zeros(B, self.h, device=device)}

    def step(self, p, st):
        h = self.gru(p, st["h"])
        return self.head(h), {"h": h}, p.new_zeros(())


class RMAStudent(nn.Module):
    """arm string: 'rma-<snn|gru>-z<k>:<base arm>' e.g. 'rma-snn-z16:p_dsnn+scan64+nc'."""

    def __init__(self, arm: str, e_dim: int = 2 + 187 + 4):
        super().__init__()
        head, base_arm = arm.split(":", 1)
        _, kind, zk = head.split("-")
        self.k = int(zk[1:])
        self.arm, self.kind, self.base_arm_name = arm, kind, base_arm
        self.base = TerrainStudent(base_arm + f"+z{self.k}")
        self.adapter = SpikingAdapter(self.k) if kind == "snn" else GRUAdapter(self.k)
        self.encoder = _mlp(e_dim, (128, 64), self.k)
        self.spiking, self.direct = True, True
        self.uses_hist = self.base.uses_hist
        self.in_dim = self.base.in_dim - self.k        # features WITHOUT z (what raw_feats returns)
        self.perceptive = self.base.base_arm.startswith("p_")
        self.norm_fitted = self.base.norm_fitted

    @property
    def net(self):
        """Base spiking network (for PolicyRunner.spike_rates: T and per-layer sizes of the base only)."""
        return self.base.net

    # ------------------------------------------------------------------ features
    def new_hist(self, B, device):
        return self.base.new_hist(B, device)

    def push_hist(self, hist, obs, reset_mask=None):
        return self.base.push_hist(hist, obs, reset_mask)

    def raw_feats(self, obs, hist=None):
        return self.base.raw_feats(obs, hist)

    def normalize(self, x):
        b = self.base
        m, s = b.obs_mean, b.obs_std
        if self.perceptive:   # base input order [proprio 48, z, scan]
            mm = torch.cat([m[:PROPRIO], m[PROPRIO + self.k:]])
            ss = torch.cat([s[:PROPRIO], s[PROPRIO + self.k:]])
        else:                 # [stack 240, z]
            mm, ss = m[: self.in_dim], s[: self.in_dim]
        return ((x - mm) / (ss + 1e-2)).clamp(-6.0, 6.0)

    def with_z(self, xn, z):
        if self.perceptive:
            return torch.cat([xn[:, :PROPRIO], z, xn[:, PROPRIO:]], dim=-1)
        return torch.cat([xn, z], dim=-1)

    def proprio_now(self, xn):
        return xn[:, :PROPRIO]   # perceptive: proprio; blind: newest frame of the stack (hist[:, 0])

    # ------------------------------------------------------------------ state
    def zero_state(self, B, device):
        st = {"b_" + k: v for k, v in self.base.zero_state(B, device).items()}
        st.update({"a_" + k: v for k, v in self.adapter.zero_state(B, device).items()})
        return st

    def mask_state(self, state, keep):
        k = keep.unsqueeze(-1)
        return {n: t * k for n, t in state.items()}

    def detach_state(self, state):
        return {n: t.detach() for n, t in state.items()}

    def _split(self, st):
        return ({k[2:]: v for k, v in st.items() if k.startswith("b_")},
                {k[2:]: v for k, v in st.items() if k.startswith("a_")})

    # ------------------------------------------------------------------ step
    def adapt(self, xn, state):
        """-> z_hat, new adapter sub-state (dict), adapter activity."""
        _, ast = self._split(state)
        return self.adapter.step(self.proprio_now(xn), ast)

    def step(self, xn, state, record=False, z=None):
        """Deployment path: z = adapter estimate unless an explicit z is given (training with privileged z)."""
        bst, ast = self._split(state)
        z_hat, ast, a_act = self.adapter.step(self.proprio_now(xn), ast)
        zz = z_hat if z is None else z
        out = self.base.step(self.with_z(xn, zz), bst, record=record)
        st = {"b_" + k: v for k, v in out[1].items()}
        st.update({"a_" + k: v for k, v in ast.items()})
        if record:
            return out[0], st, out[2], out[3], out[4]
        return out[0], st, out[2], out[3]

    def base_stateless(self):
        return not getattr(self.base.net, "carry", True)

    def replay_split(self, X, E, EST, F, ast0):
        """Training replay for a stateless (no-carry) base: the adapter runs sequentially over the S steps (it carries
        state), the base runs once on the flattened (S*B) batch. Exactly equal to stepping `step` S times with the
        training latent (z_priv for EST=False envs, sg(z_hat) for EST=True envs). X (S,B,D) normalised features,
        E (S,B,e) extrinsics, EST (B,) bool, F (S,B) episode-start flags, ast0 adapter state at the chunk start.
        Returns mu (S,B,12), hidden act, enc act, adapter loss, ROA regulariser."""
        S, B = X.shape[0], X.shape[1]
        ast, zh = ast0, []
        for t in range(S):
            keep = (1.0 - F[t]).unsqueeze(-1)
            ast = {k: v * keep for k, v in ast.items()}
            z, ast, _ = self.adapter.step(self.proprio_now(X[t]), ast)
            zh.append(z)
        zh = torch.stack(zh)
        zp = self.encoder(E)
        zz = torch.where(EST.view(1, B, 1), zh.detach(), zp)
        xin = self.with_z(X.reshape(S * B, -1), zz.reshape(S * B, -1))
        mu, _, ac, en = self.base.step(xin, self.base.zero_state(S * B, X.device))
        ad = ((zh - zp.detach()) ** 2).mean()
        rg = ((zp - zh.detach()) ** 2).mean()
        return mu.reshape(S, B, -1), ac, en, ad, rg

    def layer_sizes(self):
        return self.base.layer_sizes()

    # ------------------------------------------------------------------ init from a distilled actor
    @torch.no_grad()
    def init_from(self, student: TerrainStudent):
        """Copy a distilled (z-free) DirectSNN actor; z input weights start at zero (identical behaviour at z = 0)."""
        b = self.base
        sd_old = student.state_dict()
        sd_new = b.state_dict()
        k = self.k
        for name, v in sd_old.items():
            w = sd_new[name]
            if w.shape == v.shape:
                w.copy_(v)
                continue
            if name == "obs_mean" or name == "obs_std":
                fill = 0.0 if name == "obs_mean" else 1.0
                if self.perceptive:
                    w.copy_(torch.cat([v[:PROPRIO], torch.full((k,), fill, device=v.device, dtype=v.dtype), v[PROPRIO:]]))
                else:
                    w.copy_(torch.cat([v, torch.full((k,), fill, device=v.device, dtype=v.dtype)]))
            elif w.dim() == 2 and w.shape[0] == v.shape[0] and w.shape[1] == v.shape[1] + k:
                w.zero_()
                w[:, : v.shape[1]].copy_(v)   # z columns appended at the END of this matrix (see below)
            else:
                raise ValueError(f"cannot map {name}: {tuple(v.shape)} -> {tuple(w.shape)}")
        b.load_state_dict(sd_new)
