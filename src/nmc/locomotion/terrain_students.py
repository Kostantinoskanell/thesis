"""T1 terrain-walker students (pure torch; runs in the Isaac env and in the Windows nmc env).

Arms (PLAN §2.2):
  p_snn : PopSAN T=2 + carried membrane, input = policy obs 235 (proprio 48 + height scan 187)
  p_mlp : ELU MLP 256-128-128, input 235
  b_snn : PopSAN T=2 + carry, input = proprio 48 x last H=5 frames (240)
  b_mlp : ELU MLP 256-128-128, input 240 (same stack)
  b_gru : GRU(128) -> ELU 128-128 -> 12, input proprio 48

Uniform interface (TerrainStudent):
  feats(obs235, hist)            -> arm input from the raw policy obs (+ the arm's frame history)
  step(x, state) -> (a, state, act, enc_act)     one control step, explicit state
  zero_state(B) / mask_state(state, keep)        state handling for carry / GRU (None for MLP)
Observation normalisation (mean/std over the arm input) is stored in buffers and frozen after
it is first fitted (from teacher-driven data at the start of DAgger).
"""
from __future__ import annotations

import torch
import torch.nn as nn

from nmc.locomotion.popsan_actor import PopSpikingActorNet

PROPRIO = 48
SCAN = 187
OBS = PROPRIO + SCAN
ACT = 12
HIST = 5
HIDDEN = (256, 128, 128)

ARMS = ("p_snn", "p_mlp", "b_snn", "b_mlp", "b_gru", "p_dsnn", "b_dsnn")
# p_dsnn / b_dsnn (T1-S, PLAN 8): terrain_snn2.DirectSNN (direct current input, membrane readout, learnable
# leak / threshold); variant options: T<n>, h<a-b-c>, scan<n>, alif, bn, cnt (spike-count population readout)


def arm_in_dim(arm: str) -> int:
    if arm.startswith("p_"):
        return OBS
    if arm == "b_gru":
        return PROPRIO
    return PROPRIO * HIST


def _mlp(i, hidden, o):
    layers, d = [], i
    for h in hidden:
        layers += [nn.Linear(d, h), nn.ELU()]
        d = h
    layers.append(nn.Linear(d, o))
    return nn.Sequential(*layers)


def parse_variant(arm: str):
    """'p_snn+T4+fan+pop20+h256-256-256' -> ('p_snn', {T, fan, in_pop, hidden}). SNN variants for the T1 stop-rule
    attempt-B pilot (PLAN section 7). Base arms are unchanged."""
    base, *opts = arm.split("+")
    v = {}
    for o in opts:
        if o.startswith("T"):
            v["T"] = int(o[1:])
        elif o == "fan":
            v["fan"] = True
        elif o.startswith("pop"):
            v["in_pop"] = int(o[3:])
        elif o.startswith("scan"):
            v["scan_enc"] = int(o[4:])
        elif o == "alif":
            v["alif"] = True
        elif o == "bn":
            v["bn"] = True
        elif o == "cnt":
            v["readout"] = "cnt"
        elif o == "nc":
            v["carry"] = False
        elif o.startswith("z"):
            v["z_dim"] = int(o[1:])
        elif o.startswith("h"):
            v["hidden"] = tuple(int(x) for x in o[1:].split("-"))
        elif o.startswith("wg"):
            v["weight_gain"] = float(o[2:])
        else:
            raise ValueError(f"unknown variant option {o!r} in {arm!r}")
    return base, v


class TerrainStudent(nn.Module):
    def __init__(self, arm: str, T: int = 2, hidden=HIDDEN):
        super().__init__()
        base, var = parse_variant(arm)
        assert base in ARMS, arm
        T = var.get("T", T)
        hidden = var.get("hidden", hidden)
        self.base_arm = base
        self.arm = arm
        self.z_dim = var.get("z_dim", 0)   # T1-S RMA latent input (terrain_rma.RMAStudent inserts it)
        self.in_dim = arm_in_dim(base) + self.z_dim
        self.spiking = base.endswith("snn")
        self.direct = base.endswith("dsnn")
        self.uses_hist = base in ("b_snn", "b_mlp", "b_dsnn")
        self.register_buffer("obs_mean", torch.zeros(self.in_dim))
        self.register_buffer("obs_std", torch.ones(self.in_dim))
        self.register_buffer("norm_fitted", torch.zeros(()))
        if self.direct:
            from nmc.locomotion.terrain_snn2 import DirectSNN
            self.net = DirectSNN(self.in_dim, ACT, hidden=tuple(var.get("hidden", (256, 256, 256))), T=T,
                                 alif=var.get("alif", False), bn=var.get("bn", False),
                                 readout=var.get("readout", "mem"), scan_enc=var.get("scan_enc", 0), proprio_dim=PROPRIO + self.z_dim,
                                 carry=var.get("carry", True))
        elif self.spiking:
            in_pop = var.get("in_pop", 10)
            kw = {}
            if in_pop != 10:  # keep PopSAN's field width relative to the spacing of the means
                kw["enc_sigma"] = 0.3872983 * 9.0 / (in_pop - 1)
            if "weight_gain" in var:
                kw["weight_gain"] = var["weight_gain"]
            self.net = PopSpikingActorNet(obs_dim=self.in_dim, act_dim=ACT, hidden=tuple(hidden), in_pop=in_pop,
                                          out_pop=10, T=T, decoder_tanh=False, actor_lr_scale=1.0, **kw)
            if var.get("fan"):
                # first-layer drive scaled to L9's fan-in (48 x 10 = 480 encoder neurons): with 2350 inputs the
                # stock init drives ~40-50 % of hidden neurons and leaves few in the surrogate window
                import math as _m
                with torch.no_grad():
                    self.net.fc[0].weight.mul_(_m.sqrt(480.0 / (self.in_dim * in_pop)))
        elif base == "b_gru":
            self.gru = nn.GRU(self.in_dim, 128, batch_first=False)
            self.head = _mlp(128, (128, 128), ACT)
        else:
            self.net = _mlp(self.in_dim, hidden, ACT)

    # ---------------- inputs ----------------
    def new_hist(self, B, device):
        return torch.zeros(B, HIST, PROPRIO, device=device) if self.uses_hist else None

    def push_hist(self, hist, obs235, reset_mask=None):
        """Shift in the current proprio frame. On reset, fill the whole history with it."""
        if hist is None:
            return None
        p = obs235[:, :PROPRIO]
        hist = torch.roll(hist, shifts=1, dims=1)
        hist[:, 0] = p
        if reset_mask is not None and reset_mask.any():
            hist[reset_mask] = p[reset_mask].unsqueeze(1).expand(-1, HIST, -1)
        return hist

    def raw_feats(self, obs235, hist=None):
        if self.base_arm.startswith("p_"):
            return obs235
        if self.base_arm == "b_gru":
            return obs235[:, :PROPRIO]
        return hist.reshape(hist.shape[0], -1)

    def fit_norm(self, x: torch.Tensor):
        x = x.float()
        self.obs_mean.copy_(x.mean(0))
        std = x.std(0)
        # commands (dims 9:12 of each proprio frame) can be narrow -> floor the std
        self.obs_std.copy_(std.clamp(min=0.05))
        self.norm_fitted.fill_(1.0)

    def normalize(self, x):
        return ((x - self.obs_mean) / (self.obs_std + 1e-2)).clamp(-6.0, 6.0)

    # ---------------- state ----------------
    def zero_state(self, B, device):
        if self.direct:
            return self.net.zero_state(B, device)
        if self.spiking:
            return self.net.zero_state(B, device, torch.float32)
        if self.base_arm == "b_gru":
            return torch.zeros(1, B, 128, device=device)
        return None

    def mask_state(self, state, keep):
        """keep: (B,) float 1 = keep, 0 = reset to zero."""
        if state is None:
            return None
        if self.direct:
            k = keep.unsqueeze(-1)
            return {n: t * k for n, t in state.items()}
        if self.spiking:
            k = keep.unsqueeze(-1)
            return {"v_enc": state["v_enc"] * k, "cur": [c * k for c in state["cur"]],
                    "volt": [v * k for v in state["volt"]], "spk": [s * k for s in state["spk"]]}
        return state * keep.view(1, -1, 1)

    def detach_state(self, state):
        if state is None:
            return None
        if self.direct:
            return {n: t.detach() for n, t in state.items()}
        if self.spiking:
            return {"v_enc": state["v_enc"].detach(), "cur": [c.detach() for c in state["cur"]],
                    "volt": [v.detach() for v in state["volt"]], "spk": [s.detach() for s in state["spk"]]}
        return state.detach()

    # ---------------- step ----------------
    def step(self, xn, state, record=False):
        """xn: normalised input (B, D). Returns action, new_state, hidden activity, encoder activity[, counts]."""
        zero = xn.new_zeros(())
        if self.direct:
            return self.net.step(xn, state, record=record)
        if self.spiking:
            if record:
                a, st, act, counts = self.net.step(xn, state, record=True)
                return a, st, act, self.net._last_enc_activity, counts
            a, st, act = self.net.step(xn, state)
            return a, st, act, self.net._last_enc_activity
        if self.base_arm == "b_gru":
            y, h = self.gru(xn.unsqueeze(0), state)
            a = self.head(y[0])
            return (a, h, zero, zero, None) if record else (a, h, zero, zero)
        a = self.net(xn)
        return (a, None, zero, zero, None) if record else (a, None, zero, zero)

    def layer_sizes(self):
        if not self.spiking:
            return None
        if self.direct:
            return self.net.layer_sizes()
        n = self.net
        return [n.obs_dim * n.in_pop] + [fc.out_features for fc in n.fc]


def save_student(path, student: TerrainStudent, extra: dict | None = None):
    torch.save({"arm": student.arm, "state_dict": student.state_dict(), **(extra or {})}, path)


def load_student(path, device="cpu") -> TerrainStudent:
    blob = torch.load(path, map_location=device, weights_only=False)
    if blob["arm"].startswith("rma-"):
        from nmc.locomotion.terrain_rma import RMAStudent
        s = RMAStudent(blob["arm"]).to(device)
        s.load_state_dict(blob["state_dict"])
        s.eval()
        return s
    s = TerrainStudent(blob["arm"]).to(device)
    s.load_state_dict(blob["state_dict"])
    s.eval()
    return s


class TeacherMLP(nn.Module):
    """The rsl_rl teacher actor (235-512-256-128-12 ELU, no obs normalisation in stock cfg)."""

    def __init__(self):
        super().__init__()
        self.mlp = _mlp(OBS, (512, 256, 128), ACT)

    def forward(self, obs):
        return self.mlp(obs)


def load_teacher(ckpt_path, device="cpu") -> TeacherMLP:
    sd = torch.load(ckpt_path, map_location=device, weights_only=False)
    asd = sd.get("actor_state_dict", sd)
    t = TeacherMLP().to(device)
    mlp_sd = {k[len("mlp."):]: v for k, v in asd.items() if k.startswith("mlp.")}
    t.mlp.load_state_dict(mlp_sd)
    t.eval()
    norm = {k: v for k, v in asd.items() if "normalizer" in k}
    if any(v.numel() > 1 for v in norm.values()):
        raise RuntimeError(f"teacher has an obs normaliser {list(norm)}: not supported by TeacherMLP")
    return t
