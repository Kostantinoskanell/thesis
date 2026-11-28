"""L9: checkpoint loading (torch .pt written by scripts/l9_distill.py -> NumPy deploy policies)
and the training / collection command distribution."""
from __future__ import annotations

import numpy as np

from nmc.locomotion.np_popsan import NpMLP, NpPopSAN

# command distribution for collection (Playground-style: per-component on/off, uniform amplitude)
CMD_A = np.array([1.2, 0.6, 1.0])
CMD_B = np.array([0.8, 0.35, 0.5])


def sample_command(rng: np.random.Generator) -> np.ndarray:
    if rng.random() < 0.1:
        return np.zeros(3)
    on = rng.random(3) < CMD_B
    return np.where(on, rng.uniform(-CMD_A, CMD_A), 0.0)


def load_blob(path: str):
    import torch
    return torch.load(path, map_location="cpu", weights_only=False)


def load_policy(path: str, name: str | None = None, T: int | None = None, carry: bool | None = None):
    """Build the NumPy deploy policy from an l9_distill.py checkpoint."""
    blob = load_blob(path)
    sd = {k: v.numpy() for k, v in blob["state_dict"].items()}
    kind = blob["kind"]
    nm = name or blob.get("name", path)
    if kind == "mlp":
        return NpMLP(sd, blob["obs_mean"].numpy(), blob["obs_std"].numpy(), name=nm)
    TT = int(blob["T"] if T is None else T)
    cc = bool(blob["carry"] if carry is None else carry)
    if kind == "snn":
        return NpPopSAN(sd, TT, cc, blob["obs_mean"].numpy(), blob["obs_std"].numpy(), name=nm)
    if kind == "cpg_snn":
        from nmc.locomotion.mujoco_cpg import NpCPGResidual
        return NpCPGResidual(blob, sd, TT, cc, name=nm)
    raise ValueError(f"unknown checkpoint kind {kind!r}")
