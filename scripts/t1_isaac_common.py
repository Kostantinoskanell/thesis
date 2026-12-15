"""T1 shared Isaac-side helpers (import AFTER AppLauncher has started).

Policy runners with per-env state (teacher MLP, students with history / carried state),
terrain height-map export by ray casting the ground mesh, and small env utilities.
"""
from __future__ import annotations

import numpy as np
import torch

from nmc.locomotion.terrain_students import TerrainStudent, load_student, load_teacher


class PolicyRunner:
    """Uniform closed-loop actor. kind = 'teacher' or a student arm; path = checkpoint."""

    def __init__(self, kind: str, path: str, num_envs: int, device: str, student: TerrainStudent | None = None):
        self.kind = kind
        self.N = num_envs
        self.device = device
        if kind == "teacher":
            self.model = load_teacher(path, device)
            self.student = None
        else:
            self.student = student if student is not None else load_student(path, device)
            self.model = self.student
        self.reset(None)
        self.counts = None
        self.count_steps = 0

    def reset(self, mask: torch.Tensor | None):
        """mask None = all envs. Reset is applied lazily at the next act() (Isaac returns the
        post-reset observation together with done)."""
        if self.student is None:
            return
        if mask is None:
            self.hist = self.student.new_hist(self.N, self.device)
            self.state = self.student.zero_state(self.N, self.device)
            self.pending = torch.ones(self.N, dtype=torch.bool, device=self.device)
        else:
            self.pending |= mask

    @torch.no_grad()
    def act(self, obs: torch.Tensor, record: bool = False) -> torch.Tensor:
        if self.student is None:
            return self.model(obs)
        s = self.student
        self.hist = s.push_hist(self.hist, obs, self.pending)
        self.state = s.mask_state(self.state, (~self.pending).float())
        self.pending = torch.zeros_like(self.pending)
        x = s.normalize(s.raw_feats(obs, self.hist))
        if record and s.spiking:
            a, self.state, _, _, counts = s.step(x, self.state, record=True)
            c = np.asarray(counts, dtype=np.float64)
            self.counts = c if self.counts is None else self.counts + c
            self.count_steps += obs.shape[0]
        else:
            a, self.state, _, _ = s.step(x, self.state)
        return a

    def spike_rates(self):
        """Per-layer hard spike rate per tick: [encoder, h1, h2, h3, out]."""
        if self.counts is None:
            return None
        sizes = self.student.layer_sizes()
        T = self.student.net.T
        return [float(c / (self.count_steps * T * n)) for c, n in zip(self.counts, sizes)]


def ground_mesh():
    from isaaclab.sensors import RayCaster
    return RayCaster.meshes["/World/ground"]


def export_heightmap(center_xy, x_range=(-5.0, 7.0), y_range=(-5.0, 5.0), res=0.02, device="cuda:0"):
    """Ray-cast the ground mesh on a regular grid around a tile centre. Returns (H[ny, nx], x0, y0, res)
    with H[j, i] the ground height at (x0 + i*res, y0 + j*res) in world coordinates."""
    from isaaclab.utils.warp import raycast_mesh
    xs = torch.arange(x_range[0], x_range[1] + 1e-9, res, device=device) + float(center_xy[0])
    ys = torch.arange(y_range[0], y_range[1] + 1e-9, res, device=device) + float(center_xy[1])
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    starts = torch.stack([gx.flatten(), gy.flatten(), torch.full_like(gx.flatten(), 20.0)], -1).contiguous()
    dirs = torch.zeros_like(starts)
    dirs[:, 2] = -1.0
    hits = raycast_mesh(starts, dirs, ground_mesh())[0]
    h = hits[:, 2].reshape(gy.shape)
    h = torch.where(torch.isfinite(h), h, torch.full_like(h, -1.0))
    return h.cpu().numpy().astype(np.float32), float(xs[0]), float(ys[0]), res


def random_episode_lengths(env):
    """rsl_rl-style de-synchronisation of episode ends at the start of training."""
    env.episode_length_buf = torch.randint_like(env.episode_length_buf, high=int(env.max_episode_length))
