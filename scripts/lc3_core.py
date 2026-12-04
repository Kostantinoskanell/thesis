"""L-C3 (speed tracking): additive wrapper around the L-C / L-C2 full-stack episode.

Nothing shared is edited. scripts/lc_core.py (hash-locked by L-C) and scripts/lc2_core.py (hash-locked by L-C2)
are used read-only through lc2_core.run_episode2, which sets lc_core.WALKER_CKPT per episode.

Arms (L-C3 evaluation; walker training seed k goes with navigator net k, as in L-C / L-C2):
  b_teacher  Playground MLP teacher walker (= L-C / L-C2 arm b, = P2 condition)
  c_snn      original L9 spiking walker t2c_sp_s{k}, float (= L-C / L-C2 arm c)
  e_lc2      L-C2 walker lc2_s{k}, float (= L-C2 arm e)
  n_lc3      the L-C3 speed-tracking walker chosen by the screening rule (checkpoint pattern from choice.json)
  g_tslow    speed-matched teacher: the teacher walker with every forward command component scaled by
             s (vx -> s * vx; vy and yaw rate unchanged), s from the calibration rule (choice.json)

Command scaling (g_tslow and the calibration arms) is done by temporarily replacing
nmc.platform.go2_rl_walker.Go2RLWalker.set_command for the duration of ONE episode in the (single-threaded)
worker and restoring it afterwards. The navigator, the env and the episode logic are untouched; the walker
simply receives s * vx. lc_core's tracking error is then measured against the command the walker received.

Walker "gain" variants (screening candidate S1) are ordinary checkpoints whose observation normalisation for the
forward-command input (obs index 45) is rewritten so that the network sees g * vx (see `gain_checkpoint`):
(g c - m) / (s + 0.01) = (c - m/g) / ((s + 0.01)/g), i.e. mean' = m/g, std' = (s + 0.01)/g - 0.01.

Memory: lc_core.run_episode leaks its env through a reference cycle (D33); `task_gc` runs gc.collect() after
every episode.
"""
from __future__ import annotations

import gc
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src")); sys.path.insert(0, os.path.join(ROOT, "scripts"))

import numpy as np

import lc2_core  # noqa: E402  (hash-locked by L-C2; used read-only)

D3 = os.path.join(ROOT, "archive", "LC3_speed_tracking")
CHOICE = os.path.join(D3, "choice.json")
ARMS3 = ("b_teacher", "c_snn", "e_lc2", "n_lc3", "g_tslow")
ARM3_LABEL = {"b_teacher": "(b) MLP teacher walker", "c_snn": "(c) original spiking t2c_sp",
              "e_lc2": "(e) L-C2 spiking walker", "n_lc3": "(n) L-C3 speed-tracking walker",
              "g_tslow": "(g) speed-matched teacher"}
ORIG_CKPT = lc2_core.ORIG_CKPT
LC2_CKPT = lc2_core.LC2_CKPT
FWD_IDX = 45                       # forward-command entry of the 48-d walker observation


def load_choice(path: str = CHOICE) -> dict:
    with open(path) as fh:
        return json.load(fh)


def arm_config(arm: str, choice: dict | None = None) -> dict:
    """-> dict(base=<lc2_core arm>, walker_ckpt=<pattern or None>, cmd_scale=<float>)"""
    if arm == "b_teacher":
        return dict(base="b_teacher", walker_ckpt=None, cmd_scale=1.0)
    if arm == "c_snn":
        return dict(base="c_snn", walker_ckpt=ORIG_CKPT, cmd_scale=1.0)
    if arm == "e_lc2":
        return dict(base="e_lc2", walker_ckpt=LC2_CKPT, cmd_scale=1.0)
    choice = choice if choice is not None else load_choice()
    if arm == "n_lc3":
        return dict(base="c_snn", walker_ckpt=os.path.join(ROOT, choice["n_lc3_ckpt"]), cmd_scale=1.0)
    if arm == "g_tslow":
        return dict(base="b_teacher", walker_ckpt=None, cmd_scale=float(choice["teacher_scale"]))
    raise ValueError(arm)


class _ScaledCommand:
    """Context manager: Go2RLWalker.set_command(vx, vy, om) -> (s * vx, vy, om) for one episode."""

    def __init__(self, s: float):
        self.s = float(s)

    def __enter__(self):
        from nmc.platform import go2_rl_walker as m
        self.m, self.orig = m, m.Go2RLWalker.set_command
        if self.s != 1.0:
            s, orig = self.s, self.orig

            def set_command(bot, vx, vy=0.0, omega=0.0):
                return orig(bot, s * vx, vy, omega)

            m.Go2RLWalker.set_command = set_command
        return self

    def __exit__(self, *exc):
        self.m.Go2RLWalker.set_command = self.orig
        return False


def run_raw(base: str, net: int, seed: int, walker_ckpt: str | None = None, cmd_scale: float = 1.0,
            keep_traj: bool = False, frame_cb=None, label: str | None = None) -> dict:
    """One full-stack episode: lc2_core.run_episode2(base, ...) with an optional forward-command scale."""
    with _ScaledCommand(cmd_scale):
        row = lc2_core.run_episode2(base, net, seed, keep_traj=keep_traj, frame_cb=frame_cb, walker_ckpt=walker_ckpt)
    row["arm"] = label or base
    row["cmd_scale"] = float(cmd_scale)
    return row


def run_episode3(arm: str, net: int, seed: int, keep_traj: bool = False, frame_cb=None, choice: dict | None = None):
    cfg = arm_config(arm, choice)
    return run_raw(cfg["base"], net, seed, cfg["walker_ckpt"], cfg["cmd_scale"], keep_traj, frame_cb, label=arm)


def task_gc(fn, *a, **kw):
    try:
        return fn(*a, **kw)
    finally:
        gc.collect()


# --------------------------------------------------------------------------- gain checkpoints (candidate S1)
def gain_blob(blob: dict, g: float) -> dict:
    """Copy of an l9_distill checkpoint whose network sees g * forward command (obs index 45)."""
    import torch
    out = dict(blob)
    m = blob["obs_mean"].clone().double(); s = blob["obs_std"].clone().double()
    m[FWD_IDX] = m[FWD_IDX] / g
    s[FWD_IDX] = (s[FWD_IDX] + 0.01) / g - 0.01
    out["obs_mean"] = m.to(blob["obs_mean"].dtype)
    out["obs_std"] = s.to(blob["obs_std"].dtype)
    out["name"] = f"{blob.get('name', 'walker')}_gain{g:.3f}"
    out["meta"] = dict(blob.get("meta", {}), lc3_fwd_gain=float(g))
    if not torch.isfinite(out["obs_std"]).all() or float(out["obs_std"][FWD_IDX]) <= -0.01:
        raise ValueError("invalid gain")
    return out


def gain_checkpoint(src: str, g: float, dst: str) -> str:
    import torch
    from nmc.locomotion.l9_io import load_blob
    if os.path.exists(dst):
        return dst
    os.makedirs(os.path.dirname(os.path.abspath(dst)), exist_ok=True)
    torch.save(gain_blob(load_blob(src), g), dst)
    return dst


# --------------------------------------------------------------------------- per-arm summaries (calibration / screening)
def speed(rows) -> float:
    """In-stack mean speed = total path / total time (L-C2 exploratory definition)."""
    t = sum(r["t"] for r in rows)
    return float(sum(r["path_m"] for r in rows) / t) if t > 0 else float("nan")


def hazard_dyn_per_100s(rows) -> float:
    t = sum(r["t"] for r in rows)
    return float(100.0 * sum(r["kind"] == "dynamic" for r in rows) / t) if t > 0 else float("nan")


def summarize(rows) -> dict:
    n = len(rows)
    return {"n": n, "speed": speed(rows), "success": 100.0 * sum(r["reached"] for r in rows) / n,
            "fall": 100.0 * sum(r["fell"] for r in rows) / n,
            "coll_dynamic": 100.0 * sum(r["kind"] == "dynamic" for r in rows) / n,
            "coll_static": 100.0 * sum(r["kind"] == "static" for r in rows) / n,
            "hazard_dyn_100s": hazard_dyn_per_100s(rows),
            "walk_nj_step": float(np.sum([r["walk_nj_regs"] * r["ticks"] for r in rows]) / max(sum(r["ticks"] for r in rows), 1))}


def interp_to_target(xs, ys, target: float, ndigits: int = 3) -> float:
    """Linear interpolation of the grid value x at which y(x) = target, between the two bracketing grid points
    (y assumed monotone over the bracket); outside the grid -> the nearest end point."""
    xs, ys = np.asarray(xs, float), np.asarray(ys, float)
    o = np.argsort(xs); xs, ys = xs[o], ys[o]
    for i in range(len(xs) - 1):
        lo, hi = sorted((ys[i], ys[i + 1]))
        if lo <= target <= hi and ys[i] != ys[i + 1]:
            x = xs[i] + (target - ys[i]) * (xs[i + 1] - xs[i]) / (ys[i + 1] - ys[i])
            return round(float(x), ndigits)
    return round(float(xs[np.argmin(np.abs(ys - target))]), ndigits)
