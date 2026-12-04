"""L-C2 (closed-loop DAgger for the spiking walker): additive wrapper around the hash-locked L-C episode.

scripts/lc_core.py is hash-locked in archive/LC_full_stack/preregistration.json and is NOT edited.
Its walker checkpoint is the module constant lc_core.WALKER_CKPT, read by lc_core.make_walker at call
time; this wrapper sets it per episode (single-threaded worker processes, restored afterwards), runs the
unchanged lc_core.run_episode, and relabels the arm.

Arms (L-C2):
  b_teacher  Playground MLP teacher walker (= L-C arm b, = P2 condition)
  c_snn      original L9 spiking walker t2c_sp_s{k}, float (= L-C arm c)
  e_lc2      L-C2 walker lc2_s{k} (closed-loop DAgger fine-tune of t2c_sp_s{k}), float
  f_lc2q8    the same L-C2 walker with int8 per-tensor weights (l9_variants 'q8', = L-C arm d recipe)
Walker training seed k goes with navigator net k (as in L-C).

Recording (data collection only): `record=True` swaps lc_core.WalkerAdapter for a subclass that stores
every 50 Hz walker observation and the action the walker applied (the student acts: DAgger beta = 0).
The episode logic is unchanged; only a copy of what the walker sees/does is kept.

Memory: lc_core.run_episode leaks its env through a closure reference cycle (D33,
docs/debug-log/2026-12-03_lc-worker-memory-leak.md); every caller here runs gc.collect() after each episode.
"""
from __future__ import annotations

import gc
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src")); sys.path.insert(0, os.path.join(ROOT, "scripts"))

import numpy as np

import lc_core  # noqa: E402  (hash-locked; used read-only)

ARMS2 = ("b_teacher", "c_snn", "e_lc2", "f_lc2q8")
ARM2_LABEL = {"b_teacher": "(b) MLP teacher walker", "c_snn": "(c) original spiking t2c_sp, float",
              "e_lc2": "(e) L-C2 spiking walker, float", "f_lc2q8": "(f) L-C2 spiking walker, int8"}
ORIG_CKPT = os.path.join(ROOT, "data", "l9_final", "t2c_sp_s{k}.pt")
LC2_CKPT = os.path.join(ROOT, "data", "lc2_final", "lc2_s{k}.pt")
_BASE_ARM = {"b_teacher": "b_teacher", "c_snn": "c_snn", "d_snn8": "d_snn8", "e_lc2": "c_snn", "f_lc2q8": "d_snn8"}


class RecordingAdapter(lc_core.WalkerAdapter):
    """lc_core.WalkerAdapter + a copy of (obs, applied action, teacher label) per walker tick.
    The teacher label is computed on the float64 observation, as in scripts/l9_collect.py."""
    buf_obs: list = []
    buf_act: list = []
    buf_lab: list = []
    teacher = None

    def __call__(self, obs):
        a = super().__call__(obs)
        if RecordingAdapter.teacher is None:
            from nmc.locomotion.mujoco_walker import TeacherPolicy
            RecordingAdapter.teacher = TeacherPolicy()
        RecordingAdapter.buf_obs.append(np.asarray(obs, np.float32).copy())
        RecordingAdapter.buf_act.append(np.asarray(a, np.float32).copy())
        RecordingAdapter.buf_lab.append(RecordingAdapter.teacher.act(np.asarray(obs, np.float64)[None])[0].astype(np.float32))
        return a


def run_episode2(arm: str, net: int, seed: int, keep_traj: bool = False, frame_cb=None,
                 walker_ckpt: str | None = None, record: bool = False):
    """Run one L-C episode with the L-C2 arm set. walker_ckpt (pattern with {k}) overrides the arm's default.
    Returns row, or (row, obs (n, 48) f32, applied (n, 12) f32, teacher label (n, 12) f32) if record."""
    if arm not in _BASE_ARM:
        raise ValueError(arm)
    base = _BASE_ARM[arm]
    ckpt = walker_ckpt or (LC2_CKPT if arm in ("e_lc2", "f_lc2q8") else ORIG_CKPT)
    old_ckpt, old_adapter = lc_core.WALKER_CKPT, lc_core.WalkerAdapter
    lc_core.WALKER_CKPT = ckpt
    if record:
        if base == "b_teacher":
            raise ValueError("recording is for spiking-walker rollouts")
        RecordingAdapter.buf_obs, RecordingAdapter.buf_act, RecordingAdapter.buf_lab = [], [], []
        lc_core.WalkerAdapter = RecordingAdapter
    try:
        row = lc_core.run_episode(base, net, seed, keep_traj=keep_traj, frame_cb=frame_cb)
    finally:
        lc_core.WALKER_CKPT, lc_core.WalkerAdapter = old_ckpt, old_adapter
    row["arm"] = arm
    row["walker_ckpt"] = os.path.relpath(ckpt.format(k=net), ROOT) if base != "b_teacher" else "teacher"
    if record:
        o = np.stack(RecordingAdapter.buf_obs) if RecordingAdapter.buf_obs else np.zeros((0, 48), np.float32)
        a = np.stack(RecordingAdapter.buf_act) if RecordingAdapter.buf_act else np.zeros((0, 12), np.float32)
        y = np.stack(RecordingAdapter.buf_lab) if RecordingAdapter.buf_lab else np.zeros((0, 12), np.float32)
        RecordingAdapter.buf_obs, RecordingAdapter.buf_act, RecordingAdapter.buf_lab = [], [], []
        assert len(o) == row["ticks"], (len(o), row["ticks"])
        return row, o, a, y
    return row


def task_gc(*a, **kw):
    """run_episode2, then free the leaked env/model/data cycle before the next task (D33)."""
    try:
        return run_episode2(*a, **kw)
    finally:
        gc.collect()
