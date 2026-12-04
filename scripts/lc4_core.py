"""L-C4 (turn tracking): additive wrapper around the L-C / L-C2 / L-C3 full-stack episode with an in-stack turn recorder.

Nothing shared is edited. Episodes run through lc3_core.run_raw -> lc2_core.run_episode2 -> lc_core.run_episode
(all hash-locked, used read-only).

In-stack recorder (`record=True`): for ONE episode, nmc.platform.go2_rl_walker.Go2RLWalker.step is wrapped at class
level (restored afterwards) so that after every 50 Hz walker tick the command the walker received (bot.cmd) and the
achieved body-frame forward speed (local_linvel x) and yaw rate (gyro z) are copied. lc_core's own per-tick wrapper
binds `bot.step` after the patch, so it wraps the recorder; the dynamics are untouched (parity-checked against
archived rows). The episode row gets these extra fields:
  turn_ticks        ticks with a turn command (|c_wz| > 0.5)
  turn_wz_signed    mean of wz * sign(c_wz) over those ticks (achieved yaw rate toward the commanded side, rad/s)
  turn_wz_cmd       mean |c_wz| over those ticks
  turn_vx           mean forward speed over those ticks (m/s; navigator commands 0.3 there)
  turn_vx_cmd       mean c_x over those ticks
  fwd_ticks / fwd_vx / fwd_vx_cmd   same for pure forward ticks (c_x > 0.5, |c_wz| < 0.5)
  turn_age_wz       mean signed yaw rate by ticks since the turn command started: bins [0-1, 2-4, 5-9, 10-24, 25+]
  turn_age_n        tick counts per bin
  turn_bouts / turn_bout_ticks_mean   number of turn bouts and their mean length

Arms (walker seed k goes with navigator net k):
  b_teacher, c_snn (t2c_sp_s{k}), e_lc2 (lc2_s{k}), y_lc4 (choice.json), g_tslow (teacher, forward command x 0.874 =
  the L-C3 calibration, archive/LC3_speed_tracking/choice.json)
"""
from __future__ import annotations

import gc
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src")); sys.path.insert(0, os.path.join(ROOT, "scripts"))

import numpy as np

import lc3_core  # noqa: E402  (hash-locked by L-C3; used read-only)

D4 = os.path.join(ROOT, "archive", "LC4_turn_tracking")
CHOICE4 = os.path.join(D4, "choice.json")
ARMS4 = ("b_teacher", "c_snn", "e_lc2", "y_lc4", "g_tslow")
ARM4_LABEL = {"b_teacher": "(b) MLP teacher walker", "c_snn": "(c) original spiking t2c_sp",
              "e_lc2": "(e) L-C2 spiking walker", "y_lc4": "(y) L-C4 chosen walker",
              "g_tslow": "(g) speed-matched teacher (L-C3, x0.874)"}
AGE_BINS = (0, 2, 5, 10, 25, 10 ** 9)
LC3_SCALE = 0.874


def arm_config(arm: str, choice: dict | None = None) -> dict:
    if arm == "b_teacher":
        return dict(base="b_teacher", walker_ckpt=None, cmd_scale=1.0)
    if arm == "c_snn":
        return dict(base="c_snn", walker_ckpt=lc3_core.ORIG_CKPT, cmd_scale=1.0)
    if arm == "e_lc2":
        return dict(base="c_snn", walker_ckpt=lc3_core.LC2_CKPT, cmd_scale=1.0)
    if arm == "g_tslow":
        return dict(base="b_teacher", walker_ckpt=None, cmd_scale=LC3_SCALE)
    if arm == "y_lc4":
        choice = choice if choice is not None else json.load(open(CHOICE4))
        return dict(base="c_snn", walker_ckpt=os.path.join(ROOT, choice["y_lc4_ckpt"]), cmd_scale=1.0)
    raise ValueError(arm)


class TurnRecorder:
    """Context manager: record (cmd, vx, wz) after every Go2RLWalker.step of one episode."""

    def __enter__(self):
        from nmc.platform import go2_rl_walker as m
        self.m, self.orig = m, m.Go2RLWalker.step
        self.buf = []
        orig, buf = self.orig, self.buf

        def step(bot):
            st = orig(bot)
            buf.append((bot.cmd[0], bot.cmd[2], bot._sensor("local_linvel")[0], bot._sensor("gyro")[2]))
            return st

        m.Go2RLWalker.step = step
        return self

    def __exit__(self, *exc):
        self.m.Go2RLWalker.step = self.orig
        return False


def turn_metrics(buf) -> dict:
    a = np.asarray(buf, float).reshape(-1, 4)
    cx, cw, vx, wz = a.T if len(a) else (np.zeros(0),) * 4
    turn = np.abs(cw) > 0.5
    fwd = (cx > 0.5) & ~turn
    sgn = np.sign(cw)
    out = {"turn_ticks": int(turn.sum()), "fwd_ticks": int(fwd.sum())}
    out["turn_wz_signed"] = float((wz * sgn)[turn].mean()) if turn.any() else float("nan")
    out["turn_wz_cmd"] = float(np.abs(cw)[turn].mean()) if turn.any() else float("nan")
    out["turn_vx"] = float(vx[turn].mean()) if turn.any() else float("nan")
    out["turn_vx_cmd"] = float(cx[turn].mean()) if turn.any() else float("nan")
    out["fwd_vx"] = float(vx[fwd].mean()) if fwd.any() else float("nan")
    out["fwd_vx_cmd"] = float(cx[fwd].mean()) if fwd.any() else float("nan")
    # age since the current turn command (same signed command) started
    age = np.zeros(len(a), int)
    for i in range(1, len(a)):
        age[i] = age[i - 1] + 1 if (turn[i] and turn[i - 1] and sgn[i] == sgn[i - 1]) else 0
    starts = turn & np.r_[True, ~(turn[:-1] & (sgn[1:] == sgn[:-1]))] if len(a) else turn
    out["turn_bouts"] = int(starts.sum())
    out["turn_bout_ticks_mean"] = float(turn.sum() / starts.sum()) if starts.any() else float("nan")
    s_age, n_age = [], []
    for lo, hi in zip(AGE_BINS[:-1], AGE_BINS[1:]):
        m = turn & (age >= lo) & (age < hi)
        n_age.append(int(m.sum()))
        s_age.append(float((wz * sgn)[m].sum()))
    out["turn_age_wz_sum"], out["turn_age_n"] = s_age, n_age
    return out


def run_raw4(base, net, seed, walker_ckpt=None, cmd_scale=1.0, keep_traj=False, frame_cb=None, label=None,
             record=True):
    if not record:
        return lc3_core.run_raw(base, net, seed, walker_ckpt, cmd_scale, keep_traj, frame_cb, label)
    with TurnRecorder() as rec:
        row = lc3_core.run_raw(base, net, seed, walker_ckpt, cmd_scale, keep_traj, frame_cb, label)
    assert len(rec.buf) == row["ticks"], (len(rec.buf), row["ticks"])
    row.update(turn_metrics(rec.buf))
    return row


def run_episode4(arm, net, seed, keep_traj=False, frame_cb=None, choice=None, record=True):
    c = arm_config(arm, choice)
    return run_raw4(c["base"], net, seed, c["walker_ckpt"], c["cmd_scale"], keep_traj, frame_cb, arm, record)


def task_gc(fn, *a, **kw):
    try:
        return fn(*a, **kw)
    finally:
        gc.collect()


def pooled_turn(rows) -> dict:
    """Tick-weighted pooled turn metrics over episodes."""
    T = sum(r["turn_ticks"] for r in rows); F = sum(r["fwd_ticks"] for r in rows)
    w = lambda k, n: sum(r[k] * r[n] for r in rows if r[n] > 0) / max(sum(r[n] for r in rows), 1)
    age_n = np.sum([r["turn_age_n"] for r in rows], 0)
    age_s = np.sum([r["turn_age_wz_sum"] for r in rows], 0)
    return {"turn_ticks": int(T), "fwd_ticks": int(F), "turn_wz_signed": w("turn_wz_signed", "turn_ticks"),
            "turn_vx": w("turn_vx", "turn_ticks"), "fwd_vx": w("fwd_vx", "fwd_ticks"),
            "turn_bout_ticks_mean": T / max(sum(r["turn_bouts"] for r in rows), 1),
            "turn_frac": T / max(sum(r["ticks"] for r in rows), 1),
            "age_bins": list(AGE_BINS[:-1]), "age_wz": (age_s / np.maximum(age_n, 1)).tolist(), "age_n": age_n.tolist()}
