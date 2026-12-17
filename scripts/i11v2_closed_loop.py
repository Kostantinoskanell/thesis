"""I11v2-CL: Closed-Loop Spiking Hazard Reflex in MuJoCo Go2NavEnv.

Compares Frozen SNN v2 alone vs. matched hand-made disc blob tracker reflex vs. purely-spiking
I11v2 snn_delay_s0 Spiking Hazard Alarm reflex through the exact same evasive reflex pathway.

Usage:
  PYTHONPATH=src python scripts/i11v2_closed_loop.py selftest
  PYTHONPATH=src python scripts/i11v2_closed_loop.py screen --workers 4
  PYTHONPATH=src python scripts/i11v2_closed_loop.py run --workers 4
  PYTHONPATH=src python scripts/i11v2_closed_loop.py analyze
"""
from __future__ import annotations

import argparse
import concurrent.futures
import gc
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from i11v2_spiking_delay import (  # noqa: E402
    ARCH,
    D_MAX,
    MOD_DIR,
    N_EVT_CH,
    N_RAYS,
    OUT_SCALE,
    build_model,
)
from nmc.forecast.range_forecast import ANG, DT, RMAX, _warp_one  # noqa: E402

CL_DIR = ARCH / "closed_loop"
CL_DIR.mkdir(parents=True, exist_ok=True)
CONDS = {"none": 0.0, "fast_movers": 5.0, "pursuer": 0.45, "crowd": 9.0}
NETS = (0, 1, 2)
SCREEN_SEEDS = (197100, 197101)
TEST_SEEDS = tuple(range(197000, 197015))  # 15 fresh disjoint seeds x 3 nets x 4 eps = 180/cond = 720/arm

# Front-hemisphere ray indices (ANG = linspace(-pi, pi, 32, endpoint=False), idx 16 = 0 deg)
DEG = np.degrees(ANG)
FRONT_68 = np.where(np.abs(DEG) <= 68.0)[0]   # idx 10..22
FRONT_45 = np.where(np.abs(DEG) <= 45.0)[0]   # idx 12..20
LEFT_FRONT = np.where((DEG > 0.0) & (DEG <= 79.0))[0]    # idx 17..23
RIGHT_FRONT = np.where((DEG < 0.0) & (DEG >= -79.0))[0]  # idx 9..15


class OnlineSpikingDelayForecaster:
    """Exact single-step streaming version of I11v2 snn_delay_s0 (zero lookahead, snapped integer delays)."""

    def __init__(self, ckpt_path: Path):
        ck = torch.load(ckpt_path, weights_only=False, map_location="cpu")
        self.model = build_model(ck["kind"])
        self.model.load_state_dict(ck["state_dict"])
        self.model.eval()
        self.haz_thr = float(ck["best"]["haz_thr_1s"])
        # Precompute exact integer-snapped delay kernel (O, I, D_MAX, K)
        with torch.no_grad():
            self.w2d = self.model.delay_in.effective_kernel(sigma=0.2, snap=True)  # (48, 6, 8, 5)
            self.b_in = self.model.delay_in.bias.view(1, -1, 1)
            self.bv1 = torch.sigmoid(self.model.p_bv1)
            self.bv2 = torch.sigmoid(self.model.p_bv2)
            self.bv3 = torch.sigmoid(self.model.p_bv3)
            self.th1 = F.softplus(self.model.p_th1) + 0.1
            self.th2 = F.softplus(self.model.p_th2) + 0.1
            self.th3 = F.softplus(self.model.p_th3) + 0.1
            self.ba1 = F.softplus(self.model.p_ba1) * 0.5
            self.ba2 = F.softplus(self.model.p_ba2) * 0.5
            self.ba3 = F.softplus(self.model.p_ba3) * 0.5
            self.bo = torch.sigmoid(self.model.p_bo) * 0.5
        self.reset()

    def reset(self):
        c = self.model.c_hid
        self.v1 = torch.zeros(1, c, N_RAYS)
        self.a1 = torch.zeros(1, c, N_RAYS)
        self.s1 = torch.zeros(1, c, N_RAYS)
        self.v2 = torch.zeros(1, c, N_RAYS)
        self.a2 = torch.zeros(1, c, N_RAYS)
        self.v3 = torch.zeros(1, c, N_RAYS)
        self.a3 = torch.zeros(1, c, N_RAYS)
        self.u_res = torch.zeros(1, 3, N_RAYS)
        self.u_gate = torch.zeros(1, 3, N_RAYS)
        self.u_haz = torch.zeros(1, 3, N_RAYS)
        self.evt_buf = torch.zeros(1, N_EVT_CH, D_MAX, N_RAYS)
        self.prev_R = None
        self.prev_v = 0.0
        self.prev_w = 0.0
        self.t = 0

    def _encode_step(self, R: np.ndarray, v: float, w: float) -> np.ndarray:
        ev = np.zeros((N_EVT_CH, N_RAYS), dtype=np.float32)
        if self.prev_R is not None:
            dp = 0.5 * (self.prev_w + w) * DT
            d = 0.5 * (self.prev_v + v) * DT
            # Pose of prev frame expressed in current frame (exact match to odometry + rel_pose)
            dx = -d * math.cos(-0.5 * dp)
            dy = -d * math.sin(-0.5 * dp)
            dpsi = -dp
            Rw = np.empty(N_RAYS, dtype=np.float64)
            _warp_one(self.prev_R.astype(np.float64), dx, dy, dpsi, ANG, 0.3, Rw)
            valid = (R < RMAX - 1e-3) & (Rw < RMAX - 1e-3)
            dr = np.where(valid, R - Rw, 0.0)
            ev[0] = (dr < -0.025).astype(np.float32)
            ev[1] = (dr > 0.025).astype(np.float32)
            ev[2] = (dr < -0.10).astype(np.float32)
            ev[3] = (dr > 0.10).astype(np.float32)
            any_e = (ev[0] > 0) | (ev[1] > 0)
            edge = (np.abs(R - np.roll(R, 1)) > 0.30) | (np.abs(R - np.roll(R, -1)) > 0.30)
            ev[4] = (any_e & edge).astype(np.float32)
            ev[5] = (any_e & (R < 2.2)).astype(np.float32)
        self.prev_R = R.copy()
        self.prev_v = float(v)
        self.prev_w = float(w)
        return ev

    @torch.no_grad()
    def step(self, R: np.ndarray, v: float, w: float) -> tuple[np.ndarray, np.ndarray]:
        """Returns (pred_1s[32], haz_prob_1s[32]) for the current step."""
        ev = self._encode_step(R, v, w)
        # Shift 8-step binary delay ring buffer and insert newest event frame at index -1
        self.evt_buf[:, :, :-1, :] = self.evt_buf[:, :, 1:, :].clone()
        self.evt_buf[0, :, -1, :] = torch.from_numpy(ev)
        # Circular pad ray dimension and apply snapped 2D delay kernel (D_MAX -> 1)
        x = F.pad(self.evt_buf, (2, 2, 0, 0), mode="circular")
        I1 = F.conv2d(x, self.w2d, bias=self.model.delay_in.bias).squeeze(2)  # (1, 48, 32)

        self.v1 = self.bv1 * self.v1 + I1 + self.model.rec1(self.s1)
        thr1 = self.th1 + self.ba1 * self.a1
        self.s1 = (self.v1 >= thr1).float()
        self.v1 = self.v1 - self.s1 * thr1
        self.a1 = 0.85 * self.a1 + self.s1

        self.v2 = self.bv2 * self.v2 + self.model.conv2(self.s1)
        thr2 = self.th2 + self.ba2 * self.a2
        s2 = (self.v2 >= thr2).float()
        self.v2 = self.v2 - s2 * thr2
        self.a2 = 0.85 * self.a2 + s2

        self.v3 = self.bv3 * self.v3 + self.model.conv3(s2)
        thr3 = self.th3 + self.ba3 * self.a3
        s3 = (self.v3 >= thr3).float()
        self.v3 = self.v3 - s3 * thr3
        self.a3 = 0.85 * self.a3 + s3

        cat = torch.cat([s2, s3], dim=1)
        self.u_res = self.bo * self.u_res + self.model.head_res(cat)
        self.u_gate = self.bo * self.u_gate + self.model.head_gate(cat)
        self.u_haz = self.bo * self.u_haz + self.model.head_haz(cat)

        g = torch.sigmoid(self.u_gate)[0, 1].numpy()
        pred_1s = np.clip(R + g * OUT_SCALE * self.u_res[0, 1].numpy(), 0.0, RMAX)
        haz_1s = torch.sigmoid(self.u_haz)[0, 1].numpy()
        self.t += 1
        return pred_1s, haz_1s


class OnlineBlobTracker:
    """Exact single-step streaming version of I11's locked tuned disc blob tracker (seg=0.3, max_rays=4, gate=1.0, q=0.3, rm=0.01, vmin=0.15, rad=0.5, off=0.25, gain=0.5, hcap=1.0)."""

    def __init__(self, seg=0.3, max_rays=4, gate=1.0, q=0.3, rm=1e-2, vmin=0.15, rad=0.5, off=0.25, gain=0.5, hcap=1.0):
        self.seg, self.max_rays, self.gate = seg, max_rays, gate
        self.q, self.rm, self.vmin, self.rad, self.off = q, rm, vmin, rad, off
        self.gain, self.hcap = gain, hcap
        self.reset()

    def reset(self):
        self.ox = 0.0; self.oy = 0.0; self.op = 0.0
        self.prev_v = None; self.prev_w = None
        self.tracks = []  # list of [x, y, vx, vy, p11x, p12x, p22x, p11y, p12y, p22y, age]

    def step(self, R: np.ndarray, v: float, w: float) -> tuple[np.ndarray, np.ndarray]:
        if self.prev_v is not None:
            dp = 0.5 * (self.prev_w + w) * DT
            d = 0.5 * (self.prev_v + v) * DT
            pm = self.op + 0.5 * dp
            self.ox += d * math.cos(pm)
            self.oy += d * math.sin(pm)
            self.op += dp
        self.prev_v, self.prev_w = float(v), float(w)
        r = R.astype(np.float64)
        n = N_RAYS
        # Circular segmentation
        start = -1
        for i in range(n):
            if r[i] < RMAX - 1e-3 and (r[(i - 1) % n] >= RMAX - 1e-3 or abs(r[i] - r[(i - 1) % n]) >= self.seg):
                start = i
                break
        blobs = []
        if start != -1:
            cur_first, cur_len = -1, 0
            for m in range(n):
                i = (start + m) % n
                if r[i] >= RMAX - 1e-3:
                    if cur_first != -1:
                        blobs.append((cur_first, cur_len)); cur_first = -1
                    continue
                if cur_first == -1 or abs(r[i] - r[(i - 1) % n]) >= self.seg:
                    if cur_first != -1:
                        blobs.append((cur_first, cur_len))
                    cur_first, cur_len = i, 1
                else:
                    cur_len += 1
            if cur_first != -1:
                blobs.append((cur_first, cur_len))
        # Small blob centroids in odom frame
        c, s = math.cos(self.op), math.sin(self.op)
        b_xy = []
        for i0, bl in blobs:
            if bl <= self.max_rays:
                sx = sy = 0.0
                for m in range(bl):
                    i = (i0 + m) % n
                    sx += r[i] * math.cos(ANG[i]); sy += r[i] * math.sin(ANG[i])
                sx /= bl; sy /= bl
                dd = math.hypot(sx, sy)
                if dd > 1e-6:
                    sx += self.off * sx / dd; sy += self.off * sy / dd
                b_xy.append((i0, bl, self.ox + c * sx - s * sy, self.oy + s * sx + c * sy))
        # Predict tracks
        q = self.q
        for tr in self.tracks:
            for base in (4, 7):
                a11 = tr[base] + 2 * DT * tr[base + 1] + DT * DT * tr[base + 2] + q * DT ** 3 / 3
                a12 = tr[base + 1] + DT * tr[base + 2] + q * DT ** 2 / 2
                a22 = tr[base + 2] + q * DT
                tr[base], tr[base + 1], tr[base + 2] = a11, a12, a22
            tr[0] += tr[2] * DT; tr[1] += tr[3] * DT
        # Greedy nearest association
        used_t = [False] * len(self.tracks)
        bmatch = [-1] * len(b_xy)
        for _ in range(len(b_xy)):
            best, bb, bt = self.gate, -1, -1
            for bi, (_, _, bx, by) in enumerate(b_xy):
                if bmatch[bi] >= 0:
                    continue
                for ti, tr in enumerate(self.tracks):
                    if used_t[ti]:
                        continue
                    dd = math.hypot(bx - tr[0], by - tr[1])
                    if dd < best:
                        best, bb, bt = dd, bi, ti
            if bb < 0:
                break
            bmatch[bb] = bt; used_t[bt] = True
        new_tracks = []
        matched_blobs = []
        for bi, (i0, bl, bx, by) in enumerate(b_xy):
            ti = bmatch[bi]
            if ti >= 0:
                tr = self.tracks[ti]
                # x update
                S = tr[4] + self.rm; k1 = tr[4] / S; k2 = tr[5] / S; y = bx - tr[0]
                nx = tr[0] + k1 * y; nvx = tr[2] + k2 * y
                n11x = (1 - k1) * tr[4]; n12x = (1 - k1) * tr[5]; n22x = tr[6] - k2 * tr[5]
                # y update
                S = tr[7] + self.rm; k1 = tr[7] / S; k2 = tr[8] / S; y = by - tr[1]
                ny = tr[1] + k1 * y; nvy = tr[3] + k2 * y
                n11y = (1 - k1) * tr[7]; n12y = (1 - k1) * tr[8]; n22y = tr[9] - k2 * tr[8]
                nt = [nx, ny, nvx, nvy, n11x, n12x, n22x, n11y, n12y, n22y, tr[10] + 1]
            else:
                nt = [bx, by, 0.0, 0.0, self.rm, 0.0, 1.0, self.rm, 0.0, 1.0, 1]
            new_tracks.append(nt)
            matched_blobs.append((i0, bl, nt))
        self.tracks = new_tracks
        # 1 s rollout
        he = min(1.0, self.hcap) * self.gain
        bg = r.copy()
        for i0, bl, tr in matched_blobs:
            if tr[10] >= 3 and math.hypot(tr[2], tr[3]) >= self.vmin:
                i1 = (i0 + bl - 1) % n
                fill = max(r[(i0 - 1) % n], r[(i1 + 1) % n])
                for m in range(bl):
                    bg[(i0 + m) % n] = fill
        res = bg.copy()
        for _, _, tr in matched_blobs:
            if tr[10] >= 3 and math.hypot(tr[2], tr[3]) >= self.vmin:
                fx = tr[0] + tr[2] * he - self.ox; fy = tr[1] + tr[3] * he - self.oy
                lx = c * fx + s * fy; ly = -s * fx + c * fy
                cc = lx * lx + ly * ly - self.rad * self.rad
                for i in range(n):
                    bdot = -(math.cos(ANG[i]) * lx + math.sin(ANG[i]) * ly)
                    disc = bdot * bdot - cc
                    if disc >= 0:
                        tt = 0.0 if cc < 0 else (-bdot - math.sqrt(disc))
                        if 0.0 <= tt < res[i]:
                            res[i] = tt
        pred_1s = np.clip(res, 0.0, RMAX).astype(np.float32)
        haz_1s = (pred_1s < 1.0).astype(np.float32)
        return pred_1s, haz_1s


def apply_hazard_reflex(base_act: int, alarm: np.ndarray, pred_1s: np.ndarray, R: np.ndarray, rule: str) -> tuple[int, bool]:
    """Matched reflex pathway shared identically by blob_reflex and snn_delay_reflex."""
    if rule == "none":
        return base_act, False
    if rule == "evade_closing":
        eff = alarm & (pred_1s < R - 0.08)
    elif rule == "brake_only":
        eff = alarm & (pred_1s < R - 0.08)
        if eff[FRONT_45].any() and base_act == 0:
            return 3, True
        return base_act, False
    else:  # evade_steer
        eff = alarm

    if not eff[FRONT_68].any():
        return base_act, False
    l_cnt = int(eff[LEFT_FRONT].sum())
    r_cnt = int(eff[RIGHT_FRONT].sum())
    c_hit = bool(eff[16])
    # Override only if base action drives forward or into the alarmed side
    if l_cnt > 0 and r_cnt > 0:
        if base_act == 0:
            return 3, True
        return base_act, False
    if l_cnt > r_cnt:
        if base_act in (0, 1):  # forward or turning left into left hazard -> turn right
            return 2, True
    elif r_cnt > l_cnt:
        if base_act in (0, 2):  # forward or turning right into right hazard -> turn left
            return 1, True
    elif c_hit and base_act == 0:
        # Center ray hazard: steer toward more open side
        return (1 if float(R[LEFT_FRONT].mean()) >= float(R[RIGHT_FRONT].mean()) else 2), True
    return base_act, False


def run_unit(arm: str, rule: str, cond: str, net: int, seed: int, n_eps: int):
    torch.set_num_threads(1)
    import e4_runner as E
    from p2_shifts import make_env, make_env_cfg

    spec = E.spec_of(cond, CONDS[cond])
    cfg = make_env_cfg(spec["shift"], spec["severity"], spec["onset_s"], **spec["params"])
    env = make_env(spec["shift"], cfg)
    ctrl, _, _ = E.build("Frozen SNNv2", {}, net, seed, env)

    forecaster = None
    if arm == "snn_delay_reflex":
        forecaster = OnlineSpikingDelayForecaster(MOD_DIR / "snn_delay_s0.pt")
    elif arm == "blob_reflex":
        forecaster = OnlineBlobTracker()

    rows = []
    for ep in range(n_eps):
        es = seed * 100 + ep
        obs, _ = env.reset(seed=es)
        ctrl.reset_episode()
        if forecaster is not None:
            forecaster.reset()
        n_steps = 0
        n_over = 0
        info = {}
        while True:
            a_base = int(ctrl.act(obs))
            a = a_base
            if forecaster is not None:
                R = np.asarray(obs[:N_RAYS], dtype=np.float32) * 8.0
                v, w = float(obs[-2]), float(obs[-1])
                p1, h1 = forecaster.step(R, v, w)
                if n_steps >= 4:
                    alarm = (h1 >= forecaster.haz_thr) if arm == "snn_delay_reflex" else (h1 >= 0.5)
                    a, ov = apply_hazard_reflex(a_base, alarm, p1, R, rule)
                    if ov:
                        n_over += 1
            nobs, r, term, trunc, info = env.step(a)
            ctrl.observe(r, nobs, term or trunc)
            obs = nobs
            n_steps += 1
            if term or trunc:
                break
        rows.append(dict(
            arm=arm, rule=rule, cond=cond, net=net, seed=seed, ep=ep, env_seed=es,
            steps=n_steps, overrides=n_over,
            reached=int(info.get("reached", 0)),
            collision=int(info.get("collision", 0)),
            dyn_coll=int(info.get("collision", 0) and info.get("collision_kind") == "dynamic"),
            stat_coll=int(info.get("collision", 0) and info.get("collision_kind") == "static"),
            fell=int(info.get("fell", 0)),
        ))
        gc.collect()
    env.close()
    return rows


@torch.no_grad()
def cmd_selftest():
    """Verify OnlineSpikingDelayForecaster matches batch forward pass bit-for-bit on a real val episode."""
    from i11v2_spiking_delay import load_episodes_packed
    va = load_episodes_packed("val")
    s, e = int(va["starts"][0]), min(int(va["starts"][0]) + 40, int(va["ends"][0]))
    R_ep = va["R"][s:e].astype(np.float32)
    E_ep = va["E"][s:e].astype(np.float32)
    ck_path = MOD_DIR / "snn_delay_s0.pt"
    onl = OnlineSpikingDelayForecaster(ck_path)
    # Run batch forward on exact E_ep, R_ep
    with torch.no_grad():
        p_b, _, h_b, _ = onl.model(torch.from_numpy(E_ep).unsqueeze(0), torch.from_numpy(R_ep).unsqueeze(0), sigma=0.2, snap=True)
    p_b = p_b[0, :, 1].numpy()
    h_b = torch.sigmoid(h_b[0, :, 1]).numpy()
    # Feed exact same E_ep into online state step loop to verify step-by-step state equality
    onl.reset()
    max_dp = max_dh = 0.0
    for t in range(len(R_ep)):
        onl.evt_buf[:, :, :-1, :] = onl.evt_buf[:, :, 1:, :].clone()
        onl.evt_buf[0, :, -1, :] = torch.from_numpy(E_ep[t])
        x = F.pad(onl.evt_buf, (2, 2, 0, 0), mode="circular")
        I1 = F.conv2d(x, onl.w2d, bias=onl.model.delay_in.bias).squeeze(2)
        onl.v1 = onl.bv1 * onl.v1 + I1 + onl.model.rec1(onl.s1)
        thr1 = onl.th1 + onl.ba1 * onl.a1
        onl.s1 = (onl.v1 >= thr1).float(); onl.v1 = onl.v1 - onl.s1 * thr1; onl.a1 = 0.85 * onl.a1 + onl.s1
        onl.v2 = onl.bv2 * onl.v2 + onl.model.conv2(onl.s1)
        thr2 = onl.th2 + onl.ba2 * onl.a2
        s2 = (onl.v2 >= thr2).float(); onl.v2 = onl.v2 - s2 * thr2; onl.a2 = 0.85 * onl.a2 + s2
        onl.v3 = onl.bv3 * onl.v3 + onl.model.conv3(s2)
        thr3 = onl.th3 + onl.ba3 * onl.a3
        s3 = (onl.v3 >= thr3).float(); onl.v3 = onl.v3 - s3 * thr3; onl.a3 = 0.85 * onl.a3 + s3
        cat = torch.cat([s2, s3], dim=1)
        onl.u_res = onl.bo * onl.u_res + onl.model.head_res(cat)
        onl.u_gate = onl.bo * onl.u_gate + onl.model.head_gate(cat)
        onl.u_haz = onl.bo * onl.u_haz + onl.model.head_haz(cat)
        g = torch.sigmoid(onl.u_gate)[0, 1].numpy()
        p_o = np.clip(R_ep[t] + g * OUT_SCALE * onl.u_res[0, 1].numpy(), 0.0, RMAX)
        h_o = torch.sigmoid(onl.u_haz)[0, 1].numpy()
        max_dp = max(max_dp, float(np.abs(p_o - p_b[t]).max()))
        max_dh = max(max_dh, float(np.abs(h_o - h_b[t]).max()))
    assert max_dp < 1e-5 and max_dh < 1e-5, f"Mismatch: dp={max_dp}, dh={max_dh}"
    # Smoke test OnlineBlobTracker
    bt = OnlineBlobTracker()
    for t in range(10):
        p1, h1 = bt.step(R_ep[t], 0.5, 0.0)
        assert p1.shape == (32,) and h1.shape == (32,)
    print(f"CL SELFTEST PASS! max_dp={max_dp:.2e}, max_dh={max_dh:.2e}", flush=True)


def cmd_screen(workers: int):
    t0 = time.time()
    tasks = [("baseline", "none", c, n, s, 2) for c in CONDS for n in NETS for s in SCREEN_SEEDS]
    for rule in ("evade_steer", "evade_closing", "brake_only"):
        for arm in ("blob_reflex", "snn_delay_reflex"):
            for c in CONDS:
                for n in NETS:
                    for s in SCREEN_SEEDS:
                        tasks.append((arm, rule, c, n, s, 2))
    rows = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(run_unit, *t) for t in tasks]
        for i, f in enumerate(concurrent.futures.as_completed(futs), 1):
            rows.extend(f.result())
            if i % 24 == 0 or i == len(tasks):
                print(f"  screen [{i}/{len(tasks)}] ({time.time()-t0:.0f}s)", flush=True)
    (CL_DIR / "screen_rows.json").write_text(json.dumps(rows))

    # Summarize screening and choose best symmetric rule
    def agg(arm, rule):
        sub = [r for r in rows if r["arm"] == arm and r["rule"] == rule]
        succ = 100.0 * np.mean([r["reached"] for r in sub])
        dyn = 100.0 * np.mean([r["dyn_coll"] for r in sub])
        none_s = 100.0 * np.mean([r["reached"] for r in sub if r["cond"] == "none"])
        ov = 100.0 * np.mean([r["overrides"] / max(r["steps"], 1) for r in sub])
        return dict(succ=round(succ, 1), dyn_coll=round(dyn, 1), none_succ=round(none_s, 1), ov_pct=round(ov, 1))

    base = agg("baseline", "none")
    print("SCREEN BASELINE:", base, flush=True)
    best_rule, best_score = "evade_closing", -1e9
    summary = {"baseline": base}
    for rule in ("evade_steer", "evade_closing", "brake_only"):
        sb = agg("blob_reflex", rule)
        ss = agg("snn_delay_reflex", rule)
        summary[rule] = {"blob_reflex": sb, "snn_delay_reflex": ss}
        # Score snn_delay_reflex per PLAN_CL.md §2
        sc = ss["succ"] - 0.5 * ss["dyn_coll"] - (20.0 if (base["none_succ"] - ss["none_succ"]) > 3.0 else 0.0)
        print(f"  rule={rule:14s} | blob={sb} | snn_delay={ss} | score={sc:.1f}", flush=True)
        if sc > best_score:
            best_score, best_rule = sc, rule
    choice = dict(chosen_rule=best_rule, score=round(best_score, 2), summary=summary)
    (CL_DIR / "cl_choice.json").write_text(json.dumps(choice, indent=2))
    print(f"LOCKED SCREEN CHOICE -> {best_rule}", flush=True)


def cmd_run(workers: int):
    choice = json.loads((CL_DIR / "cl_choice.json").read_text())
    rule = choice["chosen_rule"]
    print(f"Running LOCKED TEST EVALUATION with rule={rule} on {len(TEST_SEEDS)} seeds x 3 nets x 4 eps = 720 eps/arm...", flush=True)
    t0 = time.time()
    out_file = CL_DIR / "test_rows.jsonl"
    done_keys = set()
    if out_file.exists():
        for line in out_file.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                done_keys.add((r["arm"], r["cond"], r["net"], r["seed"]))
    tasks = []
    for arm in ("baseline", "blob_reflex", "snn_delay_reflex"):
        r_use = "none" if arm == "baseline" else rule
        for c in CONDS:
            for n in NETS:
                for s in TEST_SEEDS:
                    if (arm, c, n, s) not in done_keys:
                        tasks.append((arm, r_use, c, n, s, 4))
    print(f"  Remaining units: {len(tasks)} (already done: {len(done_keys)})", flush=True)
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as ex, out_file.open("a") as fp:
        futs = [ex.submit(run_unit, *t) for t in tasks]
        for i, f in enumerate(concurrent.futures.as_completed(futs), 1):
            for r in f.result():
                fp.write(json.dumps(r) + "\n")
            fp.flush()
            if i % 30 == 0 or i == len(tasks):
                print(f"  test [{i}/{len(tasks)}] ({time.time()-t0:.0f}s)", flush=True)
    cmd_analyze()


def cmd_analyze():
    rows = [json.loads(line) for line in (CL_DIR / "test_rows.jsonl").read_text().splitlines() if line.strip()]
    arms = ("baseline", "blob_reflex", "snn_delay_reflex")
    units = sorted({(r["net"], r["seed"]) for r in rows})
    nU = len(units)
    u_idx = {u: i for i, u in enumerate(units)}

    def by_arm_unit(arm, field, cond=None):
        arr = np.zeros((nU, 2), dtype=np.float64)
        for r in rows:
            if r["arm"] == arm and (cond is None or r["cond"] == cond):
                i = u_idx[(r["net"], r["seed"])]
                arr[i, 0] += r[field]
                arr[i, 1] += 1
        return 100.0 * arr[:, 0] / np.maximum(arr[:, 1], 1)

    rng = np.random.default_rng(0)
    B = 10000
    idx = rng.integers(0, nU, size=(B, nU))

    def paired_ci(a_vec, b_vec):
        diff = a_vec - b_vec
        pt = float(diff.mean())
        bd = diff[idx].mean(axis=1)
        return dict(pt=round(pt, 2), ci=[round(float(np.percentile(bd, 2.5)), 2), round(float(np.percentile(bd, 97.5)), 2)])

    res = {"n_units": nU, "n_eps_per_arm": len(rows) // len(arms), "overall": {}, "per_cond": {}, "paired_diffs": {}}
    for arm in arms:
        sub = [r for r in rows if r["arm"] == arm]
        res["overall"][arm] = dict(
            success_pct=round(100.0 * np.mean([r["reached"] for r in sub]), 2),
            dyn_coll_pct=round(100.0 * np.mean([r["dyn_coll"] for r in sub]), 2),
            stat_coll_pct=round(100.0 * np.mean([r["stat_coll"] for r in sub]), 2),
            fell_pct=round(100.0 * np.mean([r["fell"] for r in sub]), 2),
            override_pct=round(100.0 * np.mean([r["overrides"] / max(r["steps"], 1) for r in sub]), 2),
        )
    for c in CONDS:
        res["per_cond"][c] = {}
        for arm in arms:
            sub = [r for r in rows if r["arm"] == arm and r["cond"] == c]
            res["per_cond"][c][arm] = dict(
                success_pct=round(100.0 * np.mean([r["reached"] for r in sub]), 2),
                dyn_coll_pct=round(100.0 * np.mean([r["dyn_coll"] for r in sub]), 2),
            )
    for field in ("reached", "dyn_coll"):
        res["paired_diffs"][f"snn_minus_base_{field}"] = paired_ci(by_arm_unit("snn_delay_reflex", field), by_arm_unit("baseline", field))
        res["paired_diffs"][f"blob_minus_base_{field}"] = paired_ci(by_arm_unit("blob_reflex", field), by_arm_unit("baseline", field))
        res["paired_diffs"][f"snn_minus_blob_{field}"] = paired_ci(by_arm_unit("snn_delay_reflex", field), by_arm_unit("blob_reflex", field))

    (CL_DIR / "analysis.json").write_text(json.dumps(res, indent=2))
    print("\n=== I11v2-CL CLOSED-LOOP TEST SUMMARY (720 eps/arm) ===")
    for arm, d in res["overall"].items():
        print(f"  {arm:18s} | succ={d['success_pct']:5.1f}% | dyn_coll={d['dyn_coll_pct']:5.1f}% | stat_coll={d['stat_coll_pct']:4.1f}% | fell={d['fell_pct']:4.1f}% | ov={d['override_pct']:4.1f}%")
    print("Paired diffs (pts, 95% CI):", json.dumps(res["paired_diffs"], indent=2), flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("selftest")
    sc = sub.add_parser("screen"); sc.add_argument("--workers", type=int, default=4)
    rn = sub.add_parser("run"); rn.add_argument("--workers", type=int, default=4)
    sub.add_parser("analyze")
    args = ap.parse_args()
    if args.cmd == "selftest":
        cmd_selftest()
    elif args.cmd == "screen":
        cmd_screen(args.workers)
    elif args.cmd == "run":
        cmd_run(args.workers)
    elif args.cmd == "analyze":
        cmd_analyze()


if __name__ == "__main__":
    main()
