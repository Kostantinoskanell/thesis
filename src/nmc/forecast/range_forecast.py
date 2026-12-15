"""I11 (archive/I11_spiking_range_forecaster): per-ray LiDAR range forecasting.

Target ("world-forecast range", PLAN.md §2): for decision t and horizon h, the range that ray i of the scan
taken at the robot's pose at t would read if the WORLD had advanced to t + h (robot held at its pose at t):

    y_{t,h}(i) = raycast(pose_t, yaw_t + ANG[i];  static discs, movers at t + h, arena walls),  clipped to 8 m.

This isolates world motion (movers) from the robot's own future motion, so no forecaster has to predict the
navigator's future decisions; a planner composes it with its own candidate motion. All forecasters see only the
navigator's own sensor stream: past 32-ray scans and the measured v / omega of the observation (odometry).

Contents
  * analytic ray casting against discs + the square arena (labels; validated against mj_ray, PLAN §2);
  * odometry integration and the rigid ego-warp of a past scan into the current ray frame (shared by every
    forecaster: the heuristics and the learned models get the same ego-compensated inputs);
  * heuristic forecasters (a) persistence, (b) ego-compensated constant-velocity per ray (point warp or the
    looming-reflex warp), (c) per-ray Kalman rollout, (d) Cartesian blob tracker with a disc model;
  * feature construction for the learned forecasters.
No env or controller code is changed by this module.
"""
from __future__ import annotations

import numpy as np
from numba import njit

N = 32
RMAX = 8.0
DT = 0.04
ANG = np.linspace(-np.pi, np.pi, N, endpoint=False)
WALL_IN = 4.9          # inner face of the arena walls (box half size 5.0 - thickness 0.1)
OBST_R = 0.4
HORIZONS = (12, 25, 50)          # decisions: 0.48, 1.00, 2.00 s
HNAMES = ("0.5s", "1s", "2s")
NORET = RMAX - 1e-3              # a reading >= NORET is "no return"


# ----------------------------------------------------------------------------- labels: analytic ray casting
def raycast(px, py, yaw, discs, ang=ANG, rmax=RMAX):
    """Ranges (len(ang),) and hit kind (0 nothing / wall, 1 static, 2 mover) and hit disc index (-1 none) from
    (px, py, yaw). discs: (K, 4) array of (x, y, r, kind) with kind 1 static / 2 mover; NaN rows ignored."""
    a = yaw + ang
    ux, uy = np.cos(a), np.sin(a)
    big = 1e9
    tx = np.where(ux > 1e-12, (WALL_IN - px) / np.where(ux > 1e-12, ux, 1),
                  np.where(ux < -1e-12, (-WALL_IN - px) / np.where(ux < -1e-12, ux, 1), big))
    ty = np.where(uy > 1e-12, (WALL_IN - py) / np.where(uy > 1e-12, uy, 1),
                  np.where(uy < -1e-12, (-WALL_IN - py) / np.where(uy < -1e-12, uy, 1), big))
    best = np.minimum(tx, ty)
    kind = np.zeros(len(ang), np.int8)
    idx = np.full(len(ang), -1, np.int16)
    if len(discs):
        d = discs[~np.isnan(discs[:, 0])] if np.isnan(discs[:, 0]).any() else discs
        keep = np.where(~np.isnan(discs[:, 0]))[0]
        ox = px - d[:, 0][None, :]
        oy = py - d[:, 1][None, :]
        b = ux[:, None] * ox + uy[:, None] * oy
        cc = ox ** 2 + oy ** 2 - d[:, 2][None, :] ** 2
        disc = b * b - cc
        sq = np.sqrt(np.maximum(disc, 0.0))
        t = np.where(cc < 0, 0.0, -b - sq)
        t = np.where((disc >= 0) & (t >= 0), t, big)
        j = np.argmin(t, axis=1)
        tj = t[np.arange(len(ang)), j]
        hit = tj < best
        best = np.where(hit, tj, best)
        kind = np.where(hit, d[j, 3].astype(np.int8), kind).astype(np.int8)
        idx = np.where(hit, keep[j], -1).astype(np.int16)
    r = np.minimum(best, rmax)
    kind = np.where(best >= rmax, 0, kind).astype(np.int8)
    idx = np.where(best >= rmax, -1, idx).astype(np.int16)
    return r, kind, idx


# ----------------------------------------------------------------------------- odometry and ego-warp
def odometry(v, w, dt=DT):
    """Dead-reckoned pose (x, y, psi) per decision from the observation's measured forward speed v and yaw rate
    w (trapezoidal, mid-step heading; as nmc.encoding.lidar_events 'ego'). Frame 0 = origin."""
    n = len(v)
    x = np.zeros(n); y = np.zeros(n); p = np.zeros(n)
    for j in range(1, n):
        dp = 0.5 * (w[j - 1] + w[j]) * dt
        d = 0.5 * (v[j - 1] + v[j]) * dt
        pm = p[j - 1] + 0.5 * dp
        x[j] = x[j - 1] + d * np.cos(pm)
        y[j] = y[j - 1] + d * np.sin(pm)
        p[j] = p[j - 1] + dp
    return x, y, p


@njit(cache=True)
def _resample(phi, rho, ret, ang, edge, out):
    """Re-sample warped points (phi, rho; ret = has a return) at the ray angles. Between the two angularly
    bracketing warped points: linear interpolation if their ranges differ by <= edge and both return, else the
    angularly nearer one. A no-return neighbour chosen -> RMAX."""
    n = phi.shape[0]
    order = np.argsort(phi)
    ps = phi[order]; rs = rho[order]; es = ret[order]
    for k in range(ang.shape[0]):
        th = ang[k]
        # first index with ps >= th
        j = 0
        while j < n and ps[j] < th:
            j += 1
        jr = j % n
        jl = (j - 1) % n
        pr = ps[jr] + (2 * np.pi if j == n else 0.0)
        pl = ps[jl] - (2 * np.pi if j == 0 else 0.0)
        span = pr - pl
        if span <= 1e-9:
            f = 0.0
        else:
            f = (th - pl) / span
        if es[jl] and es[jr] and abs(rs[jl] - rs[jr]) <= edge:
            out[k] = rs[jl] + f * (rs[jr] - rs[jl])
        else:
            if f < 0.5:
                out[k] = rs[jl] if es[jl] else RMAX_NB
            else:
                out[k] = rs[jr] if es[jr] else RMAX_NB


RMAX_NB = RMAX


@njit(cache=True)
def _warp_one(r_old, dx, dy, dpsi, ang, edge, out):
    """Warp one past scan (ranges r_old in the old frame) into the new frame given the old frame's pose in the
    new frame (dx, dy, dpsi): old point -> new frame, polar, re-sampled at the ray angles."""
    n = r_old.shape[0]
    phi = np.empty(n); rho = np.empty(n); ret = np.empty(n, np.bool_)
    c, s = np.cos(dpsi), np.sin(dpsi)
    for i in range(n):
        ax = r_old[i] * np.cos(ang[i]); ay = r_old[i] * np.sin(ang[i])
        qx = dx + c * ax - s * ay
        qy = dy + s * ax + c * ay
        rho[i] = np.sqrt(qx * qx + qy * qy)
        a = np.arctan2(qy, qx)
        phi[i] = a
        ret[i] = r_old[i] < RMAX - 1e-3
    _resample(phi, rho, ret, ang, edge, out)
    for k in range(out.shape[0]):
        if out[k] > RMAX:
            out[k] = RMAX


def rel_pose(ox, oy, op, i_old, i_new):
    """Pose of frame i_old expressed in frame i_new (arrays of indices allowed)."""
    dxw = ox[i_old] - ox[i_new]; dyw = oy[i_old] - oy[i_new]
    c, s = np.cos(-op[i_new]), np.sin(-op[i_new])
    return c * dxw - s * dyw, s * dxw + c * dyw, op[i_old] - op[i_new]


@njit(cache=True)
def _warp_series(R, dx, dy, dp, lag, ang, edge, out):
    T = R.shape[0]
    for t in range(T):
        j = t - lag
        if j < 0:
            j = 0
        _warp_one(R[j], dx[t], dy[t], dp[t], ang, edge, out[t])


def warp_lag(R, ox, oy, op, lag, edge=0.3):
    """For every decision t of one episode: scan t - lag (clamped at 0) warped into frame t. R: (T, 32) m."""
    T = len(R)
    idx_new = np.arange(T)
    idx_old = np.maximum(idx_new - lag, 0)
    dx, dy, dp = rel_pose(ox, oy, op, idx_old, idx_new)
    out = np.empty_like(R, dtype=np.float64)
    _warp_series(R.astype(np.float64), dx, dy, dp, int(lag), ANG, float(edge), out)
    return out


def warp_loom(R, v, w, lag):
    """The looming reflex's warp (looming_reflex.py): rotation by shifting the old scan with the lower envelope
    of the two bracketing beams, translation by v_mean * T * cos(theta)."""
    T = len(R)
    out = np.empty_like(R, dtype=np.float64)
    step = 2 * np.pi / N
    for t in range(T):
        j = max(t - lag, 0)
        L = t - j
        if L == 0:
            out[t] = R[t]
            continue
        dpsi = float(np.sum(w[j + 1:t + 1]) * DT)
        vm = float(np.mean(v[j + 1:t + 1]))
        f = (ANG + dpsi + np.pi) / step
        i0 = np.floor(f).astype(int)
        ro = np.minimum(R[j][i0 % N], R[j][(i0 + 1) % N])
        out[t] = np.where(ro >= NORET, RMAX, ro - vm * L * DT * np.cos(ANG))
    return out


# ----------------------------------------------------------------------------- heuristic (b): per-ray CV
def cv_forecast(R, Rw, lag, h_s, gain=1.0, jump=0.5, nb=0, hcap=2.0, vmax=3.0):
    """r_hat = r_t + gain * rdot * min(h, hcap); rdot = (r_t - warped r_{t-lag}) / (lag dt) (the world-motion
    range rate; ego-motion removed by the warp). rdot := 0 where |r_t - warped| > jump (an edge, not motion),
    where either reading is no-return, and (nb=1) unless a neighbouring ray's rdot has the same sign."""
    T = max(lag, 1) * DT
    d = R - Rw
    rd = d / T
    ok = (np.abs(d) <= jump) & (R < NORET) & (Rw < NORET)
    rd = np.where(ok, np.clip(rd, -vmax, vmax), 0.0)
    if nb:
        s = np.sign(rd)
        agree = (np.sign(np.roll(rd, 1, axis=-1)) == s) | (np.sign(np.roll(rd, -1, axis=-1)) == s)
        rd = np.where(agree & (s != 0), rd, 0.0)
    return np.clip(R + gain * rd * min(h_s, hcap), 0.0, RMAX)


# ----------------------------------------------------------------------------- heuristic (c): per-ray Kalman
@njit(cache=True)
def _kalman_episode(R, dx, dy, dp, ang, q, rm, gate, pv0, edge, out_r, out_rd):
    """Per-ray constant-velocity Kalman filter on the ego-compensated range. State per ray (r, rdot), covariance
    (P11, P12, P22). Each decision: warp the previous posterior ranges into the current frame (the same rigid
    warp; rdot and P follow the angularly nearest source ray), predict with the world-motion model
    r += rdot dt (white-acceleration noise q), update with the measured range (noise rm). Innovation > gate, or a
    no-return on either side -> reset the ray (r = z, rdot = 0). Output: posterior r, rdot per decision."""
    T, n = R.shape
    r = R[0].copy(); rd = np.zeros(n); P11 = np.full(n, rm); P12 = np.zeros(n); P22 = np.full(n, pv0)
    tmp = np.empty(n)
    for t in range(T):
        if t > 0:
            # warp posterior ranges r (frame t-1) into frame t
            _warp_one(r, dx[t], dy[t], dp[t], ang, edge, tmp)
            # nearest source ray for each new ray (for rdot, P)
            c, s = np.cos(dp[t]), np.sin(dp[t])
            src = np.empty(n, np.int64)
            phis = np.empty(n)
            for i in range(n):
                ax = r[i] * np.cos(ang[i]); ay = r[i] * np.sin(ang[i])
                phis[i] = np.arctan2(dy[t] + s * ax + c * ay, dx[t] + c * ax - s * ay)
            for k in range(n):
                bi = 0; bd = 1e9
                for i in range(n):
                    dd = abs(np.arctan2(np.sin(phis[i] - ang[k]), np.cos(phis[i] - ang[k])))
                    if dd < bd:
                        bd = dd; bi = i
                src[k] = bi
            rd_n = np.empty(n); a11 = np.empty(n); a12 = np.empty(n); a22 = np.empty(n)
            for k in range(n):
                rd_n[k] = rd[src[k]]; a11[k] = P11[src[k]]; a12[k] = P12[src[k]]; a22[k] = P22[src[k]]
            r = tmp.copy(); rd = rd_n; P11 = a11; P12 = a12; P22 = a22
            # predict
            for k in range(n):
                r[k] = r[k] + rd[k] * DT_C
                p11 = P11[k] + 2 * DT_C * P12[k] + DT_C * DT_C * P22[k] + q * DT_C ** 3 / 3
                p12 = P12[k] + DT_C * P22[k] + q * DT_C ** 2 / 2
                p22 = P22[k] + q * DT_C
                P11[k] = p11; P12[k] = p12; P22[k] = p22
            # update
            for k in range(n):
                z = R[t, k]
                y = z - r[k]
                if z >= RMAX - 1e-3 or r[k] >= RMAX - 1e-3 or abs(y) > gate:
                    r[k] = z; rd[k] = 0.0; P11[k] = rm; P12[k] = 0.0; P22[k] = pv0
                    continue
                S = P11[k] + rm
                k1 = P11[k] / S; k2 = P12[k] / S
                r[k] = r[k] + k1 * y; rd[k] = rd[k] + k2 * y
                p11 = (1 - k1) * P11[k]; p12 = (1 - k1) * P12[k]; p22 = P22[k] - k2 * P12[k]
                P11[k] = p11; P12[k] = p12; P22[k] = p22
        for k in range(n):
            out_r[t, k] = r[k]
            out_rd[t, k] = rd[k]


DT_C = DT


def kalman_state(R, ox, oy, op, q=1.0, rm=1e-3, gate=0.4, pv0=0.25, edge=0.3):
    """Posterior (r, rdot), each (T, 32), of the per-ray Kalman filter over one episode."""
    T = len(R)
    idx = np.arange(T)
    dx, dy, dp = rel_pose(ox, oy, op, np.maximum(idx - 1, 0), idx)
    out_r = np.empty((T, N)); out_rd = np.empty((T, N))
    _kalman_episode(R.astype(np.float64), dx, dy, dp, ANG, float(q), float(rm), float(gate), float(pv0),
                    float(edge), out_r, out_rd)
    return out_r, out_rd


def kalman_rollout(R, kr, krd, h_s, gain=1.0, hcap=2.0, use_post=1):
    """r_hat = (posterior r or measured r) + gain * rdot * min(h, hcap); no-return rays stay no-return."""
    base = kr if use_post else R
    out = np.clip(base + gain * krd * min(h_s, hcap), 0.0, RMAX)
    return np.where(R >= NORET, R, out)


def kalman_forecast(R, ox, oy, op, hs_s, q=1.0, rm=1e-3, gate=0.4, pv0=0.25, edge=0.3, gain=1.0, hcap=2.0,
                    use_post=1):
    kr, krd = kalman_state(R, ox, oy, op, q, rm, gate, pv0, edge)
    return np.stack([kalman_rollout(R, kr, krd, h, gain, hcap, use_post) for h in hs_s], 1)


# ----------------------------------------------------------------------------- heuristic (d): blob tracker
@njit(cache=True)
def _blob_episode(R, ox, oy, op, ang, seg, max_rays, gate, q, rm, vmin, rad, off, hs, gain, hcap, out):
    """Cartesian blob tracker with a disc model (FutureRay's 'Cartesian Kalman rollout', adapted to 32 rays).
    Per decision: segment the scan into blobs (circular runs of returning rays whose neighbouring ranges differ
    by < seg); blobs of <= max_rays rays are candidate discs. Their hit-point centroid is put in the odometry
    frame and associated (greedy nearest, < gate m) with last decision's tracks; each track runs a CV Kalman
    filter on (x, y) (white acceleration q, position noise rm). Rollout: every track with speed >= vmin and age
    >= 3 is ERASED from the scan (its rays take the larger of the two flanking ranges = what was seen beside
    it) and re-drawn as a disc of radius rad whose centre is the centroid pushed off by `off` m away from the
    robot, moved by gain * v * min(h, hcap); r_hat = min(background, disc)."""
    T, n = R.shape
    H = hs.shape[0]
    MAXT = 64
    # tracks: x, y, vx, vy, P (4x4 diag-block approx: per axis 2x2), age
    tx = np.zeros(MAXT); ty = np.zeros(MAXT); tvx = np.zeros(MAXT); tvy = np.zeros(MAXT)
    p11 = np.zeros((MAXT, 2)); p12 = np.zeros((MAXT, 2)); p22 = np.zeros((MAXT, 2))
    age = np.zeros(MAXT, np.int64); nt = 0
    lab = np.empty(n, np.int64)
    for t in range(T):
        r = R[t]
        cx0, cy0, cp = ox[t], oy[t], op[t]
        # --- segmentation (circular)
        for i in range(n):
            lab[i] = -1
        start = -1
        for i in range(n):
            if r[i] < RMAX - 1e-3 and (r[(i - 1) % n] >= RMAX - 1e-3 or abs(r[i] - r[(i - 1) % n]) >= seg):
                start = i
                break
        nb = 0
        bl_first = np.empty(n, np.int64); bl_len = np.zeros(n, np.int64)
        if start == -1:
            # either all no-return, or one closed ring
            allret = True
            for i in range(n):
                if r[i] >= RMAX - 1e-3:
                    allret = False
            if allret:
                for i in range(n):
                    lab[i] = 0
                bl_first[0] = 0; bl_len[0] = n; nb = 1
        else:
            cur = -1
            for m in range(n):
                i = (start + m) % n
                if r[i] >= RMAX - 1e-3:
                    cur = -1
                    continue
                if cur == -1 or abs(r[i] - r[(i - 1) % n]) >= seg:
                    cur = nb; bl_first[nb] = i; bl_len[nb] = 0; nb += 1
                lab[i] = cur
                bl_len[cur] += 1
        # --- blob centroids in odometry frame (small blobs only)
        bx = np.zeros(n); by = np.zeros(n); small = np.zeros(n, np.bool_)
        c, s = np.cos(cp), np.sin(cp)
        for b in range(nb):
            if bl_len[b] <= max_rays:
                small[b] = True
                sx = 0.0; sy = 0.0
                for m in range(bl_len[b]):
                    i = (bl_first[b] + m) % n
                    lx = r[i] * np.cos(ang[i]); ly = r[i] * np.sin(ang[i])
                    sx += lx; sy += ly
                sx /= bl_len[b]; sy /= bl_len[b]
                # push the centroid off by `off` away from the robot (visible arc -> disc centre)
                d = np.sqrt(sx * sx + sy * sy)
                if d > 1e-6:
                    sx += off * sx / d; sy += off * sy / d
                bx[b] = cx0 + c * sx - s * sy
                by[b] = cy0 + s * sx + c * sy
        # --- predict tracks
        for k in range(nt):
            for ax in range(2):
                a11 = p11[k, ax] + 2 * DT_C * p12[k, ax] + DT_C * DT_C * p22[k, ax] + q * DT_C ** 3 / 3
                a12 = p12[k, ax] + DT_C * p22[k, ax] + q * DT_C ** 2 / 2
                a22 = p22[k, ax] + q * DT_C
                p11[k, ax] = a11; p12[k, ax] = a12; p22[k, ax] = a22
            tx[k] += tvx[k] * DT_C; ty[k] += tvy[k] * DT_C
        # --- greedy association
        used_t = np.zeros(MAXT, np.bool_)
        btrack = np.full(n, -1, np.int64)
        for _it in range(nb):
            best = gate; bb = -1; bt = -1
            for b in range(nb):
                if not small[b] or btrack[b] >= 0:
                    continue
                for k in range(nt):
                    if used_t[k]:
                        continue
                    dd = np.sqrt((bx[b] - tx[k]) ** 2 + (by[b] - ty[k]) ** 2)
                    if dd < best:
                        best = dd; bb = b; bt = k
            if bb < 0:
                break
            btrack[bb] = bt; used_t[bt] = True
        # update matched; collect new
        ntx = np.zeros(MAXT); nty = np.zeros(MAXT); nvx = np.zeros(MAXT); nvy = np.zeros(MAXT)
        n11 = np.zeros((MAXT, 2)); n12 = np.zeros((MAXT, 2)); n22 = np.zeros((MAXT, 2))
        nage = np.zeros(MAXT, np.int64); m = 0
        bnew = np.full(n, -1, np.int64)
        for b in range(nb):
            if not small[b] or m >= MAXT:
                continue
            k = btrack[b]
            if k >= 0:
                z = (bx[b], by[b])
                st = (tx[k], ty[k]); sv = (tvx[k], tvy[k])
                for ax in range(2):
                    S = p11[k, ax] + rm
                    k1 = p11[k, ax] / S; k2 = p12[k, ax] / S
                    y = z[ax] - st[ax]
                    pos = st[ax] + k1 * y; vel = sv[ax] + k2 * y
                    if ax == 0:
                        ntx[m] = pos; nvx[m] = vel
                    else:
                        nty[m] = pos; nvy[m] = vel
                    n11[m, ax] = (1 - k1) * p11[k, ax]; n12[m, ax] = (1 - k1) * p12[k, ax]
                    n22[m, ax] = p22[k, ax] - k2 * p12[k, ax]
                nage[m] = age[k] + 1
            else:
                ntx[m] = bx[b]; nty[m] = by[b]; nvx[m] = 0.0; nvy[m] = 0.0
                for ax in range(2):
                    n11[m, ax] = rm; n12[m, ax] = 0.0; n22[m, ax] = 1.0
                nage[m] = 1
            bnew[b] = m
            m += 1
        tx[:m] = ntx[:m]; ty[:m] = nty[:m]; tvx[:m] = nvx[:m]; tvy[:m] = nvy[:m]
        p11[:m] = n11[:m]; p12[:m] = n12[:m]; p22[:m] = n22[:m]; age[:m] = nage[:m]; nt = m
        # --- rollout
        for hi in range(H):
            he = min(hs[hi], hcap) * gain
            bg = r.copy()
            for b in range(nb):
                k = bnew[b]
                if k < 0 or age[k] < 3:
                    continue
                spd = np.sqrt(tvx[k] ** 2 + tvy[k] ** 2)
                if spd < vmin:
                    continue
                i0 = bl_first[b]; i1 = (bl_first[b] + bl_len[b] - 1) % n
                fill = max(r[(i0 - 1) % n], r[(i1 + 1) % n])
                for mm in range(bl_len[b]):
                    bg[(i0 + mm) % n] = fill
            res = bg.copy()
            for b in range(nb):
                k = bnew[b]
                if k < 0 or age[k] < 3:
                    continue
                spd = np.sqrt(tvx[k] ** 2 + tvy[k] ** 2)
                if spd < vmin:
                    continue
                fx = tx[k] + tvx[k] * he - cx0; fy = ty[k] + tvy[k] * he - cy0
                lx = c * fx + s * fy; ly = -s * fx + c * fy        # into robot frame
                for i in range(n):
                    ux = np.cos(ang[i]); uy = np.sin(ang[i])
                    bdot = -(ux * lx + uy * ly)
                    cc = lx * lx + ly * ly - rad * rad
                    disc = bdot * bdot - cc
                    if disc >= 0:
                        tt = -bdot - np.sqrt(disc)
                        if cc < 0:
                            tt = 0.0
                        if tt >= 0 and tt < res[i]:
                            res[i] = tt
            for i in range(n):
                out[t, hi, i] = min(max(res[i], 0.0), RMAX)


def blob_forecast(R, ox, oy, op, hs_s, seg=0.5, max_rays=3, gate=0.6, q=1.0, rm=1e-3, vmin=0.1, rad=0.4,
                  off=0.25, gain=1.0, hcap=2.0):
    T = len(R)
    out = np.empty((T, len(hs_s), N))
    _blob_episode(R.astype(np.float64), ox, oy, op, ANG, float(seg), int(max_rays), float(gate), float(q),
                  float(rm), float(vmin), float(rad), float(off), np.asarray(hs_s, np.float64), float(gain),
                  float(hcap), out)
    return out


# ----------------------------------------------------------------------------- learned-model features
FEAT_LAGS = (1, 2, 4, 8, 16)
RATE_SCALE = 4.0       # m/s
OUT_SCALE = 4.0        # m (residual target scale)


def features(R, v, w, act, lags=FEAT_LAGS, edge=0.3):
    """Per decision: nearness 1 - r/8 (32), ego-compensated range rates (r_t - warp(r_{t-L})) / (L dt) for each
    lag (point warp, the same as heuristic (b); clipped to +-RATE_SCALE and scaled to [-1, 1]; 0 where either
    reading is no-return), v, w (measured), previous action one-hot (4). Returns (T, 32 + 32 len(lags) + 6)."""
    ox, oy, op = odometry(v, w)
    T = len(R)
    cols = [1.0 - R / RMAX]
    for L in lags:
        Rw = warp_lag(R, ox, oy, op, L)
        rd = (R - Rw) / (L * DT)
        rd = np.where((R < NORET) & (Rw < NORET), rd, 0.0)
        idx = np.arange(T)
        rd[idx < L] = 0.0
        cols.append(np.clip(rd, -RATE_SCALE, RATE_SCALE) / RATE_SCALE)
    prev = np.concatenate([[3], act[:-1]]).astype(int)       # action executed before this decision
    oh = np.eye(4)[prev]
    cols.append(np.stack([v / 0.6, w / 1.0], 1))
    cols.append(oh)
    return np.concatenate(cols, 1).astype(np.float32)
