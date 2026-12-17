"""I8 (archive/I8_observable_velocity_mpc): mover estimates from the robot's own 32-ray LiDAR history.

Additive module (no existing file is edited). Two estimators feed nmc.controllers.observable_mpc:

  ScanTracker      -- "observable": everything from the scan.
      1. hit points: ray i of the scan (bearing theta_i = -pi + i 2pi/32 in the robot frame, the env's own ray
         layout) at range r_i < r_max - eps is placed in the world frame with the robot pose the MPC already
         plans with (ego-motion compensation = the planner's own pose; no simulator mover state is read).
      2. static-map segmentation: a hit on the surface of a known static disc (|d - R_s| < tol) or on an arena
         wall face is background (the MPC already plans with this static map). The rest are mover returns.
      3. clustering: mover returns on consecutive rays whose hit points are < link_m apart form one cluster
         (cluster extent capped at 2R + slack; longer runs are split).
      4. measurement: circle of the known radius R = 0.4 m fitted to the cluster's hit points (Gauss-Newton,
         started on the far side of the hits, i.e. the centre lies behind the visible surface); 1-hit clusters:
         centre = hit + R * ray direction.
      5. tracking: constant-velocity Kalman filter per track (state x, y, vx, vy; white-acceleration process
         noise q), global-nearest-neighbour association (Hungarian on Mahalanobis distance, chi2 gate), track
         birth from unassociated clusters, confirmation after n_confirm hits, deletion after max_coast_s
         without a hit. Confirmed tracks report their KF velocity; tentative ones are reported as standing
         obstacles (velocity 0) so a just-seen mover is never ignored.

  IdentityTracker  -- "perfect association" upper bound on tracker quality: the SAME rays, ranges, circle fit and
      Kalman filter, but which rays hit which mover (and therefore segmentation + association) is taken from
      the ray's geom id (true identity). Positions / velocities still come only from the measured ranges.

  visible_truth()  -- exploratory oracle: TRUE state of the movers that at least one ray hit now or within
      max_coast_s (what perfect estimation from this scan's visibility pattern could give).

Deterministic, numpy only (scipy.optimize.linear_sum_assignment for GNN).
"""
from __future__ import annotations

import numpy as np

R_OBST = 0.4


def ray_bearings(n: int = 32) -> np.ndarray:
    """Robot-frame bearings of the env's rays: np.linspace(-pi, pi, n, endpoint=False)."""
    return np.linspace(-np.pi, np.pi, n, endpoint=False)


def fit_circle(pts: np.ndarray, sensor: np.ndarray, dirs: np.ndarray, R: float = R_OBST, iters: int = 8):
    """Centre of a circle of known radius R through the hit points `pts` (k, 2), seen from `sensor`.
    k == 1: hit + R * ray direction. k >= 2: Gauss-Newton on sum (|p - c| - R)^2, started behind the hits."""
    if len(pts) == 1:
        return pts[0] + R * dirs[0]
    u = dirs.mean(axis=0)
    u = u / max(1e-9, np.linalg.norm(u))
    c = pts.mean(axis=0) + R * u
    for _ in range(iters):
        d = c[None, :] - pts
        n = np.linalg.norm(d, axis=1)
        n = np.maximum(n, 1e-6)
        res = n - R
        J = d / n[:, None]
        JTJ = J.T @ J + 1e-6 * np.eye(2)
        step = np.linalg.solve(JTJ, J.T @ res)
        c = c - step
        if np.linalg.norm(step) < 1e-5:
            break
    # keep the far-side solution (centre farther from the sensor than the mean hit)
    if np.linalg.norm(c - sensor) < np.linalg.norm(pts.mean(axis=0) - sensor):
        c = pts.mean(axis=0) + R * u
    return c


class _KF:
    """Constant-velocity Kalman filter, state (x, y, vx, vy)."""
    __slots__ = ("x", "P", "hits", "last_hit", "age", "tid", "confirmed", "nmeas")

    def __init__(self, z, sig, v0_sd, tid, t):
        self.x = np.array([z[0], z[1], 0.0, 0.0])
        self.P = np.diag([sig ** 2, sig ** 2, v0_sd ** 2, v0_sd ** 2])
        self.hits, self.last_hit, self.age, self.tid, self.confirmed, self.nmeas = 1, t, 0, tid, False, 1

    def predict(self, F, Q):
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + Q
        self.age += 1

    def innov(self, z, Rm):
        S = self.P[:2, :2] + Rm
        y = z - self.x[:2]
        return y, S

    def update(self, z, Rm):
        y, S = self.innov(z, Rm)
        K = self.P[:, :2] @ np.linalg.inv(S)
        self.x = self.x + K @ y
        self.P = self.P - K @ self.P[:2, :]          # (I - K H) P with H = [I 0]
        self.P = 0.5 * (self.P + self.P.T)


DEFAULTS = dict(
    q=2.0,              # white-acceleration spectral density (m^2/s^3)
    sig1=0.20,          # measurement sd (m), 1-hit cluster
    sigm=0.06,          # measurement sd (m), >= 2-hit cluster (circle fit)
    v0_sd=1.0,          # initial velocity sd (m/s)
    gate_chi2=16.0,     # Mahalanobis^2 gate (2 dof)
    gate_max_m=1.2,     # absolute Euclidean cap on an association
    n_confirm=3,        # hits before a track reports a velocity
    max_coast_s=0.6,    # delete a track after this long without a hit
    v_max=2.5,          # clip of the reported speed (m/s)
    tol_static_m=0.05,  # static-map surface tolerance
    link_m=0.8,         # consecutive hit points closer than this -> same cluster
    r_max_m=7.95,       # ranges >= this are "no return"
)


class ScanTracker:
    """Observable tracker. update(ranges_m, pose, statics, wall_half) -> list of (x, y, R, vx, vy)."""

    def __init__(self, dt: float, n_beams: int = 32, arena_half: float = 5.0, wall_th: float = 0.1, **kw):
        self.p = dict(DEFAULTS)
        bad = [k for k in kw if k not in self.p]
        if bad:
            raise ValueError(f"unknown tracker params {bad}")
        self.p.update(kw)
        self.dt = float(dt)
        self.theta = ray_bearings(n_beams)
        self.wall_face = arena_half - wall_th          # inner face of the arena walls (0.1 m thick boxes)
        dt_ = self.dt
        self.F = np.array([[1, 0, dt_, 0], [0, 1, 0, dt_], [0, 0, 1, 0], [0, 0, 0, 1]], float)
        q = self.p["q"]
        a, b, c = dt_ ** 3 / 3, dt_ ** 2 / 2, dt_
        self.Q = q * np.array([[a, 0, b, 0], [0, a, 0, b], [b, 0, c, 0], [0, b, 0, c]], float)
        self.reset()

    def reset(self):
        self.tracks: list[_KF] = []
        self.t = 0
        self.next_id = 0
        self.last_clusters = []

    # ---------------------------------------------------------------- measurement extraction
    def hit_points(self, ranges_m, pose):
        (px, py), yaw = pose
        ang = yaw + self.theta
        valid = ranges_m < self.p["r_max_m"]
        d = np.stack([np.cos(ang), np.sin(ang)], axis=1)
        pts = np.array([px, py])[None, :] + ranges_m[:, None] * d
        return pts, d, valid

    def static_mask(self, pts, valid, statics):
        tol = self.p["tol_static_m"]
        st = np.zeros(len(pts), bool)
        if len(statics):
            S = np.asarray(statics, float)
            dd = np.hypot(pts[:, None, 0] - S[None, :, 0], pts[:, None, 1] - S[None, :, 1]) - S[None, :, 2]
            st |= (np.abs(dd) < tol).any(axis=1)
        st |= np.maximum(np.abs(pts[:, 0]), np.abs(pts[:, 1])) > self.wall_face - tol
        return st & valid

    def clusters(self, idx, pts):
        """Runs of consecutive (cyclic) ray indices in `idx` with linked hit points -> list of index arrays."""
        if len(idx) == 0:
            return []
        n = len(self.theta)
        idx = sorted(int(i) for i in idx)
        sset = set(idx)
        # start a run at an index whose predecessor is not a linked mover return
        def linked(i, j):
            return np.linalg.norm(pts[i] - pts[j]) < self.p["link_m"]
        starts = [i for i in idx if not (((i - 1) % n) in sset and linked((i - 1) % n, i))]
        if not starts:                    # every ray linked in a full circle (cannot happen in practice)
            starts = [idx[0]]
        out = []
        for s0 in starts:
            run = [s0]
            j = s0
            while True:
                k = (j + 1) % n
                if k in sset and k != s0 and linked(j, k):
                    run.append(k); j = k
                else:
                    break
            # split runs longer than one disc (extent > 2R + 0.1)
            cur = [run[0]]
            for k in run[1:]:
                if np.linalg.norm(pts[k] - pts[cur[0]]) > 2 * R_OBST + 0.1:
                    out.append(np.array(cur)); cur = [k]
                else:
                    cur.append(k)
            out.append(np.array(cur))
        return out

    def measure(self, groups, pts, dirs, sensor):
        Z, sig, nray = [], [], []
        for g in groups:
            c = fit_circle(pts[g], sensor, dirs[g])
            Z.append(c); sig.append(self.p["sig1"] if len(g) == 1 else self.p["sigm"]); nray.append(len(g))
        return Z, sig, nray

    # ---------------------------------------------------------------- tracking
    def _step_tracks(self, Z, sig, can_birth=None):
        from scipy.optimize import linear_sum_assignment
        self.t += 1
        for tr in self.tracks:
            tr.predict(self.F, self.Q)
        nT, nZ = len(self.tracks), len(Z)
        used_z, used_t = set(), set()
        if nT and nZ:
            C = np.full((nT, nZ), 1e6)
            for a, tr in enumerate(self.tracks):
                for b in range(nZ):
                    Rm = np.eye(2) * sig[b] ** 2
                    y, S = tr.innov(Z[b], Rm)
                    m2 = float(y @ np.linalg.solve(S, y))
                    if m2 < self.p["gate_chi2"] and np.linalg.norm(y) < self.p["gate_max_m"]:
                        C[a, b] = m2
            ri, ci = linear_sum_assignment(C)
            for a, b in zip(ri, ci):
                if C[a, b] < 1e6:
                    tr = self.tracks[a]
                    tr.update(Z[b], np.eye(2) * sig[b] ** 2)
                    tr.hits += 1; tr.nmeas += 1; tr.last_hit = self.t
                    if tr.hits >= self.p["n_confirm"]:
                        tr.confirmed = True
                    used_z.add(b); used_t.add(a)
        max_coast = int(round(self.p["max_coast_s"] / self.dt))
        self.tracks = [tr for tr in self.tracks if self.t - tr.last_hit <= max_coast]
        for b in range(nZ):
            if b not in used_z and (can_birth is None or can_birth[b]):
                self.tracks.append(_KF(Z[b], sig[b], self.p["v0_sd"], self.next_id, self.t))
                self.next_id += 1

    def report(self):
        out = []
        vm = self.p["v_max"]
        for tr in self.tracks:
            x, y, vx, vy = tr.x
            if tr.confirmed:
                s = float(np.hypot(vx, vy))
                if s > vm:
                    vx, vy = vx * vm / s, vy * vm / s
            else:
                vx = vy = 0.0
            out.append((float(x), float(y), R_OBST, float(vx), float(vy)))
        return out

    def update(self, ranges_m, pose, statics):
        pts, dirs, valid = self.hit_points(np.asarray(ranges_m, float), pose)
        st = self.static_mask(pts, valid, statics)
        mov = np.flatnonzero(valid & ~st)
        groups = self.clusters(mov, pts)
        Z, sig, nray = self.measure(groups, pts, dirs, np.asarray(pose[0], float))
        self.last_clusters = list(zip(Z, nray))
        self._step_tracks(Z, sig)
        return self.report()


class IdentityTracker(ScanTracker):
    """Perfect association: ray -> mover identity from the ray's geom id (true), positions / velocities only from
    the measured ranges (same circle fit + KF as ScanTracker). One KF per identity."""

    def reset(self):
        super().reset()
        self.by_id: dict = {}

    def update_ids(self, ranges_m, pose, ray_ids):
        """ray_ids: (n,) mover identity per ray (-1 = not a mover / no return)."""
        pts, dirs, valid = self.hit_points(np.asarray(ranges_m, float), pose)
        sensor = np.asarray(pose[0], float)
        self.t += 1
        for tr in self.by_id.values():
            tr.predict(self.F, self.Q)
        seen = {}
        for i in np.flatnonzero(valid & (ray_ids >= 0)):
            seen.setdefault(int(ray_ids[i]), []).append(i)
        self.last_clusters = []
        for mid, rays in seen.items():
            g = np.array(rays)
            c = fit_circle(pts[g], sensor, dirs[g])
            s = self.p["sig1"] if len(g) == 1 else self.p["sigm"]
            self.last_clusters.append((c, len(g)))
            tr = self.by_id.get(mid)
            if tr is None:
                self.by_id[mid] = _KF(c, s, self.p["v0_sd"], mid, self.t)
            else:
                tr.update(c, np.eye(2) * s ** 2)
                tr.hits += 1; tr.nmeas += 1; tr.last_hit = self.t
                if tr.hits >= self.p["n_confirm"]:
                    tr.confirmed = True
        max_coast = int(round(self.p["max_coast_s"] / self.dt))
        self.by_id = {k: v for k, v in self.by_id.items() if self.t - v.last_hit <= max_coast}
        self.tracks = list(self.by_id.values())
        return self.report()
