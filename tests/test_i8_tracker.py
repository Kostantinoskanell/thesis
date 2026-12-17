"""I8: synthetic checks of the scan tracker (no MuJoCo)."""
import numpy as np

from nmc.controllers.scan_tracker import IdentityTracker, ScanTracker, fit_circle, ray_bearings


def cast(pose, discs, n=32, rmax=8.0):
    """Analytic 2-D ray cast against discs (x, y, r) + square arena walls at +-4.9."""
    (px, py), yaw = pose
    out, ids = np.full(n, rmax), np.full(n, -1)
    for i, b in enumerate(ray_bearings(n)):
        dx, dy = np.cos(yaw + b), np.sin(yaw + b)
        best = rmax
        for t in [(4.9 - px) / dx if dx > 1e-9 else np.inf, (-4.9 - px) / dx if dx < -1e-9 else np.inf,
                  (4.9 - py) / dy if dy > 1e-9 else np.inf, (-4.9 - py) / dy if dy < -1e-9 else np.inf]:
            best = min(best, t)
        for j, (cx, cy, r) in enumerate(discs):
            fx, fy = px - cx, py - cy
            bq = fx * dx + fy * dy
            cq = fx * fx + fy * fy - r * r
            disc = bq * bq - cq
            if disc >= 0:
                t = -bq - np.sqrt(disc)
                if 0 < t < best:
                    best, ids[i] = t, j
        out[i] = min(best, rmax)
    return out, ids


def test_fit_circle_two_points():
    c = np.array([2.0, 0.3])
    sensor = np.zeros(2)
    angs = np.array([0.05, 0.25])
    pts, dirs = [], []
    for a in angs:
        r, _ = cast(((0.0, 0.0), 0.0), [(c[0], c[1], 0.4)], n=32)
        d = np.array([np.cos(a), np.sin(a)])
        fx = -c
        bq = fx @ d
        t = -bq - np.sqrt(bq * bq - (fx @ fx - 0.16))
        pts.append(t * d); dirs.append(d)
    est = fit_circle(np.array(pts), sensor, np.array(dirs))
    assert np.linalg.norm(est - c) < 1e-3


def _run(tr_cls, ident):
    dt = 0.04
    tr = tr_cls(dt)
    statics = [(-2.0, 2.0, 0.4)]
    m, v = np.array([3.0, -1.5]), np.array([-0.3, 0.25])
    pose = ((0.0, 0.0), 0.3)
    errs = []
    for k in range(75):
        rng, ids = cast(pose, [(m[0], m[1], 0.4), statics[0]])
        if ident:
            est = tr.update_ids(rng, pose, np.where(ids == 0, 7, -1))
        else:
            est = tr.update(rng, pose, statics)
        if k > 40:
            conf = [e for e, t in zip(est, tr.tracks) if t.confirmed]
            assert len(conf) == 1, est          # the static disc is never tracked
            errs.append(np.hypot(conf[0][3] - v[0], conf[0][4] - v[1]))
        m = m + v * dt
    return np.median(errs)


def test_tracker_recovers_velocity():
    assert _run(ScanTracker, False) < 0.1
    assert _run(IdentityTracker, True) < 0.1
