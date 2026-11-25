"""R3 illustration: efference-copy (ego-motion-cancelled) event LiDAR + LGMD looming sectors.

Toy, pure-numpy top-down scene (no MuJoCo): the robot drives forward at constant speed past
static discs while one disc moves across its path. Per frame:
  left   -- scene with the 32 LiDAR rays (same layout as Go2NavEnv: yaw + linspace(-pi, pi, 32))
  middle -- per-ray events from (a) the raw range change over a 4-decision lag and
            (b) the ego-motion-cancelled residual: the previous scan is warped by the robot's own
            commanded displacement (efference copy) and re-binned into rays to predict the
            static-world scan; rays at object silhouette edges are masked (their change is a
            sampling artefact at 11.25 deg spacing); only the difference to the prediction
            is encoded.
            Both are multi-threshold delta-modulated (levels at 0.03/0.06/0.12 m).
            Raw events fire on every static obstacle the robot drives toward; cancelled
            events fire (almost) only on the moving disc.
  right  -- 8 LGMD-style looming sectors (4 rays each): ON (approaching) cancelled events
            weighted by 1/r excite, neighbours inhibit with a one-frame delay, spike-frequency
            adaptation on the output.
Writes archive/R3_snn_student_gap/efco_lidar.gif (+ .png of the last frame).
The yaw-rate term of the prediction is omitted here (the toy robot drives straight);
the full proposal also shifts the prediction by the omega-induced ray rotation.
"""
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "archive" / "R3_snn_student_gap"
OUT.mkdir(parents=True, exist_ok=True)

N_RAYS, R_MAX, DT, V, LAG = 32, 8.0, 0.04, 0.5, 4
ANG = np.linspace(-np.pi, np.pi, N_RAYS, endpoint=False)       # robot frame, heading = +x
LEVELS = np.array([0.03, 0.06, 0.12])                             # delta-modulation thresholds (m)
STATIC = [(1.6, 0.9, 0.4), (2.8, -1.0, 0.4), (4.2, 0.4, 0.4), (0.6, -1.6, 0.4)]
MOVER0, MOVER_V, MOVER_R = np.array([3.4, -2.6]), np.array([-0.15, 0.55]), 0.4


def ranges(pos, discs):
    r = np.full(N_RAYS, R_MAX)
    d = np.stack([np.cos(ANG), np.sin(ANG)], 1)                    # heading 0
    for cx, cy, rad in discs:
        oc = pos - np.array([cx, cy])
        b = d @ oc
        c = oc @ oc - rad * rad
        disc = b * b - c
        ok = disc >= 0
        t = -b - np.sqrt(np.where(ok, disc, 0.0))
        hit = ok & (t > 0)
        r = np.where(hit, np.minimum(r, t), r)
    return r


def predict_static(r_old, disp):
    """Efference-copy prediction of the current scan if the world were static: warp the
    previous scan's hit points by the robot's own (commanded) displacement and re-bin them
    into the nearest ray (min range per ray); rays that receive no warped point keep the
    old range."""
    hit = r_old < R_MAX
    px = r_old * np.cos(ANG) - disp[0]
    py = r_old * np.sin(ANG) - disp[1]
    rr = np.hypot(px, py)
    aa = np.arctan2(py, px)
    idx = np.round((aa + np.pi) / (2 * np.pi / N_RAYS)).astype(int) % N_RAYS
    pred = np.full(N_RAYS, np.inf)
    for i in np.where(hit)[0]:
        pred[idx[i]] = min(pred[idx[i]], rr[i])
    return np.where(np.isfinite(pred), pred, r_old)


def edge_mask(r, jump_m=0.5):
    """True for rays next to a range discontinuity (object silhouette edge). At 11.25 deg
    ray spacing these rays graze object boundaries, so their range changes are dominated by
    sampling, not motion; their events are suppressed."""
    d = np.abs(np.diff(np.concatenate([r[-1:], r, r[:1]])))
    return (d[:-1] > jump_m) | (d[1:] > jump_m)


def quantise(x):
    """signed multi-threshold delta modulation: number of levels crossed (0..3), signed."""
    return np.sign(x) * (np.abs(x)[:, None] >= LEVELS[None, :]).sum(1)


n_frames = 70
hist, pos_hist, mover_hist = [], [], []
for k in range(n_frames + LAG):
    pos = np.array([-0.5 + V * DT * 2 * k, 0.0])                   # 2 env steps per frame
    mov = MOVER0 + MOVER_V * DT * 2 * k
    discs = STATIC + [(mov[0], mov[1], MOVER_R)]
    hist.append(ranges(pos, discs)); pos_hist.append(pos); mover_hist.append(mov)
hist = np.array(hist)

raw_ev, can_ev, lgmd = [], [], []
exc_prev = np.zeros(8); adapt = np.zeros(8)
for k in range(LAG, n_frames + LAG):
    dr = hist[k] - hist[k - LAG]
    valid = (hist[k] < R_MAX) & (hist[k - LAG] < R_MAX)
    dr = np.where(valid, dr, 0.0)
    pred = predict_static(hist[k - LAG], np.array([V * DT * 2 * LAG, 0.0]))  # efference copy
    keep = valid & (pred < R_MAX) & ~edge_mask(hist[k]) & ~edge_mask(pred)
    resid = np.where(keep, hist[k] - pred, 0.0)
    raw_ev.append(quantise(dr)); ce = quantise(resid); can_ev.append(ce)
    on = np.clip(-ce, 0, None) / np.maximum(hist[k], 0.3)            # approaching, 1/r weighted
    exc = on.reshape(8, 4).sum(1)
    inh = 0.5 * (np.roll(exc_prev, 1) + np.roll(exc_prev, -1))        # delayed lateral inhibition
    drive = np.clip(exc - inh - adapt, 0, None)
    adapt = 0.8 * adapt + 0.2 * drive                                # spike-frequency adaptation
    exc_prev = exc
    lgmd.append(drive)
raw_ev, can_ev, lgmd = np.array(raw_ev), np.array(can_ev), np.array(lgmd)
ymax_l = max(1e-6, lgmd.max())

fig, (a0, a1, a2) = plt.subplots(1, 3, figsize=(10, 3.4), dpi=75,
                                 gridspec_kw={"width_ratios": [1.15, 1.3, 0.9]})


def draw(f):
    k = f + LAG
    pos, mov, r = pos_hist[k], mover_hist[k], hist[k]
    for a in (a0, a1, a2):
        a.clear()
    for cx, cy, rad in STATIC:
        a0.add_patch(plt.Circle((cx, cy), rad, color="#8C8C8C"))
    a0.add_patch(plt.Circle(tuple(mov), MOVER_R, color="#C44E52"))
    a0.arrow(mov[0], mov[1], MOVER_V[0] * 1.2, MOVER_V[1] * 1.2, head_width=0.12, color="#C44E52")
    for i in range(N_RAYS):
        e = np.array([np.cos(ANG[i]), np.sin(ANG[i])]) * min(r[i], 3.5)
        col = "#C44E52" if can_ev[f, i] != 0 else ("#DD8452" if raw_ev[f, i] != 0 else "#c9d6ea")
        a0.plot([pos[0], pos[0] + e[0]], [pos[1], pos[1] + e[1]], color=col, lw=0.8)
    a0.plot(*pos, marker=">", ms=10, color="#4C72B0")
    a0.set_xlim(-1, 5.5); a0.set_ylim(-3, 3); a0.set_aspect("equal"); a0.set_xticks([]); a0.set_yticks([])
    a0.set_title("scene + 32 LiDAR rays (red = moving disc)", fontsize=8)
    x = np.arange(N_RAYS)
    a1.bar(x - 0.2, raw_ev[f], width=0.4, color="#DD8452", label=f"raw Δr events ({int(np.abs(raw_ev[f]).sum())})")
    a1.bar(x + 0.2, can_ev[f], width=0.4, color="#C44E52",
           label=f"ego-motion-cancelled ({int(np.abs(can_ev[f]).sum())})")
    a1.axhline(0, color="k", lw=0.5)
    a1.set_ylim(-3.5, 3.5); a1.set_xlabel("ray (0 = behind, 16 = ahead)", fontsize=8)
    a1.set_ylabel("events (−: approaching, +: receding)", fontsize=8)
    a1.legend(fontsize=7, loc="upper left")
    a1.set_title("delta-modulated events per ray (3 thresholds)", fontsize=8)
    a2.bar(np.arange(8), lgmd[f], color="#55A868")
    a2.set_ylim(0, ymax_l * 1.1); a2.set_xticks(range(8))
    a2.set_xticklabels(["B", "BR", "R", "FR", "F", "FL", "L", "BL"], fontsize=7)
    a2.set_title("LGMD looming sectors", fontsize=8)
    fig.suptitle("EfCo-LiDAR: efference-copy event LiDAR — only unexplained change spikes", fontsize=9)
    fig.tight_layout()


draw(n_frames - 1)
fig.savefig(OUT / "efco_lidar.png")
FuncAnimation(fig, draw, frames=list(range(0, n_frames, 3)) + [n_frames - 1] * 3).save(
    OUT / "efco_lidar.gif", writer=PillowWriter(fps=5))
print("raw events/frame", np.abs(raw_ev).sum(1).mean().round(2),
      "cancelled events/frame", np.abs(can_ev).sum(1).mean().round(2))
