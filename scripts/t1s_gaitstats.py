"""T1-S footstep-level gait + body-terrain contact analysis from recorded Isaac episodes (kinematic MuJoCo replay on
the exported tile height map). Tests the hypothesis "on stairs the walker hits its body on step edges because it
takes too many small, quick steps" (debug-log 2026-12-14_t1s-stairs-cadence.md).

Per episode, analysis window = 1 s after spawn .. min(t_cross, end of episode) (crossing part only):
  foot contact       : foot-sphere bottom < 2 cm above the height map (as t1_gait.py)
  stride_hz          : touch-downs per foot per second (= stride frequency; one stride = one full leg cycle)
  stride_len_m       : median forward (x) displacement of a foot between its consecutive touch-downs
  swing_s            : median swing duration (lift-off -> touch-down; swings < 40 ms ignored as contact chatter)
  stance_s           : median stance duration
  up-swings          : swings whose touch-down ground is >= 3 cm higher than the lift-off ground (stepping up a stair)
  apex_over_top_cm   : per up-swing, max foot-bottom height minus the ground height at touch-down (the step top)
                       -> how high above the next step's top edge the foot travelled
  min_gap_edge_cm    : per up-swing, min over the swing of (foot bottom - ground under the foot), excluding the
                       first / last 2 ticks -> toe-stub margin over the riser edge
  body contacts      : sample points on every non-foot collision geom of the Menagerie Go2 (trunk box, head
                       cylinder + sphere, hips, thighs, calf/shin cylinders except the lowest calf segment that sits
                       next to the foot) come within TOUCH_TOL of the height map; events = contiguous runs, per body
                       class (head, trunk, hip, thigh, shin), with times and forward position.
Isaac resolves contacts physically, so a replayed body touches rather than penetrates: TOUCH_TOL = 1.5 cm (the
2 cm height-map grid quantises riser position by +-1 cm). Flat-ground episodes are the false-positive check.

  python scripts/t1s_gaitstats.py --set s1_b:assets/t1_terrain/t1s_gate/traj/s1_s1_b.npz:assets/t1_terrain/t1s_gate/tiles_s1.npz \
      --set teacher:assets/t1_terrain/screen/traj/screen_teacher.npz:assets/t1_terrain/screen/screen_tiles.npz \
      --cells flat,stairs_up_10,stairs_up_15 --out archive/T1_terrain_walker/t1s/gait_cadence
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from nmc.locomotion.terrain_mujoco import I2M, build_model, load_tiles  # noqa: E402
from t1_gait import FOOT_R, ground  # noqa: E402


def progress(traj, i):
    """max forward progress from the env origin over the live part of the episode (as t1_render.progress, dict input)."""
    x = traj["pos"][i, :, 0][traj["ep_on"][i]] - traj["origin"][i, 0]
    return float(x.max()) if x.size else 0.0


FEET = ("FL", "FR", "RL", "RR")
TOUCH_TOL = 0.015
UP_STEP = 0.03
CLASSES = ("head", "trunk", "hip", "thigh", "shin")


def _unit_pts(kind, size):
    """sample points (local frame) on a geom: box -> 27 lattice points; cylinder -> 3 rings x 8 + axis; sphere -> 14."""
    L = np.array([-1.0, 0.0, 1.0])
    if kind == mujoco.mjtGeom.mjGEOM_BOX:
        g = np.stack(np.meshgrid(L, L, L, indexing="ij"), -1).reshape(-1, 3)
        return g * size[:3]
    if kind == mujoco.mjtGeom.mjGEOM_CYLINDER:
        r, h = size[0], size[1]
        ang = np.linspace(0, 2 * np.pi, 8, endpoint=False)
        ring = np.stack([r * np.cos(ang), r * np.sin(ang)], -1)
        pts = [np.array([[0, 0, z]]) for z in (-h, 0, h)]
        pts += [np.column_stack([ring, np.full(8, z)]) for z in (-h, 0, h)]
        return np.concatenate(pts)
    if kind == mujoco.mjtGeom.mjGEOM_SPHERE:
        d = [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]]
        d += [[a, b, c] for a in (-1, 1) for b in (-1, 1) for c in (-1, 1)]
        d = np.array(d, float)
        return d / np.linalg.norm(d, axis=1, keepdims=True) * size[0]
    return np.zeros((1, 3))


def body_geoms(m):
    """non-foot collision geoms of the robot -> list of (geom id, class, local sample points)."""
    out = []
    for g in range(m.ngeom):
        if not (m.geom_contype[g] or m.geom_conaffinity[g]):
            continue
        name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
        if name in FEET or name == "terrain":
            continue
        body = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[g]) or ""
        kind = m.geom_type[g]
        if body == "base":
            cls = "trunk" if kind == mujoco.mjtGeom.mjGEOM_BOX else "head"
        elif body.endswith("_hip"):
            cls = "hip"
        elif body.endswith("_thigh"):
            cls = "thigh"
        elif body.endswith("_calf"):
            if m.geom_size[g][1] < 0.04:   # lowest calf segment right above the foot sphere: not a body hit
                continue
            cls = "shin"
        else:
            continue
        out.append((g, cls, _unit_pts(kind, m.geom_size[g])))
    return out


def runs(mask):
    """contiguous True runs -> list of (start, end_exclusive)."""
    r, s = [], None
    for t, v in enumerate(mask):
        if v and s is None:
            s = t
        if not v and s is not None:
            r.append((s, t))
            s = None
    if s is not None:
        r.append((s, len(mask)))
    return r


def analyse(traj, i, tile, m, d, bg, gid):
    on = traj["ep_on"][i]
    dt = float(traj["dt"])
    T = int(on.sum())
    tc = float(traj["t_cross"][i])
    t1 = min(T, int(tc / dt)) if tc > 0 else T
    t0 = min(50, t1 // 4)
    fp = np.zeros((T, 4, 3))
    hits = {c: np.zeros(T, bool) for c in CLASSES}
    for t in range(T):
        d.qpos[0:3] = traj["pos"][i, t]
        d.qpos[3:7] = traj["quat"][i, t]
        d.qpos[7:19] = traj["q"][i, t][I2M]
        mujoco.mj_kinematics(m, d)
        fp[t] = d.geom_xpos[gid]
        for g, cls, lp in bg:
            w = d.geom_xpos[g] + lp @ d.geom_xmat[g].reshape(3, 3).T
            gap = w[:, 2] - ground(tile, w[:, 0], w[:, 1])
            if gap.min() < TOUCH_TOL:
                hits[cls][t] = True
    gr = ground(tile, fp[:, :, 0], fp[:, :, 1])
    clear = fp[:, :, 2] - FOOT_R - gr
    contact = clear < 0.02
    W = slice(t0, t1)
    dur = max((t1 - t0) * dt, 1e-6)
    per_foot = []
    up_apex, up_gap, stride_len, swing_s, stance_s = [], [], [], [], []
    for k in range(4):
        c = contact[W, k]
        sw = [(a + t0, b + t0) for a, b in runs(~c) if b - a >= 2 and a > 0 and b < len(c)]
        st = [(a + t0, b + t0) for a, b in runs(c) if a > 0 and b < len(c)]
        td = [b for _, b in sw]
        per_foot.append(len(td) / dur)
        stride_len += [float(fp[b2, k, 0] - fp[b1, k, 0]) for b1, b2 in zip(td[:-1], td[1:])]
        swing_s += [(b - a) * dt for a, b in sw]
        stance_s += [(b - a) * dt for a, b in st]
        for a, b in sw:
            if gr[b, k] - gr[a - 1, k] >= UP_STEP:
                up_apex.append(float((fp[a:b, k, 2] - FOOT_R).max() - gr[b, k]) * 100)
                inner = clear[a + 2:b - 2, k] if b - a > 4 else clear[a:b, k]
                up_gap.append(float(inner.min()) * 100)
    ev = []
    for cls in CLASSES:
        for a, b in runs(hits[cls][:T]):
            if a < t0:          # spawn settling
                continue
            ev.append(dict(cls=cls, t=round(a * dt, 2), dur_s=round((b - a) * dt, 2),
                           x=round(float(traj["pos"][i, a, 0] - traj["origin"][i, 0]), 2), in_window=a < t1))
    med = lambda v: round(float(np.median(v)), 3) if len(v) else None  # noqa: E731
    met = dict(
        cell=str(traj["cells"][i]), env=int(traj["envs"][i]), success=bool(traj["success"][i]), fall=bool(traj["fall"][i]),
        t_cross=round(tc, 2), window_s=round(dur, 2), n_ticks_50hz=int(T), progress_m=round(progress(traj, i), 2),
        stride_hz=round(float(np.mean(per_foot)), 2), stride_hz_per_foot=[round(float(x), 2) for x in per_foot],
        stride_len_m=med(stride_len), swing_s=med(swing_s), stance_s=med(stance_s),
        n_up_swings=len(up_apex), apex_over_top_cm=med(up_apex), min_gap_edge_cm=med(up_gap),
        up_swings_gap_lt1cm=int(sum(g < 1.0 for g in up_gap)),
        body_contact_events={c: sum(1 for e in ev if e["cls"] == c) for c in CLASSES},
        body_contact_events_in_window=sum(1 for e in ev if e["in_window"]),
        events=ev,
    )
    return met, contact, hits


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", action="append", required=True, help="label:traj.npz:tiles.npz")
    ap.add_argument("--cells", default="flat,stairs_up_10,stairs_up_15")
    ap.add_argument("--out", required=True, help="output prefix (writes .json, .png)")
    a = ap.parse_args()
    cells = a.cells.split(",")
    res, strips = {}, {}
    for spec in a.set:
        label, tp, tl = spec.split(":")
        traj = dict(np.load(os.path.join(ROOT, tp)))   # eager: NpzFile re-decompresses on every key access
        tiles = load_tiles(os.path.join(ROOT, tl))
        for cell in cells:
            idx = [i for i, c in enumerate(traj["cells"]) if str(c) == cell]
            if not idx:
                continue
            tile = tiles[cell]
            m = build_model(tile["h"], tile["x0"], tile["y0"], tile["res"], physics=False)
            d = mujoco.MjData(m)
            gid = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f) for f in FEET]
            bg = body_geoms(m)
            first, mp = idx[0], min(idx, key=lambda j: progress(traj, j))
            eps = []
            for j in idx:
                met, contact, hits = analyse(traj, j, tile, m, d, bg, gid)
                met["pick"] = ("first" if j == first else "") + ("+minprog" if j == mp else "")
                eps.append(met)
                if j == first:
                    strips[(label, cell)] = (contact, hits, float(traj["dt"]), met)
            res[f"{label}|{cell}"] = eps
            print(label, cell, len(eps), "episodes", flush=True)
    summary = {}
    for k, eps in res.items():
        pool = lambda f: [e[f] for e in eps if e[f] is not None]  # noqa: E731
        summary[k] = dict(
            n=len(eps), success=round(float(np.mean([e["success"] for e in eps])), 2),
            stride_hz=round(float(np.mean(pool("stride_hz"))), 2),
            stride_len_m=round(float(np.median(pool("stride_len_m"))), 3) if pool("stride_len_m") else None,
            swing_s=round(float(np.median(pool("swing_s"))), 3) if pool("swing_s") else None,
            apex_over_top_cm=round(float(np.median(pool("apex_over_top_cm"))), 1) if pool("apex_over_top_cm") else None,
            min_gap_edge_cm=round(float(np.median(pool("min_gap_edge_cm"))), 1) if pool("min_gap_edge_cm") else None,
            up_swings=int(sum(e["n_up_swings"] for e in eps)),
            up_swings_gap_lt1cm=int(sum(e["up_swings_gap_lt1cm"] for e in eps)),
            body_events_per_episode={c: round(float(np.mean([e["body_contact_events"][c] for e in eps])), 2) for c in CLASSES},
            episodes_with_head_or_trunk_hit=int(sum(1 for e in eps if e["body_contact_events"]["head"] + e["body_contact_events"]["trunk"] > 0)),
        )
    json.dump(dict(summary=summary, episodes=res, touch_tol_m=TOUCH_TOL, up_step_m=UP_STEP),
              open(a.out + ".json", "w"), indent=1)
    print(json.dumps(summary, indent=1))
    plot(a.out, summary, strips, cells, [s.split(":")[0] for s in a.set])


def plot(out, summary, strips, cells, labels):
    col = {lab: c for lab, c in zip(labels, ("#1f77b4", "#d62728", "#2ca02c", "#9467bd"))}
    fig = plt.figure(figsize=(13, 9))
    gs = fig.add_gridspec(3, 3, height_ratios=[1, 1, 1.1])
    x = np.arange(len(cells))
    wdt = 0.8 / max(len(labels), 1)
    for p, (key, ylab) in enumerate([("stride_hz", "stride frequency (Hz / foot)"), ("stride_len_m", "stride length (m)"),
                                     ("apex_over_top_cm", "swing apex over step top (cm)")]):
        ax = fig.add_subplot(gs[0, p])
        for li, lab in enumerate(labels):
            v = [summary.get(f"{lab}|{c}", {}).get(key) for c in cells]
            v = [np.nan if q is None else q for q in v]
            ax.bar(x + li * wdt - 0.4 + wdt / 2, v, wdt, label=lab, color=col[lab])
        ax.set_xticks(x, cells, fontsize=8)
        ax.set_ylabel(ylab, fontsize=9)
        if p == 0:
            ax.legend(fontsize=8)
    ax = fig.add_subplot(gs[1, 0])
    for li, lab in enumerate(labels):
        v = [summary.get(f"{lab}|{c}", {}).get("swing_s") for c in cells]
        ax.bar(x + li * wdt - 0.4 + wdt / 2, [np.nan if q is None else q for q in v], wdt, color=col[lab])
    ax.set_xticks(x, cells, fontsize=8)
    ax.set_ylabel("median swing duration (s)", fontsize=9)
    ax = fig.add_subplot(gs[1, 1])
    for li, lab in enumerate(labels):
        v = [summary.get(f"{lab}|{c}", {}).get("min_gap_edge_cm") for c in cells]
        ax.bar(x + li * wdt - 0.4 + wdt / 2, [np.nan if q is None else q for q in v], wdt, color=col[lab])
    ax.set_xticks(x, cells, fontsize=8)
    ax.set_ylabel("min foot gap over riser, up-swings (cm)", fontsize=9)
    ax = fig.add_subplot(gs[1, 2])
    for li, lab in enumerate(labels):
        v = [sum(summary.get(f"{lab}|{c}", {}).get("body_events_per_episode", {}).values()) if f"{lab}|{c}" in summary else np.nan
             for c in cells]
        ax.bar(x + li * wdt - 0.4 + wdt / 2, v, wdt, color=col[lab])
    ax.set_xticks(x, cells, fontsize=8)
    ax.set_ylabel("body-terrain contact events / episode", fontsize=9)
    hard = cells[-1]
    for li, lab in enumerate(labels[:2]):
        if (lab, hard) not in strips:
            continue
        contact, hits, dt, met = strips[(lab, hard)]
        ax = fig.add_subplot(gs[2, :]) if li == 0 else ax
        T = contact.shape[0]
        off = li * 10
        for k in range(4):
            on = np.where(contact[:, k])[0]
            ax.scatter(on * dt, np.full(on.size, off + k), s=1.5, c="k", marker="s")
        for ci, cls in enumerate(CLASSES):
            h = np.where(hits[cls][:T])[0]
            ax.scatter(h * dt, np.full(h.size, off + 4.5 + ci * 0.9), s=6, c="r", marker="|")
            ax.text(-0.3, off + 4.5 + ci * 0.9, cls, fontsize=6, ha="right", va="center", color="r")
        ax.text(-0.3, off + 1.5, f"{lab}\nfeet", fontsize=7, ha="right", va="center")
        if met["t_cross"] > 0:
            ax.axvline(met["t_cross"], color=col[lab], ls="--", lw=0.8)
    if any((lab, hard) in strips for lab in labels[:2]):
        ax.set_yticks([])
        ax.set_xlabel("time (s)")
        ax.set_title(f"{hard}, first recorded episode: foot stance (black, rows FL/FR/RL/RR) and body-terrain contacts "
                     f"(red, < {TOUCH_TOL * 100:.1f} cm); dashed = crossed", fontsize=9)
    fig.suptitle("Stair cadence hypothesis: " + " vs ".join(f"{lab} (n={summary.get(f'{lab}|{hard}', {}).get('n', '?')}/cell)"
                 for lab in labels) + "; Isaac recordings replayed on the exported tiles", fontsize=10)
    fig.tight_layout()
    fig.savefig(out + ".png", dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    main()
