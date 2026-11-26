"""R3 S3: tune the LiDAR event encoders on HELD-OUT training-distribution episodes
(data/t2_s3/heldout.npz from scripts/s3_record_heldout.py, seeds 200000+; never the
evaluation seeds 30000-30149).

Per configuration and per decision (episode start excluded) it measures, from the MuJoCo
per-ray ground truth:
  ev_static   input events per decision on rays that are NOT mover-related
  ev_mover    input events per decision on mover-related rays (ray hits a mover now or at
              the previous decision, dilated by one ray)
  detect@W    fraction of "mover visible" decisions (>= 1 ray hits a mover within 4 m) with at
              least one event on that mover's related rays during the last W decisions
              (1 - detect = the mover is hidden; the toy in archive/R3_snn_student_gap hid
              it in 36 of 63 frames)
  det_appr    the same, restricted to movers within 3 m whose clearance shrinks (> 0.05 m/s)
  masked_mv   fraction of mover-ray decisions masked (edge_mode = mask)
Split: tuning episodes = the first 40, confirmation = the last 20.

Usage: python scripts/s3_tune_events.py [--part grid|lgmd|confirm|faults]
Writes archive/T2_student_v2/s3_events/tuning_<part>.md
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from nmc.encoding.lidar_events import LidarEventEncoder, SECTORS, DT, N_LIDAR  # noqa: E402
from nmc.envs.faults import apply_fault, motion_channels  # noqa: E402
from t2_data import fault_from_row  # noqa: E402

OUT = ROOT / "archive" / "T2_student_v2" / "s3_events"
D = np.load(ROOT / "data" / "t2_s3" / "heldout.npz", allow_pickle=True)
ACT = {0: (0.6, 0.0), 1: (0.3, 1.0), 2: (0.3, -1.0), 3: (0.0, 0.0)}


def episodes(sel):
    for j in sel:
        m = D["ep"] == j
        yield j, np.where(m)[0]


def mover_truth(idx):
    """per decision: related-ray mask (32,), visible flag, approaching flag, mover id."""
    kind, mover, rng = D["kind"][idx], D["mover"][idx], D["range"][idx]
    pose, mv = D["pose"][idx], D["movers"][idx]
    n = len(idx)
    rel = np.zeros((n, 3, N_LIDAR), bool)
    vis = np.zeros((n, 3), bool)
    appr = np.zeros((n, 3), bool)
    for m in range(3):
        hit = mover == m
        h = hit.copy()
        h[1:] |= hit[:-1]
        h = h | np.roll(h, 1, 1) | np.roll(h, -1, 1)
        rel[:, m] = h
        vis[:, m] = (hit & (rng <= 4.0)).any(1)
        clear = np.hypot(mv[:, m, 0] - pose[:, 0], mv[:, m, 1] - pose[:, 1]) - mv[:, m, 2]
        cs = np.zeros(n)
        cs[1:] = (clear[:-1] - clear[1:]) / DT
        appr[:, m] = vis[:, m] & (clear < 3.0) & (cs > 0.05)
    return rel, vis, appr


def ego_override(kind_, idx, k):
    if kind_ == "commanded":
        v, w = ACT[int(D["a"][idx[k - 1]])]
        d, dth = v * DT, w * DT
        return d * np.cos(dth / 2), d * np.sin(dth / 2), dth
    if kind_ == "oracle":
        p0, p1 = D["pose"][idx[k - 1]], D["pose"][idx[k]]
        c, s = np.cos(p0[2]), np.sin(p0[2])
        dx, dy = p1[0] - p0[0], p1[1] - p0[1]
        dth = np.arctan2(np.sin(p1[2] - p0[2]), np.cos(p1[2] - p0[2]))
        return c * dx + s * dy, -s * dx + c * dy, dth
    return None


def evaluate(spec, sel, ego="measured", faults=False, W=(1, 3, 5)):
    acc = {"n": 0, "ev_static": 0, "ev_mover": 0, "ev_all": 0, "lgmd": 0, "lgmd_mv": 0,
           "mv_rays": 0, "mv_masked": 0, **{f"vis{w}": 0 for w in W}, **{f"det{w}": 0 for w in W},
           "appr": 0, "det_appr": 0, "lg_appr": 0, "lg_appr_n": 0}
    for j, idx in episodes(sel):
        obs = D["obs"][idx]
        if faults:
            f = fault_from_row(D["fault"][j])
            obs = np.stack([apply_fault(o, f, k) for k, o in enumerate(obs)])
        rel, vis, appr = mover_truth(idx)
        enc = LidarEventEncoder(spec)
        n = len(idx)
        evr = np.zeros((n, N_LIDAR), np.int64)
        lg = np.zeros((n, 8), np.int64)
        for k in range(n):
            if k > 0 and ego != "measured" and enc.mode != "sd":
                enc.ego_override = ego_override(ego, idx, k)
            enc.step(obs[k])
            evr[k] = enc.last_events[:N_LIDAR] + enc.last_events[N_LIDAR:]
            lg[k] = enc.last_lgmd
            if k > 0:
                mvray = rel[k].any(0) & (D["kind"][idx[k]] == 3)
                acc["mv_rays"] += int(mvray.sum()); acc["mv_masked"] += int((enc.last_masked & mvray).sum())
        anyrel = rel.any(1)
        acc["n"] += n - 1
        acc["ev_all"] += int(evr[1:].sum())
        acc["ev_mover"] += int((evr * anyrel)[1:].sum())
        acc["ev_static"] += int((evr * ~anyrel)[1:].sum())
        acc["lgmd"] += int(lg[1:].sum())
        # LGMD spikes in a sector that contains a mover-related ray
        sect_mv = anyrel[:, SECTORS].any(2)
        acc["lgmd_mv"] += int((lg * sect_mv)[1:].sum())
        for m in range(3):
            hitm = (evr[:, None, :] > 0)[:, 0] & rel[:, m]
            got = hitm.any(1)
            cg = np.concatenate([[0], np.cumsum(got)])          # cg[k+1] = got[0..k]
            def window(w, cg=cg):
                return (cg[1:] - cg[np.maximum(0, np.arange(n) - w + 1)]) > 0
            for w in W:
                win = window(w)
                acc[f"vis{w}"] += int(vis[1:, m].sum()); acc[f"det{w}"] += int((win & vis[:, m])[1:].sum())
            win3 = window(3)
            acc["appr"] += int(appr[1:, m].sum()); acc["det_appr"] += int((win3 & appr[:, m])[1:].sum())
            # LGMD: a spike in a sector holding this mover within the last 5 decisions
            sm = rel[:, m][:, SECTORS].any(2)
            lgm = ((lg > 0) & sm).any(1)
            cl = np.concatenate([[0], np.cumsum(lgm)])
            win5 = (cl[1:] - cl[np.maximum(0, np.arange(n) - 4)]) > 0
            acc["lg_appr_n"] += int(appr[1:, m].sum()); acc["lg_appr"] += int((win5 & appr[:, m])[1:].sum())
    n = acc["n"]
    r = {"ev/dec": acc["ev_all"] / n, "ev_static": acc["ev_static"] / n, "ev_mover": acc["ev_mover"] / n,
         **{f"detect@{w}": acc[f"det{w}"] / max(1, acc[f"vis{w}"]) for w in W},
         "det_appr@3": acc["det_appr"] / max(1, acc["appr"]),
         "masked_mv": acc["mv_masked"] / max(1, acc["mv_rays"]),
         "lgmd/dec": acc["lgmd"] / n, "lgmd_prec": acc["lgmd_mv"] / max(1, acc["lgmd"]),
         "lgmd_appr@5": acc["lg_appr"] / max(1, acc["lg_appr_n"]),
         "vis_frames": acc["vis1"], "appr_frames": acc["appr"]}
    return r


def dense_delta(sel, faults=False):
    """the MLP's motion channels (gain 25, lag 4): nonzero channels and rate-coded spikes."""
    nz, tot, n = 0, 0.0, 0
    for j, idx in episodes(sel):
        obs = D["obs"][idx]
        if faults:
            f = fault_from_row(D["fault"][j])
            obs = np.stack([apply_fault(o, f, k) for k, o in enumerate(obs)])
        for k in range(1, len(idx)):
            m = motion_channels(obs[max(0, k - 7):k + 1, :32])
            nz += int((m > 0).sum()); tot += float(m.sum()); n += 1
    return {"nonzero/dec": nz / n, "sum/dec": tot / n, "rate_spikes_T5": tot / n * 0.2 * 5,
            "rate_spikes_T20": tot / n * 0.2 * 20}


def fmt(rows, keys):
    out = ["| config | " + " | ".join(keys) + " |", "|---" * (len(keys) + 1) + "|"]
    for name, r in rows:
        out.append(f"| `{name}` | " + " | ".join(f"{r[k]:.3f}" if isinstance(r[k], float) else str(r[k])
                                                 for k in keys) + " |")
    return "\n".join(out)


KEYS = ["ev/dec", "ev_static", "ev_mover", "detect@1", "detect@3", "detect@5", "det_appr@3", "masked_mv"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", default="grid")
    ap.add_argument("--specs", default="")
    args = ap.parse_args()
    tune, conf = range(0, 40), range(40, 60)
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    if args.part == "grid":
        for th in (0.005, 0.01, 0.02):
            rows.append((f"sd:theta={th}", evaluate(f"sd:theta={th}", tune)))
            for em in ("nearest", "interp", "fg", "interval", "mask"):
                for edge in ((0.05, 0.1, 0.2, 0.4) if em != "interp" else (1.0,)):
                    s = f"ego:theta={th},edge_mode={em},edge={edge}"
                    rows.append((s, evaluate(s, tune)))
                    print(s, {k: round(rows[-1][1][k], 3) for k in KEYS}, flush=True)
        txt = fmt(rows, KEYS)
    elif args.part == "interval":   # added after the first grid (edge_mode interval)
        for th in (0.005, 0.01, 0.02):
            for edge in (0.05, 0.1, 0.2, 0.4):
                s = f"ego:theta={th},edge_mode=interval,edge={edge}"
                rows.append((s, evaluate(s, tune)))
                print(s, {k: round(rows[-1][1][k], 3) for k in KEYS}, flush=True)
        txt = fmt(rows, KEYS)
    elif args.part == "ego":        # ego-motion source / leak, at given specs
        for s in args.specs.split(";"):
            for ego in ("measured", "commanded", "oracle"):
                rows.append((f"{s} [{ego}]", evaluate(s, tune, ego=ego)))
                print(rows[-1][0], {k: round(rows[-1][1][k], 3) for k in KEYS}, flush=True)
        txt = fmt(rows, KEYS)
    elif args.part == "lgmd":
        base = args.specs
        for thl in (0.5, 1.0, 2.0):
            for wl in (0.0, 0.25, 0.5):
                s = f"{base},theta_l={thl},w_lat={wl}"
                rows.append((s, evaluate(s, tune)))
                print(s, {k: round(rows[-1][1][k], 3) for k in ("lgmd/dec", "lgmd_prec", "lgmd_appr@5")}, flush=True)
        txt = fmt(rows, ["lgmd/dec", "lgmd_prec", "lgmd_appr@5", "ev/dec"])
    elif args.part in ("confirm", "faults"):
        f = args.part == "faults"
        sel = conf if not f else range(0, 60)
        for s in args.specs.split(";"):
            rows.append((s, evaluate(s, sel, faults=f)))
        txt = fmt(rows, KEYS + ["lgmd/dec", "lgmd_prec", "lgmd_appr@5"])
        dd = dense_delta(sel, faults=f)
        txt += "\n\nDense Δ (MLP motion channels, gain 25, lag 4): " + \
            ", ".join(f"{k} {v:.2f}" for k, v in dd.items())
    print(txt)
    (OUT / f"tuning_{args.part}.md").write_text(txt + "\n")


if __name__ == "__main__":
    main()
