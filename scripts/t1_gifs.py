"""T1 GIF set with the PLAN §3 selection rules (no cherry-picking). Renders through t1_render.py.

For each arm and each terrain family (flat, rough, slope_up/down, stairs_up/down, boxes, obstacles, gap):
  * PASS GIF: the hardest level whose success rate in --csv is >= --pass-thr, showing the FIRST recorded
    episode of that cell (lowest env index), whatever its outcome;
  * FAIL GIF: the hardest level of the family that has any failure, showing the first recorded episode
    that failed there. If no recorded episode failed in that cell, the GIF is skipped and logged.
Optional --pair teacher_arm,student_arm: side-by-side GIFs on the stairs cells of the PASS rule for the teacher.
Writes <out>/gif_index.csv (gif, arm, family, cell, rule, success_rate, episode_outcome).

  python scripts/t1_gifs.py --csv screen_eval.csv --tiles screen_tiles.npz --traj teacher=.../screen_teacher.npz \
      --out archive/T1_terrain_walker/gifs --tag screen
"""
from __future__ import annotations

import argparse
import csv
import os
import subprocess
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable


def family_levels(rows, arm):
    fam = defaultdict(dict)
    for r in rows:
        if r["arm"] != arm:
            continue
        fam[r["family"]].setdefault(r["cell"], {"level": float(r["level"]), "succ": []})["succ"].append(int(r["success"]))
    return fam


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--tiles", required=True)
    ap.add_argument("--traj", action="append", required=True, help="arm=path.npz (recorded trajectories)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--tag", default="screen")
    ap.add_argument("--pass-thr", type=float, default=0.8)
    ap.add_argument("--pair", default="", help="teacher_arm,student_arm for side-by-side stairs GIFs")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--w", type=int, default=360)
    ap.add_argument("--h", type=int, default=270)
    ap.add_argument("--stride", type=int, default=5)
    a = ap.parse_args()
    rows = list(csv.DictReader(open(a.csv)))
    trajs = dict(t.split("=", 1) for t in a.traj)
    os.makedirs(a.out, exist_ok=True)
    jobs, index = [], []
    for arm, tpath in trajs.items():
        tr = np.load(tpath)
        cells_rec = [str(c) for c in tr["cells"]]
        rec_fail = {c: [bool(f) or not bool(s) for cc, f, s in zip(cells_rec, tr["fall"], tr["success"]) if cc == c]
                    for c in set(cells_rec)}
        for fam, cells in sorted(family_levels(rows, arm).items()):
            order = sorted(cells, key=lambda c: cells[c]["level"])
            rate = {c: float(np.mean(cells[c]["succ"])) for c in order}
            passed = [c for c in order if rate[c] >= a.pass_thr]
            failed = [c for c in order if rate[c] < 1.0]
            if passed:
                c = passed[-1]
                out = os.path.join(a.out, f"{a.tag}_{arm}_{c}_pass.gif")
                oc = "fail" if rec_fail.get(c, [True])[0] else "cross"
                jobs.append(["--panel", f"{tpath}:{c}:0:{arm}", "--pick", "first", "--out", out])
                index.append((os.path.basename(out), arm, fam, c, f"hardest level with success>={a.pass_thr}", rate[c], oc))
            if failed:
                c = failed[-1]
                if any(rec_fail.get(c, [])):
                    out = os.path.join(a.out, f"{a.tag}_{arm}_{c}_fail.gif")
                    jobs.append(["--panel", f"{tpath}:{c}:0:{arm}", "--pick", "fail", "--out", out])
                    index.append((os.path.basename(out), arm, fam, c, "hardest level with a failure; first failed recorded ep",
                                  rate[c], "fail"))
                else:
                    print(f"[t1_gifs] {arm} {c}: failures in eval but none among recorded episodes -> no fail GIF")
    if a.pair:
        ta, sa = a.pair.split(",")
        fam = family_levels(rows, ta)
        for f in ("stairs_up", "stairs_down"):
            if f not in fam:
                continue
            cells = fam[f]
            order = sorted(cells, key=lambda c: cells[c]["level"])
            passed = [c for c in order if np.mean(cells[c]["succ"]) >= a.pass_thr] or order[:1]
            c = passed[-1]
            out = os.path.join(a.out, f"{a.tag}_pair_{ta}_vs_{sa}_{c}.gif")
            jobs.append(["--panel", f"{trajs[ta]}:{c}:0:{ta}", "--panel", f"{trajs[sa]}:{c}:0:{sa}", "--pick", "first",
                         "--out", out])
            index.append((os.path.basename(out), f"{ta}|{sa}", f, c, "teacher's hardest passed stairs level; first episode",
                          float(np.mean(cells[c]["succ"])), "-"))

    def run(j):
        cmd = [PY, os.path.join(HERE, "t1_render.py"), "--tiles", a.tiles, "--w", str(a.w), "--h", str(a.h),
               "--stride", str(a.stride)] + j
        r = subprocess.run(cmd, capture_output=True, text=True)
        return j[-1], r.returncode, (r.stdout + r.stderr).strip().splitlines()[-1:] or [""]

    with ThreadPoolExecutor(a.workers) as ex:
        for out, rc, tail in ex.map(run, jobs):
            print(f"[t1_gifs] {'OK ' if rc == 0 else 'ERR'} {os.path.basename(out)} {tail[0][:160]}", flush=True)
    with open(os.path.join(a.out, f"gif_index_{a.tag}.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["gif", "arm", "family", "cell", "rule", "success_rate", "episode_outcome"])
        w.writerows(index)
    print(f"[t1_gifs] {len(jobs)} GIFs; index -> {a.out}/gif_index_{a.tag}.csv")


if __name__ == "__main__":
    main()
