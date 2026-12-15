"""Render the paused-students snapshot (seed 0, it 600): per arm x cell, the first recorded episode and the
lowest-progress recorded episode (rule fixed in advance, same as the SNN gates), GIF + strip + gait diagram, and
an index with success / falls / forward-vs-commanded. Video verdicts are added by hand to index.md afterwards.

  python scripts/t1_paused_render.py
"""
import csv
import json
import os
import subprocess
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
PY = sys.executable
A = os.path.join(ROOT, "assets", "t1_terrain", "paused")
OUT = os.path.join(ROOT, "archive", "T1_terrain_walker", "paused_students")
ARMS = ("p_mlp", "b_mlp", "b_gru")
CELLS = ("flat", "rough_04", "slope_up_20", "stairs_up_10")


def main():
    os.makedirs(OUT, exist_ok=True)
    rows = [r for r in csv.DictReader(open(os.path.join(A, "paused_eval.csv"))) if r["tag"] == "paused"]
    agg = defaultdict(list)
    for r in rows:
        agg[(r["arm"], r["cell"])].append(r)
    tiles = os.path.join(A, "paused_tiles.npz")
    jobs = []
    for arm in ARMS:
        traj = os.path.join(A, "traj", f"paused_{arm}.npz")
        for c in CELLS:
            for pick in ("first", "minprog"):
                base = os.path.join(OUT, f"paused_{arm}_{c}_{pick}")
                jobs.append(((arm, c, pick, base),
                             [PY, os.path.join(HERE, "t1_render.py"), "--tiles", tiles, "--panel", f"{traj}:{c}:0:{arm}",
                              "--pick", pick, "--out", base + ".gif", "--w", "360", "--h", "270", "--stride", "5"],
                             [PY, os.path.join(HERE, "t1_gait.py"), "--tiles", tiles, "--traj", traj, "--cell", c,
                              "--pick", pick, "--label", arm, "--out", base + "_gait"]))

    def run(j):
        r1 = subprocess.run(j[1], capture_output=True, text=True)
        r2 = subprocess.run(j[2], capture_output=True, text=True)
        met = json.loads(r2.stdout.strip().splitlines()[-1]) if r2.returncode == 0 else {"error": r2.stderr[-300:]}
        return r1.returncode, met

    with ThreadPoolExecutor(4) as ex:
        res = list(ex.map(run, jobs))
    L = ["# Paused students snapshot (seed 0, DAgger it 600, recipe v2): quick screen", "",
         "Paused by the user on 2026-12-14 (T1-S redirect). Isaac quick screen: 16 episodes per cell, terrain seed 1234,",
         "spawn seed 100, num-rows 1 (same protocol as the SNN gates A/B). Clips: rule fixed in advance, i.e. the first",
         "recorded episode and the lowest-progress recorded episode per cell. Rendered by MuJoCo kinematic replay.", "",
         "| arm | " + " | ".join(f"{c} success / falls" for c in CELLS) + " |", "|---|" + "---|" * len(CELLS)]
    for arm in ARMS:
        cs = []
        for c in CELLS:
            v = agg[(arm, c)]
            cs.append(f"{sum(int(r['success']) for r in v) / len(v):.2f} / {sum(int(r['fall']) for r in v) / len(v):.2f}"
                      if v else "–")
        L.append(f"| {arm} | " + " | ".join(cs) + " |")
    L += ["", "| clip | forward / commanded (m) | t_cross (s) | speed (m/s) | base h (m) | diag / lateral | slip (m/s) | verdict |",
          "|---|---|---|---|---|---|---|---|"]
    with open(os.path.join(OUT, "gif_index.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["gif", "arm", "cell", "pick", "render_rc", "forward_m", "commanded_m", "t_cross", "mean_speed",
                    "base_h_median", "diag_agree", "lateral_agree", "stance_slip_ms"])
        for (meta, *_), (rc, m) in zip(jobs, res):
            arm, c, pick, base = meta
            g = os.path.basename(base) + ".gif"
            w.writerow([g, arm, c, pick, rc] + [m.get(k) for k in ("forward_m", "commanded_m", "t_cross", "mean_speed",
                                                                   "base_h_median", "diag_agree", "lateral_agree",
                                                                   "stance_slip_ms")])
            L.append(f"| {g} | {m.get('forward_m')} / {m.get('commanded_m')} | {m.get('t_cross')} | {m.get('mean_speed')} | "
                     f"{m.get('base_h_median')} | {m.get('diag_agree')} / {m.get('lateral_agree')} | "
                     f"{m.get('stance_slip_ms')} | VERDICT |")
    open(os.path.join(OUT, "index.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
