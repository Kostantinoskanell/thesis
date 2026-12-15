"""T1-S gate clips (generic version of t1_paused_render.py): per arm x cell, the first recorded episode and the
lowest-progress recorded episode (rule fixed in advance, as in every T1 gate), GIF + strip + gait diagram, and an
index with success / falls / forward-vs-commanded. Verdicts are written by hand into index_<tag>.md afterwards.

  python scripts/t1s_clips.py --tag pilotBC --arms dsnn_nc,popsan_h256 --out archive/T1_terrain_walker/t1s/gates
"""
import argparse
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
A = os.path.join(ROOT, "assets", "t1_terrain", "t1s_gate")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--arms", required=True)
    ap.add_argument("--cells", default="flat,rough_04,slope_up_20,stairs_up_10,stairs_up_15")
    ap.add_argument("--out", default=os.path.join(ROOT, "archive", "T1_terrain_walker", "t1s", "gates"))
    ap.add_argument("--title", default="")
    ap.add_argument("--dir", default=A, help="assets dir with the csv, tiles and traj/ (default t1s_gate)")
    ap.add_argument("--csv", default="screen.csv")
    ap.add_argument("--protocol", default="Isaac quick screen: 16 episodes per cell, terrain seed 1234, spawn seed 100, num-rows 1 (T1 gate protocol).")
    ap.add_argument("--tiles", default="", help="tiles npz (default <dir>/tiles_<tag>.npz)")
    a = ap.parse_args()
    ARMS, CELLS, OUT, TAG = a.arms.split(","), a.cells.split(","), a.out, a.tag
    os.makedirs(OUT, exist_ok=True)
    rows = [r for r in csv.DictReader(open(os.path.join(a.dir, a.csv))) if r["tag"] == TAG]
    agg = defaultdict(list)
    for r in rows:
        agg[(r["arm"], r["cell"])].append(r)
    tiles = a.tiles or os.path.join(a.dir, f"tiles_{TAG}.npz")
    jobs = []
    for arm in ARMS:
        traj = os.path.join(a.dir, "traj", f"{TAG}_{arm}.npz")
        for c in CELLS:
            for pick in ("first", "minprog"):
                base = os.path.join(OUT, f"{TAG}_{arm}_{c}_{pick}")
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
    L = [f"# T1-S gate `{TAG}` {a.title}", "",
         a.protocol,
         "Clips: rule fixed in advance, i.e. the first recorded episode and the lowest-progress recorded episode per",
         "cell. Rendered by MuJoCo kinematic replay.", "",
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
    with open(os.path.join(OUT, f"gif_index_{TAG}.csv"), "w", newline="") as f:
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
    open(os.path.join(OUT, f"index_{TAG}.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
