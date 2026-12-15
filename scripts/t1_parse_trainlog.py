"""Parse rsl_rl console logs of the T1 teacher (one or more files, e.g. across resumes) into a CSV
(iteration, reward, terrain level, ...) and plot the training curves (reward + curriculum level).

  python scripts/t1_parse_trainlog.py teacher_train.log [more.log] --csv out.csv --png out.png
"""
from __future__ import annotations

import argparse
import csv
import re

KEYS = {
    "Mean reward": "reward",
    "Mean episode length": "ep_len",
    "Mean action std": "action_std",
    "Curriculum/terrain_levels": "terrain_level",
    "Metrics/base_velocity/error_vel_xy": "err_vel_xy",
    "Metrics/base_velocity/error_vel_yaw": "err_vel_yaw",
    "Episode_Reward/base_height_l2": "r_base_height",
    "Episode_Termination/base_contact": "term_base_contact",
    "Iteration time": "iter_s",
}


def parse(paths):
    rows = {}
    for p in paths:
        cur = None
        skip = False
        for line in open(p, errors="ignore"):
            if "START t1_train_teacher" in line:
                skip = True  # first iteration of every (re)start: episode buffers empty -> stats invalid
            m = re.search(r"Learning iteration (\d+)/(\d+)", line)
            if m:
                cur = {"iteration": int(m.group(1))}
                if skip:
                    skip = False
                elif cur["iteration"] not in rows:
                    rows[cur["iteration"]] = cur
                continue
            if cur is None:
                continue
            for k, name in KEYS.items():
                if k + ":" in line:
                    v = line.split(k + ":")[1].strip().rstrip("s")
                    try:
                        cur[name] = float(v)
                    except ValueError:
                        pass
    return [rows[k] for k in sorted(rows)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("logs", nargs="+")
    ap.add_argument("--csv", required=True)
    ap.add_argument("--png", default="")
    a = ap.parse_args()
    rows = parse(a.logs)
    cols = ["iteration"] + list(KEYS.values())
    with open(a.csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({c: r.get(c, "") for c in cols})
    print(f"{len(rows)} iterations -> {a.csv}; last: {rows[-1] if rows else None}")
    if a.png and rows:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        it = [r["iteration"] for r in rows]
        fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
        ax[0].plot(it, [r.get("reward", float("nan")) for r in rows], color="#2a6fdb", lw=1)
        ax[0].set_title("mean episode reward")
        ax[1].plot(it, [r.get("terrain_level", float("nan")) for r in rows], color="#d9822b", lw=1)
        ax[1].set_title("mean terrain-curriculum level (0-9)")
        ax[2].plot(it, [r.get("err_vel_xy", float("nan")) for r in rows], color="#3a9e5f", lw=1)
        ax[2].set_title("velocity tracking error xy (m/s)")
        for x in ax:
            x.set_xlabel("PPO iteration")
            x.grid(alpha=0.3)
        fig.suptitle("T1 teacher: Isaac Lab rough-terrain Go2 PPO (4096 envs)")
        fig.tight_layout()
        fig.savefig(a.png, dpi=130)


if __name__ == "__main__":
    main()
