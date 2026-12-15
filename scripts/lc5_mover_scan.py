"""LC5 follow-up (descriptive, post hoc): find logged SUCCESSFUL S_star nominal episodes where a moving
cylinder came close to the robot, so a clip can show a real mover encounter. Replays each episode
(deterministic, see gifs/replay_check.json) and records, per decision, the robot-to-mover surface
clearance and closing speed. No new evaluation; the logged outcome must match the replay."""
from __future__ import annotations
import glob, json, os, sys
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts")); sys.path.insert(0, os.path.join(ROOT, "src"))
from multiprocessing import Pool  # noqa: E402
D = os.path.join(ROOT, "archive", "LC5_terrain_walker_stack")
R_OBS, R_BOT = 0.4, 0.35   # cylinder radius; rough Go2 half-length footprint


def job(spec):
    import lc5_core as C
    arm, net, seed = spec
    log = []

    def cb(env, k):
        pos, _ = env._robot_pose()
        best = None
        for d in env._active_d:
            p = env.data.mocap_pos[env._mocap[d["name"]]][:2]
            rel = p - pos
            dist = float(np.linalg.norm(rel))
            closing = float(-np.dot(rel, d["vel"]) / max(dist, 1e-9))  # >0: mover heading at robot
            if best is None or dist < best[0]:
                best = (dist, closing, d["name"])
        log.append((k, best[0] - R_OBS - R_BOT, best[1], best[2]))

    row = C.run_episode(arm, net, seed, frame_cb=cb)
    clear = [c for _, c, _, _ in log]
    i = int(np.argmin(clear))
    return dict(arm=arm, net=net, seed=seed, reached=row["reached"], kind=row.get("kind"), t=row["t"],
                min_clear=clear[i], t_min=log[i][0] * 0.04, closing_at_min=log[i][2],
                max_closing_within_1m=max([c for _, cl, c, _ in log if cl < 1.0] or [0.0]))


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 120
    rows = []
    for p in glob.glob(os.path.join(D, "results", "units", "*.jsonl")):
        for l in open(p):
            r = json.loads(l)
            if r["arm"] == "c_sstar" and r["reached"]:
                rows.append((r["arm"], r["net"], r["seed"]))
    rows = sorted(rows, key=lambda x: (x[1], x[2]))[:n]
    with Pool(6) as pool:
        res = pool.map(job, rows)
    out = os.path.join(D, "mover_scan", "scan.json")
    json.dump(res, open(out, "w"), indent=1)
    res.sort(key=lambda r: r["min_clear"])
    print("n", len(res), "reached-in-replay", sum(r["reached"] for r in res))
    for r in res[:15]:
        print({k: (round(v, 2) if isinstance(v, float) else v) for k, v in r.items()})


if __name__ == "__main__":
    main()
