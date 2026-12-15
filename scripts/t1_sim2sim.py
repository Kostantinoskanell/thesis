"""T1 sim-to-sim: teacher and students closed loop in MuJoCo on the Isaac-exported eval tiles
(src/nmc/locomotion/terrain_mujoco.py; Windows nmc env, CPU, multiprocessing).

Same protocol as the Isaac eval: spawn at the tile centre (+-0.25 m, yaw +-0.2), command forward 0.6 m/s
with heading-0 control, 20 s; success = reaching x >= 3.25 m from the tile centre without a fall (base
contact with the ground or tilt > 60 deg). Optional --record writes the first episode per (arm, cell)
in the same npz format as t1_eval.py, so t1_render.py can draw it.

  python scripts/t1_sim2sim.py --tiles assets/t1_terrain/terrain/final_tiles.npz \
     --arms teacher=teacher:assets/t1_terrain/teacher/model.pt,p_snn_s0=p_snn:.../final.pt \
     --cells flat,rough_04,stairs_up_10 --episodes 20 --seed 5000 --out-csv archive/T1_terrain_walker/results/sim2sim.csv
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
from multiprocessing import Pool

os.environ.setdefault("OMP_NUM_THREADS", "1")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

import numpy as np  # noqa: E402

FIELDS = ["tag", "arm", "kind", "cell", "episode", "seed", "success", "fall", "t_cross", "max_prog", "vel_err",
          "height", "cot", "power", "steps"]
CROSS, SETTLE, CMD_VX = 3.25, 100, 0.6


def run_job(job):
    import torch
    torch.set_num_threads(1)
    from nmc.locomotion.terrain_mujoco import Go2TerrainSim, build_model, load_tiles, ISAAC_JOINTS, M2I
    from nmc.locomotion.terrain_students import load_student, load_teacher
    tag, name, kind, path, cell, eps, seed0, tiles_path, steps_max, record = job
    tile = load_tiles(tiles_path)[cell]
    sim = Go2TerrainSim(build_model(tile["h"], tile["x0"], tile["y0"], tile["res"]))
    if kind == "teacher":
        pol, stu = load_teacher(path), None
    else:
        stu = load_student(path)
    rows, rec = [], None
    cx, cy = tile["center"][0], tile["center"][1]
    for e in range(eps):
        rng = np.random.default_rng(seed0 * 1000 + e)
        x0 = cx + rng.uniform(-0.25, 0.25)
        y0 = cy + rng.uniform(-0.25, 0.25)
        sim.heading_target = 0.0
        sim.reset((x0, y0), rng.uniform(-0.2, 0.2))
        if stu is not None:
            hist = stu.new_hist(1, "cpu")
            state = stu.zero_state(1, "cpu")
        first = True
        fall = crossed = False
        t_cross, max_prog = -1.0, 0.0
        s_err = s_h = s_p = s_v = n = 0.0
        steps = 0
        traj = {"pos": [], "quat": [], "q": []} if (record and e == 0) else None
        for t in range(steps_max):
            o = torch.from_numpy(sim.obs()).unsqueeze(0)
            with torch.no_grad():
                if stu is None:
                    a = pol(o)[0].numpy()
                else:
                    hist = stu.push_hist(hist, o, torch.tensor([first]))
                    a, state, _, _ = stu.step(stu.normalize(stu.raw_feats(o, hist)), state)
                    a = a[0].numpy()
            first = False
            p = sim.step(a)
            steps += 1
            if traj is not None:
                traj["pos"].append(sim.d.qpos[0:3].copy()); traj["quat"].append(sim.d.qpos[3:7].copy())
                traj["q"].append(sim.d.qpos[sim.qadr][M2I].copy())
            if sim.base_contact() or sim.tilted():
                fall = True
                break
            prog = sim.d.qpos[0] - cx
            max_prog = max(max_prog, prog)
            if prog >= CROSS:
                if not crossed:
                    crossed, t_cross = True, (t + 1) * 0.02
                if traj is None:
                    break
                if t * 0.02 > t_cross + 1.0:
                    break
                continue
            if t >= SETTLE:
                R = sim.rot()
                vb = R.T @ sim.d.qvel[0:3]
                s_err += np.hypot(vb[0] - CMD_VX, vb[1]); s_v += vb[0]; s_p += p
                s_h += sim.d.qpos[2] - float(np.mean(sim._last_hits)); n += 1
        vm = s_v / max(n, 1)
        rows.append(dict(tag=tag, arm=name, kind=kind, cell=cell, episode=e, seed=seed0, success=int(crossed and not fall),
                         fall=int(fall), t_cross=round(t_cross, 3), max_prog=round(max_prog, 3),
                         vel_err=round(s_err / n, 4) if n else "", height=round(s_h / n, 4) if n else "",
                         cot=round((s_p / n) / (sim.mass * 9.81 * vm), 4) if n and vm > 0.05 else "",
                         power=round(s_p / n, 2) if n else "", steps=steps))
        if traj is not None:
            T = len(traj["pos"])
            rec = dict(pos=np.array(traj["pos"])[None], quat=np.array(traj["quat"])[None], q=np.array(traj["q"])[None],
                       ep_on=np.ones((1, T), bool), alive=np.ones((1, T), bool), cells=np.array([cell]), envs=np.array([0]),
                       joint_names=np.array(ISAAC_JOINTS), success=np.array([bool(crossed and not fall)]),
                       fall=np.array([fall]), t_cross=np.array([t_cross]), dt=0.02)
    return rows, (name, cell, rec)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tiles", required=True)
    ap.add_argument("--arms", required=True)
    ap.add_argument("--cells", required=True)
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--seed", type=int, default=5000)
    ap.add_argument("--tag", default="sim2sim")
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--out-csv", required=True)
    ap.add_argument("--record-dir", default="")
    args = ap.parse_args()
    done = set()
    if os.path.exists(args.out_csv):
        for r in csv.DictReader(open(args.out_csv)):
            done.add((r["tag"], r["arm"], r["cell"]))
    jobs = []
    for spec in args.arms.split(","):
        name, rest = spec.split("=", 1)
        kind, path = rest.split(":", 1)
        cells = args.cells.split(",")
        if args.cells == "all":
            cells = sorted(k[2:] for k in np.load(args.tiles).files if k.startswith("h_"))
        for cell in cells:
            if (args.tag, name, cell) in done:
                continue
            jobs.append((args.tag, name, kind, path, cell, args.episodes, args.seed, args.tiles, args.steps,
                         bool(args.record_dir)))
    print(f"[t1_sim2sim] {len(jobs)} (arm, cell) jobs", flush=True)
    new = not os.path.exists(args.out_csv)
    os.makedirs(os.path.dirname(os.path.abspath(args.out_csv)), exist_ok=True)
    with open(args.out_csv, "a", newline="") as f, Pool(args.workers) as pool:
        wr = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            wr.writeheader()
        for rows, (name, cell, rec) in pool.imap_unordered(run_job, jobs):
            wr.writerows(rows)
            f.flush()
            sr = np.mean([r["success"] for r in rows])
            print(f"[t1_sim2sim] {name} {cell}: success {sr:.2f} falls {sum(r['fall'] for r in rows)}/{len(rows)}",
                  flush=True)
            if rec is not None and args.record_dir:
                os.makedirs(args.record_dir, exist_ok=True)
                np.savez_compressed(os.path.join(args.record_dir, f"{args.tag}_{name}_{cell}.npz"), **rec)


if __name__ == "__main__":
    main()
