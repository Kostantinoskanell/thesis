"""T1 per-terrain evaluation in Isaac Lab (T1-Go2-Eval-v0): one 20 s episode per env, E envs per
(terrain type, level) cell, every arm on the SAME spawns (env.reset(seed=spawn_seed) per arm).

Per-episode rows are appended to --out-csv (skips (tag, arm, cell) keys already present -> resumable).
Optional: --record R  -> trajectories of the first R row-0 envs per cell (MuJoCo replay GIFs);
          --export-terrain PATH -> row-0 tile height maps of every cell (2 cm grid, ray cast).

  t1_wsl.sh t1_eval.py --arms teacher=teacher:/path/model.pt,p_snn_s0=p_snn:/path/final.pt \
      --tag screen --episodes 16 --terrain-seed 1234 --spawn-seed 100 --out-csv .../screen.csv
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time

sys.path.insert(0, "/mnt/c/Users/hapos/Desktop/thesis/src")
sys.path.insert(0, "/mnt/c/Users/hapos/Desktop/thesis/scripts")

from isaaclab.app import AppLauncher  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--arms", required=True, help="name=kind:path,... (kind teacher|p_snn|p_mlp|b_snn|b_mlp|b_gru)")
ap.add_argument("--tag", required=True)
ap.add_argument("--episodes", type=int, default=16, help="envs (episodes) per cell")
ap.add_argument("--num-rows", type=int, default=4)
ap.add_argument("--cells", default="all")
ap.add_argument("--terrain-seed", type=int, default=1234)
ap.add_argument("--spawn-seed", type=int, default=100)
ap.add_argument("--steps", type=int, default=1000)
ap.add_argument("--out-csv", required=True)
ap.add_argument("--rates-json", default="")
ap.add_argument("--record", type=int, default=0)
ap.add_argument("--rec-dir", default="/mnt/c/Users/hapos/Desktop/thesis/assets/t1_terrain/traj")
ap.add_argument("--export-terrain", default="")
ap.add_argument("--noise", action="store_true", help="keep the training observation noise")
AppLauncher.add_app_launcher_args(ap)
args = ap.parse_args()
args.headless = True
app = AppLauncher(args).app

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

import nmc.locomotion.terrain_register  # noqa: E402,F401
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402
from nmc.locomotion.terrain_isaac_cfg import eval_cells, eval_terrain_generator  # noqa: E402
from t1_isaac_common import PolicyRunner, export_heightmap  # noqa: E402

DEV = "cuda:0"
CROSS = 3.25
SETTLE = 100
CMD_VX = 0.6

FIELDS = ["tag", "arm", "kind", "cell", "family", "level", "env", "row", "terrain_seed", "spawn_seed", "success",
          "fall", "t_cross", "max_prog", "vel_err", "height", "cot", "power", "steps", "spawn_z"]


def main():
    cells = eval_cells()
    if args.cells != "all":
        keep = set(args.cells.split(","))
        cells = [c for c in cells if c[0] in keep]
    K, E = len(cells), args.episodes
    N = K * E
    arms = []
    for spec in args.arms.split(","):
        name, rest = spec.split("=", 1)
        kind, path = rest.split(":", 1)
        arms.append((name, kind, path))

    done_keys = set()
    if os.path.exists(args.out_csv):
        with open(args.out_csv) as f:
            for r in csv.DictReader(f):
                done_keys.add((r["tag"], r["arm"], r["cell"]))
    todo = [a for a in arms if not all((args.tag, a[0], c[0]) in done_keys for c in cells)]
    if not todo and not args.export_terrain:
        print("[t1_eval] nothing to do", flush=True)
        return

    env_cfg = parse_env_cfg("T1-Go2-Eval-v0", device=DEV, num_envs=N)
    env_cfg.scene.terrain.terrain_generator = eval_terrain_generator(args.num_rows, cells)
    env_cfg.scene.terrain.terrain_generator.seed = args.terrain_seed
    env_cfg.seed = args.spawn_seed
    if args.noise:
        env_cfg.observations.policy.enable_corruption = True
    env = gym.make("T1-Go2-Eval-v0", cfg=env_cfg).unwrapped
    terr = env.scene.terrain
    # deterministic tile assignment: env j of a cell -> row j % num_rows (curriculum term is off)
    types = torch.arange(N, device=DEV) // E
    local = torch.arange(N, device=DEV) % E
    assert torch.equal(terr.terrain_types, types), "unexpected env->column mapping"
    terr.terrain_levels[:] = local % args.num_rows
    terr.env_origins[:] = terr.terrain_origins[terr.terrain_levels, terr.terrain_types]
    robot = env.scene["robot"]
    scanner = env.scene.sensors["height_scanner"]
    mass = float(robot.root_physx_view.get_masses()[0].sum())
    joint_names = list(robot.joint_names)
    print(f"[t1_eval] {K} cells x {E} = {N} envs, robot mass {mass:.2f} kg", flush=True)

    if args.export_terrain:
        out = {}
        for k, (cname, fam, lv, _) in enumerate(cells):
            c = terr.terrain_origins[0, k].cpu().numpy()
            h, x0, y0, res = export_heightmap(c[:2])
            out[f"h_{cname}"] = h.astype(np.float16)
            out[f"meta_{cname}"] = np.array([x0, y0, res, c[0], c[1], c[2]], dtype=np.float64)
        os.makedirs(os.path.dirname(args.export_terrain), exist_ok=True)
        np.savez_compressed(args.export_terrain, **out)
        print(f"[t1_eval] exported {len(cells)} tile height maps -> {args.export_terrain}", flush=True)

    rec_local = [j for j in range(E) if j % args.num_rows == 0][: args.record]
    rec_idx = torch.tensor([k * E + j for k in range(K) for j in rec_local], device=DEV, dtype=torch.long)

    new_file = not os.path.exists(args.out_csv)
    os.makedirs(os.path.dirname(args.out_csv), exist_ok=True)
    fcsv = open(args.out_csv, "a", newline="")
    wr = csv.DictWriter(fcsv, fieldnames=FIELDS)
    if new_file:
        wr.writeheader()
    rates_all = {}
    if args.rates_json and os.path.exists(args.rates_json):
        rates_all = json.load(open(args.rates_json))

    for name, kind, path in todo:
        t0 = time.time()
        pol = PolicyRunner(kind, path, N, DEV)
        obs, _ = env.reset(seed=args.spawn_seed)
        obs = obs["policy"]
        origin = env.scene.env_origins.clone()
        spawn_z = robot.data.root_pos_w[:, 2].clone()
        alive = torch.ones(N, dtype=torch.bool, device=DEV)
        crossed = torch.zeros(N, dtype=torch.bool, device=DEV)
        fall = torch.zeros(N, dtype=torch.bool, device=DEV)
        t_cross = torch.full((N,), -1.0, device=DEV)
        max_prog = torch.zeros(N, device=DEV)
        z = lambda: torch.zeros(N, device=DEV)  # noqa: E731
        s_err, s_h, s_pow, s_v, n_m, steps = z(), z(), z(), z(), z(), z()
        rec = {"pos": [], "quat": [], "q": [], "alive": [], "ep_on": []} if len(rec_idx) else None
        ep_on = torch.ones(N, dtype=torch.bool, device=DEV)
        for t in range(args.steps):
            act = pol.act(obs, record=True)
            obs_d, _, term, trunc, _ = env.step(act)
            obs = obs_d["policy"]
            done = term | trunc
            pol.reset(done)
            d = robot.data
            tilt = d.projected_gravity_b[:, 2] > -0.5
            newfall = alive & ~crossed & (term | tilt)
            fall |= newfall
            ok = alive & ~done & ~newfall
            prog = d.root_pos_w[:, 0] - origin[:, 0]
            max_prog = torch.where(ok & ~crossed, torch.maximum(max_prog, prog), max_prog)
            just = ok & ~crossed & (prog >= CROSS)
            t_cross = torch.where(just, torch.full_like(t_cross, (t + 1) * env.step_dt), t_cross)
            crossed |= just
            meas = ok & ~crossed & (t >= SETTLE)
            vb = d.root_lin_vel_b
            err = torch.sqrt((vb[:, 0] - CMD_VX) ** 2 + vb[:, 1] ** 2)
            hz = scanner.data.ray_hits_w[..., 2]
            hf = torch.isfinite(hz)  # rays over a gap miss the mesh (inf): average finite hits only
            hgt = d.root_pos_w[:, 2] - torch.where(hf, hz, torch.zeros_like(hz)).sum(1) / hf.sum(1).clamp(min=1)
            pw = (d.applied_torque * d.joint_vel).clamp(min=0).sum(1)
            mf = meas.float()
            s_err += err * mf; s_h += hgt * mf; s_pow += pw * mf; s_v += vb[:, 0] * mf; n_m += mf
            steps += (alive & ~newfall).float()
            alive &= ~(done | newfall | crossed)  # stop scoring after the first episode ends / crossing
            ep_on &= ~done  # first episode still running (pose not yet reset) -> replayable
            if rec is not None:
                rec["pos"].append(d.root_pos_w[rec_idx].cpu().numpy())
                rec["quat"].append(d.root_quat_w[rec_idx].cpu().numpy())
                rec["q"].append(d.joint_pos[rec_idx].cpu().numpy())
                rec["alive"].append((~fall[rec_idx]).cpu().numpy())
                rec["ep_on"].append(ep_on[rec_idx].cpu().numpy())
        n = n_m.clamp(min=1)
        v_mean = s_v / n
        cot = torch.where(v_mean > 0.05, (s_pow / n) / (mass * 9.81 * v_mean), torch.full_like(v_mean, float("nan")))
        succ = crossed & ~fall
        arr = {k: v.cpu().numpy() for k, v in dict(succ=succ, fall=fall, t_cross=t_cross, max_prog=max_prog,
                                                   err=s_err / n, h=s_h / n, cot=cot, pw=s_pow / n, steps=steps,
                                                   nm=n_m, z0=spawn_z - origin[:, 2]).items()}
        lev = terr.terrain_levels.cpu().numpy()
        for k, (cname, fam, lv, _) in enumerate(cells):
            for j in range(E):
                i = k * E + j
                nm = arr["nm"][i] > 0
                wr.writerow(dict(tag=args.tag, arm=name, kind=kind, cell=cname, family=fam, level=lv, env=j,
                                 row=int(lev[i]), terrain_seed=args.terrain_seed, spawn_seed=args.spawn_seed,
                                 success=int(arr["succ"][i]), fall=int(arr["fall"][i]),
                                 t_cross=round(float(arr["t_cross"][i]), 3), max_prog=round(float(arr["max_prog"][i]), 3),
                                 vel_err=round(float(arr["err"][i]), 4) if nm else "",
                                 height=round(float(arr["h"][i]), 4) if nm else "",
                                 cot=round(float(arr["cot"][i]), 4) if nm and np.isfinite(arr["cot"][i]) else "",
                                 power=round(float(arr["pw"][i]), 2) if nm else "", steps=int(arr["steps"][i]),
                                 spawn_z=round(float(origin[i, 2]), 3)))
        fcsv.flush()
        sr = pol.spike_rates()
        rates_all[f"{args.tag}|{name}"] = dict(kind=kind, path=path, rates=sr,
                                                layer_sizes=pol.student.layer_sizes() if pol.student is not None and pol.student.spiking else None)
        if args.rates_json:
            json.dump(rates_all, open(args.rates_json, "w"), indent=1)
        if rec is not None:
            os.makedirs(args.rec_dir, exist_ok=True)
            rc = [(cells[k][0], j) for k in range(K) for j in rec_local]
            np.savez_compressed(os.path.join(args.rec_dir, f"{args.tag}_{name}.npz"),
                                pos=np.stack(rec["pos"], 1), quat=np.stack(rec["quat"], 1), q=np.stack(rec["q"], 1),
                                alive=np.stack(rec["alive"], 1), ep_on=np.stack(rec["ep_on"], 1), cells=np.array([c for c, _ in rc]),
                                envs=np.array([j for _, j in rc]), joint_names=np.array(joint_names),
                                origin=origin[rec_idx].cpu().numpy(), t_cross=arr["t_cross"][rec_idx.cpu().numpy()], success=arr["succ"][rec_idx.cpu().numpy()],
                                fall=arr["fall"][rec_idx.cpu().numpy()], dt=env.step_dt)
        by = {}
        for k, (cname, *_r) in enumerate(cells):
            by[cname] = float(arr["succ"][k * E:(k + 1) * E].mean())
        print(f"[t1_eval] {name} ({kind}) {time.time()-t0:.0f}s success by cell: "
              + " ".join(f"{c}={v:.2f}" for c, v in by.items()), flush=True)
        if sr:
            print(f"[t1_eval] {name} spike rates {['%.4f' % r for r in sr]}", flush=True)
    fcsv.close()
    env.close()


if __name__ == "__main__":
    main()
    app.close()
