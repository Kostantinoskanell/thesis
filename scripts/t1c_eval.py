"""T1C walker checks, Isaac Lab evaluation (T1-Go2-Eval-v0 terrain grid). Two modes:

* --cmds name:vx:vy:wz,...  (C1 command tracking): heading command OFF, every env gets a fixed body-frame command
  (vx, vy, yaw rate) written straight into the velocity-command term after reset (no resampling: resampling time
  1e9 s, no standing envs). Envs: terrain cell (column) x command x episode. Scoring window per episode: from the
  spawn until the base is >= --window-dist (3.25 m) from its spawn point in the plane, or 20 s; a robot that leaves
  the window is no longer on its own tile. Tracking errors are averaged over window steps with t >= 2 s (settle).
* --cmds t1 (C3, the T1 protocol): the eval cfg unchanged (forward 0.6 m/s, heading 0 tracked by the stock heading
  controller), success = no fall and >= 3.25 m forward (+x) within 20 s, exactly as scripts/t1_eval.py.

Fall (both modes) = termination (base contact) or tilt (projected gravity z > -0.5) inside the window, as t1_eval.
Arms: name=kind:path, kind = teacher | <student arm kind> (float student) | int8 (true integer forward pass of the
student checkpoint, nmc.fpga.dsnn_int) . --shadow PATH: also run this float student on the SAME observations of every
non-teacher arm and log the mean |action difference| (no effect on control).
Per-episode rows -> --out-csv (resumable on (tag, arm) keys). --record R: trajectories of the first R episodes of
every (cell, command) (MuJoCo kinematic replay). --export-terrain: row-0 tile height maps (+ copies keyed
<cell>__<cmd> for the recorded clips).

  t1_wsl.sh t1c_eval.py --arms S_star=p_dsnn+scan64+nc:/mnt/c/.../S_star.pt --tag c1_7101 --cells flat,rough_04 \
     --cmds fwd03:0.3:0:0,yawp05:0:0:0.5 --episodes 32 --terrain-seed 7101 --spawn-seed 7201 --out-csv .../c1.csv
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
ap.add_argument("--arms", required=True)
ap.add_argument("--tag", required=True)
ap.add_argument("--cells", required=True)
ap.add_argument("--cmds", required=True, help="'t1' or name:vx:vy:wz,...")
ap.add_argument("--episodes", type=int, default=32)
ap.add_argument("--num-rows", type=int, default=4)
ap.add_argument("--terrain-seed", type=int, required=True)
ap.add_argument("--spawn-seed", type=int, required=True)
ap.add_argument("--steps", type=int, default=1000)
ap.add_argument("--window-dist", type=float, default=3.25)
ap.add_argument("--out-csv", required=True)
ap.add_argument("--rates-json", default="")
ap.add_argument("--record", type=int, default=0)
ap.add_argument("--rec-dir", default="")
ap.add_argument("--export-terrain", default="")
ap.add_argument("--shadow", default="", help="float student checkpoint run in shadow on the same observations")
AppLauncher.add_app_launcher_args(ap)
args = ap.parse_args()
args.headless = True
app = AppLauncher(args).app

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

import nmc.locomotion.terrain_register  # noqa: E402,F401
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402
from nmc.fpga.dsnn_int import DSNNInt  # noqa: E402
from nmc.locomotion.terrain_isaac_cfg import eval_cells, eval_terrain_generator  # noqa: E402
from nmc.locomotion.terrain_students import load_student  # noqa: E402
from t1_isaac_common import PolicyRunner, export_heightmap  # noqa: E402

DEV = "cuda:0"
CROSS = 3.25
SETTLE = 100
FIELDS = ["tag", "arm", "kind", "cell", "cmd", "cmd_vx", "cmd_vy", "cmd_wz", "env", "row", "terrain_seed", "spawn_seed",
          "success", "fall", "t_fall", "fall_any20", "win_steps", "alive_steps", "left_window", "max_prog", "n_meas",
          "err_vx", "err_vy", "err_wz", "err_vxy", "vx", "vy", "wz", "height", "act_dev"]


class IntRunner:
    def __init__(self, path):
        self.m = DSNNInt(load_student(path, DEV), device=DEV)
        self.student = None

    def act(self, obs, record=False):
        return self.m.act(obs)

    def reset(self, mask):
        pass

    def spike_rates(self):
        return self.m.spike_rates()


def main():
    cells = [c for c in eval_cells() if c[0] in set(args.cells.split(","))]
    t1mode = args.cmds == "t1"
    cmds = [("fwd06_t1", 0.6, 0.0, 0.0)] if t1mode else \
        [(s.split(":")[0], *map(float, s.split(":")[1:])) for s in args.cmds.split(",")]
    K, C, E = len(cells), len(cmds), args.episodes
    PER = C * E
    N = K * PER
    arms = []
    for spec in args.arms.split(","):
        name, rest = spec.split("=", 1)
        kind, path = rest.split(":", 1)
        arms.append((name, kind, path))
    done = set()
    if os.path.exists(args.out_csv):
        with open(args.out_csv) as f:
            for r in csv.DictReader(f):
                done.add((r["tag"], r["arm"]))
    todo = [a for a in arms if (args.tag, a[0]) not in done]
    if not todo and not args.export_terrain:
        print("[t1c_eval] nothing to do", flush=True)
        return

    env_cfg = parse_env_cfg("T1-Go2-Eval-v0", device=DEV, num_envs=N)
    env_cfg.scene.terrain.terrain_generator = eval_terrain_generator(args.num_rows, cells)
    env_cfg.scene.terrain.terrain_generator.seed = args.terrain_seed
    env_cfg.seed = args.spawn_seed
    if not t1mode:
        bv = env_cfg.commands.base_velocity
        bv.heading_command = False
        bv.rel_heading_envs = 0.0
        bv.rel_standing_envs = 0.0
        bv.ranges.heading = None
        bv.ranges.lin_vel_x = (0.0, 0.0)
        bv.ranges.lin_vel_y = (0.0, 0.0)
        bv.ranges.ang_vel_z = (0.0, 0.0)
    env = gym.make("T1-Go2-Eval-v0", cfg=env_cfg).unwrapped
    terr = env.scene.terrain
    gidx = torch.arange(N, device=DEV)
    types, local = gidx // PER, gidx % PER
    cmd_i, ep_i = local // E, local % E
    assert torch.equal(terr.terrain_types, types), "unexpected env->column mapping"
    terr.terrain_levels[:] = ep_i % args.num_rows
    terr.env_origins[:] = terr.terrain_origins[terr.terrain_levels, terr.terrain_types]
    robot = env.scene["robot"]
    scanner = env.scene.sensors["height_scanner"]
    cmd_term = env.command_manager.get_term("base_velocity")
    cmd_tab = torch.tensor([[c[1], c[2], c[3]] for c in cmds], device=DEV)
    CMD = cmd_tab[cmd_i]
    joint_names = list(robot.joint_names)
    print(f"[t1c_eval] {K} cells x {C} cmds x {E} = {N} envs; t1mode={t1mode}", flush=True)

    rec_eps = [j for j in range(E) if j % args.num_rows == 0][: args.record]
    rec_idx = torch.tensor([k * PER + c * E + j for k in range(K) for c in range(C) for j in rec_eps], device=DEV,
                           dtype=torch.long)
    rec_names = [f"{cells[k][0]}__{cmds[c][0]}" for k in range(K) for c in range(C) for _ in rec_eps]

    if args.export_terrain:
        out = {}
        for k, (cname, *_r) in enumerate(cells):
            cc = terr.terrain_origins[0, k].cpu().numpy()
            h, x0, y0, res = export_heightmap(cc[:2])
            meta = np.array([x0, y0, res, cc[0], cc[1], cc[2]], dtype=np.float64)
            keys = [cname] + ([f"{cname}__{c[0]}" for c in cmds] if args.record else [])
            for key in keys:
                out[f"h_{key}"] = h.astype(np.float16)
                out[f"meta_{key}"] = meta
        os.makedirs(os.path.dirname(args.export_terrain), exist_ok=True)
        np.savez_compressed(args.export_terrain, **out)
        print(f"[t1c_eval] exported tiles -> {args.export_terrain}", flush=True)

    shadow = load_student(args.shadow, DEV) if args.shadow else None
    new_file = not os.path.exists(args.out_csv)
    os.makedirs(os.path.dirname(args.out_csv), exist_ok=True)
    fcsv = open(args.out_csv, "a", newline="")
    wr = csv.DictWriter(fcsv, fieldnames=FIELDS)
    if new_file:
        wr.writeheader()
    rates_all = json.load(open(args.rates_json)) if args.rates_json and os.path.exists(args.rates_json) else {}

    for name, kind, path in todo:
        t0 = time.time()
        pol = IntRunner(path) if kind == "int8" else PolicyRunner(kind, path, N, DEV)
        obs, _ = env.reset(seed=args.spawn_seed)
        if not t1mode:
            cmd_term.vel_command_b[:] = CMD
            obs = env.observation_manager.compute()
        obs = obs["policy"]
        if not t1mode:
            assert torch.allclose(obs[:, 9:12], CMD, atol=1e-5), "command not in the observation"
        origin = env.scene.env_origins.clone()
        spawn = robot.data.root_pos_w[:, :2].clone()
        z = lambda: torch.zeros(N, device=DEV)  # noqa: E731
        alive = torch.ones(N, dtype=torch.bool, device=DEV)     # inside the scoring window, not fallen
        crossed = torch.zeros(N, dtype=torch.bool, device=DEV)
        left = torch.zeros(N, dtype=torch.bool, device=DEV)
        fall = torch.zeros(N, dtype=torch.bool, device=DEV)
        fall_any = torch.zeros(N, dtype=torch.bool, device=DEV)
        ep_on = torch.ones(N, dtype=torch.bool, device=DEV)
        t_fall, win_steps = torch.full((N,), -1.0, device=DEV), z()
        max_prog = z()
        s_ex, s_ey, s_ew, s_exy, s_vx, s_vy, s_wz, s_h, s_dev, n_m, n_dev, alive_steps = (z() for _ in range(12))
        rec = {"pos": [], "quat": [], "q": [], "alive": [], "ep_on": []} if len(rec_idx) else None
        t_end_rec = torch.full((N,), -1.0, device=DEV)
        for t in range(args.steps):
            act = pol.act(obs, record=True)
            if shadow is not None and kind != "teacher":
                with torch.no_grad():
                    a_sh = shadow.step(shadow.normalize(obs), None)[0]
                dev = (act - a_sh).abs().mean(1)
                live = alive.float()
                s_dev += dev * live
                n_dev += live
            obs_d, _, term, trunc, _ = env.step(act)
            obs = obs_d["policy"]
            done_ = term | trunc
            pol.reset(done_)
            d = robot.data
            tilt = d.projected_gravity_b[:, 2] > -0.5
            fall_any |= ep_on & (term | tilt)
            newfall = alive & (term | tilt)
            fall |= newfall
            t_fall = torch.where(newfall, torch.full_like(t_fall, (t + 1) * env.step_dt), t_fall)
            ok = alive & ~done_ & ~newfall
            prog = d.root_pos_w[:, 0] - origin[:, 0]
            max_prog = torch.where(ok, torch.maximum(max_prog, prog), max_prog)
            disp = (d.root_pos_w[:, :2] - spawn).norm(dim=1)
            if t1mode:
                just = ok & (prog >= CROSS)
                crossed |= just
                ends = just
            else:
                just = ok & (disp >= args.window_dist)
                left |= just
                crossed |= ok & (prog >= CROSS)
                ends = just
            t_end_rec = torch.where(ends & (t_end_rec < 0), torch.full_like(t_end_rec, (t + 1) * env.step_dt), t_end_rec)
            meas = ok & ~ends & (t >= SETTLE)
            vb, wb = d.root_lin_vel_b, d.root_ang_vel_b
            ex, ey, ew = (vb[:, 0] - CMD[:, 0]).abs(), (vb[:, 1] - CMD[:, 1]).abs(), (wb[:, 2] - CMD[:, 2]).abs()
            exy = (vb[:, :2] - CMD[:, :2]).norm(dim=1)
            hz = scanner.data.ray_hits_w[..., 2]
            hf = torch.isfinite(hz)
            hgt = d.root_pos_w[:, 2] - torch.where(hf, hz, torch.zeros_like(hz)).sum(1) / hf.sum(1).clamp(min=1)
            mf = meas.float()
            s_ex += ex * mf; s_ey += ey * mf; s_ew += ew * mf; s_exy += exy * mf
            s_vx += vb[:, 0] * mf; s_vy += vb[:, 1] * mf; s_wz += wb[:, 2] * mf; s_h += hgt * mf; n_m += mf
            win_steps += (alive & ~newfall).float() + newfall.float()
            alive_steps += (alive & ~newfall).float()
            alive &= ~(done_ | newfall | ends)
            ep_on &= ~done_
            if rec is not None:
                rec["pos"].append(d.root_pos_w[rec_idx].cpu().numpy())
                rec["quat"].append(d.root_quat_w[rec_idx].cpu().numpy())
                rec["q"].append(d.joint_pos[rec_idx].cpu().numpy())
                rec["alive"].append((~fall[rec_idx]).cpu().numpy())
                rec["ep_on"].append(ep_on[rec_idx].cpu().numpy())
        n = n_m.clamp(min=1)
        succ = crossed & ~fall
        A = {k: v.cpu().numpy() for k, v in dict(
            succ=succ, fall=fall, t_fall=t_fall, fall_any=fall_any, win=win_steps, alive=alive_steps, left=left,
            max_prog=max_prog, nm=n_m, ex=s_ex / n, ey=s_ey / n, ew=s_ew / n, exy=s_exy / n, vx=s_vx / n, vy=s_vy / n,
            wz=s_wz / n, h=s_h / n, dev=s_dev / n_dev.clamp(min=1), ndev=n_dev).items()}
        lev = terr.terrain_levels.cpu().numpy()
        for i in range(N):
            k, c, j = i // PER, (i % PER) // E, i % E
            ok_m = A["nm"][i] > 0
            f = lambda key, nd=4: round(float(A[key][i]), nd) if ok_m else ""  # noqa: E731
            wr.writerow(dict(tag=args.tag, arm=name, kind=kind, cell=cells[k][0], cmd=cmds[c][0], cmd_vx=cmds[c][1],
                             cmd_vy=cmds[c][2], cmd_wz=cmds[c][3], env=j, row=int(lev[i]),
                             terrain_seed=args.terrain_seed, spawn_seed=args.spawn_seed, success=int(A["succ"][i]),
                             fall=int(A["fall"][i]), t_fall=round(float(A["t_fall"][i]), 2),
                             fall_any20=int(A["fall_any"][i]), win_steps=int(A["win"][i]),
                             alive_steps=int(A["alive"][i]), left_window=int(A["left"][i]),
                             max_prog=round(float(A["max_prog"][i]), 3), n_meas=int(A["nm"][i]),
                             err_vx=f("ex"), err_vy=f("ey"), err_wz=f("ew"), err_vxy=f("exy"), vx=f("vx"), vy=f("vy"),
                             wz=f("wz"), height=f("h"),
                             act_dev=round(float(A["dev"][i]), 5) if A["ndev"][i] > 0 else ""))
        fcsv.flush()
        sr = pol.spike_rates()
        entry = dict(kind=kind, path=path, rates=sr)
        if kind == "int8":
            entry["int_range"] = pol.m.range_stats()
        rates_all[f"{args.tag}|{name}"] = entry
        if args.rates_json:
            json.dump(rates_all, open(args.rates_json, "w"), indent=1)
        if rec is not None and args.rec_dir:
            os.makedirs(args.rec_dir, exist_ok=True)
            ri = rec_idx.cpu().numpy()
            np.savez_compressed(os.path.join(args.rec_dir, f"{args.tag}_{name}.npz"),
                                pos=np.stack(rec["pos"], 1), quat=np.stack(rec["quat"], 1), q=np.stack(rec["q"], 1),
                                alive=np.stack(rec["alive"], 1), ep_on=np.stack(rec["ep_on"], 1),
                                cells=np.array(rec_names), envs=np.array([int(x) % E for x in ri]),
                                joint_names=np.array(joint_names), origin=origin[rec_idx].cpu().numpy(),
                                t_cross=t_end_rec[rec_idx].cpu().numpy(), success=(~fall[rec_idx]).cpu().numpy(),
                                fall=fall[rec_idx].cpu().numpy(), cmd=CMD[rec_idx].cpu().numpy(), dt=env.step_dt)
        msg = []
        for k in range(K):
            for c in range(C):
                sl = slice(k * PER + c * E, k * PER + (c + 1) * E)
                msg.append(f"{cells[k][0]}/{cmds[c][0]}: f={A['fall'][sl].mean():.2f} exy={A['exy'][sl].mean():.2f} "
                           f"ew={A['ew'][sl].mean():.2f}" + (f" s={A['succ'][sl].mean():.2f}" if t1mode else ""))
        print(f"[t1c_eval] {name} ({kind}) {time.time()-t0:.0f}s\n  " + "\n  ".join(msg), flush=True)
        if sr:
            print(f"[t1c_eval] {name} spike rates {['%.4f' % r for r in sr]}", flush=True)
    fcsv.close()
    env.close()


if __name__ == "__main__":
    main()
    app.close()
