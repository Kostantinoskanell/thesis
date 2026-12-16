"""I9 (yaw wobble of the spiking terrain walker S_star): Isaac Lab evaluation with per-step logging, closed-loop
diagnostic interventions and the Step-3 fix arms. Evaluation only, no training. Same env, scoring window and per-episode
CSV schema as scripts/t1c_eval.py (which is not changed); this script adds:

* drivers with modifiers. Spec: --drivers "name=kind:path[@mod[@mod...]];name2=..." (';' separates drivers).
  kind = teacher | <student arm kind> (float student) | int8 (true integer forward pass, nmc.fpga.dsnn_int) |
  carry (I9 arm (c): S_star with a learned leaky readout carried across control steps, scripts/i9_carry.py) |
  carryint (the same in true integer arithmetic, i9_carry.CarryInt). With int8 / carryint the EMA is integer (Q.12).
  Modifiers (applied in this order):
    scanfreeze            from t = SETTLE on, the height-scan input (obs 48:235) is held at its value at t = SETTLE
                          (removes the 64-LIF scan encoder's step-to-step input variation; flat / rough only)
    cmdgain:<g>           the yaw-rate command seen by the policy (obs 11) is multiplied by g
    pi:<kp>:<ki>:<tau>:<imax>:<wmax>
                          yaw-rate PI outer loop on the command (arm b). Gyro = base angular velocity z in the policy
                          observation (obs 5, the IMU gyro; noise-free in the eval env), first-order low-pass with time
                          constant tau [s]; e = wz_cmd - gyro_f; I = clip(I + e dt, +-imax);
                          wz_in = clip(wz_cmd + kp e + ki I, +-wmax). Only the policy input changes; the env command
                          and the scoring use the true command.
    dither:<K>:<sigma>    the action is the mean over K copies with N(0, sigma^2) noise on the NORMALISED input
                          (diagnostic: a smoothed, "infinite-resolution" version of the same spiking net)
    hyb:<joints>          joints (hipab = 0-3, legs = 4-11, or a list like 0-3) are taken from the teacher MLP on the same
                          observation (diagnostic only; never a deployable arm)
    ema:<beta>            output low-pass a_t = beta a_{t-1} + (1 - beta) pi(o_t) (arm a); reset at episode reset
* --log-dir: per-step logs (npz per driver) for the first --log-eps episodes of every (cell, command): full policy
  observation (235, float32), applied action, policy action before the EMA / hybrid, base pos / quat, joint pos,
  foot contacts, flags. Shadows (teacher / p_mlp_ref / S_star on the same states) are computed offline from these
  observations (scripts/i9_step2.py), because S_star and the MLPs are stateless.
* --record / --export-terrain as t1c_eval (MuJoCo kinematic replay clips with scripts/t1c_clips.py).

  t1_wsl.sh i9_probe.py --drivers "S_star=p_dsnn+scan64+nc:/mnt/c/.../S_star.pt;S_ema=p_dsnn+scan64+nc:/mnt/c/...@ema:0.5" \
     --tag i9s2 --cells flat,rough_04 --cmds fwd06:0.6:0:0,yawp05:0:0:0.5 --episodes 16 --terrain-seed 9101 \
     --spawn-seed 9201 --out-csv .../i9s2.csv --log-dir .../steps --log-eps 8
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
ap.add_argument("--drivers", required=True)
ap.add_argument("--teacher", default="/mnt/c/Users/hapos/Desktop/thesis/assets/t1_terrain/teacher/teacher_final.pt")
ap.add_argument("--tag", required=True)
ap.add_argument("--cells", required=True)
ap.add_argument("--cmds", required=True, help="'t1' or name:vx:vy:wz,...")
ap.add_argument("--episodes", type=int, default=16)
ap.add_argument("--num-rows", type=int, default=4)
ap.add_argument("--terrain-seed", type=int, required=True)
ap.add_argument("--spawn-seed", type=int, required=True)
ap.add_argument("--steps", type=int, default=1000)
ap.add_argument("--window-dist", type=float, default=3.25)
ap.add_argument("--out-csv", required=True)
ap.add_argument("--rates-json", default="")
ap.add_argument("--log-dir", default="")
ap.add_argument("--log-eps", type=int, default=8)
ap.add_argument("--record", type=int, default=0)
ap.add_argument("--rec-dir", default="")
ap.add_argument("--export-terrain", default="")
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
from nmc.locomotion.terrain_students import load_student, load_teacher  # noqa: E402
from t1_isaac_common import PolicyRunner, export_heightmap  # noqa: E402

DEV = "cuda:0"
CROSS = 3.25
SETTLE = 100
FIELDS = ["tag", "arm", "kind", "cell", "cmd", "cmd_vx", "cmd_vy", "cmd_wz", "env", "row", "terrain_seed", "spawn_seed",
          "success", "fall", "t_fall", "fall_any20", "win_steps", "alive_steps", "left_window", "max_prog", "n_meas",
          "err_vx", "err_vy", "err_wz", "err_vxy", "vx", "vy", "wz", "height", "act_dev"]
JOINT_SETS = {"hipab": list(range(0, 4)), "legs": list(range(4, 12)), "thigh": list(range(4, 8)),
              "calf": list(range(8, 12))}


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


class DitherRunner:
    """mean action of K noisy copies of a stateless student (normalised-input Gaussian dither)."""

    def __init__(self, path, K, sigma):
        self.s = load_student(path, DEV)
        self.K, self.sigma = K, sigma
        self.g = torch.Generator(device=DEV).manual_seed(12345)

    @torch.no_grad()
    def act(self, obs, record=False):
        x = self.s.normalize(self.s.raw_feats(obs, None))
        B = x.shape[0]
        xr = x.unsqueeze(0).expand(self.K, B, -1).reshape(self.K * B, -1)
        xr = xr + self.sigma * torch.randn(xr.shape, device=DEV, generator=self.g)
        a = self.s.step(xr, None)[0].reshape(self.K, B, -1).mean(0)
        return a

    def reset(self, mask):
        pass

    def spike_rates(self):
        return None


class Driver:
    def __init__(self, spec, N, step_dt):
        name, rest = spec.split("=", 1)
        parts = rest.split("@")
        kind, path = parts[0].split(":", 1)
        self.name, self.kind, self.path = name, kind, path
        self.mods = [m.split(":") for m in parts[1:]]
        self.N, self.dt = N, step_dt
        mk = {m[0]: m[1:] for m in self.mods}
        if "dither" in mk:
            self.base = DitherRunner(path, int(mk["dither"][0]), float(mk["dither"][1]))
        elif kind == "int8":
            self.base = IntRunner(path)
        elif kind == "carry":
            from i9_carry import CarryRunner
            self.base = CarryRunner(path, N, DEV)
        elif kind == "carryint":
            from i9_carry import CarryInt
            self.base = CarryInt(path, N, DEV)
        else:
            self.base = PolicyRunner(kind, path, N, DEV)
        self.teacher = load_teacher(args.teacher, DEV) if "hyb" in mk else None
        if "hyb" in mk:
            j = mk["hyb"][0]
            self.hyb = JOINT_SETS[j] if j in JOINT_SETS else list(range(int(j.split("-")[0]), int(j.split("-")[1]) + 1))
        self.cmdgain = float(mk["cmdgain"][0]) if "cmdgain" in mk else None
        self.scanfreeze = "scanfreeze" in mk
        self.ema = float(mk["ema"][0]) if "ema" in mk else None
        self.pi = [float(x) for x in mk["pi"]] if "pi" in mk else None
        self.reset_all()

    def reset_all(self):
        z = lambda: torch.zeros(self.N, device=DEV)  # noqa: E731
        self.a_prev = torch.zeros(self.N, 12, device=DEV)
        self.fresh = torch.ones(self.N, dtype=torch.bool, device=DEV)
        self.gyro_f, self.integ = z(), z()
        self.scan_hold = None
        self.base.reset(None)
        self.last_raw = None

    def reset(self, mask):
        self.base.reset(mask)
        self.fresh |= mask
        self.integ = torch.where(mask, torch.zeros_like(self.integ), self.integ)

    @torch.no_grad()
    def act(self, obs, t):
        o = obs.clone()
        if self.scanfreeze:
            if t == SETTLE:
                self.scan_hold = obs[:, 48:].clone()
            if self.scan_hold is not None:
                o[:, 48:] = self.scan_hold
        if self.cmdgain is not None:
            o[:, 11] = o[:, 11] * self.cmdgain
        if self.pi is not None:
            kp, ki, tau, imax, wmax = self.pi
            g = obs[:, 5]
            a_f = self.dt / (tau + self.dt) if tau > 0 else 1.0
            self.gyro_f = torch.where(self.fresh, g, self.gyro_f + a_f * (g - self.gyro_f))
            e = obs[:, 11] - self.gyro_f
            self.integ = (self.integ + e * self.dt).clamp(-imax, imax)
            o[:, 11] = (obs[:, 11] + kp * e + ki * self.integ).clamp(-wmax, wmax)
        a = self.base.act(o, record=True)
        if self.teacher is not None:
            at = self.teacher(o)
            a = a.clone()
            a[:, self.hyb] = at[:, self.hyb]
        self.last_raw = a
        if self.ema is not None:
            f = self.fresh.unsqueeze(1)
            if self.kind in ("int8", "carryint"):
                # integer EMA on the Q.12 action: A = rsr(BQ A_prev + (2^15 - BQ) A, 15), BQ = round(beta 2^15)
                bq = round(self.ema * 2 ** 15)
                ap_, an_ = torch.round(self.a_prev * 4096).long(), torch.round(a * 4096).long()
                e = (bq * ap_ + (2 ** 15 - bq) * an_ + (1 << 14)) >> 15
                a = torch.where(f, a, e.double().div(4096).float())
            else:
                a = torch.where(f, a, self.ema * self.a_prev + (1.0 - self.ema) * a)
        self.a_prev = a
        self.fresh = torch.zeros_like(self.fresh)
        return a

    def spike_rates(self):
        return self.base.spike_rates() if hasattr(self.base, "spike_rates") else None


def main():
    cells = [c for c in eval_cells() if c[0] in set(args.cells.split(","))]
    t1mode = args.cmds == "t1"
    cmds = [("fwd06_t1", 0.6, 0.0, 0.0)] if t1mode else \
        [(s.split(":")[0], *map(float, s.split(":")[1:])) for s in args.cmds.split(",")]
    K, C, E = len(cells), len(cmds), args.episodes
    PER = C * E
    N = K * PER
    specs = [s for s in args.drivers.split(";") if s.strip()]
    done = set()
    if os.path.exists(args.out_csv):
        with open(args.out_csv) as f:
            for r in csv.DictReader(f):
                done.add((r["tag"], r["arm"]))
    todo = [s for s in specs if (args.tag, s.split("=", 1)[0]) not in done]
    if not todo and not args.export_terrain:
        print("[i9_probe] nothing to do", flush=True)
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
    csens = env.scene.sensors["contact_forces"]
    foot_ids = csens.find_bodies(".*_foot")[0]
    cmd_term = env.command_manager.get_term("base_velocity")
    cmd_tab = torch.tensor([[c[1], c[2], c[3]] for c in cmds], device=DEV)
    CMD = cmd_tab[cmd_i]
    joint_names = list(robot.joint_names)
    print(f"[i9_probe] {K} cells x {C} cmds x {E} = {N} envs; t1mode={t1mode}; feet {foot_ids}", flush=True)

    rec_eps = [j for j in range(E) if j % args.num_rows == 0][: args.record]
    rec_idx = torch.tensor([k * PER + c * E + j for k in range(K) for c in range(C) for j in rec_eps], device=DEV,
                           dtype=torch.long)
    rec_names = [f"{cells[k][0]}__{cmds[c][0]}" for k in range(K) for c in range(C) for _ in rec_eps]
    log_idx = torch.tensor([k * PER + c * E + j for k in range(K) for c in range(C) for j in range(min(E, args.log_eps))],
                           device=DEV, dtype=torch.long) if args.log_dir else None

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
        print(f"[i9_probe] exported tiles -> {args.export_terrain}", flush=True)

    new_file = not os.path.exists(args.out_csv)
    os.makedirs(os.path.dirname(args.out_csv), exist_ok=True)
    fcsv = open(args.out_csv, "a", newline="")
    wr = csv.DictWriter(fcsv, fieldnames=FIELDS)
    if new_file:
        wr.writeheader()
    rates_all = json.load(open(args.rates_json)) if args.rates_json and os.path.exists(args.rates_json) else {}

    for spec in todo:
        t0 = time.time()
        drv = Driver(spec, N, env.step_dt)
        name, kind = drv.name, drv.kind
        obs, _ = env.reset(seed=args.spawn_seed)
        if not t1mode:
            cmd_term.vel_command_b[:] = CMD
            obs = env.observation_manager.compute()
        obs = obs["policy"]
        if not t1mode:
            assert torch.allclose(obs[:, 9:12], CMD, atol=1e-5), "command not in the observation"
        drv.reset_all()
        origin = env.scene.env_origins.clone()
        spawn = robot.data.root_pos_w[:, :2].clone()
        z = lambda: torch.zeros(N, device=DEV)  # noqa: E731
        alive = torch.ones(N, dtype=torch.bool, device=DEV)
        crossed = torch.zeros(N, dtype=torch.bool, device=DEV)
        left = torch.zeros(N, dtype=torch.bool, device=DEV)
        fall = torch.zeros(N, dtype=torch.bool, device=DEV)
        fall_any = torch.zeros(N, dtype=torch.bool, device=DEV)
        ep_on = torch.ones(N, dtype=torch.bool, device=DEV)
        t_fall, win_steps = torch.full((N,), -1.0, device=DEV), z()
        max_prog = z()
        s_ex, s_ey, s_ew, s_exy, s_vx, s_vy, s_wz, s_h, n_m, alive_steps = (z() for _ in range(10))
        rec = {"pos": [], "quat": [], "q": [], "alive": [], "ep_on": []} if len(rec_idx) else None
        lg = {k: [] for k in ("obs", "act", "raw", "pos", "quat", "q", "contact", "alive", "ep_on", "meas", "lin_b",
                              "ang_b")} if log_idx is not None else None
        t_end_rec = torch.full((N,), -1.0, device=DEV)
        for t in range(args.steps):
            act = drv.act(obs, t)
            if lg is not None:
                lg["obs"].append(obs[log_idx].cpu().numpy())
                lg["act"].append(act[log_idx].cpu().numpy())
                lg["raw"].append(drv.last_raw[log_idx].cpu().numpy())
            obs_d, _, term, trunc, _ = env.step(act)
            obs = obs_d["policy"]
            done_ = term | trunc
            drv.reset(done_)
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
            if lg is not None:
                cf = csens.data.net_forces_w[:, foot_ids].norm(dim=-1) > 1.0
                lg["pos"].append(d.root_pos_w[log_idx].cpu().numpy())
                lg["quat"].append(d.root_quat_w[log_idx].cpu().numpy())
                lg["q"].append(d.joint_pos[log_idx].cpu().numpy())
                lg["contact"].append(cf[log_idx].cpu().numpy())
                lg["alive"].append((alive & ~newfall)[log_idx].cpu().numpy())
                lg["ep_on"].append(ep_on[log_idx].cpu().numpy())
                lg["meas"].append(meas[log_idx].cpu().numpy())
                lg["lin_b"].append(vb[log_idx].cpu().numpy())
                lg["ang_b"].append(wb[log_idx].cpu().numpy())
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
            wz=s_wz / n, h=s_h / n).items()}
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
                             wz=f("wz"), height=f("h"), act_dev=""))
        fcsv.flush()
        sr = drv.spike_rates()
        entry = dict(kind=kind, path=drv.path, spec=spec, rates=sr)
        if kind == "int8":
            entry["int_range"] = drv.base.m.range_stats()
        rates_all[f"{args.tag}|{name}"] = entry
        if args.rates_json:
            json.dump(rates_all, open(args.rates_json, "w"), indent=1)
        if lg is not None:
            os.makedirs(args.log_dir, exist_ok=True)
            li = log_idx.cpu().numpy()
            np.savez_compressed(os.path.join(args.log_dir, f"{args.tag}_{name}.npz"),
                                **{k: np.stack(v, 1) for k, v in lg.items()},
                                cell=np.array([cells[i // PER][0] for i in li]),
                                cmd_name=np.array([cmds[(i % PER) // E][0] for i in li]),
                                cmd=CMD[log_idx].cpu().numpy(), env=np.array([i % E for i in li]),
                                fall=fall[log_idx].cpu().numpy(), joint_names=np.array(joint_names), dt=env.step_dt,
                                spec=spec)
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
                msg.append(f"{cells[k][0]}/{cmds[c][0]}: f={A['fall'][sl].mean():.2f} exy={A['exy'][sl].mean():.3f} "
                           f"ew={A['ew'][sl].mean():.3f} wz={A['wz'][sl].mean():+.3f}"
                           + (f" s={A['succ'][sl].mean():.2f}" if t1mode else ""))
        print(f"[i9_probe] {name} ({spec.split('=', 1)[1].split(':', 1)[0]}{''.join('@' + ':'.join(m) for m in drv.mods)})"
              f" {time.time()-t0:.0f}s\n  " + "\n  ".join(msg), flush=True)
        if sr:
            print(f"[i9_probe] {name} spike rates {['%.4f' % r for r in sr]}", flush=True)
        del drv
        torch.cuda.empty_cache()
    fcsv.close()
    env.close()


if __name__ == "__main__":
    main()
    app.close()
