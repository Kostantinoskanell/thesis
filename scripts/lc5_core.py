"""L-C5: the T1 spiking terrain walker S_star underneath the frozen SNN v2 navigator (full stack, MuJoCo).

Additive. Nothing hash-locked is edited: scripts/lc_core.py (L-C), src/nmc/envs/go2_nav_env.py and the T1 bridge
src/nmc/locomotion/terrain_mujoco.py are used read-only.

How arm (c) is built
--------------------
* World: the SAME Go2NavEnv (D3 arena, 10 m, 8 static + 3 moving cylinders, walls, 32-ray LiDAR, 60 s, p2_shifts
  'none' config). Go2NavEnv constructs its robot with `Go2RLWalker(scene_xml=arena_xml)`; for arm (c) that name is
  swapped (only while the env is constructed) for `SStarBot`, which builds the arena from the same `_arena_xml`
  output on top of the T1 bridge's Menagerie Go2 instead of the Playground Go2.
* Robot physics = T1 bridge (terrain_mujoco.build_model, physics=True), copied verbatim: joint damping and
  frictionloss 0, actuator ctrlrange +-23.5, timestep 0.005 / SUB 4 (MuJoCo dt 1.25 ms), stiff foot contact
  (solimp 0.95 0.99 0.001, solref 0.004 1), floor plane friction (1.0, 0.005, 0.0001), floor priority 0 (so the foot's
  priority-1 friction 0.8 / condim 6 governs foot contact, exactly as validated). Go2NavEnv's constructor raises the
  floor priority to 2 (its terrain-shift plumbing); SStarEnv puts it back to the bridge value for nominal runs.
  `parity_check()` proves bit-identity of a closed-loop S_star rollout against the unchanged bridge.
* Walker: Go2TerrainSim.step (PD 25 / 0.5, Isaac DC-motor torque-speed box, action scale 0.25, decimation 4,
  torque held per 5 ms) and Go2TerrainSim.obs ordering, except that the command is NOT produced by the bridge's
  heading controller: the navigator's (vx, vy, wz) is written straight into the command slot (see README,
  "command interface").
* Height scan: 187 rays on the T1 grid, value base_z - hit_z - 0.5 clipped to [-1, 1]. scan='obst' (primary) casts
  on geom groups 0 (floor) + 4 (cylinders, walls): the walker sees the obstacles as 0.51 m walls. scan='floor'
  (secondary) casts on group 0 only, as the bridge does.
* Timing: navigator 25 Hz (env), walker 50 Hz (2 ticks per decision, zero-order hold, as L-C), physics 200 Hz with
  4 MuJoCo sub-steps (as the bridge); arms (a)/(b) keep the Playground 250 Hz.
* Episode logic = lc_core.run_episode, unchanged: arm (c) is run through its 'b_teacher' path (no walker
  replacement) with p2_shifts.make_env swapped for the SStarEnv factory, then the walker-energy fields are
  replaced by S_star's E1-v2 price from this episode's closed-loop spike rates (scripts/t1s_energy.direct_snn_nj,
  as scripts/t1s_energy_final.py).
* Faults (descriptive arms): 'ice' = floor friction 0.15 with floor priority 2 (the floor alone sets foot-ground
  friction; L9 / mujoco_walker.apply_shift mechanism) from t = 0; 'weakRL' = rear-left hip/thigh/calf kp, kd and
  torque limit x 0.6 from t = 0 (L9 / L-B mechanism; for S_star the PD lives in Python, so KP, KD, SAT and ELIM of
  the three RL joints are scaled).
"""
from __future__ import annotations

import gc
import os
import sys
import time
import xml.etree.ElementTree as ET

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src")); sys.path.insert(0, os.path.join(ROOT, "scripts"))

import mujoco  # noqa: E402
import numpy as np  # noqa: E402

import lc_core  # noqa: E402  (hash-locked in L-C; used read-only)
from nmc.locomotion import terrain_mujoco as TM  # noqa: E402

SSTAR_CKPT = os.path.join(ROOT, "assets", "t1_terrain", "t1s_final", "S_star_g1none_it150.pt")
L9_CKPT = os.path.join(ROOT, "assets", "lrtma", "t2c_sp_s{k}.pt")   # L9 recipe t2c_sp (data/l9_final not on this PC)
SSTAR_KIND = "p_dsnn+scan64+nc"
ICE_MU = 0.15
WEAK_LEG, WEAK_GAIN = "RL", 0.6
OBST_GROUP = 4

# arm id -> (base lc_core arm, walker, scan, condition)
ARMS = {
    "a_kin":       ("a_kin", None, None, "nominal"),
    "b_l9":        ("c_snn", "l9", None, "nominal"),
    "c_sstar":     ("b_teacher", "sstar", "obst", "nominal"),
    "c2_sstar_fl": ("b_teacher", "sstar", "floor", "nominal"),
    "t_teacher":   ("b_teacher", "teacher", None, "nominal"),   # descriptive anchor: Playground MLP teacher (= L-C arm b)
    "b_l9_ice":    ("c_snn", "l9", None, "ice"),
    "c_sstar_ice": ("b_teacher", "sstar", "obst", "ice"),
    "b_l9_weak":   ("c_snn", "l9", None, "weakRL"),
    "c_sstar_weak": ("b_teacher", "sstar", "obst", "weakRL"),
}
ARM_LABEL = {"a_kin": "(a) kinematic unicycle", "b_l9": "(b) L9 spiking t2c_sp", "c_sstar": "(c) T1 S_star (scan sees obstacles)",
             "c2_sstar_fl": "(c2) T1 S_star (floor-only scan)",
             "t_teacher": "(t) MLP teacher walker (anchor)", "b_l9_ice": "(b) L9 t2c_sp, ice 0.15",
             "c_sstar_ice": "(c) S_star, ice 0.15", "b_l9_weak": "(b) L9 t2c_sp, weak RL x0.6",
             "c_sstar_weak": "(c) S_star, weak RL x0.6"}


# ----------------------------------------------------------------------------- model
def _floats(s):
    return [float(v) for v in s.split()]


def build_arena_model(arena_xml: str) -> mujoco.MjModel:
    """T1 bridge robot (terrain_mujoco.build_model(None, physics=True), lines copied verbatim) + the Go2NavEnv
    arena objects parsed from Go2NavEnv's own _arena_xml string (walls, goal marker, mocap cylinders)."""
    spec = mujoco.MjSpec.from_file(str(TM.GO2_XML))
    spec.option.timestep = TM.SIM_DT
    # ---- verbatim from terrain_mujoco.build_model (physics=True) ----
    for j in spec.joints:
        if j.name and j.name.endswith("_joint"):
            j.damping = np.zeros_like(np.atleast_1d(j.damping), dtype=np.float64)
            j.frictionloss = 0.0 if np.ndim(j.frictionloss) == 0 else np.zeros_like(j.frictionloss)
    for a in spec.actuators:
        a.ctrlrange = [-TM.ELIM, TM.ELIM]
    spec.option.timestep = TM.SIM_DT / TM.SUB
    for gm in spec.geoms:
        if gm.name in ("FL", "FR", "RL", "RR"):
            gm.solimp = TM.FOOT_SOLIMP
            gm.solref = TM.FOOT_SOLREF
    spec.visual.global_.offwidth = 1280
    spec.visual.global_.offheight = 720
    tex = spec.add_texture(name="grid", type=mujoco.mjtTexture.mjTEXTURE_2D,
                           builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER, width=512, height=512,
                           rgb1=[0.55, 0.58, 0.62], rgb2=[0.42, 0.45, 0.5], mark=mujoco.mjtMark.mjMARK_EDGE,
                           markrgb=[0.25, 0.25, 0.28])
    mat = spec.add_material(name="grid")
    mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "grid"
    mat.texrepeat = [3.333, 3.333]
    mat.texuniform = True
    spec.worldbody.add_light(pos=[0, 0, 4], dir=[0, 0, -1], type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL, diffuse=[0.7, 0.7, 0.7])
    g = spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 0.05], material="grid")
    g.group = TM.TERRAIN_GROUP
    g.friction = [1.0, 0.005, 0.0001]
    # ---- end verbatim; the plane is named "floor" (Go2NavEnv looks it up by that name) ----
    g.name = "floor"
    # arena objects from Go2NavEnv's XML
    root = ET.fromstring(arena_xml)
    wb = root.find("worldbody")
    gtype = {"box": mujoco.mjtGeom.mjGEOM_BOX, "cylinder": mujoco.mjtGeom.mjGEOM_CYLINDER}

    def add_geom(parent, e):
        sz = _floats(e.get("size"))
        sz = sz + [0.0] * (3 - len(sz))
        kw = dict(type=gtype[e.get("type")], size=sz, rgba=_floats(e.get("rgba", "0.5 0.5 0.5 1")),
                  group=int(e.get("group", "0")), contype=int(e.get("contype", "1")),
                  conaffinity=int(e.get("conaffinity", "1")))
        if e.get("pos"):
            kw["pos"] = _floats(e.get("pos"))
        gg = parent.add_geom(**kw)
        if e.get("name"):
            gg.name = e.get("name")
        return gg

    for e in wb:
        if e.tag == "geom":
            if e.get("name") == "floor":
                continue
            add_geom(spec.worldbody, e)
        elif e.tag == "body":
            b = spec.worldbody.add_body(name=e.get("name"), mocap=e.get("mocap") == "true", pos=_floats(e.get("pos")))
            for ge in e.findall("geom"):
                add_geom(b, ge)
    return spec.compile()


# ----------------------------------------------------------------------------- walker body
class SStarBot(TM.Go2TerrainSim):
    """Go2RLWalker-compatible robot for Go2NavEnv, driven by S_star through the T1 bridge."""

    scan_mode = "obst"     # class-level knobs, set by make_sstar_env before construction
    student_path = SSTAR_CKPT

    def __init__(self, scene_xml: str):
        import torch
        from nmc.locomotion.terrain_students import load_student
        model = build_arena_model(scene_xml)
        super().__init__(model)
        self.model, self.data = self.m, self.d
        self.terrain_geom = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
        if self.scan_mode == "obst":
            self.geomgroup[OBST_GROUP] = 1
        elif self.scan_mode != "floor":
            raise ValueError(self.scan_mode)
        self._imu_site = model.site("imu").id
        self._init_qpos = np.zeros(model.nq)
        self.default_pose = TM.DEFAULT_Q_ISAAC[TM.I2M].copy()
        self.stu = load_student(self.student_path)
        self.torch = torch
        self.cmd = np.zeros(3)
        self.kp = np.full(12, TM.KP); self.kd = np.full(12, TM.KD)
        self.sat = np.full(12, TM.SAT); self.elim = np.full(12, TM.ELIM)
        self.weak = False
        self._renderer = None
        self.reset()

    # --- Go2RLWalker interface ---
    def reset(self):
        TM.Go2TerrainSim.reset(self, (0.0, 0.0), 0.0)
        self.cmd = np.zeros(3)
        self.hist = self.stu.new_hist(1, "cpu")
        self.state = self.stu.zero_state(1, "cpu")
        self.first = True
        self.counts = np.zeros(len(self.stu.layer_sizes()))
        self.n_steps = 0
        self.base_contacts = 0
        return self.base_state()

    def set_command(self, vx, vy=0.0, omega=0.0):
        self.cmd = np.array([vx, vy, omega], dtype=np.float64)

    def obs(self):
        """Go2TerrainSim.obs with the heading controller removed: the command slot carries the navigator's
        (vx, vy, wz) directly (Isaac Lab base_velocity command: body-frame m/s, rad/s, z-up, + = left)."""
        R = self.rot()
        v_b = R.T @ self.d.qvel[0:3]
        w_b = self.d.qvel[3:6].copy()
        g_b = R.T @ np.array([0.0, 0.0, -1.0])
        q = self.d.qpos[self.qadr][TM.M2I]
        qd = self.d.qvel[self.vadr][TM.M2I]
        hits = self.scan_hits()
        scan = np.clip(self.d.xpos[self.base][2] - hits - 0.5, -1.0, 1.0)
        self._last_hits = hits
        return np.concatenate([v_b, w_b, g_b, self.cmd, q - TM.DEFAULT_Q_ISAAC, qd, self.last_action, scan]).astype(np.float32)

    def act(self, o):
        torch = self.torch
        ot = torch.from_numpy(o).unsqueeze(0)
        with torch.no_grad():
            self.hist = self.stu.push_hist(self.hist, ot, torch.tensor([self.first]))
            a, self.state, _, _, cnt = self.stu.step(self.stu.normalize(self.stu.raw_feats(ot, self.hist)), self.state, record=True)
        self.first = False
        self.counts += np.asarray(cnt, float)
        self.n_steps += 1
        return a[0].numpy()

    def step(self):
        a = self.act(self.obs())
        if self.weak:
            self._step_pd(a)
        else:
            TM.Go2TerrainSim.step(self, a)          # validated bridge code path, unchanged
        if TM.Go2TerrainSim.base_contact(self):
            self.base_contacts += 1
        return self.base_state()

    def _step_pd(self, action_isaac):
        """Go2TerrainSim.step with per-joint KP/KD/SAT/ELIM arrays (weak-leg fault). With all-nominal arrays this
        is numerically the same computation as the bridge."""
        a = np.asarray(action_isaac, dtype=np.float64)
        self.last_action = a.copy()
        tgt_mj = (TM.DEFAULT_Q_ISAAC + TM.ACTION_SCALE * a)[TM.I2M]
        for _ in range(TM.DECIM):
            q = self.d.qpos[self.qadr]
            qd = self.d.qvel[self.vadr]
            tau = self.kp * (tgt_mj - q) - self.kd * qd
            v = np.clip(qd, -TM.VLIM, TM.VLIM)
            hi = np.minimum(self.sat * (1.0 - v / TM.VLIM), self.elim)
            lo = np.maximum(self.sat * (-1.0 - v / TM.VLIM), -self.elim)
            self.d.ctrl[:] = np.clip(tau, lo, hi)
            mujoco.mj_step(self.m, self.d, nstep=self.sub)

    def set_weak(self, leg=WEAK_LEG, gain=WEAK_GAIN):
        idx = [i for i, n in enumerate(TM.MJ_JOINTS) if n.startswith(leg + "_")]
        assert len(idx) == 3
        for arr in (self.kp, self.kd, self.sat, self.elim):
            arr[idx] *= gain
        self.weak = True

    def base_state(self):
        q = self.d.qpos
        w, x, y, z = q[3:7]
        yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        vworld = self.d.qvel[:3]
        vx_body = float(vworld[0] * np.cos(yaw) + vworld[1] * np.sin(yaw))
        return dict(pos=q[:3].copy(), yaw=float(yaw), height=float(q[2]), vx=vx_body, yaw_rate=float(self.d.qvel[5]))

    def spike_rates(self):
        sizes = self.stu.layer_sizes()
        T = self.stu.net.T
        return [float(c / (max(self.n_steps, 1) * T * n)) for c, n in zip(self.counts, sizes)]

    def render(self, w=480, h=360, cam_dist=1.8, azimuth=130, elevation=-20, show_collision=False, lookat=None):
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.m, height=h, width=w)
        cam = mujoco.MjvCamera()
        cam.lookat[:] = self.d.qpos[:3] if lookat is None else lookat
        cam.distance, cam.azimuth, cam.elevation = cam_dist, azimuth, elevation
        opt = mujoco.MjvOption()
        opt.geomgroup[4] = 1
        self._renderer.update_scene(self.d, camera=cam, scene_option=opt)
        return self._renderer.render()

    def close(self):
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None


# ----------------------------------------------------------------------------- env factories
def _cfg():
    from p2_shifts import make_env_cfg
    return make_env_cfg("none", 0.0)


def make_sstar_env(scan="obst", condition="nominal"):
    import nmc.envs.go2_nav_env as GNE
    SStarBot.scan_mode = scan
    orig = GNE.Go2RLWalker
    GNE.Go2RLWalker = SStarBot
    try:
        env = GNE.Go2NavEnv(_cfg())
    finally:
        GNE.Go2RLWalker = orig
    fid = env._floor_geom
    if condition == "ice":
        env.model.geom_priority[fid] = 2
        env._floor_friction0 = env._floor_friction0.copy()
        env._floor_friction0[0] = ICE_MU
        env.model.geom_friction[fid] = env._floor_friction0
    else:
        env.model.geom_priority[fid] = 0      # back to the T1 bridge value (Go2NavEnv set 2)
    if condition == "weakRL":
        env.bot.set_weak()
    return env


def make_l9_env(condition="nominal"):
    from nmc.envs.go2_nav_env import Go2NavEnv
    env = Go2NavEnv(_cfg())                       # = p2_shifts.make_env("none", cfg) (ENV_FACTORIES has no 'none')
    if condition == "ice":
        env._floor_friction0 = env._floor_friction0.copy()
        env._floor_friction0[0] = ICE_MU          # floor priority is already 2 in Go2NavEnv
        env.model.geom_friction[env._floor_geom] = env._floor_friction0
    elif condition == "weakRL":
        from nmc.locomotion.mujoco_walker import Shift, apply_shift
        apply_shift(env.model, Shift(weak_leg=WEAK_LEG, weak_gain=WEAK_GAIN))   # kp, kd, torque limit
    return env


# ----------------------------------------------------------------------------- episode
def run_episode(arm: str, net: int, seed: int, keep_traj: bool = False, frame_cb=None) -> dict:
    import p2_shifts
    base, walker, scan, cond = ARMS[arm]
    orig_make, orig_ckpt = p2_shifts.make_env, lc_core.WALKER_CKPT
    holder = {}

    def factory(shift, cfg):
        if walker == "sstar":
            env = make_sstar_env(scan, cond)
        else:
            env = make_l9_env(cond)
        holder["env"] = env
        return env

    p2_shifts.make_env = factory
    lc_core.WALKER_CKPT = L9_CKPT
    try:
        row = lc_core.run_episode(base, net, seed, keep_traj=keep_traj, frame_cb=frame_cb)
    finally:
        p2_shifts.make_env, lc_core.WALKER_CKPT = orig_make, orig_ckpt
    row["arm"] = arm
    row["walker"] = walker or "kin"
    row["condition"] = cond
    row["scan"] = scan or ""
    if walker == "sstar":
        from la_energy import SC_REGS, SC_SRAM
        from t1s_energy import direct_snn_nj
        bot = holder["env"].bot
        rates = bot.spike_rates()
        er, es = direct_snn_nj(SSTAR_KIND, rates, SC_REGS), direct_snn_nj(SSTAR_KIND, rates, SC_SRAM)
        row.update(walk_nj_regs=er["e_nj"], walk_nj_sram=es["e_nj"], walk_rates=rates,
                   walk_synops=er["synops"], base_contacts=int(bot.base_contacts), walker_steps=int(bot.n_steps))
    holder.clear()
    gc.collect()
    return row


# ----------------------------------------------------------------------------- parity check
def parity_check(steps=300, vx=0.6, wz=0.0, seed=0):
    """S_star closed loop on (1) the unchanged bridge Go2TerrainSim(build_model(None)) with the heading controller
    replaced by the fixed command, and (2) SStarBot in the arena (obstacles parked, floor-only scan), same start.
    Returns max abs difference of qpos over the rollout (0.0 = bit-identical physics + obs path)."""
    import torch
    from nmc.locomotion.terrain_students import load_student
    from nmc.envs.go2_nav_env import _arena_xml
    stu = load_student(SSTAR_CKPT)

    class Fixed(TM.Go2TerrainSim):
        def obs(self):
            o = TM.Go2TerrainSim.obs(self)
            o[9:12] = np.array([vx, 0.0, wz], np.float32)
            self.cmd[:] = [vx, 0.0, wz]
            return o

    sim = Fixed(TM.build_model(None))
    sim.reset((0.0, 0.0), 0.0)
    hist, state, first = stu.new_hist(1, "cpu"), stu.zero_state(1, "cpu"), True
    q1 = []
    for _ in range(steps):
        o = torch.from_numpy(sim.obs()).unsqueeze(0)
        with torch.no_grad():
            hist = stu.push_hist(hist, o, torch.tensor([first]))
            a, state, _, _ = stu.step(stu.normalize(stu.raw_feats(o, hist)), state)
        first = False
        sim.step(a[0].numpy())
        q1.append(sim.d.qpos.copy())
    q1 = np.array(q1)
    from p2_shifts import make_env_cfg
    cfg = make_env_cfg("none", 0.0)
    SStarBot.scan_mode = "floor"
    bot = SStarBot(_arena_xml(cfg, 2 * cfg.n_static_obstacles, 2 * cfg.n_dynamic_obstacles))
    bot.reset()
    bot.set_command(vx, 0.0, wz)
    q2 = []
    for _ in range(steps):
        bot.step()
        q2.append(bot.d.qpos[:q1.shape[1]].copy())
    q2 = np.array(q2)
    return float(np.abs(q1 - q2).max()), q1[-1, :3].tolist(), q2[-1, :3].tolist()


if __name__ == "__main__":
    d, a, b = parity_check()
    print("parity max|dq| =", d, a, b)
    for arm in ("c_sstar",):
        t = time.time()
        r = run_episode(arm, 0, 170000)
        print(arm, {k: r[k] for k in ("reached", "collision", "kind", "fell", "t", "decisions", "path_m", "track_xy",
                                      "track_wz", "walk_nj_regs", "nav_nj_sram", "base_contacts")}, round(time.time() - t, 1), "s")
