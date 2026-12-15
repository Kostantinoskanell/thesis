"""T1 MuJoCo side: Menagerie Go2 on an Isaac-exported terrain tile (height field), for
(1) kinematic replay of Isaac rollouts (GIFs) and (2) closed-loop sim-to-sim evaluation.

Sim-to-sim model (PLAN §2.3), chosen to match the Isaac Lab Go2 (UNITREE_GO2_CFG):
  * torque motors; PD computed here at the physics rate: tau = 25 (q* - q) - 0.5 qd, clipped by the
    Isaac DC-motor torque-speed box (saturation 23.5 N m, 30 rad/s, effort limit 23.5 N m);
  * Menagerie joint damping 2 and frictionloss 0.2 set to 0 (Isaac joints have neither); armature kept
    (0.01, rotor inertia; Isaac's USD value unknown -> documented difference);
  * 200 Hz physics (dt 0.005), 50 Hz control (decimation 4), action scale 0.25, Isaac default pose;
  * terrain: Isaac tile ray-cast at 2 cm -> MuJoCo hfield (vertical stair risers become 2 cm ramps);
  * 187-point height scan by mj_ray on the terrain geom group only, Isaac grid order (x fastest), yaw-aligned,
    value = base_z - hit_z - 0.5 clipped to [-1, 1].
Isaac joint order (type-major): FL/FR/RL/RR hip, then thighs, then calves. MuJoCo order is leg-major.
"""
from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
GO2_XML = ROOT / "assets" / "mujoco_menagerie" / "unitree_go2" / "go2.xml"

LEGS = ("FL", "FR", "RL", "RR")
ISAAC_JOINTS = [f"{l}_{p}_joint" for p in ("hip", "thigh", "calf") for l in LEGS]
MJ_JOINTS = [f"{l}_{p}_joint" for l in LEGS for p in ("hip", "thigh", "calf")]
I2M = np.array([ISAAC_JOINTS.index(n) for n in MJ_JOINTS])   # mj vector = isaac vector[I2M]
M2I = np.array([MJ_JOINTS.index(n) for n in ISAAC_JOINTS])   # isaac vector = mj vector[M2I]
DEFAULT_Q_ISAAC = np.array([0.1, -0.1, 0.1, -0.1, 0.8, 0.8, 1.0, 1.0, -1.5, -1.5, -1.5, -1.5])
KP, KD, SAT, VLIM, ELIM = 25.0, 0.5, 23.5, 30.0, 23.5
ACTION_SCALE = 0.25
SIM_DT, DECIM = 0.005, 4
# MuJoCo sub-steps per Isaac physics step (torque held, like Isaac's 200 Hz explicit actuator) and a stiff
# foot contact: Menagerie's soft foot (solimp 0.015) sinks ~2 cm into a heightfield at dt 5 ms and catches the
# hfield prism side faces (tilted normals) -> feet trapped. debug-log 2026-12-14_t1-sim2sim-head-contact.md
SUB = 4
FOOT_SOLIMP = [0.95, 0.99, 0.001, 0.5, 2.0]
FOOT_SOLREF = [0.004, 1.0]
SCAN_X = np.arange(-0.8, 0.8 + 1e-9, 0.1)
SCAN_Y = np.arange(-0.5, 0.5 + 1e-9, 0.1)
_gx, _gy = np.meshgrid(SCAN_X, SCAN_Y, indexing="xy")      # == torch.meshgrid(x, y, indexing="xy")
SCAN_PTS = np.stack([_gx.flatten(), _gy.flatten()], -1)     # (187, 2), x fastest
TERRAIN_GROUP = 0


def build_model(height=None, x0=0.0, y0=0.0, res=0.02, physics=True, floor_friction=1.0,
                offwidth=1280, offheight=720) -> mujoco.MjModel:
    """height: (ny, nx) ground heights at (x0 + i res, y0 + j res) in world coordinates, or None (flat)."""
    spec = mujoco.MjSpec.from_file(str(GO2_XML))
    spec.option.timestep = SIM_DT
    if physics:
        for j in spec.joints:
            if j.name and j.name.endswith("_joint"):
                j.damping = np.zeros_like(np.atleast_1d(j.damping), dtype=np.float64)
                j.frictionloss = 0.0 if np.ndim(j.frictionloss) == 0 else np.zeros_like(j.frictionloss)
        for a in spec.actuators:
            a.ctrlrange = [-ELIM, ELIM]
        spec.option.timestep = SIM_DT / SUB
        for gm in spec.geoms:
            if gm.name in ("FL", "FR", "RL", "RR"):
                gm.solimp = FOOT_SOLIMP
                gm.solref = FOOT_SOLREF
    spec.visual.global_.offwidth = offwidth
    spec.visual.global_.offheight = offheight
    tex = spec.add_texture(name="grid", type=mujoco.mjtTexture.mjTEXTURE_2D,
                           builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER, width=512, height=512,
                           rgb1=[0.55, 0.58, 0.62], rgb2=[0.42, 0.45, 0.5], mark=mujoco.mjtMark.mjMARK_EDGE,
                           markrgb=[0.25, 0.25, 0.28])
    mat = spec.add_material(name="grid")
    mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "grid"
    mat.texrepeat = [3.333, 3.333]  # 0.3 m checker squares (texuniform: repeats per metre)
    mat.texuniform = True
    spec.worldbody.add_light(pos=[0, 0, 4], dir=[0, 0, -1], type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL, diffuse=[0.7, 0.7, 0.7])
    if height is None:
        g = spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 0.05], material="grid")
    else:
        ny, nx = height.shape
        hmin, hmax = float(height.min()), float(height.max())
        span = max(hmax - hmin, 1e-3)
        rx, ry = (nx - 1) * res / 2.0, (ny - 1) * res / 2.0
        hf = spec.add_hfield(name="terrain", nrow=ny, ncol=nx, size=[rx, ry, span, 0.2])
        hf.userdata = ((height - hmin) / span).astype(np.float32).flatten().tolist()
        g = spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_HFIELD, hfieldname="terrain", material="grid",
                                    pos=[x0 + rx, y0 + ry, hmin])
    g.name = "terrain"
    g.group = TERRAIN_GROUP
    g.friction = [floor_friction, 0.005, 0.0001]
    m = spec.compile()
    return m


class Go2TerrainSim:
    """Closed-loop Isaac-equivalent Go2 on a MuJoCo terrain tile."""

    def __init__(self, model: mujoco.MjModel):
        self.m = model
        self.d = mujoco.MjData(model)
        jid = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in MJ_JOINTS]
        self.qadr = np.array([model.jnt_qposadr[j] for j in jid])
        self.vadr = np.array([model.jnt_dofadr[j] for j in jid])
        self.base = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base")
        self.sub = max(1, int(round(SIM_DT / model.opt.timestep)))
        self.terrain_geom = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "terrain")
        # Isaac's base_contact termination watches the "base" body only; in the Isaac Go2 USD the head
        # (Head_upper cylinder, Head_lower sphere) are SEPARATE bodies, whereas Menagerie attaches those geoms
        # to "base". Count only the trunk box as base, else the crouched gait's head scrapes = false "falls"
        # (debug-log 2026-12-14_t1-sim2sim-head-contact.md).
        self.base_geoms = {g for g in range(model.ngeom) if model.geom_bodyid[g] == self.base
                           and model.geom_contype[g] and model.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX}
        assert len(self.base_geoms) == 1, self.base_geoms
        self.mass = float(model.body_subtreemass[self.base])
        self.geomgroup = np.zeros(6, dtype=np.uint8)
        self.geomgroup[TERRAIN_GROUP] = 1
        self.last_action = np.zeros(12)
        self.cmd = np.array([0.6, 0.0, 0.0])
        self.heading_target = 0.0

    # ---------- state helpers ----------
    def ground_z(self, x, y):
        pnt = np.array([x, y, 20.0])
        gid = np.array([-1], dtype=np.int32)
        dist = mujoco.mj_ray(self.m, self.d, pnt, np.array([0.0, 0.0, -1.0]), self.geomgroup, 1, -1, gid)
        return 20.0 - dist if dist >= 0 else -10.0

    def reset(self, xy, yaw, z_above=0.4):
        mujoco.mj_resetData(self.m, self.d)
        mujoco.mj_forward(self.m, self.d)
        gz = self.ground_z(xy[0], xy[1])
        self.d.qpos[0:3] = [xy[0], xy[1], gz + z_above]
        self.d.qpos[3:7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        self.d.qpos[self.qadr] = DEFAULT_Q_ISAAC[I2M]
        self.d.qvel[:] = 0
        mujoco.mj_forward(self.m, self.d)
        self.last_action[:] = 0
        return gz

    def rot(self):
        return self.d.xmat[self.base].reshape(3, 3)

    def yaw(self):
        q = self.d.qpos[3:7]
        return np.arctan2(2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] ** 2 + q[3] ** 2))

    def scan_hits(self):
        R = self.rot()
        yaw = np.arctan2(R[1, 0], R[0, 0])
        c, s = np.cos(yaw), np.sin(yaw)
        bx, by = self.d.xpos[self.base][:2]
        pts = np.stack([bx + c * SCAN_PTS[:, 0] - s * SCAN_PTS[:, 1], by + s * SCAN_PTS[:, 0] + c * SCAN_PTS[:, 1]], -1)
        z = np.empty(len(pts))
        gid = np.array([-1], dtype=np.int32)
        for k, (x, y) in enumerate(pts):
            dist = mujoco.mj_ray(self.m, self.d, np.array([x, y, 20.0 + self.d.xpos[self.base][2]]),
                                 np.array([0.0, 0.0, -1.0]), self.geomgroup, 1, -1, gid)
            z[k] = (20.0 + self.d.xpos[self.base][2] - dist) if dist >= 0 else -10.0
        return z

    def obs(self):
        R = self.rot()
        v_b = R.T @ self.d.qvel[0:3]
        w_b = self.d.qvel[3:6].copy()
        g_b = R.T @ np.array([0.0, 0.0, -1.0])
        q = self.d.qpos[self.qadr][M2I]
        qd = self.d.qvel[self.vadr][M2I]
        err = (self.heading_target - self.yaw() + np.pi) % (2 * np.pi) - np.pi
        self.cmd[2] = np.clip(0.5 * err, -1.0, 1.0)
        hits = self.scan_hits()
        scan = np.clip(self.d.xpos[self.base][2] - hits - 0.5, -1.0, 1.0)
        self._last_hits = hits
        return np.concatenate([v_b, w_b, g_b, self.cmd, q - DEFAULT_Q_ISAAC, qd, self.last_action, scan]).astype(np.float32)

    def step(self, action_isaac):
        a = np.asarray(action_isaac, dtype=np.float64)
        self.last_action = a.copy()
        target = DEFAULT_Q_ISAAC + ACTION_SCALE * a
        tgt_mj = target[I2M]
        power = 0.0
        for _ in range(DECIM):
            q = self.d.qpos[self.qadr]
            qd = self.d.qvel[self.vadr]
            tau = KP * (tgt_mj - q) - KD * qd
            v = np.clip(qd, -VLIM, VLIM)
            hi = np.minimum(SAT * (1.0 - v / VLIM), ELIM)
            lo = np.maximum(SAT * (-1.0 - v / VLIM), -ELIM)
            tau = np.clip(tau, lo, hi)
            self.d.ctrl[:] = tau
            mujoco.mj_step(self.m, self.d, nstep=self.sub)
            power += float(np.clip(tau * self.d.qvel[self.vadr], 0, None).sum())
        return power / DECIM

    def base_contact(self):
        for i in range(self.d.ncon):
            c = self.d.contact[i]
            if (c.geom1 in self.base_geoms and c.geom2 == self.terrain_geom) or \
               (c.geom2 in self.base_geoms and c.geom1 == self.terrain_geom):
                return True
        return False

    def tilted(self):
        return (self.rot().T @ np.array([0, 0, -1.0]))[2] > -0.5


def load_tiles(path):
    z = np.load(path)
    out = {}
    for k in z.files:
        if k.startswith("h_"):
            name = k[2:]
            meta = z[f"meta_{name}"]
            out[name] = dict(h=z[k].astype(np.float32), x0=float(meta[0]), y0=float(meta[1]), res=float(meta[2]),
                             center=meta[3:6].astype(np.float64))
    return out
