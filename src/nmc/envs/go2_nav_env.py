"""Go2 obstacle-avoidance navigation env with mid-episode shift -- FULL DYNAMICS.

D3: the dynamic replacement for the kinematic nav_env.py. Same Gymnasium-style
API, same 37-dim observation [lidar(32) in [0,1], goal_dx, goal_dy, heading_err,
v, omega], same 4 discrete actions, same privileged_state() for the A* teacher --
so M2+ controllers and PrivilegedExpert plug in unchanged. Underneath, the robot
is the real MuJoCo Go2 walked by the trained RL policy (Go2RLWalker); discrete
actions map to velocity commands the policy tracks.

MuJoCo cannot add bodies mid-episode, so the distribution shift pre-allocates
the shift set of obstacles as mocap bodies PARKED far outside the arena and
teleports them in at shift_time_s. All obstacles are kinematic mocap cylinders
(matches the planner's disc model; dynamic ones move by mocap_pos updates and
bounce off walls). LiDAR is mj_ray filtered to geom group 4 (obstacles + walls
only), so rays never hit the robot's own legs or the floor.

New dynamics-only failure mode vs the kinematic env: the robot can FALL
(collision with a moving obstacle, aggressive turns). Falls terminate the
episode (info["fell"]) and count as failures.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import mujoco

from nmc.platform.go2_rl_walker import Go2RLWalker, CTRL_DT


@dataclass
class Go2NavConfig:
    arena_size_m: float = 10.0
    n_lidar_beams: int = 32
    lidar_max_range_m: float = 8.0
    n_static_obstacles: int = 8      # base distribution; same count injected at shift
    n_dynamic_obstacles: int = 3
    # Go2's effective speed under the RL policy is ~0.5 m/s (cmd 0.6); cap moving
    # obstacles below that so evasion stays kinematically possible (same reasoning
    # as the kinematic env -- see debug-log 2026-07-17_expert-tuning-collisions).
    dynamic_speed_range: tuple[float, float] = (0.15, 0.4)
    episode_len_s: float = 60.0
    shift_time_s: float = 30.0       # distribution shift injected here
    control_hz: float = 25.0         # env decision rate; 2 walker ticks per step
    goal_radius_m: float = 0.6       # slightly wider than kinematic (0.5): Go2 base
    collision_penalty: float = -1.0  #   center sways ~5cm while trotting
    progress_reward_scale: float = 1.0
    fall_penalty: float = -1.0       # falling is as bad as colliding
    seed: int = 0
    sensor_noise_std: float = 0.0    # additive Gaussian on lidar (robustness sweep)

    # -- distribution-shift type (M4/M4b). The mid-episode shift can be one of:
    #   "obstacles"    : density doubling (weak -- mapping stays valid, just harder)
    #   "sensor"       : a contiguous block of LiDAR beams fails (dead = max range) --
    #                    corrupts the navigator's INPUT so the pretrained mapping is
    #                    wrong (strong test; the proposal's "sensor degradation";
    #                    M4's adopted shift)
    #   "terrain"      : floor friction changes road->ice/sand -- a DYNAMICS shift the
    #                    navigator sees only via its v/omega channels (medium test;
    #                    precedent: Juarez-Lora 2022 changing-friction R-STDP; M4
    #                    tried this and found ice too harsh / sand too mild)
    #   "sensor_bias"  : every LiDAR beam reads `lidar_bias_m` closer than reality --
    #                    a systematic miscalibration/drift fault (distance-independent,
    #                    unlike dropout's angle-dependent failure)
    #   "sensor_range" : LiDAR's effective range shrinks to `sensor_range_m`; real
    #                    obstacles beyond that silently read as "nothing there" --
    #                    a fog/dust-style range degradation (near-field still correct)
    #   "goal_drift"   : the robot's own heading estimate is biased by `goal_drift_rad`
    #                    before computing heading_err -- a compass/IMU-drift fault,
    #                    corrupts a DIFFERENT modality than LiDAR (goal-sensing, not
    #                    obstacle-sensing), testing whether recovery generalizes
    shift_type: str = "obstacles"
    sensor_dropout_frac: float = 0.35   # fraction of contiguous beams killed at shift
    sensor_dropout_start: int = -1      # first dead beam index; -1 = random per episode
    terrain_mode: str = "ice"           # "ice" (low friction) | "sand" (high friction)
    terrain_friction: dict = None       # {"ice":0.08,"sand":1.6}; None -> defaults
    lidar_bias_m: float = 1.5           # sensor_bias: constant range under-report
    sensor_range_m: float = 3.0         # sensor_range: effective max range post-shift
    goal_drift_rad: float = 0.6         # goal_drift: heading-estimate bias (~34 deg)

    # -- R4 phase 0' shifts (archive/R4_shifts/README.md). Every default is a no-op: with
    # the defaults below the env is bit-identical to the pre-R4 version
    # (archive/R4_shifts/bitcheck_*.txt). All start at shift_time_s like the M4 shifts.
    # E2 body shifts:
    #   "actuator_asym": the PD servos of the joints of `asym_legs` get kp, kd and the torque
    #                    limit scaled by `asym_scale` (a weak side -> the robot pulls to one side)
    #   "torque_loss"  : the same scaling on all 12 actuators by `torque_scale` (slower, sags)
    #   "payload"      : `payload_kg` added to the trunk mass (at its centre of mass)
    #   "cmd_latency"  : the navigator's action reaches the walker `cmd_latency_steps`
    #                    decisions (x 40 ms) late
    #   "steer_bias"   : walker-level asymmetry: `steer_bias_rad_s` is added to the yaw-rate
    #                    command of every action (a miscalibrated / asymmetric locomotion
    #                    layer: the robot curves under 'forward' without any loss of balance)
    #   ("terrain" ice/sand above is the fourth E2 family)
    # E3 sensor miscalibration (not one of the four trained fault families):
    #   "lidar_yaw"    : LiDAR mount rotated by `lidar_yaw_deg` (rays cast rotated, observation
    #                    indices unchanged -> every obstacle appears at the wrong bearing)
    #   "range_noise"  : zero-mean Gaussian range noise, sd `range_noise_m` metres
    #   "lidar_stale"  : the LiDAR part of the observation is `lidar_delay_steps` decisions old
    #   "scan_rate"    : a new scan only every `lidar_hold_steps` decisions, held in between
    #                    (2 = halved scan rate)
    asym_legs: tuple = ("FL", "RL")     # actuator_asym: left side by default
    asym_scale: float = 1.0
    torque_scale: float = 1.0
    body_scale_mode: str = "pd"         # "pd": kp, kd and torque limit scaled; "limit": limit only
    payload_kg: float = 0.0
    cmd_latency_steps: int = 0
    steer_bias_rad_s: float = 0.0
    lidar_yaw_deg: float = 0.0
    range_noise_m: float = 0.0
    lidar_delay_steps: int = 0
    lidar_hold_steps: int = 1
    # E1 trap layouts (nmc.envs.trap_layouts): layout_id >= 0 replaces the random map by a
    # fixed layout (static disc-chain walls, fixed goal, jittered start, optional periodic
    # movers). The random static/dynamic obstacles are not placed. Per-episode variation
    # (start jitter, mover phase) comes from the reset seed.
    layout_id: int = -1
    # E4 world shifts (archive/E4_world_shifts/README.md). Every default is a no-op: with the defaults
    # the env is bit-identical to the pre-E4 version (archive/E4_world_shifts/bitcheck/, tests/
    # test_world_shifts.py). All start at shift_time_s; random maps only (layout_id < 0).
    #   "fast_movers": every active moving obstacle's velocity is multiplied by `mover_speed_scale`
    #   "pursuer"    : one extra moving obstacle is injected >= `pursuer_spawn_min_m` from the robot
    #                  (and >= 1 m from the goal) and every walker tick heads straight at the robot's
    #                  current position at `pursuer_speed_m_s` (pure pursuit; passes through static
    #                  obstacles like every mover; coloured red)
    #   "crowd"      : `crowd_extra_movers` extra moving obstacles (speed ~ dynamic_speed_range, random
    #                  heading, bounce at the arena margin) injected >= `world_spawn_min_m` from the
    #                  robot and >= 1 m from the goal
    mover_speed_scale: float = 1.0
    pursuer_speed_m_s: float = 0.0
    pursuer_spawn_min_m: float = 3.0
    crowd_extra_movers: int = 0
    world_spawn_min_m: float = 2.0


# Discrete action -> velocity command [vx, vy, omega] for the RL walker.
# Turn rate 1.0 rad/s stays inside the policy's training command range (|w|<=1.2).
ACTIONS = {
    0: (0.6, 0.0, 0.0),    # forward
    1: (0.3, 0.0, 1.0),    # left
    2: (0.3, 0.0, -1.0),   # right
    3: (0.0, 0.0, 0.0),    # brake
}

OBST_RADIUS = 0.4
OBST_HALF_H = 0.25
_PARK_X = 30.0             # parking row for not-yet-injected / unused obstacles


def _arena_xml(cfg: Go2NavConfig, n_static_max: int, n_dyn_max: int,
               n_wall: int = 0, wall_r: float = 0.2) -> str:
    """Scene XML: Go2 + floor + arena walls + pre-allocated mocap obstacles +
    goal marker. Obstacle/wall geoms live in group 4 (the LiDAR ray filter);
    obstacles hover 1cm above the floor so parked ones generate no contacts."""
    s = cfg.arena_size_m / 2.0
    th, wh = 0.1, 0.25     # wall thickness / half-height
    parts = [f"""
<mujoco model="go2 nav arena">
  <include file="go2_playground.xml"/>
  <statistic center="0 0 0.1" extent="0.8" meansize="0.04"/>
  <visual>
    <headlight diffuse=".8 .8 .8" ambient=".2 .2 .2" specular="1 1 1"/>
    <global azimuth="120" elevation="-20"/>
    <quality shadowsize="4096"/>
  </visual>
  <asset>
    <texture type="skybox" builtin="gradient" rgb1="1 1 1" rgb2="1 1 1" width="800" height="800"/>
    <texture type="2d" name="groundplane" builtin="checker" mark="edge" rgb1="0.92 0.92 0.92" rgb2="0.86 0.86 0.86" markrgb="0.7 0.7 0.7" width="300" height="300"/>
    <material name="groundplane" texture="groundplane" texuniform="true" texrepeat="5 5" reflectance="0"/>
  </asset>
  <worldbody>
    <geom name="floor" size="0 0 0.01" type="plane" material="groundplane" contype="1" conaffinity="0" priority="1" friction="0.6" condim="3"/>
    <geom name="wall_n" type="box" size="{s} {th} {wh}" pos="0 {s} {wh}" rgba="0.55 0.55 0.6 1" group="4" contype="1" conaffinity="1"/>
    <geom name="wall_s" type="box" size="{s} {th} {wh}" pos="0 -{s} {wh}" rgba="0.55 0.55 0.6 1" group="4" contype="1" conaffinity="1"/>
    <geom name="wall_e" type="box" size="{th} {s} {wh}" pos="{s} 0 {wh}" rgba="0.55 0.55 0.6 1" group="4" contype="1" conaffinity="1"/>
    <geom name="wall_w" type="box" size="{th} {s} {wh}" pos="-{s} 0 {wh}" rgba="0.55 0.55 0.6 1" group="4" contype="1" conaffinity="1"/>
    <body name="goal_marker" mocap="true" pos="{_PARK_X} -4 0.05">
      <geom type="cylinder" size="0.35 0.02" rgba="0.1 0.85 0.2 0.6" contype="0" conaffinity="0" group="1"/>
    </body>"""]
    for i in range(n_static_max):
        parts.append(f"""
    <body name="obst_s{i}" mocap="true" pos="{_PARK_X + 2 * i} 0 {OBST_HALF_H + 0.01}">
      <geom name="obst_s{i}_g" type="cylinder" size="{OBST_RADIUS} {OBST_HALF_H}" rgba="0.2 0.4 0.8 1" group="4" contype="1" conaffinity="1"/>
    </body>""")
    for i in range(n_dyn_max):
        parts.append(f"""
    <body name="obst_d{i}" mocap="true" pos="{_PARK_X + 2 * i} 4 {OBST_HALF_H + 0.01}">
      <geom name="obst_d{i}_g" type="cylinder" size="{OBST_RADIUS} {OBST_HALF_H}" rgba="0.9 0.5 0.1 1" group="4" contype="1" conaffinity="1"/>
    </body>""")
    for i in range(n_wall):          # R4 E1 trap-layout wall discs (only when layout_id >= 0)
        parts.append(f"""
    <body name="obst_w{i}" mocap="true" pos="{_PARK_X + 0.5 * i} -8 {OBST_HALF_H + 0.01}">
      <geom name="obst_w{i}_g" type="cylinder" size="{wall_r} {OBST_HALF_H}" rgba="0.45 0.45 0.5 1" group="4" contype="1" conaffinity="1"/>
    </body>""")
    parts.append("""
  </worldbody>
</mujoco>""")
    return "".join(parts)


class Go2NavEnv:
    ARENA_MARGIN = 0.8
    ROBOT_RADIUS = 0.45     # Go2 bounding circle (0.7 m long x 0.4 m wide body)

    def __init__(self, cfg: Go2NavConfig | None = None):
        self.cfg = cfg or Go2NavConfig()
        self.rng = np.random.default_rng(self.cfg.seed)
        self.dt = 1.0 / self.cfg.control_hz
        self._ticks_per_step = int(round(self.dt / CTRL_DT))
        assert abs(self._ticks_per_step * CTRL_DT - self.dt) < 1e-9, \
            "control_hz must be an integer multiple of the walker's 50 Hz tick"

        # Pre-allocate both the base and the shift obstacle sets.
        self._n_s_max = 2 * self.cfg.n_static_obstacles
        self._n_d_max = 2 * self.cfg.n_dynamic_obstacles
        if self.cfg.shift_type == "crowd":   # E4: extra parked mover slots beyond the n_dyn spare ones
            self._n_d_max += max(0, int(self.cfg.crowd_extra_movers) - self.cfg.n_dynamic_obstacles)
        # R4 E1: fixed trap layout (wall discs are extra mocap bodies, only added then)
        self._layout, self._wall_xy, self._wall_r = None, np.zeros((0, 2)), 0.2
        if self.cfg.layout_id >= 0:
            from nmc.envs.trap_layouts import get_layout
            self._layout = get_layout(self.cfg.layout_id)
            self._wall_xy = self._layout.wall_discs()
            self._wall_r = self._layout.wall_r
            self._n_d_max = max(self._n_d_max, len(self._layout.movers))
        self._n_w = len(self._wall_xy)
        xml = _arena_xml(self.cfg, self._n_s_max, self._n_d_max, self._n_w, self._wall_r)
        self.bot = Go2RLWalker(scene_xml=xml)
        self.model, self.data = self.bot.model, self.bot.data

        m = self.model
        self._mocap = {}    # name -> mocap index
        for i in range(self._n_s_max):
            self._mocap[f"s{i}"] = m.body(f"obst_s{i}").mocapid[0]
        for i in range(self._n_d_max):
            self._mocap[f"d{i}"] = m.body(f"obst_d{i}").mocapid[0]
        self._goal_mocap = m.body("goal_marker").mocapid[0]

        # Obstacle/wall geom ids for collision checks; robot geom ids = the rest
        # (minus floor, which the feet legitimately touch).
        self._hazard_geoms = set()
        for i in range(self._n_s_max):
            self._hazard_geoms.add(m.geom(f"obst_s{i}_g").id)
        for i in range(self._n_d_max):
            self._hazard_geoms.add(m.geom(f"obst_d{i}_g").id)
        for i in range(self._n_w):
            self._mocap[f"w{i}"] = m.body(f"obst_w{i}").mocapid[0]
            self._hazard_geoms.add(m.geom(f"obst_w{i}_g").id)
        for w in ("wall_n", "wall_s", "wall_e", "wall_w"):
            self._hazard_geoms.add(m.geom(w).id)
        self._floor_geom = m.geom("floor").id
        goal_geom = m.body("goal_marker").geomadr[0]
        self._robot_geoms = set(range(m.ngeom)) - self._hazard_geoms \
            - {self._floor_geom, goal_geom}

        # LiDAR: rays only see geom group 4 (obstacles + walls).
        self._raygroup = np.zeros(6, dtype=np.uint8)
        self._raygroup[4] = 1

        # Terrain-shift plumbing: give the floor higher contact priority so ITS
        # friction fully determines foot-ground contact (otherwise contact friction
        # = max(floor, foot) and lowering the floor alone wouldn't make it slippery).
        self.model.geom_priority[self._floor_geom] = 2
        self._floor_friction0 = self.model.geom_friction[self._floor_geom].copy()
        self._floor_mat = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_MATERIAL, "groundplane")
        self._floor_rgba0 = (self.model.mat_rgba[self._floor_mat].copy()
                             if self._floor_mat >= 0 else None)
        self._dead_beams = None          # bool mask (n_lidar,) of failed LiDAR beams

        # R4 E2 body-shift plumbing: nominal actuator gains / torque limits / trunk mass,
        # restored at every reset.
        self._act_gain0 = self.model.actuator_gainprm.copy()
        self._act_bias0 = self.model.actuator_biasprm.copy()
        self._act_frc0 = self.model.actuator_forcerange.copy()
        self._trunk = self.model.body("base").id
        self._trunk_mass0 = float(self.model.body_mass[self._trunk])
        self._body_shifted = False
        self._act_hist: list[int] = []   # cmd_latency: recent navigator actions
        self._lidar_buf: list = []       # lidar_stale / scan_rate: recent scans
        self._lidar_k = 0                # observation counter (scan_rate)

        self._active_s: list[str] = []   # names of obstacles currently in-arena
        self._active_d: list[dict] = []  # {"name", "vel"}
        self.goal = np.zeros(2)
        self.t = 0.0
        self._shifted = False
        self._prev_goal_dist = None
        self.last_collision_kind = None

    # -- lifecycle ---------------------------------------------------------
    def reset(self, seed: int | None = None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.bot.reset()
        # Restore any shift-mutated state to the base distribution.
        self.model.geom_friction[self._floor_geom] = self._floor_friction0
        if self._floor_mat >= 0:
            self.model.mat_rgba[self._floor_mat] = self._floor_rgba0
        self._dead_beams = None
        if self._body_shifted:           # R4 E2: undo actuator / payload shifts
            self.model.actuator_gainprm[:] = self._act_gain0
            self.model.actuator_biasprm[:] = self._act_bias0
            self.model.actuator_forcerange[:] = self._act_frc0
            self.model.body_mass[self._trunk] = self._trunk_mass0
            self._body_shifted = False
        self._act_hist, self._lidar_buf, self._lidar_k = [], [], 0
        if getattr(self, "_pursuer_geom", None) is not None:   # E4: undo the pursuer's red colour
            self.model.geom_rgba[self._pursuer_geom[0]] = [0.9, 0.5, 0.1, 1.0]
            self._pursuer_geom = None
        # Park everything.
        for i in range(self._n_s_max):
            self.data.mocap_pos[self._mocap[f"s{i}"]] = [_PARK_X + 2 * i, 0, OBST_HALF_H + 0.01]
        for i in range(self._n_d_max):
            self.data.mocap_pos[self._mocap[f"d{i}"]] = [_PARK_X + 2 * i, 4, OBST_HALF_H + 0.01]
        self._active_s, self._active_d = [], []
        self._next_s = self._next_d = 0
        self._occupied = []

        if self._layout is not None:
            self._reset_layout()
        else:
            # Robot spawn (random free pose).
            xy = self._sample_free_point(self.ROBOT_RADIUS)
            yaw = self.rng.uniform(0, 2 * np.pi)
            q = self.data.qpos
            q[0:2] = xy
            q[3:7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
            self.start_pos = xy.copy()
            mujoco.mj_forward(self.model, self.data)

            self._place_static(self.cfg.n_static_obstacles)
            self._place_dynamic(self.cfg.n_dynamic_obstacles)
            self.goal = self._sample_goal()
        self.data.mocap_pos[self._goal_mocap] = [self.goal[0], self.goal[1], 0.05]

        self.t = 0.0
        self._shifted = False
        self._prev_goal_dist = self._goal_distance()
        self.last_collision_kind = None
        return self._observation(), {}

    def _reset_layout(self):
        """R4 E1: place the fixed trap layout. Walls and goal are fixed; the start pose
        (position + yaw jitter) and each mover's phase vary with the episode seed."""
        L = self._layout
        for i, (x, y) in enumerate(self._wall_xy):
            self.data.mocap_pos[self._mocap[f"w{i}"]] = [x, y, OBST_HALF_H + 0.01]
        xy = np.asarray(L.start, float) + self.rng.uniform(-L.start_jitter_m, L.start_jitter_m, 2)
        yaw = L.start_yaw + self.rng.uniform(-L.yaw_jitter_rad, L.yaw_jitter_rad)
        q = self.data.qpos
        q[0:2] = xy
        q[3:7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        self.start_pos = xy.copy()
        mujoco.mj_forward(self.model, self.data)
        for (p0, p1, spd) in L.movers:
            name = f"d{self._next_d}"; self._next_d += 1
            p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
            u = self.rng.uniform(0, 2)                  # phase on the back-and-forth cycle
            frac, sgn = (u, 1.0) if u < 1 else (2 - u, -1.0)
            p = p0 + frac * (p1 - p0)
            e = (p1 - p0) / np.linalg.norm(p1 - p0)
            self.data.mocap_pos[self._mocap[name]] = [p[0], p[1], OBST_HALF_H + 0.01]
            self._active_d.append({"name": name, "vel": sgn * spd * e, "seg": (p0, p1)})
        self.goal = np.asarray(L.goal, float).copy()

    def step(self, action: int):
        if self.cfg.shift_type == "cmd_latency":
            # R4 E2c: the walker executes the action issued cmd_latency_steps decisions ago
            # (before onset: the current one).
            self._act_hist.append(int(action))
            k = self.cfg.cmd_latency_steps
            self._act_hist = self._act_hist[-(k + 1):]
            if self._shifted:
                action = self._act_hist[0]
        vx, vy, om = ACTIONS[int(action)]
        if self._shifted and self.cfg.shift_type == "steer_bias":
            om = om + self.cfg.steer_bias_rad_s       # R4 E2a': asymmetric locomotion layer
        self.bot.set_command(vx, vy, om)
        for _ in range(self._ticks_per_step):
            self._advance_dynamic(CTRL_DT)
            self.bot.step()
        self.t += self.dt

        if (not self._shifted) and self.t >= self.cfg.shift_time_s:
            self._inject_shift()
            self._shifted = True

        obs = self._observation()
        collided = self._check_collision()
        fell = self._check_fall()
        goal_dist = self._goal_distance()
        reached = goal_dist < self.cfg.goal_radius_m

        progress = (self._prev_goal_dist - goal_dist) * self.cfg.progress_reward_scale
        self._prev_goal_dist = goal_dist
        reward = progress \
            + (self.cfg.collision_penalty if collided else 0.0) \
            + (self.cfg.fall_penalty if fell else 0.0)

        terminated = bool(collided or fell or reached)
        truncated = self.t >= self.cfg.episode_len_s
        info = {"collision": collided, "reached": reached, "fell": fell,
                "collision_kind": self.last_collision_kind,
                "phase": 2 if self._shifted else 1, "t": self.t}
        return obs, reward, terminated, truncated, info

    def close(self):
        self.bot.close()

    # -- observation (identical layout to kinematic NavEnv) ----------------
    def _observation(self) -> np.ndarray:
        lidar = self._raycast_lidar()
        if self.cfg.sensor_noise_std > 0:
            lidar = lidar + self.rng.normal(0, self.cfg.sensor_noise_std, lidar.shape)
            lidar = np.clip(lidar, 0.0, 1.0)
        st = self.cfg.shift_type
        if st == "lidar_stale":
            # R4 E3c: the scan the navigator sees is lidar_delay_steps decisions old.
            self._lidar_buf.append(lidar)
            self._lidar_buf = self._lidar_buf[-(self.cfg.lidar_delay_steps + 1):]
            if self._shifted:
                lidar = self._lidar_buf[0]
        elif st == "scan_rate":
            # R4 E3d: a fresh scan only every lidar_hold_steps decisions; held in between.
            if (not self._shifted) or not self._lidar_buf \
                    or self._lidar_k % self.cfg.lidar_hold_steps == 0:
                self._lidar_buf = [lidar]
            lidar = self._lidar_buf[0]
            self._lidar_k += 1
        pos, yaw = self._robot_pose()
        goal_vec = self.goal - pos
        apparent_yaw = yaw
        if self._shifted and self.cfg.shift_type == "goal_drift":
            # Compass/IMU-drift fault: the robot's own heading estimate is biased,
            # so heading_err is wrong even though goal_vec (world-frame) is not --
            # corrupts a different modality (self-localization) than LiDAR.
            apparent_yaw = yaw + self.cfg.goal_drift_rad
        goal_ang = np.arctan2(goal_vec[1], goal_vec[0]) - apparent_yaw
        heading_err = np.arctan2(np.sin(goal_ang), np.cos(goal_ang))
        s = self.bot.base_state()
        extra = np.array([goal_vec[0], goal_vec[1], heading_err,
                          s["vx"], s["yaw_rate"]], dtype=np.float32)
        return np.concatenate([lidar.astype(np.float32), extra])

    @property
    def obs_dim(self) -> int:
        return self.cfg.n_lidar_beams + 5

    @property
    def n_actions(self) -> int:
        return len(ACTIONS)

    def _raycast_lidar(self) -> np.ndarray:
        pos, yaw = self._robot_pose()
        n, rng_m = self.cfg.n_lidar_beams, self.cfg.lidar_max_range_m
        angles = yaw + np.linspace(-np.pi, np.pi, n, endpoint=False)
        if self._shifted and self.cfg.shift_type == "lidar_yaw":
            # R4 E3a: mount rotated by lidar_yaw_deg (CCW); ray i now looks at the bearing
            # of ray i + delta, but the observation index (= assumed bearing) is unchanged.
            angles = angles + np.deg2rad(self.cfg.lidar_yaw_deg)
        z = 0.2                     # below obstacle top (0.51), above ground
        geomid = np.zeros(1, dtype=np.int32)
        dists = np.empty(n)
        pnt = np.array([pos[0], pos[1], z])
        for i, a in enumerate(angles):
            vec = np.array([np.cos(a), np.sin(a), 0.0])
            d = mujoco.mj_ray(self.model, self.data, pnt, vec,
                              self._raygroup, 1, -1, geomid)
            dists[i] = rng_m if d < 0 else min(d, rng_m)
        if self._shifted and self.cfg.shift_type == "sensor_bias":
            # Systematic miscalibration: every beam under-reports range by a fixed
            # amount (distance-independent, unlike dropout's angle-dependent fault).
            dists = np.maximum(dists - self.cfg.lidar_bias_m, 0.0)
        if self._shifted and self.cfg.shift_type == "range_noise":
            # R4 E3b: zero-mean Gaussian range noise (metres), clipped to the valid range.
            dists = np.clip(dists + self.rng.normal(0, self.cfg.range_noise_m, n), 0.0, rng_m)
        out = np.clip(dists / rng_m, 0.0, 1.0)
        if self._shifted and self.cfg.shift_type == "sensor_range":
            # Fog/dust-style range loss: real obstacles beyond the shrunk effective
            # range silently read as "nothing there"; near-field stays correct.
            out[dists > self.cfg.sensor_range_m] = 1.0
        if self._dead_beams is not None:      # failed beams read max range ("nothing")
            out[self._dead_beams] = 1.0
        return out

    # -- obstacles ----------------------------------------------------------
    def _place_static(self, n):
        for _ in range(n):
            name = f"s{self._next_s}"; self._next_s += 1
            xy = self._sample_free_point(OBST_RADIUS)
            self.data.mocap_pos[self._mocap[name]] = [xy[0], xy[1], OBST_HALF_H + 0.01]
            self._active_s.append(name)

    def _place_dynamic(self, n):
        for _ in range(n):
            name = f"d{self._next_d}"; self._next_d += 1
            xy = self._sample_free_point(OBST_RADIUS)
            self.data.mocap_pos[self._mocap[name]] = [xy[0], xy[1], OBST_HALF_H + 0.01]
            ang = self.rng.uniform(0, 2 * np.pi)
            spd = self.rng.uniform(*self.cfg.dynamic_speed_range)
            self._active_d.append({"name": name,
                                   "vel": np.array([spd * np.cos(ang), spd * np.sin(ang)])})

    def _inject_shift(self):
        """Dispatch the mid-episode distribution shift by type (M4/M4b)."""
        t = self.cfg.shift_type
        if t == "obstacles":
            self._inject_obstacles()
        elif t == "sensor":
            self._inject_sensor()
        elif t == "terrain":
            self._inject_terrain()
        elif t in ("sensor_bias", "sensor_range", "goal_drift"):
            pass  # purely gated by self._shifted + shift_type in _raycast_lidar/_observation
        elif t in ("actuator_asym", "torque_loss", "payload"):
            self._inject_body()
        elif t in ("cmd_latency", "steer_bias", "lidar_yaw", "range_noise", "lidar_stale", "scan_rate"):
            pass  # R4: gated by self._shifted in step / _observation / _raycast_lidar
        elif t in ("fast_movers", "pursuer", "crowd"):
            self._inject_world()
        else:
            raise ValueError(f"unknown shift_type {t!r}")

    def _inject_obstacles(self):
        # Double static density + add moving obstacles, mid-episode, no reset.
        self._occupied = [(self.data.mocap_pos[self._mocap[n]][:2].copy(), OBST_RADIUS)
                          for n in self._active_s] \
            + [(self.data.mocap_pos[self._mocap[d["name"]]][:2].copy(), OBST_RADIUS)
               for d in self._active_d]
        pos, _ = self._robot_pose()
        self._occupied.append((pos, 1.2))   # don't spawn on top of the robot
        self._occupied.append((self.goal.copy(), 1.0))
        self._place_static(self.cfg.n_static_obstacles)
        self._place_dynamic(self.cfg.n_dynamic_obstacles)

    def _world_occupied(self, robot_clear_m: float):
        """E4 spawn exclusion: active obstacles, the robot (centre distance >= robot_clear_m) and the goal
        (>= 1 m, as _inject_obstacles). _sample_free_point needs d > radius + orad + 0.35."""
        occ = [(self.data.mocap_pos[self._mocap[n]][:2].copy(), OBST_RADIUS) for n in self._active_s] \
            + [(self.data.mocap_pos[self._mocap[d["name"]]][:2].copy(), OBST_RADIUS) for d in self._active_d]
        pos, _ = self._robot_pose()
        occ.append((pos.copy(), max(0.0, robot_clear_m - OBST_RADIUS - 0.35)))
        occ.append((self.goal.copy(), 1.0))
        return occ

    def _inject_world(self):
        """E4 world shifts (random maps only): faster movers / a pursuer / a denser crowd."""
        if self._layout is not None:
            raise ValueError("E4 world shifts are defined for random maps only (layout_id < 0)")
        t = self.cfg.shift_type
        if t == "fast_movers":
            for d in self._active_d:
                d["vel"] = d["vel"] * float(self.cfg.mover_speed_scale)
        elif t == "crowd":
            self._occupied = self._world_occupied(self.cfg.world_spawn_min_m)
            self._place_dynamic(int(self.cfg.crowd_extra_movers))
        elif t == "pursuer":
            self._occupied = self._world_occupied(self.cfg.pursuer_spawn_min_m)
            name = f"d{self._next_d}"; self._next_d += 1
            xy = self._sample_free_point(OBST_RADIUS)
            self.data.mocap_pos[self._mocap[name]] = [xy[0], xy[1], OBST_HALF_H + 0.01]
            gid = self.model.geom(f"obst_{name}_g").id
            self.model.geom_rgba[gid] = [0.85, 0.1, 0.1, 1.0]      # visual only (red)
            self._pursuer_geom = (gid, name)
            self._active_d.append({"name": name, "vel": np.zeros(2), "pursue": float(self.cfg.pursuer_speed_m_s)})

    def _inject_sensor(self):
        """Fail a contiguous block of LiDAR beams (they read max range = 'nothing
        there'). Corrupts the navigator's input so its pretrained obs->action
        mapping is wrong -- the proposal's 'sensor degradation' shift. The block
        start is fixed per episode-block (deterministic given the env seed) so a
        plastic controller CAN learn the specific remapping across the block."""
        n = self.cfg.n_lidar_beams
        k = int(round(self.cfg.sensor_dropout_frac * n))
        start = (self.cfg.sensor_dropout_start
                 if self.cfg.sensor_dropout_start >= 0
                 else int(self.rng.integers(0, n)))
        mask = np.zeros(n, dtype=bool)
        mask[(start + np.arange(k)) % n] = True
        self._dead_beams = mask

    def _inject_terrain(self):
        """Change floor friction road->ice/sand (a dynamics shift). The RL walker
        was trained with friction ~U(0.4,1.0); ice (0.08) / sand (1.6) are outside
        that, so velocity tracking degrades and the navigator must compensate via
        its v/omega channels. Floor is recolored so the change is visible."""
        fr = self.cfg.terrain_friction or {"ice": 0.08, "sand": 1.6}
        mu = fr[self.cfg.terrain_mode]
        f = self.model.geom_friction[self._floor_geom].copy()
        f[0] = mu
        self.model.geom_friction[self._floor_geom] = f
        if self._floor_mat >= 0:
            self.model.mat_rgba[self._floor_mat] = (
                [0.70, 0.85, 1.0, 1.0] if self.cfg.terrain_mode == "ice"
                else [0.85, 0.72, 0.45, 1.0])

    def _inject_body(self):
        """R4 E2 body shifts. A weak actuator = its position servo's kp and kd and its
        torque limit all scaled by the same factor (same torque at the same tracking error,
        lower saturation). The RL walker was trained with nominal gains and no payload."""
        t = self.cfg.shift_type
        if t == "payload":
            self.model.body_mass[self._trunk] = self._trunk_mass0 + self.cfg.payload_kg
        else:
            if t == "torque_loss":
                idx, sc = list(range(self.model.nu)), self.cfg.torque_scale
            else:
                idx = [i for i in range(self.model.nu)
                       if self.model.actuator(i).name.split("_")[0] in self.cfg.asym_legs]
                sc = self.cfg.asym_scale
            for i in idx:
                if self.cfg.body_scale_mode == "pd":
                    self.model.actuator_gainprm[i, 0] = self._act_gain0[i, 0] * sc
                    self.model.actuator_biasprm[i, 1:3] = self._act_bias0[i, 1:3] * sc
                self.model.actuator_forcerange[i] = self._act_frc0[i] * sc
        self._body_shifted = True

    def _advance_dynamic(self, dt: float):
        s = self.cfg.arena_size_m / 2.0 - self.ARENA_MARGIN
        for d in self._active_d:
            mid = self._mocap[d["name"]]
            p = self.data.mocap_pos[mid]
            if "pursue" in d:
                # E4 pursuer: head straight at the robot's current position (pure pursuit)
                rp, _ = self._robot_pose()
                v = rp - p[:2]
                n = float(np.linalg.norm(v))
                d["vel"] = (d["pursue"] / n) * v if n > 1e-9 else np.zeros(2)
                self.data.mocap_pos[mid] = [p[0] + d["vel"][0] * dt,
                                            p[1] + d["vel"][1] * dt, p[2]]
                continue
            if "seg" in d:
                # R4 E1 periodic mover: back and forth between the segment end points
                p0, p1 = d["seg"]
                u = np.dot(p[:2] - p0, p1 - p0) / np.dot(p1 - p0, p1 - p0)
                if (u >= 1 and np.dot(d["vel"], p1 - p0) > 0) or \
                        (u <= 0 and np.dot(d["vel"], p1 - p0) < 0):
                    d["vel"] = -d["vel"]
                self.data.mocap_pos[mid] = [p[0] + d["vel"][0] * dt,
                                            p[1] + d["vel"][1] * dt, p[2]]
                continue
            if abs(p[0]) > s:
                d["vel"][0] = -abs(d["vel"][0]) if p[0] > 0 else abs(d["vel"][0])
            if abs(p[1]) > s:
                d["vel"][1] = -abs(d["vel"][1]) if p[1] > 0 else abs(d["vel"][1])
            self.data.mocap_pos[mid] = [p[0] + d["vel"][0] * dt,
                                        p[1] + d["vel"][1] * dt, p[2]]

    # -- spawning helpers ----------------------------------------------------
    def _sample_free_point(self, radius: float, max_tries: int = 300) -> np.ndarray:
        s = self.cfg.arena_size_m / 2.0 - self.ARENA_MARGIN
        xy = self.rng.uniform(-s, s, size=2)
        for _ in range(max_tries):
            xy = self.rng.uniform(-s, s, size=2)
            if all(np.linalg.norm(xy - o) > radius + orad + 0.35
                   for o, orad in self._occupied):
                break
        self._occupied.append((xy, radius))
        return xy

    def _sample_goal(self, max_tries: int = 300) -> np.ndarray:
        s = self.cfg.arena_size_m / 2.0 - self.ARENA_MARGIN
        min_dist = self.cfg.arena_size_m * 0.4
        xy = self.rng.uniform(-s, s, size=2)
        for _ in range(max_tries):
            xy = self.rng.uniform(-s, s, size=2)
            clear = all(np.linalg.norm(xy - o) > self.cfg.goal_radius_m + orad + 0.3
                        for o, orad in self._occupied)
            if clear and np.linalg.norm(xy - self.start_pos) >= min_dist:
                break
        return xy

    # -- termination checks ----------------------------------------------------
    def _check_collision(self) -> bool:
        self.last_collision_kind = None
        dyn_geoms = {self.model.geom(f"obst_{d['name']}_g").id for d in self._active_d}
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            g1, g2 = c.geom1, c.geom2
            hazard = robot = None
            if g1 in self._hazard_geoms and g2 in self._robot_geoms:
                hazard = g1
            elif g2 in self._hazard_geoms and g1 in self._robot_geoms:
                hazard = g2
            if hazard is not None:
                self.last_collision_kind = "dynamic" if hazard in dyn_geoms else "static"
                return True
        return False

    def _check_fall(self) -> bool:
        s = self.bot.base_state()
        up_z = self.data.site_xmat[self.bot._imu_site].reshape(3, 3)[2, 2]
        return bool(s["height"] < 0.15 or up_z < 0.3)

    def _goal_distance(self) -> float:
        pos, _ = self._robot_pose()
        return float(np.linalg.norm(self.goal - pos))

    def _robot_pose(self):
        s = self.bot.base_state()
        return s["pos"][:2], s["yaw"]

    # -- privileged state (for the A* teacher only, never the SNN/MLP) --------
    def privileged_state(self):
        """Ground-truth pose, goal, obstacle discs (x, y, r, vx, vy) -- identical
        contract to the kinematic env, so PrivilegedExpert works unchanged."""
        pos, yaw = self._robot_pose()
        obst = []
        for n in self._active_s:
            p = self.data.mocap_pos[self._mocap[n]]
            obst.append((float(p[0]), float(p[1]), OBST_RADIUS, 0.0, 0.0))
        for d in self._active_d:
            p = self.data.mocap_pos[self._mocap[d["name"]]]
            obst.append((float(p[0]), float(p[1]), OBST_RADIUS,
                         float(d["vel"][0]), float(d["vel"][1])))
        for (x, y) in self._wall_xy:          # R4 E1 trap walls: static discs
            obst.append((float(x), float(y), float(self._wall_r), 0.0, 0.0))
        return pos, yaw, self.goal.copy(), obst

    # -- rendering --------------------------------------------------------------
    def render(self, **kw):
        return self.bot.render(**kw)
