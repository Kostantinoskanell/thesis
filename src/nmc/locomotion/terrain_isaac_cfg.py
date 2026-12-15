"""T1 (terrain walker): Isaac Lab task configs for the rough-terrain Go2 teacher and the
per-terrain evaluation grid. Additive only: subclasses the stock Isaac Lab Go2 rough task,
nothing in the IsaacLab installation is edited.

Imported lazily by gym (string entry points in `terrain_register.py`), so this module is
only loaded AFTER Isaac Sim's AppLauncher has started (it imports isaaclab.*).

Teacher = stock `Isaac-Velocity-Rough-Unitree-Go2-v0` (Rudin et al. 2022 recipe: PPO,
187-point height scan, game-inspired terrain curriculum over pyramid stairs up/down,
boxes, random rough, slopes) with two documented changes:
  1. asymmetric critic (Lee 2020 / Miki 2022 / Rudin 2022 practice): the critic sees
     noise-free policy terms + foot-contact flags + base height above the scanned terrain.
     The actor's inputs are unchanged (proprio 48 + scan 187 = 235, noisy as stock).
  2. terrain-relative anti-crouch term (base_height_l2 w.r.t. the mean scanned ground,
     target 0.30 m, weight -10): the L4 lesson (the stock flat Go2 teacher walked at
     0.18 m and the spiking student copied the crouch). Same weight/target as L4's
     upright teacher, made terrain-relative via the stock sensor_cfg option.
"""
from __future__ import annotations

import math

import torch

import isaaclab.terrains as terrain_gen
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.terrains import TerrainGeneratorCfg
from isaaclab.utils import configclass

import isaaclab_tasks.manager_based.locomotion.velocity.mdp as mdp
from isaaclab_tasks.manager_based.locomotion.velocity.config.go2.rough_env_cfg import UnitreeGo2RoughEnvCfg
from isaaclab_tasks.manager_based.locomotion.velocity.config.go2.agents.rsl_rl_ppo_cfg import (
    UnitreeGo2RoughPPORunnerCfg,
)

# ----------------------------------------------------------------------------------------
# privileged critic terms
# ----------------------------------------------------------------------------------------


def feet_contact(env, sensor_cfg: SceneEntityCfg, threshold: float = 1.0) -> torch.Tensor:
    sensor = env.scene.sensors[sensor_cfg.name]
    f = sensor.data.net_forces_w_history[:, :, sensor_cfg.body_ids, :].norm(dim=-1).max(dim=1)[0]
    return (f > threshold).float()


def _safe_ground_z(env, sensor_cfg: SceneEntityCfg, asset_cfg: SceneEntityCfg):
    """Mean ground height under the scan over FINITE hits only. Rays that miss the terrain mesh (robot past
    the map edge) return +-inf in ray_hits_w; the stock mean then becomes inf -> inf reward -> NaN policy
    (crash of teacher runs 1 and 2, debug-log 2026-12-14_t1-teacher-negative-std). With no finite hit we
    fall back to (root z - 0.30), i.e. zero height penalty."""
    sensor = env.scene.sensors[sensor_cfg.name]
    asset = env.scene[asset_cfg.name]
    z = sensor.data.ray_hits_w[..., 2]
    fin = torch.isfinite(z)
    n = fin.sum(dim=1)
    mean = torch.where(fin, z, torch.zeros_like(z)).sum(dim=1) / n.clamp(min=1)
    return torch.where(n > 0, mean, asset.data.root_pos_w[:, 2] - 0.30)


def base_height_above_scan(env, sensor_cfg: SceneEntityCfg, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")):
    asset = env.scene[asset_cfg.name]
    h = asset.data.root_pos_w[:, 2] - _safe_ground_z(env, sensor_cfg, asset_cfg)
    return h.clamp(-1.0, 2.0).unsqueeze(1)


def base_height_l2_safe(env, target_height: float, sensor_cfg: SceneEntityCfg,
                        asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")):
    """Stock mdp.base_height_l2 (terrain-relative via the scanner) made inf-safe and bounded (<= 1 per step)."""
    asset = env.scene[asset_cfg.name]
    err = asset.data.root_pos_w[:, 2] - (target_height + _safe_ground_z(env, sensor_cfg, asset_cfg))
    return torch.square(err).clamp(max=1.0)


@configclass
class CriticCfg(ObsGroup):
    """Privileged, noise-free critic observations (asymmetric actor-critic)."""

    base_lin_vel = ObsTerm(func=mdp.base_lin_vel)
    base_ang_vel = ObsTerm(func=mdp.base_ang_vel)
    projected_gravity = ObsTerm(func=mdp.projected_gravity)
    velocity_commands = ObsTerm(func=mdp.generated_commands, params={"command_name": "base_velocity"})
    joint_pos = ObsTerm(func=mdp.joint_pos_rel)
    joint_vel = ObsTerm(func=mdp.joint_vel_rel)
    actions = ObsTerm(func=mdp.last_action)
    height_scan = ObsTerm(
        func=mdp.height_scan, params={"sensor_cfg": SceneEntityCfg("height_scanner")}, clip=(-1.0, 1.0)
    )
    feet_contact = ObsTerm(
        func=feet_contact, params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_foot")}
    )
    base_height = ObsTerm(func=base_height_above_scan, params={"sensor_cfg": SceneEntityCfg("height_scanner")})

    def __post_init__(self):
        self.enable_corruption = False
        self.concatenate_terms = True


# ----------------------------------------------------------------------------------------
# teacher training task
# ----------------------------------------------------------------------------------------


@configclass
class T1Go2RoughTeacherEnvCfg(UnitreeGo2RoughEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.observations.critic = CriticCfg()
        self.rewards.base_height_l2 = RewTerm(
            func=base_height_l2_safe,
            weight=-10.0,
            params={"target_height": 0.30, "sensor_cfg": SceneEntityCfg("height_scanner")},
        )
        # robots that walk to the map edge end the episode as a time-out (same as Isaac Lab's Spot config),
        # so nobody leaves the terrain mesh (ray misses) in the first place
        self.terminations.terrain_out_of_bounds = DoneTerm(
            func=mdp.terrain_out_of_bounds, params={"asset_cfg": SceneEntityCfg("robot"), "distance_buffer": 3.0},
            time_out=True)


@configclass
class T1Go2RoughTeacherPPORunnerCfg(UnitreeGo2RoughPPORunnerCfg):
    def __post_init__(self):
        super().__post_init__()
        self.experiment_name = "t1_go2_rough_teacher"
        self.max_iterations = 4000
        self.save_interval = 50
        self.obs_groups = {"actor": ["policy"], "critic": ["critic"]}
        # log-parameterised std (rsl_rl clamps both types; kept from the first fix attempt). The real cause
        # of the "std >= 0" crashes was NaN parameters from inf rewards (see _safe_ground_z).
        self.policy.noise_std_type = "log"


# ----------------------------------------------------------------------------------------
# T1-S spiking RMA (ROA-style, PLAN 8.4): stronger domain randomisation + privileged extrinsics group
# ----------------------------------------------------------------------------------------


def _cached_env_params(env, asset_cfg: SceneEntityCfg):
    """Per-env physical parameters set by the 'startup' randomisation events (constant for the run): mean static
    friction over the robot's shapes and the base-mass offset. Read once from PhysX (CPU) and cached on the env."""
    cache = getattr(env, "_t1s_env_params", None)
    if cache is None:
        asset = env.scene[asset_cfg.name]
        mat = asset.root_physx_view.get_material_properties()          # (N, shapes, 3) static, dynamic, restitution
        fric = mat[..., 0].mean(dim=1)
        masses = asset.root_physx_view.get_masses()                    # (N, bodies)
        default = asset.data.default_mass if hasattr(asset.data, "default_mass") else masses
        base_id = asset.find_bodies("base")[0][0]
        dmass = masses[:, base_id] - default[:, base_id]
        cache = torch.stack([fric, dmass], dim=1).to(env.device).float()
        env._t1s_env_params = cache
    return cache


def env_extrinsics(env, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")):
    """(N, 2): [mean static friction - 0.8, base mass offset / 2 kg] (centred, O(1))."""
    p = _cached_env_params(env, asset_cfg)
    return torch.stack([p[:, 0] - 0.8, p[:, 1] / 2.0], dim=1)


@configclass
class ExtrinsicsCfg(ObsGroup):
    """Privileged extrinsics for the RMA privileged encoder (training only): env physics parameters, the
    noise-free height scan and foot contacts."""

    env_params = ObsTerm(func=env_extrinsics)
    height_scan = ObsTerm(
        func=mdp.height_scan, params={"sensor_cfg": SceneEntityCfg("height_scanner")}, clip=(-1.0, 1.0)
    )
    feet_contact = ObsTerm(
        func=feet_contact, params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_foot")}
    )

    def __post_init__(self):
        self.enable_corruption = False
        self.concatenate_terms = True


@configclass
class T1Go2RoughRMAEnvCfg(T1Go2RoughTeacherEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.observations.extrinsics = ExtrinsicsCfg()
        # friction randomisation (stock Go2: fixed 0.8 / 0.6): static 0.3-1.25, dynamic = 0.8 x static range
        self.events.physics_material.params["static_friction_range"] = (0.3, 1.25)
        self.events.physics_material.params["dynamic_friction_range"] = (0.25, 1.0)
        # base mass offset kept at the stock Go2 range (-1, +3 kg)


# ----------------------------------------------------------------------------------------
# T1-S S3/S4 gait / collision fix (PLAN 8.3d; debug-log 2026-12-14_t1s-stairs-cadence.md):
# restore the Rudin et al. 2022 collision penalty (extended to head + hips) and the Isaac Lab
# base-config feet-air-time weight, both removed / cut by the stock Go2 rough config.
# ----------------------------------------------------------------------------------------


def _gait_fix(cfg):
    cfg.rewards.undesired_contacts = RewTerm(
        func=mdp.undesired_contacts,
        weight=-1.0,
        params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names="Head_.*|.*_hip|.*_thigh|.*_calf"),
                "threshold": 1.0},
    )
    cfg.rewards.feet_air_time.weight = 0.125


@configclass
class T1Go2RoughCollideEnvCfg(T1Go2RoughTeacherEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _gait_fix(self)


@configclass
class T1Go2RoughRMACollideEnvCfg(T1Go2RoughRMAEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _gait_fix(self)


# ----------------------------------------------------------------------------------------
# evaluation grid: one column per (terrain type, level); rows = replicate tiles.
# Every column is a sub-terrain with a FIXED parameter (min == max), so the generator's
# per-row difficulty is irrelevant. Isaac pyramid conventions (verified by spawn height in
# t1_eval): pyramid stairs / pyramid slope have the platform on TOP (walking out = DOWN);
# the inverted variants have it at the bottom (walking out = UP).
# ----------------------------------------------------------------------------------------

STAIR_STEP_W = 0.3
STAIR_PLATFORM = 3.0


def eval_cells():
    """Ordered list of (cell_name, family, level_value, SubTerrainCfg). Levels in metres
    (stairs/boxes/rough/gaps) or radians (slopes)."""
    cells = [("flat", "flat", 0.0, terrain_gen.MeshPlaneTerrainCfg(proportion=1.0))]
    for nz in (0.02, 0.04, 0.06, 0.08):
        cells.append((f"rough_{int(nz*100):02d}", "rough", nz, terrain_gen.HfRandomUniformTerrainCfg(
            proportion=1.0, noise_range=(0.0, nz), noise_step=0.01, border_width=0.25)))
    for sl in (0.1, 0.2, 0.3, 0.4):
        cells.append((f"slope_up_{int(sl*100):02d}", "slope_up", sl, terrain_gen.HfInvertedPyramidSlopedTerrainCfg(
            proportion=1.0, slope_range=(sl, sl), platform_width=2.0, border_width=0.25)))
        cells.append((f"slope_down_{int(sl*100):02d}", "slope_down", sl, terrain_gen.HfPyramidSlopedTerrainCfg(
            proportion=1.0, slope_range=(sl, sl), platform_width=2.0, border_width=0.25)))
    for h in (0.05, 0.10, 0.15, 0.20, 0.25):
        cells.append((f"stairs_up_{int(round(h*100)):02d}", "stairs_up", h, terrain_gen.MeshInvertedPyramidStairsTerrainCfg(
            proportion=1.0, step_height_range=(h, h), step_width=STAIR_STEP_W, platform_width=STAIR_PLATFORM,
            border_width=1.0, holes=False)))
        cells.append((f"stairs_down_{int(round(h*100)):02d}", "stairs_down", h, terrain_gen.MeshPyramidStairsTerrainCfg(
            proportion=1.0, step_height_range=(h, h), step_width=STAIR_STEP_W, platform_width=STAIR_PLATFORM,
            border_width=1.0, holes=False)))
    for bh in (0.05, 0.10, 0.15):
        cells.append((f"boxes_{int(round(bh*100)):02d}", "boxes", bh, terrain_gen.MeshRandomGridTerrainCfg(
            proportion=1.0, grid_width=0.45, grid_height_range=(bh, bh), platform_width=2.0)))
    for g in (0.10, 0.20, 0.30):
        cells.append((f"gap_{int(round(g*100)):02d}", "gap", g, terrain_gen.MeshGapTerrainCfg(
            proportion=1.0, gap_width_range=(g, g), platform_width=3.0)))
    for oh in (0.05, 0.10, 0.15):
        cells.append((f"obstacles_{int(round(oh*100)):02d}", "obstacles", oh, terrain_gen.HfDiscreteObstaclesTerrainCfg(
            proportion=1.0, obstacle_height_mode="fixed", obstacle_width_range=(0.25, 0.75),
            obstacle_height_range=(oh, oh), num_obstacles=30, platform_width=2.0, border_width=0.25)))
    return cells


def eval_terrain_generator(num_rows: int = 4, cells=None) -> TerrainGeneratorCfg:
    cells = cells if cells is not None else eval_cells()
    sub = {}
    for name, _fam, _lv, cfg in cells:
        cfg.proportion = 1.0
        sub[name] = cfg
    return TerrainGeneratorCfg(
        seed=1234,
        size=(8.0, 8.0), border_width=20.0, num_rows=num_rows, num_cols=len(cells),
        horizontal_scale=0.1, vertical_scale=0.005, slope_threshold=0.75, use_cache=False,
        curriculum=True, sub_terrains=sub,
    )


@configclass
class T1Go2EvalEnvCfg(T1Go2RoughTeacherEnvCfg):
    """Fixed-level per-terrain evaluation. Commands: forward 0.6 m/s along +x (heading 0);
    no pushes, no observation noise is the default here (eval_noise toggles it in t1_eval)."""

    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 1024
        self.scene.terrain.terrain_generator = eval_terrain_generator()
        self.scene.terrain.max_init_terrain_level = None
        self.curriculum.terrain_levels = None
        self.scene.terrain.terrain_generator.curriculum = True  # column -> sub-terrain mapping by proportion
        self.commands.base_velocity.resampling_time_range = (1.0e9, 1.0e9)
        self.commands.base_velocity.rel_standing_envs = 0.0
        self.commands.base_velocity.rel_heading_envs = 1.0
        self.commands.base_velocity.heading_command = True
        self.commands.base_velocity.ranges.lin_vel_x = (0.6, 0.6)
        self.commands.base_velocity.ranges.lin_vel_y = (0.0, 0.0)
        # with heading_command the yaw-rate command = clip(0.5 * heading error, ang_vel_z range): keep the
        # training range so heading-0 is actually tracked
        self.commands.base_velocity.ranges.ang_vel_z = (-1.0, 1.0)
        self.commands.base_velocity.ranges.heading = (0.0, 0.0)
        self.commands.base_velocity.debug_vis = False
        self.events.base_external_force_torque = None
        self.events.push_robot = None
        self.events.reset_base.params["pose_range"] = {"x": (-0.25, 0.25), "y": (-0.25, 0.25), "yaw": (-0.2, 0.2)}
        self.events.add_base_mass = None  # nominal mass at evaluation
        self.observations.policy.enable_corruption = False
        self.episode_length_s = 20.0
