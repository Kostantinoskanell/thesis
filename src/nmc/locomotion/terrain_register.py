"""T1: gym registrations for the terrain-walker tasks (string entry points only, so importing
this module does NOT import isaaclab; the cfg module is loaded lazily after AppLauncher)."""
import gymnasium as gym

_CFG = "nmc.locomotion.terrain_isaac_cfg"

for _id, _env in (("T1-Go2-Rough-Teacher-v0", "T1Go2RoughTeacherEnvCfg"),
                  ("T1-Go2-Eval-v0", "T1Go2EvalEnvCfg"),
                  ("T1-Go2-Rough-RMA-v0", "T1Go2RoughRMAEnvCfg"),
                  ("T1-Go2-Rough-Collide-v0", "T1Go2RoughCollideEnvCfg"),          # T1-S PLAN 8.3d
                  ("T1-Go2-Rough-RMA-Collide-v0", "T1Go2RoughRMACollideEnvCfg")):
    if _id not in gym.registry:
        gym.register(
            id=_id,
            entry_point="isaaclab.envs:ManagerBasedRLEnv",
            disable_env_checker=True,
            kwargs={
                "env_cfg_entry_point": f"{_CFG}:{_env}",
                "rsl_rl_cfg_entry_point": f"{_CFG}:T1Go2RoughTeacherPPORunnerCfg",
            },
        )
