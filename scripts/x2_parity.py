"""X2 open-loop action parity: Frozen-native (NpPopSAN) drives the batch; the same observation stream is fed to the
Frozen-TM path (ThresholdManifoldPopSAN.step_norm, z=None). Reports mean |a_TM - a_native| per step and the
fraction of steps with any difference. Closed-loop parity is in the evaluation (Frozen-TM vs Frozen-native)."""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from x2_pathwayA import NativeBase, TMBase, WALKER, ROOT
from lrtma_collect import PerEnvBodyShiftBatch
from lrtma_eval import apply_cond_to_batch, build_loco_episodes
from nmc.locomotion.mujoco_walker import FALL_HEIGHT, FALL_UPZ

out = {}
for ws in (0, 1, 2):
    for cond in ("none", "weak_FR_0.5"):
        eps = build_loco_episodes(74950, 2); B = len(eps)
        env = PerEnvBodyShiftBatch(B)
        nat, tm = NativeBase(WALKER.format(k=ws)), TMBase(WALKER.format(k=ws))
        for i, ep in enumerate(eps):
            env.reset_env(i, np.random.default_rng(ep.seed), randomize=True); env.cmd[i] = ep.cmd
        nat.reset(B); tm.reset(B); alive = np.ones(B, bool); d = []; anyd = []
        for t in range(300):
            apply_cond_to_batch(env, cond, t)
            o = env.obs().astype(np.float32)
            a1 = nat.act(o); a2 = tm.act(o)
            dd = np.abs(a1 - a2)[alive]
            d.append(float(dd.mean())); anyd.append(float((dd.max(axis=1) > 0).mean()))
            env.step(a1, active=alive)
            h, upz, _, _, _ = env.base_quantities(); alive &= ~((upz < FALL_UPZ) | (h < FALL_HEIGHT))
        out[f"w{ws}_{cond}"] = {"mean_abs_da": float(np.mean(d)), "max_step_mean_abs_da": float(np.max(d)),
                                "frac_env_steps_any_diff": float(np.mean(anyd))}
        print(ws, cond, out[f"w{ws}_{cond}"], flush=True)
json.dump(out, open(sys.argv[1], "w"), indent=1)
