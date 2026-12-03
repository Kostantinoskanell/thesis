"""E7: check that MetaPlasticSNNv2 at (effectively) zero learning rate reproduces Frozen SNNv2 action for
action (plastic forward path, record=True, weight write-back every decision), and time an episode."""
import os, sys, time
os.environ.setdefault("OMP_NUM_THREADS", "1")
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
import numpy as np
from p2_shifts import make_env_cfg, make_env
from nmc.controllers.snn_v2 import SNNv2Controller, snn_v2_path
from nmc.controllers.meta_plastic_v2 import MetaPlasticSNNv2, default_theta

def run(ctrl, shift, sev, seed):
    env = make_env(shift, make_env_cfg(shift, sev, 3.0))
    obs, _ = env.reset(seed=seed); ctrl.reset_episode(); acts = []
    t0 = time.time()
    while True:
        a = ctrl.act(obs); acts.append(a)
        obs, r, te, tr, info = env.step(a); ctrl.observe(r, obs, te or tr)
        if te or tr: break
    env.close()
    return acts, time.time() - t0, info

th = default_theta(); th[4] = th[14] = -30.0; th[6] = th[16] = -30.0
ck = snn_v2_path(0)
for shift, sev, seed in (("cmd_latency", 25, 123), ("lidar_yaw", 30.0, 124)):
    a0, t0, i0 = run(SNNv2Controller(ck, seed=1), shift, sev, seed)
    a1, t1, i1 = run(MetaPlasticSNNv2(ck, seed=1, theta=th), shift, sev, seed)
    a2, t2, _ = run(MetaPlasticSNNv2(ck, seed=1, theta=default_theta()), shift, sev, seed)
    print(shift, "identical:", a0 == a1, len(a0), f"frozen {t0:.1f}s plastic {t1:.1f}s default-theta {t2:.1f}s ({len(a2)} steps)")
