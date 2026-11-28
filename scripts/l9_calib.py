"""L9: clean calibration statistics for ThreshAdapt / the gated variant (selection seeds only).

Runs the frozen walker on the selection set (no shift) and stores, per hidden layer l in {0, 1}:
r_star_L<l> = mean per-step firing rate per neuron, sigma_L<l> = its std over steps (alive
env-steps after the 2 s settle), and for the efference-copy gate the RMS and 95th percentile of
g = |EMA_{2^-6}(mirror asymmetry of the joint targets)| (raw units; gate_rms used as the scale).
Output: <ckpt>_l9calib.npz (refuses to overwrite).
Run: OMP_NUM_THREADS=1 .venv/bin/python scripts/l9_calib.py data/l9_ckpt/x.pt [...]
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src")); sys.path.insert(0, os.path.join(ROOT, "scripts"))

import numpy as np

from l9_variants import _snn, calib_path, mirror_asym
from nmc.locomotion.l9_io import load_policy
from nmc.locomotion.l9_protocol import selection_set
from nmc.locomotion.mujoco_walker import SETTLE, run_episodes


class Rec:
    def __init__(self, pol):
        self.pol, self.net = pol, _snn(pol)
        self.name, self.kind = pol.name, pol.kind
        self.r = {0: [], 1: []}; self.g = []; self.t = 0

    def reset(self, n, mask=None):
        self.pol.reset(n, mask); self.s = np.zeros((n, 6)); self.alive = np.ones(n, bool)

    def on_dead(self, dead):
        self.pol.on_dead(dead); self.alive = ~dead

    def act(self, obs):
        a = self.pol.act(obs)
        self.s += 2.0 ** -6 * (mirror_asym(a) - self.s)
        if self.t >= SETTLE:
            for l in (0, 1):
                self.r[l].append(self.net.last_layer_rates[l][self.alive])
            self.g.append(np.linalg.norm(self.s, axis=1)[self.alive])
        self.t += 1
        return a


for ck in sys.argv[1:]:
    out = calib_path(ck)
    if os.path.exists(out):
        print("exists, skip", out); continue
    rec = Rec(load_policy(ck))
    res, _ = run_episodes(rec, selection_set())
    d = {}
    for l in (0, 1):
        R = np.concatenate(rec.r[l])
        d[f"r_star_L{l}"] = R.mean(0); d[f"sigma_L{l}"] = R.std(0)
    g = np.concatenate(rec.g)
    d["gate_rms"] = np.sqrt((g ** 2).mean())
    d["gate_p95"] = np.percentile(g / d["gate_rms"], 95)
    np.savez(out, **d)
    print(f"{ck}: falls {sum(e['fell'] for e in res)}/{len(res)}; L0 r* mean {d['r_star_L0'].mean():.3f}, "
          f"L1 {d['r_star_L1'].mean():.3f}; gate rms {d['gate_rms']:.4f} p95 {d['gate_p95']:.2f} -> {out}")
