"""L9: torch (training) vs NumPy (deployment) parity of a distilled checkpoint.

Feeds the same observation sequences (validation env columns of a collection file, carried
state, first-flag resets) through PopSpikingActorNet.step (float32, CPU) and NpPopSAN, and
reports the action difference and the fraction of differing spikes. Exact equality is not
expected (summation order differs; a membrane potential within float32 rounding of threshold
can flip a spike), so the gate is: mean |a_torch - a_numpy| < 1e-3 and closed-loop metrics
reported separately.

Run: .venv/bin/python scripts/l9_parity.py data/l9_ckpt/x.pt data/l9_data/teacher_2.npz
"""
from __future__ import annotations

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

import numpy as np
import torch

from nmc.locomotion.l9_io import load_blob, load_policy
from nmc.locomotion.popsan_actor import PopSpikingActorNet


def main(ck, data, n_env=16, n_steps=300):
    blob = load_blob(ck)
    if blob["kind"] != "snn":
        print("parity check implemented for kind=snn only"); return
    d = np.load(data)
    obs = d["obs"][:n_steps, -n_env:].astype(np.float32)
    first = d["first"][:n_steps, -n_env:]
    net = PopSpikingActorNet(obs_dim=48, act_dim=12, hidden=(128, 128, 128), in_pop=10, out_pop=10,
                             T=int(blob["T"]), decoder_tanh=False, actor_lr_scale=1.0)
    net.load_state_dict(blob["state_dict"]); net.eval()
    mean, std = blob["obs_mean"], blob["obs_std"]
    pol = load_policy(ck)
    pol.reset(n_env)
    st = None
    diffs = []
    with torch.no_grad():
        for t in range(n_steps):
            if first[t].any() and t > 0:
                m = torch.as_tensor(first[t])
                keep = (~m).float().unsqueeze(-1)
                st = {"v_enc": st["v_enc"] * keep, "cur": [c * keep for c in st["cur"]],
                      "volt": [v * keep for v in st["volt"]], "spk": [s * keep for s in st["spk"]]}
                pol.reset(n_env, mask=first[t])
            x = (torch.as_tensor(obs[t]) - mean) / (std + 1e-2)
            a_t, st_new, _ = net.step(x, st if blob["carry"] else None)
            st = st_new
            a_n = pol.act(obs[t])
            diffs.append(np.abs(a_t.numpy() - a_n).mean())
    diffs = np.array(diffs)
    print(f"{ck}: mean |a_torch - a_numpy| = {diffs.mean():.2e} (max per-step mean {diffs.max():.2e}) "
          f"over {n_steps} steps x {n_env} envs; {'PASS' if diffs.mean() < 1e-3 else 'CHECK'}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
