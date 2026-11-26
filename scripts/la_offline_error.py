"""L-A offline check: how well does each spiking student reproduce the TEACHER'S JOINT TARGETS?

For a CPG-residual student the reproduced target is nominal(phi, c, alpha_hat) + r_hat; for a
no-CPG (direct, L8-recipe) student it is its 12-d output. Evaluated with carried state over
32-step windows (8 burn-in) on the held-out env columns (last 10%) of the teacher rollouts
(data/la_bc.npz; phase = the teacher's Hilbert phase, as in training) and of one DAgger file.
Also reports the error of the CPG nominal alone (alpha = 1, no residual) for scale.

Run (repo root, CPU): python scripts/la_offline_error.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np
import torch

import la_distill as L
from nmc.locomotion.cpg import TrotCPG
from nmc.locomotion.cpg_residual import decode, make_snn
from nmc.locomotion.popsan_actor import PopSpikingActorNet

torch.set_num_threads(4)
N_WIN = 400


def windows(path, mean, std):
    sets, _, _ = L.load_sets([str(ROOT / path)], mean, std)
    d = np.load(ROOT / path)
    rng = np.random.default_rng(0)
    X, Y, M, R = L.make_windows(sets, 32, rng, val=True, offset=0)
    # teacher action + raw command for the same windows
    S, E = d["obs"].shape[:2]
    _, va = L.split_envs(E)
    starts = np.arange(0, S - 32 + 1, 32)
    st, ev = np.meshgrid(starts, va, indexing="ij")
    it = st.ravel()[:, None] + np.arange(32)[None]
    A = d["act"][it, ev.ravel()[:, None]]
    C = d["obs"][it, ev.ravel()[:, None], 9:12]
    sel = slice(0, N_WIN)
    return [torch.tensor(z[sel].astype(np.float32)) for z in (X, Y, M, R, A, C)]


def run_cpg(name, path):
    b = torch.load(ROOT / f"data/{name}.pt", weights_only=False)
    cpg = TrotCPG(K=b["cpg"]["K"]); cpg.W.copy_(b["cpg"]["W"]); cpg.wf.copy_(b["cpg"]["wf"])
    net = make_snn(b["T"]); net.load_state_dict(b["state_dict"]); net.eval()
    X, Y, M, R, A, C = windows(path, b["obs_mean"].numpy(), b["obs_std"].numpy())
    phi = torch.atan2(X[..., 48], X[..., 49])
    st, err, err_nom = None, [], []
    with torch.no_grad():
        for t in range(32):
            if st is not None:
                st = L.mask_state(st, 1 - R[:, t:t + 1])
            out, st, _ = net.step(X[:, t], st)
            if t >= 8:
                r, df, al = decode(out)
                a_hat = cpg.nominal(phi[:, t], C[:, t], al) + r
                err.append(((a_hat - A[:, t]) ** 2).mean(1))
                err_nom.append(((cpg.nominal(phi[:, t], C[:, t]) - A[:, t]) ** 2).mean(1))
    return float(torch.stack(err).mean()), float(torch.stack(err_nom).mean())


def run_direct(name, path, T):
    blob = torch.load(ROOT / f"data/{name}.pt", weights_only=True)
    mean, std = blob.pop("_obs_mean"), blob.pop("_obs_std")
    net = PopSpikingActorNet(obs_dim=48, act_dim=12, hidden=(128, 128, 128), in_pop=10, out_pop=10, T=T,
                             decoder_tanh=False)
    net.load_state_dict(blob); net.eval()
    X, Y, M, R, A, C = windows(path, mean.numpy(), std.numpy())
    st, err = None, []
    with torch.no_grad():
        for t in range(32):
            if st is not None:
                st = L.mask_state(st, 1 - R[:, t:t + 1])
            a, st, _ = net.step(X[:, t, :48], st)
            if t >= 8:
                err.append(((a - A[:, t]) ** 2).mean(1))
    return float(torch.stack(err).mean())


def main():
    out = {}
    for path in ("data/la_bc.npz", "data/la_dagger_snnfb_r1.npz"):
        res = {}
        for n in ("la_fb_t3_l0.015", "la_fb_t3_l0.3", "la_fb_t2_l0.1", "la_fb_t2_l0.3"):
            e, en = run_cpg(n, path)
            res[n] = e; res["cpg_nominal_only"] = en
        for n, T in (("la_direct_t3_l0.015", 3), ("la_direct_t2_l0.1", 2), ("la_direct_t3_l0.3", 3),
                     ("la_direct_t2_l0.3", 2)):
            if (ROOT / f"data/{n}.pt").exists():
                res[n] = run_direct(n, path, T)
        out[path] = res
        print(path, json.dumps({k: round(v, 4) for k, v in res.items()}))
    (ROOT / "archive/LA_cpg_residual/offline_action_error.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
