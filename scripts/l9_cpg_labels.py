"""L9: fit the trot CPG to the MuJoCo teacher and build CPG-residual labels (port of la_fit_cpg.py).

  fit    : teacher data -> data/l9_data/cpg.pt + archive/L9_.../results/cpg_fit.json
  label  : any collection file -> data/l9_data/cpglab_<name>.npz with obs, first, label17, phi_lab
           * files collected with a CPG student (have `phi`): labels relative to the student's
             actual CPG phase, CPGLabeller replayed causally (L-A DAgger labels);
           * other files (teacher / non-CPG students): phase = Hilbert phase of the visited gait
             (L-A BC labels). Where no rhythm is detected (standing, edges) df* = 0, alpha* = 1 and
             the residual carries the whole action (needed for the stop command, absent in L-A).
Run: .venv/bin/python scripts/l9_cpg_labels.py fit data/l9_data/teacher_0.npz,...
     .venv/bin/python scripts/l9_cpg_labels.py label data/l9_data/dagger_x.npz
"""
from __future__ import annotations

import json
import math
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

import numpy as np
import torch
from scipy.ndimage import uniform_filter1d

from nmc.locomotion.cpg import hilbert_phase
from nmc.locomotion.cpg_residual import CPGLabeller, encode_label
from nmc.locomotion.mujoco_cpg import (CALF_Q, CALF_QD, CMD, MjTrotCPG, calf_signal_isaac_layout,
                                       cpg_from_blob, fit_cpg_mj)

DT = 0.02
OUT = os.path.join(ROOT, "archive", "L9_mujoco_spiking_walker", "results")
CPG_PATH = os.path.join(ROOT, "data", "l9_data", "cpg.pt")


def hilbert_stats(obs, first):
    S, E, _ = obs.shape
    done = np.zeros((S, E), bool)
    done[:-1] = first[1:]
    phase, env, valid = hilbert_phase(calf_signal_isaac_layout(obs), done)
    freq = np.zeros((S, E), np.float32)
    for e in range(E):
        cuts = np.flatnonzero(done[:, e]) + 1
        bounds = [0, *cuts.tolist(), S]
        for a, b in zip(bounds[:-1], bounds[1:]):
            if b - a < 30:
                continue
            un = np.unwrap(phase[a:b, e].astype(np.float64))
            freq[a:b, e] = uniform_filter1d(np.gradient(un) / (2 * math.pi * DT), 15)
    return phase, env, valid, freq


def labels_hilbert(obs, act, first, cpg, env_thr):
    S, E, _ = obs.shape
    phase, env, valid, freq = hilbert_stats(obs, first)
    rhythm = valid & (env > env_thr) & (freq > 0.5) & (freq < 4.5)
    N = S * E
    ph = torch.as_tensor(phase.reshape(N)); c = torch.as_tensor(obs[..., CMD].reshape(N, 3))
    a = torch.as_tensor(act.reshape(N, 12))
    with torch.no_grad():
        m, o = cpg.components(ph, c)
        num = torch.zeros(N, 4); den = torch.zeros(N, 4)
        num.index_add_(1, cpg.leg, (a - m) * o); den.index_add_(1, cpg.leg, o * o)
    num = uniform_filter1d(num.numpy().reshape(S, E, 4), 25, axis=0)
    den = uniform_filter1d(den.numpy().reshape(S, E, 4), 25, axis=0)
    reg = 0.05 * den.mean()
    alpha = np.clip((num + reg) / (den + reg), 0.2, 1.6).astype(np.float32)
    alpha[~rhythm] = 1.0
    f0 = cpg.freq(c).numpy().reshape(S, E)
    df = np.where(rhythm, np.clip(freq - f0, -1.5, 1.5), 0.0).astype(np.float32)
    with torch.no_grad():
        nom = cpg.nominal(ph, c, torch.as_tensor(alpha.reshape(N, 4)))
        lab = encode_label(a - nom, torch.as_tensor(df.reshape(N)), torch.as_tensor(alpha.reshape(N, 4)))
    return lab.numpy().reshape(S, E, 17).astype(np.float32), phase.astype(np.float32), rhythm, freq


def labels_replay(obs, act, phi, first, cpg):
    S, E, _ = obs.shape
    lab = np.zeros((S, E, 17), np.float32)
    L = CPGLabeller(cpg, E, "cpu")
    with torch.no_grad():
        for t in range(S):
            if t > 0 and first[t].any():
                L.reset(torch.as_tensor(first[t]))
            y, _ = L.label(torch.as_tensor(act[t], dtype=torch.float32), torch.as_tensor(phi[t], dtype=torch.float32),
                           torch.as_tensor(obs[t][:, CMD], dtype=torch.float32))
            lab[t] = y.numpy()
    return lab


def fit(paths):
    obs = np.concatenate([np.load(p)["obs"] for p in paths], 1)
    act = np.concatenate([np.load(p)["label"] for p in paths], 1)
    first = np.concatenate([np.load(p)["first"] for p in paths], 1)
    S, E, _ = obs.shape
    phase, env, valid, freq = hilbert_stats(obs, first)
    env_thr = float(np.percentile(env[valid], 10))
    mask = valid & (env > env_thr) & (freq > 0.5) & (freq < 4.5)
    N = S * E
    fl = lambda x: x.reshape(N, *x.shape[2:])
    cpg = fit_cpg_mj(fl(phase), fl(obs[..., CMD]), fl(act), fl(mask), K=3, freq=fl(freq))
    # sensory-feedback phase offset: circular mean of (Hilbert phase - causal measured phase)
    q, qd = obs[..., CALF_Q], obs[..., CALF_QD]
    sig = q[..., 0] + q[..., 3] - q[..., 1] - q[..., 2]
    sd = qd[..., 0] + qd[..., 3] - qd[..., 1] - qd[..., 2]
    s_mean = np.zeros(E); pm = np.zeros((S, E))
    for t in range(S):
        s_mean = np.where(first[t], 0.0, s_mean)
        s_mean = 0.98 * s_mean + 0.02 * sig[t]
        f = np.clip(freq[t], 0.5, 4.0)
        pm[t] = np.arctan2(-sd[t] / (2 * math.pi * f), sig[t] - s_mean)
    d = np.angle(np.exp(1j * (phase - pm))[mask].mean())
    cpg.fb_k, cpg.fb_offset = 4.0, float(d)
    # variance explained
    with torch.no_grad():
        ph_t = torch.as_tensor(fl(phase)); c_t = torch.as_tensor(fl(obs[..., CMD])); a_t = torch.as_tensor(fl(act))
        nom1 = cpg.nominal(ph_t, c_t)
    mk = fl(mask)
    res = ((a_t[mk] - nom1[mk]) ** 2).sum(0); tot = ((a_t[mk] - a_t[mk].mean(0)) ** 2).sum(0)
    r2 = (1 - res / tot).numpy()
    info = dict(K=3, n_samples=int(N), n_fit=int(mk.sum()), env_thr=env_thr, fb_k=4.0, fb_offset=float(d),
                r2_nominal_per_joint=r2.tolist(), r2_nominal_mean=float(r2.mean()),
                residual_rms=float(np.sqrt(((a_t[mk] - nom1[mk]) ** 2).mean())),
                action_rms_about_mean=float(np.sqrt(((a_t[mk] - a_t[mk].mean(0)) ** 2).mean())),
                freq_mean=float(freq[mask].mean()), freq_std=float(freq[mask].std()),
                frac_rhythmic=float(mask.mean()),
                f0_coeffs=dict(zip(["1", "vx", "vy", "wz", "|vx|", "|vy|", "|wz|"], cpg.wf.tolist())),
                f0_at={str(c): float(cpg.freq(torch.tensor([c], dtype=torch.float32))[0])
                       for c in [[0.3, 0, 0], [0.6, 0, 0], [1.0, 0, 0], [-0.5, 0, 0], [0, 0, 0.8], [0, 0.4, 0], [0, 0, 0]]})
    print(json.dumps({k: v for k, v in info.items() if not isinstance(v, list)}, indent=1))
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "cpg_fit.json"), "w") as f:
        json.dump(info, f, indent=1)
    if os.path.exists(CPG_PATH):
        raise SystemExit(f"refusing to overwrite {CPG_PATH}")
    torch.save(dict(K=3, W=cpg.W.cpu(), wf=cpg.wf.cpu(), fb_k=cpg.fb_k, fb_offset=cpg.fb_offset, env_thr=env_thr,
                    meta={k: v for k, v in info.items() if not isinstance(v, (list, dict))}), CPG_PATH)
    print("wrote", CPG_PATH)


def label(path):
    blob = torch.load(CPG_PATH, map_location="cpu", weights_only=False)
    cpg = cpg_from_blob(blob)
    d = np.load(path)
    obs, act, first = d["obs"], d["label"], d["first"]
    out = os.path.join(os.path.dirname(path), "cpglab_" + os.path.basename(path))
    if os.path.exists(out):
        raise SystemExit(f"refusing to overwrite {out}")
    if "phi" in d.files:
        lab = labels_replay(obs, act, d["phi"], first, cpg)
        phi = d["phi"].astype(np.float32)
        kind = "replay (student CPG phase)"
    else:
        lab, phi, rhythm, _ = labels_hilbert(obs, act, first, cpg, blob["env_thr"])
        kind = f"hilbert (rhythmic {rhythm.mean():.1%})"
    np.savez_compressed(out, obs=obs, first=first, label17=lab, phi_lab=phi)
    print(f"{path} -> {out}: {kind}; |r| rms {np.sqrt((lab[..., :12] ** 2).mean()):.3f}")


if __name__ == "__main__":
    if sys.argv[1] == "fit":
        fit(sys.argv[2].split(","))
    else:
        for p in sys.argv[2:]:
            label(p)
