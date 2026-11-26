"""L-A: fit the trot CPG prior to the MLP teacher's gait and build the BC dataset.

Input : data/la_teacher.npz (la_collect.py --mode teacher: obs, act, done; (S, E, .)).
Steps : (1) teacher gait phase = Hilbert phase of the diagonal calf-angle difference
        (cpg.hilbert_phase); gait frequency = smoothed d(phase)/dt;
        (2) least-squares fit of the command-modulated Fourier waveform per joint and of
        f0(c) (cpg.fit_cpg); (3) labels for every teacher sample, relative to the teacher's
        own phase: alpha* = per-leg LS amplitude (centred 25-step running sums),
        df* = f_hat - f0(c), r* = a_T - nominal(phi, c, alpha*).
Output: data/la_cpg.pt (CPG), data/la_bc.npz (obs, phi, label, mask; step-major),
        archive/LA_cpg_residual/cpg_fit.json (variance explained, frequencies).
Run (repo root): python scripts/la_fit_cpg.py
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import torch
from scipy.ndimage import uniform_filter1d

from nmc.locomotion.cpg import TrotCPG, fit_cpg, hilbert_phase, save_cpg
from nmc.locomotion.cpg_residual import encode_label

OUT = ROOT / "archive" / "LA_cpg_residual"
DT = 0.02


def main(K=3):
    OUT.mkdir(parents=True, exist_ok=True)
    d = np.load(ROOT / "data" / "la_teacher.npz")
    obs, act, done = d["obs"], d["act"], d["done"]
    S, E, _ = obs.shape
    q = obs[..., 12:24]
    cmd = obs[..., 9:12]
    phase, env, valid = hilbert_phase(q, done)
    # gait frequency from the unwrapped phase (segment-wise; resets break continuity)
    freq = np.zeros((S, E), np.float32)
    for e in range(E):
        cuts = np.flatnonzero(done[:, e]) + 1
        bounds = [0, *cuts.tolist(), S]
        for a, b in zip(bounds[:-1], bounds[1:]):
            if b - a < 30:
                continue
            un = np.unwrap(phase[a:b, e].astype(np.float64))
            f = np.gradient(un) / (2 * math.pi * DT)
            freq[a:b, e] = uniform_filter1d(f, 15)
    # samples with a clear rhythm
    env_thr = np.percentile(env[valid], 10)
    mask = valid & (env > env_thr) & (freq > 0.5) & (freq < 4.5)
    print(f"samples {S*E}, valid {valid.mean():.1%}, used for fit {mask.mean():.1%}; "
          f"envelope threshold {env_thr:.3f}")
    N = S * E
    flat = lambda x: x.reshape(N, *x.shape[2:])
    cpg = fit_cpg(flat(phase), flat(cmd), flat(act), flat(mask), K=K, freq=flat(freq))

    # --- labels relative to the teacher's own phase --------------------------------
    ph_t = torch.as_tensor(flat(phase)); c_t = torch.as_tensor(flat(cmd)); a_t = torch.as_tensor(flat(act))
    m, o = cpg.components(ph_t, c_t)
    num = torch.zeros(N, 4); den = torch.zeros(N, 4)
    num.index_add_(1, cpg.leg, (a_t - m) * o); den.index_add_(1, cpg.leg, o * o)
    num = uniform_filter1d(num.numpy().reshape(S, E, 4), 25, axis=0)
    den = uniform_filter1d(den.numpy().reshape(S, E, 4), 25, axis=0)
    reg = 0.05 * den.mean()
    alpha = np.clip((num + reg) / (den + reg), 0.2, 1.6).astype(np.float32)
    alpha_t = torch.as_tensor(alpha.reshape(N, 4))
    nom1 = cpg.nominal(ph_t, c_t)
    nomA = cpg.nominal(ph_t, c_t, alpha_t)
    f0 = cpg.freq(c_t).numpy()
    df = np.clip(flat(freq) - f0, -1.5, 1.5).astype(np.float32)
    r = a_t - nomA
    label = encode_label(r, torch.as_tensor(df), alpha_t).numpy().reshape(S, E, 17)
    mk = flat(mask)

    def r2(pred):
        res = ((a_t[mk] - pred[mk]) ** 2).sum(0); tot = ((a_t[mk] - a_t[mk].mean(0)) ** 2).sum(0)
        return (1 - res / tot).numpy()

    fam = {}
    cc = flat(cmd)
    fams = {"forward (vx>0.3, |vy|,|wz|<0.15)": (cc[:, 0] > 0.3) & (np.abs(cc[:, 1]) < 0.15) & (np.abs(cc[:, 2]) < 0.15),
            "backward (vx<-0.2)": (cc[:, 0] < -0.2) & (np.abs(cc[:, 1]) < 0.15) & (np.abs(cc[:, 2]) < 0.15),
            "lateral (|vy|>0.2)": (np.abs(cc[:, 1]) > 0.2) & (np.abs(cc[:, 2]) < 0.15),
            "turning (|wz|>0.4)": np.abs(cc[:, 2]) > 0.4}
    for nm, sel in fams.items():
        s = sel & mk
        fam[nm] = dict(n=int(s.sum()), freq_mean=float(flat(freq)[s].mean()),
                       r_std_over_a_std=float(r[s].std(0).mean() / a_t[s].std(0).mean()),
                       r_rms=float(np.sqrt((r[s].numpy() ** 2).mean())),
                       a_rms_about_mean=float(np.sqrt(((a_t[s] - a_t[s].mean(0)) ** 2).mean())))
    info = dict(K=K, n_samples=int(N), n_fit=int(mk.sum()),
                r2_nominal_alpha1=r2(nom1).tolist(), r2_nominal_alpha_star=r2(nomA).tolist(),
                r2_nominal_alpha1_mean=float(r2(nom1).mean()), r2_nominal_alpha_star_mean=float(r2(nomA).mean()),
                residual_rms=float(np.sqrt((r[mk].numpy() ** 2).mean())),
                action_rms=float(np.sqrt((a_t[mk].numpy() ** 2).mean())),
                action_rms_about_mean=float(np.sqrt(((a_t[mk] - a_t[mk].mean(0)).numpy() ** 2).mean())),
                freq_mean=float(flat(freq)[mk].mean()), freq_std=float(flat(freq)[mk].std()),
                f0_coeffs=dict(zip(["1", "vx", "vy", "wz", "|vx|", "|vy|", "|wz|"], cpg.wf.tolist())),
                df_label_std=float(df[mk].std()), alpha_label_mean=float(alpha_t[mk].mean()),
                alpha_label_std=float(alpha_t[mk].std()), families=fam,
                f0_at_test_cmds={str(c): float(cpg.freq(torch.tensor([c], dtype=torch.float32))[0])
                                 for c in [[0.5, 0, 0], [1.0, 0, 0], [0.3, 0.3, 0], [0.5, 0, 0.6], [-0.4, 0, 0]]})
    print(json.dumps({k: v for k, v in info.items() if not isinstance(v, list)}, indent=1))
    (OUT / "cpg_fit.json").write_text(json.dumps(info, indent=1))
    save_cpg(cpg, str(ROOT / "data" / "la_cpg.pt"), **{k: v for k, v in info.items() if k != "families"})
    np.savez(ROOT / "data" / "la_bc.npz", obs=obs, phi=phase.astype(np.float32), label=label,
             mask=mask, done=done, act=act)
    print("wrote data/la_cpg.pt, data/la_bc.npz")


if __name__ == "__main__":
    main()
