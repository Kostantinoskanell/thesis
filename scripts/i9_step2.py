"""I9 Step 2 analysis (CPU): per-step logs of scripts/i9_probe.py (tag i9s2_9101) -> why does S_star wobble in yaw?

1. Closed-loop table per driver (from the per-episode CSV): no-turn |yaw-rate error| (and its bias / fluctuation split),
   turn gain, planar error, falls. Drivers include the diagnostic interventions (hybrid joints from the teacher, dithered
   S_star, frozen scan input, yaw-command gain) and controls (p_mlp_ref with the same dither).
2. Yaw-rate spectrum (Welch) per driver in no-turn cells + gait (touch-down) frequency from the foot contacts.
3. Offline shadows on the SAME states (logged observations; S_star, p_mlp_ref and the teacher are stateless):
   per-joint action error S_star - teacher and p_mlp_ref - teacher on S_star-driven and teacher-driven states:
   RMS, mean, autocorrelation (lags 1..50 steps), spectrum; int8 vs float S_star.
4. Mechanism probes on the same states: action discontinuity (|a(x + delta) - a(x)| for tiny input perturbations),
   yaw-command and gyro sensitivities (finite differences on the raw observation), encoder / hidden spike flips
   between consecutive steps.

  python scripts/i9_step2.py --dir assets/t1_terrain/i9/s2 --tag i9s2_9101 --out archive/I9_yaw_wobble/step2
"""
from __future__ import annotations

import argparse
import json
import os
import sys

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")  # torch + scipy OpenMP runtimes (as scripts/av_runner.py)
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from nmc.fpga.dsnn_int import DSNNInt  # noqa: E402
from nmc.locomotion.terrain_students import load_student, load_teacher  # noqa: E402

torch.set_num_threads(4)
A = ROOT / "assets/t1_terrain"
S_PATH = A / "t1s_final/S_star_g1none_it150.pt"
P_PATH = A / "t1s_final/p_mlp_ref.pt"
T_PATH = A / "teacher/teacher_final.pt"
NOTURN = ["fwd03", "fwd06", "bwd06", "latp03"]
TURN = ["yawp05", "yawp10"]
JN = ["FL_hip", "FR_hip", "RL_hip", "RR_hip", "FL_thigh", "FR_thigh", "RL_thigh", "RR_thigh", "FL_calf", "FR_calf",
      "RL_calf", "RR_calf"]
GROUPS = {"hip abduction (0-3)": slice(0, 4), "thigh (4-7)": slice(4, 8), "calf (8-11)": slice(8, 12)}
DT = 0.02
COL = {"S_star": "#257de0", "teacher": "#f47230", "p_mlp_ref": "#00b894", "S_int8": "#7b61ff"}


def nets():
    S = load_student(str(S_PATH)); P = load_student(str(P_PATH)); T = load_teacher(str(T_PATH))
    return S, P, T


@torch.no_grad()
def act_s(S, obs):
    return S.step(S.normalize(obs), None)[0]


@torch.no_grad()
def act_t(T, obs):
    return T(obs)


def acf(x, L=50):
    """mean autocorrelation over episodes; x: list of 1-D arrays."""
    out = np.zeros(L + 1); n = 0
    for s in x:
        s = s - s.mean()
        v = (s * s).mean()
        if len(s) < 2 * L or v <= 0:
            continue
        out += np.array([1.0] + [(s[:-k] * s[k:]).mean() / v for k in range(1, L + 1)]); n += 1
    return out / max(n, 1)


def psd(x, nper=128):
    from scipy.signal import welch
    acc, n = None, 0
    for s in x:
        if len(s) < nper:
            continue
        f, p = welch(s - s.mean(), fs=1 / DT, nperseg=nper)
        acc = p if acc is None else acc + p; n += 1
    return f, acc / max(n, 1)


def segs(L, key, env_mask=None):
    """measured segments (t >= 2 s, alive, in window) of L[key] per logged episode."""
    m = L["meas"]
    out = []
    for i in range(m.shape[0]):
        if env_mask is not None and not env_mask[i]:
            continue
        idx = np.where(m[i])[0]
        if len(idx) < 50:
            continue
        # contiguous from the first measured step
        j = idx[0]; k = j
        while k + 1 < m.shape[1] and m[i, k + 1]:
            k += 1
        out.append((i, slice(j, k + 1)))
    return out


def touchdown_hz(L, env_mask):
    c = L["contact"].astype(bool)
    hz = []
    for i, sl in segs(L, "contact", env_mask):
        cc = c[i, sl]
        td = (cc[1:] & ~cc[:-1]).sum(0) / (len(cc) * DT)
        hz.append(td.mean())
    return float(np.mean(hz)) if hz else np.nan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--tag", default="i9s2_9101")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    D = Path(a.dir); out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    res = {}
    md = ["# I9 Step 2: per-step diagnosis of S_star's yaw wobble", "",
          f"Data: `assets/t1_terrain/i9/s2/` (tag `{a.tag}`; fresh terrain seed 9101, spawn seed 9201; flat + rough_04; "
          "16 episodes per (terrain, command), 8 of them logged per step; same spawns for every driver; eval env as T1C C1, "
          "heading command off). Script `scripts/i9_step2.py`.", ""]

    # ---------------------------------------------------------------- 1. closed-loop table
    df = pd.read_csv(D / "s2.csv")
    df = df[df.tag == a.tag]
    dm = df[df.n_meas > 0].copy()
    dm["bias"] = (dm.wz - dm.cmd_wz).abs()
    dm["fluct"] = (dm.err_wz - dm.bias).clip(lower=0)
    drivers = list(dict.fromkeys(df.arm))
    rng = np.random.default_rng(0)

    def ci(x, B=3000):
        x = np.asarray(x, float)
        bm = x[rng.integers(0, len(x), (B, len(x)))].mean(1)
        return np.percentile(bm, [2.5, 97.5])

    md += ["## 1. Closed loop, per driver (flat + rough_04 pooled; 16 episodes per cell)", "",
           "no-turn = fwd03, fwd06, bwd06, latp03 (128 episodes); turn gain = mean achieved / commanded yaw rate for "
           "yawp05 and yawp10. err = mean |wz - c| (rad/s) with a 95 % episode-bootstrap CI.", "",
           "| driver | what it tests | no-turn err [95 % CI] | bias | fluct | turn gain +0.5 | turn gain +1.0 | "
           "planar err (all) | falls |", "|---|---|---|---|---|---|---|---|---|"]
    what = {"S_star": "baseline (float)", "teacher": "MLP teacher", "p_mlp_ref": "MLP student, same data",
            "S_int8": "S_star in true int8 (dsnn_int)", "S_hyb_hipab": "hip-abduction outputs from the teacher",
            "S_hyb_legs": "thigh + calf outputs from the teacher", "S_dither": "mean of 16 input-dithered copies (sigma 0.1)",
            "mlp_dither": "control: same dither on p_mlp_ref", "S_scanfreeze": "scan input frozen after 2 s",
            "S_cmdgain13": "yaw command input x 1.3"}
    tab = {}
    for d in drivers:
        g = dm[dm.arm == d]
        nt = g[g.cmd.isin(NOTURN)]
        c = ci(nt.err_wz)
        gp5 = g[g.cmd == "yawp05"].wz.mean() / 0.5
        gp10 = g[g.cmd == "yawp10"].wz.mean() / 1.0
        tab[d] = dict(err=nt.err_wz.mean(), ci=list(c), bias=nt.bias.mean(), fluct=nt.fluct.mean(), g05=gp5, g10=gp10,
                      exy=g.err_vxy.mean(), falls=int(df[df.arm == d].fall.sum()), n=int(len(df[df.arm == d])))
        md.append(f"| {d} | {what.get(d, '')} | {tab[d]['err']:.3f} [{c[0]:.3f}, {c[1]:.3f}] | {tab[d]['bias']:.3f} | "
                  f"{tab[d]['fluct']:.3f} | {gp5:.2f} | {gp10:.2f} | {tab[d]['exy']:.3f} | {tab[d]['falls']}/{tab[d]['n']} |")
    res["closed_loop"] = tab
    md.append("")

    # ---------------------------------------------------------------- 2. spectra + gait frequency
    logs = {}
    for d in drivers:
        p = D / "steps" / f"{a.tag}_{d}.npz"
        if p.exists():
            z = np.load(p, allow_pickle=False)
            logs[d] = {k: z[k] for k in z.files}
    md += ["## 2. Yaw-rate spectrum and gait frequency (no-turn cells, logged episodes)", "",
           "Band power of (wz - command) from Welch spectra (rad^2/s^2); gait = mean touch-down rate per foot (Hz). "
           "RMS = sqrt(total power).", "",
           "| driver | gait Hz | RMS wz err | < 0.5 Hz | 0.5-1.5 Hz | 1.5-2.5 Hz | 2.5-4 Hz | > 4 Hz | peak Hz |",
           "|---|---|---|---|---|---|---|---|---|"]
    spec = {}
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    for d, L in logs.items():
        nt = np.isin(L["cmd_name"], NOTURN)
        S_ = segs(L, "ang_b", nt)
        x = [L["ang_b"][i, sl, 2] - L["cmd"][i, 2] for i, sl in S_]
        f, p = psd(x)
        df_ = f[1] - f[0]
        bands = [(0, 0.5), (0.5, 1.5), (1.5, 2.5), (2.5, 4), (4, 26)]
        bp = [float(p[(f >= lo) & (f < hi)].sum() * df_) for lo, hi in bands]
        gh = touchdown_hz(L, nt)
        spec[d] = dict(f=f.tolist(), p=p.tolist(), bands=bp, gait_hz=gh, peak=float(f[1:][np.argmax(p[1:])]))
        md.append(f"| {d} | {gh:.2f} | {np.sqrt(sum(bp)):.3f} | " + " | ".join(f"{b:.5f}" for b in bp) +
                  f" | {spec[d]['peak']:.2f} |")
        if d in ("S_star", "teacher", "p_mlp_ref", "S_int8", "S_dither", "S_hyb_hipab"):
            ax[0].semilogy(f, p, label=d, lw=2 if d in COL else 1.2, color=COL.get(d))
    ax[0].set_xlabel("Hz"); ax[0].set_ylabel("PSD of wz - cmd (rad²/s² / Hz)"); ax[0].set_xlim(0, 10)
    ax[0].set_title("yaw-rate error spectrum, no-turn cells (flat + rough_04)", fontsize=10)
    ax[0].legend(fontsize=8, frameon=False); ax[0].grid(alpha=0.25)
    res["spectra"] = {k: {kk: vv for kk, vv in v.items() if kk not in ("f", "p")} for k, v in spec.items()}
    md.append("")

    # ---------------------------------------------------------------- 3. shadows on the same states
    S, P, T = nets()
    SI = DSNNInt(S)
    md += ["## 3. Action error on the same states (offline shadows from the logged observations)", "",
           "e_S = a(S_star) - a(teacher), e_P = a(p_mlp_ref) - a(teacher), e_I = a(S_int8) - a(S_star), on the states "
           "visited by the driver named in the first column; no-turn cells; measured steps only. "
           "rms / mean in action units (x 0.25 rad joint-target offset); acf1 / acf10 = mean autocorrelation of the error "
           "at lag 1 / 10 steps (20 / 200 ms); tau = first lag where acf < 1/e.", ""]
    shadow = {}
    for drv in ("S_star", "teacher"):
        L = logs.get(drv)
        if L is None:
            continue
        nt = np.isin(L["cmd_name"], NOTURN)
        S_ = segs(L, "obs", nt)
        # sanity: offline S_star == logged raw action when S_star drives
        eS, eP, eI, aS_all, aT_all = [], [], [], [], []
        san = []
        for i, sl in S_:
            o = torch.from_numpy(L["obs"][i, sl].astype(np.float32))
            aS = act_s(S, o).numpy(); aP = act_s(P, o).numpy(); aT = act_t(T, o).numpy()
            aI = SI.act(o).numpy()
            if drv == "S_star":
                san.append((np.abs(aS - L["raw"][i, sl]).max(), np.abs(aS - L["raw"][i, sl]).mean()))
            eS.append(aS - aT); eP.append(aP - aT); eI.append(aI - aS); aS_all.append(aS); aT_all.append(aT)
        rows = []
        for name, E in (("S_star - teacher", eS), ("p_mlp_ref - teacher", eP), ("S_int8 - S_star", eI)):
            cat = np.concatenate(E)
            r = dict(rms=np.sqrt((cat ** 2).mean(0)).tolist(), mean=cat.mean(0).tolist())
            r["acf"] = [acf([e[:, j] for e in E]).tolist() for j in range(12)]
            r["tau"] = [int(np.argmax(np.array(r["acf"][j]) < 1 / np.e)) for j in range(12)]
            fq, pj = zip(*[psd([e[:, j] for e in E]) for j in range(12)])
            r["psd"] = [p_.tolist() for p_ in pj]; r["f"] = fq[0].tolist()
            rows.append((name, r))
        san_max = max(x[0] for x in san) if san else None
        san_mean = float(np.mean([x[1] for x in san])) if san else None
        shadow[drv] = dict(rows=rows, sanity_max_abs=san_max, sanity_mean_abs=san_mean,
                           act_std_teacher=np.concatenate(aT_all).std(0).tolist(),
                           act_std_S=np.concatenate(aS_all).std(0).tolist())
        md += [f"**States of {drv}** (" + (f"check: offline CPU S_star vs the logged GPU action: mean |diff| {san_mean:.1e}, "
                                            f"max {san_max:.2e}; the max is single spike flips from float rounding"
                                            if san else "teacher-driven") + ")", "",
               "| error | joint group | rms | rms / teacher action SD | mean | acf1 | acf10 | tau (steps) |",
               "|---|---|---|---|---|---|---|---|"]
        tsd = np.concatenate(aT_all).std(0)
        for name, r in rows:
            for gname, gs in GROUPS.items():
                j = range(12)[gs]
                md.append(f"| {name} | {gname} | {np.mean([r['rms'][k] for k in j]):.3f} | "
                          f"{np.mean([r['rms'][k] / tsd[k] for k in j]):.2f} | "
                          f"{np.mean([r['mean'][k] for k in j]):+.3f} | {np.mean([r['acf'][k][1] for k in j]):.2f} | "
                          f"{np.mean([r['acf'][k][10] for k in j]):.2f} | {np.mean([r['tau'][k] for k in j]):.1f} |")
        md.append("")
    res["shadow_summary"] = {d: {n: {k: v for k, v in r.items() if k in ("rms", "mean", "tau")} for n, r in s["rows"]}
                             for d, s in shadow.items()}
    if "S_star" in shadow:
        rows = dict(shadow["S_star"]["rows"])
        for lab, key, c in (("S_star - teacher", "S_star - teacher", COL["S_star"]),
                            ("p_mlp_ref - teacher", "p_mlp_ref - teacher", COL["p_mlp_ref"])):
            r = rows[key]
            ax[1].plot(np.mean([r["acf"][k] for k in range(4)], 0), color=c, lw=2, label=f"{lab}, hip abduction")
            ax[1].plot(np.mean([r["acf"][k] for k in range(4, 12)], 0), color=c, lw=1.2, ls="--",
                       label=f"{lab}, thigh + calf")
        ax[1].axhline(0, color="gray", lw=0.8)
        ax[1].set_xlabel("lag (control steps, 20 ms)"); ax[1].set_ylabel("autocorrelation")
        ax[1].set_title("action error autocorrelation on S_star's states", fontsize=10)
        ax[1].legend(fontsize=7, frameon=False); ax[1].grid(alpha=0.25)
    fig.tight_layout(); fig.savefig(str(out) + "_spectrum_acf.png", dpi=130); plt.close(fig)

    # ---------------------------------------------------------------- 4. mechanism probes on S_star's states
    L = logs["S_star"]
    nt = np.isin(L["cmd_name"], NOTURN)
    obs_all = np.concatenate([L["obs"][i, sl] for i, sl in segs(L, "obs", nt)]).astype(np.float32)
    sub = torch.from_numpy(obs_all[np.random.default_rng(1).choice(len(obs_all), min(6000, len(obs_all)), replace=False)])
    g = torch.Generator().manual_seed(0)
    probes = {}
    with torch.no_grad():
        # (a) discontinuity: tiny perturbations of the normalised input
        for eps in (0.003, 0.01, 0.03):
            row = {}
            for nm, net in (("S_star", S), ("p_mlp_ref", P)):
                x = net.normalize(sub)
                n = eps * torch.randn(x.shape, generator=g)
                d = (net.step(x + n, None)[0] - net.step(x, None)[0]).abs().mean(0).numpy()
                row[nm] = d.tolist()
            probes[f"jitter_{eps}"] = row
        # (b) command / gyro sensitivities on raw obs (finite differences)
        def sens(fn, k, h):
            op, om = sub.clone(), sub.clone()
            op[:, k] += h; om[:, k] -= h
            return ((fn(op) - fn(om)) / (2 * h)).numpy()
        fns = {"S_star": lambda o: act_s(S, o), "p_mlp_ref": lambda o: act_s(P, o), "teacher": lambda o: act_t(T, o),
               "S_int8": lambda o: SI.act(o)}
        for k, nm, h in ((11, "dcmd_wz", 0.1), (5, "dgyro_z", 0.1)):
            sv = {a_: sens(f_, k, h) for a_, f_ in fns.items()}
            probes[nm] = {a_: dict(mean=v.mean(0).tolist(), mean_abs=np.abs(v).mean(0).tolist()) for a_, v in sv.items()}
            # agreement of S_star's sensitivity direction with the teacher's
            vt = sv["teacher"].mean(0)
            probes[nm]["cos_with_teacher"] = {a_: float(np.dot(v.mean(0), vt) / (np.linalg.norm(v.mean(0)) * np.linalg.norm(vt)))
                                              for a_, v in sv.items()}
            probes[nm]["norm_ratio_to_teacher"] = {a_: float(np.linalg.norm(v.mean(0)) / np.linalg.norm(vt))
                                                   for a_, v in sv.items()}
        # (c) spike flips between consecutive steps (encoder and hidden), and per-step changes of the action
        seg0 = segs(L, "obs", nt)
        flips = {"enc": [], "h1": [], "h2": [], "h3": []}
        dA = {"S_star": [], "teacher": [], "p_mlp_ref": []}
        net = S.net
        for i, sl in seg0[:24]:
            o = torch.from_numpy(L["obs"][i, sl].astype(np.float32))
            x = S.normalize(o)
            st = net.zero_state(x.shape[0], "cpu")
            # replicate DirectSNN.step to get per-tick spikes
            i_enc = net.enc.current(x[:, net.proprio_dim:]); i_p = net.fuse_p(x[:, :net.proprio_dim])
            pat = {k: [] for k in flips}
            for _t in range(net.T):
                s_e = net.enc.tick(i_enc, st, "e_"); pat["enc"].append(s_e)
                cur = net.layers[0].current(s_e) + i_p
                for kk, Lr in enumerate(net.layers):
                    if kk > 0:
                        cur = Lr.current(s)
                    s = Lr.tick(cur, st, f"h{kk}_"); pat[f"h{kk + 1}"].append(s)
            for kk in flips:
                v = torch.cat(pat[kk], 1)
                flips[kk].append(float((v[1:] != v[:-1]).float().mean()))
            for nm, f_ in (("S_star", fns["S_star"]), ("teacher", fns["teacher"]), ("p_mlp_ref", fns["p_mlp_ref"])):
                aa = f_(o).numpy()
                dA[nm].append(np.abs(np.diff(aa, axis=0)).mean(0))
        probes["spike_flip_frac_per_step"] = {k: float(np.mean(v)) for k, v in flips.items()}
        probes["mean_abs_step_change"] = {k: np.mean(v, 0).tolist() for k, v in dA.items()}
    res["probes"] = probes
    md += ["## 4. Mechanism probes (S_star's own states, no-turn cells)", "",
           "**Discontinuity**: mean |a(x + delta) - a(x)| per joint group for Gaussian perturbations of the normalised input "
           "(an MLP is Lipschitz, so its change scales with delta; a T = 2 threshold network jumps).", "",
           "| delta | net | hip abduction | thigh | calf |", "|---|---|---|---|---|"]
    for eps in (0.003, 0.01, 0.03):
        for nm in ("S_star", "p_mlp_ref"):
            v = np.array(probes[f"jitter_{eps}"][nm])
            md.append(f"| {eps} | {nm} | {v[0:4].mean():.4f} | {v[4:8].mean():.4f} | {v[8:12].mean():.4f} |")
    md += ["", "**Per-step action change** mean |a_t - a_{t-1}| along the trajectory (same states):", "",
           "| net | hip abduction | thigh | calf |", "|---|---|---|---|"]
    for nm, v in probes["mean_abs_step_change"].items():
        v = np.array(v)
        md.append(f"| {nm} | {v[0:4].mean():.4f} | {v[4:8].mean():.4f} | {v[8:12].mean():.4f} |")
    md += ["", "**Sensitivity to the yaw-rate command (obs 11) and to the gyro z (obs 5)** on the same states: "
           "norm of the mean Jacobian column relative to the teacher's, and its cosine with the teacher's.", "",
           "| input | net | norm / teacher | cosine with teacher | hip-abduction mean d a / d input (FL, FR, RL, RR) |",
           "|---|---|---|---|---|"]
    for k in ("dcmd_wz", "dgyro_z"):
        for nm in ("teacher", "p_mlp_ref", "S_star", "S_int8"):
            mv = np.array(probes[k][nm]["mean"])
            md.append(f"| {k[1:]} | {nm} | {probes[k]['norm_ratio_to_teacher'][nm]:.2f} | "
                      f"{probes[k]['cos_with_teacher'][nm]:.2f} | " + ", ".join(f"{x:+.3f}" for x in mv[:4]) + " |")
    md += ["", "**Spike flips**: fraction of (neuron, tick) spike states that change between consecutive control steps: " +
           ", ".join(f"{k} {v:.3f}" for k, v in probes["spike_flip_frac_per_step"].items()), ""]
    (Path(str(out) + "_results.md")).write_text("\n".join(md) + "\n", encoding="utf-8")
    json.dump(res, open(str(out) + "_results.json", "w"), indent=1, default=float)

    # ---------------------------------------------------------------- figure: closed-loop interventions
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    ds = [d for d in drivers]
    y = np.arange(len(ds))
    ax[0].barh(y, [tab[d]["bias"] for d in ds], color="#257de0", label="bias")
    ax[0].barh(y, [tab[d]["fluct"] for d in ds], left=[tab[d]["bias"] for d in ds], color="#257de0", alpha=0.4,
               label="fluctuation")
    ax[0].errorbar([tab[d]["err"] for d in ds], y, xerr=np.array([[tab[d]["err"] - tab[d]["ci"][0],
                    tab[d]["ci"][1] - tab[d]["err"]] for d in ds]).T, fmt="none", ecolor="black", lw=1)
    tt = tab["teacher"]["err"]
    ax[0].axvline(1.5 * tt, color="#f47230", ls="--", lw=1, label="1.5 x teacher")
    ax[0].set_yticks(y, ds); ax[0].invert_yaxis(); ax[0].set_xlabel("no-turn |yaw-rate error| (rad/s)")
    ax[0].legend(fontsize=8, frameon=True, loc="lower right"); ax[0].grid(axis="x", alpha=0.25)
    ax[0].set_title("closed loop, flat + rough_04 (seed 9101)", fontsize=10)
    ax[1].barh(y - 0.2, [tab[d]["g05"] for d in ds], 0.38, color="#257de0", label="+0.5 rad/s")
    ax[1].barh(y + 0.2, [tab[d]["g10"] for d in ds], 0.38, color="#257de0", alpha=0.45, label="+1.0 rad/s")
    ax[1].axvline(1.0, color="gray", ls="--", lw=1)
    ax[1].set_yticks(y, ds); ax[1].invert_yaxis(); ax[1].set_xlabel("turn gain (achieved / commanded)")
    ax[1].legend(fontsize=8, frameon=False); ax[1].grid(axis="x", alpha=0.25)
    for a_ in ax:
        a_.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(str(out) + "_interventions.png", dpi=130); plt.close(fig)
    print("\n".join(md))


if __name__ == "__main__":
    main()
