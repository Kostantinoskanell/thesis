"""L9b follow-up 3: L-B efference-copy gate on a DIFFERENT efference signal (weak-leg shift).

L9 phase 2c gated ThreshAdapt with the left/right mirror asymmetry of the walker's own joint
targets; that signal stayed in its clean range under the weak rear-left leg (gate closed on
<= 1.6 % of steps), so gated == ungated (+24.5 pts falls vs Frozen). Here two other signals
(both from the walker's own action = efference copy; action order FR, FL, RR, RL x hip/thigh/calf):
  fa  fore-aft asymmetry   : [a_FR - a_RR, a_FL - a_RL]                     (6-d)
  ld  leg deviation        : a_leg - mean over the 4 legs, hips of left legs sign-flipped (12-d)
Everything else is L9's `tag` variant (scripts/l9_variants.py ThreshAdaptWalker, unchanged):
EMA 2^-6 of the signal, g = |EMA| / clean RMS, closure c = clip((g - lo)/(hi - lo), 0, 1),
lo = clean 95th percentile, hi = 2 lo, update x (1 - c), reverse dth *= (1 - 2^-5 c).

usage:
  l9b_gate.py calib <ckpt> ...         clean selection-set calibration -> data/l9b_gate/<name>_gatecal.npz
  l9b_gate.py run --set S --spec NAME=CKPT ... --variant V ... [--shift JSON ...] --out F
     variants: '' (Frozen), 'ta' (L9 ThreshAdapt), 'tag' (L9 L/R gate), 'tagfa', 'tagld'
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from multiprocessing import get_context

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src")); sys.path.insert(0, os.path.join(ROOT, "scripts"))

import numpy as np

GDIR = os.path.join(ROOT, "data", "l9b_gate")
SIGN = np.ones(12)
SIGN[[3, 9]] = -1.0          # FL hip (3), RL hip (9): mirror to the right-leg convention


def sig_fa(a):
    return np.concatenate([a[:, 0:3] - a[:, 6:9], a[:, 3:6] - a[:, 9:12]], 1)


def sig_ld(a):
    m = (a * SIGN).reshape(-1, 4, 3)
    return (m - m.mean(1, keepdims=True)).reshape(-1, 12)


OBS2ACT = np.array([3, 4, 5, 0, 1, 2, 9, 10, 11, 6, 7, 8])    # qpos order FL,FR,RL,RR -> action order FR,FL,RR,RL


def sig_pe(a, obs):
    """EXPLORATORY (added after the pre-registered screening failed; not an efference copy but a
    reafference / servo-tracking error): previous target minus measured joint angle, per joint,
    as a leg deviation (12-d)."""
    e = 0.5 * obs[:, 33:45] - obs[:, 9:21][:, OBS2ACT]
    return sig_ld(e)


SIGNALS = {"fa": lambda a, o: sig_fa(a), "ld": lambda a, o: sig_ld(a), "pe": sig_pe}


def gatecal_path(ckpt, tag=""):
    return os.path.join(GDIR, os.path.splitext(os.path.basename(ckpt))[0] + f"_gatecal{tag}.npz")


def make_gated(pol, ckpt, signal):
    from l9_variants import ThreshAdaptWalker, calib_path

    calib = dict(np.load(calib_path(ckpt)))          # L9 ThreshAdapt calibration (read-only)
    gc = dict(np.load(gatecal_path(ckpt)))
    if signal == "pe":
        gc = dict(np.load(gatecal_path(ckpt, "_pe")))
    calib["gate_rms"], calib["gate_p95"] = gc[f"{signal}_rms"], gc[f"{signal}_p95"]
    fn = SIGNALS[signal]

    class Gated(ThreshAdaptWalker):
        def reset(self, n, mask=None):
            super().reset(n, mask)
            if mask is None or self.s.shape[1] != (12 if signal != 'fa' else 6):
                self.s = np.zeros((n, 12 if signal != 'fa' else 6))

        def act(self, obs):
            a = self.pol.act(obs)
            self.s += self.gate_beta * (fn(a, obs) - self.s)
            g = np.linalg.norm(self.s, axis=1) / self.g_scale
            c = np.clip((g - self.g_lo) / (self.g_hi - self.g_lo), 0.0, 1.0)
            m = (1.0 - c)[:, None]
            for l in self.layers:
                r = self.net.last_layer_rates[l]
                self.rbar[l] += self.alpha * (r - self.rbar[l])
                z = np.clip((self.rbar[l] - self.r_star[l]) / self.sigma[l], -self.z_clip, self.z_clip)
                self.dth[l] = np.clip((1.0 - self.lam) * self.dth[l] + self.eta * m * z, -self.dmax, self.dmax)
                self.dth[l] *= (1.0 - self.gate_rev * c)[:, None]
            self._set()
            al = getattr(self, "alive", np.ones(self.n, bool))
            self.log["closed"].append(float(c[al].mean()) if al.any() else 0.0)
            self.log["dth_abs"].append(float(np.mean([np.abs(self.dth[l][al]).mean() for l in self.layers])) if al.any() else 0.0)
            return a

    return Gated(pol, calib, gate=True)


def build(name, path, variant):
    from l9_walktest import build_policy
    if variant in ("tagfa", "tagld", "tagpe"):
        pol, _ = build_policy(name, path, "")
        return make_gated(pol, path, variant[3:])
    pol, _ = build_policy(name, path, variant)
    return pol


def job(args):
    name, path, set_name, shift_kw, variant = args
    from nmc.locomotion.l9b_protocol import SETS
    from nmc.locomotion.mujoco_walker import Shift, run_episodes
    pol = build(name, path, variant)
    t0 = time.time()
    res, _ = run_episodes(pol, SETS[set_name](), shift=Shift(**shift_kw) if shift_kw else None)
    out = dict(name=name, path=path, set=set_name, shift=shift_kw or {}, variant=variant, episodes=res,
               layer_rates=pol.rates(), layer_sizes=pol.sizes, T=pol.T, fc_dims=pol.fc_dims())
    if hasattr(pol, "extra_stats"):
        out["extra"] = pol.extra_stats()
    print(f"[{name}/{variant or 'frozen'}] {set_name} {shift_kw or 'none'}: falls {sum(e['fell'] for e in res)}/{len(res)} "
          f"closed {out.get('extra', {}).get('gate_closed_mean', 0):.3f} ({time.time()-t0:.0f}s)", flush=True)
    return out


def calib(ckpts, tag=""):
    from nmc.locomotion.l9_io import load_policy
    from nmc.locomotion.l9_protocol import selection_set
    from nmc.locomotion.mujoco_walker import SETTLE, run_episodes
    os.makedirs(GDIR, exist_ok=True)
    for ck in ckpts:
        out = gatecal_path(ck, tag)
        if os.path.exists(out):
            print("exists, skip", out); continue
        pol = load_policy(ck)

        class R:
            name, kind = pol.name, pol.kind

            def reset(self, n, mask=None):
                pol.reset(n, mask); self.s = {k: None for k in SIGNALS}; self.alive = np.ones(n, bool); self.t = 0
                self.g = {k: [] for k in SIGNALS}

            def on_dead(self, dead):
                pol.on_dead(dead); self.alive = ~dead

            def act(self, obs):
                a = pol.act(obs)
                for k, fn in SIGNALS.items():
                    x = fn(a, obs)
                    self.s[k] = x * 0 if self.s[k] is None else self.s[k]
                    self.s[k] += 2.0 ** -6 * (x - self.s[k])
                    if self.t >= SETTLE:
                        self.g[k].append(np.linalg.norm(self.s[k], axis=1)[self.alive])
                self.t += 1
                return a
        rec = R()
        res, _ = run_episodes(rec, selection_set())
        d = {}
        for k in SIGNALS:
            g = np.concatenate(rec.g[k])
            d[f"{k}_rms"] = np.sqrt((g ** 2).mean()); d[f"{k}_p95"] = np.percentile(g / d[f"{k}_rms"], 95)
        np.savez(out, **d)
        print(ck, {k: float(v) for k, v in d.items()}, "falls", sum(e["fell"] for e in res))


def main():
    if sys.argv[1] == "calib":
        return calib(sys.argv[2:])
    if sys.argv[1] == "calib_pe":          # exploratory signal; separate file, the frozen calibration is untouched
        return calib(sys.argv[2:], "_pe")
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("--set", required=True)
    ap.add_argument("--spec", action="append", required=True)
    ap.add_argument("--variant", action="append", required=True)
    ap.add_argument("--shift", action="append", default=None)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.workers > 8:
        raise SystemExit("at most 8 workers")
    if os.path.exists(a.out):
        raise SystemExit(f"refusing to overwrite {a.out}")
    shifts = [json.loads(s) for s in a.shift] if a.shift else [None]
    jobs = [(s.split("=", 1)[0], s.split("=", 1)[1], a.set, sh, v) for s in a.spec for v in a.variant for sh in shifts]
    with get_context("spawn").Pool(min(a.workers, len(jobs))) as pool:
        res = pool.map(job, jobs, chunksize=1)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(res, open(a.out, "w"))
    print("saved", a.out)


if __name__ == "__main__":
    main()
