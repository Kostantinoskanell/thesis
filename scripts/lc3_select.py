"""L-C3 calibration and screening (mechanical rules of archive/LC3_speed_tracking/preregistration.json).

  gain-ckpts : write the calibration-grid gain checkpoints of candidate S1 (lc2_s{k} seeing g * vx)
  calibrate  : results/calib/episodes.jsonl -> calibration.json
               * teacher forward-command scale s (pooled over nets): interpolate s where the teacher's in-stack
                 speed equals the original spiking walker's (c_snn) speed on the same calibration seeds;
               * S1 gain g_k per walker seed k: interpolate g where speed(lc2_s{k} with gain g) equals the teacher's
                 speed on net k's calibration seeds; writes assets/lc3/s1_gain/lc3_gain_s{k}.pt
  screen     : results/screen/episodes.jsonl -> choice.json (+ .sha256): the screening rule
  calib-specs / screen-specs : print the --spec arguments for scripts/lc3_run.py
Run: .venv/bin/python scripts/lc3_select.py gain-ckpts|calibrate|screen
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from lc3_core import D3, LC2_CKPT, gain_checkpoint, interp_to_target, speed, summarize  # noqa: E402

T_GRID = [0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 1.00]
G_GRID = [1.0, 1.1, 1.2, 1.3, 1.4, 1.5]
GAIN_GRID_CKPT = "assets/lc3/calib/lc2_s{k}_g{g:.2f}.pt"
S1_CKPT = "assets/lc3/s1_gain/lc3_gain_s{k}.pt"
S2A_CKPT = "assets/lc3/s2a_ppo_w2/lc3_ppo_w2_s{k}.pt"
S2B_CKPT = "assets/lc3/s2b_ppo_w1/lc3_ppo_w1_s{k}.pt"
S3_CKPT = "assets/lc3/s3_dagger_sw/lc3_dsw_s{k}.pt"
CANDIDATES = {"S1_gain": S1_CKPT, "S2a_ppo_w2": S2A_CKPT, "S2b_ppo_w1": S2B_CKPT, "S3_dagger_sw": S3_CKPT}
FALL_MARGIN_PTS = 1.0          # eligibility: screening fall % <= e_lc2 fall % + 1.0
SPEED_TIE = 0.005              # m/s
TEACHER_LEVEL = 0.010          # |speed - teacher speed| <= 0.01 m/s counts as "teacher-level" (reported)


def t_label(s):
    return f"t_s{s:.2f}"


def g_label(g):
    return f"e_g{g:.2f}"


def calib_specs():
    """--spec arguments for scripts/lc3_run.py on the calibration seeds."""
    sp = [f"{t_label(s)}=b_teacher,-,{s}" for s in T_GRID]
    sp.append("c_snn=c_snn,data/l9_final/t2c_sp_s{k}.pt,1.0")
    sp += [f"{g_label(g)}=c_snn,{GAIN_GRID_CKPT.replace('{g:.2f}', f'{g:.2f}')},1.0" for g in G_GRID]
    return sp


def screen_specs():
    """--spec arguments for scripts/lc3_run.py on the screening seeds (needs calibration.json)."""
    cal = json.load(open(os.path.join(D3, "calibration.json")))
    sp = ["b_teacher=b_teacher,-,1.0", "e_lc2=c_snn,data/lc2_final/lc2_s{k}.pt,1.0"]
    sp += [f"{c}=c_snn,{p},1.0" for c, p in CANDIDATES.items()]
    sp.append(f"g_tslow=b_teacher,-,{cal['teacher_scale']['s_star']}")
    return sp


def gain_ckpts():
    for k in range(3):
        for g in G_GRID:
            dst = os.path.join(ROOT, GAIN_GRID_CKPT.format(k=k, g=g))
            gain_checkpoint(LC2_CKPT.format(k=k), g, dst)
            print(dst)


def load(path):
    return [json.loads(l) for l in open(path)]


def calibrate(path=None):
    rows = load(path or os.path.join(D3, "results", "calib", "episodes.jsonl"))
    by = {}
    for r in rows:
        by.setdefault((r["arm"], r["net"]), []).append(r)
    pooled = lambda lab: [r for n in range(3) for r in by.get((lab, n), [])]
    out = {"frozen_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "n_rows": len(rows)}
    # teacher scale (pooled)
    target_c = speed(pooled("c_snn"))
    sp_t = [speed(pooled(t_label(s))) for s in T_GRID]
    s_star = interp_to_target(T_GRID, sp_t, target_c)
    out["teacher_scale"] = {"grid": T_GRID, "speed": sp_t, "target_c_snn_speed": target_c, "s_star": s_star,
                            "summary": {t_label(s): summarize(pooled(t_label(s))) for s in T_GRID},
                            "c_snn": summarize(pooled("c_snn"))}
    # S1 gain per seed k (net k)
    out["s1_gain"] = {}
    for k in range(3):
        tgt = speed(by[(t_label(1.0), k)])
        sp_g = [speed(by[(g_label(g), k)]) for g in G_GRID]
        g_star = interp_to_target(G_GRID, sp_g, tgt)
        dst = os.path.join(ROOT, S1_CKPT.format(k=k))
        gain_checkpoint(LC2_CKPT.format(k=k), g_star, dst)
        out["s1_gain"][k] = {"grid": G_GRID, "speed": sp_g, "target_teacher_speed": tgt, "g_star": g_star,
                             "ckpt": os.path.relpath(dst, ROOT),
                             "summary": {g_label(g): summarize(by[(g_label(g), k)]) for g in G_GRID}}
    json.dump(out, open(os.path.join(D3, "calibration.json"), "w"), indent=1)
    print(json.dumps({"s_star": s_star, "target_c": target_c, "teacher_speeds": [round(v, 4) for v in sp_t],
                      "g_star": {k: out["s1_gain"][k]["g_star"] for k in range(3)}}, indent=1))
    return out


def screen(path=None):
    rows = load(path or os.path.join(D3, "results", "screen", "episodes.jsonl"))
    by = {}
    for r in rows:
        by.setdefault(r["arm"], []).append(r)
    S = {a: summarize(R) for a, R in by.items()}
    ref_fall, t_speed = S["e_lc2"]["fall"], S["b_teacher"]["speed"]
    elig = {c: S[c]["fall"] <= ref_fall + FALL_MARGIN_PTS for c in CANDIDATES}
    dist = {c: abs(S[c]["speed"] - t_speed) for c in CANDIDATES}
    pool = [c for c in CANDIDATES if elig[c]]
    fallback = not pool
    if fallback:                                   # nobody eligible -> lowest screening fall rate (stop-rule fallback)
        best = min(CANDIDATES, key=lambda c: (S[c]["fall"], dist[c]))
    else:
        dmin = min(dist[c] for c in pool)
        tied = [c for c in pool if dist[c] <= dmin + SPEED_TIE]
        best = max(tied, key=lambda c: (S[c]["success"], -S[c]["walk_nj_step"]))
    cal = json.load(open(os.path.join(D3, "calibration.json")))
    choice = {"frozen_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
              "rule": f"eligible iff screening fall % <= e_lc2 fall % + {FALL_MARGIN_PTS}; among eligible minimise "
                      f"|speed - teacher speed|; ties within {SPEED_TIE} m/s -> higher screening success, then lower "
                      "walker nJ/step; none eligible -> lowest fall % (stop-rule fallback)",
              "screening_summary": S, "eligible": elig, "speed_distance_to_teacher": dist,
              "teacher_level_speed": {c: dist[c] <= TEACHER_LEVEL for c in CANDIDATES},
              "chosen": best, "fallback_used": fallback,
              "n_lc3_ckpt": CANDIDATES[best], "teacher_scale": cal["teacher_scale"]["s_star"],
              "s1_gain": {k: cal["s1_gain"][str(k)]["g_star"] for k in range(3)},
              "calibration_sha256": hashlib.sha256(open(os.path.join(D3, "calibration.json"), "rb").read()).hexdigest()}
    p = os.path.join(D3, "choice.json")
    if os.path.exists(p):
        raise SystemExit("choice.json exists; refusing to overwrite")
    json.dump(choice, open(p, "w"), indent=1)
    h = hashlib.sha256(open(p, "rb").read()).hexdigest()
    open(os.path.join(D3, "choice.sha256"), "w").write(f"{h}  choice.json\n")
    print(json.dumps({k: choice[k] for k in ("chosen", "fallback_used", "eligible", "speed_distance_to_teacher",
                                             "teacher_scale", "n_lc3_ckpt")}, indent=1), "\nsha256", h)
    return choice


if __name__ == "__main__":
    {"gain-ckpts": gain_ckpts, "calibrate": calibrate, "screen": screen,
     "calib-specs": lambda: print(" ".join(f"--spec {x}" for x in calib_specs())),
     "screen-specs": lambda: print(" ".join(f"--spec {x}" for x in screen_specs()))}[sys.argv[1]]()
