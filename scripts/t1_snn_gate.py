"""T1 binding SNN stop rule (PLAN §7.2) -- CPU parts of a decision point.

  --stage export : students/s0/ckpt.pt -> students/s0/gate/<arm>_s0_it<N>.pt (all arms) and print the
                   t1_eval command for the quick Isaac screening (4 cells x 16 eps, num-rows 1, record 16).
  --stage judge  : (a) student-control falls / student episode endings over the last 50 iterations (log.csv);
                   (b) quick-screening success per cell (>= 0.75 on flat, rough_04, slope_up_20, stairs_up_10);
                   progress numbers (forward distance vs commanded, t_cross); MSE vs the MLP control (info);
                   video gate material: for every SNN arm and its MLP control, cells x {first, minprog}:
                   GIF (t1_render) + gait diagram / contact strip (t1_gait) -> gif_index_<tag>.csv.
                   Writes <out>/gate_<tag>.md + .json. The VIDEO VERDICT is written by hand after looking.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
PY = sys.executable
CELLS = ("flat", "rough_04", "slope_up_20", "stairs_up_10")
PAIRS = (("p_snn", "p_mlp"), ("b_snn", "b_mlp"))
ARMS = ("p_snn", "p_mlp", "b_snn", "b_mlp", "b_gru")


def export(a):
    import torch
    from nmc.locomotion.terrain_students import TerrainStudent, save_student
    blob = torch.load(os.path.join(a.sdir, "ckpt.pt"), map_location="cpu", weights_only=False)
    it = blob["iteration"]
    os.makedirs(os.path.join(a.sdir, "gate"), exist_ok=True)
    specs = []
    for arm in blob["arms"]:
        s = TerrainStudent(arm)
        s.load_state_dict(blob["state_dict"][arm])
        p = os.path.join(a.sdir, "gate", f"{arm}_s{a.seed}_it{it}.pt")
        save_student(p, s, {"iteration": it, "seed": a.seed})
        specs.append(f"{arm}={arm}:" + os.path.abspath(p).replace("\\", "/"))
    print(f"[t1_snn_gate] exported iteration {it}")
    print("ARMS_SPEC=" + ",".join(specs))
    return it


def judge(a):
    out = a.out
    os.makedirs(out, exist_ok=True)
    log = list(csv.DictReader(open(os.path.join(a.sdir, "log.csv"))))
    last_it = a.at_iter if a.at_iter else max(int(r["iter"]) for r in log)
    log = [r for r in log if int(r["iter"]) < last_it]  # rows up to the exported checkpoint (iteration count)
    res = {"tag": a.tag, "last_iter": last_it, "arms": {}}
    for arm in ARMS:
        rs = [r for r in log if r["arm"] == arm and int(r["iter"]) > last_it - 50]
        fs, es = sum(int(r["falls_student"]) for r in rs), sum(int(r["eps_student"]) for r in rs)
        res["arms"][arm] = dict(sf=fs, se=es, sf_ratio=(fs / es if es else float("nan")),
                                mse_last50=float(np.nanmean([float(r["mse"]) for r in rs])),
                                act_last50=float(np.nanmean([float(r["act"]) for r in rs])),
                                beta_last=float(rs[-1]["beta"]) if rs else None)
    ev = [r for r in csv.DictReader(open(a.eval_csv)) if r["tag"] == a.tag]
    by = defaultdict(list)
    for r in ev:
        by[(r["arm"], r["cell"])].append(r)
    for arm in ARMS:
        cells = {}
        for c in CELLS:
            rs = by.get((arm, c), [])
            if not rs:
                continue
            tc = [float(r["t_cross"]) for r in rs if float(r["t_cross"]) > 0]
            cells[c] = dict(n=len(rs), success=float(np.mean([int(r["success"]) for r in rs])),
                            falls=sum(int(r["fall"]) for r in rs),
                            fwd_mean=float(np.mean([float(r["max_prog"]) for r in rs])),
                            fwd_min=float(np.min([float(r["max_prog"]) for r in rs])),
                            t_cross_median=(float(np.median(tc)) if tc else None))
        A = res["arms"][arm]
        A["cells"] = cells
        A["a_falls_ok"] = bool(A["sf_ratio"] <= 0.20) if A["se"] else False
        A["b_screen_ok"] = bool(cells) and all(cells.get(c, {}).get("success", 0) >= 0.75 for c in CELLS)
        A["numbers_pass"] = A["a_falls_ok"] and A["b_screen_ok"]
    for s_arm, m_arm in PAIRS:
        res["arms"][s_arm]["mse_vs_mlp"] = (res["arms"][s_arm]["mse_last50"], res["arms"][m_arm]["mse_last50"])
    # ---- video-gate material
    if a.no_clips:
        prev = json.load(open(os.path.join(out, f"gate_{a.tag}.json")))
        gait_prev = prev.get("clips", [])
    jobs = []
    index = []
    gdir = os.path.join(out, "clips")
    os.makedirs(gdir, exist_ok=True)
    for s_arm, m_arm in PAIRS:
        for arm in (s_arm, m_arm):
            traj = os.path.join(a.traj_dir, f"{a.tag}_{arm}.npz")
            for c in CELLS:
                for pick in ("first", "minprog"):
                    base = os.path.join(gdir, f"{a.tag}_{arm}_{c}_{pick}")
                    jobs.append(([PY, os.path.join(HERE, "t1_render.py"), "--tiles", a.tiles, "--panel",
                                  f"{traj}:{c}:0:{arm}", "--pick", pick, "--out", base + ".gif", "--w", "360", "--h",
                                  "270", "--stride", "5"],
                                 [PY, os.path.join(HERE, "t1_gait.py"), "--tiles", a.tiles, "--traj", traj, "--cell", c,
                                  "--pick", pick, "--label", arm, "--out", base + "_gait"]))
                    index.append((os.path.basename(base) + ".gif", arm, c, pick,
                                  "first recorded episode" if pick == "first" else "lowest forward progress among recorded"))

    def run(j):
        r1 = subprocess.run(j[0], capture_output=True, text=True)
        r2 = subprocess.run(j[1], capture_output=True, text=True)
        met = json.loads(r2.stdout.strip().splitlines()[-1]) if r2.returncode == 0 else {"error": r2.stderr[-300:]}
        return r1.returncode, met

    gait = []
    if a.no_clips:
        jobs, gait = [], gait_prev
        index = []
    with ThreadPoolExecutor(a.workers) as ex:
        for (rc, met), ix in zip(ex.map(run, jobs), index):
            gait.append(dict(zip(("gif", "arm", "cell", "pick", "rule"), ix), render_rc=rc, **met))
    with open(os.path.join(out, f"gif_index_{a.tag}.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["gif", "arm", "cell", "pick", "rule", "forward_m", "commanded_m", "t_cross", "mean_speed",
                    "base_h_median", "diag_agree", "lateral_agree", "stance_slip_ms", "success", "fall"])
        for g in gait:
            w.writerow([g["gif"], g["arm"], g["cell"], g["pick"], g["rule"]] +
                       [g.get(k) for k in ("forward_m", "commanded_m", "t_cross", "mean_speed", "base_h_median",
                                           "diag_agree", "lateral_agree", "stance_slip_ms", "success", "fall")])
    res["clips"] = gait
    json.dump(res, open(os.path.join(out, f"gate_{a.tag}.json"), "w"), indent=1, default=str)
    L = [f"# SNN stop-rule check `{a.tag}` (DAgger iteration {last_it}, seed {a.seed})", "",
         "| arm | sf/se last 50 it | (a) ≤ 20 % | " + " | ".join(f"{c} succ (fwd m, t_cross)" for c in CELLS) +
         " | (b) all ≥ 0.75 | numbers pass | MSE last 50 |", "|" + "---|" * (6 + len(CELLS))]
    for arm in ARMS:
        A = res["arms"][arm]
        cs = " | ".join(f"{A['cells'][c]['success']:.2f} ({A['cells'][c]['fwd_mean']:.2f}, "
                        f"{A['cells'][c]['t_cross_median']})" if c in A["cells"] else "–" for c in CELLS)
        L.append(f"| {arm} | {A['sf']}/{A['se']} = {A['sf_ratio']:.2f} | {A['a_falls_ok']} | {cs} | {A['b_screen_ok']} | "
                 f"{A['numbers_pass']} | {A['mse_last50']:.3f} |")
    L += ["", "Clips (rule fixed in advance: first recorded episode + lowest-progress recorded episode per cell):", "",
          "| clip | forward / commanded (m) | t_cross | speed | base h | diag / lateral agree | stance slip |",
          "|---|---|---|---|---|---|---|"]
    for g in gait:
        L.append(f"| {g['gif']} | {g.get('forward_m')} / {g.get('commanded_m')} | {g.get('t_cross')} | {g.get('mean_speed')} | "
                 f"{g.get('base_h_median')} | {g.get('diag_agree')} / {g.get('lateral_agree')} | {g.get('stance_slip_ms')} |")
    open(os.path.join(out, f"gate_{a.tag}.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L[:9]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["export", "judge"])
    ap.add_argument("--sdir", default="assets/t1_terrain/students/s0")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="gateA")
    ap.add_argument("--eval-csv", default="assets/t1_terrain/gate/gate_eval.csv")
    ap.add_argument("--traj-dir", default="assets/t1_terrain/gate/traj")
    ap.add_argument("--tiles", default="assets/t1_terrain/gate/gate_tiles.npz")
    ap.add_argument("--out", default="archive/T1_terrain_walker/snn_gate")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--at-iter", type=int, default=0, help="checkpoint iteration judged (default: last logged)")
    ap.add_argument("--no-clips", action="store_true", help="recompute the numbers only, reuse the clip metrics")
    ap.add_argument("--variant", default="", help="SNN variant suffix of the attempt, e.g. +pop20 (PLAN 7.3)")
    a = ap.parse_args()
    if a.variant:
        global PAIRS, ARMS
        v = a.variant
        PAIRS = tuple((s_ + v, m_) for s_, m_ in PAIRS)
        ARMS = tuple(x + v if x.endswith("snn") else x for x in ARMS)
    export(a) if a.stage == "export" else judge(a)


if __name__ == "__main__":
    main()
