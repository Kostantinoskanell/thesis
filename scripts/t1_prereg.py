"""T1 pre-registration: writes archive/T1_terrain_walker/preregistration.json + .sha256.
Must run BEFORE the first final-evaluation episode (refuses if the file exists or final rows exist).
X (H1 stair height) is computed here from the SCREENING evaluation of the teacher, by the rule in PLAN §2.5.

  python scripts/t1_prereg.py
"""
import csv
import hashlib
import json
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "archive" / "T1_terrain_walker"
PREREG = OUT / "preregistration.json"
RES = OUT / "results"
SCREEN_CSV = RES / "screen_eval.csv"
FINAL_CSV = RES / "final_eval.csv"
CHOICE = OUT / "choice.json"   # teacher checkpoint + student iteration counts (written before)

HASHED = [
    "src/nmc/locomotion/terrain_isaac_cfg.py", "src/nmc/locomotion/terrain_register.py",
    "src/nmc/locomotion/terrain_students.py", "src/nmc/locomotion/terrain_mujoco.py",
    "src/nmc/locomotion/popsan_actor.py",
    "scripts/t1_isaac_common.py", "scripts/t1_eval.py", "scripts/t1_dagger.py", "scripts/t1_sim2sim.py",
    "scripts/t1_stats.py", "scripts/t1_energy.py", "scripts/t1_prereg.py", "scripts/la_energy.py",
    "src/nmc/eval/energy_v2.py", "archive/T1_terrain_walker/PLAN.md",
]

IN_DIST = ["flat", "rough_02", "rough_04", "rough_06", "slope_up_10", "slope_up_20", "slope_up_30", "slope_up_40",
           "slope_down_10", "slope_down_20", "slope_down_30", "slope_down_40", "stairs_up_05", "stairs_up_10",
           "stairs_up_15", "stairs_up_20", "stairs_down_05", "stairs_down_10", "stairs_down_15", "stairs_down_20",
           "boxes_05", "boxes_10"]


def sha(p):
    return hashlib.sha256((ROOT / p).read_bytes()).hexdigest()


def main():
    if PREREG.exists():
        raise SystemExit("preregistration.json exists (locked)")
    if FINAL_CSV.exists():
        raise SystemExit("final evaluation rows already exist: too late to pre-register")
    choice = json.load(open(CHOICE))
    # X from teacher screening success on stairs up
    succ = defaultdict(list)
    for r in csv.DictReader(open(SCREEN_CSV)):
        if r["kind"] == "teacher" and r["family"] == "stairs_up":
            succ[float(r["level"])].append(int(r["success"]))
    rates = {h: sum(v) / len(v) for h, v in sorted(succ.items())}
    ok = [h for h, s in rates.items() if s >= 0.8]
    X = max(ok) if ok else None
    files = HASHED + choice["checkpoint_files"]
    pr = {
        "experiment": "T1: spiking Go2 walker on uneven ground, stairs, slopes and obstacles",
        "created_local": time.strftime("%Y-%m-%d %H:%M:%S"),
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "plan": "archive/T1_terrain_walker/PLAN.md",
        "choices_locked_before": "choice.json (teacher checkpoint, student iterations), from screening seeds only",
        "choice": choice,
        "arms": {
            "teacher": "rsl_rl MLP 235-512-256-128-12 (one training seed)",
            "p_mlp": "ELU MLP 235-256-128-128-12 (proprio 48 + scan 187), DAgger recipe v2, seeds 0-2",
            "b_mlp": "ELU MLP 240-256-128-128-12 (proprio 48 x 5 frames), DAgger recipe v2, seeds 0-2",
            "b_gru": "GRU(128) on proprio 48 -> ELU 128-128 -> 12, DAgger recipe v2, seeds 0-2",
            "student_training_seeds": [0, 1, 2],
            "descriptive_failed_stop_rule": {
                "p_snn+h256-256-256": "PopSAN T=2 carry, 235 inputs, hidden 256-256-256; seed 0, DAgger it 325, "
                                      "frozen (SNN students scrapped by the binding stop rule, PLAN 7.4)",
                "b_snn+h256-256-256": "PopSAN T=2 carry, proprio 48 x 5, hidden 256-256-256; seed 0, it 325, frozen",
            },
            "deviations": "PLAN 7.1 (D1 recipe v2), 7.4 (D2 seed-0 resume of the MLP/GRU arms at it 325)",
        },
        "final_eval": {
            "simulator": "Isaac Lab T1-Go2-Eval-v0 (scripts/t1_eval.py)",
            "terrain_seed": choice["final_terrain_seed"], "spawn_seed": choice["final_spawn_seed"],
            "episodes_per_cell_per_arm_seed": choice["final_episodes"],
            "cells": "all of terrain_isaac_cfg.eval_cells() (32): flat; rough 2/4/6/8 cm; slope up/down 0.1-0.4 rad; "
                     "stairs up/down 5/10/15/20/25 cm; boxes 5/10/15 cm; gaps 10/20/30 cm (OOD); obstacles 5/10/15 cm (OOD)",
            "in_distribution_cells": IN_DIST,
            "screening_vs_final": "screening used terrain_seed 1234 / spawn_seed 100; final uses different seeds (new tiles, new spawns)",
        },
        "metrics": {
            "success": "no fall and x progress >= 3.25 m from the tile centre within 20 s (command fwd 0.6 m/s, heading 0)",
            "fall": "base contact (stock termination) or tilt > 60 deg before crossing",
            "vel_err": "mean |v_xy_body - (0.6, 0)| over alive steps after 2 s, before crossing",
            "cot": "mean positive joint power / (m g mean v_x)",
            "energy": "E1-v2 int8 nJ per control step from closed-loop final-eval spike rates (scripts/t1_energy.py)",
        },
        "statistics": "hierarchical bootstrap (seeds, then episodes; 10,000 reps; paired by (cell, env)); one-sided 95 % "
                      "bounds = 5th percentile; Holm over the secondary family",
        "X_rule": "X = largest stairs-up height with teacher screening success >= 0.8",
        "teacher_screen_stairs_up_success": rates,
        "X_m": X,
        "hypotheses": {
            "H1": "P-MLP pooled success on stairs_up cells with height <= X >= 0.8 x teacher's. CONFIRMED if the 5th "
                  "percentile of (P-MLP - 0.8 teacher) > 0; SUPPORTED if only the point estimate > 0; else NOT SUPPORTED.",
            "H2": "Perception helps: P-MLP - B-MLP pooled success on stairs_up <= X plus boxes_05, boxes_10 > 0. "
                  "CONFIRMED if the 5th percentile > 0.",
            "H3_descriptive": "int8 energy per control step (E1-v2, 45 nm) of teacher, P-MLP, B-MLP, B-GRU; the SNN "
                              "energy claim is NOT tested (SNN students scrapped). Failed-stop-rule SNN energy from "
                              "measured rates reported descriptively.",
            "H4_exploratory": "B-MLP success >= 0.8 x teacher on rough_02..06 and stairs_up/down <= 10 cm (pooled) AND "
                              "< 0.5 x teacher on stairs_up/down >= 15 cm (pooled). Point estimates; exploratory.",
            "secondary_holm": ["P-MLP vs teacher non-inferiority (margin -0.10, in_distribution_cells)",
                               "B-GRU - B-MLP (in_distribution_cells, two-sided)",
                               "P-MLP - B-MLP on stairs_up/down >= 15 cm (two-sided)"],
            "descriptive": ["MuJoCo sim-to-sim success per arm and cell (scripts/t1_sim2sim.py, seeds in choice.json)",
                            "OOD cells (rough_08, stairs 25 cm, boxes 15, gaps, obstacles)",
                            "failed-stop-rule SNN checkpoints on all cells (no claim)"],
        },
        "hashes": {f: sha(f) for f in files},
    }
    PREREG.write_text(json.dumps(pr, indent=1))
    h = hashlib.sha256(PREREG.read_bytes()).hexdigest()
    (OUT / "preregistration.sha256").write_text(h + "  preregistration.json\n")
    print("preregistration sha256", h, "X =", X)


if __name__ == "__main__":
    main()
