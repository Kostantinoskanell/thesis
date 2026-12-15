"""T1-S pre-registration (PLAN §8): writes archive/T1_terrain_walker/preregistration.json + preregistration.sha256.
Must run BEFORE the first final-evaluation episode: refuses if the file exists or any t1s_final rows exist.
Inputs fixed beforehand from SCREENING seeds only (terrain 1234 / spawn 100):
  archive/T1_terrain_walker/t1s/choice.json  = {"arms": {name: {"kind": arm, "path": ckpt, "role": ...}},
                                                "selection_log": "...", "checkpoint_files": [...]}

  python scripts/t1s_prereg.py
"""
import hashlib
import json
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "archive" / "T1_terrain_walker"
PREREG = OUT / "preregistration.json"
CHOICE = OUT / "t1s" / "choice.json"
FINAL_CSV = ROOT / "assets" / "t1_terrain" / "t1s_final" / "final.csv"

HASHED = [
    "src/nmc/locomotion/terrain_isaac_cfg.py", "src/nmc/locomotion/terrain_register.py",
    "src/nmc/locomotion/terrain_students.py", "src/nmc/locomotion/terrain_snn2.py",
    "src/nmc/locomotion/terrain_rma.py", "src/nmc/locomotion/terrain_qat.py", "src/nmc/locomotion/terrain_mujoco.py",
    "scripts/t1_isaac_common.py", "scripts/t1_eval.py", "scripts/t1_dagger.py", "scripts/t1s_tgrl.py",
    "scripts/t1_stats.py", "scripts/t1s_energy.py", "scripts/t1s_prereg.py", "scripts/t1_sim2sim.py",
    "src/nmc/eval/energy_v2.py", "archive/T1_terrain_walker/PLAN.md",
]
ROUGH = ["rough_02", "rough_04", "rough_06"]
SLOPES = ["slope_up_10", "slope_up_20", "slope_up_30", "slope_down_10", "slope_down_20", "slope_down_30"]
STAIRS_LE15 = ["stairs_up_05", "stairs_up_10", "stairs_up_15", "stairs_down_05", "stairs_down_10", "stairs_down_15"]
FINAL_TERRAIN_SEEDS = [5001, 5002, 5003]
FINAL_SPAWN_SEEDS = [6001, 6002, 6003]
EPISODES = 32


def sha(p):
    return hashlib.sha256((ROOT / p).read_bytes()).hexdigest()


def main():
    if PREREG.exists():
        raise SystemExit("preregistration.json exists (locked)")
    if FINAL_CSV.exists():
        raise SystemExit("final evaluation rows already exist: too late to pre-register")
    choice = json.load(open(CHOICE))
    roles = {v["role"] for v in choice["arms"].values()}
    for need in ("teacher", "S_star", "blind_spiking"):
        assert need in roles, f"choice.json lacks role {need}"
    pr = {
        "experiment": "T1-S: make the SPIKING Go2 walker walk on rough ground, slopes and stairs (user override, PLAN §8)",
        "created_local": time.strftime("%Y-%m-%d %H:%M:%S"),
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "plan": "archive/T1_terrain_walker/PLAN.md §8-§8.4 (+ amendments 8.3a, 8.3b)",
        "supersedes": "the withdrawn MLP-student hypotheses of PLAN §7.4 (never locked)",
        "choice": choice,
        "training_seeds": "ONE training seed (0) per spiking arm (budget); uncertainty below is over evaluation "
                          "episodes / terrain seeds only, NOT over training seeds. Stated as a limitation.",
        "final_eval": {
            "simulator": "Isaac Lab, scripts/t1_eval.py (tag t1s_final), all 32 cells of terrain_isaac_cfg.eval_cells()",
            "terrain_seeds": FINAL_TERRAIN_SEEDS, "spawn_seeds": FINAL_SPAWN_SEEDS,
            "episodes_per_cell_per_terrain_seed": EPISODES,
            "screening_vs_final": "all selection used terrain 1234 / spawn 100 (and training); final seeds are new",
            "video": "per arm x cell: first recorded episode + lowest-progress recorded episode of terrain seed 5001, "
                     "MuJoCo kinematic replay, verdict written before computing the statistics below",
        },
        "metrics": {
            "success": "no fall and x progress >= 3.25 m within 20 s at command (0.6, 0, 0)",
            "fall": "base contact or tilt > 60 deg before crossing",
            "vel_err / height / cot": "as t1_eval.py",
            "energy": "E1-v2 45 nm int8, nJ per 50 Hz step, from closed-loop final-eval spike rates (t1s_energy.py); "
                      "teacher and the paused p_mlp as dense int8 MLP reference rows",
        },
        "statistics": "bootstrap over (terrain seed, then episode) within cell, 10,000 reps; one-sided 95 % bounds = "
                      "5th / 95th percentile; Holm over H4 family",
        "hypotheses": {
            "H1_success_bar (primary; user's T1-S success criterion)": {
                "arm": "S_star (the spiking walker chosen in choice.json)",
                "H1a": "stairs_up_10 success: 5th percentile >= 0.80",
                "H1b": f"pooled fall rate over {ROUGH} 95th percentile <= 0.20",
                "H1c": f"pooled fall rate over {SLOPES} 95th percentile <= 0.20",
                "H1d": "video verdicts of the stairs_up_10, rough_04, slope_up_20 clips show real climbing / crossing "
                       "(not stalling, sliding or a metric loophole)",
                "verdict": "PASS only if H1a-H1d all hold; otherwise report which part fails",
            },
            "H2_descriptive": "per family: highest level with success point estimate >= 0.5, for every arm "
                              "(the 'how high can it climb' table); the same for the teacher as reference",
            "H3_descriptive": "energy per step: spiking arms vs teacher and vs the p_mlp reference row. No energy "
                              "advantage is claimed unless the spiking value is below the MLP row (deterministic "
                              "accounting, so no CI; the rates' episode variation is reported)",
            "H4_rma (only if the S4 arms are in choice.json)": {
                "H4a": f"b-rma-snn minus b-plain pooled success over {STAIRS_LE15 + ROUGH + SLOPES}: CONFIRMED if 5th "
                       "percentile > 0 (Holm with H4b)",
                "H4b": "same, b-rma-snn minus b-rma-gru, two-sided 90 % CI; descriptive unless it excludes 0",
            },
            "H5_exploratory": "perceptive spiking (S_star if perceptive) minus blind spiking on stairs_up/down >= 15 cm "
                              "and boxes; MuJoCo sim-to-sim success on the MuJoCo terrains (t1_sim2sim.py) for the "
                              "teacher, S_star and the blind spiking arm; OOD cells (gaps, obstacles, 25 cm stairs)",
        },
        "hashes": {f: sha(f) for f in HASHED + choice.get("checkpoint_files", [])},
    }
    PREREG.write_text(json.dumps(pr, indent=1))
    h = hashlib.sha256(PREREG.read_bytes()).hexdigest()
    (OUT / "preregistration.sha256").write_text(h + "  preregistration.json\n")
    print("preregistration sha256", h)


if __name__ == "__main__":
    main()
