"""M12g: preregistration.json + .sha256, written after step 0 and BEFORE any M12g training (refuses to overwrite)."""
import hashlib, json, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "archive/M12g_label_consistency"
CODE = ["scripts/m12g_relabel.py", "scripts/m12g_step0.py", "scripts/m12g_valset_relabel.py", "scripts/m12g_train.py", "scripts/m12g_offline.py",
        "scripts/m12g_choose.py", "scripts/m12g_pipeline.sh", "scripts/m12g_prereg.py",
        "src/nmc/controllers/mpc_teacher_consistent.py", "src/nmc/controllers/mpc_teacher.py",
        "scripts/m12f_offline.py", "scripts/m12f_valset.py", "scripts/m12p_collect.py", "scripts/t2_data.py",
        "scripts/t2_train_snn_seq.py", "src/nmc/controllers/snn.py", "src/nmc/controllers/snn_v2.py",
        "src/nmc/encoding/lidar_events_trace.py", "data/m12f/valset.npz",
        "data/m12f/cache/sd_seed0_r23.npz", "data/m12f/cache/sd_seed1_r23.npz", "data/m12f/cache/sd_seed2_r23.npz",
        "data/m12f/cache/trace_seed0_r23.npz", "data/m12f/cache/trace_seed1_r23.npz", "data/m12f/cache/trace_seed2_r23.npz",
        "assets/snn_v2/snn_v2_seed0.pt", "assets/snn_v2/snn_v2_seed1.pt", "assets/snn_v2/snn_v2_seed2.pt",
        "assets/m12p/init_motion_seed0.pt", "assets/m12p/init_motion_seed1.pt", "assets/m12p/init_motion_seed2.pt"]
sha = lambda p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest()
if (OUT / "preregistration.json").exists():
    raise SystemExit("exists")
s0 = json.loads((OUT / "analysis/step0.json").read_text())
pr = {"track": "M12g: consistent T1 labels + early stopping (follow-up of M12f / D40 amendment)",
      "written": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
      "step0": {"criterion": (OUT / "logs/step0_criterion.txt").read_text().strip(), "result": s0},
      "label_variants": {"L0": "original M12p labels (MPCTeacher, own state)",
                         "La": "ConsistentMPCTeacher, original seed, state = executed action (round rid+2000)",
                         "Lb": "q averaged over 3 consistent re-plans (seeds s, s+10,000,019, s+20,000,038), label = argmin "
                               "(round rid+3000)",
                         "scope": "the 12 M12p student-driven rounds (2,400 eps); round 1200 (T1-driven) is already "
                                  "consistent and keeps its labels; T2 rounds 0-9 unchanged"},
      "grid": {"cells": "input {sd, trace} x {D1 (rounds 0-9 + 1200), D2-L0, D2-La, D2-Lb (+ the 12 student rounds with "
                        "label variant)} x 3 training seeds = 24 nets",
               "training": "scripts/m12g_train.py: warm start SNN v2 / zero-init trace; cosine lr 2e-4 over 8 epochs, "
                           "batch 512, KL(T=0.5) + 0.1 CE; EARLY STOPPING = best of epochs 1-8 by hard agreement on 10 % "
                           "held-out EPISODES of the cell's mover-world rounds (rng 777+s), never the validation set",
               "not_run": "near-collision augmentation (optional in the brief; not run, keeps the grid small)"},
      "validation": "M12f fixed set data/m12f/valset.npz (sha below), PRIMARY metric = M12f's (stored labels); "
                    "secondary = agreement with consistent labels of the same states (data/m12g/valset_cons.npz)",
      "selection": "scripts/m12g_choose.py docstring: best admissible cell by selection-half ttc<2 s agreement (seed mean); "
                   "admissible iff selection-half overall >= Frozen - 1 pt",
      "target": "confirmation half: mean_s Delta_ttc2 vs Frozen >= +10 pts AND > 0 on all seeds AND mean Delta_all >= -1 pt "
                "-> closed loop; else stop and report",
      "closed_loop_if_target": "as M12p: chosen vs same-cell other-input control vs Frozen (E4 rows) vs T1 (AV rows), E4 "
                               "units 53000-53039 x 3 nets x 30 eps, none / fast x5 / crowd +9 / pursuer (held out); primary "
                               "Holm over 9 (chosen - Frozen moving & success, chosen - control moving; 3 in-dist "
                               "conditions), gap closed, TOST none success -3, GIFs by the M12p rule",
      "budget": "<= 2 h GPU, <= 4 CPU processes total incl. diagnostics",
      "code_sha256": {p: sha(p) for p in CODE}}
(OUT / "preregistration.json").write_text(json.dumps(pr, indent=1))
h = hashlib.sha256((OUT / "preregistration.json").read_bytes()).hexdigest()
(OUT / "preregistration.sha256").write_text(h + "  preregistration.json\n")
print(h, pr["written"])
