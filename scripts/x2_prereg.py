"""X2: write preregistration.json + .sha256 (refuses to overwrite). Run BEFORE screening."""
import hashlib
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from x2_launch import (ARCH, C_GRID, EVAL_BLOCKS, EVAL_START, K_I_GRID, K_W_GRID, N_STEPS, SCREEN_BLOCKS,  # noqa: E402
                       SCREEN_START)
from x2_pathwayA import LOCO_CONDS, ROOT, SHIFTS  # noqa: E402
from nmc.locomotion.l9_protocol import CANONICAL, NOVEL  # noqa: E402


def sha(p):
    return hashlib.sha256(open(ROOT / p, "rb").read()).hexdigest()


FILES = ["scripts/x2_pathwayA.py", "scripts/x2_launch.py", "scripts/x2_choose.py", "scripts/x2_analysis.py",
         "scripts/x2_prereg.py", "scripts/x2_probe.py",
         "src/nmc/locomotion/lrtma.py", "scripts/lrtma_eval.py", "scripts/lrtma_collect.py",
         "src/nmc/locomotion/mujoco_walker.py", "src/nmc/locomotion/np_popsan.py", "src/nmc/locomotion/l9_io.py",
         "src/nmc/locomotion/l9_protocol.py", "src/nmc/locomotion/popsan_actor.py",
         "data/l9_final/t2c_sp_s0.pt", "data/l9_final/t2c_sp_s1.pt", "data/l9_final/t2c_sp_s2.pt"]

PRE = {
    "study": "X2_pathwayA_controls",
    "written": None,
    "question": ("Does D43's hand-designed Pathway A (physics_compensate_action, phys_scale 0.85), driven by a "
                 "one-line hand-crafted estimator from LocoReafferenceExtractor features (no learning, no "
                 "privileged info), reduce task failure of the ARCHIVED L9 t2c_sp walkers under D43's Suite-1 "
                 "shifts; does it beat a constant all-leg boost (generic stiffening); and what share of the "
                 "privileged Oracle-A headroom does it capture, compared (indirectly) with D43's L-ReS-RMA share?"),
    "walkers": {"files": ["data/l9_final/t2c_sp_s0.pt", "data/l9_final/t2c_sp_s1.pt", "data/l9_final/t2c_sp_s2.pt"],
                "note": "hashes equal archive/LB_weak_leg/preregistration.json walker_sha256 (and LC2/LC3/LC4)"},
    "conditions": {c: LOCO_CONDS[c] for c in LOCO_CONDS},
    "conditions_note": ("exact D43 Suite-1 definitions imported from scripts/lrtma_eval.py (LOCO_CONDS, "
                        "apply_cond_to_batch; mid_stride_injury: healthy 0-250, RL x0.5 250-600, FR x0.5 600-1000 steps); "
                        "env = lrtma_collect.PerEnvBodyShiftBatch; weak leg = kp, kd and torque limit x g"),
    "commands": {"CANONICAL": CANONICAL, "NOVEL": NOVEL, "note": "16 commands, D43 build_loco_episodes"},
    "episode": {"steps": N_STEPS, "dt": 0.02, "reset": "Go2Batch.reset_env(rng(ep_seed), randomize=True)",
                "fall": "upz < 0.5 or h < 0.15", "settle_excluded_steps": 100},
    "metric": {"primary": "task_fail = fell OR xy_err > 0.35 m/s (xy_err = mean |v_xy - c_xy| over steps 100..L; "
                          "episodes with L <= 100 get xy_err 9.99) - D43/L9b/L-B metric, all episodes",
               "secondary": ["fell", "survived-only forward heading drift (signed mean wz - c_wz) on weak_RL_0.6"]},
    "seeds": {
        "design_probe_exploratory": "74900-74903 (Frozen-TM feature probe, already run; sets grid ranges and the ice "
                                    "feature only - results/design/feature_probe.jsonl)",
        "screening": f"{SCREEN_START}-{SCREEN_START + SCREEN_BLOCKS - 1} ({SCREEN_BLOCKS} blocks x 16 cmds x 3 walkers "
                     "= 384 eps per config x condition)",
        "evaluation": f"{EVAL_START}-{EVAL_START + EVAL_BLOCKS - 1} ({EVAL_BLOCKS} blocks x 16 cmds x 3 walkers = "
                      "1,920 eps per arm x condition)",
        "disjointness": ("scan of every seed-named column in archive/**/*.csv and *.jsonl(.gz) (34,588 distinct values) "
                         "and all prereg/README seed ranges: 0 values in 74000-79999 except L9 demo 77000-77019; "
                         "D43 used 71000-71001 (loco), 72000-72014 (nav), 73000-73002 (push); the audit pilot used 71000-71001"),
    },
    "arms": {
        "Frozen-native": "NpPopSAN (load_policy) - D43's Frozen code path; parity reference only",
        "Frozen-TM": ("PRIMARY REFERENCE. ThresholdManifoldPopSAN(walker).step_norm(x, state, z=None) (D43 adapter path, "
                      "torch float32, x = (obs - mean)/(std + 0.01)) -> physics_compensate_action(a, obs, e=0, 0.85)"),
        "Heuristic-A": ("same path; e[:4] = clip(k_w * underreach_rel, 0, 0.72) with underreach_rel = reaff[:,24:28]/1.5 "
                        "(cross-leg signed-underreach contrast); e[4] = clip(k_i * slip_w_ratio, 0, 1) with "
                        "slip_w_ratio = reaff[:,30]; e[5] = 0. Pathway A's own deadzones unchanged (weak 0.14, ice 0.30)."),
        "Constant-A": "same path; e[:4] = c on all four legs at every step; e[4] = e[5] = 0",
        "Oracle-A": "same path; e = shift_to_e_body(true gains, mu, payload) at every step (as D43 L-Oracle-TM, use_manifold=False)",
    },
    "ice_feature_choice": ("Design probe (exploratory, seeds 74900-74903, Frozen-TM): time-averaged slip_v_ratio is "
                           "not ice-specific (weak legs 0.10-0.34 vs ice 0.30), slip_w_ratio is (ice 0.98 vs <= 0.40 "
                           "elsewhere, 0.15 nominal). Weak-leg underreach_rel: weak leg 0.10-0.42, healthy legs <= 0.05."),
    "screening_grid": {"Heuristic": {"k_w": K_W_GRID, "k_i": K_I_GRID},
                       "Constant": {"c": C_GRID}, "reference": "Frozen-TM on the same screening seeds"},
    "choice_rule": ("scripts/x2_choose.py, per family: S9 = mean over the 9 shifts of pooled task failure, "
                    "N0 = task failure on none. Eligible if N0 <= N0(Frozen-TM) + 2.0 pts. Choose eligible config "
                    "with lowest S9; ties (<= 0.1 pt) -> smaller k_w then smaller k_i (Constant: smaller c). If none "
                    "eligible: lowest N0 then lowest S9 (flagged). choice.json + sha written before evaluation."),
    "units_and_stats": {
        "unit": "(walker seed k, eval block b); outcome = mean over the 16 commands; 120 units per arm x condition",
        "ci": "95 % hierarchical bootstrap: resample walker seeds, then blocks within each drawn walker, 10,000 reps",
        "p": "two-sided sign-flip permutation on the 120 paired unit differences, 20,000 flips",
        "tost": "+-5 pts via the 90 % hierarchical CI",
        "verdict": ("improves: Holm p < 0.05 AND 95 % CI upper < 0; harms: Holm p < 0.05 AND CI lower > 0; else n.s."),
        "per_seed": "per-walker deltas reported for every contrast",
    },
    "primary": {
        "family_A_holm2": ["P1: Heuristic-A - Frozen-TM, task failure, mean over the 9 shifts",
                           "P2: Heuristic-A - Constant-A, task failure, mean over the 9 shifts"],
        "family_B_holm9": "Heuristic-A - Frozen-TM per shift (9 shifts, Holm over the 9)",
        "headroom_share": ("S_H = (F - H)/(F - O) on the mean-9 task failure (F = Frozen-TM, O = Oracle-A), "
                           "hierarchical bootstrap CI (ratio of resampled means); compared with D43 L-ReS-RMA "
                           "19.33/29.51 = 65.5 % - INDIRECT comparison (different walkers, different PC, D43 used 2 "
                           "seeds per command and a native Frozen reference)"),
    },
    "secondary": [
        "Heuristic-A - Constant-A per shift (Holm over 9)",
        "Constant-A - Frozen-TM and Oracle-A - Frozen-TM per shift (Holm over 9 each); Oracle-A - Heuristic-A",
        "headroom share of Constant-A",
        "nominal safety: TOST +-5 pts on none for Heuristic-A, Constant-A, Oracle-A vs Frozen-TM",
        "falls: all contrasts above on fell",
        "survived-only forward heading drift on weak_RL_0.6: signed mean (wz - c_wz) over episodes that did not fall, "
        "commands fwd0.3/0.6/0.8/1.0; Heuristic-A - Frozen-TM with hierarchical CI (same resamples)",
        "closed-loop parity: Frozen-TM - Frozen-native per condition and mean-9 (TOST +-5)",
    ],
    "exploratory": ["per-command tables", "estimator diagnostics (e_mean, boost-on fraction, ice-on fraction)",
                    "per-condition headroom shares", "drift on weak_FR_0.5 / weak_FL_0.5", "D43-style drift",
                    "anything chosen after seeing eval results"],
    "gifs": ("weak_FR_0.5 and weak_FL_RL_0.6: Frozen-TM / Heuristic-A / Constant-A / Oracle-A side by side, chase "
             "cam; per shift one episode where Heuristic-A survives and Frozen-TM falls ('rescue') and one where all "
             "four fail; episode picked mechanically from the eval log (walker 0 first, lowest block, command order); "
             "strips; replay must equal the logged row."),
    "resources": "<= 4 workers, OMP_NUM_THREADS=1, RSS <= 5 GB, gc per job, no max_tasks_per_child",
    "code_and_data_sha256": None,
}

if __name__ == "__main__":
    out = ARCH / "preregistration.json"
    if out.exists():
        sys.exit("preregistration.json exists; refusing to overwrite")
    assert SHIFTS == [c for c in LOCO_CONDS if c != "none"] and len(SHIFTS) == 9
    PRE["written"] = time.strftime("%Y-%m-%d %H:%M:%S")
    PRE["code_and_data_sha256"] = {f: sha(f) for f in FILES}
    PRE["design_probe_sha256"] = sha("archive/X2_pathwayA_controls/results/design/feature_probe.jsonl")
    s = json.dumps(PRE, indent=1)
    out.write_text(s)
    (ARCH / "preregistration.sha256").write_text(hashlib.sha256(s.encode()).hexdigest() + "  preregistration.json\n")
    print("written", PRE["written"], hashlib.sha256(s.encode()).hexdigest())
