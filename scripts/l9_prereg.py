"""L9: write the pre-registration (JSON) and its sha256, refusing to overwrite.

The JSON pins: arms + training recipe, the walk-test protocol (episode sets, seeds, fall rule,
metrics), the selection rule for the phase-2 walker, the confirmatory comparisons with their
margins, the phase-2 grids, and sha256 of the code files that define protocol, metrics,
deployment and statistics.
Run: .venv/bin/python scripts/l9_prereg.py
"""
import hashlib
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "archive", "L9_mujoco_spiking_walker", "preregistration.json")
CODE = ["src/nmc/locomotion/l9_protocol.py", "src/nmc/locomotion/mujoco_walker.py",
        "src/nmc/locomotion/np_popsan.py", "src/nmc/locomotion/mujoco_cpg.py",
        "src/nmc/locomotion/l9_io.py", "scripts/l9_stats.py", "scripts/l9_variants.py",
        "scripts/l9_energy.py", "scripts/l9_distill.py", "scripts/l9_collect.py",
        "scripts/l9_cpg_labels.py", "scripts/l9_calib.py", "scripts/l9_walktest.py",
        "scripts/l9_final_train.sh"]

U_FILES = ["teacher_0", "teacher_1", "teacher_2", "dagger_pilot_t2c_r1", "dagger_pilot_t2c_r2",
           "dagger_pilot_t2c_r3", "dagger_pilot_t2c_r4", "dagger_pilot_cpg_r1", "dagger_pilot_cpg_r2",
           "dagger_pilot_cpg_r3"]

PRE = {
    "title": "L9 - spiking Go2 walker distilled in MuJoCo; phase-1 arms and phase-2 experiments",
    "frozen_at": None,
    "status": "frozen before any held-out episode was run (teacher included) and before any final-arm training",
    "protocol": {
        "episode": "20 s = 1000 control steps (50 Hz), Playground reset distribution from the episode seed, "
                   "held command (or the 'switch' schedule), flat floor mu 0.6, no pushes, noise-free obs",
        "fall": "trunk up_z < 0.5 (tilt > 60 deg) or trunk height < 0.15 m; episode stops",
        "selection_set": "10 canonical commands x seeds 100-104 (50 episodes) -- the ONLY set used for choices",
        "screening_set": "10 canonical commands x seeds 150-152 (30 episodes) -- severity screening (phase 2c)",
        "heldout_set": "10 canonical commands x seeds 9000-9009 + 6 novel commands x seeds 9100-9104 + "
                       "10 'switch' episodes (seeds 9150-9159) = 140 episodes; reported results only",
        "canonical_commands": "fwd0.3 fwd0.6 fwd1.0 back0.5 yawL0.8 yawR0.8 latL0.4 latR0.4 arc0.6(0.6,0,0.5) stop",
        "novel_commands": "fwd0.8 back0.3 diag(0.4,0.3,0) arcR(0.3,0,-0.6) backarc(-0.3,0,0.4) latyaw(0,-0.3,0.5)",
        "metrics": {
            "fell": "per episode 0/1",
            "xy_err": "mean |v_body_xy - c_xy| (m/s) over steps >= 100 (2 s settle); IMU-frame velocimeter",
            "wz_err": "mean |gyro_z - c_wz| (rad/s), same window",
            "height_mean": "trunk height, steps >= 50",
            "cot_mech": "mean positive actuator power sum_j max(tau_j qd_j, 0) (per substep) / (m g v), "
                        "v = path length / time; reported for translational commands only (|c_xy| >= 0.3)",
            "action_jitter": "mean |a_t - a_{t-1}| (action units)",
            "touchdown_hz": "per-foot contact onsets per second after settling ('all legs step' check)",
            "energy": "E1-v2 int8 nJ per control step from closed-loop held-out spike rates "
                      "(scripts/l9_energy.py = la_energy functions, state in registers headline; SRAM also)",
        },
    },
    "arms": {
        "common": "PopSAN 10 Gaussian fields per input, 3 x 128 current-based LIF, 10 output neurons per action, "
                  "carried membrane state, rect surrogate 0.5, truncated BPTT windows 32 (burn-in 8), "
                  "32 windows per step, Adam lr 5e-4; training seeds 0, 1, 2 (pilot seeds 98/99 never reported)",
        "data_union_U": U_FILES,
        "data_note": "same states for every arm; non-CPG arms use the teacher action labels, CPG arms the "
                     "cpglab_ labels (Hilbert phase for teacher / non-CPG-student files, causal CPGLabeller replay "
                     "for CPG-student files)",
        "recipe": "stage A: from scratch, lambda 0.015, 15 epochs on U; stage B: warm start A, the arm's lambda / "
                  "enc-lambda, 15 epochs on U; stage C: own DAgger round (256 envs x 1000 steps, beta 0, pushes, "
                  "collection seed 10100000 + 100 arm_index + training seed) with the stage-B student, then warm "
                  "start B, 10 epochs on U + own round, cosine lr 5e-4 -> 5e-5. Final checkpoint = stage C.",
        "list": [
            {"id": "mlp", "index": 0, "kind": "mlp", "desc": "non-spiking control: ELU MLP 48-128-128-128-12 (L8 int8 MLP size)", "T": None, "lam": 0, "enc_lam": 0},
            {"id": "t2c", "index": 1, "kind": "snn", "T": 2, "lam": 0.015, "enc_lam": 0.0, "desc": "L8 T=2 + carry"},
            {"id": "t1c_sp", "index": 2, "kind": "snn", "T": 1, "lam": 0.1, "enc_lam": 0.1, "desc": "L8 sparse T=1 + carry"},
            {"id": "t2c_sp", "index": 3, "kind": "snn", "T": 2, "lam": 0.3, "enc_lam": 0.3, "desc": "L-A no-CPG T2 lambda 0.3"},
            {"id": "cpg_t2c_sp", "index": 4, "kind": "cpg_snn", "T": 2, "lam": 0.3, "enc_lam": 0.3, "desc": "CPG (fb 4 rad/s) + spiking residual, matched to t2c_sp"},
            {"id": "cpg_t3c_sp", "index": 5, "kind": "cpg_snn", "T": 3, "lam": 0.3, "enc_lam": 0.3, "desc": "L-A's robust CPG arm"},
        ],
    },
    "phase1_confirmatory": {
        "unit": "held-out episode x training seed; arm vs teacher paired by episode; CPG vs no-CPG paired by "
                "episode and seed index",
        "ci": "hierarchical bootstrap (seeds, then episodes), 10,000 reps, 95 % percentile; TOST via the 90 % CI",
        "H1_walks": "an arm 'walks' if, on the held-out set, its pooled fall rate <= 5 % with <= 10 % in every seed, "
                    "mean height >= 0.25 m and every foot steps >= 0.5 Hz on average over the translational commands",
        "H2_tracking_vs_teacher": "xy_err(arm) - xy_err(teacher), both-survived episodes; TOST margin +-0.05 m/s "
                                  "(prediction: spiking arms NOT equivalent, worse)",
        "H3_falls_vs_teacher": "fall rate difference, 95 % CI; TOST margin +-5 points",
        "H4_cot_vs_teacher": "CoT difference on translational commands; equivalence margin +-10 % of the teacher's mean CoT "
                             "(prediction from L8/L-A: spiking CoT higher)",
        "H5_cpg_vs_nocpg": "cpg_t2c_sp - t2c_sp on CoT, action_jitter (primary pair, L-A HL(ii)) and int8 energy, falls, xy_err; "
                           "Holm over the 5 metrics",
        "H6_energy": "per-arm int8 energy (mean and range over seeds) vs int8 MLP student (127.4 nJ) and vs the int8 teacher "
                     "(48-512-256-128-12: 1143.2 nJ); descriptive (deterministic given the rates)",
    },
    "selection_rule_phase2": "on the SELECTION set only: among spiking arms (not mlp) whose every seed has <= 1/50 falls and "
                             "mean xy_err <= teacher + 0.10 m/s, choose the lowest mean int8 (registers) energy; if none "
                             "qualifies, the spiking arm with the fewest total falls (ties: lower energy). Phase 2 then uses "
                             "all 3 seeds of that arm. The choice is written to phase2_choice.json before phase 2 runs.",
    "phase2": {
        "a_fixed_point": {
            "variants": ["q8", "q6", "q4", "q8pc", "q4pc", "q8+s16"],
            "set": "held-out", "units": "3 seeds x 140 episodes, paired with float (same seed, same episode)",
            "primary": "q8 vs float: falls TOST +-5 points, xy_err TOST +-0.03 m/s (prediction: equivalent, as F1 int8)",
            "secondary": "q6, q4, per-channel and int16-state variants: estimates + CIs, Holm over the variants on falls",
            "also": "teacher and MLP student at q8 (closed-loop check of the int8 MLP baseline)",
        },
        "b_device": {
            "variants": ["dev:L64@k", "dev:L16@k", "dev:L8@k", "dev:L16 s2@k", "dev:L16 s2 d5@k", "dev:L16 nl2 s2 d5@k",
                         "dev:L8 nl3 s5 d5@k", "dev:L16 s2 d5 r1@k"],
            "instances": "k in {0, 1} device instances per training seed",
            "set": "held-out", "comparison": "each config vs float, paired by seed and episode; estimates + CIs "
                                             "(falls, xy_err); Holm over configs on falls. Frozen device only.",
            "note": "nonlinearity (nl) only affects pulse updates, so nl is inert for frozen programmed weights; "
                    "the L16 nl2 s2 d5 config is included only for comparability with D-A names",
        },
        "c_LB_weak_leg": {
            "shift_families": {"weak_leg_RL": "RL leg kp, kd, torque limit x g, ladder g = 0.6, 0.45, 0.3, 0.2",
                               "payload": "trunk payload at +0.10 m, ladder 4, 7, 10 kg",
                               "friction": "floor mu ladder 0.35, 0.25, 0.15"},
            "severity_rule": "per family, on the SCREENING set with the frozen chosen walker (3 seeds x 30 episodes): the mildest "
                             "ladder step with fall rate >= 20 %; if none, the harshest step; written to lb_severity.json "
                             "before the held-out adaptation runs",
            "arms": "Frozen; ThreshAdapt ('ta': M14 rule, P3 defaults alpha 2^-3, eta 2^-8, lam 2^-8, dmax 2^-2, z_clip 3, "
                    "sigma floor 1/T, hidden layers 0 and 1, per episode); Gated ('tag': D30 analogue, efference copy = "
                    "the walker's own left/right mirror asymmetry of joint targets, EMA 2^-6, lo = clean p95, hi = 2 lo, "
                    "reverse 2^-5). Calibration (r*, sigma*, gate scale) from clean SELECTION-set rollouts.",
            "set": "held-out (shift active from step 0)",
            "primary": "fall rate difference (ta - Frozen, tag - Frozen) per shift family; Holm over 3 families x 2 arms; "
                       "harm/no-harm claims by TOST +-5 points",
            "secondary": "xy_err differences; no-shift control (TOST +-5 points falls, +-0.03 m/s xy_err); teacher under "
                         "the same shifts (descriptive)",
            "status": "confirmatory as specified here; anything added later is exploratory",
        },
        "d_energy": "energy + CoT table for every arm and seed from held-out rates, next to int8 MLP student / teacher",
    },
    "honesty": "nulls reported with TOST; seeds always shown; anything chosen after seeing held-out results is "
               "labelled exploratory; errata written immediately",
}


def main():
    if os.path.exists(OUT):
        raise SystemExit(f"refusing to overwrite {OUT}")
    PRE["frozen_at"] = time.strftime("%Y-%m-%d %H:%M:%S %Z")
    PRE["code_sha256"] = {p: hashlib.sha256(open(os.path.join(ROOT, p), "rb").read()).hexdigest() for p in CODE}
    data = json.dumps(PRE, indent=1, ensure_ascii=False).encode()
    with open(OUT, "wb") as f:
        f.write(data)
    h = hashlib.sha256(data).hexdigest()
    with open(OUT.replace(".json", ".sha256"), "w") as f:
        f.write(f"{h}  preregistration.json\n")
    print(h)


if __name__ == "__main__":
    main()
