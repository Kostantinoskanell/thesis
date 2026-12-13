"""V3.1 pre-registration: writes archive/V3_1_gated_closed_loop/preregistration.json + .sha256.
Must run BEFORE the first screening or evaluation episode (refuses to overwrite / refuses if rows exist).

  python scripts/v31_prereg.py
"""
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
from v31_runner import (BITCHECK_ARMS, BITCHECK_UNITS, BLOCKS, COND14, EVAL_ARMS, GRID_HEUR, GRID_SNN,  # noqa: E402
                        HARM_CONDS, OOM5, OOR6, OUT, PREREG, RES, SCREEN, SEED_RANGES_USED_BEFORE, V31_SEEDS)

HASHED = [
    # shared sources (unchanged; imported)
    "src/nmc/controllers/rtma.py", "src/nmc/controllers/rtma_heuristic.py", "src/nmc/controllers/snn_v2.py",
    "src/nmc/controllers/thresh_integral.py", "src/nmc/envs/go2_nav_env.py", "src/nmc/encoding/lidar_events.py",
    "scripts/rtma_v2_eval.py", "scripts/p2_shifts.py", "scripts/r4_shift_gifs.py",
    # V3 code and locks (unchanged; imported / used)
    "src/nmc/controllers/rtma_closed_loop.py", "src/nmc/controllers/rtma_safety.py", "scripts/v3_runner.py",
    "scripts/v3_safety.py", "archive/V3_closed_loop_rma/choice.json", "archive/V3_closed_loop_rma/preregistration.json",
    "archive/X3_nav_heuristic_control/choice.json",
    # new V3.1 code
    "src/nmc/controllers/rtma_closed_loop_gated.py", "src/nmc/controllers/rtma_safety_v2.py", "scripts/v31_runner.py",
    "scripts/v31_choose.py", "scripts/v31_analysis.py", "scripts/v31_prereg.py", "scripts/v31_probe.py",
    "tests/test_rtma_closed_loop_gated.py",
    # V3.1 stage-0 evidence
    "archive/V3_1_gated_closed_loop/bitcheck/bitcheck_result.txt",
    "archive/V3_1_gated_closed_loop/design/probe_summary.txt",
] + [f"archive/S5_integral_threshold/loadings/snn_v2_seed{n}_loading.npz" for n in range(3)] \
  + [f"assets/rtma/s1_jrtma_net{n}.pt" for n in range(3)] + [f"assets/rtma/s2_res_rma_v2_net{n}.pt" for n in range(3)]


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    if PREREG.exists():
        raise SystemExit("preregistration.json exists (locked)")
    if any((RES / n).exists() for n in ("screen.csv", "eval_d42.csv", "eval_oor.csv", "safety_calib.csv")):
        raise SystemExit("screen/eval rows already exist: too late to pre-register")
    bc = (OUT / "bitcheck" / "bitcheck_result.txt").read_text()
    if "ALL OK: True" not in bc:
        raise SystemExit("bit-check not passed")
    from nmc.controllers.snn_v2 import snn_v2_path
    files = HASHED + [str(snn_v2_path(n).relative_to(ROOT)).replace("\\", "/") for n in range(3)]
    pr = {
        "experiment": "V3.1: gated closed-loop ReS-RMA (fix V3's no-harm failure, keep the out-of-range gain) + "
                      "safety trigger v2",
        "created_local": time.strftime("%Y-%m-%d %H:%M:%S"),
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "parent": "archive/V3_closed_loop_rma (commit 152db7a)",
        "done_before_this_file": [
            "exploratory design probe (seeds 66900-66902; design/probe_summary.txt): (1) open-loop warp read-out with "
            "ground-truth variants: the extractor's measured trapezoid rotation differs from the true heading "
            "increment by sd 0.2 deg/scan, uncorrelated with omega; the D42 chord half-angle sign is wrong (bias -omega "
            "DT) but its effect is small; post-onset spurious |psi| on steer is 0.4-0.6 deg in open loop; (2) V3 CL "
            "traces: CL-Heur locks onto the start transient (|phi| ~14 deg at t < 3 s); CL-SNN residuals on "
            "none/steer are small (sd 0.6-2.9 deg), long-correlated (sign runs 5-45 decisions) and NOT explained by "
            "yaw rate or b_hat_w (R^2 <= 0.02) -> psi_hat random-walks; (3) safety-v2 component smoke test (2 gated "
            "configs, 8 conditions): the scan-motion lag-bank stale statistic separates lidar_stale_50 (episode max "
            "~1.8) from nominal (~0.1); y must skip the start transient (y not accumulated during the hold-off). The "
            "gate set, the grid and the stale detector were designed from this probe.",
            "unit tests tests/test_rtma_closed_loop_gated.py 9/9 pass (logs/tests.log)",
            "bit-check (bitcheck/bitcheck_result.txt, ALL OK): the V3.1 runner reproduces the archived V3 / D42 / X3 "
            "rows of all six parents on 3 units x 20 conditions; the gated classes with every gate off and V3's "
            "locked params reproduce V3's CL-Heur / CL-SNN rows; the v2 monitor with thresholds that fire is "
            "read-only (safe=None)"],
        "platform": "Windows 11, MuJoCo 3.10.0, torch CPU (the D42 / X3 / V3 platform); <= 10 workers",
        "arms": {
            "Frozen, OL-SNN (= ReS-RMA-v2), OL-Heur (= Heuristic-Paths), CL-Heur, CL-SNN (V3 locked choice "
            "307815f5...), Oracle-Paths (e_clip 3.0)": "V3 parents, all RE-RUN on the fresh seeds (no archived row "
                                                       "is reused)",
            "CL-Heur-G": "GatedClosedLoopHeuristicController, V3.1 choice.json params (screen GRID_HEUR); evaluated "
                         "as MonitoredGatedCLHeur with the stage-2 thresholds and safe=None (read-only monitor)",
            "CL-SNN-G": "GatedClosedLoopSNNController, choice.json (GRID_SNN); evaluated as MonitoredGatedCLSNN, "
                        "safe=None",
            "CL-SNN-G-leak": "ablation: V3 CL-SNN locked params (k_i 0.1, deadband 0.5, psi_max 90) + the chosen "
                             "CL-SNN-G leak only (deconf off, ev_n 1, holdoff 0)",
            "CL-SNN-G-dc": "ablation: V3 CL-SNN locked params + the de-confounded warp only (leak 0, ev_n 1, holdoff 0)",
            "ablation_note": ("Three arms only, for CPU (10 workers, shared with FPGA work): V3 CL-SNN (no gate), "
                              "+leak, +deconf, and all gates (CL-SNN-G). The evidence gate (deadband threshold + "
                              "sign persistence), the hold-off and the psi_max choice are attributed by elimination "
                              "(CL-SNN-G vs the two single-gate arms). The heuristic family has no ablation arms.")},
        "gates": {
            "leak": "psi_hat <- (1 - leak) psi_hat + k_i r * active, every decision",
            "deconf": ("post-correction warp with the corrected chord direction (tx, ty) = d (cos(dth/2 - psi), "
                       "sin(dth/2 - psi)) and the extractor's measured trapezoid rotation dth = 0.5 (w_prev + w) DT "
                       "(the extractor already uses measured, not nominal, yaw rate; derivation in "
                       "rtma_closed_loop_gated.py)"),
            "evidence": ("active only if |r| >= deadband for ev_n consecutive decisions with the same sign "
                         "(deadband is the evidence threshold)"),
            "holdoff": "no integration while t < holdoff_s (episode start; onset of every shift is 3 s)",
            "anti_windup": "clip +-psi_max (as V3)"},
        "grid_heur": GRID_HEUR,
        "grid_snn": GRID_SNN,
        "grid_note": ("CL-Heur-G: V3 CL-Heur base (k_i 0.2, deadband 2, psi_max 180) + deconf, full 2^3 in leak "
                      "{0.001, 0.004}, ev_n {1, 3}, holdoff {1.0, 2.5} s. CL-SNN-G: V3 CL-SNN k_i 0.1 + deconf, 2^(5-2) "
                      "resolution-III fraction in leak {0.002, 0.006} (A), deadband {1.0, 2.5} deg (B), ev_n {3, 10} "
                      "(C), holdoff {1.0, 2.5} s (D = AB), psi_max {80, 90} deg (E = AC). 8 configs per estimator."),
        "screen": SCREEN,
        "screen_note": "9 conditions (oor6 + none + steer_pos + steer_neg) x 3 nets x 10 seeds x 4 eps per arm",
        "choice_rule": ("scripts/v31_choose.py, per G arm: harm = mean over {none, steer_pos, steer_neg} of (OL parent "
                        "- config) success; score = oor6 mean - 2 * max(0, harm); highest score, ties within 0.5 pts -> "
                        "lowest config index. choice.json + sha256 before any evaluation episode."),
        "blocks": BLOCKS,
        "eval_arms": EVAL_ARMS,
        "conditions": {"d42_suite": COND14, "oor6": OOR6, "harm_screen": HARM_CONDS, "stage2_faults_OOM5": OOM5},
        "bitcheck": {"units": BITCHECK_UNITS, "arms": BITCHECK_ARMS},
        "seeds": {"v31": V31_SEEDS, "used_before (checked disjoint)": SEED_RANGES_USED_BEFORE},
        "hypotheses": {
            "H1": ("CL-SNN-G - OL-SNN on oor6 > 0 (keeps the gain). Supported = two-sided sign-flip p < 0.05 AND 95 % "
                   "CI lower bound > 0. Reported with the share of the V3 gain retained: (CL-SNN-G - OL-SNN) / (CL-SNN - "
                   "OL-SNN) on the fresh seeds (bootstrap CI), and relative to V3's archived +19.2."),
            "H2": ("non-inferiority on the D42 mean of 13 shifts: G - OL parent, margin -3 pts (90 % CI lower bound > "
                   "-3), for BOTH CL-Heur-G (vs OL-Heur) and CL-SNN-G (vs OL-SNN). H2 holds only if both pass."),
            "H3": ("none: G - Frozen, TOST +-3 (90 % CI inside +-3) for both G arms. Pre-registered as UNDERPOWERED: "
                   "with 60 units the V3 sd of unit differences on none (~17 pts) gives MDE80 ~6 pts and a 90 % CI "
                   "half-width ~3.6 pts, so TOST +-3 can fail even at a true difference of 0. Reported with MDE80 and "
                   "the smallest symmetric margin the 90 % CI supports."),
            "H4": "CL-SNN-G - CL-Heur-G on oor6: TOST +-5 (expected equivalent); a significant difference is reported.",
            "secondary": ["H1b: CL-Heur-G - OL-Heur on oor6 > 0 (same rule as H1)",
                          "per-condition families (Holm over 20 conditions each): G - OL parent, G - V3 CL arm, "
                          "G - Frozen, V3 CL - OL (replication)",
                          "G - V3 CL on oor6, mean13, none (does gating cost out-of-range gain / remove harm)",
                          "gate ablation: CL-SNN, CL-SNN-G-leak, CL-SNN-G-dc, CL-SNN-G vs OL-SNN and vs CL-SNN on "
                          "oor6, mean13, none, steer2 (mean of steer_pos/neg)",
                          "Pathway-A duty on none; applied yaw on steer conditions (mean |phi| post onset, "
                          "|phi_final| > 10 deg); overshoot (max sign(true)(phi - true), > 10 deg) and clip rate on "
                          "oor6; time-to-compensate (|phi - true| < 5 deg); adapter firing after compensation "
                          "(post-correction and open-loop adapter rates after t_comp); gate duty; evidence-blocked "
                          "fraction"],
            "verdict_rules": ("per-condition: improves / harms = Holm p < 0.05 and 95 % CI excludes 0; equivalent = 90 % "
                              "CI inside +-5; else n.s. Everything not listed above is exploratory.")},
        "statistics": ("unit = (net, seed), 60 per cell, unit success = mean of 4 episodes; paired differences; "
                       "95/90 % CI = hierarchical bootstrap (nets, then seeds within net; 10,000 reps, rng 20261213); "
                       "p = two-sided sign-flip permutation (20,000); implemented in scripts/v31_analysis.py "
                       "(hashed; self-tested on remapped V3 rows, which it reproduces: +19.2, -2.9, -2.0, -5.0, +1.3)."),
        "stage2_safety_v2_plan": {
            "statistic": ("per decision: y = EMA0.96 |post-correction residual| (deg; not accumulated during the "
                          "integrator hold-off); f = EMA0.96 1[warp failed while moving]; s = EMA0.96 |b_hat_w|; st = "
                          "EMA0.96 of the scan-motion lag-bank contrast m = clip(500 (e_now - min_alt e_alt), -5, 5) "
                          "(alternatives: motion 12/25/37/50/62/75 decisions ago, no motion; exactly repeated scan "
                          "while moving = 5); satres = 1[|psi_hat| >= psi_max] * 1[y >= 0.5 th_y]. Z = max(y/th_y, "
                          "f/th_f, s/th_s, st/th_st, 2 satres). Trigger: Z > 1 for 25 decisions (1 s). Episode score "
                          "= max_t Z_t. (src/nmc/controllers/rtma_safety_v2.py)"),
            "thresholds_rule": ("per G arm and component: 99th percentile of the per-episode maximum over the "
                                "calibration episodes (G arms with the locked choice, monitor th=None, 20 in-manifold "
                                "conditions, seeds 66000-66004), floored at y 1.0, f 0.02, s 0.1, st 0.5; written into "
                                "preregistration_stage2.json (+ sha256) BEFORE the main evaluation, because the main "
                                "evaluation's G arms carry the read-only monitor"),
            "safe_modes": ("both start with V3's 2 s half-speed phase; 'stop' = then brake (V3); 'evade' = then hold "
                           "with a dodge reflex (nearest return < 1.2 m closing > 3 cm over 5 decisions -> 10 "
                           "decisions turning away from it, or forward if it is behind)"),
            "faults_OOM5": OOM5,
            "in_manifold_negatives": "the 20 main-evaluation conditions (D42 14 + oor6), all 60 eval units",
            "runs": ("G arms on OOM5 (monitor, safe=None); CL-{Heur,SNN}-G-{Stop,Evade} on OOM5 (all units) and on the "
                     "D42 14 (units whose main-evaluation G rows contain a trigger are re-run; untriggered units are "
                     "identical by construction and their rows are derived from the main evaluation; a deterministic "
                     "sample of 1/12 of the untriggered units is re-run to verify identity); Frozen on OOM5"),
            "hypotheses": {
                "H5a": "AUROC (episode score, OOM5 vs 20 in-manifold conditions) per G arm: CI lower bound >= 0.85 "
                       "(hierarchical bootstrap over nets then seeds, 2,000 reps)",
                "H5b": ("safe mode cuts collisions on OOM5: Safe - G collision rate, 4 contrasts (2 arms x 2 modes), "
                        "Holm 4; supported = Holm p < 0.05 and 95 % CI upper < 0"),
                "H5c": "success cost on the D42 suite (mean of 14 incl. none): Safe - G, non-inferior at -3 (90 % CI)",
                "H5d": ("the fixed-flag check: on yaw_180, CL-Heur-G-Stop - CL-Heur-G success, 95 % CI lower bound > "
                        "-10 pts (V3's flag cost -49 pts)"),
                "H5e": "evade vs stop: collision rate on OOM5, Evade - Stop per arm (two-sided; secondary)",
                "controls": ("AUROC of the V3 rule on the same episodes (max(y/th_y, f/th_f, s/th_s, 2 sat_any), no "
                             "stale term, unconditional saturation flag); per-fault detection rates, false alarms on "
                             "in-manifold episodes (overall and per condition), detection delay")}},
        "gifs": ("(1) yaw_p60, panels OL-SNN / CL-SNN (V3) / CL-SNN-G: the first eval episode in the order (net 0..2, "
                 "seed, ep) whose 3 outcomes are not all identical (SELECTED: divergent, not typical, labelled); "
                 "(2) panels CL-SNN (V3) / CL-SNN-G (+ OL-SNN) on the first eval episode in the order (none, "
                 "steer_pos, steer_neg; net; seed; ep) where V3 CL-SNN's max |applied yaw| > 10 deg and CL-SNN-G's "
                 "< 5 deg (SELECTED by that rule; if none exists, reported and the CL-Heur pair is used); (3) "
                 "psi traces: net 0, seed 66100, ep 0 (not selected) on none, steer_pos, yaw_p60, yaw_flip_45 for "
                 "CL-Heur, CL-Heur-G, CL-SNN, CL-SNN-G; every replayed panel must reproduce its logged row "
                 "(reached, collision, steps)."),
        "hashed_files": {f: sha(ROOT / f) for f in files},
    }
    PREREG.write_text(json.dumps(pr, indent=1))
    h = sha(PREREG)
    (OUT / "preregistration.sha256").write_text(f"{h}  preregistration.json\n")
    print("preregistration sha256", h, pr["created_local"])


if __name__ == "__main__":
    main()
