"""V3 pre-registration: writes archive/V3_closed_loop_rma/preregistration.json + .sha256.
Must run BEFORE the first screening or evaluation episode (refuses to overwrite / refuses if rows exist).

  python scripts/v3_prereg.py
"""
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
from v3_runner import (BITCHECK, BITCHECK_UNITS, BLOCKS, CL_GRID, COND14, D42_YAW4, DOSE, OOR6, ORACLE_E_CLIP,  # noqa: E402
                       OUT, PREREG, PROBE, RES, SCREEN)

HASHED = [
    # shared sources (unchanged; imported)
    "src/nmc/controllers/rtma.py", "src/nmc/controllers/rtma_heuristic.py", "src/nmc/controllers/snn_v2.py",
    "src/nmc/controllers/thresh_integral.py", "src/nmc/envs/go2_nav_env.py", "src/nmc/encoding/lidar_events.py",
    "scripts/rtma_v2_eval.py", "scripts/p2_shifts.py", "scripts/x3_runner.py", "scripts/r4_shift_gifs.py",
    # reused rows + locked upstream choices
    "archive/RTMA_v2_heavy/eval_v2_primary.csv", "archive/RTMA_v2_heavy/preregistration.json",
    "archive/X3_nav_heuristic_control/results/eval_primary.csv",
    "archive/X3_nav_heuristic_control/results/eval_optional.csv",
    "archive/X3_nav_heuristic_control/choice.json", "archive/X3_nav_heuristic_control/preregistration.json",
    # new V3 code
    "src/nmc/controllers/rtma_closed_loop.py", "scripts/v3_runner.py", "scripts/v3_choose.py",
    "scripts/v3_analysis.py", "scripts/v3_prereg.py", "tests/test_rtma_closed_loop.py",
    # V3 stage-0 evidence
    "archive/V3_closed_loop_rma/PLAN.md", "archive/V3_closed_loop_rma/bitcheck/bitcheck_result.txt",
    "archive/V3_closed_loop_rma/design/probe_summary.txt",
] + [f"archive/S5_integral_threshold/loadings/snn_v2_seed{n}_loading.npz" for n in range(3)] \
  + [f"assets/rtma/s1_jrtma_net{n}.pt" for n in range(3)] + [f"assets/rtma/s2_res_rma_v2_net{n}.pt" for n in range(3)]


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    if PREREG.exists():
        raise SystemExit("preregistration.json exists (locked)")
    if any((RES / n).exists() for n in ("screen.csv", "eval_d42.csv", "eval_oor.csv", "eval_dose.csv")):
        raise SystemExit("screen/eval rows already exist: too late to pre-register")
    bc = (OUT / "bitcheck" / "bitcheck_result.txt").read_text()
    if "ALL OK: True" not in bc:
        raise SystemExit("bit-check not passed")
    from nmc.controllers.snn_v2 import snn_v2_path
    files = HASHED + [str(snn_v2_path(n).relative_to(ROOT)).replace("\\", "/") for n in range(3)]
    pr = {
        "experiment": "V3: closed-loop predictive-coding RMA (ReS-RMA v3) on LiDAR mount yaw",
        "created_local": time.strftime("%Y-%m-%d %H:%M:%S"),
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "plan": "archive/V3_closed_loop_rma/PLAN.md (ideas I6; I4 = stage 4, separate addendum)",
        "done_before_this_file": [
            "unit tests tests/test_rtma_closed_loop.py 7/7 pass (psi_hat=0 -> post contrasts bit-identical to raw; "
            "whole-bin rotation with psi_hat = true yaw -> post contrasts == nominal raw contrasts exactly; MuJoCo "
            "yaw 60 with psi_hat = 60 -> null residual; closed_loop=False / k_i=0 -> actions, logits, e_hat "
            "bit-identical to X3 Heuristic-Paths and D42 ReS-RMA-v2; integrator arithmetic)",
            "bit-check (bitcheck/bitcheck_result.txt, ALL OK): this runner reproduces D42 Frozen / ReS-RMA-v2 and "
            "X3 Heuristic-Paths / Oracle-Paths (e_clip 3.0) rows on 3 units x 14 conditions x 4 eps; CL-Heur and "
            "CL-SNN with closed_loop=False, k_i=0 reproduce Heuristic-Paths / ReS-RMA-v2 rows",
            "exploratory probe (seeds 65900-65901, 2 eps per unit; design/probe_rows.csv, design/probe_summary.txt) "
            "used ONLY to fix lag_comp (see cl_grid) and check the code runs on the new conditions"],
        "platform": "Windows 11, MuJoCo 3.10.0, torch CPU = D42 / X3 platform (PC 1)",
        "arms": {
            "Frozen": "D42 rows on the 14 D42 conditions (bit-checked); new rows on the new conditions",
            "OL-SNN = ReS-RMA-v2": "D42 RTMAController(res_rma_v2, e_clip 1.8); D42 rows reused on the D42 suite",
            "OL-Heur = Heuristic-Paths": "X3 HeuristicRTMAController(heuristic, use_manifold=False, X3 choice c5, "
                                         "e_clip 1.8); X3 rows reused on the D42 suite",
            "CL-Heur": "ClosedLoopHeuristicController: Heuristic-Paths + closed-loop yaw (choice.json params)",
            "CL-SNN": "ClosedLoopSNNController: ReS-RMA-v2 + closed-loop yaw from a 2nd frozen copy of the adapter "
                      "fed post-correction reafference (choice.json params); no retraining",
            "Oracle-Paths": f"X3 Oracle-Paths (oracle e, z = 0) with e_clip {ORACLE_E_CLIP} so 60/75 deg are not "
                            "clipped; identical to X3's e_clip 1.8 on the D42 suite (bit-checked); X3 rows reused"},
        "closed_loop": ("phi_t = psi_hat_t if |psi_hat_t| >= 2 deg else 0 (applied in Pathway A, no e_clip); prev and "
                        "current RAW scans both un-rotated by phi_t; D42 warp-contrast EMA on that pair; psi_res = X3 "
                        "vertex (tau_y 0.08, +-45) [CL-Heur] or 30 * e_post[2] of the post adapter [CL-SNN]; "
                        "r = psi_res if |psi_res| >= deadband else 0; psi_hat <- clip((1-leak) psi_hat + k_i r, "
                        "+-psi_max). Steer / latency / z / Pathway B exactly as the open-loop parent."),
        "cl_grid": CL_GRID,
        "cl_grid_note": ("k_i {0.1, 0.2, 0.4} per decision (25 Hz) x a 2^(3-1) half fraction of deadband {0.5, 2} "
                         "deg, psi_max {90, 180} deg, leak {0, 0.002} per decision (leak = -(deadband x psi_max) in "
                         "+-1 coding) = 12 configs per CL arm (PLAN.md lists the full 24; halved for compute)"),
        "screen": SCREEN,
        "screen_note": "11 conditions x 3 nets x 10 seeds x 4 eps per arm; seeds disjoint from D42 63000+, X3 64000+",
        "choice_rule": ("scripts/v3_choose.py, per CL arm: score = mean screening success over the 10 yaw conditions "
                        "(OOR6 + D42 yaw4) - 2 * max(0, parent none - config none); highest score; ties within 0.5 "
                        "pts -> lowest config index. choice.json + sha256 written before any evaluation episode."),
        "conditions": {"d42_suite": COND14, "out_of_range_yaw_oor6": OOR6, "d42_yaw4": D42_YAW4, "dose_extra": DOSE,
                       "definitions": {"yaw_p60 / yaw_m60 / yaw_p75": "lidar_yaw +60 / -60 / +75 deg from 3 s",
                                       "yaw_m45": "D42 spec yaw_m45 (lidar_yaw -45 from 3 s)",
                                       "yaw_ramp": "lidar_yaw 0 -> +60 deg linearly from 3 s to 60 s",
                                       "yaw_flip_45": "lidar_yaw +45 from 3 s, -45 from 12 s",
                                       "yaw_p15": "D42 spec yaw_p15 (dose-response point only)"}},
        "blocks": BLOCKS,
        "bitcheck": {"units": BITCHECK_UNITS, "arms": BITCHECK},
        "probe": PROBE,
        "seeds": {"probe": PROBE["seeds"], "screen": SCREEN["seeds"], "eval": [63000, 63019],
                  "note": "env seed = 100*seed + ep; controller seed = unit seed"},
        "hypotheses": {
            "H1": "CL-Heur - OL-Heur > 0 on oor6 (mean of the 6 out-of-range yaw conditions). Family H (Holm 2).",
            "H2": "CL-SNN - OL-SNN > 0 on oor6. Family H (Holm 2).",
            "H3": ("CL-SNN - CL-Heur on oor6: equivalence within +-5 pts (TOST, 90 % CI). A significant difference "
                   "(p < 0.05, 95 % CI excludes 0) in either direction is reported as such."),
            "H4": ("no harm: (a) D42 mean of 13 shifts, CL - OL non-inferior with margin -3 pts (90 % CI lower bound "
                   "> -3) for both CL arms; (b) none: CL - Frozen TOST +-5 for both CL arms."),
            "H5": "safety trigger: separate addendum (preregistration_stage4.json) written before stage 4 runs",
            "exploratory": ["dose-response 0..75 deg (none, yaw_p15, lidar_yaw_pos, lidar_yaw_45, yaw_p60, yaw_p75) "
                            "and negative side", "per-condition contrasts", "time-to-compensate (|phi - true| < 5 deg)",
                            "oscillation index (sign changes of applied yaw per s; direction reversals of psi_hat)",
                            "integrator gating duty and post-adapter firing (CL-SNN vs OL-SNN)",
                            "share of the OL -> Oracle-Paths headroom closed on oor6"]},
        "statistics": ("unit = (net, seed), 60 per cell, unit success = mean of 4 episodes; paired differences; "
                       "95/90 % CI = hierarchical bootstrap (nets, then seeds within net; 10,000 reps, rng 20261212); "
                       "p = two-sided sign-flip permutation (20,000); Holm within family; H1/H2 supported = Holm p < "
                       "0.05 and 95 % CI lower bound > 0; per-condition verdict improves/harms = Holm p < 0.05 and 95 % "
                       "CI excludes 0, equivalent = 90 % CI within +-5, else n.s. Implemented in scripts/v3_analysis.py "
                       "(hashed)."),
        "gifs": ("(1) yaw_p60 replay, 4 panels OL-SNN / CL-SNN / OL-Heur / CL-Heur, same seed: the first eval "
                 "episode in the order (net 0..2, seed, ep) whose 4 outcomes are not all identical (SELECTED, "
                 "labelled); (2) an animated dose-response; psi_hat(t) traces: net 0 seed 63000 ep 0-1 (not selected) "
                 "on yaw_p60, yaw_m60, yaw_ramp, yaw_flip_45; every replayed panel must reproduce its logged row "
                 "(reached, collision, steps)."),
        "hashed_files": {f: sha(ROOT / f) for f in files},
    }
    PREREG.write_text(json.dumps(pr, indent=1))
    h = sha(PREREG)
    (OUT / "preregistration.sha256").write_text(f"{h}  preregistration.json\n")
    print("preregistration sha256", h, pr["created_local"])


if __name__ == "__main__":
    main()
