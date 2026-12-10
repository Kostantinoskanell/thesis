"""X3 pre-registration: writes archive/X3_nav_heuristic_control/preregistration.json + .sha256.
Must run BEFORE the first screening or evaluation episode (refuses to overwrite).

  python scripts/x3_prereg.py
"""
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from x3_runner import BITCHECK_UNITS, BLOCKS, COND14, OUT, PREREG, RES, SCREEN, SCREEN_GRID  # noqa: E402

HASHED = [
    "src/nmc/controllers/rtma.py", "src/nmc/controllers/rtma_heuristic.py", "src/nmc/controllers/snn_v2.py",
    "src/nmc/controllers/thresh_integral.py", "src/nmc/envs/go2_nav_env.py", "src/nmc/encoding/lidar_events.py",
    "scripts/rtma_v2_eval.py", "scripts/p2_shifts.py",
    "scripts/x3_runner.py", "scripts/x3_choose.py", "scripts/x3_analysis.py", "scripts/x3_probe.py",
    "scripts/x3_probe_analysis.py",
    "archive/RTMA_v2_heavy/eval_v2_primary.csv", "archive/RTMA_v2_heavy/preregistration.json",
    "archive/X3_nav_heuristic_control/bitcheck/bitcheck_result.txt",
    "archive/X3_nav_heuristic_control/design/probe_summary.txt",
] + [f"archive/S5_integral_threshold/loadings/snn_v2_seed{n}_loading.npz" for n in range(3)] + [f"assets/rtma/s1_jrtma_net{n}.pt" for n in range(3)] + [f"assets/rtma/s2_res_rma_v2_net{n}.pt" for n in range(3)]


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    if PREREG.exists():
        raise SystemExit("preregistration.json exists (locked)")
    if (RES / "screen.csv").exists() or (RES / "eval_primary.csv").exists():
        raise SystemExit("screen/eval rows already exist: too late to pre-register")
    sys.path.insert(0, str(ROOT / "src"))
    from nmc.controllers.snn_v2 import snn_v2_path
    files = HASHED + [str(snn_v2_path(n).relative_to(ROOT)).replace("\\", "/") for n in range(3)]
    pr = {
        "experiment": "X3: heuristic-estimator control for the navigation spiking RMA (D42)",
        "created_local": time.strftime("%Y-%m-%d %H:%M:%S"),
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "why": ("D42's RTMAController acts through z (threshold manifold; latency only, latency_manifold=True), "
                "Pathway A (hand-designed LiDAR un-rotation by e_hat[2]) and Pathway B (hand-designed Jacobian "
                "trim by e_hat[0]). No D42 arm drove those pathways with a hand-crafted estimator (X2 analogue)."),
        "done_before_this_file": [
            "exploratory feature probe (seeds 64900-64901, ReS-RMA-v2 behaviour policy; design/probe_summary.txt) "
            "used to fix s_y=+1, k_y=1, tau_l=0.02 and to centre the screening grid",
            "bit-check (bitcheck/bitcheck_result.txt): this runner reproduces D42 Frozen / ReS-RMA-v2 / Oracle-TM "
            "rows on 3 units x 14 conditions x 4 eps each (504 rows per arm), and the oracle-estimator subclass "
            "reproduces Oracle-TM rows; ALL OK"],
        "platform": "PC 1 (Windows 11, MuJoCo 3.10.0, torch 2.13.0+cpu, numpy 2.4.6) = D42's platform",
        "arms": {
            "Frozen / ReS-RMA-v2 / Oracle-TM": "D42 rows reused from eval_v2_primary.csv (bit-check passed)",
            "Heuristic-TM": "HeuristicRTMAController(estimator=heuristic, use_manifold=True, params=choice.json)",
            "Heuristic-Paths": "same heuristic e_hat, use_manifold=False (z = 0); Pathways A and B only",
            "ReS-RMA-v2-NoPaths": "RTMAController(res_rma_v2, sensory_realign=False, jacobian_alpha=0.0): z only",
            "Oracle-Paths (optional block)": "oracle e_hat, z = 0; Pathways A and B only"},
        "heuristic": ("e0 = k_s*b_s/0.7 (b_s = b_hat_w, or extra EMA lam_s); e2 = s_y*k_y*psi*/30 with psi* the "
                      "parabolic vertex of yaw_ema contrasts on [-30,-15,0,15,30] deg if min contrast < -tau_y else 0 "
                      "(clip +-45); e1 = k_l*d*/25, d* the vertex of [0, lat_ema] on taps [0,5,..,25] if min < -tau_l "
                      "(clip 0..30). Downstream (priv_enc masking, Pathway deadzones 2 deg / 0.08, e_clip 1.8) = D42."),
        "screen_grid": SCREEN_GRID,
        "screen": SCREEN,
        "screen_note": "2^(4-1) fractional factorial (D = ABC); 14 conditions x 3 nets x 5 seeds x 4 eps",
        "choice_rule": ("scripts/x3_choose.py: eligible if screening none success >= Frozen screening none - 5 pts; "
                        "pick highest mean success over the 13 shifts; ties within 0.5 pts -> lowest config index; "
                        "Heuristic-Paths uses the same params. choice.json + sha256 written before evaluation."),
        "blocks": BLOCKS,
        "bitcheck_units": BITCHECK_UNITS,
        "conditions": COND14,
        "seeds": {"probe": [64900, 64901], "screen": SCREEN["seeds"], "eval": [63000, 63019],
                  "note": "env seed = 100*seed + ep; D42 eval 63000-63019 (dose 63100-63109); screening disjoint"},
        "questions": {
            "P1": "Heuristic-TM - Frozen, mean success over 13 shifts (Family A, Holm 2)",
            "P2": ("ReS-RMA-v2 - Heuristic-TM: mean over 13 shifts (Family A, Holm 2, + TOST +-5) and per condition "
                   "(Family B, Holm 14, + TOST +-5 each)"),
            "P3": ("share of Oracle-TM headroom (mean13 (X - Frozen) / mean13 (Oracle-TM - Frozen)) for Heuristic-TM "
                   "and ReS-RMA-v2, and their difference; hierarchical bootstrap 95 % CIs"),
            "secondary": ["P1 per shift (Holm 13)",
                          "pathway decomposition, each Holm 14 + mean13: Heuristic-Paths - Frozen; Heuristic-TM - "
                          "Heuristic-Paths; ReS-RMA-v2-NoPaths - Frozen; ReS-RMA-v2 - ReS-RMA-v2-NoPaths; ReS-RMA-v2 - "
                          "Heuristic-Paths; (optional) Oracle-Paths - Frozen; Oracle-TM - Oracle-Paths",
                          "nominal safety: none, X - Frozen TOST +-5 for Heuristic-TM, Heuristic-Paths, NoPaths, "
                          "Oracle-Paths",
                          "MDE (80 % power, alpha 0.05 and Holm-adjusted) per contrast"]},
        "statistics": ("unit = (net, seed), 60 per cell, unit success = mean of 4 episodes; paired differences; "
                       "95/90 % CI = hierarchical bootstrap (nets, then seeds within net; 10,000 reps, rng 20261210); "
                       "p = two-sided sign-flip permutation on unit differences (20,000); Holm within family; "
                       "verdict improves/harms = Holm p < 0.05 and 95 % CI excludes 0; equivalent = 90 % CI within "
                       "+-5; else n.s. Rows deduplicated on (arm, cond, net, seed, ep). Implemented in "
                       "scripts/x3_analysis.py (hashed)."),
        "gifs": ("side-by-side Frozen / ReS-RMA-v2 / Heuristic-TM, one yaw and one steer-bias episode, same seed; "
                 "selection rule: the first eval episode (order cond, net 0..2, seed, ep) where the replayed rows "
                 "of all three arms match the logged rows and the three outcomes are not all identical; labelled "
                 "as selected (not typical); plus an animated forest plot"),
        "hashed_files": {f: sha(ROOT / f) for f in files},
    }
    PREREG.write_text(json.dumps(pr, indent=1))
    h = sha(PREREG)
    (OUT / "preregistration.sha256").write_text(f"{h}  preregistration.json\n")
    print("preregistration sha256", h, pr["created_local"])


if __name__ == "__main__":
    main()
