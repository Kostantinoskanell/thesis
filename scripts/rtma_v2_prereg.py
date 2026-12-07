"""Pre-registration lock for RTMA v2 Heavy Stress-Test Suite (32,640 paired episodes).

Hashes every source file, Stage-1 checkpoint, and Stage-2 v2 checkpoint strictly BEFORE
any closed-loop evaluation episode on seeds 63000..63109 is executed.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "archive/RTMA_v2_heavy"


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    lock_files = [
        "src/nmc/controllers/rtma.py",
        "scripts/rtma_train_stage2_v2.py",
        "scripts/rtma_v2_eval.py",
        "scripts/rtma_v2_stats.py",
    ]
    for n in (0, 1, 2):
        lock_files.extend([
            f"assets/snn_v2/snn_v2_seed{n}.pt",
            f"archive/S5_integral_threshold/loadings/snn_v2_seed{n}_loading.npz",
            f"assets/rtma/s1_jrtma_net{n}.pt",
            f"assets/rtma/s2_res_rma_v2_net{n}.pt",
            f"assets/rtma/s2_re_sma_v2_net{n}.pt",
            f"assets/rtma/s2_cnn_rma_jrtma_net{n}.pt",
        ])

    hashes = {}
    for rel in lock_files:
        p = ROOT / rel
        if not p.exists():
            raise FileNotFoundError(f"Missing required pre-reg file: {rel}")
        hashes[rel] = sha256_file(p)

    prereg = {
        "study": "RTMA_v2_heavy_stress_and_fpga_int8",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "description": (
            "Heavy pre-registered evaluation of ReS-RMA v2 (dual-bank heterogeneous bipolar ALIF, "
            "0 online weight writes), ReS-RMA-v2-INT8 (FPGA-exact int8 + Q8.16 fixed-point), "
            "and Re-SMA v2 (decoupled 704-synapse 3-factor SMA, fixing v1 z_to_e coupling), "
            "vs Frozen, D34-Integral, ReS-RMA-v2-Shuf, CNN-RMA, and Oracle-TM."
        ),
        "primary_arms": [
            "Frozen", "D34-Integral", "ReS-RMA-v2-Shuf", "Re-SMA-v2",
            "ReS-RMA-v2", "ReS-RMA-v2-INT8", "CNN-RMA", "Oracle-TM",
        ],
        "batch_A_conds": [
            "none", "steer_pos", "steer_neg", "steer_extreme",
            "lidar_yaw_pos", "lidar_yaw_neg", "lidar_yaw_45", "cmd_latency",
        ],
        "batch_B_conds_zero_shot_ood": [
            "compound_sb_lat", "compound_sb_yaw", "triple_shift",
            "steer_flip", "yaw_flip", "onset_offset_onset",
        ],
        "batch_C_dose_conds": [
            "steer_m095", "steer_m045", "steer_m025", "steer_p025", "steer_p045",
            "yaw_m45", "yaw_m15", "yaw_p15",
        ],
        "primary_seeds": {"nets": [0, 1, 2], "seed_start": 63000, "n_seeds": 20, "n_eps": 4,
                          "units_per_cell": 60, "eps_per_cell": 240, "total_eps": 26880},
        "dose_seeds": {"nets": [0, 1, 2], "seed_start": 63100, "n_seeds": 10, "n_eps": 4,
                       "arms": ["Frozen", "D34-Integral", "Re-SMA-v2", "ReS-RMA-v2", "CNN-RMA", "Oracle-TM"],
                       "total_eps": 5760},
        "hypotheses": {
            "H1_safety": "ReS-RMA-v2 and ReS-RMA-v2-INT8 TOST-equivalent to Frozen within +-5 pts on none.",
            "H2_fpga_int8_parity": "ReS-RMA-v2-INT8 TOST-equivalent to Float ReS-RMA-v2 within +-5 pts across shifts.",
            "H3_resma_v2_fix": "Re-SMA-v2 eliminates v1 steer_neg collapse (non-inferior / positive vs Frozen).",
            "H4_resrma_v2_beats_prior": "ReS-RMA-v2 beats Frozen, ReS-RMA-v2-Shuf, and D34-Integral across symmetric, extreme OOD, compound, triple, and flipping shifts (Holm-corrected).",
            "H5_zero_forgetting": "ReS-RMA-v2 outperforms Frozen/D34 on onset_offset_onset and exhibits wake-on-shift sparsity.",
        },
        "stats_protocol": {
            "unit": "(net, seed) paired mean over 4 eps",
            "test": "two-sided paired sign-flip permutation (20,000 flips)",
            "ci": "10,000-rep bootstrap 95% CI (and 90% CI for +-5 pt TOST)",
            "multiple_testing": "Holm-Bonferroni per condition family",
        },
        "file_sha256": hashes,
    }
    raw = json.dumps(prereg, indent=2, sort_keys=False).encode("utf-8")
    p_json = OUT_DIR / "preregistration.json"
    p_json.write_bytes(raw)
    digest = hashlib.sha256(raw).hexdigest()
    (OUT_DIR / "preregistration.sha256").write_text(f"{digest}  preregistration.json\n", encoding="utf-8")
    print(f"Locked {len(hashes)} files -> {p_json}\nSHA-256: {digest}")


if __name__ == "__main__":
    main()
