"""Pre-registration SHA-256 lock for L-RTMA Locomotion & Full-Stack Navigation Suite."""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "archive/LRTMA_locomotion"


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    lock_files = [
        "src/nmc/locomotion/lrtma.py",
        "scripts/lrtma_collect.py",
        "scripts/lrtma_train_stage1.py",
        "scripts/lrtma_train_stage2.py",
        "scripts/lrtma_eval.py",
    ]
    for s in (0, 1, 2):
        lock_files.extend([
            f"assets/lrtma/t2c_sp_s{s}.pt",
            f"assets/lrtma/s1_popsan_tm_s{s}.pt",
            f"assets/lrtma/s2_res_rma_s{s}.pt",
            f"assets/lrtma/s2_re_sma_s{s}.pt",
            f"assets/lrtma/s2_cnn_rma_s{s}.pt",
            f"assets/lrtma/s2_raw_s_rma_s{s}.pt",
        ])

    hashes = {}
    for rel in lock_files:
        p = ROOT / rel
        if not p.exists():
            raise FileNotFoundError(f"Missing required pre-reg file: {rel}")
        hashes[rel] = sha256_file(p)

    prereg = {
        "study": "LRTMA_locomotion_and_fullstack_navigation",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "loco_arms": [
            "Frozen", "L-RSTDP", "L-Raw-S-RMA", "L-ReS-RMA-Shuf",
            "L-Re-SMA", "L-ReS-RMA", "L-ReS-RMA-INT8", "L-CNN-RMA", "L-Oracle-TM",
        ],
        "loco_conds": [
            "none", "weak_RL_0.6", "weak_FR_0.5", "weak_FL_0.5", "weak_RL_0.35",
            "weak_FL_RL_0.6", "weak_FR_RL_0.55", "mid_stride_injury", "ice_0.15", "payload_4kg",
        ],
        "loco_protocol": {
            "walker_seeds": [0, 1, 2], "commands": 16, "ep_seeds_per_cmd": 2,
            "seed_start": 71000, "paired_units_per_cell": 96, "total_eps": 8640,
            "primary_metric": "task_fail = fell OR (xy_err > 0.35 m/s) (exact L9b/L-B metric)",
        },
        "fullstack_nav_arms": [
            "Frozen", "L-RSTDP", "L-Re-SMA", "L-ReS-RMA", "L-ReS-RMA-INT8", "L-CNN-RMA", "L-Oracle-TM",
        ],
        "fullstack_nav_conds": ["nav_none", "nav_actuator_asym", "nav_weak_RL_0.5"],
        "fullstack_nav_protocol": {
            "nets": [0, 1, 2], "seed_start": 72000, "n_seeds": 15, "n_eps": 4,
            "paired_units_per_cell": 45, "eps_per_cell": 180, "total_eps": 3780,
        },
        "file_sha256": hashes,
    }
    raw = json.dumps(prereg, indent=2).encode("utf-8")
    p_json = OUT_DIR / "preregistration.json"
    p_json.write_bytes(raw)
    digest = hashlib.sha256(raw).hexdigest()
    (OUT_DIR / "preregistration.sha256").write_text(f"{digest}  preregistration.json\n", encoding="utf-8")
    print(f"Locked {len(hashes)} files -> {p_json}\nSHA-256: {digest}")


if __name__ == "__main__":
    main()
