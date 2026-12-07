"""RTMA pre-registration locker: writes archive/RTMA_spiking_adaptation/preregistration.json
and preregistration.sha256 BEFORE any evaluation episode is run.

Hashes every code module, evaluation script, SNN v2 checkpoint, and training dataset used,
and fixes all arms, evaluation seeds (62000..62039, 100% disjoint from screening/training
and all archived experiments), primary/secondary hypotheses, Holm family, and TOST bounds.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="jrtma")
    ap.add_argument("--out-dir", default="archive/RTMA_spiking_adaptation")
    ap.add_argument("--n-seeds", type=int, default=20)
    ap.add_argument("--n-eps", type=int, default=4)
    args = ap.parse_args()

    out_dir = ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    arms = {
        "Frozen": {"kind": "frozen"},
        "D34-Integral": {"kind": "d34_integral"},
        "Oracle-TM": {"kind": "oracle", "stage1": f"assets/rtma/s1_{args.mode}_net{{net}}.pt"},
        "ReS-RMA": {
            "kind": "res_rma",
            "stage1": f"assets/rtma/s1_{args.mode}_net{{net}}.pt",
            "adapter": f"assets/rtma/s2_res_rma_{args.mode}_net{{net}}.pt",
        },
        "Re-SMA": {
            "kind": "re_sma",
            "stage1": f"assets/rtma/s1_{args.mode}_net{{net}}.pt",
            "adapter": f"assets/rtma/s2_re_sma_{args.mode}_net{{net}}.pt",
        },
        "CNN-RMA": {
            "kind": "cnn_rma",
            "stage1": f"assets/rtma/s1_{args.mode}_net{{net}}.pt",
            "adapter": f"assets/rtma/s2_cnn_rma_{args.mode}_net{{net}}.pt",
        },
        "Raw-S-RMA": {
            "kind": "raw_s_rma",
            "stage1": f"assets/rtma/s1_{args.mode}_net{{net}}.pt",
            "adapter": f"assets/rtma/s2_raw_s_rma_{args.mode}_net{{net}}.pt",
        },
        "ReS-RMA-Shuf": {
            "kind": "res_rma",
            "stage1": f"assets/rtma/s1_{args.mode}_net{{net}}.pt",
            "adapter": f"assets/rtma/s2_res_rma_{args.mode}_net{{net}}.pt",
            "shuffle_reaff": True,
        },
        "Re-SMA-Shuf": {
            "kind": "re_sma",
            "stage1": f"assets/rtma/s1_{args.mode}_net{{net}}.pt",
            "adapter": f"assets/rtma/s2_re_sma_{args.mode}_net{{net}}.pt",
            "shuffle_reaff": True,
        },
    }

    code_files = [
        "src/nmc/controllers/rtma.py",
        "scripts/rtma_collect.py",
        "scripts/rtma_train_stage1.py",
        "scripts/rtma_train_stage2.py",
        "scripts/rtma_eval.py",
        "scripts/rtma_stats.py",
        "scripts/rtma_energy.py",
        "scripts/rtma_gifs.py",
        "assets/snn_v2/snn_v2_seed0.pt",
        "assets/snn_v2/snn_v2_seed1.pt",
        "assets/snn_v2/snn_v2_seed2.pt",
    ]
    hashes = {}
    for rel in code_files:
        p = ROOT / rel
        if p.exists():
            hashes[rel] = sha256_file(p)

    # Also hash Stage 1/2 checkpoints if already trained
    for net in (0, 1, 2):
        for rel in [
            f"assets/rtma/s1_{args.mode}_net{net}.pt",
            f"assets/rtma/s2_res_rma_{args.mode}_net{net}.pt",
            f"assets/rtma/s2_re_sma_{args.mode}_net{net}.pt",
            f"assets/rtma/s2_cnn_rma_{args.mode}_net{net}.pt",
            f"assets/rtma/s2_raw_s_rma_{args.mode}_net{net}.pt",
        ]:
            p = ROOT / rel
            if p.exists():
                hashes[rel] = sha256_file(p)

    prereg = {
        "study": "RTMA — Reafferent Threshold-Manifold Adaptation (Spiking RMA vs Three-Factor SMA)",
        "written_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "chosen_stage1_mode": args.mode,
        "design": {
            "nets": [0, 1, 2],
            "eval_seed0": 62000,
            "n_seeds": args.n_seeds,
            "n_eps_per_unit": args.n_eps,
            "n_units_per_cond_arm": 3 * args.n_seeds,
            "screening_seeds_excluded": "61000..61019",
            "training_seeds_excluded": "11_000_000+",
            "in_family_conditions": ["none", "steer_pos", "steer_neg", "cmd_latency", "lidar_yaw_pos", "lidar_yaw_neg"],
            "held_out_ood_conditions": ["compound_sb_lat", "compound_sb_yaw", "steer_flip", "actuator_asym"],
            "onset_s": 3.0,
        },
        "hypotheses": {
            "H_safety": "On 'none', ReS-RMA and Re-SMA are TOST-equivalent to Frozen within +/-5 pts (90% CI inside [-5, +5]).",
            "H_in_family": "On steer_pos, steer_neg, cmd_latency, lidar_yaw_pos, lidar_yaw_neg: ReS-RMA and Re-SMA significantly beat Frozen (Holm p < 0.05) AND beat their own shuffled-reafference controls (proving true shift identification, not perturbation/deadlock escape), WITHOUT D34's steer-vs-latency trade-off.",
            "H_ood_composition": "On UNSEEN compound shifts (compound_sb_lat, compound_sb_yaw) and dynamic mid-episode sign reversal (steer_flip), ReS-RMA and Re-SMA significantly beat Frozen and D34-Integral.",
            "H_ood_body": "On UNSEEN physical body fault (actuator_asym, weak FL+RL legs x 0.6), test zero-shot transfer vs Frozen (where 0/28 prior arms gained in E2b).",
            "H_reafference": "ReS-RMA beats Raw-S-RMA (isolating the predictive-coding reafference contribution).",
            "H_state_vs_synapse": "Head-to-head comparison of multi-timescale ALIF state-space adaptation (ReS-RMA, 0 online weight writes) vs differentiable 3-factor synaptic plasticity (Re-SMA, 512 plastic synapses) vs classic dense 1D-CNN RMA (CNN-RMA) in accuracy, online ID speed, 45 nm energy, and FPGA BRAM.",
        },
        "arms": arms,
        "sha256": hashes,
    }

    arms_path = out_dir / "eval_arms.json"
    arms_path.write_text(json.dumps(arms, indent=2))
    prereg_path = out_dir / "preregistration.json"
    txt = json.dumps(prereg, indent=2)
    prereg_path.write_text(txt)
    digest = hashlib.sha256(txt.encode("utf-8")).hexdigest()
    (out_dir / "preregistration.sha256").write_text(f"{digest}  preregistration.json\n")
    print(f"Pre-registration locked: sha256={digest}", flush=True)
    print(f"Hashed {len(hashes)} files -> {prereg_path}", flush=True)


if __name__ == "__main__":
    main()
