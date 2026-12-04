"""M12f: write archive/M12f_imitation_fidelity/preregistration.json + .sha256 BEFORE any step-1 training. Refuses to
overwrite."""
import hashlib
import json
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "archive/M12f_imitation_fidelity"
CODE = ["scripts/m12f_valset.py", "scripts/m12f_offline.py", "scripts/m12f_train.py", "scripts/m12f_choose.py",
        "scripts/m12f_collect.py", "scripts/m12f_stageA.sh", "scripts/m12f_stageB.sh", "scripts/m12f_seed_scan.py",
        "scripts/m12f_prereg.py", "scripts/m12p_collect.py", "scripts/m12p_runner.py", "scripts/m12p_analysis.py",
        "scripts/m12p_gifs.py", "scripts/t2_data.py", "scripts/t2_train_snn_seq.py", "scripts/e4_runner.py",
        "src/nmc/encoding/lidar_events_trace.py", "src/nmc/encoding/lidar_events.py",
        "src/nmc/controllers/snn_v2.py", "src/nmc/controllers/snn_v2_motion.py", "src/nmc/controllers/snn.py",
        "src/nmc/controllers/mpc_teacher.py", "src/nmc/envs/go2_nav_env.py", "scripts/p2_shifts.py",
        "assets/snn_v2/snn_v2_seed0.pt", "assets/snn_v2/snn_v2_seed1.pt", "assets/snn_v2/snn_v2_seed2.pt",
        "assets/m12p/init_motion_seed0.pt", "assets/m12p/init_motion_seed1.pt", "assets/m12p/init_motion_seed2.pt",
        "data/m12f/valset.npz"]


def sha(p):
    return hashlib.sha256((ROOT / p).read_bytes()).hexdigest()


def main():
    if (OUT / "preregistration.json").exists():
        raise SystemExit("exists")
    ceil = json.loads((OUT / "analysis/ceiling.json").read_text())
    fz = {s: json.loads((OUT / f"analysis/offline/snn_v2_seed{s}.json").read_text())["metrics"] for s in (0, 1, 2)}
    pr = {
        "track": "M12f: imitation fidelity of the SNN v2 student on mover-world states (follow-up of M12p / D40)",
        "written": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "why": "M12p: neither a motion-trace input nor mover-world DAgger changed closed-loop behaviour; every net agreed "
               "with T1 on only 59-60 % of unseen mover decisions. Question: can a training recipe raise agreement, "
               "especially in the < 2 s time-to-collision states, and does the trace help once fidelity rises?",
        "validation_set": {
            "file": "data/m12f/valset.npz", "sha256": sha("data/m12f/valset.npz"),
            "content": "300 episodes (env seeds 7,900,000-7,900,299, fresh), none / fast_movers x5 / crowd +9 by episode "
                       "index mod 3 (E4 severities, onset 3 s), beta-0.5 per-decision mixture of Frozen SNN v2 (net = "
                       "(i // 3) mod 3) and T1; 94,037 states with T1 label + costs, an independent T1 re-plan, "
                       "constant-velocity mover TTC, time to terminal moving collision",
            "halves": "selection = even episode index, confirmation = odd episode index",
            "never_trained_on": True},
        "step0_results_disclosed": {
            "parity_frozen_offline_vs_online": ceil["parity_frozen_offline_vs_online"],
            "t1_retest_agreement": {k: ceil["retest"][f"both|{k}"]["agree"] for k in ("all", "ttc2", "ttc1", "imp2")},
            "near_tie_rate_dq_lt_0.05": {k: ceil["tie_rate"][k] for k in ("all", "ttc2", "ttc1", "imp2")},
            "frozen_agreement": {s: {k: fz[s][f"both|{k}"]["agree"] for k in ("all", "ttc2")} for s in fz},
            "note": "M12p nets were also evaluated (reference only; they are not candidates)"},
        "grid": {
            "inputs": {"sd": "SNN v2 input (105), warm start assets/snn_v2/snn_v2_seed<s>.pt",
                       "trace": "sdtrace lam 0.9 (169), warm start assets/m12p/init_motion_seed<s>.pt (new columns 0)"},
            "recipes": "S{short: 4 ep lr 2e-4, long: 16 ep lr 5e-4} x W{1, 4} (mover-sample loss weight) x L{soft: KL T=0.5 "
                       "+ 0.1 CE, sharp: soft target re-tempered to 0.05 on critical states (min soft label < 1e-20, i.e. "
                       "some first action collides in T1's model)}",
            "data": "T2 rounds 0-9 (+ fault re-corruption, as T2) + all M12p mover-world rounds (1200, 1211-1262)",
            "training": "scripts/m12f_train.py: t2 fused forward, Adam cosine, batch 512, clip 1.0, last epoch saved, "
                        "3 training seeds",
            "stage_B": "recipe r* (choiceA) for BOTH inputs: 2 more on-policy DAgger rounds of 200 eps (m12p training "
                       "distribution, pursuer excluded; env seeds 7,910,000+), fine-tuned with r* from the current net",
            "not_run": "wider / deeper student (would need a trainer change; +4x layer-2 synapses at 1024 hidden; left "
                       "for later if the margin is close)"},
        "selection": {"rule": "scripts/m12f_choose.py docstring (hash below). Metric = mean over seeds of agreement on "
                              "the selection half, ttc < 2 s; admissible iff selection-half overall agreement >= "
                              "Frozen's - 1 pt; ties -> simpler cell",
                      "stageA": "r* = recipe of the best admissible stage-A cell over both inputs",
                      "final": "best admissible cell among 16 stage-A + 2 stage-B cells"},
        "offline_margin": "confirmation half: mean_s [agree_ttc2(chosen, s) - agree_ttc2(Frozen s)] >= +5 pts AND > 0 on "
                          "all 3 seeds AND mean overall delta >= -1 pt. Step 2 runs iff it passes; otherwise stop and "
                          "report.",
        "trace_factor": "trace - sd on confirmation-half ttc<2 s agreement over the 8 stage-A recipes x 3 seeds (seed-"
                        "cluster bootstrap) and at the chosen recipe / stage (descriptive; 'the trace helps once "
                        "fidelity rises' is supported iff the 24-pair mean > 0 with a CI excluding 0)",
        "closed_loop_if_step2": {
            "arms": "chosen student (3 nets) | same-recipe control = same recipe / stage, other input | Frozen SNN v2 (E4 "
                    "rows) | T1 (AV rows: MPC-exact none / fast / crowd, MPC-T1 pursuer)",
            "units": "E4 evaluation units 53000-53039 x 3 nets x 30 eps, conditions none, fast x5, crowd +9, pursuer 0.45 "
                     "(held out); runner = m12p_runner with the M12f checkpoints (bit-identity: re-run of M12p's "
                     "zero-init motion unit)",
            "primary": "Holm over 9: chosen - Frozen moving %, chosen - Frozen success %, chosen - control moving %, each "
                       "in none / fast / crowd; gap closed G = (Frozen - chosen) / (Frozen - T1) on moving %",
            "secondary": "static %, chosen - control success, pursuer contrasts, no-shift TOST on success (-3 pts), 5-way "
                         "split; statistics exactly as M12p (per-seed paired, seed bootstrap, paired t)",
            "gifs": "M12p rule (G1: Frozen moving collision & chosen success; G2: both moving), net 0, 4 conditions"},
        "offline_only_outputs": "figure: agreement vs time-to-collision bin per recipe (and Frozen, T1 retest)",
        "budget": "<= 2 h GPU, <= 4 CPU processes incl. diagnostics (D-A2 chain uses 3 others)",
        "code_sha256": {p: sha(p) for p in CODE},
    }
    (OUT / "preregistration.json").write_text(json.dumps(pr, indent=1))
    h = hashlib.sha256((OUT / "preregistration.json").read_bytes()).hexdigest()
    (OUT / "preregistration.sha256").write_text(h + "  preregistration.json\n")
    print(h, pr["written"])


if __name__ == "__main__":
    main()
