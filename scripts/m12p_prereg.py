"""M12p: write archive/M12p_motion_input/preregistration.json + .sha256 (before any screening / evaluation episode
of a trained M12p net). Refuses to overwrite."""
import hashlib
import json
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "archive/M12p_motion_input"
CODE = ["scripts/m12p_collect.py", "scripts/m12p_train.py", "scripts/m12p_make_init.py", "scripts/m12p_chain.sh",
        "scripts/m12p_runner.py", "scripts/m12p_choose.py", "scripts/m12p_analysis.py", "scripts/m12p_gifs.py",
        "scripts/m12p_seed_scan.py", "scripts/m12p_prereg.py",
        "src/nmc/encoding/lidar_events_trace.py", "src/nmc/controllers/snn_v2_motion.py",
        "tests/test_m12p_motion.py",
        # shared, unmodified
        "scripts/t2_train_snn_seq.py", "scripts/t2_data.py", "scripts/e4_runner.py", "scripts/av_runner.py",
        "scripts/p2_shifts.py", "scripts/p2_runner.py", "src/nmc/envs/go2_nav_env.py",
        "src/nmc/controllers/snn_v2.py", "src/nmc/controllers/snn.py", "src/nmc/encoding/lidar_events.py",
        "src/nmc/controllers/mpc_teacher.py", "archive/E4_world_shifts/choice.json",
        "assets/snn_v2/snn_v2_seed0.pt", "assets/snn_v2/snn_v2_seed1.pt", "assets/snn_v2/snn_v2_seed2.pt",
        "assets/m12p/init_motion_seed0.pt", "assets/m12p/init_motion_seed1.pt", "assets/m12p/init_motion_seed2.pt"]


def sha(p):
    return hashlib.sha256((ROOT / p).read_bytes()).hexdigest()


def main():
    if (OUT / "preregistration.json").exists():
        raise SystemExit("preregistration.json exists; refusing to overwrite")
    bit = json.loads((OUT / "bitcheck/bitcheck_result.json").read_text())
    pr = {
        "track": "M12p (M12 pilot): motion-aware SNN v2 input, DAgger in mover worlds, measured against T1",
        "written": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "why": "AV: Frozen SNN v2's moving collisions (15.5 % no shift, 37-56 % under E4 world shifts) are mostly a "
               "student-teacher gap (T1 avoids 96 / 78 / 90 %); velocity information is the key (positions-only MPC "
               "4-12 %); 75 % of collisions are unavoidable 1 s before impact but only 13 % at 2 s (late commitment).",
        "design_choice": {
            "variant": "B' = slow synaptic trace on the existing sigma-delta events: input = [41 analog, 64 sd events "
                       "(unchanged), 64 traces tr_t = 0.9 tr_{t-1} + ev_t (tau 0.38 s)], in_dim 169; network, T = 5, "
                       "reset per decision, membrane readout unchanged",
            "event_spec": "sdtrace:theta=0.01,nmax=3,leak=1.0,lam=0.9",
            "lam_choice": "fixed a priori (no screening of variants): tau ~ 10 decisions integrates 1-3 events of a "
                          "0.15-0.4 m/s mover per ray; well inside the 1-2 s window in which AV's collisions become "
                          "unavoidable",
            "warm_start": "SNN v2 seed n; the 64 new input columns start at exactly 0 (zero-init net == Frozen, checked)",
            "alternatives": "A scan history / range-rate (dense analog, 32k x 512 MACs, not event-based); B multi-"
                            "threshold sd channel (fires rarely; still one-decision snapshot); C carried membrane / "
                            "adaptation (T2 carry: copycat, -19..-43 pts closed loop); LGMD sectors and ego-cancelled "
                            "events already failed in T2 S3. See README design note."},
        "training": {
            "recipe": "per arm and training seed s in {0,1,2}: r0 = fine-tune (4 epochs, Adam 2e-4 cosine, soft-label "
                      "KL + 0.1 CE, best-val epoch, T2 / P4 settings) on T2 rounds 0-9 + shared teacher-driven mover "
                      "round 1200 (600 eps, beta 1); then k = 1, 2: the current net drives 200 mover-world eps "
                      "(beta 0, T1 labels), fine-tune from the current net on everything so far; final = r2",
            "distribution": "none 1/3 | fast_movers 1/3, factor U(1, 6) | crowd 1/3, extra movers U{1..11}; onset "
                            "U(0, 10) s (none: no shift); clean observations; pursuer EXCLUDED (held out)",
            "teacher": "T1 MPCTeacher (unchanged), privileged labels",
            "arms": {"motion": "--events sdtrace:...,lam=0.9, init assets/m12p/init_motion_seed<s>.pt",
                     "control": "--events sd:theta=0.01,nmax=3,leak=1.0 (SNN v2 input), init assets/snn_v2/"
                                "snn_v2_seed<s>.pt; identical recipe, own on-policy rounds (same procedure, its own "
                                "rollouts, as the S5 / P4 controls)"},
            "seeds": "collection env seeds 7,700,000 + 1000 (rid - 1200) + i, rid 1200, 1211-1262 (seed_scan.json: fresh)",
            "budget": "<= 3 h GPU, <= 4 CPU collection workers",
            "checkpoint_lock": "after training, the sha256 of assets/m12p/{motion,ctrl}_seed{0,1,2}.pt is written to "
                               "trained.json + trained.sha256; the runner refuses other files"},
        "arms_eval": {"Frozen SNNv2": "E4 archived rows (runs/ev_*), nets 0-2",
                      "Motion SNNv2@M12p": "assets/m12p/motion_seed{net}.pt via e4_runner.run_task",
                      "Frozen SNNv2@M12p-ctrl": "assets/m12p/ctrl_seed{net}.pt via e4_runner.run_task",
                      "T1": "AV archived rows: MPC-exact on none / fast_movers / crowd (T1's code path there, AV "
                            "identity 180/180), MPC-T1 on pursuer"},
        "screening": {"seeds": "unit seeds 56000-56009 (env 5,600,000-5,600,929), 3 nets, 30 eps, conditions none / "
                               "fast_movers x5 / crowd +9 (E4 severities, onset 3 s), arms motion / control / Frozen",
                      "rule": "M = motion's pooled in-distribution moving % (mean of 3 per-condition rates), C = same "
                              "for control. M < C -> n_eval_seeds 40; else stop rule -> n_eval_seeds 20 and the "
                              "screen is reported as negative. scripts/m12p_choose.py -> choice.json + sha256",
                      "no_other_choice": "no variant, epoch or round is chosen on screening or evaluation data"},
        "evaluation": {"units": "E4 evaluation units: seeds 53000..53000+n_eval_seeds-1 x nets 0-2 x 30 eps, env seed "
                                "seed*100+ep, onset 3 s", "conditions": ["none", "fast_movers 5.0", "crowd 9", "pursuer 0.45 (held out)"],
                       "severities": "from E4 choice.json (hash-checked)"},
        "outcome": "exclusive: success = reached; else moving = collision_kind dynamic; else static; else fall; else timeout",
        "analysis": {
            "unit": "per condition and env seed, SNN arms averaged over the 3 nets; paired over seeds",
            "stats": "delta = mean per-seed difference (pts); 95 % CI seed bootstrap 10,000 (rng 0, percentile); p = "
                     "two-sided paired t on per-seed differences",
            "primary": "Holm over 9: motion - Frozen on moving %, motion - Frozen on success %, motion - control on "
                       "moving %, each in none / fast_movers / crowd. Verdict helps / hurts if Holm p < 0.05, else n.s.",
            "gap_closed": "G = (Frozen - motion) / (Frozen - T1) on moving %, ratio of means, seed bootstrap; also control",
            "secondary": "Holm over its own family: static % (motion - Frozen, motion - control) and motion - control "
                         "success, in-dist; pursuer (held out): motion - Frozen and motion - control on moving and "
                         "success. No-shift non-inferiority: H0 delta_success(motion - Frozen) <= -3 pts, one-sided "
                         "paired t alpha 0.05 (TOST lower half). 5-way outcome split. Per-net deltas descriptive.",
            "pilot_verdicts": {
                "motion_information_effect": "SUPPORTED iff motion - control on moving % is 'helps' (Holm) in >= 1 "
                                             "in-dist condition and 'hurts' in none; NOT SUPPORTED otherwise",
                "closes_gap_vs_frozen": "SUPPORTED iff motion - Frozen on moving % 'helps' in >= 2 of 3 in-dist "
                                        "conditions and success is not 'hurts' anywhere in-dist",
                "static_ok": "no-shift non-inferiority on success (margin -3) holds"},
            "script": "scripts/m12p_analysis.py (hash below)",
            "exploratory": "everything else (per-net, hidden rates, training curves, GIF readings) is exploratory"},
        "gifs": {"rule": "per condition (4), scanning net 0, seeds in order, episodes in order: G1 = Frozen ends in a "
                         "moving collision (pursuer condition: with the pursuer) and Motion reaches the goal; G2 = Frozen "
                         "and Motion both end in a moving collision. Panels Frozen | Motion | control | T1 on the same "
                         "episode; replay == logged row checked; strips inspected by eye",
                 "script": "scripts/m12p_gifs.py"},
        "pre_prereg_runs": [
            "unit tests (tests/test_m12p_motion.py)",
            "zero-init check: Motion controller with init_motion_seed0 == SNNv2Controller seed 0, 289/289 decisions with "
            "identical out_sum (env seed 123)",
            "collection smoke: 4 student-driven eps, rid 1299 (env seeds 7,799,000-003, discarded; never used for training)",
            "training smoke: 1 epoch on rounds 0 + 1299 into the scratchpad (discarded)",
            "shared teacher-driven training round 1200 (600 eps, beta 1, env seeds 7,700,000-7,700,599) collected 07:25 "
            "(training data only; no evaluation episode)",
            f"bit-check (bitcheck/bitcheck_result.json): {bit['n_identical']}/{bit['n_rows']} rows identical, all_ok "
            f"{bit['all_ok']}"],
        "seed_freshness": "seed_scan.json (21,855 CSV, 17 JSONL, 97 npz with seeds: 0 hits)",
        "code_sha256": {p: sha(p) for p in CODE},
    }
    (OUT / "preregistration.json").write_text(json.dumps(pr, indent=1))
    h = hashlib.sha256((OUT / "preregistration.json").read_bytes()).hexdigest()
    (OUT / "preregistration.sha256").write_text(h + "  preregistration.json\n")
    print(h, pr["written"])


if __name__ == "__main__":
    main()
