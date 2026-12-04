"""Write + hash the L-C2 pre-registration (before any training-data rollout of the final recipe and before any
evaluation episode). Refuses to overwrite."""
from __future__ import annotations

import datetime
import hashlib
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = os.path.join(ROOT, "archive", "LC2_closed_loop_dagger")
OUT = os.path.join(D, "preregistration.json")


def sha(p):
    return hashlib.sha256(open(os.path.join(ROOT, p), "rb").read()).hexdigest()


CODE = ["scripts/lc2_core.py", "scripts/lc2_run.py", "scripts/lc2_collect.py", "scripts/lc2_train.sh",
        "scripts/lc2_analysis.py", "scripts/lc2_prereg.py",
        "scripts/lc_core.py", "scripts/lc_analysis.py", "scripts/l9_distill.py", "scripts/l9b_walktest.py",
        "scripts/l9_walktest.py", "scripts/l9_stats.py", "scripts/l9_energy.py", "scripts/la_energy.py",
        "scripts/l9_variants.py", "src/nmc/locomotion/np_popsan.py", "src/nmc/locomotion/l9_io.py",
        "src/nmc/locomotion/mujoco_walker.py", "src/nmc/locomotion/l9_protocol.py", "src/nmc/locomotion/l9b_protocol.py",
        "src/nmc/locomotion/popsan_actor.py", "src/nmc/envs/go2_nav_env.py", "src/nmc/platform/go2_rl_walker.py",
        "src/nmc/controllers/snn_v2.py", "scripts/p2_shifts.py", "src/nmc/eval/energy_v2.py",
        "assets/go2_policy_export.npz"] + [f"assets/snn_v2/snn_v2_seed{k}.pt" for k in range(3)] + \
       [f"data/l9_final/t2c_sp_s{k}.pt" for k in range(3)] + [f"data/l9_final/own_t2c_sp_s{k}.npz" for k in range(3)]

PREREG = {
    "title": "L-C2: closed-loop DAgger of the spiking walker on navigator-issued command streams",
    "written_utc": None,
    "status": "written before any final-recipe training rollout (env seeds 80000-85999) and before any evaluation "
              "episode (env seeds 86000-88999, L9 held-out walking sets for the new walker)",
    "question": "In L-C (archive/LC_full_stack) navigator + spiking walker t2c_sp reached the goal 5.9 pts [4.3, 7.4] less "
                "often than navigator + MLP teacher walker (75.1 vs 80.9 %); 246/349 lost episodes ended in moving-obstacle "
                "collisions; yaw-rate tracking error 2.2x the teacher's (exploratory). D33 hypothesis: closed-loop "
                "distribution shift - the walker was distilled on synthetic command distributions (L9 mixture re-drawn every "
                "1-10 s, pushes), not on the fast-switching forward/left/right/brake sequences the navigator issues at 25 Hz "
                "(zero-order hold). Does DAgger on navigator-issued command streams close the gap without losing the energy "
                "advantage?",
    "pilot": {
        "purpose": "smoke / timing / data-format check only; never evaluation data",
        "seeds": "env 89900-89939 (net 0, original walker t2c_sp_s0), file data/lc2_data/pilot_s0.npz, rows "
                 "archive/LC2_closed_loop_dagger/pilot/pilot_collect_s0.jsonl",
        "wrapper_parity": "lc2_core.run_episode2 reproduces 4 logged L-C rows (c_snn 0/14010, b_teacher 1/15010, d_snn8 "
                          "2/16010, c_snn 1/15020) on every field except wall_s, with and without recording",
        "diagnostic": "student-teacher action MSE at visited states: 0.0425 on navigator-driven states (pilot, 28968 states) "
                      "vs 0.0175 on the walker's own L9 DAgger round (own_t2c_sp_s0.npz, synthetic commands + pushes, "
                      "256000 states); per navigator command: forward 0.039, left 0.053, right 0.052. L9 final val-MSE 0.019. "
                      "So the action error on navigator-issued streams is ~2.4x the error on the walker's training "
                      "distribution - supports a shift component.",
        "timing": "40 rollouts in 12 s on 4 workers (~0.3 s/episode/worker, ~720 walker ticks/episode); one fine-tune "
                  "epoch on U + own + pilot = 46 s on the shared GPU, peak RSS 4.0 GB",
    },
    "seeds": {
        "collection_round1": "net k: env seeds 80000 + 1000k + i, i < 1000 (80000-82999)",
        "collection_round2": "net k: env seeds 83000 + 1000k + i, i < 1000 (83000-85999)",
        "evaluation": "net k: env seeds 86000 + 1000k + i, i < 1000 (86000-88999)",
        "pilot": "89900-89999",
        "disjointness": "no 8xxxx env seed appears in scripts/, src/ or any archive pre-registration (grep, 3 Dec); L-C used "
                        "14000-16999 (pilot 11900-13919), L9c uses MuJoCo reset seeds 17000-17159, P2/P3 screening 50000/60000, "
                        "L9 demo 77000-77019, T2 30000-41099, E1 3,100,000+, E2/E3 800,000+; walker walk-test seeds 100-199 "
                        "and 9000-9359 are a different RNG stream (walker reset) and are only used for the W criteria",
    },
    "recipe": {
        "per_seed": "walker training seed k in {0,1,2} paired with navigator net k (as in L-C)",
        "R1": "roll out the full stack (lc_core.run_episode unchanged: frozen SNN v2 net k -> t2c_sp_s{k}, D3 arena, no "
              "shift) on the 1000 round-1 seeds; beta = 0 (the student always acts); record each 50 Hz walker observation "
              "(48-d, exactly what the walker sees, incl. the navigator's command) and label it with the Playground MLP "
              "teacher (mujoco_walker.TeacherPolicy on the float64 obs = Go2RLWalker's policy). Pack in L9 format "
              "(first flag at episode starts, mask 0 on padding). Fine-tune t2c_sp_s{k} (warm start) on U + "
              "own_t2c_sp_s{k} + R1_s{k}",
        "R2": "same rollouts with the R1 walker on the 1000 round-2 seeds; fine-tune the R1 walker on U + own + R1 + R2",
        "U": "the L9 union (10 files, 2.56 M states: teacher_0-2, dagger_pilot_t2c_r1-4, dagger_pilot_cpg_r1-3) - aggregated "
             "DAgger: navigator states are added, nothing removed",
        "fine_tune": "scripts/l9_distill.py unchanged = L9 stage-C recipe: --kind snn --T 2 --carry --lam 0.3 --enc-lam 0.3 "
                     "--epochs 10 --lr 5e-4 --lr-final 5e-5 (cosine), window 32, burn-in 8, 32 windows/batch, CUDA graph, "
                     "torch seed k; observation normalisation inherited from t2c_sp_s{k}",
        "final": "data/lc2_final/lc2_s{k}.pt = the R2 checkpoint (final iterate, no checkpoint selection)",
        "no_tuning": "no hyper-parameter is chosen in this track (rounds, data size, lr, epochs, lambda are fixed above, from "
                     "L9); therefore no selection set is needed. The firing penalty lambda and the energy accounting are L9's",
        "script": "scripts/lc2_train.sh <k>, seeds run one after another",
    },
    "arms": {
        "b_teacher": "navigator -> Playground MLP teacher walker (= L-C arm b, P2 condition)",
        "c_snn": "navigator -> original t2c_sp_s{k}, float (= L-C arm c)",
        "e_lc2": "navigator -> L-C2 walker lc2_s{k}, float (primary)",
        "f_lc2q8": "navigator -> lc2_s{k} with int8 per-tensor weights (l9_variants 'q8'; secondary)",
        "runner": "scripts/lc2_run.py: lc_core.run_episode unchanged via lc2_core.run_episode2 (sets lc_core.WALKER_CKPT per "
                  "episode, additively), gc.collect() after every episode (D33 leak)",
    },
    "evaluation_units": {
        "episodes": "4 arms x 3 nets x 1000 seeds = 12000, paired by env seed across arms",
        "unit": "(net, block of 25 consecutive seeds) -> 120 units per arm; unit metric = mean over the block (rates) or "
                "ratio of sums (energy per metre, nJ/step)",
        "N_justification": "L-C unit-level SD of paired success differences: c-b 8.6 pts, d-c 8.2 pts. With 120 units: "
                           "TOST +-5 power 0.98 if the true e-b difference is -2 pts and 0.81 at -3 pts (60 units: 0.85 / "
                           "0.56); MDE for e-c at 80 % power, two-sided alpha 0.025 (Holm worst case) = 2.3-2.4 pts, i.e. "
                           "~40 % of the 5.9-pt gap. Compute is cheap (~0.3-0.5 s per episode), so N = 1000/net as in L-C.",
    },
    "criteria": {
        "primary_family_holm_2": {
            "P1": "(e) - (b) success, TOST +-5 pts (paired t on 120 units; supported if Holm-adjusted TOST p < 0.05)",
            "P2": "(e) - (c) success, two-sided paired t (supported if Holm-adjusted p < 0.05 and the difference > 0)",
        },
        "energy_gate": {
            "E1": "stack compute energy per metre (headline: navigator SRAM + walker registers, L-C accounting): mean over "
                  "units (e) / mean (b); 95 % paired-unit bootstrap CI upper bound < 0.5 (keeps >= 2x advantage; L-C c/b 0.35)",
            "E2": "walker int8 nJ per 50 Hz step (closed-loop spike rates, L9 E1-v2 accounting): (e) / (c), CI upper <= 1.25",
        },
        "walking_noninferiority": {
            "sets": "L9 held-out set (140 episodes x 3 seeds; verdict) and L9b heldout_b (replication), scripts/l9b_walktest.py, "
                    "specs teacher, t2c_sp_s{0,1,2}, lc2_s{0,1,2}",
            "stats": "scripts/l9_stats.paired (LC2 - t2c_sp, paired by seed index and episode, hierarchical bootstrap 95 % CI)",
            "W1": "falls: CI upper <= +2 pts",
            "W2": "planar velocity error: CI upper <= +0.010 m/s",
            "W3": "yaw-rate error: CI upper <= +0.010 rad/s",
        },
        "secondary_family_holm": ["(e)-(c) dynamic-collision rate", "(e)-(c) static-collision rate", "(e)-(c) fall rate",
                                  "(e)-(c) yaw-rate tracking error", "(e)-(c) planar tracking error", "(e)-(c) stack uJ/m",
                                  "(e)-(c) time to goal (episodes both reach)", "(e)-(b) dynamic-collision rate",
                                  "(f)-(e) success TOST +-5"],
        "descriptive": "gap closure (e-c)/(b-c) with bootstrap CI; per-net success; settled tracking; episode concordance by "
                       "failure kind; hidden/encoder rates; collection-round outcomes (training seeds, descriptive only)",
    },
    "verdict_rules": {
        "closes_gap": "P1 supported AND E1 AND W1-W3 (verdict set)",
        "reduces_gap": "P2 supported AND E1 AND W1-W3, P1 not supported",
        "does_not_help": "P2 not supported (whatever P1)",
        "side_effect_flag": "if P1/P2 hold but E1 or any W fails, report 'gap reduced at a cost' naming the failed criterion",
    },
    "prediction": "Mixed evidence beforehand. For a shift: the pilot action MSE on navigator states is 2.4x that on the "
                  "walker's own training states. Against: in isolation (L9 held-out) the yaw error ratio vs the teacher is "
                  "already 2.2x (0.132 vs 0.059), the same as in L-C, and L9 attributed the tracking gap to the T=2 rate-code "
                  "precision floor (val-MSE plateau 0.013-0.019). Expectation: P2 positive and modest (+1 to +3 pts), P1 "
                  "probably not supported.",
    "deviation_policy": "any change after this file is listed as a deviation in the README; anything chosen after seeing "
                        "evaluation results is labelled exploratory",
    "code_sha256": None,
}


def main():
    if os.path.exists(OUT):
        raise SystemExit(f"refusing to overwrite {OUT}")
    PREREG["written_utc"] = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
    PREREG["code_sha256"] = {p: sha(p) for p in CODE}
    os.makedirs(D, exist_ok=True)
    s = json.dumps(PREREG, indent=1)
    open(OUT, "w").write(s)
    h = hashlib.sha256(s.encode()).hexdigest()
    open(os.path.join(D, "preregistration.sha256"), "w").write(f"{h}  preregistration.json\n")
    print(h)


if __name__ == "__main__":
    main()
