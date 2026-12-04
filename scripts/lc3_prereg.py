"""Write + hash the L-C3 pre-registration (before any candidate training run of the registered recipes, any
calibration / screening episode and any evaluation episode). Refuses to overwrite."""
from __future__ import annotations

import datetime
import hashlib
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = os.path.join(ROOT, "archive", "LC3_speed_tracking")
OUT = os.path.join(D, "preregistration.json")


def sha(p):
    return hashlib.sha256(open(os.path.join(ROOT, p), "rb").read()).hexdigest()


CODE = ["scripts/lc3_core.py", "scripts/lc3_run.py", "scripts/lc3_ppo.py", "scripts/lc3_weight_data.py",
        "scripts/lc3_select.py", "scripts/lc3_analysis.py", "scripts/lc3_parity.py", "scripts/lc3_navchain_walk.py",
        "scripts/lc3_train.sh", "scripts/lc3_prereg.py",
        "scripts/lc_core.py", "scripts/lc_run.py", "scripts/lc_analysis.py", "scripts/lc2_core.py",
        "scripts/l9c_ppo.py", "scripts/l9_distill.py", "scripts/l9b_walktest.py", "scripts/l9_walktest.py",
        "scripts/l9_stats.py", "scripts/l9_energy.py", "scripts/l9_variants.py", "scripts/p2_shifts.py",
        "src/nmc/locomotion/np_popsan.py", "src/nmc/locomotion/l9_io.py", "src/nmc/locomotion/mujoco_walker.py",
        "src/nmc/locomotion/popsan_actor.py", "src/nmc/locomotion/l9b_protocol.py", "src/nmc/envs/go2_nav_env.py",
        "src/nmc/platform/go2_rl_walker.py", "src/nmc/controllers/snn_v2.py", "src/nmc/eval/energy_v2.py",
        "assets/go2_policy_export.npz"] + [f"assets/snn_v2/snn_v2_seed{k}.pt" for k in range(3)] + \
       [f"data/l9_final/t2c_sp_s{k}.pt" for k in range(3)] + [f"data/lc2_final/lc2_s{k}.pt" for k in range(3)] + \
       [f"data/l9_final/own_t2c_sp_s{k}.npz" for k in range(3)] + \
       [f"data/lc3_data/sw_r{r}_s{k}.npz" for k in range(3) for r in (1, 2)] + \
       [f"data/l9_data/teacher_{k}.npz" for k in range(3)]

PPO_COMMON = {"iters": 80, "envs": 256, "horizon": 48, "epochs": 4, "minibatches": 4, "lr": 5e-5, "clip": 0.2,
              "gamma": 0.99, "lam_gae": 0.95, "log_std0": -2.3, "bc0": 1.0, "bc1": 0.2, "bc_scale": 50.0,
              "power_w": 0.0, "fall_penalty": 5.0, "pg_mask_diverged": 1e-3, "dev_levels": 0, "nav_frac": 0.75,
              "seed": "300 + k"}

PREREG = {
    "title": "L-C3: forward-speed tracking of the spiking walker at navigator commands + speed-matched teacher control",
    "written_utc": None,
    "status": "written before any training run of a registered candidate recipe (only exploratory pilots with seed 999 "
              "exist: assets/lc3/pilot/, archive/LC3_speed_tracking/pilot/), before any calibration episode (env seeds "
              "90000-92099), screening episode (90500-92699) or evaluation episode (93000-95999). A parity check re-ran "
              "60 archived L-C/L-C2 rows (seeds 14000+/86000+) through lc3_core: 120/120 identical except wall_s.",
    "question": "L-C: spiking walker t2c_sp in the full stack is -5.9 pts success vs the MLP teacher walker; L-C2 "
                "closed-loop DAgger closed only 0.23 of the gap. L-C2 exploratory (post hoc): the per-second moving-"
                "collision hazard is the same for teacher and spiking walkers (1.39 / 1.40 / 1.50 per 100 s), but the "
                "spiking walkers are slower (0.40-0.42 vs 0.46 m/s) and therefore exposed longer. (1) Does a walker that "
                "tracks forward speed at navigator commands as well as the teacher close the gap? (2) Does slowing the "
                "teacher to the spiking walker's speed reproduce the gap (is the gap 'just speed')?",
    "pilot_facts_used_for_design": [
        "In-stack (L-C2 R1 data, original walker): forward command 0.6 m/s is held 72 % of decisions; body-frame vx "
        "there is 0.421 m/s. Isolated walking under the navigator command chain (scripts/lc3_navchain_walk.py): "
        "teacher vx 0.460 at 'forward', lc2_s0 0.422, t2c_sp_s0 0.415.",
        "PPO pilot (lc3_ppo.py, lc2_s0, seed 999, the S2a recipe below): forward vx 0.422 -> 0.503 in the chain test, "
        "0 falls; 3.1 s / iteration, 2.4 GB RSS.",
        "Gain pilot (lc2_s0): g 1.2 -> chain forward vx 0.501, g 1.4 -> 0.560, 0 falls.",
        "Speed-weighted distillation pilot (S3 recipe, seed 999): 5 min, 4.1 GB peak RSS; chain forward vx 0.426 (lc2_s0 0.422), i.e. little speed effect, kept as a registered candidate anyway."],
    "seeds": {
        "calibration": "env seeds 90000 + 1000k + i, i < 100 (net k = 0, 1, 2)",
        "screening": "env seeds 90500 + 1000k + i, i < 200",
        "evaluation": "env seeds 93000 + 1000k + i, i < 1000 -> 3000 episodes per arm, 15000 total",
        "training": "PPO / distillation torch + numpy seed 300 + k (L9/L9b/L9c used 0-2, pilots 999); PPO rollouts use "
                    "MuJoCo reset draws from default_rng(20_000_300 + k) and the command chain default_rng([4242, 300 + k])",
        "disjointness": "scanned every .json/.jsonl/.csv under archive/, data/, competition/ (22,413 files, fields "
                        "seed / env_seed): no seed in 89000-129999 except L-C2 pilot 89900-89939 and P2 123xxx. Known "
                        "env-seed ranges: L-C 14000-16999 (pilot 11900-13919), L-C2 80000-88999 + 89900-89999, L9c "
                        "17000-17159, P2/P3 screening 50000/60000, L9 demo 77000-77019, AV 55000-55099 (env 5.5M), "
                        "walker walk-test seeds 100-199 / 9000-9359 (different RNG stream)."},
    "candidates": {
        "common": "every candidate starts from the L-C2 walker lc2_s{k} (best existing spiking walker: fewer falls, "
                  "slightly faster than t2c_sp); walker seed k goes with navigator net k",
        "S1_gain": {"what": "lc2_s{k} with a forward-command input gain g_k folded into its observation normalisation "
                            "(obs index 45: mean' = m/g, std' = (s + 0.01)/g - 0.01; no weight trained, same energy model)",
                    "calibration": "grid g in [1.0, 1.1, 1.2, 1.3, 1.4, 1.5]; per k, linear interpolation of g at which "
                                   "the in-stack speed (sum path / sum t) on net k's calibration seeds equals the "
                                   "teacher's on the same seeds (3 decimals; outside the grid -> nearest grid point)",
                    "ckpt": "assets/lc3/s1_gain/lc3_gain_s{k}.pt"},
        "S2a_ppo_w2": {"what": "PPO fine-tune (scripts/lc3_ppo.py = l9c_ppo + navigator command chain on 75 % of envs "
                               "+ forward-speed reward -W |v_x - c_x| dt), W = 2.0, final iterate",
                       "args": dict(PPO_COMMON, speed_w=2.0), "init": "data/lc2_final/lc2_s{k}.pt",
                       "ckpt": "assets/lc3/s2a_ppo_w2/lc3_ppo_w2_s{k}.pt"},
        "S2b_ppo_w1": {"what": "as S2a with W = 1.0", "args": dict(PPO_COMMON, speed_w=1.0),
                       "init": "data/lc2_final/lc2_s{k}.pt", "ckpt": "assets/lc3/s2b_ppo_w1/lc3_ppo_w1_s{k}.pt"},
        "S3_dagger_sw": {"what": "speed-weighted distillation: one more DAgger fine-tune of lc2_s{k} on the L-C2 "
                                 "navigator-driven rounds R1 + R2 (teacher labels) re-weighted by the forward-speed deficit "
                                 "(w = 1 + clip((c_x - v_x)/0.1, 0, 4) where c_x > 0; scripts/lc3_weight_data.py) + "
                                 "L9 teacher data teacher_0-2 + own_t2c_sp_s{k} (unweighted)",
                         "args": "scripts/l9_distill.py --kind snn --T 2 --carry --lam 0.3 --enc-lam 0.3 --seed 300+k "
                                 "--epochs 10 --lr 5e-4 --lr-final 5e-5 --init data/lc2_final/lc2_s{k}.pt (L-C2 / L9 stage-C settings)",
                         "ckpt": "assets/lc3/s3_dagger_sw/lc3_dsw_s{k}.pt"},
        "training_driver": "scripts/lc3_train.sh",
        "stop_rule": "if no candidate reaches teacher-level speed (|screening speed - teacher| <= 0.01 m/s) the rule "
                     "below still picks one (the closest eligible); no further training beyond these 4 recipes x 3 seeds"},
    "teacher_scale_calibration": {
        "what": "speed-matched teacher g_tslow: teacher walker with every forward command component scaled by s "
                "(vx -> s vx; yaw-rate and lateral commands unchanged); applied by wrapping Go2RLWalker.set_command for "
                "one episode (scripts/lc3_core.py)",
        "rule": "grid s in [0.70, 0.75, ..., 1.00]; linear interpolation of s at which the teacher's pooled in-stack "
                "speed on the calibration seeds (3 nets) equals the original spiking walker's (c_snn = t2c_sp_s{k}) pooled "
                "speed on the same seeds (3 decimals)",
        "note": "slowing the forward command with an unchanged yaw-rate command also tightens turning radii; this is part "
                "of what 'slower teacher' means here and is reported as a caveat"},
    "screening": {
        "arms": "b_teacher, e_lc2 (reference), S1_gain, S2a_ppo_w2, S2b_ppo_w1, S3_dagger_sw; plus g_tslow at s* "
                "(descriptive check of the calibration only)",
        "episodes": "3 nets x 200 screening seeds = 600 per arm",
        "rule": "eligible iff screening fall % <= e_lc2 fall % + 1.0 pts; among eligible minimise |speed - teacher speed| "
                "(sum path / sum t over the 600 episodes); ties within 0.005 m/s -> higher screening success, then lower "
                "walker nJ/step; if none eligible -> lowest screening fall % (flagged as stop-rule fallback). Written by "
                "scripts/lc3_select.py screen -> choice.json + choice.sha256 before any evaluation episode."},
    "evaluation": {
        "arms": {"b_teacher": "MLP teacher walker (= L-C / L-C2 arm b)", "c_snn": "original t2c_sp_s{k}, float",
                 "e_lc2": "L-C2 walker lc2_s{k}, float", "n_lc3": "chosen L-C3 candidate (choice.json), float",
                 "g_tslow": "speed-matched teacher (s* from calibration.json via choice.json)"},
        "episodes": "5 arms x 3 nets x 1000 seeds = 15000, paired by env seed; runner scripts/lc3_run.py (3 workers, "
                    "gc.collect() per episode)",
        "units": "(net, block of 25 consecutive seeds) = 120 units per arm (L-C / L-C2 protocol)",
        "why_fresh_seeds": "the speed-matched-teacher question arose from post-hoc inspection of the L-C2 evaluation "
                           "episodes (86000+); re-using those rows would test a hypothesis on the data that suggested it. "
                           "All 5 arms therefore run on fresh seeds; archived rows are used only for the parity check.",
        "power": "L-C/L-C2 unit SD of paired success differences 8.2-8.6 pts -> MDE ~2.3 pts (80 %, alpha 0.025); TOST "
                 "+-5 power 0.98 at a true -2 pts"},
    "statistics": "P1 protocol: paired t on unit means (Wilcoxon as check), 95 % bootstrap CI (10 000 resamples of units, "
                  "default_rng(0)), TOST by paired t (90 % CI), Holm within each family; scripts/lc3_analysis.py",
    "primary_family_holm3": {
        "P1": "(n_lc3) - (b_teacher) success: TOST +-5 pts (same margin as L-C H1 / L-C2 P1); supported iff Holm p < 0.05",
        "P2": "(n_lc3) - (c_snn) success: two-sided paired t; supported iff Holm p < 0.05 and delta > 0",
        "P3": "(g_tslow) - (b_teacher) success: two-sided paired t; supported iff Holm p < 0.05 and delta < 0"},
    "verdict_rules": {
        "speed_fix": "closes the gap = P1; reduces the gap = P2 without P1; does not help = neither",
        "speed_matched_teacher": "R = (g - b)/(c - b) with unit-bootstrap 95 % CI. P3 supported and CI of R contains 1 "
                                 "-> 'slowing the teacher reproduces the gap (consistent with just speed)'; P3 supported and "
                                 "R CI upper < 1 -> 'reproduces part of the gap'; P3 supported and R CI lower > 1 -> 'costs "
                                 "more than the gap'; P3 not supported -> 'exposure alone not supported'"},
    "secondary_family_holm": [
        "(n) - (c) speed (m/s; unit speed = sum path / sum t)", "(n) - (b) speed, TOST +-0.02 m/s",
        "(g) - (c) speed, TOST +-0.02 m/s (calibration check)", "(n) - (c) fall %",
        "(n) - (c) moving-collision hazard per 100 s", "(g) - (b) moving-collision hazard per 100 s",
        "(n) - (c) stack uJ/m", "(n) - (e) success", "(g) - (c) success, TOST +-5"],
    "descriptive": ["5-way outcome split (reached / moving collision / static collision / fall only / timeout), per arm",
                    "hazard per 100 m, time to goal (both reached), tracking, walker nJ/step, energy split, per-net",
                    "episode concordance (lost / rescued, by outcome)",
                    "isolated walking, L9b heldout_b set (l9b_walktest), t2c_sp vs n_lc3: falls by command, tracking, int8 "
                    "nJ/step (descriptive; heldout_b was used by L9b/L-C2 as replication set)",
                    "navigator-command-chain isolated speeds per command (scripts/lc3_navchain_walk.py)"],
    "prediction": "S2a or S1 is chosen; P2 positive (+1 to +4 pts); P1 probably still not supported; P3: a slowed "
                  "teacher loses some success (delta -1 to -4) but R < 1 (speed explains part of the gap, not all).",
    "gifs": "full-stack side-by-side (teacher / original / new / speed-matched teacher) on the same seed: one evaluation "
            "seed where n_lc3 reaches the goal and c_snn ends in a moving-obstacle collision, one where all four fail; "
            "picked by a fixed rule from the logged rows (lowest seed meeting the condition, net 0 first); replays "
            "checked against the logged rows; chase-cam GIF of n_lc3",
    "code_sha256": None,
}


def main():
    if os.path.exists(OUT):
        raise SystemExit(f"refusing to overwrite {OUT}")
    p = dict(PREREG)
    p["written_utc"] = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    p["code_sha256"] = {f: sha(f) for f in CODE}
    os.makedirs(D, exist_ok=True)
    json.dump(p, open(OUT, "w"), indent=1)
    h = hashlib.sha256(open(OUT, "rb").read()).hexdigest()
    open(os.path.join(D, "preregistration.sha256"), "w").write(f"{h}  preregistration.json\n")
    print(h)


if __name__ == "__main__":
    main()
