"""Write + hash the L-C4 pre-registration (after step 0, before any registered training run, screening or evaluation
episode). Refuses to overwrite."""
from __future__ import annotations

import datetime
import hashlib
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = os.path.join(ROOT, "archive", "LC4_turn_tracking")
OUT = os.path.join(D, "preregistration.json")
CODE = ["scripts/lc4_core.py", "scripts/lc4_run.py", "scripts/lc4_step0.py", "scripts/lc4_parity.py", "scripts/lc4_streams.py",
        "scripts/lc4_ppo.py", "scripts/lc4_weight_data.py", "scripts/lc4_train.sh", "scripts/lc4_select.py",
        "scripts/lc4_analysis.py", "scripts/lc4_prereg.py", "scripts/lc3_core.py", "scripts/lc3_analysis.py",
        "scripts/lc3_ppo.py", "scripts/lc2_core.py", "scripts/lc_core.py", "scripts/lc_analysis.py", "scripts/l9_distill.py",
        "src/nmc/platform/go2_rl_walker.py", "src/nmc/envs/go2_nav_env.py", "src/nmc/locomotion/np_popsan.py",
        "data/lc4_data/navcmd_streams.npz", "archive/LC4_turn_tracking/step0_preregistration.json",
        "archive/LC4_turn_tracking/step0_result.json"] + \
       [f"data/lc2_final/lc2_s{k}.pt" for k in range(3)] + [f"data/l9_final/t2c_sp_s{k}.pt" for k in range(3)] + \
       [f"data/lc4_data/yw_r{r}_s{k}.npz" for k in range(3) for r in (1, 2)]

PREREG = {
    "title": "L-C4: turn-rate tracking of the spiking walker at navigator commands",
    "status": "written after step 0 (step0_preregistration.json sha256 cf37f686..., decision CONTINUE) and one exploratory "
              "PPO pilot (seed 999, pilot env seeds 96600-96699, net 0 only; never used again), before any registered "
              "candidate training run, screening episode (96200+) or evaluation episode (103000+)",
    "step0_findings": "in-stack (900 episodes): yaw toward the commanded side in turns teacher 1.030, t2c_sp 0.814 (D 0.21 "
                      "[0.20, 0.23]), LC2 0.738 (D 0.28 [0.27, 0.30]); the deficit is mostly onset lag (ticks 0-1 after a "
                      "turn command: 0.54 / 0.28 / 0.22; ticks 2-4: 1.05 / 0.59 / 0.55) plus a lower LC2 steady state "
                      "(0.98-1.00 vs 1.13); turn-time forward speed is NOT excessive (0.284 / 0.262 / 0.282, commanded 0.3), "
                      "so 'turn-time deceleration' is not targeted beyond the forward-speed term of Y1b. Spiking walkers get "
                      "shorter, more frequent turn bouts (7.8-8.3 vs 13.3 ticks).",
    "pilot": "PPO yaw weight 2, real streams, 60 iterations, lc2_s0: in-stack (100 episodes, net 0) turn yaw 0.800 -> 0.871, "
             "steady state 1.02 -> 1.11, onset unchanged (0.30 / 0.63 vs teacher 0.57 / 1.06), falls 2 -> 3 of 100.",
    "candidates": {
        "common": "start from lc2_s{k}; walker seed k <-> navigator net k; training seed 400 + k",
        "Y1a_ppo_yaw2": "scripts/lc4_ppo.py (= lc3_ppo + open-loop replay of REAL navigator command streams from L-C2 R1, "
                        "data/lc4_data/navcmd_streams.npz, on 75 % of envs, + reward -W_yaw |w_z - c_wz| dt): W_yaw 2, "
                        "150 iterations x 256 envs, lr 5e-5, BC 1 -> 0.2, fall penalty 10, --pg-mask-diverged 1e-3; final iterate",
        "Y1b_ppo_yaw4_v1": "as Y1a with W_yaw 4 and forward-speed weight 1 (lc3 --speed-w)",
        "Y2_dagger_yw": "yaw-weighted distillation: L9 stage-C fine-tune of lc2_s{k} on L-C2 rounds R1 + R2 re-weighted on "
                        "turn ticks by w = 1 + clip((|c_wz| - w_z sign(c_wz))/0.25, 0, 4) (scripts/lc4_weight_data.py) + "
                        "teacher_0-2 + own_t2c_sp_s{k}; 10 epochs, lr 5e-4 -> 5e-5, lambda 0.3/0.3",
        "driver": "scripts/lc4_train.sh; GPU budget <= 2 h (stop rule: if exceeded, screen what exists)"},
    "screening": {
        "seeds": "96200 + 1000k + i, i < 300 (900 episodes per arm)",
        "arms": "b_teacher, c_snn, e_lc2, Y1a, Y1b, Y2",
        "rule": "1. fall guard: eligible iff screening fall % <= the original walker t2c_sp's screening fall % (the deployed "
                "D31 walker: no more falls than the stack uses today; replaces L-C3's LC2 + 1 pt guard, which removed every "
                "teacher-speed candidate on 7-vs-15 events); 2. manipulation check: eligible iff pooled in-stack turn yaw "
                ">= LC2's + 0.03 rad/s; 3. among eligible maximise screening success, ties within 0.5 pts -> higher turn yaw, "
                "then lower walker nJ/step; 4. fallbacks flagged: none passes 2 -> max success among those passing 1; none "
                "passes 1 -> lowest fall %. scripts/lc4_select.py -> choice.json + sha before any evaluation episode."},
    "evaluation": {
        "seeds": "103000 + 1000k + i, i < 1000 (103000-105999)",
        "arms": {"b_teacher": "teacher", "c_snn": "t2c_sp_s{k}", "e_lc2": "lc2_s{k}", "y_lc4": "chosen candidate",
                 "g_tslow": "speed-matched teacher, forward command x 0.874 (L-C3 calibration; same stack and teacher, reused)"},
        "episodes": "5 x 3 x 1000 = 15000, paired by env seed, turn recorder on; scripts/lc4_run.py, 3 workers",
        "units": "(net, block of 25 seeds), 120 per arm"},
    "primary_holm2": {"P1": "(y) - (e) success, two-sided paired t; supported iff Holm p < 0.05 and delta > 0",
                      "P2": "(y) - (b) success TOST +-5 pts (L-C margin); supported iff Holm p < 0.05"},
    "verdict": "P2 -> 'closes the gap'; P1 without P2 -> 'improves on LC2'; neither -> 'does not improve on LC2'",
    "secondary_holm9": ["(y)-(e) turn yaw toward command (unit tick-weighted)", "(y)-(e) onset yaw (ticks 2-4)",
                        "(y)-(e) track_wz (lc_core)", "(y)-(e) fall %", "(y)-(e) moving collisions per 100 s",
                        "(y)-(e) static collision %", "(y)-(e) uJ/m", "(y)-(c) success", "(g)-(b) success (L-C3 P3 replication)"],
    "descriptive": ["5-way split", "per-net", "turn vx / forward vx / speed", "onset profile", "concordance", "time to goal",
                    "walker nJ/step", "contrasts vs teacher"],
    "prediction": "Y1a or Y1b chosen; turn yaw +0.05-0.10 over LC2 mostly in the steady state, onset lag largely unchanged; "
                  "P1 small positive (0 to +2), likely not significant; P2 not supported.",
    "stats": "P1 protocol as L-C/L-C3: paired t on unit means, Wilcoxon check, bootstrap 10 000 (default_rng(0)), TOST 90 % CI, Holm",
    "gifs": "teacher / original / LC2 / LC4 side by side: lowest evaluation seed (net 0 first) where y reaches and e fails; "
            "lowest where b, c, e, y all fail; chase cam of y on the first episode, cropped around its first turn bout",
}


def sha(p):
    return hashlib.sha256(open(os.path.join(ROOT, p), "rb").read()).hexdigest()


def main():
    if os.path.exists(OUT):
        raise SystemExit("exists")
    p = dict(PREREG, written_utc=datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
             code_sha256={f: sha(f) for f in CODE})
    json.dump(p, open(OUT, "w"), indent=1)
    h = hashlib.sha256(open(OUT, "rb").read()).hexdigest()
    open(os.path.join(D, "preregistration.sha256"), "w").write(f"{h}  preregistration.json\n")
    print(h)


if __name__ == "__main__":
    main()
