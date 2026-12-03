"""Write + hash the L-C pre-registration (before any evaluation episode). Refuses to overwrite."""
from __future__ import annotations

import datetime
import hashlib
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "archive", "LC_full_stack", "preregistration.json")


def sha(p):
    return hashlib.sha256(open(os.path.join(ROOT, p), "rb").read()).hexdigest()


CODE = ["scripts/lc_core.py", "scripts/lc_run.py", "scripts/lc_prereg.py", "src/nmc/envs/go2_nav_env.py",
        "src/nmc/platform/go2_rl_walker.py", "src/nmc/controllers/snn_v2.py", "scripts/p2_shifts.py",
        "src/nmc/locomotion/np_popsan.py", "src/nmc/locomotion/l9_io.py", "scripts/l9_variants.py",
        "scripts/l9_energy.py", "scripts/la_energy.py", "src/nmc/eval/energy_v2.py",
        "assets/go2_policy_export.npz"] + [f"assets/snn_v2/snn_v2_seed{k}.pt" for k in range(3)] + \
       [f"data/l9_final/t2c_sp_s{k}.pt" for k in range(3)]

PREREG = {
    "title": "L-C full-stack demo (R4): SNN v2 navigator -> velocity command -> walker -> MuJoCo Go2",
    "written_utc": None,
    "status": "written before any evaluation episode (seeds 14000-16999 never run before this file)",
    "pilot": {
        "purpose": "timing + smoke + determinism only, NOT evaluation data, never analysed for claims",
        "seeds": "net k: 11900+1000k+i, i<20 -> 11900-11919, 12900-12919, 13900-13919 (4 arms each, 240 eps)",
        "file": "archive/LC_full_stack/pilot/pilot_episodes.jsonl",
        "timing": "240 episodes in 14 s on 8 workers (~0.3-0.5 s per episode); rerun of 8 episodes bit-identical",
        "note": "pilot seeds 12900-12919/13900-13919 lie inside the originally planned 12000+ range, so the "
                "evaluation range was moved to 14000+ to stay disjoint from the pilot",
    },
    "world": {
        "env": "Go2NavEnv (src/nmc/envs/go2_nav_env.py) via p2_shifts make_env('none', make_env_cfg('none', 0)): "
               "10 m arena, 8 static + 3 dynamic cylinder obstacles (r 0.4 m, 0.15-0.4 m/s), random start/goal "
               "(>= 4 m apart), goal radius 0.6 m, 60 s limit, no shift, no sensor faults",
        "fact": "the navigator's world IS a MuJoCo scene with the legged Go2 in it (D3); the LiDAR (32 rays, 8 m, "
                "mj_ray on geom group 4) is cast from the trunk pose every decision, collision = MuJoCo contact "
                "between any robot geom and an obstacle/wall, fall = trunk height < 0.15 m or up_z < 0.3",
        "rates": "navigator 25 Hz (1 decision per env step); walker 50 Hz (2 ticks per decision, command held = "
                 "zero-order hold); physics 250 Hz (5 substeps per tick)",
        "commands": "navigator action -> env ACTIONS table: forward (0.6, 0, 0), left (0.3, 0, +1.0), right "
                    "(0.3, 0, -1.0), brake (0, 0, 0) [vx m/s, vy m/s, wz rad/s]; all inside the walkers' training "
                    "range (teacher |vx|<=~1.5, |wz|<=1.2; L9 distillation mixture |vx|<=1.2, |wz|<=1.0), so no "
                    "clipping, scaling or yaw-rate limiting is applied",
    },
    "arms": {
        "a_kin": "navigator on a kinematic unicycle in the SAME MuJoCo arena: trunk moved by the commanded (vx, wz) "
                 "at 50 Hz (midpoint heading), legs frozen in the home pose, trunk at home height, obs vx/yaw_rate = "
                 "commanded values, collision = the same MuJoCo contact check (mj_forward), cannot fall. (The P2 "
                 "numbers were obtained in condition b; P2 has no kinematic run. The old kinematic env nav_env.py is "
                 "PyBullet with a different layout generator, so it is not used.) Implemented by replacing bot.step "
                 "on the env instance; env code untouched.",
        "b_teacher": "navigator -> Playground MLP teacher walker (Go2RLWalker, NumpyGo2Policy, float64) = exactly the "
                     "P2 / T2 training and evaluation condition",
        "c_snn": "navigator -> L9 spiking walker t2c_sp (PopSAN T2, carried state, lambda 0.3), float32 weights; "
                 "walker checkpoint data/l9_final/t2c_sp_s{k}.pt with k = navigator net index; walker state reset "
                 "at episode start, carried across ticks and decisions",
        "d_snn8": "as c with int8 per-tensor symmetric weights (l9_variants 'q8', F1 quantise_weights) = the D31 "
                  "deployment path",
        "navigator": "frozen SNN v2 nets 0, 1, 2 (assets/snn_v2/snn_v2_seed{k}.pt, SNNv2Controller, float), fresh "
                     "controller per episode (evaluator behaviour)",
    },
    "evaluation_units": {
        "seeds": "net k uses env seeds 14000+1000k+i, i in [0, 1000) -> 14000-14999, 15000-15999, 16000-16999; "
                 "disjoint from P1/P3/P4 (7000-9xxx), E56 (9500-9639), S4b (9200-9359), T2 eval (30000-30149), "
                 "T2/S5 training (20000-29xxx, 121000+), L9 walk-test (100-152, 9000-9104), old L-C demo (77000+), "
                 "pilot (above)",
        "pairing": "every arm runs the identical (net, env seed) episode list -> paired by env seed",
        "unit": "unit = (net, block of 25 consecutive seeds): 3 nets x 40 blocks = 120 units of 25 episodes per arm "
                "(3000 episodes per arm, 12000 total); unit metric = mean over its episodes (rates) or ratio of sums "
                "(energy per metre)",
        "size_rationale": "pilot ~0.4 s/episode -> 12000 episodes ~15 min on 8 workers, far inside the 3 h budget; "
                          "N chosen for TOST power at +-5 pts, not tuned on outcomes",
    },
    "metrics": {
        "success": "reached goal (distance < 0.6 m) before collision/fall/60 s",
        "collision": "episode ended by robot-obstacle/wall contact (static/dynamic kind recorded)",
        "fall": "episode ended by a fall",
        "time_to_goal": "env time at goal, on episodes successful in BOTH arms of a contrast (paired)",
        "path_length": "sum of trunk xy displacement per 50 Hz tick; on episodes successful in both arms; also "
                       "path / initial goal distance",
        "energy_per_metre": "per unit: sum over episodes of (E_nav x decisions + E_walk x ticks) / sum path_m, in uJ/m. "
                            "E_nav = per-episode SNN v2 nJ/decision from measured spikes + sigma-delta events "
                            "(energy_v2.snn_events_energy, int8, layer-1 current held, P2 accounting); E_walk = "
                            "L9 E1-v2 int8 nJ/step (l9_energy.energy_row): spiking arms from that episode's "
                            "closed-loop spike rates, teacher = its fixed int8 price (1143.2 nJ; it runs float, "
                            "priced int8 as in L9), kinematic = 0 (no locomotion controller; navigator only). "
                            "HEADLINE scenario = each layer's archived headline: navigator state in SRAM (P2 881 nJ), "
                            "walker state in registers (L9 26.3 nJ); secondary: both SRAM, both registers. "
                            "Also reported split into navigator and walker parts, and per successful-episode metre.",
        "tracking": "per 50 Hz tick |v_xy,body - c_xy| (m/s) and |wz - c_wz| (rad/s), mean over ticks (includes "
                    "transients after the navigator switches commands); 'settled' = ticks whose command has been "
                    "unchanged for >= 0.5 s. Zero by construction in arm a.",
    },
    "statistics": {
        "protocol": "P1: paired units, two-sided paired t on unit means (Wilcoxon as check), 95 % bootstrap CI "
                    "(10,000 resamples of units) of the mean paired difference, TOST via paired t at the stated "
                    "margin, Holm within each family",
        "primary_family_success": {
            "H1": "(c) - (b) success: TOST-equivalent at +-5 pts (pre-registered hypothesis: equivalent)",
            "H2": "(c) - (a) success within 10 pts: non-inferiority, one-sided paired t of delta > -10 pts (and 95 % CI "
                  "lower bound > -10)",
            "H3": "(d) - (a) success within 10 pts: as H2",
            "holm": "Holm over H1-H3 (H1 uses the TOST p)",
        },
        "secondary_family": "Holm over: (d)-(c) success TOST +-5 (int8 = float); (b)-(a) success difference; (c)-(b) "
                            "fall rate; (c)-(b) collision; (c)-(b) energy per metre (headline); (c)-(b) tracking xy; "
                            "(c)-(b) time to goal; (c)-(b) path length",
        "descriptive": "every metric for every arm with 95 % bootstrap CI over units; per-net breakdown",
        "honesty": "report all results whatever their direction; any analysis not listed here is exploratory",
    },
    "deliverable_rules": {
        "gif": "full-stack GIF = arm c, net 0, first evaluation seed (14000), whatever its outcome; plus a 4-arm "
               "side-by-side of the same episode; frames checked by eye; replay outcome must match the logged row",
        "trajectory_figure": "net 0 seed 14000 and the next two seeds (14001, 14002), all arms overlaid",
    },
}


def main():
    if os.path.exists(OUT):
        raise SystemExit(f"refusing to overwrite {OUT}")
    PREREG["written_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
    PREREG["code_sha256"] = {p: sha(p) for p in CODE}
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    txt = json.dumps(PREREG, indent=1)
    with open(OUT, "w") as f:
        f.write(txt)
    h = hashlib.sha256(txt.encode()).hexdigest()
    with open(OUT.replace(".json", ".sha256"), "w") as f:
        f.write(f"{h}  preregistration.json\n")
    print(PREREG["written_utc"], h)


if __name__ == "__main__":
    main()
