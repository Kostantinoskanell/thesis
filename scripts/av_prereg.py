"""AV: write archive/AV_avoidability/preregistration.json + .sha256 (before any screening / evaluation episode)."""
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import av_runner as R  # noqa: E402

LOCK = ["scripts/av_runner.py", "scripts/av_choose.py", "scripts/av_geometry.py", "scripts/av_bitcheck.py",
        "scripts/av_prereg.py", "scripts/e4_runner.py", "scripts/bl_runner.py", "scripts/p2_runner.py",
        "scripts/p2_shifts.py", "src/nmc/envs/go2_nav_env.py", "src/nmc/controllers/mpc_variants.py",
        "src/nmc/controllers/mpc_teacher.py", "src/nmc/controllers/privileged_expert.py",
        "src/nmc/controllers/looming_reflex.py", "src/nmc/controllers/snn_v2.py",
        "archive/E4_world_shifts/choice.json", "archive/T1_teacher_v2/sysid.json"]
sev = R.severities()
P = {
    "track": "AV moving-collision avoidability (W2, 2026-12-04)",
    "written": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    "question": "How many Frozen SNN v2 moving collisions (no shift; E4 fast x5 / pursuer 0.45 / crowd +9) can be "
                "avoided by (a) a privileged controller that knows mover positions AND velocities, (b) the same "
                "controller with positions only, (c) the existing teachers; and does a LiDAR-only looming reflex on "
                "Frozen SNN v2 recover any of it (exploratory)?",
    "conditions": {c: {"shift": c, "severity": sev[c], "onset_s": 3.0} for c in R.CONDS},
    "arms": {
        R.F: "Frozen SNN v2 (nets 0-2). Rows REUSED from archive/E4_world_shifts/runs/ev_<cond>/ (bit-identity "
             "re-checked through av_runner: bitcheck/bitcheck_bitcheck.json, 1440/1440 rows identical on all 32 E4 "
             "columns: net 0 seeds 53000-53009 + net 1 seed 53010 + net 2 seed 53011, 4 conditions).",
        R.MX: "(a) MoverModelMPC('exact'): T1 MPC teacher (sysid unicycle, 256 lattice + 64 random + warm-start "
              "candidates, 3.2 s horizon, re-plan every 40 ms), clairvoyant mover model: constant velocity + wall "
              "bounce (= the env law) for normal movers, the env's pure-pursuit law rolled out against each candidate "
              "for the pursuer. No parameter tuned for AV.",
        R.MP: "(b) MoverModelMPC('pos'): identical, but every mover is predicted to stay at its current position "
              "(no velocity), re-observed every 40 ms.",
        R.MT: "(c1) MoverModelMPC('cv') == T1 MPCTeacher unchanged (constant-velocity extrapolation of the CURRENT "
              "velocity, also for the pursuer). The teacher SNN v2 was distilled from (T2/P2; DAgger with soft labels). "
              "P4's ShiftAwareMPCTeacher falls through to the same plan() on world shifts. Without a pursuer this is "
              "the SAME code path as MPC-exact (plan() delegates), so it is run only on the pursuer condition; "
              "identity is checked on 2 seeds x 3 conditions (exp t1_identity: rows identical except ms_per_dec).",
        R.AS: "(c2) PrivilegedExpert A* (inflate 0.9, fallbacks 0.9/0.7/0.55; constant-velocity sweep 0/0.3/0.6 s + "
              "brake-yield rule): the teacher of the old P1 nets (collect_expert_go2.py / dagger_go2.py).",
        R.LOOM: "EXPLORATORY diagnostic: Frozen SNN v2 + LoomingReflex (LiDAR + v + omega only; ego-motion-compensated "
                "per-beam range rate; threat -> response held 0.2 s). Config chosen on fresh screening seeds by the "
                "mechanical rule below -> choice.json.",
    },
    "design": {
        "pairing": "E4 evaluation units exactly: unit seeds 53000-53039, env seed = seed*100 + ep, 30 episodes. The "
                   "privileged arms do not depend on the SNN net, so their unit is the seed (net = -1, 40 units x 30 "
                   "eps = 1200 episodes per condition); Frozen per seed = mean over its 3 nets (90 episodes). "
                   "Looming reflex: 3 nets x 40 seeds = 120 units paired with Frozen per (net, seed).",
        "n_priv_seeds": 40,
        "priv_arms_by_cond": {"none": [R.MX, R.MP, R.AS], "fast_movers": [R.MX, R.MP, R.AS],
                              "pursuer": [R.MX, R.MP, R.MT, R.AS], "crowd": [R.MX, R.MP, R.AS]},
        "episodes": "privileged 3 arms x 4 cond x 1200 + MPC-T1 1200 = 15,600; reflex 4 x 3600 = 14,400; "
                    "screening 13 x 4 x 360 = 18,720; t1_identity 180",
        "note_pursuer_spawn": "the pursuer spawn draw depends on the robot pose at the onset (E4 caveat), so arms may "
                              "face different pursuer spawns in the same env seed; pairing is by env seed (noise, not bias)",
    },
    "outcomes": {
        "primary": "moving-collision % = episodes ending in a collision with a moving obstacle (collision_kind == 'dynamic')",
        "five_way": "success / moving collision / static collision / fall / timeout",
        "avoidable_fraction": "R(arm) = 1 - mean_s moving(arm) / mean_s moving(Frozen), seed-level means; "
                              "95% CI by seed bootstrap (10,000 resamples, numpy default_rng(0))",
        "episode_level_secondary": "among (net, seed, ep) where Frozen hit a mover, % of the same env episodes in which "
                                   "the arm did not end in a moving collision (pooled; descriptive; trajectories differ)",
    },
    "hypotheses": {
        "H1_avoidable": "MPC-exact cuts moving collisions by >= 50% relative to Frozen. Per condition: H0 R <= 0.5, "
                        "one-sided seed-bootstrap p = (#{R* <= 0.5} + 1) / (B + 1); Holm over 4 conditions; supported "
                        "in a condition iff Holm p < 0.05.",
        "H2_velocity_matters": "MPC-pos has more moving collisions than MPC-exact. Per condition: seed-paired t-test of "
                               "moving%(pos) - moving%(exact), two-sided, Holm over 4: 'velocity helps' iff Holm p < 0.05 "
                               "and delta > 0; 'equivalent' iff TOST +-3 pts Holm p < 0.05; else inconclusive. "
                               "Descriptive: share of the avoidable part that needs velocity = (R_exact - R_pos) / R_exact.",
        "H3_teachers": "T1 teacher (= MPC-exact on none/fast/crowd, MPC-T1 on pursuer) and A* teacher vs Frozen, moving %; "
                       "seed-paired t, Holm over 8 (2 teachers x 4 conditions). Pursuer only: MPC-T1 vs MPC-exact "
                       "(what knowing the pursuit law adds), paired t, unadjusted, secondary.",
        "H4_loom_EXPLORATORY": "Frozen+loom vs Frozen: delta moving % and delta success, paired over 120 (net, seed) units, "
                               "Holm over 8 (2 outcomes x 4 conditions); labels helps / hurts / equivalent (TOST +-3) / "
                               "inconclusive. Recovered share = (Frozen - loom) / (Frozen - MPC-exact) moving %. "
                               "Exploratory: hand-designed, one screening round.",
    },
    "geometry": {
        "script": "scripts/av_geometry.py (locked below)",
        "sample": "every Frozen SNN v2 moving collision in the bitcheck trajectories of net 0, seeds 53000-53009, all 4 "
                  "conditions (counts from the bitcheck rows, which equal E4's: none 47, fast 170, pursuer 125, crowd "
                  "123 = 465; the geometry test itself has NOT been run on them before this prereg)",
        "test": "at lead L before the impact decision: exists an admissible motion collision-free (movers' true "
                "futures, pursuer law per candidate, statics, walls) until t_imp + 1 s? Set A unicycle (sysid model, "
                "4 actions, T1 lattice + all 2-segment + 3-segment-on-0.24 s-grid sequences, T1 two-circle footprint); "
                "set B holonomic disc r 0.35 m, |u| <= 0.51 m/s (optimistic).",
        "primary": "L = 1.0 s, set A, margin 0: % geometrically unavoidable (Wilson CI), per condition",
        "secondary": "L = 0.5 / 1.5 / 2.0 s; set B; margin = median model clearance at the logged impact (if > 0)",
    },
    "loom_screening": {
        "seeds": R.SCREEN_SEEDS, "nets": [0, 1, 2], "episodes_per_unit": 30, "conditions": list(R.CONDS),
        "grid": R.LOOM_GRID,
        "rule": "maximise the mean over the 4 conditions of success %; ties within 0.1 pts -> lower mean moving %, then "
                "fewer overrides, then grid order; chosen even if it does not beat Frozen (also run on the screen)",
        "seed_freshness": "seed_scan.json: 21,720 CSVs under archive/ + data/ have no seed/env_seed in 55000-55099 / "
                          "5,500,000-5,509,999; no literal 5500x in archive/scripts json/py",
    },
    "gifs": {
        "panels": [R.F + " net 0 (E4 row)", R.MX, R.MP, R.LOOM + " net 0"],
        "rule_G1": "per condition, first (seed asc, ep asc) with Frozen net 0 = moving collision (pursuer: hit by the "
                   "pursuer) and MPC-exact = success",
        "rule_G2": "per condition, first (seed asc, ep asc) with Frozen net 0 = moving collision and MPC-exact = moving collision",
        "checks": "every panel replay compared with its logged row (reached, collision, collision_kind, fell, steps)",
    },
    "pre_prereg_runs": [
        "unit tests tests/test_av_avoidability.py (synthetic + throw-away env seeds 5,900,001-5,900,004)",
        "timing smoke: seed 53000 ep 0, one episode each of MPC-exact (pursuer), MPC-pos (fast), MPC-T1 (none), "
        "A* (crowd), Frozen (none) -- all 5 reached the goal (seen; 5 of ~30k episodes)",
        "bitcheck: 1440 Frozen rows through av_runner = E4 rows (outcomes already archived by E4)",
        "reflex shadow sanity on throw-away env seeds 5,990,000-5,990,009 (reflex_sanity.json); it changed the e_thr "
        "grid from (0.15, 0.3) to (0.3, 0.5) because 0.15 flagged up to 6% of decisions in a mover-free world",
        "geometry smoke: loading + array shapes on one pursuer collision (no avoidability result computed)",
    ],
    "resources": "<= 4 workers, OMP_NUM_THREADS=1, gc.collect() per episode, RSS budget 5 GB, shared PC (D-A2, E7b running)",
    "mde": "privileged arms, 40 seed units: SD of a seed-level moving-% difference ~8-10 pts -> MDE80 (alpha 0.05/4) "
           "~4.5-5.5 pts; reflex 120 units (E4 Frozen-vs-arm SD ~6-8 pts) -> MDE80 ~2.5-3 pts",
    "code_sha256": {p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest() for p in LOCK},
}
R.OUT.mkdir(parents=True, exist_ok=True)
p = R.OUT / "preregistration.json"
if p.exists():
    raise SystemExit("preregistration.json exists; refusing to overwrite")
p.write_text(json.dumps(P, indent=1))
(R.OUT / "preregistration.sha256").write_text(hashlib.sha256(p.read_bytes()).hexdigest() + "  preregistration.json\n")
print((R.OUT / "preregistration.sha256").read_text())
