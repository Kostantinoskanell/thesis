"""L-B: write archive/LB_weak_leg/preregistration.json + .sha256 (refuses to overwrite).

Frozen BEFORE the rule-tuning screen and before any evaluation episode. The design-phase data it cites
(oracle probes, severity screen) are screening-set runs (reset seeds 23000-23199) and are exploratory.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
OUT = os.path.join(ROOT, "archive/LB_weak_leg/preregistration.json")
CODE = ["src/nmc/locomotion/lb_adapt.py", "src/nmc/locomotion/mujoco_walker.py", "src/nmc/locomotion/np_popsan.py",
        "src/nmc/locomotion/mujoco_cpg.py", "src/nmc/locomotion/l9_io.py", "src/nmc/locomotion/l9_protocol.py",
        "scripts/lb_run.py", "scripts/lb_stats.py", "scripts/lb_analysis.py", "scripts/lb_choose.py",
        "scripts/lb_collect_dr.py", "scripts/lb_dr_train.sh", "scripts/l9_distill.py", "scripts/l9_variants.py",
        "tests/test_lb_adapt.py"]
WALKERS = [f"data/l9_final/t2c_sp_s{k}.pt" for k in range(3)] + [f"data/l9_final/cpg_t3c_sp_s{k}.pt" for k in range(3)] + \
          [f"data/l9_final/t2c_sp_s{k}_l9calib.npz" for k in range(3)]


def sha(p):
    return hashlib.sha256(open(os.path.join(ROOT, p), "rb").read()).hexdigest()


def severity_summary():
    from lb_stats import load_rows
    rows = load_rows(os.path.join(ROOT, "archive/LB_weak_leg/results/design/severity_screen.jsonl"))
    out = {}
    for r in rows:
        d = out.setdefault(r["shift"], dict(n=0, falls=0, taskfail=0))
        d["n"] += 1; d["falls"] += r["fell"]; d["taskfail"] += bool(r["fell"] or not (r["xy_err"] <= 0.35))
    for d in out.values():
        d["fall_rate"] = d["falls"] / d["n"]; d["taskfail_rate"] = d["taskfail"] / d["n"]
    ladder = [0.6, 0.5, 0.4, 0.3]
    pick = next((g for g in ladder if out[f"weakFR{g:g}"]["fall_rate"] >= 0.20), ladder[-1])
    return out, pick


def main():
    if os.path.exists(OUT):
        raise SystemExit(f"refusing to overwrite {OUT}")
    sev, fr_gain = severity_summary()
    pre = dict(
        title="L-B weak-leg adaptation as designed (R4 L-B): per-leg modulation, CPG amplitude/phase modulation, "
              "R-STDP weight plasticity, DR-trained walker, vs frozen (MuJoCo spiking Go2 walker)",
        frozen_at=time.strftime("%Y-%m-%d %H:%M:%S %Z"),
        background=["R4 L-B design (archive/R4_experiment_design/README.md); audit AU row L-B and section 5 item 5: only "
                    "ThreshAdapt + gates were ever tested on the walker (L9 2c, L9b).",
                    "D31: do not use threshold homeostasis on the walker (ThreshAdapt +24.5 pts falls under weak RL x0.6).",
                    "L9b erratum: task failure must be computed on ALL episodes (not both-survived)."],
        walkers=dict(
            t2c_sp="data/l9_final/t2c_sp_s{0,1,2}.pt (D31 walker; arms frozen, rm, rm_noise, rstdp, ta)",
            cpg="data/l9_final/cpg_t3c_sp_s{0,1,2}.pt (L9 CPG + spiking residual T3: the CPG arm that met L9's 'walks' "
                "criterion; arms cpg_frozen, cpg_rm, cpg_noise)",
            dr="assets/lb_dr/dr2_s{k}.pt: t2c_sp_s{k} + 2 DAgger rounds (512 envs x 1000 steps each, student-driven, "
               "teacher-labelled) under per-env leg-weakness DR (p 0.2 nominal, else leg U{FR,FL,RR,RL}, gain U(0.4, 1.0), "
               "gain on kp, kd, torque limit), each round followed by a fine-tune (L9 stage-C recipe: lam 0.3, enc-lam 0.3, "
               "10 epochs, cosine 5e-4 -> 5e-5) on teacher_k + dagger_pilot_t2c_r4 + own_t2c_sp_s{k} + the rounds so far "
               "(scripts/lb_dr_train.sh, scripts/lb_collect_dr.py). Round 2 is the DR walker (no selection).",
            nomft="assets/lb_dr/nominal2_s{k}.pt: identical recipe with nominal (no-shift) rounds: the 'more DAgger "
                  "training' control for DR.",
            note="DR / nomft checkpoints are being trained while this file is frozen; their sha256 are recorded in "
                 "choice.json (written before any evaluation episode). If a DR training run fails, that is reported, "
                 "not replaced by a selected run."),
        shifts=dict(
            primary=dict(shift={"weak_leg": "RL", "weak_gain": 0.6}, name="weakRL0.6",
                         why="L9's pre-registered weak-leg severity (lb_severity.json d5f1cde8...; kp, kd and torque "
                             "limit of the rear-left leg x 0.6); frozen t2c_sp falls 27-30 % on the fresh screening "
                             "blocks (severity_screen), i.e. clearly hurt but not falling every time."),
            secondary=dict(shift={"weak_leg": "FR", "weak_gain": fr_gain}, name=f"weakFR{fr_gain:g}",
                           rule="mildest of FR x {0.6, 0.5, 0.4, 0.3} with frozen t2c_sp screening fall rate >= 20 % "
                                "(L9's rule), applied to severity_screen.jsonl", why="a front leg on the other side: "
                                "the rules must not be tuned to one leg; DR covers every leg."),
            noshift=dict(shift={}, name="none", why="gait-safety / cost of the adaptive arms with no fault"),
            severity_screen=sev),
        protocol=dict(
            unit="(walker seed k in {0,1,2}, block b); 3 x 40 = 120 evaluation units per arm and shift",
            block="20 consecutive 20-s episodes (L9 walk-test episodes: Playground reset distribution, held command, "
                  "flat floor, no pushes, fall = tilt > 60 deg or height < 0.15 m); episode j of block b: command "
                  "CANONICAL[(b + j) mod 10] (each window of 10 episodes contains every canonical command once), reset "
                  "seed base + 20 b + j; learned state carries across the episodes of a block; network state reset "
                  "per episode; blocks independent",
            seeds=dict(eval="24000-24799 (b 0-39)", screen="23000-23199 (b 0-9)",
                       disjoint_from="L9/L9b/L9c walker seeds 100-199, 9000-9359, 17000-17159; collection >= 10,000,000 "
                                     "(DR rounds 10,800,000-10,801,299)",
                       rule_rng="per unit np.random.default_rng([4242, set_id, k, b])"),
            runner="scripts/lb_run.py (spawn pool, <= 3 workers, OMP_NUM_THREADS=1, gc.collect() after every episode)"),
        arms=dict(
            frozen="t2c_sp as distilled",
            rm="t2c_sp + LegModulator(amp, phase, off; 12 params: 4 legs x [log-gain on the leg's action, first-order "
               "phase lead k(a - a_prev), thigh +o / calf -o posture offset]) + RMPerturbation (antithetic per-env "
               "perturbation xi ~ N(0, sigma^2), window 25 steps (+xi) then 25 steps (-xi), theta += eta (R+ - R-)/2 "
               "xi/sigma, |theta| <= 0.5, effective |theta + xi| <= 1.0, no learning / no perturbation in the first 50 "
               "steps of an episode); reward r = -(|v_xy - c_xy| + 0.5 |w_z - c_wz|) from IMU velocimeter + gyro + "
               "command only; theta starts at 0 in every block and carries across its episodes",
            rm_noise="rm with eta = 0 (same perturbations, no learning): exploration-noise control",
            cpg_frozen="cpg_t3c_sp as distilled",
            cpg_rm="cpg_t3c_sp + CPGModulator (8 params: per-leg CPG amplitude offset d_alpha added to the walker's own "
                   "alpha, per-leg CPG phase offset d_phi added to the trot offsets) + the same RMPerturbation",
            cpg_noise="cpg_rm with eta = 0",
            rstdp="t2c_sp + batched NumPy port of L4's R-STDP (PopSpikingRSTDPController): fc0 + readout fc3 plastic, "
                  "a+ 0.008, a- 0.009, tau+- 20 ms, tau_e 200 ms, 10 ms per spiking tick, anchor 0.005 per step, bounds "
                  "+-2 max|W0|, modulator = r - r_bar (L4 'rpe', r_bar EMA 0.02) with the same reward r; per-env weight "
                  "deltas carried across the block's episodes",
            ta="t2c_sp + L9 ThreshAdapt variant 'ta' (per-episode reset), EXPLORATORY reference to L9 / L9b",
            dr="DR walker (above)", nomft="nominal-fine-tune control (above)"),
        tuning=dict(
            grids=dict(rm=[dict(sigma=s, eta=e) for s in (0.05, 0.1) for e in (0.5, 2.0, 8.0)],
                       cpg_rm=[dict(sigma=s, eta=e) for s in (0.05, 0.1) for e in (0.5, 2.0, 8.0)],
                       rstdp=[dict(eta=e) for e in (0.05, 0.5, 5.0)]),
            data="screen set, 3 walker seeds x 10 blocks (30 units), primary shift only",
            rule="scripts/lb_choose.py: per arm the config with the lowest mean late-window task-failure rate over the "
                 "30 screening units; ties -> smaller eta, then smaller sigma. choice.json + choice.sha256 written before "
                 "any evaluation episode; rm_noise / cpg_noise use the chosen sigma of rm / cpg_rm."),
        outcomes=dict(
            taskfail="per episode: fell OR planar velocity error > 0.35 m/s (L9b TASK_FAIL_XY); defined for EVERY episode "
                     "(never conditioned on survival)",
            unit_outcome="mean over the unit's episodes in a window: late = episodes 10-19 (primary), early = 0-9, all",
            secondary=["falls", "heading drift |mean w_z - c_wz| (episodes > 2 s; also survived-only)",
                       "forward-speed error |v_x - c_x| on fwd/back commands (also survived-only)",
                       "adaptation curves: taskfail / falls / drift by episode index", "action jitter, trunk height",
                       "learned parameter trajectories"]),
        hypotheses=dict(
            H1="Per-leg reward-modulated modulation (rm) lowers late task failure of the D31 walker under the weak leg "
               "vs frozen (P1), and more than exploration noise alone (P2).",
            H2="CPG amplitude/phase modulation (cpg_rm) lowers late task failure of the CPG walker vs cpg_frozen (P3), "
               "and more than noise alone (P4).",
            H3="R-STDP weight plasticity (rstdp) lowers late task failure vs frozen (P5).",
            H4="The DR-trained walker lowers task failure vs frozen (P6), because of the DR data rather than the extra "
               "training (dr vs nomft, P7).",
            H5="rm vs dr (P8): is online adaptation competitive with training for the fault?",
            prior_expectation="honest guess before data: the rules have little headroom (oracle probes: the best fixed "
                              "weak-leg setting lowers screening falls by ~10-15 pts, and the tracking reward is only "
                              "loosely tied to falls), DR likely helps."),
        analysis=dict(
            primary_family=["P1 rm-frozen", "P2 rm-rm_noise", "P3 cpg_rm-cpg_frozen", "P4 cpg_rm-cpg_noise",
                            "P5 rstdp-frozen", "P6 dr-frozen", "P7 dr-nomft", "P8 rm-dr"],
            metric="late-window task failure, shift weakRL0.6, paired by unit (k, b)",
            test="two-sided sign-flip permutation on unit differences (20,000 flips), Holm over the 8 tests, alpha 0.05; "
                 "95 % CI hierarchical bootstrap (walker seeds, then blocks; 10,000 reps); TOST +-5 pts via the 90 % CI",
            adapts="arm (rm / cpg_rm / rstdp) 'adapts' iff: Delta vs its frozen reference < 0, Holm p < 0.05, 95 % CI "
                   "upper < 0; AND DiD (late - early) vs reference < 0 with 95 % CI upper < 0; AND no-shift task failure "
                   "(all 20 episodes) arm - reference with 90 % CI upper < +5 pts (gait not destabilised); AND arm - dr "
                   "point estimate <= 0",
            other_verdicts="P2/P4 learning beyond noise: Delta < 0 with Holm p < 0.05. P6 DR helps / P7 DR data: same. "
                           "Equivalent: 90 % CI within +-5 pts. Harm: Delta > 0, Holm p < 0.05. Otherwise inconclusive.",
            secondary_shift="same 8 contrasts under the secondary shift, own Holm family, labelled SECONDARY",
            exploratory="ta vs frozen; per-command tables; parameter trajectories; no-shift tracking costs; anything "
                        "chosen after seeing evaluation data",
            implementation="scripts/lb_analysis.py (hash below); cross-check: paired task-failure deltas must equal the "
                           "difference of pooled rates (complete paired design)",
            power="frozen-vs-arm unit-difference SD expected ~0.10-0.15 (10 binary episodes per unit): with 120 units the "
                  "unit-level MDE80 is ~3-4 pts; the hierarchical bootstrap over 3 walker seeds is wider (reported)."),
        gifs="side-by-side frozen | rm | dr | rstdp (t2c family) and cpg_frozen | cpg_rm under weakRL0.6: one late-block "
             "episode where an adaptive / DR arm succeeds and frozen fails, one where all fail; PNG strips; each "
             "replay re-runs the full job batch and must reproduce the logged row",
        deviations="any change after this file is listed in the README with its reason; analyses not listed here are "
                   "exploratory",
        code_sha256={p: sha(p) for p in CODE},
        walker_sha256={p: sha(p) for p in WALKERS},
    )
    with open(OUT, "w") as f:
        json.dump(pre, f, indent=1)
    h = hashlib.sha256(open(OUT, "rb").read()).hexdigest()
    open(OUT.replace(".json", ".sha256"), "w").write(f"{h}  preregistration.json\n")
    print(h, "secondary FR gain", fr_gain)


if __name__ == "__main__":
    main()
