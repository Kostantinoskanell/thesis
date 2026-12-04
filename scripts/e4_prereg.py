"""E4: write archive/E4_world_shifts/preregistration.json + .sha256 (run once, before any screening episode).

  .venv/bin/python scripts/e4_prereg.py
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
import e4_runner as R  # noqa: E402

OUT = R.OUT


def sha(p):
    return hashlib.sha256((ROOT / p).read_bytes()).hexdigest()


def main():
    if R.PREREG.exists():
        raise SystemExit("preregistration.json exists; it is hash-locked and must not be rewritten")
    bit = json.loads((OUT / "bitcheck/bitcheck_result.json").read_text())
    arms = R.locked_arms()
    pr = {
        "id": "E4_world_shifts",
        "written": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "status": ("PRE-REGISTERED before any E4 screening or evaluation episode. Done before writing: the env "
                   "edit (additive), golden-digest check of defaults (14/14 identical to the pre-E4 env), a "
                   "scripted-action sanity check of the 3 new shifts on throw-away seeds 5,200,900-5,200,902 "
                   "(braking robot, no controller), and the bit-identity check of all 8 arms on archived units "
                   f"({bit['n_identical']}/{bit['n_rows']} rows identical). scripts/e4_runner.py refuses to "
                   "run screening/evaluation if this file changes."),
        "question": ("World shifts (faster movers, a pursuer, a denser crowd): does any adaptation mechanism help "
                     "(R4 H1' predicts none does), and how large / how controller-insensitive is the moving-"
                     "obstacle collision floor (audit problem B) when the world gets harder?"),
        "shifts": {
            "fast_movers": "every moving obstacle's velocity x severity at the onset (base U(0.15, 0.4) m/s; robot ~0.5 m/s)",
            "pursuer": "one extra obstacle injected at the onset >= 3 m from the robot (>= 1 m from the goal), heading straight at the robot's current position every walker tick at severity m/s (pure pursuit, passes through static obstacles like every mover)",
            "crowd": "round(severity) extra movers (speed U(0.15, 0.4), random heading, bounce at the arena margin) injected at the onset >= 2 m from the robot (>= 1 m from the goal)",
            "onset_s": R.ONSET_S,
            "maps": "random maps (8 static + 3 moving obstacles, as P3/P4/S4 'none'); env seed = unit seed*100 + episode",
            "implementation": "src/nmc/envs/go2_nav_env.py (shift_type fast_movers / pursuer / crowd, new no-op config fields) + scripts/p2_shifts.py registry entries; numerical sanity archive/E4_world_shifts/shift_sanity.json",
        },
        "arms": arms,
        "arm_sources": {
            R.F: "assets/snn_v2/snn_v2_seed{net}.pt",
            R.TA: "P3 eta_choice.json chosen_params.ThreshAdapt (sha256 LF 41c216c7..., recorded CRLF 242f37b4...)",
            R.G: "D30, archive/S4_homeostatic_gate/gate_choice.json params (sha256 8974246d...)",
            R.INT: "D34, archive/S5_integral_threshold/integral_choice.json params (sha256 6b3f11d3...)",
            R.ESC: "BL escape reflex esc_k2_t1_f0, archive/BL_deadlock_baselines/choice.json choice.esc (sha256 e17ea4fe...); bl_runner.DeadlockBreaker imported unchanged",
            R.DR: "P4 DR-frozen nets; their DR distribution (steer_bias, cmd_latency, lidar_yaw, traps, fault mix) has no world shift -> held-out for DR too",
            R.PF: "old P1 SNN nets (scripts/powered_retest.build 'Frozen SNN'), episode loop = bl_runner p1 loop",
            R.PE: "old P1 nets + e-prop (powered_retest.build 'e-prop SNN': eta 0.005, anchor 0.005, D19)",
            "not_run": "e-prop / R-STDP on SNN v2 (never differed from Frozen in P3; compute), BL noise arm, offline-retrain ceilings (no world-shift ceiling nets exist -> % of ceiling not reported), ThreshAdapt+escape",
        },
        "eval_arms": list(arms),
        "code_sha256": {p: sha(p) for p in ["scripts/e4_runner.py", "scripts/bl_runner.py", "scripts/p2_runner.py",
                                           "scripts/p2_shifts.py", "src/nmc/envs/go2_nav_env.py",
                                           "src/nmc/controllers/thresh_integral.py", "scripts/powered_retest.py",
                                           "scripts/e4_prereg.py"]},
        "bitcheck": {"rows": bit["n_rows"], "identical": bit["n_identical"], "file": "bitcheck/bitcheck_result.json",
                     "golden_digests": "code_before/golden_before.json vs golden_after.json: 14/14 identical"},
        "screening": {
            "arm": "Frozen SNNv2 only (severities fixed before any other arm sees a world shift)",
            "units": "3 nets x unit seeds 52000-52007 = 24 units x 30 episodes per condition (env seeds 5,200,000-5,200,729)",
            "conditions": {"none": [0.0], **R.SCREEN_CANDIDATES},
            "rule": ("Per family, S(c) = Frozen success over all 720 screening episodes of candidate c. Band = [20, 60] % "
                     "(R4 rule). (1) If >= 1 candidate has S in band: choose the in-band candidate with |S - 40| "
                     "smallest; ties -> the milder. (2) If all candidates have S > 60: run round 2 for that family "
                     "with candidates " + json.dumps(R.SCREEN2_CANDIDATES) + " on unit seeds 52100-52107 (env "
                     "5,210,000-5,210,729) and apply (1) to round 2; if still none in band choose the most severe "
                     "round-2 candidate and flag 'ceiling-side'. (3) If all have S < 20: choose the mildest and flag "
                     "'floor-side'. (4) If candidates straddle the band without one inside (some > 60, some < 20): "
                     "choose the one with the smaller distance to the band, flag 'no in-band candidate'. Applied by "
                     "scripts/e4_choose.py -> choice.json + choice.sha256 before any evaluation episode."),
            "round2_candidates_used": R.SCREEN2_CANDIDATES,
        },
        "units": {
            "v2_family": "3 nets x unit seeds 53000-53039 = 120 units; arms " + ", ".join(R.V2_ARMS),
            "p1_family": "3 old nets x unit seeds 53000-53019 = 60 units (compute: old nets are ~5x slower); arms " + ", ".join(R.P1_ARMS),
            "conditions": "ev_fast_movers, ev_pursuer, ev_crowd at the chosen severities + ev_none (no shift), same units for every condition and arm",
            "episodes": "30 per unit; plastic state carried across the 30 episodes (as P3/S4b/S5/E2b); env seeds 5,300,000-5,303,929, identical for all arms -> paired",
            "fresh_disjoint_from": "scanned every CSV under archive/ and data/ (16,650 files; columns seed/env_seed): no unit seed in 52000-54999 and no env seed in 5,200,000-5,499,999 is used anywhere. Known ranges: P1/D-A 7000-7119, P3/S4/P4 8000-8039, S4b/L9b 9200-9359, E2b 9700-9719, E56 9500-9639, S5 4100-4319, BL screening 47000-47101, E1 31000+, R4/P3 screening 50000-50019 / 60000-60029 (env 5.0M/6.0M), T2 30000-30149, L-C 14000-16999, L-C2 86000-88999, P4 9.4M-9.98M, E7 9.9M+/20M+/21M+.",
            "order": "v2 family first (seed-major over the 4 conditions), then the p1 family",
        },
        "sample_size": {
            "basis": "unit-level SD of paired success differences on random maps with movers 6.6-8.4 pts (BL none noise-Frozen, P4 cmd_latency TA-Frozen); E2b body shifts 9.8-12.7.",
            "v2_120_units": "SE 0.6-1.2 pts -> MDE80 (two-sided, Holm worst case alpha 0.05/18) 2.4-4.4 pts; TOST +-5 power >= 0.9 at true delta 0 up to SD 11",
            "p1_60_units": "SD ~9.5 (P1 dropout) -> SE 1.2 -> MDE80 4.7 pts; TOST +-5 power ~0.6 at true delta 0",
        },
        "hypotheses": {
            "H1p_E4": ("R4 H1' (third clause): no plasticity mechanism fixes a purely world-level change. Tested per "
                       "(plastic arm, shift). Plastic arms: ThreshAdapt, D30-gated, D34-integral (SNN v2) and e-prop "
                       "(old nets). Prediction: no plastic arm 'adapts' on any world shift."),
            "HB1": "problem B scales with the world: Frozen SNN v2's moving-collision rate (% of episodes) is higher under each world shift than without shift (paired over units)",
            "HB2": "problem B is controller-insensitive: no arm changes the moving-collision rate by more than 5 pts vs its Frozen net (TOST +-5) in any condition",
        },
        "statistics": {
            "unit_statistic": "per-unit rate over 30 episodes (complete units only)",
            "paired_delta": "mean over units of arm - Frozen (v2 arms vs Frozen SNNv2; e-prop SNN vs Frozen SNN) in pts; bootstrap 95 % CI (10k resamples over units, seed 0); paired t; Wilcoxon reported",
            "primary_family": ("Delta success for 6 arm contrasts (TA, gated, integral, escape, DR vs Frozen SNNv2; e-prop vs "
                               "Frozen SNN) x 3 world shifts = 18 two-sided paired t tests, Holm. Cell label: 'helps' iff "
                               "delta > 0 and Holm p < 0.05; 'hurts' iff delta < 0 and Holm p < 0.05; else 'equivalent' iff "
                               "TOST +-5 (two one-sided paired t, p = max) Holm-adjusted over the same 18 < 0.05; else "
                               "'inconclusive'."),
            "R4_adapts": "a v2 plastic arm adapts on a shift iff 'helps' AND its point estimate vs DR-frozen >= 0 (R4 sec. 5); e-prop (old nets, no DR control) adapts iff 'helps'",
            "H1p_verdict": "SUPPORTED iff no plastic arm adapts on any of the 3 shifts; STRONGLY SUPPORTED iff in addition every plastic cell is 'equivalent' or 'hurts'; FALSIFIED iff >= 1 plastic arm adapts on >= 1 shift. Escape (not plasticity) and DR (training control) are reported but do not enter the H1' verdict.",
            "HB1_test": "Frozen SNNv2: moving-collision % (shift) - (none), paired over the 120 units, two-sided paired t, Holm over 3 shifts; supported iff all 3 are > 0 with Holm p < 0.05. Rate per 100 s of post-onset exposure reported alongside (same test, secondary)",
            "HB2_test": "Delta moving-collision % (arm - its Frozen) for the 6 arm contrasts x 4 conditions (3 shifts + none) = 24, TOST +-5 Holm over 24 and two-sided paired t Holm over 24. Supported iff every cell is TOST-equivalent; any cell with a significant reduction is reported as 'arm moves the floor'.",
            "secondary": [
                "5-way exclusive outcome split per arm and condition (success > static collision > moving collision > fall > timeout), unit-mean delta vs Frozen with bootstrap CI",
                "deadlock relabel (BL S3): a timeout with >= 5 s within 0.10 m of one point (t_still5 >= 0) = 'deadlock timeout', else 'wandering timeout'",
                "shift-specific effect: (arm - Frozen | shift) - (arm - Frozen | none), paired over units, unadjusted",
                "problem B anatomy: share of failures that are moving collisions; collision source (base mover / injected mover / pursuer); side hits (|bearing| 45-135 deg); 'mover ran into robot' (mover closing speed > 0 and robot speed toward the obstacle <= 0.05 m/s); moving collisions per 100 s exposure",
                "dose: Frozen screening success and moving-collision rate per candidate severity (descriptive)",
                "per-net signs; learning curves (first 5 vs last 5 episodes, descriptive); weight-log summaries; escape n_escape / max standstill",
            ],
            "exploratory_label": "anything chosen after seeing evaluation results is labelled exploratory",
        },
        "pre_stated_expectations": ("Audit: moving collisions are ~90 % of no-shift failures and no arm moves them; the "
                                    "navigator has no obstacle-velocity input. Expect every plastic arm ~ Frozen on all 3 "
                                    "world shifts (H1' supported), ThreshAdapt possibly slightly harmful (it chases clean "
                                    "statistics), escape inert (few standstills under movers), DR ~ Frozen, the moving-"
                                    "collision rate rising with speed / density / pursuit for every arm."),
        "gifs": {
            "arms": [R.F, R.TA, R.G, R.INT, R.ESC, R.DR],
            "rule_A": "per world shift: scan units in order seed 53000..53039, net 0..2, episode 0..29; take the first episode in which >= 1 of the 6 arms reaches the goal and >= 1 fails",
            "rule_B": "per world shift: same scan; the first episode in which all 6 arms fail and Frozen fails by a moving collision (pursuer: with the pursuer)",
            "render": "top-down arena with trails per arm (6 panels, same seed) + PNG strip of key frames; replay from episode 0 of the unit with plastic state carried; every replay must reproduce its logged row (reached/collision/kind/fell/steps) or it is reported as a mismatch",
        },
        "resources": "<= 4 worker processes, OMP_NUM_THREADS=1, total RSS <= 6 GB, wait if available RAM < 8 GB; gc.collect() after every episode",
    }
    txt = json.dumps(pr, indent=1)
    R.PREREG.write_text(txt)
    h = hashlib.sha256(txt.encode()).hexdigest()
    R.PREREG_SHA.write_text(f"{h}  preregistration.json\n")
    print(h, pr["written"])


if __name__ == "__main__":
    main()
