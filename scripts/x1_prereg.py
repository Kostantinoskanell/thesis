"""X1: write archive/X1_d34_rebaseline/preregistration.json (+ .sha256) BEFORE any evaluation episode.

MDE priors use the paired unit SDs of D42's own D34-Integral - Frozen contrast (archive/RTMA_v2_heavy/
eval_v2_primary.csv, PC 1); no X1 evaluation data exist when this runs (the script refuses otherwise).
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

import pandas as pd  # noqa: E402
from statsmodels.stats.power import TTestPower  # noqa: E402

from x1_runner import BLOCKS, COND14, OUT, PREREG, PREREG_SHA, arm_table  # noqa: E402

D42 = ROOT / "archive/RTMA_v2_heavy/eval_v2_primary.csv"


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    if (OUT / "runs").exists() and any((OUT / "runs").rglob("episodes_*.csv")):
        raise SystemExit("evaluation data already exist -- refusing to (re)write the pre-registration")
    if PREREG.exists():
        raise SystemExit("preregistration.json exists -- not overwriting")
    d = pd.read_csv(D42)
    u = d.groupby(["cond", "arm", "net", "seed"]).reached.mean().unstack("arm")
    sd = {c: float((g["D34-Integral"] - g["Frozen"]).std(ddof=1)) for c, g in u.groupby(level=0)}
    d42_delta = {c: round(float((g["D34-Integral"] - g["Frozen"]).mean()) * 100, 2) for c, g in u.groupby(level=0)}
    k60 = float(TTestPower().solve_power(nobs=60, alpha=0.05 / 14, power=0.8))
    k240 = float(TTestPower().solve_power(nobs=240, alpha=0.05 / 6, power=0.8))
    mde60 = {c: round(k60 * sd[c] * 100, 1) for c in COND14}
    mde240 = {c: round(k240 * sd[c] * 100, 1) for c in ("cmd_latency", "none")}

    at = arm_table()
    files = ["scripts/x1_runner.py", "scripts/x1_prereg.py", "scripts/rtma_v2_eval.py", "scripts/rtma_eval.py",
             "scripts/p2_shifts.py", "src/nmc/envs/go2_nav_env.py", "src/nmc/controllers/snn_v2.py",
             "src/nmc/controllers/thresh_integral.py", "src/nmc/controllers/rtma.py",
             "archive/S5_integral_threshold/integral_choice.json", "archive/S4_homeostatic_gate/gate_choice.json",
             "archive/RTMA_v2_heavy/eval_v2_primary.csv", "archive/RTMA_v2_heavy/preregistration.json"]
    files += [f"assets/snn_v2/snn_v2_seed{n}.pt" for n in range(3)]
    files += [f"archive/S5_integral_threshold/loadings/snn_v2_seed{n}_loading.npz" for n in range(3)]

    pr = {
        "id": "X1_d34_rebaseline",
        "date": time.strftime("%Y-%m-%d %H:%M"),
        "machine": "PC 2 (Linux, MuJoCo 3.17.0, <= 4 workers, OMP_NUM_THREADS=1)",
        "status": "pre-registered before any X1 evaluation episode (the only episodes run so far are the "
                  "bitcheck re-runs of archived S5 seeds 4200/4211/4203, bitcheck/bitcheck_result.txt)",
        "why": ("Audit: D42 (archive/RTMA_v2_heavy) compares its adapters against a 'D34-Integral' arm built in "
                "scripts/rtma_v2_eval.py:244 with gate_beta=0.05, gate_lo=0.25, gate_hi=0.50, i_max=2^-3, which "
                "is NOT the locked D34 (S5 integral_choice.json: gate_beta=2^-6, gate_lo=0.2, gate_hi=0.4, "
                "i_max=2^-4; the imax3 clamp was rejected by S5's own screening). D42 claims ReS-RMA-v2 beats "
                "D34 by up to +30.8 pts and that 'D34 crashes on cmd_latency' (-10.8 vs Frozen). The v1 script "
                "scripts/rtma_eval.py:162 builds 'D30 gated' with the same non-locked gate (beta 0.05, lo 0.25, "
                "hi 0.50) instead of S4' gate_choice.json (beta 2^-6, lo 0.2, hi 0.4)."),
        "questions": {
            "Q1_primary": "D34-locked - Frozen per condition on the D42 14-condition suite (Holm over 14), "
                          "especially cmd_latency and none.",
            "Q2_primary": "D34-locked - D34-RTMAvar per condition (Holm over 14): does the parameter change "
                          "explain D42's D34 'crash'?",
            "Q3_secondary": "Platform reproducibility: D34-RTMAvar - Frozen on PC 2 vs the same contrast in "
                            "D42's eval_v2_primary.csv (PC 1, MuJoCo 3.10.0), unit-matched.",
            "Q4_indirect": "Indirect, cross-platform: ReS-RMA-v2 (PC 1, Delta vs PC-1 Frozen) - D34-locked (PC 2, "
                           "Delta vs PC-2 Frozen), unit-matched; descriptive only, never a confirmatory claim.",
        },
        "arms": {a: {"controller": at[a][0], "kwargs": at[a][1]} for a in at},
        "arm_notes": {
            "Frozen": "SNN v2, no plasticity (the same object D42 calls Frozen).",
            "D34-locked": "S5 integral_choice.json params verbatim (variant imax4); unpassed params = class "
                          "defaults (alpha 2^-3, lam 2^-8, dmax 2^-2, z_clip default), as in S5's runner.",
            "D34-RTMAvar": "verbatim kwargs of scripts/rtma_v2_eval.py:244 (D42 'D34-Integral'); unpassed = class "
                           "defaults (gate_gain 1, gate_rev 2^-5, k_sign 'true', alpha/lam/dmax defaults). "
                           "Differs from locked in gate_beta (0.05 vs 0.015625), gate_lo (0.25 vs 0.2), gate_hi "
                           "(0.50 vs 0.4), i_max (0.125 vs 0.0625).",
            "D30-locked": "S4' gate_choice.json params verbatim (= S5 'ThreshAdapt gated SNNv2').",
            "D30-RTMAvar": "verbatim kwargs of scripts/rtma_eval.py:162 (v1 RTMA 'd30_gated'); differs from "
                           "locked in gate_beta (0.05 vs 0.015625), gate_lo (0.25 vs 0.2), gate_hi (0.50 vs 0.4).",
        },
        "construction_check": "bitcheck/bitcheck_result.txt: this runner reproduces archived PC-2 S5 rows "
                              "episode-for-episode for Frozen, D30-locked and D34-locked (cmd_latency x2 units, "
                              "none x1 unit, 8 eps each). Effective params of every arm are read back from the "
                              "constructed controller and written to run_<block>.json.",
        "conditions": "the 14 primary conditions of scripts/rtma_v2_eval.py (COND_SPECS / build_env, imported "
                      "unchanged): " + ", ".join(COND14) + "; onset 3.0 s; 60 s episodes.",
        "blocks": BLOCKS,
        "block_notes": {
            "primary": "D42-matched units: nets 0-2 x seeds 63000..63019 (60 units) x 4 eps; env seed 100*seed+ep, "
                       "controller seed = unit seed, controller state carried across the 4 episodes "
                       "(exactly D42's _run_unit).",
            "focus_ext": "power extension for the two focus conditions only (cmd_latency, none) and the three D34 "
                         "arms: 180 fresh units (seeds 63300..63359, never used before), same unit structure. "
                         "Reason: at D42's design (60 units x 4 eps, paired SD ~18-26 pts) the Holm-14 MDE is "
                         "~9-13 pts, too coarse to separate S5's -3 pt latency cost from D42's -10.8 'crash'.",
        },
        "units_and_unit_of_analysis": "unit = (net, seed); unit success = mean over its 4 episodes; all "
                                      "contrasts paired on units.",
        "hypotheses": {
            "H1_none": "D34-locked ~ Frozen on none (S5 PC-2: +0.6 [-1.2, +2.3]); expected TOST +-5 pass in the "
                       "focus analysis (240 units); at 60 units TOST may be underpowered.",
            "H2_cmd_latency": "D34-locked - Frozen on cmd_latency is a small cost (S5 PC-2: -3.1 [-4.7, -1.6]), "
                              "not a -10.8 'crash'. Test: non-inferiority at margin -5 (one-sided t, alpha 0.05) "
                              "in the focus analysis; also report whether the CI excludes -10.8.",
            "H3_param_effect": "D34-locked - D34-RTMAvar > 0 on cmd_latency (if D42's -10.8 reproduces on PC 2); "
                               "two-sided, no directional prior on the other 13 conditions.",
            "H4_platform": "D34-RTMAvar - Frozen on PC 2 reproduces D42's PC-1 values within noise (no prior "
                           "direction).",
        },
        "statistics": {
            "primary_test": "paired t-test on unit means (two-sided), Holm-Bonferroni over the 14 conditions "
                            "within each contrast family",
            "families_primary": {"F1": "D34-locked - Frozen (14)", "F2": "D34-locked - D34-RTMAvar (14)"},
            "families_secondary": {"F3": "D34-RTMAvar - Frozen (14)", "F4": "D30-locked - Frozen (14)",
                                   "F5": "D30-RTMAvar - Frozen (14)", "F6": "D30-locked - D30-RTMAvar (14)",
                                   "F7": "D34-locked - D30-locked (14; integral term on top of the locked gate)"},
            "focus_family": "cmd_latency and none, primary 60 + focus_ext 180 = 240 units: D34-locked - Frozen, "
                            "D34-locked - D34-RTMAvar, D34-RTMAvar - Frozen -> 6 tests, Holm over 6; plus the "
                            "H2 non-inferiority test (margin 5) and TOST +-5 for none.",
            "also_reported": "Wilcoxon signed-rank, sign-flip permutation p (20000 flips, as D42), 95 % "
                             "bootstrap CI (10000 resamples of units), outcome split (success / timeout / static "
                             "collision / moving collision / fall).",
            "tost": "+-5 pts, two one-sided t-tests on unit differences, alpha 0.05",
            "verdict_rule": "beats: Delta>0 & p_holm<0.05; worse: Delta<0 & p_holm<0.05; equivalent: TOST p<0.05; "
                            "else inconclusive",
            "platform_Q3": "per condition dd_u = [D34-RTMAvar - Frozen]_PC2,u - [D34-Integral - Frozen]_PC1,u "
                           "(unit-matched), mean + 95 % bootstrap CI; pooled over the 14 conditions with a unit "
                           "cluster bootstrap; 'reproduced' = pooled TOST +-5 passes AND for each condition where "
                           "D42 reported a Holm-significant D34 effect the PC-2 Delta has the same sign and its 95 % "
                           "CI contains the PC-1 point value. Frozen PC2 vs PC1 episode-level agreement reported "
                           "descriptively.",
            "indirect_Q4": "per condition [ReS-RMA-v2 - Frozen]_PC1,u - [D34-locked - Frozen]_PC2,u, unit-matched, "
                           "mean + 95 % bootstrap CI; shown next to D42's direct ReS-RMA-v2 - D34-Integral (PC 1) "
                           "and the indirect version with D34-RTMAvar (PC 2) so the platform and parameter parts "
                           "can be separated. Labelled INDIRECT + CROSS-PLATFORM; no Holm verdicts.",
            "exploratory": "mechanism columns (gate closure fraction, integral saturation, integral drive) by arm; "
                           "anything chosen after seeing results is labelled exploratory.",
        },
        "mde": {
            "source": "paired unit SD of D42 D34-Integral - Frozen per condition (PC 1)",
            "paired_sd_pts": {c: round(sd[c] * 100, 1) for c in COND14},
            "primary_60_units_alpha_0.05/14_power_0.8_pts": mde60,
            "focus_240_units_alpha_0.05/6_power_0.8_pts": mde240,
            "note": "TOST +-5 at 60 units needs |Delta| small and SD <~ 15 to pass; inconclusive is the "
                    "expected verdict for many primary-block cells. This is a property of the D42 design.",
        },
        "d42_reference_values_pts": {"D34-Integral_minus_Frozen": d42_delta},
        "gifs": {
            "conditions": ["cmd_latency", "none"],
            "panels": ["Frozen", "D34-locked", "D34-RTMAvar"],
            "rule_divergent": "primary block: first (seed, net, ep) in sorted order where reached(D34-locked) != "
                              "reached(D34-RTMAvar); if none, first where the three arms do not all agree.",
            "rule_all_fail": "primary block: first (seed, net, ep) in sorted order where all three arms fail.",
            "replay_check": "re-drive episodes 0..ep with state carried; (reached, steps) must match the CSV for "
                            "every episode 0..ep of every panel -> gifs/replay_check.json",
            "extras": "6-frame strip PNG per GIF + gate signal s / integral projection traces for the two adaptive "
                      "panels",
        },
        "resources": "<= 4 workers, OMP_NUM_THREADS=1, gc.collect() per episode, wait if MemAvailable < 8 GB, "
                     "RSS budget 5 GB total",
        "hashed_files": {f: sha(ROOT / f) for f in files},
    }
    OUT.mkdir(parents=True, exist_ok=True)
    PREREG.write_text(json.dumps(pr, indent=1))
    h = sha(PREREG)
    PREREG_SHA.write_text(f"{h}  preregistration.json\n")
    print(h)
    print(json.dumps(pr["mde"], indent=1))


if __name__ == "__main__":
    main()
