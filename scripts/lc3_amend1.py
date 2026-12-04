"""Write + hash L-C3 pre-registration amendment 1 (after screening / choice.json, BEFORE any evaluation episode).
Refuses to overwrite. Adds two EXPLORATORY evaluation arms; the confirmatory design (preregistration.json, choice.json)
is unchanged."""
from __future__ import annotations

import datetime
import hashlib
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = os.path.join(ROOT, "archive", "LC3_speed_tracking")
OUT = os.path.join(D, "preregistration_amendment1.json")


def sha(p):
    return hashlib.sha256(open(os.path.join(ROOT, p), "rb").read()).hexdigest()


AMEND = {
    "title": "L-C3 amendment 1: exploratory teacher-speed arms",
    "written_utc": None,
    "status": "written after screening (choice.json) and before any evaluation episode (env seeds 93000-95999)",
    "why": "The pre-registered screening rule chose S3_dagger_sw: it is the only candidate that passed the fall guard "
           "(screening fall % <= e_lc2 + 1.0). But S3 is barely faster than the L-C2 walker (screening speed 0.420 vs "
           "0.418; teacher 0.464), so the confirmatory n_lc3 arm cannot test the speed hypothesis. The three candidates "
           "that reached teacher-level speed (S1_gain 0.462, S2a_ppo_w2 0.464, S2b_ppo_w1 0.457 m/s) all failed the fall "
           "guard (3.2 / 2.5 / 2.5 % vs 1.2 %; 600 episodes each). The confirmatory analysis stays exactly as "
           "registered (n_lc3 = S3). To still answer 'does teacher-level forward speed help?', two teacher-speed "
           "candidates are added as EXPLORATORY arms on the same evaluation seeds.",
    "exploratory_arms": {
        "x_s2a": {"ckpt": "assets/lc3/s2a_ppo_w2/lc3_ppo_w2_s{k}.pt",
                  "rule": "PPO mechanism: the teacher-level-speed candidate closest to the teacher's screening speed"},
        "x_s1": {"ckpt": "assets/lc3/s1_gain/lc3_gain_s{k}.pt",
                 "rule": "gain mechanism (no training): the only gain candidate, teacher-level speed"}},
    "not_added": "S2b_ppo_w1 (same mechanism as S2a, further from the teacher's speed, lowest screening success).",
    "execution": "scripts/lc3_run.py --spec x_s2a=c_snn,<ckpt>,1.0 --spec x_s1=c_snn,<ckpt>,1.0, same seeds/layout as the "
                 "confirmatory run (trajectories for i < 5), separate file results/episodes_exploratory.jsonl (the "
                 "locked analysis asserts exactly 5 arms); analysis scripts/lc3_explore.py (new, reuses lc3_analysis "
                 "functions unchanged).",
    "exploratory_contrasts": {
        "family_X (Holm over these rows, labelled exploratory)": [
            "(x_s2a) - (c_snn) success", "(x_s2a) - (b_teacher) success, TOST +-5", "(x_s2a) - (e_lc2) success",
            "(x_s1) - (c_snn) success", "(x_s1) - (b_teacher) success, TOST +-5", "(x_s1) - (e_lc2) success"],
        "descriptive": ["speed, moving-collision hazard per 100 s, moving / static collision %, fall %, 5-way split, "
                        "uJ/m, time to goal, concordance vs e_lc2 and b_teacher; isolated walking on heldout_b"]},
    "prediction": "From screening (exploratory, 600 episodes): teacher speed buys fewer moving-obstacle collisions but "
                  "more falls and static collisions, so little or no net success gain over e_lc2.",
    "choice_sha256": None,
    "preregistration_sha256": None,
    "code_sha256": None,
}


def main():
    if os.path.exists(OUT):
        raise SystemExit(f"refusing to overwrite {OUT}")
    a = dict(AMEND)
    a["written_utc"] = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    a["choice_sha256"] = sha("archive/LC3_speed_tracking/choice.json")
    a["preregistration_sha256"] = sha("archive/LC3_speed_tracking/preregistration.json")
    a["code_sha256"] = {f: sha(f) for f in ["scripts/lc3_amend1.py", "scripts/lc3_explore.py", "scripts/lc3_run.py",
                                            "scripts/lc3_core.py", "scripts/lc3_analysis.py",
                                            "assets/lc3/s2a_ppo_w2/lc3_ppo_w2_s0.pt", "assets/lc3/s2a_ppo_w2/lc3_ppo_w2_s1.pt",
                                            "assets/lc3/s2a_ppo_w2/lc3_ppo_w2_s2.pt", "assets/lc3/s1_gain/lc3_gain_s0.pt",
                                            "assets/lc3/s1_gain/lc3_gain_s1.pt", "assets/lc3/s1_gain/lc3_gain_s2.pt",
                                            "assets/lc3/s3_dagger_sw/lc3_dsw_s0.pt", "assets/lc3/s3_dagger_sw/lc3_dsw_s1.pt",
                                            "assets/lc3/s3_dagger_sw/lc3_dsw_s2.pt"]}
    json.dump(a, open(OUT, "w"), indent=1)
    h = hashlib.sha256(open(OUT, "rb").read()).hexdigest()
    open(os.path.join(D, "preregistration_amendment1.sha256"), "w").write(f"{h}  preregistration_amendment1.json\n")
    print(h)


if __name__ == "__main__":
    main()
