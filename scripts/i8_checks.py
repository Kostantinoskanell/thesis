"""I8 plumbing check: MPC-oracle (ObservableMPC fed the true movers) must equal MPC-T1 (AV's MoverModelMPC("cv") = T1)
row by row on every logged field except timing. Output: results/oracle_check/identity.json

  python scripts/i8_checks.py
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "archive" / "I8_observable_velocity_mpc" / "results" / "oracle_check"
SKIP = {"controller", "ms_per_dec", "trk_n", "trk_false_per_dec", "trk_ms", "trk_recall_2m", "trk_recall_vis_2m",
        "trk_pos_med", "trk_vel_med", "trk_vel_med_conf", "trk_close_err_med_2m", "range_mismatch_m"}
rows = [json.loads(l) for l in open(D / "episodes.jsonl") if l.strip()]
by = {}
for r in rows:
    by.setdefault((r["cond"], r["seed"], r["ep"]), {})[r["controller"]] = r
n = ok = 0
diffs = []
for k, d in sorted(by.items()):
    if "MPC-oracle" in d and "MPC-T1" in d:
        n += 1
        a, b = d["MPC-oracle"], d["MPC-T1"]
        bad = [f for f in b if f not in SKIP and str(a.get(f)) != str(b.get(f))]
        ok += not bad
        if bad:
            diffs.append({"key": k, "fields": bad})
out = {"n_pairs": n, "identical": ok, "diffs": diffs}
(D / "identity.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1)[:2000])
