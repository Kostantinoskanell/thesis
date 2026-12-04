"""M12g step 0: is the M12p DAgger labelling inconsistent? From data/m12g/relabel_round<rid>.npz.
  orig_vs_cons0   P(M12p label != consistent re-plan with the SAME random candidates)  -> pure state inconsistency
  cons0_vs_cons1  P(two consistent re-plans with different random candidates differ)  -> candidate (sampling) noise
  orig_vs_avg     P(M12p label != argmin of the mean q of 3 consistent re-plans)
per subset: all | critical (T1 cost spread > 23: some first action collides) | near-tie (2nd - best q < 0.05).
Writes archive/M12g_label_consistency/analysis/step0.json (default rounds 1211, 1241)."""
import json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
rids = [int(r) for r in (sys.argv[1] if len(sys.argv) > 1 else "1211,1241").split(",")]
out = {"rounds": rids}
A = {k: [] for k in ("a_orig", "q_orig", "a_cons", "q_cons")}
for rid in rids:
    z = np.load(ROOT / f"data/m12g/relabel_round{rid}.npz")
    out[f"replay_{rid}"] = {"episodes": int(len(z["ok_obs"])), "obs_identical": int(z["ok_obs"].sum()),
                            "label_identical": int(z["ok_label"].sum())}
    for k in A:
        A[k].append(z[k])
A = {k: np.concatenate(v) for k, v in A.items()}
q = A["q_orig"].astype(np.float64)
qs = np.sort(q, 1)
avg = A["q_cons"].mean(1).argmin(1)
S = {"all": np.ones(len(q), bool), "critical": (q.max(1) - q.min(1)) > 23, "near_tie": (qs[:, 1] - qs[:, 0]) < 0.05}
S["critical_not_tie"] = S["critical"] & ~S["near_tie"]
for s, m in S.items():
    out[s] = {"n": int(m.sum()),
              "orig_vs_cons0": float((A["a_orig"][m] != A["a_cons"][m, 0]).mean()),
              "cons0_vs_cons1": float((A["a_cons"][m, 0] != A["a_cons"][m, 1]).mean()),
              "cons1_vs_cons2": float((A["a_cons"][m, 1] != A["a_cons"][m, 2]).mean()),
              "orig_vs_avg": float((A["a_orig"][m] != avg[m]).mean()),
              "cons0_vs_avg": float((A["a_cons"][m, 0] != avg[m]).mean())}
out["criterion_met"] = bool(out["all"]["orig_vs_cons0"] >= 0.05)
(ROOT / "archive/M12g_label_consistency/analysis").mkdir(parents=True, exist_ok=True)
(ROOT / "archive/M12g_label_consistency/analysis/step0.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
