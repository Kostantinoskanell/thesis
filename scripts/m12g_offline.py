"""M12g offline evaluation on M12f's fixed validation set (sha 24089027...).
PRIMARY metric = M12f's exactly (m12f_offline.metrics: agreement with the stored T1 label a_teacher; halves sel = even /
conf = odd episodes; subsets all / ttc2 / ttc1 / imp2 / per condition). SECONDARY = agreement with consistent labels
(data/m12g/valset_cons.npz): 'cons0' = ConsistentMPCTeacher with the original seed, 'avg' = argmin of the mean q of
3 consistent re-plans (same halves and subsets).
  python scripts/m12g_offline.py eval <ckpt> [...]   -> archive/M12g_label_consistency/analysis/offline/<stem>.json
  python scripts/m12g_offline.py ceiling             -> analysis/ceiling_cons.json (label-vs-label agreement)
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import m12f_offline as O  # noqa: E402

OUT = ROOT / "archive/M12g_label_consistency/analysis/offline"
CONS = ROOT / "data/m12g/valset_cons.npz"


def cons_labels():
    z = np.load(CONS)
    assert z["replay_ok"].all()
    return {"cons0": z["a_cons"][:, 0].astype(np.int64), "avg": z["q_cons"].mean(1).argmin(1).astype(np.int64)}


def metrics_vs(pred, v, lab):
    out = {}
    ag = pred == lab
    for h in ("sel", "conf", "both"):
        hm = np.ones(len(pred), bool) if h == "both" else v["half"] == h
        for s, m in O.subsets(v).items():
            mm = hm & m
            out[f"{h}|{s}"] = float(ag[mm].mean()) if mm.any() else None
    return out


def evaluate(ckpts):
    v = O.load_val()
    cl = cons_labels() if CONS.exists() else {}
    OUT.mkdir(parents=True, exist_ok=True)
    for c in ckpts:
        p = O.predict(c).astype(np.int64)
        r = {"ckpt": c, "metrics": O.metrics(p, v), "secondary": {k: metrics_vs(p, v, l) for k, l in cl.items()}}
        (OUT / f"{Path(c).stem}.json").write_text(json.dumps(r))
        m = r["metrics"]
        print(f"{c}: all {m['both|all']['agree']:.3f} ttc2 {m['both|ttc2']['agree']:.3f} conf-ttc2 "
              f"{m['conf|ttc2']['agree']:.3f}" + (f" | cons0-ttc2 {r['secondary']['cons0']['both|ttc2']:.3f}" if cl else ""),
              flush=True)


def ceiling():
    v = O.load_val()
    cl = cons_labels()
    z = np.load(CONS)
    a = z["a_cons"].astype(np.int64)
    res = {"stored_vs_cons0": metrics_vs(v["a_teacher"].astype(np.int64), v, cl["cons0"]),
           "stored_vs_avg": metrics_vs(v["a_teacher"].astype(np.int64), v, cl["avg"]),
           "cons0_vs_cons1": metrics_vs(a[:, 0], v, a[:, 1]),
           "retest_vs_stored": metrics_vs(v["a_retest"].astype(np.int64), v, v["a_teacher"].astype(np.int64))}
    for drv in (0, 1):
        m = v["driver"] == drv
        res[f"stored_vs_cons0_driver{drv}"] = float((v["a_teacher"][m] == cl["cons0"][m]).mean())
    OUT.parent.mkdir(parents=True, exist_ok=True)
    (OUT.parent / "ceiling_cons.json").write_text(json.dumps(res, indent=1))
    for k in ("stored_vs_cons0", "stored_vs_avg", "cons0_vs_cons1", "retest_vs_stored"):
        print(k, {s: round(res[k][f"both|{s}"], 3) for s in ("all", "ttc2", "imp2")})
    print({k: round(v_, 3) for k, v_ in res.items() if k.startswith("stored_vs_cons0_driver")})


if __name__ == "__main__":
    ceiling() if sys.argv[1] == "ceiling" else evaluate(sys.argv[2:])
