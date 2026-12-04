"""M12g mechanical selection + offline target (pre-registered, preregistration.json "selection").
Cells c = (input in {sd, trace}) x (data/labels in {D1, D2-L0, D2-La, D2-Lb}); 3 training seeds each; metrics from
analysis/offline/<input>_<cell>_seed<s>.json, PRIMARY metric only (M12f's stored labels).
  M_sel(c) = mean_s agreement, selection half, ttc < 2 s;  admissible iff mean_s selection-half overall agreement
  >= Frozen's - 0.01. chosen = argmax M_sel over admissible cells (ties -> D1 before D2, L0 < La < Lb, sd before trace).
  control = the same cell with the other input.
  TARGET (confirmation half, per seed s, Delta vs Frozen net s): mean_s Delta_ttc2 >= +0.10 AND Delta_ttc2 > 0 on all
  3 seeds AND mean_s Delta_all >= -0.01  ->  closed loop on E4 units iff met.
  Also reported (pre-registered, descriptive): label effects La - L0 and Lb - L0 and data effect D2-L0 - D1 on
  conf|ttc2 per input (seed means, per-seed values), trace - sd per cell.
Writes choice.json + choice.sha256 once.
"""
import hashlib
import json
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "archive/M12g_label_consistency"
OFF = OUT / "analysis/offline"
CELLS = ["D1", "D2-L0", "D2-La", "D2-Lb"]
INPUTS = ("sd", "trace")


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def m(name, key):
    return json.loads((OFF / f"{name}.json").read_text())["metrics"][key]["agree"]


def seeds(fn, key):
    return [m(fn(s), key) for s in (0, 1, 2)]


def main():
    if (OUT / "choice.json").exists():
        raise SystemExit("choice.json exists")
    pr = sha(OUT / "preregistration.json")
    assert pr == (OUT / "preregistration.sha256").read_text().split()[0]
    fz = lambda s: f"snn_v2_seed{s}"
    fz_sel_all = np.mean(seeds(fz, "sel|all"))
    rows = []
    for i in INPUTS:
        for c in CELLS:
            f = lambda s, i=i, c=c: f"{i}_{c}_seed{s}"
            rows.append({"cell": [i, c], "M_sel": float(np.mean(seeds(f, "sel|ttc2"))),
                         "O_sel": float(np.mean(seeds(f, "sel|all"))),
                         "admissible": bool(np.mean(seeds(f, "sel|all")) >= fz_sel_all - 0.01),
                         "conf_d_ttc2": [a - b for a, b in zip(seeds(f, "conf|ttc2"), seeds(fz, "conf|ttc2"))],
                         "conf_d_all": [a - b for a, b in zip(seeds(f, "conf|all"), seeds(fz, "conf|all"))]})
    adm = [r for r in rows if r["admissible"]]
    res = {"written": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "prereg_sha256": pr, "frozen_sel_all": float(fz_sel_all),
           "frozen_sel_ttc2": float(np.mean(seeds(fz, "sel|ttc2"))), "table": rows}
    if adm:
        best = max(r["M_sel"] for r in adm)
        tied = sorted([r for r in adm if abs(r["M_sel"] - best) < 1e-9],
                      key=lambda r: (CELLS.index(r["cell"][1]), INPUTS.index(r["cell"][0])))
        ch = tied[0]
        d2, dA = ch["conf_d_ttc2"], ch["conf_d_all"]
        met = bool(np.mean(d2) >= 0.10 and min(d2) > 0 and np.mean(dA) >= -0.01)
        res.update(chosen=ch["cell"], control=["trace" if ch["cell"][0] == "sd" else "sd", ch["cell"][1]],
                   conf_d_ttc2_mean=float(np.mean(d2)), conf_d_all_mean=float(np.mean(dA)), target_met=met,
                   closed_loop=met)
    else:
        res.update(chosen=None, target_met=False, closed_loop=False, reason="no admissible cell")
    eff = {}
    for i in INPUTS:
        g = {c: seeds(lambda s, c=c: f"{i}_{c}_seed{s}", "conf|ttc2") for c in CELLS}
        for a, b in (("D2-La", "D2-L0"), ("D2-Lb", "D2-L0"), ("D2-L0", "D1"), ("D2-La", "D1"), ("D2-Lb", "D1")):
            d = [x - y for x, y in zip(g[a], g[b])]
            eff[f"{i}: {a} - {b}"] = {"mean": float(np.mean(d)), "per_seed": d}
    for c in CELLS:
        d = [x - y for x, y in zip(seeds(lambda s: f"trace_{c}_seed{s}", "conf|ttc2"),
                                   seeds(lambda s: f"sd_{c}_seed{s}", "conf|ttc2"))]
        eff[f"trace - sd: {c}"] = {"mean": float(np.mean(d)), "per_seed": d}
    res["effects_conf_ttc2"] = eff
    p = OUT / "choice.json"
    p.write_text(json.dumps(res, indent=1))
    (OUT / "choice.sha256").write_text(sha(p) + "  choice.json\n")
    print(json.dumps({k: v for k, v in res.items() if k != "table"}, indent=1))
    for r in rows:
        print(r["cell"], round(r["M_sel"], 4), round(r["O_sel"], 4), r["admissible"],
              "conf d_ttc2", [round(x, 3) for x in r["conf_d_ttc2"]], "d_all", [round(x, 3) for x in r["conf_d_all"]])


if __name__ == "__main__":
    main()
