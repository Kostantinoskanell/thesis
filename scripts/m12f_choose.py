"""M12f mechanical selection (pre-registered in archive/M12f_imitation_fidelity/preregistration.json "selection").

Metric per cell c = (input, recipe, stage) and training seed s, from analysis/offline/*.json:
  M_sel(c) = mean_s agreement on the SELECTION half (even episodes), subset ttc_mover < 2 s
  O_sel(c) = mean_s agreement on the selection half, all states
  constraint: O_sel(c) >= O_sel(Frozen) - 0.01
Ties (|dM| < 1e-9) -> the simpler cell, in the order: stage A before B, short before long, W1 before W4, soft before
sharp, sd before trace.
  stageA : r* = the recipe of the best admissible stage-A cell (over both inputs) -> stage B runs r* for BOTH inputs
           -> choiceA.json (+ sha256)
  final  : chosen = the best admissible cell among the 16 stage-A cells and the 2 stage-B cells;
           control = the same recipe and stage with the other input.
           OFFLINE MARGIN on the CONFIRMATION half (odd episodes), per seed s:
             d2_s = agree_conf_ttc2(chosen, s) - agree_conf_ttc2(Frozen net s);  dA_s = same on all states
           PASS iff mean_s d2_s >= 0.05 AND d2_s > 0 for all 3 seeds AND mean_s dA_s >= -0.01
           -> step 2 (closed loop) runs iff PASS. Also reported: the trace factor = trace - sd on conf|ttc2 over the
           8 stage-A recipes x 3 seeds (24 pairs; mean, seed-cluster bootstrap CI) and at the chosen recipe/stage.
           -> choice.json (+ sha256)
"""
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "archive/M12f_imitation_fidelity"
OFF = OUT / "analysis/offline"
RECIPES = [f"S{s}_W{w}_L{l}" for s in ("short", "long") for w in (1, 4) for l in ("soft", "sharp")]
INPUTS = ("sd", "trace")


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def get(name):
    return json.loads((OFF / f"{name}.json").read_text())["metrics"]


def frozen(s):
    return get(f"snn_v2_seed{s}")


def cell(inp, rec, stage, s):
    return get(f"{inp}_{rec}{'_B' if stage == 'B' else ''}_seed{s}__{stage}")


def score(fn, key):
    v = [fn(s)[key]["agree"] for s in (0, 1, 2)]
    return float(np.mean(v)), v


def rank_key(c):
    inp, rec, stage = c
    p = rec.split("_")
    return (stage != "A", p[0] != "Sshort", p[1] != "W1", p[2] != "Lsoft", inp != "sd")


def pick(cells):
    o_fz = score(frozen, "sel|all")[0]
    rows = []
    for c in cells:
        m, _ = score(lambda s: cell(*c, s), "sel|ttc2")
        o, _ = score(lambda s: cell(*c, s), "sel|all")
        rows.append({"cell": list(c), "M_sel": m, "O_sel": o, "admissible": o >= o_fz - 0.01})
    adm = [r for r in rows if r["admissible"]]
    if not adm:
        return None, rows, o_fz
    best = max(r["M_sel"] for r in adm)
    tied = [r for r in adm if abs(r["M_sel"] - best) < 1e-9]
    tied.sort(key=lambda r: rank_key(tuple(r["cell"])))
    return tied[0], rows, o_fz


def write(name, obj):
    p = OUT / name
    if p.exists():
        raise SystemExit(f"{name} exists; the rule is applied once")
    obj["prereg_sha256"] = sha(OUT / "preregistration.json")
    assert obj["prereg_sha256"] == (OUT / "preregistration.sha256").read_text().split()[0], "prereg changed"
    obj["written"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    p.write_text(json.dumps(obj, indent=1))
    p.with_suffix(".sha256").write_text(sha(p) + f"  {name}\n")
    print(json.dumps(obj, indent=1))


def main():
    mode = sys.argv[1]
    fz_sel = {k: score(frozen, k) for k in ("sel|all", "sel|ttc2")}
    if mode == "stageA":
        cells = [(i, r, "A") for i in INPUTS for r in RECIPES]
        best, rows, o_fz = pick(cells)
        write("choiceA.json", {"rule": "stage A: best admissible cell over both inputs -> its recipe r* for stage B",
                               "frozen_sel": fz_sel, "table": rows, "best_cell": best,
                               "r_star": best["cell"][1] if best else None})
        return
    assert mode == "final"
    ca = json.loads((OUT / "choiceA.json").read_text())
    assert sha(OUT / "choiceA.json") == (OUT / "choiceA.sha256").read_text().split()[0]
    r_star = ca["r_star"]
    cells = [(i, r, "A") for i in INPUTS for r in RECIPES] + ([(i, r_star, "B") for i in INPUTS] if r_star else [])
    # (post-prereg fix of an unhandled branch: with no admissible stage-A cell there is no r*, hence no stage B;
    #  the rule itself is unchanged -- see README deviations)
    best, rows, o_fz = pick(cells)
    res = {"rule": __doc__.split("final  :")[1].split("-> choice.json")[0].strip(), "frozen_sel": fz_sel,
           "table": rows, "chosen": best}
    if best is None:
        res.update(pass_margin=False, step2=False, reason="no admissible cell")
    else:
        c = tuple(best["cell"])
        ctrl = ("trace" if c[0] == "sd" else "sd", c[1], c[2])
        d2 = [cell(*c, s)["conf|ttc2"]["agree"] - frozen(s)["conf|ttc2"]["agree"] for s in (0, 1, 2)]
        dA = [cell(*c, s)["conf|all"]["agree"] - frozen(s)["conf|all"]["agree"] for s in (0, 1, 2)]
        ok = bool(np.mean(d2) >= 0.05 and min(d2) > 0 and np.mean(dA) >= -0.01)
        res.update(control=list(ctrl), conf_d_ttc2=d2, conf_d_all=dA, conf_d_ttc2_mean=float(np.mean(d2)),
                   conf_d_all_mean=float(np.mean(dA)), pass_margin=ok, step2=ok)
    # trace factor (stage A, 8 recipes x 3 seeds), confirmation half, ttc2 and all
    for key in ("conf|ttc2", "conf|all"):
        pairs = np.array([[cell("trace", r, "A", s)[key]["agree"] - cell("sd", r, "A", s)[key]["agree"]
                           for s in (0, 1, 2)] for r in RECIPES])           # (8, 3)
        rng = np.random.default_rng(0)
        boots = [pairs[:, rng.integers(0, 3, 3)].mean() for _ in range(10000)]
        res[f"trace_factor_{key}"] = {"mean": float(pairs.mean()), "ci_seed_cluster": [float(np.percentile(boots, 2.5)),
                                      float(np.percentile(boots, 97.5))], "n_pos": int((pairs > 0).sum()),
                                      "n_pairs": int(pairs.size), "per_recipe": dict(zip(RECIPES, pairs.mean(1).tolist()))}
    write("choice.json", res)


if __name__ == "__main__":
    main()
