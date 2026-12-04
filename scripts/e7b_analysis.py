"""E7b analysis (pre-registered in archive/E7_heldout_family/e7b/preregistration.json). Re-uses bl_analysis (imported)."""
import csv, json, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from bl_analysis import CATS, contrast, holm, unit_rates  # noqa: E402
D = ROOT / "archive" / "E7_heldout_family"
R, RS = "Meta7b SNNv2@DR3", "Meta7b SNNv2@DR3 shufmod"
A, B, CEIL, E7R = "Frozen SNNv2", "Frozen SNNv2@DR3", "Frozen SNNv2@ceil", "Meta SNNv2@DR3"
def load(path, keep):
    d = defaultdict(lambda: defaultdict(list))
    for r in csv.DictReader(open(path)):
        if r["controller"] in keep:
            d[r["controller"]][(int(r["net"]), int(r["seed"]))].append(r)
    return d
data = load(D / "e7b" / "eval" / "episodes_steer_bias.csv", {R, RS})
data.update(load(D / "eval" / "episodes_steer_bias.csv", {A, B, CEIL, E7R}))
rates = {k: unit_rates({u: v for u, v in d.items() if len(v) == 30}) for k, d in data.items()}
units = set.intersection(*[set(v) for v in rates.values()])
res = {"n_units": len(units), "arms": {}, "primary": {}, "exploratory": {}}
rng = np.random.default_rng(0)
for k, r in rates.items():
    row = {}
    for c in CATS:
        x = np.array([r[u][c] for u in sorted(units)]); m = x[rng.integers(0, len(x), (10000, len(x)))].mean(1)
        row[c] = [float(x.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]
    res["arms"][k] = row
prim = [(R, RS), (R, A), (R, B)]
cs = [contrast(rates[a], rates[b], units) for a, b in prim]
for (a, b), c, p, pt in zip(prim, cs, holm([c["success"]["p"] for c in cs]), holm([c["success"]["tost_p"] for c in cs])):
    c["success"]["p_holm"], c["success"]["tost_p_holm"] = p, pt
    res["primary"][f"{a} - {b}"] = c
s0, s1, s2 = [res["primary"][f"{a} - {b}"]["success"] for a, b in prim]
res["reward_dependent_gain"] = bool(s0["diff"] > 0 and s0["p_holm"] < 0.05)
res["R4_adapts"] = bool(s1["diff"] > 0 and s1["p_holm"] < 0.05 and s2["diff"] >= 0)
us = sorted(units)
a_ = np.array([rates[R][u]["success"] - rates[A][u]["success"] for u in us]); c_ = np.array([rates[CEIL][u]["success"] - rates[A][u]["success"] for u in us])
idx = rng.integers(0, len(us), (10000, len(us))); rr = a_[idx].mean(1) / c_[idx].mean(1)
res["pct_ceiling"] = [100 * float(a_.mean() / c_.mean()), 100 * float(np.percentile(rr, 2.5)), 100 * float(np.percentile(rr, 97.5))]
for a, b in ((RS, B), (R, E7R), (E7R, B)):
    res["exploratory"][f"{a} - {b}"] = contrast(rates[a], rates[b], units)
res["per_net"] = {k: [float(np.mean([rates[k][u]["success"] for u in us if u[0] == n])) for n in (0, 1, 2)] for k in rates}
first = {k: float(np.mean([int(sorted(data[k][u], key=lambda q: int(q["ep"]))[0]["reached"]) for u in us])) * 100 for k in data}
res["episode1_success"] = first
(D / "e7b" / "analysis" / "results.json").write_text(json.dumps(res, indent=1))
L = ["# E7b results (scripts/e7b_analysis.py)", "", f"units {len(units)}", "", "| arm | success | timeout | static | moving | fall |", "|---|---|---|---|---|---|"]
for k, r in res["arms"].items():
    L.append(f"| {k} | " + " | ".join(f"{r[c][0]:.1f} [{r[c][1]:.1f}, {r[c][2]:.1f}]" for c in ["success", "timeout", "static", "dynamic", "fall"]) + " |")
L += ["", "| contrast | diff [CI] | p | p Holm | TOST p (Holm for primary) | MDE80 | d static | d moving | d timeout |", "|---|---|---|---|---|---|---|---|---|"]
for grp in ("primary", "exploratory"):
    for k, c in res[grp].items():
        s = c["success"]
        L.append(f"| {k} ({grp}) | {s['diff']:+.1f} [{s['ci'][0]:+.1f}, {s['ci'][1]:+.1f}] | {s['p']:.2g} | {s.get('p_holm', float('nan')):.2g} | "
                 f"{s.get('tost_p_holm', s['tost_p']):.2g} | {s['mde80']:.1f} | {c['static']['diff']:+.1f} | {c['dynamic']['diff']:+.1f} | {c['timeout']['diff']:+.1f} |")
L += ["", f"reward-dependent gain: {res['reward_dependent_gain']}; R4 adapts: {res['R4_adapts']}; % ceiling {res['pct_ceiling'][0]:.0f} [{res['pct_ceiling'][1]:.0f}, {res['pct_ceiling'][2]:.0f}]",
      f"episode-1 success: " + ", ".join(f"{k} {v:.1f}" for k, v in first.items()), "per net: " + "; ".join(f"{k} " + "/".join(f"{x:.1f}" for x in v) for k, v in res["per_net"].items())]
(D / "e7b" / "analysis" / "results.md").write_text("\n".join(L) + "\n"); print("\n".join(L))
