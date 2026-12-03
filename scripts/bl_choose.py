"""BL: apply the pre-registered selection rule to the screening CSVs -> choice.json (+ sha256)."""
import csv, json, hashlib
from collections import defaultdict
from pathlib import Path
import numpy as np
D = Path(__file__).resolve().parents[1] / "archive" / "BL_deadlock_baselines"
arms = json.loads((D / "screen" / "screen_arms.json").read_text())

def unit_means(path):
    u = defaultdict(list)
    for r in csv.DictReader(open(path)):
        u[(r["controller"], r["net"], r["seed"])].append(int(r["reached"]))
    m = defaultdict(list)
    for (c, n, s), v in u.items():
        assert len(v) == 30, (c, n, s, len(v))
        m[c].append(np.mean(v))
    return {c: (100 * float(np.mean(v)), len(v)) for c, v in m.items()}

trap = unit_means(D / "screen/screen_trap/episodes_screen_trap.csv")
drop = unit_means(D / "screen/screen_drop/episodes_screen_drop.csv")
table = {}
for key in arms["*v2"]:
    cfg = key.split("+", 1)[1] if "+" in key else "none"
    t, nt = trap[key]; d, nd = drop[key.replace("SNNv2", "SNN")]
    assert nt == 12 and nd == 6
    table[cfg] = {"screen_trap": round(t, 2), "screen_drop": round(d, 2), "score": round((t + d) / 2, 2),
                  "breaker": arms["*v2"][key].get("breaker", {"mode": "none"})}

def size(cfg):  # smaller intervention first: larger k, then no forward; smaller eps
    b = table[cfg]["breaker"]
    return (-b["k_s"], b["fwd_s"]) if b["mode"] == "escape" else (b["eps"],)

choice = {}
for fam in ("esc", "noise"):
    cands = [c for c in table if c.startswith(fam)]
    best = max(table[c]["score"] for c in cands)
    tied = sorted([c for c in cands if table[c]["score"] >= best - 0.5], key=size)
    choice[fam] = {"config": tied[0], "breaker": table[tied[0]]["breaker"], "tied_within_0.5": tied}
out = {"rule": "preregistration.json parameter_selection.rule", "screening_table": table, "choice": choice}
(D / "choice.json").write_text(json.dumps(out, indent=1))
(D / "choice.sha256").write_text(hashlib.sha256((D / "choice.json").read_bytes()).hexdigest() + "  choice.json\n")
print(json.dumps(out, indent=1))
