"""L-C5 clips by the PLAN §6 rule (first matching episode in seed order: net 0 first, then nets 1, 2):
  success   first reached c_sstar episode
  failure   first non-reached c_sstar episode (+ b_l9 on the same seed)
  ice       first c_sstar_ice episode
  weak      first c_sstar_weak episode
Each clip is re-run (deterministic replay) with lc5_render; the replayed row is checked against the logged row
(reached / collision / kind / fell / decisions / t). Writes gifs/*.gif, *_strip.png, replay_check.json.

  python scripts/lc5_gifs.py
"""
from __future__ import annotations

import glob
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts")); sys.path.insert(0, os.path.join(ROOT, "src"))
from multiprocessing import Pool  # noqa: E402

D = os.path.join(ROOT, "archive", "LC5_terrain_walker_stack")
KEYS = ("reached", "collision", "kind", "fell", "decisions", "t")


def logged():
    rows = {}
    for p in glob.glob(os.path.join(D, "results", "units", "*.jsonl")):
        for l in open(p):
            r = json.loads(l)
            rows[(r["arm"], r["net"], r["seed"])] = r
    return rows


def first(rows, arm, pred):
    c = sorted((r for (a, _, _), r in rows.items() if a == arm and pred(r)), key=lambda r: (r["net"], r["seed"]))
    return c[0] if c else None


def job(spec):
    import lc5_render as R
    name, arm, net, seed = spec
    out = os.path.join(D, "gifs", f"{name}_{arm}_n{net}_s{seed}.gif")
    row, sp = R.render(arm, net, seed, out, every=3)
    return name, arm, net, seed, {k: row[k] for k in KEYS}, out, sp


def main():
    rows = logged()
    picks = []
    s = first(rows, "c_sstar", lambda r: r["reached"])
    picks.append(("success", "c_sstar", s["net"], s["seed"]))
    f = first(rows, "c_sstar", lambda r: not r["reached"])
    picks.append(("failure", "c_sstar", f["net"], f["seed"]))
    picks.append(("failure_sameseed", "b_l9", f["net"], f["seed"]))
    for cond in ("ice", "weak"):
        r = first(rows, f"c_sstar_{cond}", lambda r: True)
        if r:
            picks.append((cond, f"c_sstar_{cond}", r["net"], r["seed"]))
            picks.append((f"{cond}_sameseed", f"b_l9_{cond}", r["net"], r["seed"]))
    os.makedirs(os.path.join(D, "gifs"), exist_ok=True)
    with Pool(min(6, len(picks))) as pool:
        res = pool.map(job, picks)
    check = []
    for name, arm, net, seed, rep, out, sp in res:
        lg = {k: rows[(arm, net, seed)][k] for k in KEYS}
        ok = all((abs(lg[k] - rep[k]) < 1e-9 if isinstance(lg[k], float) else lg[k] == rep[k]) for k in KEYS)
        check.append(dict(clip=name, arm=arm, net=net, seed=seed, logged=lg, replay=rep, match=ok,
                          gif=os.path.relpath(out, D), strip=os.path.relpath(sp, D)))
        print(name, arm, net, seed, "MATCH" if ok else "MISMATCH", lg, flush=True)
    json.dump(check, open(os.path.join(D, "gifs", "replay_check.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
