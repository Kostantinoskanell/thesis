"""E7b GIFs: e7_gifs (imported) with the E7b arms + E7 reference arms and both CSVs.
  MUJOCO_GL=egl .venv/bin/python scripts/e7b_gifs.py <net> <seed> <ep> <name>"""
import csv, json, sys
import e7_gifs as G
E7 = G.D
G.SHORT.update({"Meta7b SNNv2@DR3": "E7b rule (DR3)", "Meta7b SNNv2@DR3 shufmod": "E7b rule, shuffled reward"})
ARMS = {**json.loads((E7 / "eval_arms.json").read_text()), **json.loads((E7 / "e7b" / "eval_arms.json").read_text())}
def logged(arm, net, seed, ep):
    for p in (E7 / "e7b" / "eval" / "episodes_steer_bias.csv", E7 / "eval" / "episodes_steer_bias.csv"):
        for r in csv.DictReader(open(p)):
            if r["controller"] == arm and int(r["net"]) == net and int(r["seed"]) == seed and int(r["ep"]) == ep:
                return r
G.logged = logged
G.OUT = E7 / "e7b" / "gifs"
_orig = G.json.loads
class _J:  # main() reads D/'eval_arms.json' -> serve the merged arm table
    pass
want = ["Meta7b SNNv2@DR3", "Meta7b SNNv2@DR3 shufmod", "Frozen SNNv2", "Frozen SNNv2@DR3"]
(E7 / "e7b" / "gifs").mkdir(parents=True, exist_ok=True)
G.D = E7 / "e7b" / "_gifarms"; G.D.mkdir(exist_ok=True)
(G.D / "eval_arms.json").write_text(json.dumps(ARMS))
sys.argv = sys.argv[:5] + [",".join(want)]
G.main()
