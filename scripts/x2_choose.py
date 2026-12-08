"""X2 mechanical choice rule (pre-registered) on the screening rows -> choice.json + choice.sha256.

For each family separately (Heuristic H_kw*_ki*, Constant C_*):
  1. per config: S9 = mean over the 9 shifts of the pooled task-failure rate (3 walkers x 8 blocks x 16 cmds),
     N0 = task-failure rate on 'none'.
  2. eligible: N0 <= N0(Frozen-TM) + 2.0 pts.
  3. choose the eligible config with the lowest S9; ties (|dS9| <= 0.1 pt) -> smaller k_w, then smaller k_i
     (Constant: smaller c).
  4. if no config is eligible: lowest N0, then lowest S9 (flagged 'fallback').
Refuses to overwrite an existing choice.json.
"""
import hashlib
import json
import os
import sys
import time
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from x2_pathwayA import SHIFTS  # noqa: E402
from x2_launch import ARCH  # noqa: E402

TIE = 0.1
NOM_MARGIN = 2.0


def main(path):
    out = ARCH / "choice.json"
    if out.exists():
        sys.exit("choice.json exists; refusing to overwrite")
    raw = open(path, "rb").read()
    acc = defaultdict(list)
    for line in raw.decode().splitlines():
        r = json.loads(line)
        acc[(r["arm"], r["cond"])].append(r["task_fail"])
    arms = sorted({a for a, _ in acc})
    tab = {}
    for a in arms:
        rates = {c: 100.0 * sum(acc[(a, c)]) / len(acc[(a, c)]) for c in ["none"] + SHIFTS}
        n = {c: len(acc[(a, c)]) for c in ["none"] + SHIFTS}
        assert all(v == 384 for v in n.values()), (a, n)
        tab[a] = {"S9": sum(rates[c] for c in SHIFTS) / 9.0, "N0": rates["none"], "rates": rates}
    n0_ref = tab["Frozen-TM"]["N0"]

    def pick(fam, key):
        cands = [a for a in arms if a.startswith(fam)]
        elig = [a for a in cands if tab[a]["N0"] <= n0_ref + NOM_MARGIN]
        fallback = not elig
        if fallback:
            best = sorted(cands, key=lambda a: (tab[a]["N0"], tab[a]["S9"]))[0]
        else:
            m = min(tab[a]["S9"] for a in elig)
            tied = [a for a in elig if tab[a]["S9"] <= m + TIE]
            best = sorted(tied, key=key)[0]
        return best, fallback, elig

    def hkey(a):
        kw = float(a.split("_kw")[1].split("_ki")[0]); ki = float(a.split("_ki")[1]); return (kw, ki)

    hb, hf, he = pick("H_", hkey)
    cb, cf, ce = pick("C_", lambda a: float(a[2:]))
    kw, ki = hkey(hb)
    choice = {
        "written": time.strftime("%Y-%m-%d %H:%M:%S"),
        "rule": "min S9 among configs with N0 <= N0(Frozen-TM)+2 pts; ties <=0.1 pt -> smaller gain; fallback lowest N0",
        "source": str(path), "source_sha256": hashlib.sha256(raw).hexdigest(),
        "frozen_tm_screen": tab["Frozen-TM"],
        "heuristic": {"config": hb, "k_w": kw, "k_i": ki, "fallback": hf, "eligible": he},
        "constant": {"config": cb, "c": float(cb[2:]), "fallback": cf, "eligible": ce},
        "table": {a: {"S9": round(tab[a]["S9"], 3), "N0": round(tab[a]["N0"], 3),
                      "rates": {c: round(v, 2) for c, v in tab[a]["rates"].items()}} for a in arms},
    }
    s = json.dumps(choice, indent=1)
    open(out, "w").write(s)
    open(ARCH / "choice.sha256", "w").write(hashlib.sha256(s.encode()).hexdigest() + "  choice.json\n")
    print(json.dumps({k: choice[k] for k in ("heuristic", "constant")}, indent=1))
    for a in arms:
        print(f"{a:16s} S9 {tab[a]['S9']:6.2f}  N0 {tab[a]['N0']:5.2f}")


if __name__ == "__main__":
    main(sys.argv[1])
