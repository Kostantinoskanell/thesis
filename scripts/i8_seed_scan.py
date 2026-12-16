"""I8: check that the candidate unit-seed ranges (and their env seeds seed*100+ep) are unused by any archive (copied from
i3_seed_scan.py; ranges via argv, e.g. 84000-84999 97000-97999). 84000-84999 was rejected (LC2 collect uses it).
Scans every *.csv / *.jsonl / *.jsonl.gz under archive/ (except I3) for columns whose name contains 'seed',
and every README / preregistration / choice json / scripts/*.py for literal 78xxx / 79xxx numbers."""
import csv, glob, gzip, io, json, os, re, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RANGES = []
for a in (sys.argv[1:] or ['84000-84999']):
    lo, hi = map(int, a.split('-'))
    RANGES += [(lo, hi), (lo * 100, hi * 100 + 99)]
hits, nfiles, nvals = {}, 0, set()
def inr(v):
    return any(a <= v <= b for a, b in RANGES)
for p in glob.glob(os.path.join(ROOT, "archive", "**", "*"), recursive=True):
    if "I8_observable_velocity_mpc" in p or not os.path.isfile(p):
        continue
    if p.endswith(".csv"):
        try:
            with open(p, newline="", encoding="utf-8", errors="ignore") as f:
                rd = csv.DictReader(f)
                cols = [c for c in (rd.fieldnames or []) if c and "seed" in c.lower()]
                if not cols:
                    continue
                nfiles += 1
                for r in rd:
                    for c in cols:
                        try:
                            v = int(float(r[c]))
                        except Exception:
                            continue
                        nvals.add(v)
                        if inr(v):
                            hits.setdefault(p, set()).add(v)
        except Exception:
            pass
    elif p.endswith(".jsonl") or p.endswith(".jsonl.gz"):
        op = gzip.open if p.endswith(".gz") else open
        try:
            with op(p, "rt", encoding="utf-8", errors="ignore") as f:
                nfiles += 1
                for line in f:
                    try:
                        r = json.loads(line)
                    except Exception:
                        continue
                    if not isinstance(r, dict):
                        continue
                    for k, v in r.items():
                        if "seed" in k.lower() and isinstance(v, (int, float)):
                            nvals.add(int(v))
                            if inr(int(v)):
                                hits.setdefault(p, set()).add(int(v))
        except Exception:
            pass
lit = {}
pat = re.compile("|".join(r"(?<![\d.])(%s\d{%d})(?![\d.])" % (str(lo)[:2], len(str(lo)) - 2) for lo, hi in RANGES[::2]))
for p in glob.glob(os.path.join(ROOT, "archive", "*", "*.md")) + glob.glob(os.path.join(ROOT, "archive", "*", "*.json")) \
        + glob.glob(os.path.join(ROOT, "scripts", "*.py")):
    if "I8_observable_velocity_mpc" in p or os.path.basename(p).startswith("i8_"):
        continue
    s = open(p, encoding="utf-8", errors="ignore").read()
    m = sorted(set(x for g in pat.findall(s) for x in (g if isinstance(g, tuple) else (g,)) if x and any(lo <= int(x) <= hi for lo, hi in RANGES)))
    if m:
        lit[os.path.relpath(p, ROOT)] = m[:20]
out = {"ranges": RANGES, "files_scanned_with_seed_columns": nfiles, "distinct_seed_values": len(nvals),
       "hits": {os.path.relpath(k, ROOT): sorted(v)[:20] for k, v in hits.items()},
       "literal_hits_in_docs_scripts": lit}
json.dump(out, open(os.path.join(ROOT, "archive/I8_observable_velocity_mpc/seed_scan.json"), "w"), indent=1)
print(json.dumps(out, indent=1)[:3000])
