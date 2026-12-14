"""I3: check that seeds 78000-79999 (stage 1) and the stage-2 ranges proposed in PLAN.md are unused by any archive.
Scans every *.csv / *.jsonl / *.jsonl.gz under archive/ (except I3) for columns whose name contains 'seed',
and every README / preregistration / choice json / scripts/*.py for literal 78xxx / 79xxx numbers."""
import csv, glob, gzip, io, json, os, re, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RANGES = [(78000, 79999), (16_000_000, 16_999_999)]
hits, nfiles, nvals = {}, 0, set()
def inr(v):
    return any(a <= v <= b for a, b in RANGES)
for p in glob.glob(os.path.join(ROOT, "archive", "**", "*"), recursive=True):
    if "I3_dead_leg" in p or not os.path.isfile(p):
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
pat = re.compile(r"(?<![\d.])(7[89]\d{3})(?![\d.])")
for p in glob.glob(os.path.join(ROOT, "archive", "*", "*.md")) + glob.glob(os.path.join(ROOT, "archive", "*", "*.json")) \
        + glob.glob(os.path.join(ROOT, "scripts", "*.py")):
    if "I3_dead_leg" in p or os.path.basename(p).startswith("i3_"):
        continue
    s = open(p, encoding="utf-8", errors="ignore").read()
    m = sorted(set(pat.findall(s)))
    if m:
        lit[os.path.relpath(p, ROOT)] = m[:20]
out = {"ranges": RANGES, "files_scanned_with_seed_columns": nfiles, "distinct_seed_values": len(nvals),
       "hits": {os.path.relpath(k, ROOT): sorted(v)[:20] for k, v in hits.items()},
       "literal_78xxx_79xxx_in_docs_scripts": lit}
json.dump(out, open(os.path.join(ROOT, "archive/I3_dead_leg/results/seed_scan.json"), "w"), indent=1)
print(json.dumps(out, indent=1)[:3000])
