"""AV: seed-freshness scan (as E4): every CSV under archive/ and data/ with a `seed` / `env_seed` / `ep_seed`
column is read, and any value inside the candidate AV screening ranges is reported.
  unit seeds 55000-55099 and env seeds 5,500,000-5,509,999 (seed*100+ep)
Also greps every .json / .jsonl / .py under archive/, scripts/ for the literal 55000-55009.
Output: archive/AV_avoidability/seed_scan.json"""
import csv, json, re, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
csv.field_size_limit(10**9)
hits, n_files = [], 0
for base in ("archive", "data"):
    for p in (ROOT / base).rglob("*.csv"):
        n_files += 1
        try:
            with open(p, newline="", errors="ignore") as f:
                rd = csv.reader(f)
                head = next(rd, [])
                cols = [i for i, h in enumerate(head) if h.strip() in ("seed", "env_seed", "ep_seed", "unit_seed")]
                if not cols:
                    continue
                for row in rd:
                    for i in cols:
                        if i < len(row):
                            try:
                                v = int(float(row[i]))
                            except ValueError:
                                continue
                            if 55000 <= v <= 55099 or 5_500_000 <= v <= 5_509_999:
                                hits.append([str(p.relative_to(ROOT)), head[i], v]); break
                    if len(hits) > 50:
                        break
        except Exception as e:
            print("skip", p, e, file=sys.stderr)
lit = []
pat = re.compile(r"\b5500[0-9]\b|\b550[0-9]{4}\b")
for base in ("archive", "scripts"):
    for p in (ROOT / base).rglob("*"):
        if p.suffix in (".json", ".jsonl", ".py") and p.is_file() and "AV_avoidability" not in str(p) and p.name not in ("av_runner.py", "av_seed_scan.py"):
            try:
                if p.stat().st_size < 20_000_000 and pat.search(p.read_text(errors="ignore")):
                    lit.append(str(p.relative_to(ROOT)))
            except Exception:
                pass
out = {"n_csv_scanned": n_files, "csv_hits": hits[:50], "literal_hits": lit,
       "ranges": {"unit": [55000, 55099], "env": [5500000, 5509999]}}
(ROOT / "archive/AV_avoidability").mkdir(parents=True, exist_ok=True)
(ROOT / "archive/AV_avoidability/seed_scan.json").write_text(json.dumps(out, indent=1))
print(json.dumps({k: (v if k != "csv_hits" else v[:10]) for k, v in out.items()}, indent=1))
