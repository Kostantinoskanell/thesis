"""I11: seed-freshness scan (adapted from m12p_seed_scan.py).
Candidate ranges: unit seeds 67000-67199 and env seeds 6,700,000-6,719,999 (unit * 100 + ep).
Scanned: every CSV / JSONL under archive/ and data/ (seed-like columns / keys), every npz under data/ with a
`seeds` array, and a literal grep of .py / .json / .sh under scripts/ and archive/.
Output: archive/I11_spiking_range_forecaster/seed_scan.json"""
import csv
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
csv.field_size_limit(10**9)
COLS = ("seed", "env_seed", "ep_seed", "unit_seed", "episode_seed")


def hit(v):
    return 67000 <= v <= 67199 or 6_700_000 <= v <= 6_719_999


hits, n_csv, n_jsonl, n_npz = [], 0, 0, 0
for base in ("archive", "data"):
    for p in (ROOT / base).rglob("*.csv"):
        if "I11_spiking_range_forecaster" in str(p):
            continue
        n_csv += 1
        try:
            with open(p, newline="", errors="ignore") as f:
                rd = csv.reader(f)
                head = next(rd, [])
                cols = [i for i, h in enumerate(head) if h.strip() in COLS]
                for row in (rd if cols else []):
                    for i in cols:
                        try:
                            v = int(float(row[i]))
                        except (ValueError, IndexError):
                            continue
                        if hit(v):
                            hits.append([str(p.relative_to(ROOT)), head[i], v])
        except Exception as e:
            print("skip", p, e, file=sys.stderr)
    for p in (ROOT / base).rglob("*.jsonl"):
        n_jsonl += 1
        for line in open(p, errors="ignore"):
            try:
                d = json.loads(line)
            except Exception:
                continue
            if isinstance(d, dict):
                for k in COLS:
                    v = d.get(k)
                    if isinstance(v, (int, float)) and hit(int(v)):
                        hits.append([str(p.relative_to(ROOT)), k, int(v)])
for p in (ROOT / "data").rglob("*.npz"):
    if "i11" in p.relative_to(ROOT / "data").parts[:1]:
        continue
    try:
        z = np.load(p, allow_pickle=False)
        if "seeds" in z.files:
            n_npz += 1
            s = np.asarray(z["seeds"]).astype(np.int64).ravel()
            m = (s >= 6_700_000) & (s <= 6_719_999) | (s >= 67000) & (s <= 67199)
            if m.any():
                hits.append([str(p.relative_to(ROOT)), "seeds", int(s[m][0])])
    except Exception:
        pass
lit = []
pat = re.compile(r"\b67[01][0-9]{2}\b|\b67[01][0-9]{4}\b|\b6_7[01][0-9]_[0-9]{3}\b")
for base in ("archive", "scripts"):
    for p in (ROOT / base).rglob("*"):
        if p.suffix in (".json", ".py", ".sh") and p.is_file() and "I11_" not in str(p) and not p.name.startswith("i11_"):
            try:
                if p.stat().st_size < 20_000_000 and pat.search(p.read_text(errors="ignore")):
                    lit.append(str(p.relative_to(ROOT)))
            except Exception:
                pass
out = {"n_csv": n_csv, "n_jsonl": n_jsonl, "n_npz_with_seeds": n_npz, "hits": hits[:100], "n_hits": len(hits),
       "literal_hits": lit,
       "ranges": {"unit": [67000, 67199], "env": [6700000, 6719999]}}
(ROOT / "archive/I11_spiking_range_forecaster/seed_scan.json").write_text(json.dumps(out, indent=1))
print(json.dumps({k: v for k, v in out.items() if k != "hits"}, indent=1), out["hits"][:10])
