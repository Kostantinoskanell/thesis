"""M12p: seed-freshness scan (as E4 / AV).
Candidate ranges:
  collection env seeds 7,700,000-7,799,999 (m12p_collect SEED0 + 1000 * (rid - 1200) + i)
  screening unit seeds 56000-56019 and env seeds 5,600,000-5,601,999 (seed*100 + ep)
Scanned: every CSV / JSONL under archive/ and data/ (columns or keys seed / env_seed / ep_seed / unit_seed /
episode_seed), every npz under data/ with a `seeds` array, and a literal grep of .py / .json / .sh under
scripts/ and archive/ for 7,7xx,xxx and 5600x-5601x.
Output: archive/M12p_motion_input/seed_scan.json"""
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
    return 7_700_000 <= v <= 7_799_999 or 56000 <= v <= 56019 or 5_600_000 <= v <= 5_601_999


hits, n_csv, n_jsonl, n_npz = [], 0, 0, 0
for base in ("archive", "data"):
    for p in (ROOT / base).rglob("*.csv"):
        if "M12p_motion_input" in str(p):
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
    if "m12p" in str(p.relative_to(ROOT / "data")).split("/")[0]:
        continue
    try:
        z = np.load(p, allow_pickle=False)
        if "seeds" in z.files:
            n_npz += 1
            s = np.asarray(z["seeds"]).astype(np.int64).ravel()
            m = (s >= 7_700_000) & (s <= 7_799_999) | (s >= 5_600_000) & (s <= 5_601_999)
            if m.any():
                hits.append([str(p.relative_to(ROOT)), "seeds", int(s[m][0])])
    except Exception:
        pass
lit = []
pat = re.compile(r"\b77[0-9]{5}\b|\b7_7[0-9]{2}_[0-9]{3}\b|\b5600[0-9]\b|\b5601[0-9]\b")
for base in ("archive", "scripts"):
    for p in (ROOT / base).rglob("*"):
        if p.suffix in (".json", ".py", ".sh") and p.is_file() and "M12p" not in str(p) and not p.name.startswith("m12p_"):
            try:
                if p.stat().st_size < 20_000_000 and pat.search(p.read_text(errors="ignore")):
                    lit.append(str(p.relative_to(ROOT)))
            except Exception:
                pass
out = {"n_csv": n_csv, "n_jsonl": n_jsonl, "n_npz_with_seeds": n_npz, "hits": hits[:100], "n_hits": len(hits),
       "literal_hits": lit,
       "ranges": {"collection_env": [7700000, 7799999], "screen_unit": [56000, 56019],
                  "screen_env": [5600000, 5601999]}}
(ROOT / "archive/M12p_motion_input/seed_scan.json").write_text(json.dumps(out, indent=1))
print(json.dumps({k: v for k, v in out.items() if k != "hits"}, indent=1), out["hits"][:10])
