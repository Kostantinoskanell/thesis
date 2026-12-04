"""M12f: seed-freshness scan (as M12p / AV): env seeds 7,900,000-7,929,999 (validation set 7,900,000+, extra DAgger
rounds 7,910,000+). Scans every CSV / JSONL under archive/ and data/, npz `seeds` arrays under data/, and a literal
grep of .py / .json / .sh. Output: archive/M12f_imitation_fidelity/seed_scan.json"""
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
    return 7_900_000 <= v <= 7_929_999


hits, n_csv, n_jsonl, n_npz = [], 0, 0, 0
for base in ("archive", "data"):
    for p in (ROOT / base).rglob("*.csv"):
        if "M12f_imitation_fidelity" in str(p):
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
    if "m12f" in str(p.relative_to(ROOT / "data")).split("/")[0]:
        continue
    try:
        z = np.load(p, allow_pickle=False)
        if "seeds" in z.files:
            n_npz += 1
            s = np.asarray(z["seeds"]).astype(np.int64).ravel()
            m = (s >= 7_900_000) & (s <= 7_929_999)
            if m.any():
                hits.append([str(p.relative_to(ROOT)), "seeds", int(s[m][0])])
    except Exception:
        pass
lit = []
pat = re.compile(r"\b79[0-2][0-9]{4}\b|\b7_9[0-2][0-9]_[0-9]{3}\b")
for base in ("archive", "scripts"):
    for p in (ROOT / base).rglob("*"):
        if p.suffix in (".json", ".py", ".sh") and p.is_file() and "M12f" not in str(p) and not p.name.startswith("m12f_"):
            try:
                if p.stat().st_size < 20_000_000 and pat.search(p.read_text(errors="ignore")):
                    lit.append(str(p.relative_to(ROOT)))
            except Exception:
                pass
out = {"n_csv": n_csv, "n_jsonl": n_jsonl, "n_npz_with_seeds": n_npz, "hits": hits[:100], "n_hits": len(hits),
       "literal_hits": lit,
       "ranges": {"valset_and_dagger_env": [7900000, 7929999]}}
(ROOT / "archive/M12f_imitation_fidelity/seed_scan.json").write_text(json.dumps(out, indent=1))
print(json.dumps({k: v for k, v in out.items() if k != "hits"}, indent=1), out["hits"][:10])
