#!/usr/bin/env bash
# M12p: all six DAgger chains, sequentially (one trainer OR one 4-worker collection at a time -> RSS budget),
# then hash-lock the final checkpoints (trained.json + trained.sha256).
set -eu
cd "$(dirname "$0")/.."
for s in 0 1 2; do
  SEEDS=$s W=4 bash scripts/m12p_chain.sh motion
  SEEDS=$s W=4 bash scripts/m12p_chain.sh ctrl
done
.venv/bin/python - <<'PY'
import hashlib, json, time
from pathlib import Path
O = Path("archive/M12p_motion_input")
f = {f"assets/m12p/{a}_seed{s}.pt": hashlib.sha256(Path(f"assets/m12p/{a}_seed{s}.pt").read_bytes()).hexdigest()
     for a in ("motion", "ctrl") for s in (0, 1, 2)}
(O / "trained.json").write_text(json.dumps({"written": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "ckpt_sha256": f}, indent=1))
(O / "trained.sha256").write_text(hashlib.sha256((O / "trained.json").read_bytes()).hexdigest() + "  trained.json\n")
print(json.dumps(f, indent=1))
PY
echo "ALL TRAINING DONE"
