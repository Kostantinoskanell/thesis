"""M12p: warm-start checkpoints for the motion-aware variant.

SNN v2 seed n (in_dim 105 = 41 analog + 64 sd events) -> in_dim 169 (+ 64 slow-trace channels): the input
weight matrix fc.0.weight (512, 105) is extended with 64 ZERO columns; every other tensor is copied.
At init the motion net therefore computes exactly SNN v2's currents (checked closed loop in the bit-check).
The control arm warm-starts from SNN v2 itself (no new file needed).

  python scripts/m12p_make_init.py --lam 0.9
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import torch  # noqa: E402

from nmc.encoding.lidar_events_trace import canonical_trace  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lam", type=float, default=0.9)
    a = ap.parse_args()
    spec = canonical_trace(f"sdtrace:theta=0.01,nmax=3,leak=1.0,lam={a.lam}")
    out = {}
    for n in (0, 1, 2):
        src = ROOT / f"assets/snn_v2/snn_v2_seed{n}.pt"
        ck = torch.load(src, weights_only=False)
        assert ck["in_dim"] == 105 and ck["events"].startswith("sd:")
        sd = {k: v.clone() for k, v in ck["state_dict"].items()}
        w = sd["fc.0.weight"]
        sd["fc.0.weight"] = torch.cat([w, torch.zeros(w.shape[0], 64, dtype=w.dtype)], 1)
        new = {k: v for k, v in ck.items() if k not in ("state_dict", "hist")}
        new.update(state_dict=sd, in_dim=169, events=spec,
                   m12p_init={"source": str(src.relative_to(ROOT)),
                              "source_sha256": hashlib.sha256(src.read_bytes()).hexdigest(),
                              "new_columns": [105, 169], "new_init": "zeros"})
        p = ROOT / f"assets/m12p/init_motion_seed{n}.pt"
        p.parent.mkdir(parents=True, exist_ok=True)
        torch.save(new, p)
        out[str(p.relative_to(ROOT))] = hashlib.sha256(p.read_bytes()).hexdigest()
    print(json.dumps({"spec": spec, "files": out}, indent=1))


if __name__ == "__main__":
    main()
