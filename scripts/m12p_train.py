"""M12p: training wrapper = scripts/t2_train_snn_seq.py UNCHANGED, with the "sdtrace" event mode made
known to nmc.encoding.lidar_events in this process only (nmc.encoding.lidar_events_trace.install_dispatch).

Every argument is passed through to t2_train_snn_seq.main(). With --events sd:... (the same-recipe control)
the dispatch falls back to the original encoder, so the control is trained by exactly the T2 / P4 code path.
After training, the checkpoint gets an extra key "m12p" (arm, wrapper sha) -- read by nobody at run time.

  python scripts/m12p_train.py --seed 0 --events sdtrace:theta=0.01,lam=0.9 --init assets/m12p/init_motion_seed0.pt ...
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from nmc.encoding.lidar_events_trace import install_dispatch  # noqa: E402

install_dispatch()
import t2_train_snn_seq  # noqa: E402

if __name__ == "__main__":
    t2_train_snn_seq.main()
    import torch
    out = ROOT / sys.argv[sys.argv.index("--out") + 1]
    ck = torch.load(out, weights_only=False)
    ck["m12p"] = {"wrapper_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  "trainer_sha256": hashlib.sha256((ROOT / "scripts/t2_train_snn_seq.py").read_bytes()).hexdigest(),
                  "argv": sys.argv[1:]}
    torch.save(ck, out)
