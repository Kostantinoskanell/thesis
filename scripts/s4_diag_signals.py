"""S4' gate-signal check on the diagnosis traces (screening units): duty cycle of candidate gate
signals per shift -- efference-copy steering asymmetry |EMA(1[left]-1[right])| (episode-reset EMA),
heading error, and closing speed (looming) of the nearest front obstacle.
  python scripts/s4_diag_signals.py --dir archive/S4_homeostatic_gate/diagnosis  -> <dir>/gate_signals.md
"""
import argparse, glob, re
from pathlib import Path
import numpy as np

ap = argparse.ArgumentParser(); ap.add_argument("--dir", required=True); args = ap.parse_args()
d = Path(args.dir)
L = ["# Candidate gate signals: fraction of post-onset decisions above threshold (mean over units)\n",
     "| beta | shift | arm | units | P(|s|>0.2) | P(|s|>0.3) | P(|s|>0.4) | P(|s|>0.5) | mean heading err (rad) | P(closing > 0.25 m/s) |",
     "|---|---|---|---|---|---|---|---|---|---|"]
for beta in (2 ** -4, 2 ** -5, 2 ** -6):
    res = {}
    for f in sorted(glob.glob(str(d / "trace_*.npz"))):
        m = re.match(r".*trace_(\w+?)_(none|steer_bias|cmd_latency|trap)_net", f)
        arm, sh = m.group(1), m.group(2)
        z = np.load(f); a, k = z["a"], z["k"]
        s, S = 0.0, np.zeros(len(a))
        for i in range(len(a)):
            if k[i] == 0:
                s = 0.0
            s += beta * ((a[i] == 1) * 1.0 - (a[i] == 2) * 1.0 - s); S[i] = s
        r = z["minr_front"]; v = np.zeros_like(r); v[1:] = (r[:-1] - r[1:]) / 0.04; v[k == 0] = 0
        post = k >= (75 if sh in ("steer_bias", "cmd_latency") else 0)
        res.setdefault((sh, arm), []).append([np.mean(np.abs(S[post]) > t) for t in (0.2, 0.3, 0.4, 0.5)]
                                             + [z["head"][post].mean(), np.mean(v[post] > 0.25)])
    for (sh, arm), v in sorted(res.items()):
        mm = np.mean(v, 0)
        L.append(f"| 2^{int(np.log2(beta))} | {sh} | {arm} | {len(v)} | " + " | ".join(f"{x:.3f}" for x in mm) + " |")
(d / "gate_signals.md").write_text("\n".join(L) + "\n"); print("\n".join(L))
