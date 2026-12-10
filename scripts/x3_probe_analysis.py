"""X3 exploratory probe summary (design/feature_probe.npz -> design/probe_summary.txt)."""
import sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from nmc.controllers.rtma_heuristic import heuristic_e_hat, DEFAULT_PARAMS
D = ROOT / "archive/X3_nav_heuristic_control/design"
z = np.load(D / "feature_probe.npz")
n = len({k.split("/")[0] for k in z.files})
eps = [{k.split("/")[1]: z[k] for k in z.files if k.startswith(f"{i}/")} for i in range(n)]
lines = []
P = dict(DEFAULT_PARAMS, tau_y=0.0, tau_l=0.0)
for cond in sorted({str(e["cond"]) for e in eps}):
    E = [e for e in eps if str(e["cond"]) == cond]
    bw, ye, le, ead, et, hh = [], [], [], [], [], []
    for e in E:
        t = e["t"]; m = t > 5.0  # >= 2 s after the 3 s onset
        if cond == "onset_offset_onset": m = (t > 10) & (t < 20)
        if cond in ("steer_flip", "yaw_flip"): m = (t > 5) & (t < 12)
        if not m.any(): continue
        bw.append(e["b_hat_w"][m]); ye.append(e["yaw_ema"][m]); le.append(e["lat_ema"][m])
        ead.append(e["e_ad"][m]); et.append(e["e_true"][m])
        hh.append(np.array([heuristic_e_hat(b, y, l, P) for b, y, l in zip(e["b_hat_w"][m], e["yaw_ema"][m], e["lat_ema"][m])]))
    if not bw: continue
    bw, ye, le, ead, et, hh = map(np.concatenate, (bw, ye, le, ead, et, hh))
    lines.append(f"== {cond}  (n_steps {len(bw)}, reached {np.mean([int(e['reached']) for e in E]):.2f})")
    lines.append(f"  e_true median {np.round(np.median(et,0),3)} | adapter e_hat median {np.round(np.median(ead,0),3)}")
    lines.append(f"  b_hat_w/0.7: median {np.median(bw)/0.7:+.3f}  p10 {np.percentile(bw,10)/0.7:+.3f}  p90 {np.percentile(bw,90)/0.7:+.3f}")
    lines.append(f"  yaw_ema [-30,-15,+15,+30] median {np.round(np.median(ye,0),3)}  min-contrast median {np.median(np.minimum(ye.min(1),0)):+.3f}")
    lines.append(f"  lat_ema [5..25] median {np.round(np.median(le,0),4)}  min-contrast median {np.median(np.minimum(le.min(1),0)):+.4f}")
    lines.append(f"  heuristic(tau=0) e_hat median {np.round(np.median(hh,0),3)}  p10 {np.round(np.percentile(hh,10,0),3)}  p90 {np.round(np.percentile(hh,90,0),3)}")
    lines.append(f"  frac |yaw e|*30>=2deg {np.mean(np.abs(hh[:,2])*30>=2):.2f} | frac |steer e|>=0.08 {np.mean(np.abs(hh[:,0])>=0.08):.2f} | frac lat e>0 {np.mean(hh[:,1]>0):.2f}")
out = "\n".join(lines); print(out); (D / "probe_summary.txt").write_text(out + "\n")
