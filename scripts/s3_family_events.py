"""R3 S3: input events per decision by fault family, before vs after fault onset, on the
held-out episodes (data/t2_s3/heldout.npz, faults applied from the recorded spec).
Writes archive/T2_student_v2/s3_events/family_events.md"""
import sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from nmc.encoding.lidar_events import encode_episode
from nmc.envs.faults import apply_fault, motion_channels
from t2_data import fault_from_row
D = np.load(ROOT / "data" / "t2_s3" / "heldout.npz", allow_pickle=True)
SPECS = {"c) sd": "sd:theta=0.01", "d) ego": "ego:theta=0.005,edge_mode=interval,edge=0.05"}
acc = {}
for j in range(len(D["seeds"])):
    idx = np.where(D["ep"] == j)[0]
    f = fault_from_row(D["fault"][j])
    X = np.stack([apply_fault(o, f, k) for k, o in enumerate(D["obs"][idx])])
    post = np.arange(len(X)) >= f.onset
    for name, sp in SPECS.items():
        c = encode_episode(X, sp, True)[1]
        for ph, m in (("pre", ~post), ("post", post)):
            m = m.copy(); m[0] = False
            a = acc.setdefault((f.family, name, ph), [0, 0]); a[0] += c[m].sum(); a[1] += m.sum()
    nz = np.array([(motion_channels(X[max(0, k - 7):k + 1, :32]) > 0).sum() for k in range(len(X))])
    for ph, m in (("pre", ~post), ("post", post)):
        m = m.copy(); m[0] = False
        a = acc.setdefault((f.family, "b) dense Δ nonzero", ph), [0, 0]); a[0] += nz[m].sum(); a[1] += m.sum()
fams = ["none", "dropout", "sensor_bias", "sensor_range", "goal_drift"]
lines = ["| input | " + " | ".join(f"{f_} (after onset)" for f_ in fams) + " |", "|---" * 6 + "|"]
for name in ["b) dense Δ nonzero"] + list(SPECS):
    cells = []
    for f_ in fams:
        a = acc.get((f_, name, "post"), [0, 0])
        cells.append(f"{a[0] / max(1, a[1]):.1f} (n={a[1]})")
    lines.append(f"| {name} | " + " | ".join(cells) + " |")
txt = "\n".join(lines)
print(txt)
(ROOT / "archive" / "T2_student_v2" / "s3_events" / "family_events.md").write_text(txt + "\n", encoding="utf-8")
