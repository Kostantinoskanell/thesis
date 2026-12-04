"""Pre-registered k rule (preregistration_amendment3.json, screening_for_k): traffic only."""
import json, re, hashlib
from pathlib import Path
import pandas as pd
D = Path(__file__).resolve().parent / "screening"
K = [1, 2, 5, 10, 20, 50]
rows = []
for p in (D / "weightlog/sensor_0.2").glob("*.csv"):
    w = pd.read_csv(p).iloc[-1]
    m = re.match(r"(.*)_net(\d)_seed(\d+)\.csv", p.name)
    rows.append(dict(arm=m.group(1).replace("_", " "), net=int(m.group(2)), seed=int(m.group(3)),
                     pulses=float(w.pulses_L0 + w.pulses_L2)))
w = pd.DataFrame(rows).pivot_table(index=["net", "seed"], columns="arm", values="pulses")
a1 = "e-prop dev L16 nl2 s2 d5 acc12 SNN"
ratio = {k: float((w[f"e-prop dev L16 nl2 s2 d5 acc12 cs{k} SNN"] / w[a1]).mean()) for k in K}
ok = [k for k in K if ratio[k] <= 0.40]
choice = min(ok) if ok else 50
ep = pd.read_csv(D / "episodes_screen.csv")
succ = ep.groupby("controller").reached.mean().round(3).to_dict()
res = {"rule": "smallest k in [1,2,5,10,20,50] with mean per-unit traffic ratio (A10_k / A1) <= 0.40, else 50",
       "units": [list(i) for i in w.index], "traffic_ratio": ratio, "chosen_k": int(choice),
       "screening_success_NOT_USED": succ}
(D / "k_choice.json").write_text(json.dumps(res, indent=1))
(D / "k_choice.sha256").write_text(hashlib.sha256((D / "k_choice.json").read_bytes()).hexdigest() + "  k_choice.json\n")
print(json.dumps(res, indent=1))
