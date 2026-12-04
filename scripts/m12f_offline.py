"""M12f offline evaluation on the fixed validation set (data/m12f/valset.npz; sha256 in the prereg).

Inputs are rebuilt per episode in order exactly as online: 41 analog features (encode_nav_obs_direct) + sd events
(64) [+ 64 slow traces for sdtrace nets], encoders reset at each episode start. Forward = LIFNet(x) with x repeated
over T = 5 ticks (the evaluator's call), decision = argmax of the membrane logits.
Parity check: Frozen SNN v2 net n's offline actions must equal the actions the online controller produced while the
set was collected (a_snn, episodes driven with net n).
Metrics (agreement = student argmax == T1's executed label a_teacher), per half (sel = even episode index,
conf = odd) and subset:
  all | ttc2 (ttc_mover < 2 s) | ttc1 (< 1 s) | imp2 (< 2 s before a terminal moving collision) | per condition
  tol: tie-tolerant agreement = student action within {a : q[a] <= min q + 0.05}
Ceiling: T1 test-retest agreement (a_retest == a_teacher) and the near-tie rate (2nd-best q - best q < 0.05).

  python scripts/m12f_offline.py ceiling
  python scripts/m12f_offline.py eval <ckpt> [<ckpt> ...]     -> archive/M12f_imitation_fidelity/analysis/offline/<name>.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from nmc.controllers.snn_v2 import load_snn_v2  # noqa: E402
from nmc.encoding.lidar_events_trace import encode_episode_any  # noqa: E402
from nmc.encoding.spike_encoding import encode_nav_obs_direct  # noqa: E402

VAL = ROOT / "data/m12f/valset.npz"
OUT = ROOT / "archive/M12f_imitation_fidelity/analysis/offline"
TIE = 0.05
SD = "sd:theta=0.01,nmax=3,leak=1.0"
TR = "sdtrace:theta=0.01,nmax=3,leak=1.0,lam=0.9"
_CACHE = {}


def load_val():
    if "v" not in _CACHE:
        z = np.load(VAL, allow_pickle=False)
        v = {k: z[k] for k in z.files}
        n_ep = len(v["seeds"])
        an, ev_tr = [], []
        for k in range(n_ep):
            m = v["ep"] == k
            obs = v["obs"][m].astype(np.float64)
            an.append(np.stack([encode_nav_obs_direct(o, 1)[0] for o in obs]))
            ev_tr.append(encode_episode_any(obs, TR))       # [sd (64) | trace (64)]; sd half == the sd encoder
        v["X_tr"] = np.concatenate([np.concatenate(an), np.concatenate(ev_tr)], 1).astype(np.float32)
        v["X_sd"] = np.ascontiguousarray(v["X_tr"][:, :105])
        v["half"] = np.where(v["ep"] % 2 == 0, "sel", "conf")
        v["cond"] = v["conds"][v["ep"]]
        v["net"] = v["nets"][v["ep"]]
        q = v["q"].astype(np.float64)
        qs = np.sort(q, 1)
        v["tie"] = (qs[:, 1] - qs[:, 0]) < TIE
        v["tolset"] = q <= q.min(1, keepdims=True) + TIE
        _CACHE["v"] = v
    return _CACHE["v"]


def subsets(v):
    S = {"all": np.ones(len(v["ep"]), bool), "ttc2": v["ttc"] < 2.0, "ttc1": v["ttc"] < 1.0,
         "imp2": v["t_to_impact"] < 2.0}
    for c in ("none", "fast_movers", "crowd"):
        S[c] = v["cond"] == c
        S[c + "_ttc2"] = (v["cond"] == c) & (v["ttc"] < 2.0)
    return S


def metrics(pred, v):
    out = {}
    agree = pred == v["a_teacher"]
    tol = v["tolset"][np.arange(len(pred)), pred]
    for h in ("sel", "conf", "both"):
        hm = np.ones(len(pred), bool) if h == "both" else v["half"] == h
        for s, m in subsets(v).items():
            mm = hm & m
            out[f"{h}|{s}"] = {"n": int(mm.sum()), "agree": float(agree[mm].mean()) if mm.any() else None,
                               "tol": float(tol[mm].mean()) if mm.any() else None}
    return out


@torch.no_grad()
def predict(ckpt):
    v = load_val()
    net, ck = load_snn_v2(ROOT / ckpt)
    X = v["X_tr"] if ck["in_dim"] == 169 else v["X_sd"]
    assert X.shape[1] == ck["in_dim"]
    torch.set_num_threads(4)
    preds = []
    for i in range(0, len(X), 8192):
        x = torch.from_numpy(X[i:i + 8192])[None].expand(int(ck["tsteps"]), -1, -1).contiguous()
        out, _ = net(x)
        preds.append(out.argmax(-1).numpy())
    return np.concatenate(preds).astype(np.int8)


def ceiling():
    v = load_val()
    res = {"retest": metrics(v["a_retest"].astype(np.int64), v),
           "tie_rate": {k: float(v["tie"][m].mean()) for k, m in subsets(v).items()},
           "n_states": int(len(v["ep"])), "n_episodes": int(len(v["seeds"])),
           "subset_sizes": {k: int(m.sum()) for k, m in subsets(v).items()},
           "driver_t1_frac": float(v["driver"].mean()),
           "episode_outcomes": {c: {"n": int((v["conds"] == c).sum()),
                                    "reached": float(v["reached"][v["conds"] == c].mean()),
                                    "dynamic": float((v["ckind"][v["conds"] == c] == "dynamic").mean())}
                                for c in ("none", "fast_movers", "crowd")}}
    parity = {}
    for n in (0, 1, 2):
        p = predict(f"assets/snn_v2/snn_v2_seed{n}.pt")
        m = v["net"] == n
        parity[n] = {"n": int(m.sum()), "identical": int((p[m] == v["a_snn"][m]).sum())}
    res["parity_frozen_offline_vs_online"] = parity
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT.parent / "ceiling.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: res[k] for k in ("tie_rate", "parity_frozen_offline_vs_online", "subset_sizes")}, indent=1))
    for s in ("all", "ttc2", "ttc1", "imp2"):
        print(s, "retest agree", round(res["retest"][f"both|{s}"]["agree"], 3), "tie", round(res["tie_rate"][s], 3))


def evaluate(ckpts):
    v = load_val()
    OUT.mkdir(parents=True, exist_ok=True)
    for c in ckpts:
        p = predict(c)
        r = {"ckpt": c, "metrics": metrics(p.astype(np.int64), v)}
        (OUT / (Path(c).stem + ("__" + Path(c).parent.name if "m12f" in c else "") + ".json")).write_text(json.dumps(r))
        m = r["metrics"]
        print(f"{c}: all {m['both|all']['agree']:.3f} ttc2 {m['both|ttc2']['agree']:.3f} "
              f"sel-ttc2 {m['sel|ttc2']['agree']:.3f} conf-ttc2 {m['conf|ttc2']['agree']:.3f}", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "ceiling":
        ceiling()
    else:
        evaluate(sys.argv[2:])
