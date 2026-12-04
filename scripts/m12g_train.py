"""M12g: consistent labels + early stopping (archive/M12g_label_consistency, pre-registered grid).

Data = M12f's cached dataset build per (input, seed) (data/m12f/cache/<inp>_seed<s>_r23.npz = scripts/t2_data.build of
T2 rounds 0-9 + M12p round 1200 + the 12 M12p student-driven rounds, unchanged code). Cells:
  D1      rounds 0-9 + 1200 only (teacher-driven mover data; no DAgger rounds)
  D2-L0   + the 12 student-driven rounds with their ORIGINAL M12p labels
  D2-La   + the same states with consistent labels (a): T1 re-planned with its state following the executed action
          (data/m12p/round<rid+2000>.npz, scripts/m12g_relabel.py)
  D2-Lb   + averaged labels (b): q = mean of 3 consistent re-plans (round<rid+3000>)
The student-round observations are identical across L0 / La / Lb, so their input rows are reused and only the labels
(soft labels at T = 0.5 from q, hard label) are replaced, in the same row order (asserted).
Early stopping: 10 % of the EPISODES of every mover-world round in the cell (1200 [+ student rounds]) are held out
(rng seed 777 + s); after each epoch, hard agreement with the cell's own labels on the held-out rows; the best of
epochs 1-8 is saved (cosine lr 2e-4 -> 0 over 8 epochs, batch 512, KL + 0.1 CE, no weighting, warm start SNN v2 /
zero-init trace). The fixed validation set (data/m12f/valset.npz) is never touched by training or stopping.

  python scripts/m12g_train.py --seed 0 --input sd --cells all --out-dir assets/m12g
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

import t2_data  # noqa: E402
import t2_train_snn_seq as T2  # noqa: E402
from nmc.controllers.snn import LIFNet  # noqa: E402

D12P = ROOT / "data/m12p"
STUDENT = [1200 + 10 * (1 + 3 * ai + s) + k for ai in (0, 1) for s in (0, 1, 2) for k in (1, 2)]
CELLS = ["D1", "D2-L0", "D2-La", "D2-Lb"]
OFF = {"D2-La": 2000, "D2-Lb": 3000}
EPOCHS, LR, BATCH = 8, 2e-4, 512


def ep_rows(rid):
    return np.load(D12P / f"round{rid}.npz", allow_pickle=True)["ep"]


def cell_data(cell, X, yh, ys, R, seed):
    keep = R <= 1200 if cell == "D1" else np.ones(len(R), bool)
    yh, ys = yh.copy(), ys.copy()
    if cell in OFF:
        for rid in STUDENT:
            m = np.flatnonzero(R == rid)
            d = np.load(D12P / f"round{rid + OFF[cell]}.npz", allow_pickle=True)
            assert len(m) == len(d["q"]) and int(d["source_round"]) == rid
            ys[m] = t2_data.soft_labels(d["q"], 0.5)
            yh[m] = d["a_teacher"].astype(yh.dtype)
    rng = np.random.default_rng(777 + seed)
    hold = np.zeros(len(R), bool)
    for rid in [1200] + ([] if cell == "D1" else STUDENT):
        m = np.flatnonzero(R == rid)
        ep = ep_rows(rid)
        assert len(m) == len(ep), (rid, len(m), len(ep))
        n_ep = int(ep.max()) + 1
        h = rng.choice(n_ep, max(1, n_ep // 10), replace=False)
        hold[m[np.isin(ep, h)]] = True
    return keep & ~hold, keep & hold, yh, ys


@torch.no_grad()
def agree(net, X_g, idx, yh_g):
    net.eval()
    ok = 0
    for i in range(0, len(idx), 8192):
        ii = idx[i:i + 8192]
        lg, _, _ = T2.run_windows(net, X_g, ii[:, None], 5, True, False)
        ok += int((lg[:, 0].argmax(-1) == yh_g[ii]).sum())
    return ok / max(1, len(idx))


def train_cell(cell, X_g, yh_np, ys_np, tr, ho, init_sd, in_dim, seed, dev):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    yh_g = torch.from_numpy(yh_np).to(dev)
    ys_g = torch.from_numpy(ys_np).to(dev)
    tr_idx = torch.as_tensor(np.flatnonzero(tr), device=dev)
    ho_idx = torch.as_tensor(np.flatnonzero(ho), device=dev)
    net = LIFNet(in_dim=in_dim, hidden=(512, 512), n_pops=4, pop_size=16, neuron="alif", readout="membrane").to(dev)
    net.load_state_dict(init_sd)
    opt = torch.optim.Adam(net.parameters(), lr=LR)
    hist = [{"epoch": 0, "holdout_agree": agree(net, X_g, ho_idx, yh_g), "loss": None}]
    best = (-1.0, 0, None)
    N, steps, t0 = len(tr_idx), math.ceil(len(tr_idx) / BATCH), time.time()
    for ep in range(1, EPOCHS + 1):
        net.train()
        perm = tr_idx[torch.as_tensor(rng.permutation(N), device=dev)]
        tot = 0.0
        for k in range(steps):
            for pg in opt.param_groups:
                pg["lr"] = LR * 0.5 * (1 + math.cos(math.pi * ((ep - 1) + k / steps) / EPOCHS))
            ii = perm[k * BATCH:(k + 1) * BATCH]
            lg = T2.run_windows(net, X_g, ii[:, None], 5, True, False)[0][:, 0]
            loss = F.kl_div(F.log_softmax(lg, -1), ys_g[ii], reduction="batchmean") + 0.1 * F.cross_entropy(lg, yh_g[ii])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            tot += float(loss)
        ha = agree(net, X_g, ho_idx, yh_g)
        hist.append({"epoch": ep, "holdout_agree": ha, "loss": tot / steps, "time": time.time() - t0})
        print(f"  {cell} epoch {ep}: loss {tot / steps:.4f} holdout {ha:.4f} [{time.time() - t0:.0f}s]", flush=True)
        if ha > best[0]:
            best = (ha, ep, {k: v.detach().cpu().clone() for k, v in net.state_dict().items()})
    return best, hist


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--input", choices=["sd", "trace"], required=True)
    ap.add_argument("--cells", default="all")
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args()
    torch.set_num_threads(1)
    T2.FUSED, T2.ENCODING = True, "direct"
    T2.GRAD_OPTS.update(cut=False, detach_reset=True, carry_adapt=True)
    dev = torch.device("cuda")
    trace = a.input == "trace"
    init = f"assets/m12p/init_motion_seed{a.seed}.pt" if trace else f"assets/snn_v2/snn_v2_seed{a.seed}.pt"
    ick = torch.load(ROOT / init, weights_only=False)
    in_dim = 169 if trace else 105
    z = np.load(ROOT / f"data/m12f/cache/{a.input}_seed{a.seed}_r23.npz")
    X, yh, ys, R = z["X"], z["yh"], z["ys"], z["R"]
    assert X.shape[1] == 37 + (128 if trace else 64)
    X_g = torch.from_numpy(X).to(dev)
    od = ROOT / a.out_dir
    od.mkdir(parents=True, exist_ok=True)
    for cell in (CELLS if a.cells == "all" else a.cells.split(",")):
        tr, ho, yh_c, ys_c = cell_data(cell, X, yh, ys, R, a.seed)
        print(f"{a.input} seed {a.seed} {cell}: train {int(tr.sum())} holdout {int(ho.sum())}", flush=True)
        (ha, ep, sd), hist = train_cell(cell, X_g, yh_c, ys_c, tr, ho, ick["state_dict"], in_dim, a.seed, dev)
        out = od / f"{a.input}_{cell}_seed{a.seed}.pt"
        ck = {k: v for k, v in ick.items() if k not in ("state_dict", "hist", "m12p", "m12p_init")}
        ck.update(state_dict=sd, in_dim=in_dim, events=ick["events"], carry=False, encoding="direct",
                  readout="membrane", tsteps=5,
                  m12g={"cell": cell, "input": a.input, "seed": a.seed, "init": init, "selected_epoch": ep,
                        "holdout_agree": ha, "hist": hist,
                        "trainer_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()})
        torch.save(ck, out)
        print(json.dumps({"out": str(out.relative_to(ROOT)), "selected_epoch": ep, "holdout_agree": ha}), flush=True)


if __name__ == "__main__":
    main()
