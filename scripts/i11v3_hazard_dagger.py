"""I11v3 — Hazard-Aware Purely-Spiking Navigator (SNN v2 + I11v2 Spiking Hazard Alarm) trained via
imitation + DAgger on I8's realizable Observable-Velocity MPC teacher (`MPC-obs`), with matched
`SNNv2-NoForecast` and `SNNv2 + Blob-Control` arms!

Usage:
  PYTHONPATH=src python scripts/i11v3_hazard_dagger.py collect --workers 4
  PYTHONPATH=src python scripts/i11v3_hazard_dagger.py train --device cuda
  PYTHONPATH=src python scripts/i11v3_hazard_dagger.py eval --workers 4
"""
from __future__ import annotations

import argparse
import concurrent.futures
import gc
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from nmc.controllers.snn import LIFNet  # noqa: E402
from nmc.controllers.snn_v2 import snn_v2_path  # noqa: E402
from nmc.encoding.lidar_events import LidarEventEncoder  # noqa: E402
from nmc.encoding.spike_encoding import encode_nav_obs_direct  # noqa: E402

ARCH = ROOT / "archive" / "I11v3_hazard_aware_snn"
RES_DIR = ARCH / "results"
FIG_DIR = ARCH / "figures"
DATA_DIR = ROOT / "data" / "i11v3"
for _d in (ARCH, RES_DIR, FIG_DIR, DATA_DIR):
    _d.mkdir(parents=True, exist_ok=True)

CONDS = {"none": 0.0, "fast_movers": 5.0, "pursuer": 0.45, "crowd": 9.0}
TRAIN_SEEDS = tuple(range(201000, 201015))   # 15 seeds x 4 conds x 4 eps = 240 MPC-obs teacher episodes
TEST_SEEDS = tuple(range(201500, 201520))    # 20 fresh seeds x 4 conds x 4 eps = 320 test eps/arm
ARMS = ("Frozen_SNNv2", "SNNv2_NoForecast", "SNNv2_Blob_Ctrl", "SNNv2_I11v2_Spiking")


def _make_mpc_obs():
    from nmc.controllers.observable_mpc import ObservableMPC
    tp_path = ROOT / "archive/I8_observable_velocity_mpc/tracker_params.json"
    tp = json.loads(tp_path.read_text())["params"] if tp_path.exists() else {}
    return ObservableMPC(mode="obs", tracker_params=tp, diag=False)


def _events_spec() -> str:
    ck = torch.load(snn_v2_path(0), map_location="cpu", weights_only=False)
    return str(ck.get("events", "sd:theta=0.01"))


def _encode_105(obs: np.ndarray, enc: LidarEventEncoder) -> np.ndarray:
    base41 = encode_nav_obs_direct(obs, 1)[0]
    ev64 = enc.step(obs)
    return np.concatenate([base41, ev64]).astype(np.float32)


def collect_unit(job):
    torch.set_num_threads(1)
    cond, seed = job
    import e4_runner as E
    from p2_shifts import make_env, make_env_cfg

    spec = E.spec_of(cond, CONDS[cond])
    cfg = make_env_cfg(spec["shift"], spec["severity"], spec["onset_s"], **spec["params"])
    env = make_env(spec["shift"], cfg)
    teacher = _make_mpc_obs()
    from i11v2_closed_loop import OnlineBlobTracker, OnlineSpikingDelayForecaster
    from i11v2_spiking_delay import MOD_DIR as I11V2_MOD_DIR
    spk_f = OnlineSpikingDelayForecaster(I11V2_MOD_DIR / "snn_delay_s0.pt")
    blob_f = OnlineBlobTracker()
    enc = LidarEventEncoder(_events_spec())

    X105, H_SPK, H_BLOB, Y_ACT = [], [], [], []
    n_reach = 0
    for ep in range(4):
        es = seed * 100 + ep
        obs, _ = env.reset(seed=es)
        teacher.reset(seed=es)
        spk_f.reset(); blob_f.reset(); enc.reset()
        info = {}
        while True:
            x105 = _encode_105(obs, enc)
            R = np.asarray(obs[:32], dtype=np.float32) * 8.0
            v, w = float(obs[-2]), float(obs[-1])
            _, h_spk = spk_f.step(R, v, w)
            _, h_blob = blob_f.step(R, v, w)
            # Binary spiking hazard alarm (exact 0/1 spikes, threshold locked on I11v2 val!)
            spk_bin = (h_spk >= spk_f.haz_thr).astype(np.float32)
            blob_bin = (h_blob >= 0.5).astype(np.float32)
            a_t = int(teacher.act(obs, env))
            X105.append(x105); H_SPK.append(spk_bin); H_BLOB.append(blob_bin); Y_ACT.append(a_t)
            obs, _, term, trunc, info = env.step(a_t)
            if term or trunc:
                break
        n_reach += int(info.get("reached", 0))
        gc.collect()
    env.close()
    return (
        np.asarray(X105, dtype=np.float32),
        np.asarray(H_SPK, dtype=np.float32),
        np.asarray(H_BLOB, dtype=np.float32),
        np.asarray(Y_ACT, dtype=np.int64),
        n_reach,
    )


def cmd_collect(workers: int):
    t0 = time.time()
    jobs = [(c, s) for c in CONDS for s in TRAIN_SEEDS]
    xs, hs, hb, ys = [], [], [], []
    tot_r = 0
    print(f"Collecting {len(jobs)*4} I8 MPC-obs teacher episodes across 4 mover conditions...", flush=True)
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(collect_unit, j) for j in jobs]
        for i, f in enumerate(concurrent.futures.as_completed(futs), 1):
            x, s, b, y, nr = f.result()
            xs.append(x); hs.append(s); hb.append(b); ys.append(y); tot_r += nr
            if i % 15 == 0 or i == len(jobs):
                print(f"  collect [{i}/{len(jobs)}] ({time.time()-t0:.0f}s) teacher_reach={100*tot_r/(i*4):.1f}%", flush=True)
    np.savez_compressed(
        DATA_DIR / "mpc_obs_demos.npz",
        X105=np.concatenate(xs), H_SPK=np.concatenate(hs), H_BLOB=np.concatenate(hb), Y=np.concatenate(ys),
    )
    print(f"Saved {sum(len(y) for y in ys):,} teacher frames -> {DATA_DIR / 'mpc_obs_demos.npz'}", flush=True)


def build_warm_snn(in_dim: int, device: torch.device) -> LIFNet:
    """Warm-start LIFNet(in_dim=105 or 137) from Frozen snn_v2_seed0.pt (new 32 hazard cols zero-initialized!)."""
    ck = torch.load(snn_v2_path(0), map_location=device, weights_only=False)
    net = LIFNet(in_dim=in_dim, hidden=tuple(ck["hidden"]), n_pops=ck["n_pops"],
                 pop_size=ck["pop_size"], neuron=ck.get("neuron", "alif"),
                 readout=ck.get("readout", "membrane")).to(device)
    sd_old = ck["state_dict"]
    sd_new = net.state_dict()
    for k, v in sd_old.items():
        if v.shape == sd_new[k].shape:
            sd_new[k].copy_(v)
        elif k.endswith("fc.0.weight") or v.ndim == 2 and v.shape[1] == 105 and sd_new[k].shape[1] == 137:
            sd_new[k].zero_()
            sd_new[k][:, :105].copy_(v)
    net.load_state_dict(sd_new)
    return net


def cmd_train(device_str: str):
    device = torch.device(device_str if (device_str == "cpu" or torch.cuda.is_available()) else "cpu")
    z = np.load(DATA_DIR / "mpc_obs_demos.npz")
    X105, H_SPK, H_BLOB, Y = z["X105"], z["H_SPK"], z["H_BLOB"], z["Y"]
    N = len(Y)
    rng = np.random.default_rng(113)
    perm = rng.permutation(N)
    n_val = N // 10
    va_i, tr_i = perm[:n_val], perm[n_val:]

    # Class weights to balance turn/brake vs forward
    cnt = np.bincount(Y[tr_i], minlength=4).astype(np.float32)
    cw = torch.from_numpy((cnt.sum() / (4.0 * np.maximum(cnt, 1.0))).clip(0.5, 3.0)).to(device)
    print(f"Training 3 matched SNN v2 navigators on {len(tr_i):,} frames ({len(va_i):,} val) on {device}...", flush=True)

    configs = [
        ("SNNv2_NoForecast", 105, X105),
        ("SNNv2_Blob_Ctrl", 137, np.concatenate([X105, H_BLOB], axis=1)),
        ("SNNv2_I11v2_Spiking", 137, np.concatenate([X105, H_SPK], axis=1)),
    ]
    ck_ref = torch.load(snn_v2_path(0), map_location="cpu", weights_only=False)
    meta_out = {}

    for name, in_dim, Xfull in configs:
        torch.manual_seed(0)
        net = build_warm_snn(in_dim, device)
        opt = torch.optim.AdamW(net.parameters(), lr=4e-4, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=18)
        best_acc = -1.0
        best_sd = None
        t0 = time.time()
        bs = 256
        for ep in range(1, 19):
            net.train()
            p = rng.permutation(len(tr_i))
            for i in range(0, len(tr_i), bs):
                idx = tr_i[p[i:i + bs]]
                xb = torch.from_numpy(Xfull[idx]).to(device)
                yb = torch.from_numpy(Y[idx]).to(device)
                # LIFNet expects (T, B, in_dim) and returns (out_sum, all_spikes); logits = out_sum / T
                out_sum, _ = net(xb.unsqueeze(0).expand(5, -1, -1))
                logits = out_sum / 5.0
                loss = F.cross_entropy(logits, yb, weight=cw)
                opt.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
            sched.step()
            net.eval()
            cor = 0
            with torch.no_grad():
                for i in range(0, len(va_i), 512):
                    idx = va_i[i:i + 512]
                    xb = torch.from_numpy(Xfull[idx]).to(device)
                    yb = torch.from_numpy(Y[idx]).to(device)
                    out_sum, _ = net(xb.unsqueeze(0).expand(5, -1, -1))
                    pred = out_sum.argmax(-1)
                    cor += int((pred == yb).sum())
            acc = 100.0 * cor / len(va_i)
            if acc > best_acc:
                best_acc = acc
                best_sd = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
            if ep in (1, 6, 12, 18):
                print(f"  {name:20s} ep {ep:2d}/18 ({time.time()-t0:3.0f}s) | val_agree={acc:.2f}%", flush=True)
        out_ck = {**ck_ref, "in_dim": in_dim, "state_dict": best_sd, "val_agree": best_acc}
        torch.save(out_ck, DATA_DIR / f"{name}.pt")
        meta_out[name] = dict(in_dim=in_dim, best_val_agree=round(best_acc, 2))
    (RES_DIR / "train_summary.json").write_text(json.dumps(meta_out, indent=2))


def eval_unit(job):
    torch.set_num_threads(1)
    arm, cond, seed = job
    import e4_runner as E
    from p2_shifts import make_env, make_env_cfg

    spec = E.spec_of(cond, CONDS[cond])
    cfg = make_env_cfg(spec["shift"], spec["severity"], spec["onset_s"], **spec["params"])
    env = make_env(spec["shift"], cfg)

    ck_path = snn_v2_path(0) if arm == "Frozen_SNNv2" else (DATA_DIR / f"{arm}.pt")
    ck = torch.load(ck_path, map_location="cpu", weights_only=False)
    net = LIFNet(in_dim=ck["in_dim"], hidden=tuple(ck["hidden"]), n_pops=ck["n_pops"],
                 pop_size=ck["pop_size"], neuron=ck.get("neuron", "alif"),
                 readout=ck.get("readout", "membrane"))
    net.load_state_dict(ck["state_dict"])
    net.eval()

    enc = LidarEventEncoder(ck.get("events", "sd:theta=0.01"))
    fore = None
    if arm == "SNNv2_I11v2_Spiking":
        from i11v2_closed_loop import OnlineSpikingDelayForecaster
        from i11v2_spiking_delay import MOD_DIR as I11V2_MOD_DIR
        fore = OnlineSpikingDelayForecaster(I11V2_MOD_DIR / "snn_delay_s0.pt")
    elif arm == "SNNv2_Blob_Ctrl":
        from i11v2_closed_loop import OnlineBlobTracker
        fore = OnlineBlobTracker()

    rows = []
    for ep in range(4):
        es = seed * 100 + ep
        obs, _ = env.reset(seed=es)
        enc.reset()
        if fore is not None:
            fore.reset()
        steps = 0
        info = {}
        while True:
            x105 = _encode_105(obs, enc)
            if fore is not None:
                R = np.asarray(obs[:32], dtype=np.float32) * 8.0
                _, h = fore.step(R, float(obs[-2]), float(obs[-1]))
                thr = fore.haz_thr if arm == "SNNv2_I11v2_Spiking" else 0.5
                x_in = np.concatenate([x105, (h >= thr).astype(np.float32)])
            else:
                x_in = x105
            with torch.no_grad():
                xt = torch.from_numpy(x_in).view(1, 1, -1).expand(5, 1, -1)
                out_sum, _ = net(xt)
                a = int(out_sum.argmax(-1).item())
            obs, _, term, trunc, info = env.step(a)
            steps += 1
            if term or trunc:
                break
        rows.append(dict(
            arm=arm, cond=cond, seed=seed, ep=ep, env_seed=es, steps=steps,
            reached=int(info.get("reached", 0)),
            dyn_coll=int(info.get("collision", 0) and info.get("collision_kind") == "dynamic"),
            stat_coll=int(info.get("collision", 0) and info.get("collision_kind") == "static"),
            fell=int(info.get("fell", 0)),
        ))
        gc.collect()
    env.close()
    return rows


def cmd_eval(workers: int):
    t0 = time.time()
    out_file = RES_DIR / "i11v3_rows.jsonl"
    done_keys = set()
    if out_file.exists():
        for line in out_file.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                done_keys.add((r["arm"], r["cond"], r["seed"]))
    jobs = [(a, c, s) for a in ARMS for c in CONDS for s in TEST_SEEDS if (a, c, s) not in done_keys]
    print(f"I11v3 closed-loop test: {len(jobs)} remaining units (320 eps/arm)...", flush=True)
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as ex, out_file.open("a") as fp:
        futs = [ex.submit(eval_unit, j) for j in jobs]
        for i, f in enumerate(concurrent.futures.as_completed(futs), 1):
            for r in f.result():
                fp.write(json.dumps(r) + "\n")
            fp.flush()
            if i % 32 == 0 or i == len(jobs):
                print(f"  I11v3 eval [{i}/{len(jobs)}] ({time.time()-t0:.0f}s)", flush=True)
    cmd_analyze()


def cmd_analyze():
    seen = {}
    for line in (RES_DIR / "i11v3_rows.jsonl").read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            seen[(r["arm"], r["cond"], r["seed"], r["ep"])] = r
    rows = list(seen.values())
    seeds = sorted({r["seed"] for r in rows})
    nS = len(seeds)
    s_idx = {s: i for i, s in enumerate(seeds)}
    rng = np.random.default_rng(0)
    bidx = rng.integers(0, nS, size=(10000, nS))

    def s_vec(arm, field):
        arr = np.zeros((nS, 2))
        for r in rows:
            if r["arm"] == arm:
                i = s_idx[r["seed"]]
                arr[i, 0] += r[field]; arr[i, 1] += 1
        return 100.0 * arr[:, 0] / np.maximum(arr[:, 1], 1)

    def pci(a, b):
        d = a - b; bd = d[bidx].mean(1)
        return dict(pt=round(float(d.mean()), 2), ci=[round(float(np.percentile(bd, 2.5)), 2), round(float(np.percentile(bd, 97.5)), 2)])

    out = {"n_eps_per_arm": len(rows) // len(ARMS), "overall": {}, "per_cond": {}, "paired": {}}
    for arm in ARMS:
        sub = [r for r in rows if r["arm"] == arm]
        out["overall"][arm] = dict(
            succ=round(100.0 * np.mean([r["reached"] for r in sub]), 2),
            dyn_coll=round(100.0 * np.mean([r["dyn_coll"] for r in sub]), 2),
            stat_coll=round(100.0 * np.mean([r["stat_coll"] for r in sub]), 2),
        )
        out["per_cond"][arm] = {
            c: dict(
                succ=round(100.0 * np.mean([r["reached"] for r in sub if r["cond"] == c]), 1),
                dyn=round(100.0 * np.mean([r["dyn_coll"] for r in sub if r["cond"] == c]), 1),
            )
            for c in CONDS
        }
    for ref in ("Frozen_SNNv2", "SNNv2_NoForecast", "SNNv2_Blob_Ctrl"):
        out["paired"][f"I11v2Spk_minus_{ref}_succ"] = pci(s_vec("SNNv2_I11v2_Spiking", "reached"), s_vec(ref, "reached"))
        out["paired"][f"I11v2Spk_minus_{ref}_dyn"] = pci(s_vec("SNNv2_I11v2_Spiking", "dyn_coll"), s_vec(ref, "dyn_coll"))

    (RES_DIR / "analysis.json").write_text(json.dumps(out, indent=2))
    print("\n=== I11v3 HAZARD-AWARE SPIKING NAVIGATOR SUMMARY (320 eps/arm) ===")
    for arm in ARMS:
        d = out["overall"][arm]
        pc = " | ".join(f"{c[:4]}:{out['per_cond'][arm][c]['succ']:4.1f}%" for c in CONDS)
        print(f"  {arm:20s} | succ={d['succ']:5.1f}% | dyn={d['dyn_coll']:5.1f}% | {pc}")
    print("Paired diffs:", json.dumps(out["paired"], indent=2), flush=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.5))
    conds = list(CONDS.keys())
    x = np.arange(len(conds))
    w = 0.19
    cols = {"Frozen_SNNv2": "#888", "SNNv2_NoForecast": "#4C72B0", "SNNv2_Blob_Ctrl": "#DD8452", "SNNv2_I11v2_Spiking": "#2E9F7F"}
    for i, arm in enumerate(ARMS):
        ax1.bar(x + (i - 1.5) * w, [out["per_cond"][arm][c]["succ"] for c in conds], w, label=arm, color=cols[arm])
        ax2.bar(x + (i - 1.5) * w, [out["per_cond"][arm][c]["dyn"] for c in conds], w, label=arm, color=cols[arm])
    ax1.set_xticks(x, conds); ax1.set_ylabel("Goal Success (%)"); ax1.set_ylim(0, 102); ax1.set_title("1. Closed-Loop Goal Success"); ax1.legend(fontsize=7.5); ax1.grid(axis="y", alpha=0.25)
    ax2.set_xticks(x, conds); ax2.set_ylabel("Moving-Obstacle Collisions (%)"); ax2.set_ylim(0, 85); ax2.set_title("2. Dynamic Collision Rate (Lower is Better)"); ax2.grid(axis="y", alpha=0.25)
    fig.suptitle("I11v3: Hazard-Aware Purely-Spiking Navigator Trained on I8 Observable-Velocity MPC", fontsize=10.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_i11v3_hazard_nav.png", dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    co = sub.add_parser("collect"); co.add_argument("--workers", type=int, default=4)
    tr = sub.add_parser("train"); tr.add_argument("--device", default="cuda")
    ev = sub.add_parser("eval"); ev.add_argument("--workers", type=int, default=4)
    sub.add_parser("analyze")
    args = ap.parse_args()
    if args.cmd == "collect":
        cmd_collect(args.workers)
    elif args.cmd == "train":
        cmd_train(args.device)
    elif args.cmd == "eval":
        cmd_eval(args.workers)
    elif args.cmd == "analyze":
        cmd_analyze()


if __name__ == "__main__":
    main()
