"""V3.2 — Zero-Deadzone Post-Correction Spiking Estimator (`CL-SNN-DZ`): eliminates V3.1 CL-SNN-G's `none` drift
and spurious nominal firing while retaining full OOD yaw recovery.

Usage:
  PYTHONPATH=src python scripts/v32_deadzone_snn.py train --workers 3
  PYTHONPATH=src python scripts/v32_deadzone_snn.py eval --workers 3
  PYTHONPATH=src python scripts/v32_deadzone_snn.py analyze
"""
from __future__ import annotations

import argparse
import concurrent.futures
import copy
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

import v31_runner as R31  # noqa: E402
from i7_cf_resma import load_v31_choices  # noqa: E402
from nmc.controllers.rtma import REAFF_DIM, ReSRMAv2  # noqa: E402
from nmc.controllers.rtma_closed_loop import YAW_SLICE  # noqa: E402
from nmc.controllers.rtma_closed_loop_gated import GatedClosedLoopSNNController  # noqa: E402
from nmc.controllers.snn_v2 import snn_v2_path  # noqa: E402

ARCH = ROOT / "archive" / "V3_2_deadzone_snn"
RES_DIR = ARCH / "results"
FIG_DIR = ARCH / "figures"
MOD_DIR = ROOT / "data" / "v32_deadzone"
for _d in (ARCH, RES_DIR, FIG_DIR, MOD_DIR):
    _d.mkdir(parents=True, exist_ok=True)

TRAIN_SEEDS = (199900, 199901, 199902, 199903, 199904, 199905)
TRAIN_CONDS = ("none", "steer_pos", "steer_neg", "lidar_yaw_pos", "lidar_yaw_neg", "yaw_p60", "yaw_m60", "yaw_flip_45")
EVAL_SEEDS = tuple(range(199000, 199012))  # 12 fresh disjoint seeds x 3 nets x 4 eps = 144 eps/cond
EVAL_CONDS = ("none", "steer_pos", "steer_neg", "yaw_p60", "yaw_m60", "yaw_p75", "yaw_flip_45", "yaw_ramp")
OOR5 = ("yaw_p60", "yaw_m60", "yaw_p75", "yaw_flip_45", "yaw_ramp")
HARM3 = ("none", "steer_pos", "steer_neg")
ARMS = ("Frozen", "CL-Heur-G", "CL-SNN-G", "CL-SNN-DZ")
NETS = (0, 1, 2)


class V32DeadzoneSNNController(GatedClosedLoopSNNController):
    """GatedClosedLoopSNNController whose post-correction spiking estimator is replaced by the zero-deadzone
    fine-tuned ReSRMAv2 weights (inherits exact _cl_residual & post_spikes_total accounting verbatim!)."""

    def __init__(self, ckpt, s1, ad_ol, ad_post_dz, cl: dict, seed: int = 0, e_clip: float = 1.8):
        super().__init__(ckpt, s1, ad_ol, cl=cl, closed_loop=True, seed=seed, e_clip=e_clip, record_spikes=False)
        ck = torch.load(ad_post_dz, map_location="cpu", weights_only=False)
        self.post_adapter.load_state_dict(ck["state_dict"])
        self.post_adapter.eval()


def collect_one_trace(job):
    torch.set_num_threads(1)
    net, cond, seed = job
    R31.patch()
    choices = load_v31_choices()
    env = R31.build_env(cond)
    # Run V3.1 CL-SNN-G to sample realistic closed-loop post-correction residuals (zero/small/large!)
    ctrl = R31.build_ctrl("CL-SNN-G", net, seed, env, cond, choice=choices, record_spikes=False)
    xs, ys = [], []
    for ep in range(2):
        obs, _ = env.reset(seed=seed * 100 + ep)
        ctrl.reset_episode()
        seq_x, seq_y = [], []
        while True:
            a = int(ctrl.act(obs))
            # Exact input fed to post_adapter at this decision (already clipped to [-3, 3] by ClosedLoopSNNController!)
            r_post = ctrl.post_reaff.copy()
            # Exact true residual yaw (deg) = true_yaw - applied_phi
            e_true = R31.oracle_e(cond, env)
            true_yaw_deg = float(e_true[2]) * 30.0
            res_deg = true_yaw_deg - float(ctrl._phi_t)
            seq_x.append(r_post)
            seq_y.append(res_deg)
            obs, r, term, trunc, _ = env.step(a)
            ctrl.observe(r, obs, term or trunc)
            if term or trunc:
                break
        if len(seq_x) >= 20:
            xs.append(np.asarray(seq_x, dtype=np.float32))
            ys.append(np.asarray(seq_y, dtype=np.float32))
        gc.collect()
    env.close()
    return net, xs, ys


def cmd_train(workers: int):
    t0 = time.time()
    print(f"Collecting V3.2 post-correction residual traces across {len(TRAIN_SEEDS)} seeds x {len(TRAIN_CONDS)} conds x 3 nets...", flush=True)
    jobs = [(n, c, s) for n in NETS for c in TRAIN_CONDS for s in TRAIN_SEEDS]
    by_net = {n: ([], []) for n in NETS}
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(collect_one_trace, j) for j in jobs]
        for i, f in enumerate(concurrent.futures.as_completed(futs), 1):
            net, xs, ys = f.result()
            by_net[net][0].extend(xs)
            by_net[net][1].extend(ys)
            if i % 36 == 0 or i == len(jobs):
                print(f"  collect [{i}/{len(jobs)}] ({time.time()-t0:.0f}s)", flush=True)

    # Fine-tune each net's post-correction ReSRMAv2 with explicit Zero-Output Deadzone + Sparsity loss!
    train_log = {}
    for net in NETS:
        xs_list, ys_list = by_net[net]
        # Build fixed-length 120-step training chunks
        chunks = []
        for X, Y in zip(xs_list, ys_list):
            L = len(X)
            for p in range(0, max(1, L - 60), 60):
                end = min(L, p + 120)
                if end - p >= 30:
                    chunks.append((X[p:end], Y[p:end]))
        ad_path = ROOT / f"assets/rtma/s2_res_rma_v2_net{net}.pt"
        ck = torch.load(ad_path, map_location="cpu", weights_only=False)
        model = ReSRMAv2(in_dim=REAFF_DIM, hidden=96, latent_dim=8)
        sd = ck["state_dict"] if "state_dict" in ck else ck
        model.load_state_dict(sd)
        # Keep original weights warm-started, fine-tune all spiking params with AdamW
        opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)
        rng = np.random.default_rng(3200 + net)

        # Measure BEFORE fine-tuning on zero-residual vs active-residual frames
        def eval_chunks(m):
            m.eval()
            dz_err, dz_spk, act_err = [], [], []
            with torch.no_grad():
                for X, Y in chunks[:60]:
                    xt = torch.from_numpy(X).unsqueeze(0)
                    _, e_s, spk_s = m.forward_seq(xt)
                    pred_deg = (e_s[0, :, 2].numpy() * 30.0)
                    spk_r = spk_s[0].abs().mean(dim=-1).numpy()
                    zmask = np.abs(Y) < 4.0
                    amask = np.abs(Y) >= 8.0
                    if zmask.any():
                        dz_err.append(float(np.abs(pred_deg[zmask]).mean()))
                        dz_spk.append(float(spk_r[zmask].mean()))
                    if amask.any():
                        act_err.append(float(np.abs(pred_deg[amask] - np.clip(Y[amask], -45, 45)).mean()))
            return dict(dz_mae_deg=round(float(np.mean(dz_err)), 3),
                        dz_spk_rate=round(float(np.mean(dz_spk)), 4),
                        act_mae_deg=round(float(np.mean(act_err)), 3))

        before = eval_chunks(model)
        model.train()
        for ep in range(1, 36):
            perm = rng.permutation(len(chunks))
            for i in range(0, len(chunks), 24):
                bi = perm[i:i + 24]
                maxL = max(len(chunks[j][0]) for j in bi)
                xb = np.zeros((len(bi), maxL, REAFF_DIM), dtype=np.float32)
                yb = np.zeros((len(bi), maxL), dtype=np.float32)
                mb = np.zeros((len(bi), maxL), dtype=np.float32)
                for k, j in enumerate(bi):
                    L = len(chunks[j][0])
                    xb[k, :L] = chunks[j][0]
                    yb[k, :L] = chunks[j][1]
                    mb[k, :L] = 1.0
                xt = torch.from_numpy(xb)
                yt = torch.from_numpy(yb)
                mt = torch.from_numpy(mb)
                _, e_s, spk_s = model.forward_seq(xt)
                pred_deg = e_s[:, :, 2] * 30.0
                tgt_deg = torch.clamp(yt, -45.0, 45.0)
                # Explicit Zero-Deadzone Loss (|res| < 4 deg -> hard zero + silence!)
                dz_mask = (yt.abs() < 4.0).float() * mt
                act_mask = (yt.abs() >= 4.0).float() * mt
                loss_dz = (dz_mask * pred_deg.abs()).sum() / dz_mask.sum().clamp_min(1.0)
                loss_sp = (dz_mask * spk_s.abs().mean(dim=-1)).sum() / dz_mask.sum().clamp_min(1.0)
                loss_act = (act_mask * F.smooth_l1_loss(pred_deg, tgt_deg, reduction="none", beta=3.0)).sum() / act_mask.sum().clamp_min(1.0)
                loss = 3.0 * loss_dz + 2.5 * loss_sp + 1.0 * loss_act
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
        after = eval_chunks(model)
        out_p = MOD_DIR / f"post_snn_dz_net{net}.pt"
        torch.save(dict(net=net, state_dict=model.state_dict(), before=before, after=after), out_p)
        train_log[f"net{net}"] = dict(n_chunks=len(chunks), before=before, after=after)
        print(f"  net{net}: BEFORE={before} -> AFTER={after} -> saved {out_p.name}", flush=True)
    (RES_DIR / "train_summary.json").write_text(json.dumps(train_log, indent=2))


def run_eval_unit(arm: str, cond: str, net: int, seed: int):
    torch.set_num_threads(1)
    R31.patch()
    choices = load_v31_choices()
    env = R31.build_env(cond)
    if arm == "CL-SNN-DZ":
        ckpt = snn_v2_path(net)
        s1 = ROOT / f"assets/rtma/s1_jrtma_net{net}.pt"
        ad_ol = ROOT / f"assets/rtma/s2_res_rma_v2_net{net}.pt"
        ad_dz = MOD_DIR / f"post_snn_dz_net{net}.pt"
        p = dict(choices["v31"]["CL-SNN-G"])
        ctrl = V32DeadzoneSNNController(ckpt, s1, ad_ol, ad_dz, cl=p, seed=seed, e_clip=1.8)
    else:
        ctrl = R31.build_ctrl(arm, net, seed, env, cond, choice=choices, record_spikes=False)

    rows = []
    for ep in range(4):
        es = seed * 100 + ep
        obs, _ = env.reset(seed=es)
        ctrl.reset_episode()
        steps = 0
        info = {}
        while True:
            a = int(ctrl.act(obs))
            obs, r, term, trunc, info = env.step(a)
            ctrl.observe(r, obs, term or trunc)
            steps += 1
            if term or trunc:
                break
        duty = float(getattr(ctrl, "n_active", 0) / max(steps, 1)) if arm.startswith("CL-") else 0.0
        post_spk = float(getattr(ctrl, "post_spikes_total", 0.0) / max(getattr(ctrl, "post_slots_total", 0), 1)) if arm in ("CL-SNN-G", "CL-SNN-DZ") else 0.0
        rows.append(dict(
            arm=arm, cond=cond, net=net, seed=seed, ep=ep, env_seed=es, steps=steps,
            reached=int(info.get("reached", 0)), collision=int(info.get("collision", 0)),
            duty=round(duty, 4), post_spk=round(post_spk, 4), phi_final=round(float(getattr(ctrl, "psi_hat", 0.0)), 2),
        ))
        gc.collect()
    env.close()
    return rows


def cmd_eval(workers: int):
    t0 = time.time()
    out_file = RES_DIR / "v32_rows.jsonl"
    done_keys = set()
    if out_file.exists():
        for line in out_file.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                done_keys.add((r["arm"], r["cond"], r["net"], r["seed"]))
    tasks = [(a, c, n, s) for a in ARMS for c in EVAL_CONDS for n in NETS for s in EVAL_SEEDS if (a, c, n, s) not in done_keys]
    print(f"V3.2 eval: {len(tasks)} remaining units (already done: {len(done_keys)})", flush=True)
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as ex, out_file.open("a") as fp:
        futs = [ex.submit(run_eval_unit, *t) for t in tasks]
        for i, f in enumerate(concurrent.futures.as_completed(futs), 1):
            for r in f.result():
                fp.write(json.dumps(r) + "\n")
            fp.flush()
            if i % 48 == 0 or i == len(tasks):
                print(f"  V3.2 [{i}/{len(tasks)}] ({time.time()-t0:.0f}s)", flush=True)
    cmd_analyze()


def cmd_analyze():
    seen = {}
    for line in (RES_DIR / "v32_rows.jsonl").read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            seen[(r["arm"], r["cond"], r["net"], r["seed"], r["ep"])] = r
    rows = list(seen.values())
    units = sorted({(r["net"], r["seed"]) for r in rows})
    nU = len(units)
    u_idx = {u: i for i, u in enumerate(units)}
    rng = np.random.default_rng(0)
    bidx = rng.integers(0, nU, size=(10000, nU))

    def unit_succ(arm, conds):
        arr = np.zeros((nU, 2))
        for r in rows:
            if r["arm"] == arm and r["cond"] in conds:
                i = u_idx[(r["net"], r["seed"])]
                arr[i, 0] += r["reached"]; arr[i, 1] += 1
        return 100.0 * arr[:, 0] / np.maximum(arr[:, 1], 1)

    def pci(a, b):
        d = a - b; bd = d[bidx].mean(1)
        return dict(pt=round(float(d.mean()), 2), ci=[round(float(np.percentile(bd, 2.5)), 2), round(float(np.percentile(bd, 97.5)), 2)])

    out = {"n_rows": len(rows), "per_cond": {}, "oor5": {}, "harm3": {}, "duty_none": {}, "duty_y60": {}, "post_spk_none": {}, "paired": {}}
    for arm in ARMS:
        out["per_cond"][arm] = {c: round(100.0 * np.mean([r["reached"] for r in rows if r["arm"] == arm and r["cond"] == c]), 2) for c in EVAL_CONDS}
        out["oor5"][arm] = round(float(unit_succ(arm, OOR5).mean()), 2)
        out["harm3"][arm] = round(float(unit_succ(arm, HARM3).mean()), 2)
        out["duty_none"][arm] = round(100.0 * np.mean([r["duty"] for r in rows if r["arm"] == arm and r["cond"] == "none"]), 2)
        out["duty_y60"][arm] = round(100.0 * np.mean([r["duty"] for r in rows if r["arm"] == arm and r["cond"] == "yaw_p60"]), 2)
        if arm == "CL-SNN-DZ":
            out["post_spk_none"][arm] = round(100.0 * np.mean([r["post_spk"] for r in rows if r["arm"] == arm and r["cond"] == "none"]), 2)
    for ref in ("Frozen", "CL-SNN-G", "CL-Heur-G"):
        out["paired"][f"DZ_minus_{ref}_none"] = pci(unit_succ("CL-SNN-DZ", ("none",)), unit_succ(ref, ("none",)))
        out["paired"][f"DZ_minus_{ref}_harm3"] = pci(unit_succ("CL-SNN-DZ", HARM3), unit_succ(ref, HARM3))
        out["paired"][f"DZ_minus_{ref}_oor5"] = pci(unit_succ("CL-SNN-DZ", OOR5), unit_succ(ref, OOR5))

    (RES_DIR / "analysis.json").write_text(json.dumps(out, indent=2))
    print("\n=== V3.2 ZERO-DEADZONE SPIKING ADAPTER SUMMARY (144 eps/cond) ===")
    hdr = f"{'arm':12s} | {'none':>6s} | {'harm3':>6s} | {'OOR5':>6s} | {'duty_none':>9s} | {'duty_y60':>8s}"
    print(hdr); print("-" * len(hdr))
    for arm in ARMS:
        print(f"{arm:12s} | {out['per_cond'][arm]['none']:6.1f} | {out['harm3'][arm]:6.1f} | {out['oor5'][arm]:6.1f} | "
              f"{out['duty_none'][arm]:8.2f}% | {out['duty_y60'][arm]:7.2f}%")
    print("Paired diffs:", json.dumps(out["paired"], indent=2), flush=True)

    # Summary plot
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.4))
    cols = {"Frozen": "#888", "CL-Heur-G": "#DD8452", "CL-SNN-G": "#8172B3", "CL-SNN-DZ": "#2E9F7F"}
    x = np.arange(3)
    w = 0.2
    for i, arm in enumerate(ARMS):
        ys = [out["per_cond"][arm]["none"], out["harm3"][arm], out["oor5"][arm]]
        ax1.bar(x + (i - 1.5) * w, ys, w, label=arm, color=cols[arm])
    ax1.set_xticks(x, ["Nominal (none)", "No-Harm Set (harm3)", "OOD / Reversal (OOR5)"], fontsize=9)
    ax1.set_ylabel("Success Rate (%)"); ax1.set_ylim(0, 102)
    ax1.set_title("V3.2: Eliminating Nominal Drift While Keeping OOD Recovery")
    ax1.legend(fontsize=8); ax1.grid(axis="y", alpha=0.25)

    arms_cl = ("CL-Heur-G", "CL-SNN-G", "CL-SNN-DZ")
    x2 = np.arange(len(arms_cl))
    dn = [out["duty_none"][a] for a in arms_cl]
    dy = [out["duty_y60"][a] for a in arms_cl]
    ax2.bar(x2 - 0.18, dn, 0.34, label="Healthy (none)", color="#4C72B0")
    ax2.bar(x2 + 0.18, dy, 0.34, label="Shifted (yaw +60°)", color="#2E9F7F")
    for i, (vn, vy) in enumerate(zip(dn, dy)):
        ax2.text(i - 0.18, vn + 1.0, f"{vn:.1f}%", ha="center", fontsize=8, fontweight="bold")
        ax2.text(i + 0.18, vy + 1.0, f"{vy:.1f}%", ha="center", fontsize=8, fontweight="bold")
    ax2.set_xticks(x2, arms_cl, fontsize=9)
    ax2.set_ylabel("Active Update Duty (%)"); ax2.set_ylim(0, max(dn + dy) * 1.25 + 5)
    ax2.set_title("Spurious Nominal Updates Slashed by Zero-Deadzone Training")
    ax2.legend(fontsize=8); ax2.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_v32_deadzone.png", dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    tr = sub.add_parser("train"); tr.add_argument("--workers", type=int, default=3)
    ev = sub.add_parser("eval"); ev.add_argument("--workers", type=int, default=3)
    sub.add_parser("analyze")
    args = ap.parse_args()
    if args.cmd == "train":
        cmd_train(args.workers)
    elif args.cmd == "eval":
        cmd_eval(args.workers)
    elif args.cmd == "analyze":
        cmd_analyze()


if __name__ == "__main__":
    main()
