"""I7 — Climbing-Fiber Error-Gated Local Plasticity (`CF-Re-SMA v3`) vs. Frozen, OL-SNN, V3.1 CL-SNN-G, and CL-Heur-G.

Additive script: imports V3 / V3.1 runners & controllers unchanged; defines CFReSMAController as an additive subclass.

Usage:
  PYTHONPATH=src python scripts/i7_cf_resma.py selftest
  PYTHONPATH=src python scripts/i7_cf_resma.py run --workers 4
  PYTHONPATH=src python scripts/i7_cf_resma.py analyze
"""
from __future__ import annotations

import argparse
import concurrent.futures
import gc
import hashlib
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

import v3_runner as R  # noqa: E402
import v31_runner as R31  # noqa: E402
from nmc.controllers.rtma import PRIV_SCALES  # noqa: E402
from nmc.controllers.rtma_closed_loop import applied_phi  # noqa: E402
from nmc.controllers.rtma_closed_loop_gated import GatedClosedLoopSNNController  # noqa: E402
from nmc.controllers.snn_v2 import snn_v2_path  # noqa: E402

ARCH = ROOT / "archive" / "I7_cf_resma"
RES_DIR = ARCH / "results"
FIG_DIR = ARCH / "figures"
for _d in (ARCH, RES_DIR, FIG_DIR):
    _d.mkdir(parents=True, exist_ok=True)

CONDS = ("none", "yaw_p60", "yaw_m60", "yaw_p75", "yaw_flip_45", "yaw_ramp")
OOR5 = ("yaw_p60", "yaw_m60", "yaw_p75", "yaw_flip_45", "yaw_ramp")
ARMS = ("Frozen", "ReS-RMA-v2", "CL-Heur-G", "CL-SNN-G", "CF-Re-SMA")
NETS = (0, 1, 2)
SEEDS = tuple(range(198000, 198012))  # 12 fresh disjoint seeds x 3 nets x 4 eps = 144 eps/cond = 864 eps/arm


class CFReSMAController(GatedClosedLoopSNNController):
    """Climbing-Fiber Error-Gated Local Plasticity (`CF-Re-SMA`):
    H=64 spiking cerebellar granule-cell ALIF layer -> 64 local plastic synapses W_pf -> applied yaw correction.
    Post-correction prediction error delta_PC acts as the climbing-fiber 3rd factor gating W_pf updates
    (exact auto-braking: delta_PC == 0 => 0 synaptic writes!).
    """

    def __init__(self, ckpt, s1, ad, cl: dict, seed: int = 0, e_clip: float = 1.8, h_gran: int = 64):
        self.h_gran = int(h_gran)
        # Fixed mossy-fiber -> granule-cell sparse spiking projection (seeded deterministically)
        rng = np.random.default_rng(777 + int(seed))
        self.W_mf = (rng.normal(0.0, 0.35, size=(self.h_gran, 7)).astype(np.float32))
        self.b_mf = rng.uniform(0.35, 0.65, size=(self.h_gran,)).astype(np.float32)  # tonic mossy drive
        self.gamma_pre = 0.85
        self.beta_gr = 0.70
        self.rho_gr = 0.92
        self.th_gr = 0.45
        super().__init__(ckpt, s1, ad, cl=cl, closed_loop=True, seed=seed, e_clip=e_clip, record_spikes=False)

    def _cl_reset(self):
        super()._cl_reset()
        self.v_gr = np.zeros(self.h_gran, dtype=np.float32)
        self.a_gr = np.zeros(self.h_gran, dtype=np.float32)
        self.e_gr = np.zeros(self.h_gran, dtype=np.float32)
        self.W_pf = np.zeros(self.h_gran, dtype=np.float32)  # 64 plastic synapses initialized at 0!
        self.n_writes = 0
        self.n_steps_cf = 0
        self.gr_spk_sum = 0.0
        self.w_norm_trace = []

    def _infer_latent(self, obs):
        # 1. Open-loop parent estimator for steer/latency/z
        z = super(GatedClosedLoopSNNController.__mro__[2], self)._infer_latent(obs)
        self.e_hat_ol = np.asarray(self.last_e_hat, dtype=np.float32).copy()

        # 2. Granule-cell ALIF spiking tick (mossy fibers: tonic + v + w + prev_act one-hot)
        v = float(obs[35]); w = float(obs[36])
        mf = np.zeros(7, dtype=np.float32)
        mf[0] = 1.0; mf[1] = v; mf[2] = w
        pa = getattr(self, "_prev_act", None)
        if pa is not None and 0 <= int(pa) < 4:
            mf[3 + int(pa)] = 1.0
        I_gr = self.W_mf @ mf + self.b_mf
        self.v_gr = self.beta_gr * self.v_gr + I_gr
        thr = self.th_gr + 0.25 * self.a_gr
        s_gr = (self.v_gr >= thr).astype(np.float32)
        self.v_gr = self.v_gr - s_gr * thr
        self.a_gr = self.rho_gr * self.a_gr + s_gr
        self.e_gr = self.gamma_pre * self.e_gr + s_gr
        self.gr_spk_sum += float(s_gr.mean())

        # 3. Current Purkinje readout through the 64 plastic synapses
        e_norm2 = float(np.dot(self.e_gr, self.e_gr))
        psi_raw = float(np.dot(self.W_pf, self.e_gr)) if e_norm2 > 1e-6 else 0.0
        self.psi_hat = float(np.clip(psi_raw, -self.psi_max, self.psi_max))
        phi = applied_phi(self.psi_hat)
        self._phi_t = phi

        # 4. Compute climbing-fiber post-correction prediction error delta_PC
        self.post.step(obs, phi)
        r = float(self._cl_residual(obs))
        self.psi_res = r

        base = abs(r) >= self.deadband and self.k_i != 0.0
        if abs(r) >= self.deadband:
            s = 1 if r > 0 else -1
            self._run_len = self._run_len + 1 if s == self._run_sign else 1
            self._run_sign = s
        else:
            self._run_len = 0
            self._run_sign = 0
        active = base and (self._run_len >= self.ev_n) and (self._dec_k >= self.holdoff_dec)
        self.cl_active = bool(active)
        self.n_active += int(active)

        # 5. Climbing-fiber 3-factor local synaptic plasticity (auto-brakes when active == False!)
        if active and e_norm2 > 1e-6:
            # Normalized local Hebbian update: dot(dW, e_gr) = k_i * r (exact step in error space!)
            dW = (self.k_i * r / (e_norm2 + 1e-3)) * self.e_gr
            self.W_pf = (1.0 - self.leak) * self.W_pf + dW
            # Soft anti-windup norm bound matching psi_max
            cur_psi = float(np.dot(self.W_pf, self.e_gr))
            if abs(cur_psi) > self.psi_max:
                self.W_pf *= self.psi_max / abs(cur_psi)
            self.n_writes += 1
        elif self.leak > 0.0 and float(np.abs(self.W_pf).max()) > 1e-6:
            # Passive leak only when non-zero (no climbing-fiber write burst)
            self.W_pf *= (1.0 - self.leak)

        self.n_steps_cf += 1
        self.w_norm_trace.append(float(np.linalg.norm(self.W_pf)))
        self.cl_trace.append((phi, r, self.psi_hat, bool(active)))
        self._dec_k += 1

        if self.closed_loop:
            e = self.e_hat_ol.copy()
            e[2] = phi / float(PRIV_SCALES[2])
            self.last_e_hat = e
        return z


def load_v31_choices():
    c3 = json.loads((ROOT / "archive/V3_closed_loop_rma/choice.json").read_text())
    c31 = json.loads((ROOT / "archive/V3_1_gated_closed_loop/choice.json").read_text())
    th_p = ROOT / "archive/V3_1_gated_closed_loop/preregistration_stage2.json"
    th = json.loads(th_p.read_text()).get("thresholds") if th_p.exists() else None
    return {"v3": c3["params"], "v31": c31["params"], "th": th}


def build_i7_ctrl(arm: str, net: int, seed: int, env, cond: str, choices: dict):
    R31.patch()
    if arm == "CF-Re-SMA":
        ckpt = snn_v2_path(net)
        s1 = ROOT / f"assets/rtma/s1_jrtma_net{net}.pt"
        ad = ROOT / f"assets/rtma/s2_res_rma_v2_net{net}.pt"
        # Use V3.1's exact locked CL-SNN-G gate hyperparameters (zero test tuning!)
        p = dict(choices["v31"]["CL-SNN-G"])
        return CFReSMAController(ckpt, s1, ad, cl=p, seed=seed, e_clip=1.8, h_gran=64)
    return R31.build_ctrl(arm, net, seed, env, cond, choice=choices, record_spikes=False)


def run_unit(arm: str, cond: str, net: int, seed: int):
    torch.set_num_threads(1)
    R31.patch()
    choices = load_v31_choices()
    env = R31.build_env(cond)
    ctrl = build_i7_ctrl(arm, net, seed, env, cond, choices)
    rows = []
    for ep in range(4):
        es = seed * 100 + ep
        obs, _ = env.reset(seed=es)
        ctrl.reset_episode()
        steps = 0
        info = {}
        while True:
            a = int(ctrl.act(obs))
            nobs, r, term, trunc, info = env.step(a)
            ctrl.observe(r, nobs, term or trunc)
            obs = nobs
            steps += 1
            if term or trunc:
                break
        write_duty = float(ctrl.n_writes / max(ctrl.n_steps_cf, 1)) if arm == "CF-Re-SMA" else (
            float(getattr(ctrl, "n_active", 0) / max(steps, 1)) if arm.startswith("CL-") else 0.0
        )
        phi_final = float(getattr(ctrl, "psi_hat", 0.0))
        gr_rate = float(ctrl.gr_spk_sum / max(ctrl.n_steps_cf, 1)) if arm == "CF-Re-SMA" else 0.0
        rows.append(dict(
            arm=arm, cond=cond, net=net, seed=seed, ep=ep, env_seed=es,
            steps=steps, reached=int(info.get("reached", 0)),
            collision=int(info.get("collision", 0)), fell=int(info.get("fell", 0)),
            write_duty=round(write_duty, 4), phi_final=round(phi_final, 2), gr_rate=round(gr_rate, 4),
        ))
        gc.collect()
    env.close()
    return rows


def cmd_selftest():
    choices = load_v31_choices()
    R31.patch()
    env = R31.build_env("yaw_flip_45")
    ctrl = build_i7_ctrl("CF-Re-SMA", 0, 198000, env, "yaw_flip_45", choices)
    obs, _ = env.reset(seed=19800000)
    ctrl.reset_episode()
    assert float(np.abs(ctrl.W_pf).max()) == 0.0
    for _ in range(15):
        a = int(ctrl.act(obs))
        obs, r, term, trunc, _ = env.step(a)
        ctrl.observe(r, obs, term or trunc)
        if term or trunc:
            break
    env.close()
    print(f"I7 SELFTEST PASS! steps={ctrl.n_steps_cf}, gr_rate={ctrl.gr_spk_sum/max(ctrl.n_steps_cf,1):.3f}, "
          f"writes={ctrl.n_writes}, |W_pf|={float(np.linalg.norm(ctrl.W_pf)):.3f}", flush=True)


def cmd_run(workers: int):
    t0 = time.time()
    out_file = RES_DIR / "i7_rows.jsonl"
    done_keys = set()
    if out_file.exists():
        for line in out_file.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                done_keys.add((r["arm"], r["cond"], r["net"], r["seed"]))
    tasks = [(arm, c, n, s) for arm in ARMS for c in CONDS for n in NETS for s in SEEDS if (arm, c, n, s) not in done_keys]
    print(f"I7 CF-Re-SMA eval: {len(tasks)} remaining units (already done: {len(done_keys)})", flush=True)
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as ex, out_file.open("a") as fp:
        futs = [ex.submit(run_unit, *t) for t in tasks]
        for i, f in enumerate(concurrent.futures.as_completed(futs), 1):
            for r in f.result():
                fp.write(json.dumps(r) + "\n")
            fp.flush()
            if i % 36 == 0 or i == len(tasks):
                print(f"  I7 [{i}/{len(tasks)}] ({time.time()-t0:.0f}s)", flush=True)
    cmd_analyze()


def cmd_analyze():
    rows = [json.loads(line) for line in (RES_DIR / "i7_rows.jsonl").read_text().splitlines() if line.strip()]
    units = sorted({(r["net"], r["seed"]) for r in rows})
    nU = len(units)
    u_idx = {u: i for i, u in enumerate(units)}
    rng = np.random.default_rng(0)
    bidx = rng.integers(0, nU, size=(10000, nU))

    def unit_succ(arm, cond_set):
        arr = np.zeros((nU, 2))
        for r in rows:
            if r["arm"] == arm and r["cond"] in cond_set:
                i = u_idx[(r["net"], r["seed"])]
                arr[i, 0] += r["reached"]
                arr[i, 1] += 1
        return 100.0 * arr[:, 0] / np.maximum(arr[:, 1], 1)

    def paired_ci(a, b):
        d = a - b
        bd = d[bidx].mean(1)
        return dict(pt=round(float(d.mean()), 2), ci=[round(float(np.percentile(bd, 2.5)), 2), round(float(np.percentile(bd, 97.5)), 2)])

    summary = {"n_units": nU, "per_cond_succ": {}, "oor5_succ": {}, "write_duty_pct": {}, "paired_oor5": {}, "paired_none": {}}
    for arm in ARMS:
        summary["per_cond_succ"][arm] = {
            c: round(100.0 * np.mean([r["reached"] for r in rows if r["arm"] == arm and r["cond"] == c]), 2)
            for c in CONDS
        }
        summary["oor5_succ"][arm] = round(float(unit_succ(arm, OOR5).mean()), 2)
        summary["write_duty_pct"][arm] = {
            c: round(100.0 * np.mean([r["write_duty"] for r in rows if r["arm"] == arm and r["cond"] == c]), 2)
            for c in CONDS
        }
    for ref in ("Frozen", "ReS-RMA-v2", "CL-SNN-G", "CL-Heur-G"):
        summary["paired_oor5"][f"CF_minus_{ref}"] = paired_ci(unit_succ("CF-Re-SMA", OOR5), unit_succ(ref, OOR5))
        summary["paired_none"][f"CF_minus_{ref}"] = paired_ci(unit_succ("CF-Re-SMA", ("none",)), unit_succ(ref, ("none",)))

    (RES_DIR / "analysis.json").write_text(json.dumps(summary, indent=2))
    print("\n=== I7 CF-Re-SMA TEST SUMMARY (144 eps/cond, 864 eps/arm) ===")
    hdr = f"{'arm':12s} | {'none':>6s} | {'y+60':>6s} | {'y-60':>6s} | {'y+75':>6s} | {'flip45':>6s} | {'ramp':>6s} | {'OOR5':>6s} | {'w_none':>6s} | {'w_y60':>6s}"
    print(hdr); print("-" * len(hdr))
    for arm in ARMS:
        pc = summary["per_cond_succ"][arm]
        wd = summary["write_duty_pct"][arm]
        print(f"{arm:12s} | {pc['none']:6.1f} | {pc['yaw_p60']:6.1f} | {pc['yaw_m60']:6.1f} | {pc['yaw_p75']:6.1f} | "
              f"{pc['yaw_flip_45']:6.1f} | {pc['yaw_ramp']:6.1f} | {summary['oor5_succ'][arm]:6.1f} | "
              f"{wd['none']:5.1f}% | {wd['yaw_p60']:5.1f}%")
    print("Paired OOR5 diffs (pts, 95% CI):", json.dumps(summary["paired_oor5"], indent=2), flush=True)

    # Plot summary figure
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 4.5))
    x = np.arange(len(CONDS))
    w = 0.16
    cols = {"Frozen": "#888", "ReS-RMA-v2": "#4C72B0", "CL-Heur-G": "#DD8452", "CL-SNN-G": "#8172B3", "CF-Re-SMA": "#2E9F7F"}
    for i, arm in enumerate(ARMS):
        ys = [summary["per_cond_succ"][arm][c] for c in CONDS]
        ax1.bar(x + (i - 2) * w, ys, w, label=arm, color=cols[arm])
    ax1.set_xticks(x, ["none", "yaw+60", "yaw-60", "yaw+75", "flip45", "ramp"], fontsize=8.5)
    ax1.set_ylabel("Goal Success Rate (%)"); ax1.set_ylim(0, 105)
    ax1.set_title("I7: Success Across Nominal, OOD Yaw & Reversal")
    ax1.legend(fontsize=7.5, ncol=2); ax1.grid(axis="y", alpha=0.25)

    # Panel 2: Synaptic write duty (%) for CF-Re-SMA vs 100% open-loop Re-SMA-v2
    w_cf = [summary["write_duty_pct"]["CF-Re-SMA"][c] for c in CONDS]
    ax2.bar(x, w_cf, 0.52, color="#2E9F7F", label="CF-Re-SMA (error-gated writes)")
    ax2.axhline(100.0, color="#C44E52", ls="--", lw=1.6, label="Open-loop Re-SMA-v2 (100% writes)")
    for i, v in enumerate(w_cf):
        ax2.text(i, v + 2.0, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax2.set_xticks(x, ["none", "yaw+60", "yaw-60", "yaw+75", "flip45", "ramp"], fontsize=8.5)
    ax2.set_ylabel("Steps with Synaptic Weight Writes (%)"); ax2.set_ylim(0, 112)
    ax2.set_title("Climbing-Fiber Auto-Braking Write Sparsity")
    ax2.legend(fontsize=8); ax2.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_i7_cf_resma.png", dpi=150)
    plt.close(fig)
    print("Saved I7 figure ->", FIG_DIR / "fig_i7_cf_resma.png", flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("selftest")
    rn = sub.add_parser("run"); rn.add_argument("--workers", type=int, default=4)
    sub.add_parser("analyze")
    args = ap.parse_args()
    if args.cmd == "selftest":
        cmd_selftest()
    elif args.cmd == "run":
        cmd_run(args.workers)
    elif args.cmd == "analyze":
        cmd_analyze()


if __name__ == "__main__":
    main()
