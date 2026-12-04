"""Track HR -- D25 trainability measurement: SNN v2 vs the P1 nets on clean data (DESCRIPTIVE).

D25 names the measures (fraction of hidden units silent on clean data, mean surrogate derivative)
but fixes no thresholds, so everything here is descriptive / exploratory.

Episode set: shift "none" (powered_retest.env_cfg("none") == p2_shifts "none"), env seeds
8,880,000 + k (k = 0..N_EPS-1; disjoint from every evaluation / screening / training range in
P1-P4), the same seeds for both families, each net driving its own closed loop with its frozen
evaluation controller (SNNNavController for P1 nets, SNNv2Controller for SNN v2).

Recorded per hidden neuron and tick: spike z and pre-threshold distance v = u - th
(u = beta*m + W x, th = v_th + beta_a * a, exactly ALIFCell.step). Surrogate psi = 1/(25|v|+1)^2,
the snnTorch fast_sigmoid both families were trained with (slope 25, v_th = 1 in both).

Usage: .venv/bin/python scripts/hr_trainability.py [--eps 3] [--family p1|v2|both]
       (one process per family, run in parallel -> <= 2 workers)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np
import torch

OUT = ROOT / "archive" / "HR_headroom" / "trainability"
SEED0 = 8_880_000
SLOPE = 25.0
PSI_EDGES = np.concatenate([[0.0], np.logspace(-5, 0, 51)])


class Acc:
    """Per-net accumulator over hidden layers."""

    def __init__(self, sizes):
        self.L = len(sizes)
        self.spk = [np.zeros(n) for n in sizes]          # total spikes per neuron
        self.active_dec = [np.zeros(n) for n in sizes]   # decisions with >= 1 spike
        self.psi_sum = [np.zeros(n) for n in sizes]
        self.psi_hist = [np.zeros(len(PSI_EDGES) - 1) for _ in sizes]
        self.near = [0.0] * self.L                        # neuron-ticks with psi > 0.1
        self.ticks = 0
        self.decisions = 0
        self.silent_dec = [[] for _ in sizes]             # per-decision silent fraction
        self.psi_dec = [[] for _ in sizes]                # per-decision mean psi (per tick)

    def add(self, v_list, z_list):
        """v_list[l], z_list[l]: arrays (T, n_l) for one decision."""
        T = v_list[0].shape[0]
        self.ticks += T
        self.decisions += 1
        for l in range(self.L):
            v, z = v_list[l], z_list[l]
            psi = 1.0 / (SLOPE * np.abs(v) + 1.0) ** 2
            cnt = z.sum(0)
            self.spk[l] += cnt
            self.active_dec[l] += cnt > 0
            self.psi_sum[l] += psi.sum(0)
            self.psi_hist[l] += np.histogram(psi.ravel(), PSI_EDGES)[0]
            self.near[l] += float((psi > 0.1).sum())
            self.silent_dec[l].append(float((cnt == 0).mean()))
            self.psi_dec[l].append(float(psi.mean()))

    def summary(self):
        s = {"decisions": self.decisions, "ticks_per_decision": self.ticks / max(self.decisions, 1), "layers": []}
        for l in range(self.L):
            n = len(self.spk[l])
            s["layers"].append({
                "n_neurons": n,
                "frac_never_spike": float((self.spk[l] == 0).mean()),            # dead on the whole set
                "frac_silent_per_decision_mean": float(np.mean(self.silent_dec[l])),
                "rate_per_neuron_tick": float(self.spk[l].sum() / (n * self.ticks)),
                "mean_psi": float(self.psi_sum[l].sum() / (n * self.ticks)),
                "median_neuron_mean_psi": float(np.median(self.psi_sum[l] / self.ticks)),
                "frac_neuron_ticks_psi_gt_0.1": float(self.near[l] / (n * self.ticks)),
                "mean_psi_sum_per_decision": float(self.psi_sum[l].sum() / (n * self.decisions)),
                "frac_neurons_mean_psi_lt_1e-3": float((self.psi_sum[l] / self.ticks < 1e-3).mean()),
                "psi_hist": self.psi_hist[l].tolist(),
                "per_neuron_mean_psi": (self.psi_sum[l] / self.ticks).tolist(),
                "per_neuron_rate": (self.spk[l] / self.ticks).tolist(),
            })
        return s


def alif_record(net, x_seq, n_hidden):
    """Re-run LIFNet (vote readout) tick by tick with ALIFCell's exact ops, returning out_sum and the
    per-tick v and z of the first n_hidden layers."""
    states = [cell.init_state() for cell in net.lif]
    out_sum = 0
    vs = [[] for _ in range(n_hidden)]
    zs = [[] for _ in range(n_hidden)]
    for t in range(x_seq.shape[0]):
        cur = x_seq[t]
        for i, (fc, cell) in enumerate(zip(net.fc, net.lif)):
            inp = fc(cur)
            if i < n_hidden:
                mem, a = states[i]
                vs[i].append(((cell.beta * mem + inp) - (cell.v_th + cell.beta_adapt * a)).numpy()[0])
            cur, states[i] = cell.step(inp, states[i])
            if i < n_hidden:
                zs[i].append(cur.numpy()[0])
        out_sum = out_sum + cur
    return out_sum, [np.array(v) for v in vs], [np.array(z) for z in zs]


def run_p1(net_id, n_eps):
    from powered_retest import load_net, env_cfg
    from nmc.controllers.snn import SNNNavController
    from nmc.encoding.spike_encoding import encode_nav_obs
    from nmc.envs.go2_nav_env import Go2NavEnv
    torch.set_num_threads(1)
    model, T = load_net(net_id)
    ctrl = SNNNavController(model, n_steps=T, plasticity_enabled=False, seed=SEED0)
    env = Go2NavEnv(env_cfg("none", 0.0))
    acc = Acc([512, 512])
    eps, mismatch = [], 0
    for k in range(n_eps):
        obs, _ = env.reset(seed=SEED0 + k)
        steps = 0
        while True:
            # identical to SNNNavController.act (frozen path), plus the recording forward
            raster = encode_nav_obs(obs, ctrl.n_steps, rng=ctrl.rng)
            x = torch.as_tensor(raster).unsqueeze(1)
            with torch.no_grad():
                out_sum, spikes = ctrl.net(x)
                out2, vs, zs = alif_record(ctrl.net, x, 2)
            if not torch.equal(out_sum, out2):
                mismatch += 1
            ctrl._account(raster, spikes)
            a = ctrl.net.decode(out_sum)
            acc.add(vs, zs)
            obs, r, term, trunc, info = env.step(a)
            steps += 1
            if term or trunc:
                break
        eps.append({"env_seed": SEED0 + k, "steps": steps, "reached": int(info["reached"])})
    env.close()
    return acc, eps, mismatch


def run_v2(net_id, n_eps):
    from powered_retest import env_cfg
    from nmc.controllers.snn_v2 import SNNv2Controller, snn_v2_path
    from nmc.envs.go2_nav_env import Go2NavEnv
    torch.set_num_threads(1)
    ctrl = SNNv2Controller(snn_v2_path(net_id), seed=SEED0)
    ctrl.record = True                     # instance flag -> _forward with per-tick v recording
    env = Go2NavEnv(env_cfg("none", 0.0))
    acc = Acc([512, 512])
    eps, mismatch = [], 0
    for k in range(n_eps):
        obs, _ = env.reset(seed=SEED0 + k)
        ctrl.reset_episode()
        steps = 0
        while True:
            a = ctrl.act(obs)
            last = ctrl._last
            vs = [torch.stack(last["rec"]["v"][l]).numpy()[:, 0] for l in range(2)]
            zs = [torch.stack([st[l] for st in last["spikes"]]).numpy()[:, 0] for l in range(2)]
            # sanity: the recorded v reproduces the spikes (z = H(v) up to the tie v == 0)
            for l in range(2):
                if not np.array_equal((vs[l] > 0).astype(np.float32), zs[l]):
                    mismatch += 1
            acc.add(vs, zs)
            obs, r, term, trunc, info = env.step(a)
            ctrl.observe(r, obs, term or trunc)
            steps += 1
            if term or trunc:
                break
        eps.append({"env_seed": SEED0 + k, "steps": steps, "reached": int(info["reached"])})
    env.close()
    return acc, eps, mismatch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eps", type=int, default=3)
    ap.add_argument("--family", default="both", choices=["p1", "v2", "both"])
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    fams = ["p1", "v2"] if args.family == "both" else [args.family]
    import mujoco, platform
    for fam in fams:
        res = {"family": fam, "n_eps_per_net": args.eps, "seed0": SEED0, "mujoco": mujoco.__version__,
               "platform": platform.platform(), "torch": torch.__version__, "nets": {}}
        for n in range(3):
            t0 = time.time()
            acc, eps, mm = (run_p1 if fam == "p1" else run_v2)(n, args.eps)
            res["nets"][str(n)] = {"episodes": eps, "record_mismatch_decisions": mm, **acc.summary(),
                                   "wall_s": time.time() - t0}
            print(fam, n, eps, "mismatch", mm, f"{time.time() - t0:.0f}s", flush=True)
        res["psi_edges"] = PSI_EDGES.tolist()
        (OUT / f"trainability_{fam}.json").write_text(json.dumps(res))


if __name__ == "__main__":
    main()
