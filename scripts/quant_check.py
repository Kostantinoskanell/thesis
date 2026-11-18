"""E1b -- does int8 post-training quantisation keep closed-loop success?

The energy model v2 (scripts/energy_v2.py) compares an int8 MLP with an int8 SNN.
That comparison is only fair if neither network loses task performance when
quantised. This script fake-quantises:
  * MLP  : every Linear weight to int8 (per-tensor symmetric) and every Linear INPUT
           activation to int8 (dynamic per-tensor symmetric) via forward pre-hooks.
  * SNN  : every Linear weight to int8 (per-tensor symmetric). Spike inputs are binary,
           so activations are already 1-bit; membrane state stays float (stated limit).
and evaluates fp32 vs int8 on identical episode layouts (no shift and the M5 sensor
dropout 0.20), paired by seed.

Run (repo root): python scripts/quant_check.py --seeds 4 --eps 20 --workers 4
"""
from __future__ import annotations

import argparse
import concurrent.futures
import os
import sys
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np
import torch
from scipy import stats

from nmc.envs.go2_nav_env import Go2NavEnv, Go2NavConfig
from m5_full_comparison import make_frozen_mlp, load_snn_net
from nmc.controllers.snn import SNNNavController

OUT = ROOT / "archive" / "E1_energy_v2"


def q_tensor(w: torch.Tensor, bits: int = 8) -> torch.Tensor:
    qmax = 2 ** (bits - 1) - 1
    s = w.abs().max().clamp_min(1e-12) / qmax
    return torch.round(w / s).clamp(-qmax, qmax) * s


def quantise_module(mod: torch.nn.Module, acts: bool):
    with torch.no_grad():
        for m in mod.modules():
            if isinstance(m, torch.nn.Linear):
                m.weight.copy_(q_tensor(m.weight))
                if m.bias is not None:  # bias kept at int32 in real deployments
                    pass
                if acts:
                    m.register_forward_pre_hook(lambda _m, inp: (q_tensor(inp[0]),))


def find_torch_module(ctrl):
    for attr in ("net", "policy", "pol", "model"):
        if hasattr(ctrl, attr) and isinstance(getattr(ctrl, attr), torch.nn.Module):
            return getattr(ctrl, attr)
    for v in vars(ctrl).values():
        if isinstance(v, torch.nn.Module):
            return v
    raise RuntimeError(f"no torch module found on {type(ctrl).__name__}")


def run(kind, prec, shifted, seed, n_eps):
    torch.set_num_threads(1)
    if kind == "MLP":
        ctrl = make_frozen_mlp()
        if prec == "int8":
            quantise_module(find_torch_module(ctrl), acts=True)
    else:  # quantise BEFORE the controller copies any weights
        net, T = load_snn_net()
        if prec == "int8":
            quantise_module(net, acts=False)
        ctrl = SNNNavController(net, n_steps=T, plasticity_enabled=False, seed=seed)
    cfg = (Go2NavConfig(shift_type="sensor", shift_time_s=0.5, sensor_dropout_frac=0.20,
                        sensor_dropout_start=8, episode_len_s=60.0) if shifted
           else Go2NavConfig(shift_time_s=1e9, episode_len_s=60.0))
    env = Go2NavEnv(cfg)
    succ = []
    for ep in range(n_eps):
        obs, _ = env.reset(seed=seed * 100 + ep)
        while True:
            a = ctrl.act(obs)
            obs, r, term, trunc, info = env.step(a)
            ctrl.observe(r, obs, term or trunc)
            if term or trunc:
                break
        succ.append(int(info["reached"]))
    env.close()
    return kind, prec, shifted, seed, float(np.mean(succ))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=4)
    ap.add_argument("--eps", type=int, default=20)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    seeds = list(range(8000, 8000 + args.seeds))
    tasks = [(k, p, sh, s, args.eps) for k in ("MLP", "SNN") for p in ("fp32", "int8")
             for sh in (False, True) for s in seeds]
    res = {}
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
        for k, p, sh, s, v in ex.map(run, *zip(*tasks)):
            res[(k, p, sh, s)] = v
            print(k, p, "shift" if sh else "clean", s, f"{v:.2f}", flush=True)
    lines = ["# E1b -- int8 post-training quantisation, closed-loop check\n",
             f"{len(seeds)} seeds x {args.eps} episodes per cell, identical layouts for fp32 and "
             "int8 (paired). MLP: int8 weights + int8 dynamic activations. SNN: int8 weights "
             "(binary spikes; membrane state left in float).\n",
             "| network | condition | fp32 | int8 | delta (paired) | paired p |",
             "|---|---|---|---|---|---|"]
    for k in ("MLP", "SNN"):
        for sh in (False, True):
            a = np.array([res[(k, "fp32", sh, s)] for s in seeds])
            b = np.array([res[(k, "int8", sh, s)] for s in seeds])
            p = stats.ttest_rel(b, a).pvalue if np.any(a != b) else 1.0
            lines.append(f"| {k} | {'dropout 0.20' if sh else 'no shift'} | {a.mean():.1%} | "
                         f"{b.mean():.1%} | {(b - a).mean() * 100:+.1f} pts | {p:.3f} |")
    lines.append("\nScreen-level check (not powered to detect small losses); its purpose is to "
                 "catch a large quantisation collapse that would invalidate the int8 energy rows.")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "quant_check.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
