"""T1C C4 (+ C3 energy): fair energy comparison for the spiking terrain walker S_star, same E1-v2 45 nm int8 accounting
as scripts/t1s_energy_final.py (int8 weights, int32 accumulators, int16 state, weights in one SRAM sized to the model;
headline = neuron state in registers). Rows:

  teacher             MLP 235-512-256-128-12 (dense)
  p_mlp_ref           MLP 235-256-128-128-12 (dense)
  mlp_sstar_layout    MLP with S_star's exact layout, dense MACs, no sparsity:
                      scan 187->64, then [64 scan features + 48 proprio] -> 256 -> 256 -> 256 -> 12
  mlp_ref_scan64      (decomposition row) p_mlp_ref's widths with S_star's scan compression:
                      scan 187->64, [64 + 48] -> 256 -> 128 -> 128 -> 12
  S_star_rate1        S_star's SNN with every neuron firing every tick (rate 1.0): the SNN cost with no sparsity
  S_star              S_star at the measured closed-loop rates of the T1 final evaluation (3 seeds x 32 cells)
  S_star_int8 / ...   optional: rates measured by T1C C3 (integer model), from --extra name=rates.json|key[,...]

Each row also has a compute-only figure (no memory accesses) because memory (one weight fetch per MAC / per
synaptic event) dominates the accounting.

  python scripts/t1c_energy.py --out archive/T1C_walker_checks/c4_energy.json [--extra S_star_int8=path|key]
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from la_energy import SC_REGS, SC_SRAM  # noqa: E402
from nmc.eval.energy_v2 import mlp_energy  # noqa: E402
from t1s_energy import direct_snn_nj  # noqa: E402

ARM = "p_dsnn+scan64+nc"
TAGS = ["t1s_final_5001", "t1s_final_5002", "t1s_final_5003"]
MLPS = {
    "teacher (MLP 235-512-256-128-12)": [(235, 512), (512, 256), (256, 128), (128, 12)],
    "p_mlp_ref (MLP 235-256-128-128-12)": [(235, 256), (256, 128), (128, 128), (128, 12)],
    "mlp_sstar_layout (MLP 187->64 | 112-256-256-256-12, dense)": [(187, 64), (112, 256), (256, 256), (256, 256), (256, 12)],
    "mlp_ref_scan64 (MLP 187->64 | 112-256-128-128-12, dense)": [(187, 64), (112, 256), (256, 128), (128, 128), (128, 12)],
}


def mlp_row(fc):
    nocomp = dataclasses.replace(SC_REGS, memory=False)
    return {"regs_nj": mlp_energy(fc, SC_REGS, layernorm_dims=()).total_nj,
            "compute_only_nj": mlp_energy(fc, nocomp, layernorm_dims=()).total_nj,
            "macs": sum(i * o for i, o in fc), "weight_fetches": sum(i * o for i, o in fc) + sum(o for _, o in fc)}


def snn_row(rates):
    nocomp = dataclasses.replace(SC_REGS, memory=False)
    r = direct_snn_nj(ARM, rates, SC_REGS)
    return {"regs_nj": r["e_nj"], "sram_state_nj": direct_snn_nj(ARM, rates, SC_SRAM)["e_nj"],
            "compute_only_nj": direct_snn_nj(ARM, rates, nocomp)["e_nj"], "macs": r["macs"], "synops": r["synops"],
            "weight_fetches": r["macs"] + r["synops"], "rates": list(map(float, rates))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rates", default=str(ROOT / "assets/t1_terrain/t1s_final/rates.json"))
    ap.add_argument("--extra", action="append", default=[], help="name=rates.json|key1,key2 (mean over keys)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    R = json.load(open(a.rates))
    rows = {k: mlp_row(v) for k, v in MLPS.items()}
    rr = np.mean([R[f"{t}|S_star"]["rates"] for t in TAGS], axis=0)[:4]
    rows["S_star_rate1 (SNN, every neuron spikes every tick)"] = snn_row([1.0] * 4)
    rows["S_star (SNN, measured rates, T1 final eval)"] = snn_row(rr)
    for spec in a.extra:
        name, rest = spec.split("=", 1)
        path, keys = rest.split("|", 1)
        E = json.load(open(path))
        er = np.mean([E[k]["rates"][:4] for k in keys.split(",")], axis=0)
        rows[name] = snn_row(er)
    mlp_l = rows["mlp_sstar_layout (MLP 187->64 | 112-256-256-256-12, dense)"]["regs_nj"]
    ref = rows["p_mlp_ref (MLP 235-256-128-128-12)"]["regs_nj"]
    ref64 = rows["mlp_ref_scan64 (MLP 187->64 | 112-256-128-128-12, dense)"]["regs_nj"]
    snn = rows["S_star (SNN, measured rates, T1 final eval)"]["regs_nj"]
    out = {"protocol": "E1-v2 45 nm; int8 weights, int32 acc, int16 state; one weight fetch per MAC / per synaptic event "
                       "from an SRAM sized to the model; headline regs_nj = neuron state in registers (as T1 / L9 / F5).",
           "rows": rows,
           "decomposition_vs_p_mlp_ref": {
               "p_mlp_ref_nj": ref, "scan_compression_only (mlp_ref_scan64)": ref64,
               "S_star_layout_dense (mlp_sstar_layout)": mlp_l, "S_star_nj": snn,
               "saving_from_scan_compression_at_ref_widths_nj": ref - ref64,
               "cost_of_wider_hidden_layers_nj": mlp_l - ref64,
               "saving_from_spiking_vs_own_dense_twin_nj": mlp_l - snn,
               "S_star_over_own_dense_twin": snn / mlp_l, "S_star_over_p_mlp_ref": snn / ref}}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1))
    for k, v in rows.items():
        print(f"{k:62s} {v['regs_nj']:8.1f} nJ  compute-only {v['compute_only_nj']:7.1f}  fetches {v['weight_fetches']:9.0f}")
    print(json.dumps(out["decomposition_vs_p_mlp_ref"], indent=1))


if __name__ == "__main__":
    main()
