"""T1-S final energy table: E1-v2 per 50 Hz step from the FINAL (pre-registered) evaluation rates, averaged over the
three terrain seeds (t1s_final_5001..5003). DirectSNN arms are priced with t1s_energy.direct_snn_nj. RMA arms
(s4_rma_snn / s4_rma_gru) = base policy (b_dsnn+nc+z16, rates measured) + adapter estimate: adapter spike rates were
NOT recorded, so the spiking adapter is priced as a dense 96x128 input MAC + 128 ALIF updates x T + 128x16 readout
at an assumed worst-case rate of 1.0 (upper bound); the GRU adapter as its dense MACs (int8 MLP pricing).

  python scripts/t1s_energy_final.py --rates assets/t1_terrain/t1s_final/rates.json --out archive/T1_terrain_walker/t1s/energy_final.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from la_energy import SC_REGS, SC_SRAM  # noqa: E402
from nmc.eval.energy_v2 import ARITH, mlp_energy  # noqa: E402
from t1s_energy import direct_snn_nj  # noqa: E402

TAGS = ["t1s_final_5001", "t1s_final_5002", "t1s_final_5003"]


def snn_adapter_upper_nj(sc, T=2, n_in=96, n=128, z=16):
    add_w, mul_w = ARITH[sc.w_prec]
    add_a, _ = ARITH[sc.acc_prec]
    s_add, s_mul = ARITH[sc.state_prec]
    pj = n_in * n * (mul_w + add_a) + n * T * (3 * s_mul + 5 * s_add) + n * z * T * add_a + z * T * (s_mul + s_add)
    return pj / 1e3  # compute only, registers (memory not priced -> lower bound on memory, upper on spikes)


def gru_adapter_nj(sc):
    # GRUCell(48,48): 3 gates x (48x48 input + 48x48 recurrent) ; Linear 48->16
    return mlp_energy([(48, 144), (48, 144), (48, 16)], sc, layernorm_dims=()).total_nj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rates", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    R = json.load(open(a.rates))
    out = {"protocol": "E1-v2 45 nm, int8 weights, int32 acc, int16 state; headline = state in registers (as L9/F5). "
                       "Rates averaged over the 3 final-eval terrain seeds (all 32 cells).",
           "teacher (MLP 235-512-256-128-12)": {"regs_nj": mlp_energy([(235, 512), (512, 256), (256, 128), (128, 12)], SC_REGS, layernorm_dims=()).total_nj},
           "p_mlp_ref (MLP 235-256-128-128-12, reference row)": {"regs_nj": mlp_energy([(235, 256), (256, 128), (128, 128), (128, 12)], SC_REGS, layernorm_dims=()).total_nj}}
    for arm in ["S_star", "s3a", "blind_s1", "s4_plain", "s4_rma_snn", "s4_rma_gru"]:
        rr = np.mean([R[f"{t}|{arm}"]["rates"] for t in TAGS], axis=0).tolist()
        kind = R[f"{TAGS[0]}|{arm}"]["kind"]
        base = "b_dsnn+nc+z16" if kind == "rma" else kind
        e = {"kind": kind, "priced_as": base, "rates_mean": rr,
             "regs": direct_snn_nj(base, rr, SC_REGS), "sram": direct_snn_nj(base, rr, SC_SRAM)}
        e["regs_nj"] = e["regs"]["e_nj"]
        if arm == "s4_rma_snn":
            e["adapter_upper_nj"] = snn_adapter_upper_nj(SC_REGS)
            e["regs_nj_total_upper"] = e["regs_nj"] + e["adapter_upper_nj"]
        if arm == "s4_rma_gru":
            e["adapter_nj"] = gru_adapter_nj(SC_REGS)
            e["regs_nj_total"] = e["regs_nj"] + e["adapter_nj"]
        out[arm] = e
    Path(a.out).write_text(json.dumps(out, indent=1))
    for k, v in out.items():
        if isinstance(v, dict):
            print(f"{k:55s} {v.get('regs_nj', 0):8.1f} nJ" + (f"  (+adapter -> {v.get('regs_nj_total_upper', v.get('regs_nj_total'))   :.1f})" if ('adapter_nj' in v or 'adapter_upper_nj' in v) else "")
                  + (f"  sram {v['sram']['e_nj']:.1f}" if 'sram' in v else ""))


if __name__ == "__main__":
    main()
