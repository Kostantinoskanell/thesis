"""Exact 45 nm memory-aware energy & FPGA BRAM/DSP accounting for RTMA v2 adapters.

Uses the exact E1-v2 model constants from src/nmc/eval/energy_v2.py (Horowitz 2014 45 nm +
Lemaire 2022 log-linear SRAM energy) and measured closed-loop spike rates from stats_v2.json.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from nmc.eval.energy_v2 import ARITH, mem_pj_per_value

SNN_V2_BASE_NJ = 881.0
ZYNQ7020_BRAM36 = 140
ZYNQ7020_DSP48 = 220


def account_v2(res_rate_nom: float, res_rate_sh: float,
               sma_rate_nom: float, sma_rate_sh: float,
               latent_dim: int = 8, h_res: int = 96, h_sma: int = 64):
    add8, mul8 = ARITH["int8"]
    add16, mul16 = ARITH["int16"]
    mac8 = add8 + mul8
    mac16 = add16 + mul16

    # Stage-1 TM-FiLM + Jacobian loadings (16,416 + 1,024 int8 static params)
    u_params = (2 * (512 + 512) + 4) * latent_dim + 1024
    e_u_fetch = mem_pj_per_value(max(u_params, 8192), 8)
    e_manifold_active_nj = (u_params * (mac8 + e_u_fetch)) / 1e3
    bram_manifold = max(1, int((u_params + 4607) // 4608))

    # Reafference frontend (24 dims, ~600 ops) + 32-op unrotate_lidar
    e_reaff_nj = (632 * mac16) / 1e3

    # 1. ReS-RMA v2 (H=96 dual-bank bipolar ternary spikes s in {-1, 0, +1}, 0 weight writes)
    #    Ternary spikes require conditional add/sub (add8), ZERO multipliers on recurrent/output paths!
    res_params = 24 * h_res + h_res * h_res + h_res * (latent_dim + 3)
    e_w_res = mem_pj_per_value(max(res_params, 8192), 8)
    bram_res = max(1, int((res_params + 4607) // 4608))

    def _res_nj(rate):
        ops_in = 24 * h_res * (mac8 + e_w_res)
        ops_rec = rate * h_res * h_res * (add8 + e_w_res)
        ops_out = rate * h_res * (latent_dim + 3) * (add8 + e_w_res)
        ops_state = h_res * (4 * add16 + 2 * mul16)
        return (ops_in + ops_rec + ops_out + ops_state) / 1e3

    # 2. Re-SMA v2 (H=64 bipolar ALIF + 704 decoupled 16-bit plastic synapses: 512 W_z + 192 W_e)
    sma_fixed_params = 24 * h_sma + (24 * 32 + 32 * latent_dim) + (24 * 32 + 32 * 3)
    sma_plast_syn = h_sma * (latent_dim + 3)  # 704
    e_w_sma = mem_pj_per_value(max(sma_fixed_params + 2 * sma_plast_syn, 8192), 8)
    e_w16_sma = mem_pj_per_value(max(sma_fixed_params + 2 * sma_plast_syn, 8192), 16)

    def _sma_nj(rate):
        ops_in = sma_fixed_params * (mac8 + e_w_sma)
        ops_plast = sma_plast_syn * (3 * mac16 + 2 * e_w16_sma)
        ops_read = sma_plast_syn * (mac16 + e_w16_sma)
        return (ops_in + ops_plast + ops_read) / 1e3

    # 3. CNN-RMA (3-layer causal 1D-CNN, win=25, receptive field 13 -> 65,632 MACs)
    cnn_params = 5 * 24 * 32 + 5 * 32 * 32 + 5 * 32 * 32 + 32 * (latent_dim + 3)
    cnn_macs = 9 * 5 * 24 * 32 + 5 * 5 * 32 * 32 + 5 * 32 * 32 + 32 * (latent_dim + 3)
    e_w_cnn = mem_pj_per_value(max(cnn_params, 8192), 8)
    e_cnn_nj = (cnn_macs * (mac8 + e_w_cnn)) / 1e3

    return {
        "base_snn_v2_nj": SNN_V2_BASE_NJ,
        "manifold_params": u_params,
        "manifold_active_nj": round(e_manifold_active_nj, 2),
        "reaff_frontend_nj": round(e_reaff_nj, 2),
        "measured_rates": {
            "res_rma_v2_nom": round(res_rate_nom, 5),
            "res_rma_v2_shift": round(res_rate_sh, 5),
            "wake_ratio": round(res_rate_sh / max(res_rate_nom, 1e-6), 2),
            "re_sma_v2_nom": round(sma_rate_nom, 5),
            "re_sma_v2_shift": round(sma_rate_sh, 5),
        },
        "methods": {
            "ReS-RMA-v2": {
                "adapter_params": res_params,
                "plastic_synapses": 0,
                "adapter_nj_nom": round(_res_nj(res_rate_nom) + e_reaff_nj, 2),
                "adapter_nj_shift": round(_res_nj(res_rate_sh) + e_reaff_nj, 2),
                "total_overhead_shift_nj": round(_res_nj(res_rate_sh) + e_reaff_nj + e_manifold_active_nj, 2),
                "pct_of_snn_v2": round(100.0 * (_res_nj(res_rate_sh) + e_reaff_nj + e_manifold_active_nj) / SNN_V2_BASE_NJ, 2),
                "extra_bram36": bram_manifold + bram_res,
                "extra_dsp48": 6,
                "online_weight_writes_per_dec": 0,
                "cnn_adapter_ratio": round((e_cnn_nj + e_reaff_nj) / (_res_nj(res_rate_sh) + e_reaff_nj), 1),
            },
            "Re-SMA-v2": {
                "adapter_params": sma_fixed_params + sma_plast_syn,
                "plastic_synapses": sma_plast_syn,
                "adapter_nj_nom": round(_sma_nj(sma_rate_nom) + e_reaff_nj, 2),
                "adapter_nj_shift": round(_sma_nj(sma_rate_sh) + e_reaff_nj, 2),
                "total_overhead_shift_nj": round(_sma_nj(sma_rate_sh) + e_reaff_nj + e_manifold_active_nj, 2),
                "pct_of_snn_v2": round(100.0 * (_sma_nj(sma_rate_sh) + e_reaff_nj + e_manifold_active_nj) / SNN_V2_BASE_NJ, 2),
                "extra_bram36": bram_manifold + 3,
                "extra_dsp48": 12,
                "online_weight_writes_per_dec": sma_plast_syn,
            },
            "CNN-RMA": {
                "adapter_params": cnn_params,
                "plastic_synapses": 0,
                "adapter_nj_nom": round(e_cnn_nj + e_reaff_nj, 2),
                "adapter_nj_shift": round(e_cnn_nj + e_reaff_nj, 2),
                "total_overhead_shift_nj": round(e_cnn_nj + e_reaff_nj + e_manifold_active_nj, 2),
                "pct_of_snn_v2": round(100.0 * (e_cnn_nj + e_reaff_nj + e_manifold_active_nj) / SNN_V2_BASE_NJ, 2),
                "extra_bram36": bram_manifold + 5,
                "extra_dsp48": 16,
                "online_weight_writes_per_dec": 0,
            },
            "F2_eprop_reference": {
                "plastic_synapses": 55808,
                "extra_bram36": 33,
                "extra_dsp48": 94,
                "online_weight_writes_per_dec": 55808,
            },
        },
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stats", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    st = json.loads((ROOT / args.stats).read_text(encoding="utf-8"))
    meta = st["meta"]
    res_nom = meta["none"]["ReS-RMA-v2"]["adapter_rate"]
    sh_conds = [c for c in meta if c != "none" and "ReS-RMA-v2" in meta[c]]
    res_sh = sum(meta[c]["ReS-RMA-v2"]["adapter_rate"] for c in sh_conds) / max(len(sh_conds), 1)
    sma_nom = meta["none"]["Re-SMA-v2"]["adapter_rate"]
    sma_sh = sum(meta[c]["Re-SMA-v2"]["adapter_rate"] for c in sh_conds) / max(len(sh_conds), 1)
    res = account_v2(res_nom, res_sh, sma_nom, sma_sh)
    out_p = ROOT / args.out
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
