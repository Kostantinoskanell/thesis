"""Exact 45 nm memory-aware energy & FPGA BRAM/DSP overhead accounting for RTMA adapters.

Uses the exact E1-v2 model constants from src/nmc/eval/energy_v2.py (Horowitz 2014 45 nm +
Lemaire 2022 log-linear SRAM energy) so every number is directly comparable to Chapter 8
(SNN v2 base = 881 nJ/decision) and Chapter 9 (F2 Zynq-7020 budget = 140 BRAM36, 220 DSP48).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from nmc.eval.energy_v2 import ARITH, mem_pj_per_value

SNN_V2_BASE_NJ = 881.0
ZYNQ7020_BRAM36 = 140
ZYNQ7020_DSP48 = 220


def account_rtma(mode: str = "film", latent_dim: int = 8, hidden: int = 64,
                 res_rma_rate_nom: float = 0.08, res_rma_rate_sh: float = 0.25,
                 re_sma_rate_nom: float = 0.08, re_sma_rate_sh: float = 0.25):
    """Return analytical int8 energy overhead (nJ/decision) and Zynq-7020 BRAM36/DSP estimates."""
    add8, mul8 = ARITH["int8"]
    add16, mul16 = ARITH["int16"]
    mac8 = add8 + mul8
    mac16 = add16 + mul16

    # 1. Stage-1 Frozen-Synapse Manifold projection: U @ z_t (int8 static weights in small SRAM)
    #    threshold: 1024*d + 4*d = 8,224 params; film: 2048*d + 4*d = 16,416 params
    #    film_in  : film + (105*16 + 8*16 + 16*512) = 16,416 + 10,000 = 26,416 params
    if mode == "threshold":
        u_params = (512 + 512 + 4) * latent_dim
    elif mode == "film":
        u_params = (2 * (512 + 512) + 4) * latent_dim
    else:
        u_params = (2 * (512 + 512) + 4) * latent_dim + (105 * 16 + latent_dim * 16 + 16 * 512)

    u_bytes = u_params  # int8
    e_u_fetch = mem_pj_per_value(max(u_bytes, 8192), 8)
    # Note: when |z_t| ~ 0 (nominal), projection can be gated off; full active cost:
    e_manifold_active_nj = (u_params * (mac8 + e_u_fetch)) / 1e3
    bram_manifold = max(1, int((u_bytes + 4607) // 4608))  # 1 BRAM36 = 4.5 KB

    # 2. Reafference extractor (24 dims: 4 leaky traces + 32-ray warp_predict residual ~ 600 ops)
    e_reaff_nj = (600 * mac16) / 1e3

    # 3. ReS-RMA (64 recurrent multi-timescale ALIF, zero weight writes, 1 tick/decision)
    #    fc_in: 24*64=1536 MACs (dense); fc_rec: rate*64*64 ACs; fc_z+fc_e: rate*64*11 ACs
    res_params = 24 * hidden + hidden * hidden + hidden * (latent_dim + 3)
    e_w_res = mem_pj_per_value(max(res_params, 8192), 8)

    def _res_nj(rate):
        ops_in = 24 * hidden * (mac8 + e_w_res)
        ops_rec = rate * hidden * hidden * (add8 + e_w_res)
        ops_out = rate * hidden * (latent_dim + 3) * (add8 + e_w_res)
        ops_state = hidden * (4 * add16 + 2 * mul16)  # ALIF state in registers
        return (ops_in + ops_rec + ops_out + ops_state) / 1e3

    # 4. Re-SMA (64 ALIF + 512 plastic synapses, 3-factor update every decision, 16-bit plastic W)
    #    fc_in: 24*64; mod: 24*32 + 32*d; plastic W: 64*d = 512 synapses (read + write + 3-factor ops)
    sma_fixed_params = 24 * hidden + 24 * 32 + 32 * latent_dim + latent_dim * 3
    sma_plast_syn = hidden * latent_dim
    e_w_sma = mem_pj_per_value(max(sma_fixed_params + 2 * sma_plast_syn, 8192), 8)
    e_w16_sma = mem_pj_per_value(max(sma_fixed_params + 2 * sma_plast_syn, 8192), 16)

    def _sma_nj(rate):
        ops_in = (24 * hidden + 24 * 32 + 32 * latent_dim) * (mac8 + e_w_sma)
        # 3-factor local update on 512 synapses (read + update + write 16-bit W)
        ops_plast = sma_plast_syn * (3 * mac16 + 2 * e_w16_sma)
        ops_read = sma_plast_syn * (mac16 + e_w16_sma)
        return (ops_in + ops_plast + ops_read) / 1e3

    # 5. CNN-RMA (classic 1D-CNN over 25-step sliding window: Conv1(24->32,k=5) + Conv2(32->32,k=5) + Conv3(32->32,k=5))
    #    Running causally over 25-step buffer (or incremental ring buffer: 25*24 bytes + full dense conv per step)
    #    Even with incremental causal eval (computing last output step of 3-layer k=5 CNN -> receptive field 13):
    #    c1 needs 9 positions (9*5*24*32 = 34,560 MACs), c2 needs 5 positions (5*5*32*32 = 25,600 MACs),
    #    c3 needs 1 position (5*32*32 = 5,120 MACs), fc_z+fc_e (32*11 = 352 MACs) = 65,632 MACs!
    cnn_params = 5 * 24 * 32 + 5 * 32 * 32 + 5 * 32 * 32 + 32 * (latent_dim + 3)
    cnn_macs = 9 * 5 * 24 * 32 + 5 * 5 * 32 * 32 + 5 * 32 * 32 + 32 * (latent_dim + 3)
    e_w_cnn = mem_pj_per_value(max(cnn_params, 8192), 8)
    e_cnn_nj = (cnn_macs * (mac8 + e_w_cnn)) / 1e3

    return {
        "base_snn_v2_nj": SNN_V2_BASE_NJ,
        "manifold_mode": mode,
        "manifold_params": u_params,
        "manifold_active_nj": round(e_manifold_active_nj, 2),
        "reaff_frontend_nj": round(e_reaff_nj, 2),
        "methods": {
            "ReS-RMA": {
                "adapter_params": res_params,
                "plastic_synapses": 0,
                "adapter_nj_nom": round(_res_nj(res_rma_rate_nom) + e_reaff_nj, 2),
                "adapter_nj_shift": round(_res_nj(res_rma_rate_sh) + e_reaff_nj, 2),
                "total_overhead_shift_nj": round(_res_nj(res_rma_rate_sh) + e_reaff_nj + e_manifold_active_nj, 2),
                "pct_of_snn_v2": round(100.0 * (_res_nj(res_rma_rate_sh) + e_reaff_nj + e_manifold_active_nj) / SNN_V2_BASE_NJ, 2),
                "extra_bram36": bram_manifold + 2,
                "extra_dsp48": 6,
                "online_weight_writes_per_dec": 0,
            },
            "Re-SMA": {
                "adapter_params": sma_fixed_params + sma_plast_syn,
                "plastic_synapses": sma_plast_syn,
                "adapter_nj_nom": round(_sma_nj(re_sma_rate_nom) + e_reaff_nj, 2),
                "adapter_nj_shift": round(_sma_nj(re_sma_rate_sh) + e_reaff_nj, 2),
                "total_overhead_shift_nj": round(_sma_nj(re_sma_rate_sh) + e_reaff_nj + e_manifold_active_nj, 2),
                "pct_of_snn_v2": round(100.0 * (_sma_nj(re_sma_rate_sh) + e_reaff_nj + e_manifold_active_nj) / SNN_V2_BASE_NJ, 2),
                "extra_bram36": bram_manifold + 3,
                "extra_dsp48": 10,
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
                "plastic_synapses": 53760 + 2048,
                "extra_bram36": 33,  # F2 (117) - F1 infer+TA (84)
                "extra_dsp48": 94,
                "online_weight_writes_per_dec": 55808,
            },
        },
    }


if __name__ == "__main__":
    print(json.dumps(account_rtma(), indent=2))
