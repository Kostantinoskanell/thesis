"""Exact 45 nm memory-aware energy & FPGA BRAM/DSP accounting for L-RTMA 50 Hz Locomotion Adapters."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from nmc.eval.energy_v2 import ARITH, mem_pj_per_value

# D31 PopSAN t2c_sp base walker compute+mem energy per 50 Hz step (from archive/L9)
POPSAN_BASE_NJ = 26.0


def account_lrtma(res_nom: float, res_sh: float, sma_nom: float, sma_sh: float,
                  in_dim: int = 32, h_res: int = 96, h_sma: int = 64,
                  latent_dim: int = 8, e_dim: int = 6):
    add8, mul8 = ARITH["int8"]
    add16, mul16 = ARITH["int16"]
    mac8 = add8 + mul8
    mac16 = add16 + mul16

    # Physics-anchored Pathway A deployment (use_manifold=False chosen on screening seeds):
    # ZERO extra manifold weights/BRAM! Only reafference frontend (~160 MAC16) + Pathway A (~60 MAC16).
    u_params = 0
    e_man_nj = 0.0
    bram_man = 0

    # Proprioceptive reafference frontend (32 dims, ~160 MAC16) + Pathway A (~60 MAC16)
    e_reaff_nj = (220 * mac16) / 1e3

    # 1. L-ReS-RMA (H=96 dual-bank bipolar ternary spikes, 0 weight writes)
    res_params = in_dim * h_res + h_res * h_res + h_res * (latent_dim + e_dim)
    e_w_res = mem_pj_per_value(max(res_params, 8192), 8)
    bram_res = max(1, int((res_params + 4607) // 4608))

    def _res_nj(rate):
        ops_in = in_dim * h_res * (mac8 + e_w_res)
        ops_rec = rate * h_res * h_res * (add8 + e_w_res)
        ops_out = rate * h_res * (latent_dim + e_dim) * (add8 + e_w_res)
        ops_st = h_res * (4 * add16 + 2 * mul16)
        return (ops_in + ops_rec + ops_out + ops_st) / 1e3

    # 2. L-Re-SMA (H=64 bipolar ALIF + 896 plastic 16-bit synapses: 512 W_z + 384 W_e)
    sma_fixed = in_dim * h_sma + (in_dim * 32 + 32 * latent_dim) + (in_dim * 32 + 32 * e_dim)
    sma_plast = h_sma * (latent_dim + e_dim)  # 896
    e_w_sma = mem_pj_per_value(max(sma_fixed + 2 * sma_plast, 8192), 8)
    e_w16_sma = mem_pj_per_value(max(sma_fixed + 2 * sma_plast, 8192), 16)

    def _sma_nj(rate):
        ops_in = sma_fixed * (mac8 + e_w_sma)
        ops_pl = sma_plast * (3 * mac16 + 2 * e_w16_sma)
        ops_rd = sma_plast * (mac16 + e_w16_sma)
        return (ops_in + ops_pl + ops_rd) / 1e3

    # 3. L-CNN-RMA (3-layer causal 1D-CNN, win=25, receptive field 13)
    cnn_params = 5 * in_dim * 32 + 5 * 32 * 32 + 5 * 32 * 32 + 32 * (latent_dim + e_dim)
    cnn_macs = 9 * 5 * in_dim * 32 + 5 * 5 * 32 * 32 + 5 * 32 * 32 + 32 * (latent_dim + e_dim)
    e_w_cnn = mem_pj_per_value(max(cnn_params, 8192), 8)
    e_cnn_nj = (cnn_macs * (mac8 + e_w_cnn)) / 1e3

    return {
        "base_popsan_nj": POPSAN_BASE_NJ,
        "manifold_params": u_params,
        "manifold_active_nj": round(e_man_nj, 2),
        "reaff_frontend_nj": round(e_reaff_nj, 2),
        "measured_rates": {
            "l_res_rma_nom": round(res_nom, 5),
            "l_res_rma_shift": round(res_sh, 5),
            "wake_ratio": round(res_sh / max(res_nom, 1e-6), 2),
            "l_re_sma_nom": round(sma_nom, 5),
            "l_re_sma_shift": round(sma_sh, 5),
        },
        "methods": {
            "L-ReS-RMA": {
                "adapter_params": res_params,
                "plastic_synapses": 0,
                "adapter_nj_nom": round(_res_nj(res_nom) + e_reaff_nj, 2),
                "adapter_nj_shift": round(_res_nj(res_sh) + e_reaff_nj, 2),
                "total_with_manifold_nj": round(_res_nj(res_sh) + e_reaff_nj + e_man_nj, 2),
                "extra_bram36": bram_man + bram_res,
                "extra_dsp48": 6,
                "online_weight_writes_per_step": 0,
                "cnn_adapter_ratio": round((e_cnn_nj + e_reaff_nj) / (_res_nj(res_sh) + e_reaff_nj), 1),
            },
            "L-Re-SMA": {
                "adapter_params": sma_fixed + sma_plast,
                "plastic_synapses": sma_plast,
                "adapter_nj_nom": round(_sma_nj(sma_nom) + e_reaff_nj, 2),
                "adapter_nj_shift": round(_sma_nj(sma_sh) + e_reaff_nj, 2),
                "total_with_manifold_nj": round(_sma_nj(sma_sh) + e_reaff_nj + e_man_nj, 2),
                "extra_bram36": bram_man + 3,
                "extra_dsp48": 12,
                "online_weight_writes_per_step": sma_plast,
            },
            "L-CNN-RMA": {
                "adapter_params": cnn_params,
                "plastic_synapses": 0,
                "adapter_nj_nom": round(e_cnn_nj + e_reaff_nj, 2),
                "adapter_nj_shift": round(e_cnn_nj + e_reaff_nj, 2),
                "total_with_manifold_nj": round(e_cnn_nj + e_reaff_nj + e_man_nj, 2),
                "extra_bram36": bram_man + 5,
                "extra_dsp48": 16,
                "online_weight_writes_per_step": 0,
            },
            "L-RSTDP_reference": {
                "plastic_synapses": 480 * 128 + 128 * 120,
                "online_weight_writes_per_step": 480 * 128 + 128 * 120,
                "extra_bram36": 28,
                "extra_dsp48": 64,
            },
        },
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stats", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    st = json.loads((ROOT / args.stats).read_text(encoding="utf-8"))["loco"]["meta"]
    res_nom = st["none"]["L-ReS-RMA"]["adapter_rate"]
    sh_c = [c for c in st if c != "none" and "L-ReS-RMA" in st[c]]
    res_sh = sum(st[c]["L-ReS-RMA"]["adapter_rate"] for c in sh_c) / max(len(sh_c), 1)
    sma_nom = st["none"]["L-Re-SMA"]["adapter_rate"]
    sma_sh = sum(st[c]["L-Re-SMA"]["adapter_rate"] for c in sh_c) / max(len(sh_c), 1)
    res = account_lrtma(res_nom, res_sh, sma_nom, sma_sh)
    (ROOT / args.out).write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
