"""L8 energy-vs-T for the spiking Go2 walker, from CLOSED-LOOP spike rates.

Reads the per-layer hard spike rates that l8_walktest.py recorded while each policy
walked (Isaac, forced vx=0.5), and prices one inference (one 50 Hz control step):

  v1  (L5 method, Horowitz 45 nm fp32 arithmetic only):
      SynOps = sum_l in_l*out_l*pre_rate_l*T at 0.9 pJ + encoder 480 MUL (3.7 pJ)
      + decoder 120 MAC (4.6 pJ);  MLP = 40,448 MAC x 4.6 pJ = 186.1 nJ.
  v2  (src/nmc/eval/energy_v2.py, memory + precision): int8 weights, int32 accumulators,
      int16 neuron state, weights in SRAM; two variants -- neuron state in SRAM
      (read+write per update) and state in registers (FPGA-like). The MLP is priced with
      mlp_energy() at the same precision (no LayerNorm; ELU cost ignored, which favours
      the MLP). The QNN twin (Yan et al. 2024: ceil(log2(T+1))-bit activations,
      qnn_twin_energy) is the strict baseline.
  Walker-specific terms added to snn_energy() (its built-in encoder term is the nav
  net's, so it is zeroed): Gaussian receptive fields once per inference (480 x
  [3 MUL + 1 ADD]) and 480 soft-reset IF encoder neurons per tick (3 ADD each, state
  read/written like any neuron state); decoder 120 MAC + 12 ADD.

Run (repo root, nmc env): python scripts/l8_energy.py archive/L8_temporal_shrink/walktest.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np

from nmc.eval.energy_v2 import (ARITH, BITS, Scenario, mem_pj_per_value, mlp_energy,
                                qnn_twin_energy, snn_energy)

E_AC, E_MAC, E_MUL = 0.9, 4.6, 3.7
SNN_FC = [(480, 128), (128, 128), (128, 128), (128, 120)]
LIF_SIZES = [128, 128, 128, 120]
N_ENC = 480
MLP_FC = [(48, 128), (128, 128), (128, 128), (128, 12)]
SC_SRAM = Scenario("int8, state in SRAM", w_prec="int8", acc_prec="int32", state_prec="int16")
SC_REGS = Scenario("int8, state in registers", w_prec="int8", acc_prec="int32",
                   state_prec="int16", state_in_regs=True)


def v1_energy(rates, T):
    pre = rates[:4]                      # [enc, fc0, fc1, fc2] are the PRE rates of fc0..fc3
    synops = sum(i * o * r * T for (i, o), r in zip(SNN_FC, pre))
    return (synops * E_AC + N_ENC * E_MUL + 120 * E_MAC) / 1e3, synops


def v2_energy(rates, T, sc):
    pre = rates[:4]
    r = snn_energy(SNN_FC, pre, LIF_SIZES, T, sc, neuron="lif", n_enc_rate=0, n_enc_ttfs=0)
    s_add, s_mul = ARITH[sc.state_prec]
    add_a, mul_w = ARITH[sc.acc_prec][0], ARITH[sc.w_prec][1]
    comp = r.compute_pj + N_ENC * (3 * s_mul + s_add) + N_ENC * T * 3 * s_add
    comp += 120 * (mul_w + add_a) + 12 * add_a
    mem = r.memory_pj
    if sc.memory and not sc.state_in_regs:
        st_bits = BITS[sc.state_prec]
        mem += N_ENC * T * 2 * mem_pj_per_value(N_ENC * st_bits / 8, st_bits)
    return (comp + mem) / 1e3


def main():
    path = Path(sys.argv[1] if len(sys.argv) > 1 else ROOT / "archive/L8_temporal_shrink/walktest.json")
    res = json.loads(path.read_text())
    mlp_v1 = sum(i * o for i, o in MLP_FC) * E_MAC / 1e3
    mlp_sram = mlp_energy(MLP_FC, SC_SRAM, layernorm_dims=()).total_nj
    mlp_regs = mlp_energy(MLP_FC, SC_REGS, layernorm_dims=()).total_nj
    out = []
    for r in res:
        eps = r["episodes"]
        row = dict(name=r["name"], T=r["T"], carry=r["carry"],
                   episodes=len(eps), falls=int(sum(e["fell"] for e in eps)),
                   steps_mean=float(np.mean([e["len"] for e in eps])),
                   height=float(np.mean([e["height_mean"] for e in eps])),
                   height_min=float(np.min([e["height_min"] for e in eps])),
                   vx=float(np.mean([e["vx_mean"] for e in eps])),
                   vx_err=float(np.mean([e["vx_err"] for e in eps])),
                   vy_abs=float(np.mean([e["vy_abs"] for e in eps])),
                   path_m=float(np.mean([e["path_m"] for e in eps])),
                   cot=float(np.mean([e["cot_mech"] for e in eps])))
        if "layer_rates" in r:
            rates, T = r["layer_rates"], r["T"]
            e1, syn = v1_energy(rates, T)
            row.update(enc_rate=rates[0], hidden_rate=float(np.mean(rates[1:])),
                       layer_rates=rates, synops=syn,
                       spikes_per_inf=float(sum(rt * n * T for rt, n in zip(rates, r["layer_sizes"]))),
                       e_v1_nj=e1, ratio_v1=mlp_v1 / e1,
                       e_int8_sram_nj=v2_energy(rates, T, SC_SRAM),
                       e_int8_regs_nj=v2_energy(rates, T, SC_REGS))
            row["ratio_int8_sram"] = mlp_sram / row["e_int8_sram_nj"]
            row["ratio_int8_regs"] = mlp_regs / row["e_int8_regs_nj"]
            q = qnn_twin_energy(MLP_FC, T, SC_REGS, n_hidden=3, layernorm_dims=()).total_nj
            row["qnn_twin_nj"] = q
            row["ratio_vs_qnn_twin"] = q / row["e_int8_regs_nj"]
        else:
            row.update(e_v1_nj=mlp_v1, e_int8_sram_nj=mlp_sram, e_int8_regs_nj=mlp_regs,
                       ratio_v1=1.0, ratio_int8_sram=1.0, ratio_int8_regs=1.0)
        out.append(row)
    (path.parent / "energy_table.json").write_text(json.dumps(out, indent=1))
    hdr = ("| policy | T | carry | falls | steps | height m | vx | vx err | path m | CoT | "
           "enc rate | hidden rate | SynOps | E v1 nJ | MLP/SNN v1 | E int8 regs nJ | MLP/SNN int8 | QNN-twin/SNN |")
    print(hdr)
    print("|" + "---|" * (hdr.count("|") - 1))
    for w in out:
        if "synops" in w:
            print(f"| {w['name']} | {w['T']} | {'yes' if w['carry'] else 'no'} | {w['falls']}/{w['episodes']} | "
                  f"{w['steps_mean']:.0f} | {w['height']:.3f} | {w['vx']:.3f} | {w['vx_err']:.3f} | {w['path_m']:.1f} | "
                  f"{w['cot']:.2f} | {w['enc_rate']:.1%} | {w['hidden_rate']:.1%} | {w['synops']:,.0f} | "
                  f"{w['e_v1_nj']:.1f} | {w['ratio_v1']:.2f}x | {w['e_int8_regs_nj']:.1f} | "
                  f"{w['ratio_int8_regs']:.2f}x | {w['ratio_vs_qnn_twin']:.2f}x |")
        else:
            print(f"| {w['name']} (MLP) | - | - | {w['falls']}/{w['episodes']} | {w['steps_mean']:.0f} | "
                  f"{w['height']:.3f} | {w['vx']:.3f} | {w['vx_err']:.3f} | {w['path_m']:.1f} | {w['cot']:.2f} | - | - | "
                  f"40,448 MAC | {w['e_v1_nj']:.1f} | 1.00x | {w['e_int8_regs_nj']:.1f} | 1.00x | - |")
    print(f"\nMLP: v1 {mlp_v1:.1f} nJ, int8+SRAM state-in-SRAM {mlp_sram:.1f} nJ (same as regs: {mlp_regs:.1f})")


if __name__ == "__main__":
    main()
