"""L9 energy per 50 Hz control step from CLOSED-LOOP spike rates (L8 / L-A accounting, unchanged).

Imports the L-A functions so the numbers are directly comparable with L8 / L-A:
  * spiking walkers: scripts/la_energy.popsan_energy_nj (E1-v2: int8 weights in SRAM sized to
    the model, int32 accumulate, int16 state; state in registers or in SRAM; Gaussian encoder
    fields once per inference + IF encoder neurons per tick; population decoder);
  * CPG walkers: + la_energy.cpg_energy_pj (int16 CPG incl. sensory phase feedback);
  * MLPs: energy_v2.mlp_energy(fc, sc, layernorm_dims=()) -- the 48-128-128-128-12 MLP student
    is exactly L8's int8 MLP (127.4 nJ); the MuJoCo teacher (48-512-256-128-12, swish, mean head
    only) is priced the same way (activation cost ignored, which favours the MLPs);
  * v1 (L5 method): fp32 arithmetic only (SynOp 0.9 pJ, encoder MUL 3.7 pJ, MAC 4.6 pJ).
Usage: from l9_energy import energy_row;  energy_row(result_dict_from_l9_walktest)
"""
from __future__ import annotations

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src")); sys.path.insert(0, os.path.join(ROOT, "scripts"))

from la_energy import SC_REGS, SC_SRAM, cpg_energy_pj, popsan_energy_nj  # noqa: E402
from nmc.eval.energy_v2 import mlp_energy  # noqa: E402

E_AC, E_MAC, E_MUL = 0.9, 4.6, 3.7
MLP_STUDENT_FC = [(48, 128), (128, 128), (128, 128), (128, 12)]
TEACHER_FC = [(48, 512), (512, 256), (256, 128), (128, 12)]


def mlp_row(fc):
    macs = sum(i * o for i, o in fc)
    return dict(e_v1_nj=macs * E_MAC / 1e3, e_int8_regs_nj=mlp_energy(fc, SC_REGS, layernorm_dims=()).total_nj,
                e_int8_sram_nj=mlp_energy(fc, SC_SRAM, layernorm_dims=()).total_nj, macs=macs)


INT8_MLP_STUDENT = mlp_row(MLP_STUDENT_FC)["e_int8_regs_nj"]
INT8_TEACHER = mlp_row(TEACHER_FC)["e_int8_regs_nj"]


def energy_row(r: dict) -> dict:
    """r = one entry of an l9_walktest JSON."""
    if "layer_rates" not in r:
        fc = TEACHER_FC if r["path"] == "teacher" else MLP_STUDENT_FC
        return dict(kind="mlp", **mlp_row(fc))
    rates, sizes, T = r["layer_rates"], r["layer_sizes"], int(r["T"])
    is_cpg = sizes[0] == 500
    act_dim = 17 if is_cpg else 12
    e_regs, syn = popsan_energy_nj(rates, sizes, T, SC_REGS, act_dim)
    e_sram, _ = popsan_energy_nj(rates, sizes, T, SC_SRAM, act_dim)
    cpg = cpg_energy_pj(SC_REGS) / 1e3 if is_cpg else 0.0
    cpg_s = cpg_energy_pj(SC_SRAM) / 1e3 if is_cpg else 0.0
    e_v1 = (syn * E_AC + sizes[0] * E_MUL + sizes[-1] * E_MAC) / 1e3
    return dict(kind="cpg_snn" if is_cpg else "snn", T=T, enc_rate=rates[0],
                hidden_rate=sum(rates[1:4]) / 3, out_rate=rates[4], synops=syn,
                e_v1_nj=e_v1, e_int8_regs_nj=e_regs + cpg, e_int8_sram_nj=e_sram + cpg_s, cpg_nj=cpg,
                ratio_vs_mlp_student=INT8_MLP_STUDENT / (e_regs + cpg),
                ratio_vs_teacher=INT8_TEACHER / (e_regs + cpg))


if __name__ == "__main__":
    print(f"int8 MLP student 48-128-128-128-12: {INT8_MLP_STUDENT:.1f} nJ (L8: 127.4)")
    print(f"int8 MuJoCo teacher 48-512-256-128-12: {INT8_TEACHER:.1f} nJ; v1 {mlp_row(TEACHER_FC)['e_v1_nj']:.1f} nJ")
    print(f"CPG: {cpg_energy_pj(SC_REGS)/1e3:.2f} nJ (regs)")
