"""L-A energy + walking table: CPG-residual walkers vs the MLP teacher and the L8 walkers.

Same accounting as scripts/l8_energy.py (E1 energy v2, src/nmc/eval/energy_v2.py): int8
weights, int32 accumulators, int16 neuron state, weights in one SRAM sized to the model,
LIF update 2 MUL + 3 ADD per neuron per tick, closed-loop hard spike rates. Generalised to
any PopSAN geometry (encoder width, output population), and with the CPG's own cost added
to every CPG policy (spiking or MLP):

  CPG per control step (int16 arithmetic, int16 coefficients):
    command features 3 ADD (|.|); f0 = wf.u 7 MAC; phase update 1 MUL + 3 ADD;
    4 leg phases 4 ADD; sin/cos base harmonic from a 256-entry LUT (2 reads per leg, 8 KB
    SRAM cost); harmonics 2..K by angle addition 4 MUL + 2 ADD per leg per harmonic;
    sensory phase feedback ~60 int16 ops + 1 LUT read; waveform coefficients W.u 12 x (2K+1) x 7 MAC (+ one int16 fetch each, SRAM sized to W);
    synthesis 12 x 2K MAC; m + alpha*o 12 MUL + 12 ADD; + residual 12 ADD; decode df, alpha
    5 MUL + 5 ADD. (Coefficients could be cached while the command is held; NOT assumed.)

Run (repo root): python scripts/la_energy.py archive/LA_cpg_residual/walktest.json [more.json ...]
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

SC_SRAM = Scenario("int8, state in SRAM", w_prec="int8", acc_prec="int32", state_prec="int16")
SC_REGS = Scenario("int8, state in registers", w_prec="int8", acc_prec="int32",
                   state_prec="int16", state_in_regs=True)
TEACHER_FC = [(48, 128), (128, 128), (128, 128), (128, 12)]
CPGMLP_FC = [(50, 128), (128, 128), (128, 128), (128, 17)]
K_HARM = 3


def cpg_energy_pj(sc, K=K_HARM):
    a16, m16 = ARITH["int16"]
    acc = ARITH[sc.acc_prec][0]
    n_coef = 12 * (2 * K + 1) * 7
    mac = 7 + n_coef + 12 * 2 * K
    comp = mac * (m16 + acc)
    comp += 3 * a16 + (m16 + 3 * a16) + 4 * a16 + 4 * (K - 1) * (4 * m16 + 2 * a16)
    comp += 12 * (m16 + a16) + 12 * a16 + 5 * (m16 + a16)
    # sensory phase feedback (charged to every CPG policy, an upper bound for fb_k = 0 arms):
    # s and ds 6 ADD, running mean 1 MUL + 2 ADD, ds / (2 pi f) 1 MUL, atan2 by 16-step CORDIC
    # 48 ADD, sin(phase error) LUT read, coupling 2 MUL + 2 ADD
    comp += 6 * a16 + (m16 + 2 * a16) + m16 + 48 * a16 + 2 * m16 + 2 * a16
    mem = 0.0
    if sc.memory:
        mem += n_coef * mem_pj_per_value(n_coef * 2, 16) + 7 * mem_pj_per_value(8 * 1024, 16)
        mem += 9 * mem_pj_per_value(8 * 1024, 16)                  # trig LUT reads
    return comp + mem


def popsan_energy_nj(rates, sizes, T, sc, act_dim):
    """sizes = [n_enc, h1, h2, h3, n_out_pop]; rates = per-layer hard spike rates per tick."""
    fc = list(zip(sizes[:-1], sizes[1:]))
    n_enc = sizes[0]
    out_pop = sizes[-1]
    r = snn_energy(fc, rates[:len(fc)], sizes[1:], T, sc, neuron="lif", n_enc_rate=0, n_enc_ttfs=0)
    s_add, s_mul = ARITH[sc.state_prec]
    add_a, mul_w = ARITH[sc.acc_prec][0], ARITH[sc.w_prec][1]
    comp = r.compute_pj + n_enc * (3 * s_mul + s_add) + n_enc * T * 3 * s_add
    comp += out_pop * (mul_w + add_a) + act_dim * add_a
    mem = r.memory_pj
    if sc.memory and not sc.state_in_regs:
        st_bits = BITS[sc.state_prec]
        mem += n_enc * T * 2 * mem_pj_per_value(n_enc * st_bits / 8, st_bits)
    syn = sum(i * o * rt * T for (i, o), rt in zip(fc, rates))
    return (comp + mem) / 1e3, syn


def row_from(r):
    eps = r["episodes"]
    row = dict(name=r["name"], kind=r["kind"], T=r["T"], carry=r["carry"], episodes=len(eps),
               falls=int(sum(e["fell"] for e in eps)),
               height=float(np.mean([e["height_mean"] for e in eps])),
               vx=float(np.mean([e["vx_mean"] for e in eps])),
               xy_err=float(np.mean([e["xy_err"] for e in eps if not e["fell"]] or [np.nan])),
               wz_err=float(np.mean([e["wz_err"] for e in eps if not e["fell"]] or [np.nan])),
               path_m=float(np.mean([e["path_m"] for e in eps])),
               power_w=float(np.mean([e["mech_power_w"] for e in eps])),
               cot=float(np.mean([e["cot_mech"] for e in eps if not e["fell"]] or [np.nan])),
               jitter=float(np.mean([e["action_jitter"] for e in eps])))
    # per-command groups (replicated commands in la_walktest_multi.py)
    groups = {}
    for e in eps:
        groups.setdefault(tuple(round(x, 2) for x in e["command"]), []).append(e)
    row["commands"] = {}
    for c, es in groups.items():
        ok = [e for e in es if not e["fell"]]
        row["commands"][str(list(c))] = dict(
            n=len(es), falls=int(sum(e["fell"] for e in es)),
            xy_err=float(np.mean([e["xy_err"] for e in ok])) if ok else float("nan"),
            wz_err=float(np.mean([e["wz_err"] for e in ok])) if ok else float("nan"),
            cot=float(np.mean([e["cot_mech"] for e in ok])) if ok else float("nan"),
            power_w=float(np.mean([e["mech_power_w"] for e in ok])) if ok else float("nan"),
            min_len=int(min(e["len"] for e in es)))
    row["cmds_passed"] = int(sum(v["falls"] == 0 for v in row["commands"].values()))
    row["n_cmds"] = len(groups)
    f05 = row["commands"].get(str([0.5, 0.0, 0.0]))
    if f05:
        row["cot_fwd05"], row["power_fwd05"], row["xy_err_fwd05"] = f05["cot"], f05["power_w"], f05["xy_err"]
    if "residual_abs" in eps[0]:
        row["residual_abs"] = float(np.mean([e["residual_abs"] for e in eps]))
    is_cpg = r["kind"] in ("cpg", "cpgonly")
    cpg_nj = {k: cpg_energy_pj(sc) / 1e3 for k, sc in (("sram", SC_SRAM), ("regs", SC_REGS))}
    if "layer_rates" in r:
        rates, sizes, T = r["layer_rates"], r["layer_sizes"], r["T"]
        act_dim = 17 if is_cpg else 12
        e_s, syn = popsan_energy_nj(rates, sizes, T, SC_SRAM, act_dim)
        e_r, _ = popsan_energy_nj(rates, sizes, T, SC_REGS, act_dim)
        if is_cpg:
            e_s += cpg_nj["sram"]; e_r += cpg_nj["regs"]
        row.update(enc_rate=rates[0], hidden_rate=float(np.mean(rates[1:])), layer_rates=rates,
                   synops=syn, e_int8_sram_nj=e_s, e_int8_regs_nj=e_r,
                   cpg_nj=cpg_nj["regs"] if is_cpg else 0.0,
                   qnn_twin_nj=qnn_twin_energy(TEACHER_FC, T, SC_REGS, n_hidden=3, layernorm_dims=()).total_nj)
    elif r["kind"] == "cpg":          # MLP + CPG residual
        row.update(e_int8_sram_nj=mlp_energy(CPGMLP_FC, SC_SRAM, layernorm_dims=()).total_nj + cpg_nj["sram"],
                   e_int8_regs_nj=mlp_energy(CPGMLP_FC, SC_REGS, layernorm_dims=()).total_nj + cpg_nj["regs"],
                   cpg_nj=cpg_nj["regs"])
    elif r["kind"] == "cpgonly":
        row.update(e_int8_sram_nj=cpg_nj["sram"], e_int8_regs_nj=cpg_nj["regs"], cpg_nj=cpg_nj["regs"])
    else:                             # MLP teacher
        row.update(e_int8_sram_nj=mlp_energy(TEACHER_FC, SC_SRAM, layernorm_dims=()).total_nj,
                   e_int8_regs_nj=mlp_energy(TEACHER_FC, SC_REGS, layernorm_dims=()).total_nj)
    mlp = mlp_energy(TEACHER_FC, SC_REGS, layernorm_dims=()).total_nj
    row["mlp_over_policy"] = mlp / row["e_int8_regs_nj"]
    return row


def main():
    paths = [Path(p) for p in sys.argv[1:]] or [ROOT / "archive/LA_cpg_residual/walktest.json"]
    rows = []
    for p in paths:
        for r in json.loads(p.read_text()):
            rw = row_from(r); rw["source"] = p.name
            rows.append(rw)
    out = paths[0].parent / ("energy_" + paths[0].stem + ".json")
    out.write_text(json.dumps(rows, indent=1))
    print("| policy | T | carry | cmds passed | falls | height | xy err | fwd0.5 power W | fwd0.5 CoT | jitter | enc rate | hidden rate | "
          "SynOps | E int8 regs nJ | E int8 SRAM nJ | int8-MLP / policy |")
    print("|---" * 16 + "|")
    for w in rows:
        sp = "synops" in w
        print(f"| {w['name']} | {w['T'] or '-'} | {'yes' if w['carry'] else 'no'} | {w['cmds_passed']}/{w['n_cmds']} | {w['falls']}/{w['episodes']} | "
              f"{w['height']:.3f} | {w['xy_err']:.3f} | {w.get('power_fwd05', float('nan')):.1f} | {w.get('cot_fwd05', float('nan')):.3f} | {w['jitter']:.3f} | "
              + (f"{w['enc_rate']:.1%} | {w['hidden_rate']:.1%} | {w['synops']:,.0f} | " if sp else "- | - | - | ")
              + f"{w['e_int8_regs_nj']:.1f} | {w['e_int8_sram_nj']:.1f} | {w['mlp_over_policy']:.2f}x |")
    print("\n| policy | " + " | ".join(rows[0]["commands"].keys()) + " |")
    print("|---" * (len(rows[0]["commands"]) + 1) + "|")
    for w in rows:
        cells = []
        for c, v in w["commands"].items():
            cells.append(f"{v['falls']}/{v['n']} fell (min len {v['min_len']})" if v["falls"] else
                         f"{v['xy_err']:.2f} (yaw {v['wz_err']:.2f}), CoT {v['cot']:.2f}")
        print(f"| {w['name']} | " + " | ".join(cells) + " |")
    print(f"\nCPG cost per step: regs {cpg_energy_pj(SC_REGS)/1e3:.2f} nJ, SRAM {cpg_energy_pj(SC_SRAM)/1e3:.2f} nJ; "
          f"int8 MLP teacher {mlp_energy(TEACHER_FC, SC_REGS, layernorm_dims=()).total_nj:.1f} nJ; "
          f"int8 MLP+CPG net {mlp_energy(CPGMLP_FC, SC_REGS, layernorm_dims=()).total_nj:.1f} nJ")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
