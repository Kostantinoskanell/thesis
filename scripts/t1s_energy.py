"""T1-S energy per 50 Hz control step for the direct-input spiking actor (terrain_snn2.DirectSNN), E1-v2 accounting
(45 nm Horowitz constants, int8 weights / int32 accumulate / int16 state; src/nmc/eval/energy_v2.py primitives,
same conventions as energy_v2.snn_direct_energy, generalised to any number of hidden layers + an optional spiking
scan encoder + either readout). Headline = state in registers (as L9 / F5); SRAM-state variant reported too.

Priced per control step (T ticks):
  * input normalisation: 1 MUL + 1 ADD per input (state precision);
  * dense analog MACs, computed ONCE per step and held over the T ticks (DirectSNN computes W x once):
      no scan encoder : in_dim x h0;  with scan encoder: scan(187) x n_enc + proprio(48) x h0;
    the held currents cost one write + T reads each unless state is in registers;
  * event-driven synaptic ops (ACs) per tick: spikes of each spiking population x its fan-out
    (enc -> h0, h_k -> h_{k+1}, h_last -> 12 membrane readout or -> out pop), one weight fetch each;
  * neuron update per spiking neuron per tick: LIF 2 MUL + 3 ADD (c, v leak, reset, compare); ALIF + 1 MUL + 2 ADD;
    state (c, v[, a]) read + written per tick unless in registers;
  * membrane readout: 12 x T x (1 MUL + 1 ADD); count readout: dense 120 x 12 decode once per step.
Rates = per-layer hard spike rates per tick from t1_eval --rates-json, in DirectSNN.layer_sizes() order.

  python scripts/t1s_energy.py --rates assets/.../rates.json --key "tag|arm" --arm p_dsnn+scan64
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from la_energy import SC_REGS, SC_SRAM  # noqa: E402
from nmc.eval.energy_v2 import ARITH, BITS, mem_pj_per_value, mlp_energy  # noqa: E402


def direct_snn_nj(arm: str, rates, sc, T=None):
    from nmc.locomotion.terrain_students import TerrainStudent
    s = TerrainStudent(arm)
    net = s.net
    T = T or net.T
    sizes = net.layer_sizes()
    assert len(rates) >= len(sizes), (rates, sizes)
    add_w, mul_w = ARITH[sc.w_prec]
    add_a, _ = ARITH[sc.acc_prec]
    s_add, s_mul = ARITH[sc.state_prec]
    bits, st_bits = BITS[sc.w_prec], BITS[sc.state_prec]
    hidden = [L.n for L in net.layers]
    in_dim = s.in_dim
    # dense MACs (once per step) and their held currents
    if net.enc is not None:
        n_enc = net.enc.n
        mac = (in_dim - net.proprio_dim) * n_enc + net.proprio_dim * hidden[0]
        held = n_enc + hidden[0]
        pops = [n_enc] + hidden
        fanout = [hidden[0]] + hidden[1:] + [12 if net.readout == "mem" else net.out_layer.n]
    else:
        mac = in_dim * hidden[0]
        held = hidden[0]
        pops = list(hidden)
        fanout = hidden[1:] + [12 if net.readout == "mem" else net.out_layer.n]
    n_w = mac + sum(p * f for p, f in zip(pops, fanout))
    if net.readout == "cnt":
        pops = pops + [net.out_layer.n]
        n_w += net.out_layer.n * 12
    w_mem = mem_pj_per_value(n_w * bits / 8, bits, sc.dram_weights) if sc.memory else 0.0
    # synaptic ACs per step
    synops = sum(r * p * f * T for r, p, f in zip(rates, pops, fanout))
    compute = mac * (mul_w + add_a) + in_dim * (s_mul + s_add) + synops * add_a
    n_neur = sum(pops)
    alif = net.layers[0].alif
    per_neuron = (2 * s_mul + 3 * s_add) + ((s_mul + 2 * s_add) if alif else 0.0)
    compute += n_neur * T * per_neuron
    if net.readout == "mem":
        compute += 12 * T * (s_mul + s_add)
    else:
        compute += net.out_layer.n * 12 * (mul_w + add_a)
    mem = 0.0
    if sc.memory:
        mem += (mac + synops) * w_mem
        mem += 2 * in_dim * mem_pj_per_value(8 * 1024, bits)            # input buffer write + read
        if net.readout == "cnt":
            mem += net.out_layer.n * 12 * w_mem
        if not sc.state_in_regs:
            n_state = 3 + (1 if alif else 0)
            st_size = (n_neur * n_state + held + 12) * st_bits / 8
            pv = mem_pj_per_value(st_size, st_bits)
            mem += n_neur * T * n_state * 2 * pv + (1 + T) * held * pv + 12 * T * 2 * pv
    return dict(e_nj=(compute + mem) / 1e3, compute_pj=compute, memory_pj=mem, synops=synops, macs=mac,
                weights=n_w, rates=list(rates)[:len(pops)], sizes=pops, T=T)


def mlp_nj(fc, sc):
    return mlp_energy(fc, sc, layernorm_dims=()).total_nj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rates", required=True)
    ap.add_argument("--key", action="append", required=True, help="tag|name in the rates json; repeatable")
    a = ap.parse_args()
    R = json.load(open(a.rates))
    out = {"teacher_int8_regs_nj": mlp_nj([(235, 512), (512, 256), (256, 128), (128, 12)], SC_REGS),
           "p_mlp_int8_regs_nj (reference row)": mlp_nj([(235, 256), (256, 128), (128, 128), (128, 12)], SC_REGS)}
    for k in a.key:
        r = R[k]
        out[k] = {"regs": direct_snn_nj(r["kind"], r["rates"], SC_REGS),
                  "sram": direct_snn_nj(r["kind"], r["rates"], SC_SRAM)}
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
