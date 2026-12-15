"""I11: energy per forecast (all 3 horizons x 32 rays), E1-v2 45 nm accounting (PLAN §5).

SNN: same conventions as scripts/t1s_energy.direct_snn_nj (dense input MACs computed once per decision and held
over the T ticks, event-driven synaptic accumulates per spike x fan-out, LIF update 2 MUL + 3 ADD per neuron and
tick, membrane readout 1 MUL + 1 ADD per output and tick; weights from one SRAM sized to the network), generalised
to 96 readout outputs; spike rates measured on the test split (data/i11/preds_test/spikes_snn_s*.json).
MLP: energy_v2.mlp_energy, int8, no LayerNorm. Scenarios = la_energy.SC_REGS (headline) / SC_SRAM.
Feature extraction and the heuristics are op-count ESTIMATES at int16 (stated per item in the output).

  PYTHONPATH=src python scripts/i11_energy.py
Output: archive/I11_spiking_range_forecaster/analysis/energy.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402

from la_energy import SC_REGS, SC_SRAM  # noqa: E402
from nmc.eval.energy_v2 import ARITH, BITS, mem_pj_per_value, mlp_energy  # noqa: E402

ARCH = ROOT / "archive" / "I11_spiking_range_forecaster"
IN, HID, OUT, T = 198, [256, 256], 96, 2


def snn_nj(rates, sc):
    add_w, mul_w = ARITH[sc.w_prec]
    add_a, _ = ARITH[sc.acc_prec]
    s_add, s_mul = ARITH[sc.state_prec]
    bits, st_bits = BITS[sc.w_prec], BITS[sc.state_prec]
    mac = IN * HID[0]
    held = HID[0]
    pops = list(HID)
    fanout = HID[1:] + [OUT]
    n_w = mac + sum(p * f for p, f in zip(pops, fanout))
    w_mem = mem_pj_per_value(n_w * bits / 8, bits, sc.dram_weights) if sc.memory else 0.0
    synops = sum(r * p * f * T for r, p, f in zip(rates, pops, fanout))
    compute = mac * (mul_w + add_a) + IN * (s_mul + s_add) + synops * add_a
    n_neur = sum(pops)
    compute += n_neur * T * (2 * s_mul + 3 * s_add)
    compute += OUT * T * (s_mul + s_add)
    mem = 0.0
    if sc.memory:
        mem += (mac + synops) * w_mem
        mem += 2 * IN * mem_pj_per_value(8 * 1024, bits)
        if not sc.state_in_regs:
            n_state = 3
            st_size = (n_neur * n_state + held + OUT) * st_bits / 8
            pv = mem_pj_per_value(st_size, st_bits)
            mem += n_neur * T * n_state * 2 * pv + (1 + T) * held * pv + OUT * T * 2 * pv
    return {"e_nj": (compute + mem) / 1e3, "compute_pj": compute, "memory_pj": mem, "synops": synops, "macs": mac,
            "weights": n_w, "rates": list(rates)}


def ops_nj(n_mul, n_add, prec="int16"):
    a, m = ARITH[prec]
    return (n_mul * m + n_add * a) / 1e3


def main():
    sp = ARCH.parent.parent / "data" / "i11" / "preds_test"
    rates = []
    for s in (0, 1, 2):
        f = sp / f"spikes_snn_s{s}.json"
        if f.exists():
            rates.append(json.loads(f.read_text())["rates_per_tick"])
    out = {"protocol": "E1-v2 45 nm (Horowitz), int8 weights, int32 accumulate, int16 state; headline = state in "
                       "registers (as T1S / L9 / F5); per forecast = one decision, all 96 outputs"}
    if rates:
        r = np.mean(rates, 0).tolist()
        out["snn"] = {"rates_mean_per_tick": r, "rates_per_seed": rates,
                      "regs": snn_nj(r, SC_REGS), "sram": snn_nj(r, SC_SRAM),
                      "dense_same_net_regs (rate 1.0)": snn_nj([1.0, 1.0], SC_REGS)["e_nj"]}
    fc = [(IN, 256), (256, 256), (256, OUT)]
    out["mlp_int8"] = {"regs_nj": mlp_energy(fc, SC_REGS, layernorm_dims=()).total_nj,
                       "sram_nj": mlp_energy(fc, SC_SRAM, layernorm_dims=()).total_nj}
    # op-count estimates (int16), per decision
    per_ray_warp = (8, 40)        # rigid transform + polar (CORDIC-like, counted as 4 MUL + 20 ADD) + sort/resample
    n = 32
    out["estimates_int16"] = {
        "note": "op-count estimates, not measured; per ray and lag a rigid warp ~8 MUL + 40 ADD/compare",
        "features_5_lags_nj": ops_nj(5 * n * per_ray_warp[0], 5 * n * (per_ray_warp[1] + 3)),
        "persistence_nj": 0.0,
        "cv_1_lag_nj": ops_nj(n * (per_ray_warp[0] + 3), n * (per_ray_warp[1] + 8)),
        "kalman_nj": ops_nj(n * (per_ray_warp[0] + 20), n * (per_ray_warp[1] + 32 + 25)),
        "blob_nj (<= 4 tracks)": ops_nj(n * 4 + 4 * (24 + 32 * 6), n * 6 + 4 * (24 + 32 * 8)),
    }
    (ARCH / "analysis").mkdir(parents=True, exist_ok=True)
    (ARCH / "analysis" / "energy.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
