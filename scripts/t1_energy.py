"""T1 energy per 50 Hz control step (E1-v2, the L8 / L-A / L9 accounting imported unchanged).

* spiking students: la_energy.popsan_energy_nj(closed-loop hard spike rates from t1_eval --rates-json,
  layer sizes [n_enc, 256, 128, 128, 120], T = 2), int8 weights in SRAM sized to the model, int32 accumulate,
  int16 state; headline = state in registers (as L9), SRAM-state variant reported too.
* MLPs (teacher, P-MLP, B-MLP): energy_v2.mlp_energy(fc, sc, layernorm_dims=()) (activation cost ignored,
  which favours the MLPs, as in L9).
* B-GRU: priced as its MACs: gates (48 + 128) x 384, head 128-128-128-12, via mlp_energy; the 3 x 128
  elementwise gate products/sums and the sigmoid/tanh are NOT charged (favours the GRU; stated).

  python scripts/t1_energy.py archive/T1_terrain_walker/results/final_rates.json [--tag final] > energy.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from la_energy import SC_REGS, SC_SRAM, popsan_energy_nj  # noqa: E402
from nmc.eval.energy_v2 import mlp_energy  # noqa: E402

FC = {
    "teacher": [(235, 512), (512, 256), (256, 128), (128, 12)],
    "p_mlp": [(235, 256), (256, 128), (128, 128), (128, 12)],
    "b_mlp": [(240, 256), (256, 128), (128, 128), (128, 12)],
    "b_gru": [(48 + 128, 384), (128, 128), (128, 128), (128, 12)],
}


def mlp_nj(kind):
    fc = FC[kind]
    return dict(e_int8_regs_nj=mlp_energy(fc, SC_REGS, layernorm_dims=()).total_nj,
                e_int8_sram_nj=mlp_energy(fc, SC_SRAM, layernorm_dims=()).total_nj,
                macs=sum(i * o for i, o in fc))


def snn_nj(rates, sizes, T=2):
    e_regs, syn = popsan_energy_nj(rates, sizes, T, SC_REGS, 12)
    e_sram, _ = popsan_energy_nj(rates, sizes, T, SC_SRAM, 12)
    return dict(e_int8_regs_nj=e_regs, e_int8_sram_nj=e_sram, synops=syn, enc_rate=rates[0],
                hidden_rate=sum(rates[1:4]) / 3, out_rate=rates[4])


def main():
    rates = json.load(open(sys.argv[1]))
    tag = sys.argv[sys.argv.index("--tag") + 1] if "--tag" in sys.argv else None
    out = {}
    for key, r in rates.items():
        t, name = key.split("|", 1)
        if tag and t != tag:
            continue
        kind = r["kind"]
        if r.get("rates"):
            out[key] = dict(kind=kind, **snn_nj(r["rates"], r["layer_sizes"]))
        else:
            out[key] = dict(kind=kind, **mlp_nj(kind))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
