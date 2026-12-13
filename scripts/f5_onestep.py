"""F5: teacher-forced one-step agreement of the integer walker with the float walker.

Closed-loop agreement (f5_validate.py) is dominated by the carried state: once one spike differs, the two networks
run on different states for the rest of the episode. Here the float networks are put into the integer model's own
state before every step (V / 2^FE, CUR u_k, VOLT u_k, the spike flags; obs = obs_q / 2^FX), so only one step of
arithmetic differs. Frames: the recorded closed-loop vectors fpga/hls/tv_walker/s{0,1,2} (8,400 control steps).
Reported per comparison: fraction of steps with identical spike counts per layer (all neurons), per-neuron spike
agreement, mean |da| and the fraction of steps where every action word agrees within 1 LSB of the decoder
(s_dec / T) and within 0.05.
Run: python scripts/f5_onestep.py
"""
from __future__ import annotations

import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src")); sys.path.insert(0, os.path.join(ROOT, "scripts"))

import numpy as np

from l9_variants import apply_variant
from nmc.fpga.walker_int import N_ENC, OUT_WORDS, WalkerInt, build_params
from nmc.locomotion.l9_io import load_policy


def frames(wi):
    d = os.path.join(ROOT, "fpga", "hls", "tv_walker", f"s{wi}")
    F = np.fromfile(os.path.join(d, "frames.bin"), "<u4")
    n = int(F[0])
    F = F[1:].reshape(n, 25).astype(np.int64)
    oq = np.empty((n, 48), np.int64)
    oq[:, 0::2] = F[:, 1:] & 0xFFFF
    oq[:, 1::2] = (F[:, 1:] >> 16) & 0xFFFF
    oq = np.where(oq >= 32768, oq - 65536, oq)
    return oq, (F[:, 0] & 1).astype(bool)


def main():
    out = {}
    for wi in range(3):
        ck = os.path.join(ROOT, "assets", "lrtma", f"t2c_sp_s{wi}.pt")
        p = build_params(load_policy(ck))
        u = [p.scales[f"s{k}"] / 2.0 ** p.M for k in range(4)]
        oq, first = frames(wi)
        w = WalkerInt(p); w.reset(1)
        nets = {"float": load_policy(ck), "q8+s16": apply_variant(load_policy(ck), "q8+s16")[0]}
        for nm, net in nets.items():
            net.reset(1)
        rec = {nm: dict(spk_eq=[], neur=[], da=[], lsb=[], d05=[]) for nm in nets}
        lsb = p.scales["s_dec"] / p.T
        for t in range(len(oq)):
            if first[t]:
                w.V[:] = 0
                for L in (w.CUR, w.VOLT, w.SPK):
                    for x in L:
                        x[:] = 0
            st = (w.V.copy(), [c.copy() for c in w.CUR], [v.copy() for v in w.VOLT], [s.copy() for s in w.SPK])
            o = w.step_int(oq[t:t + 1])
            a_int = o["act"][0] / 2.0 ** p.FA
            obs = oq[t] / 2.0 ** p.FX
            for nm, net in nets.items():
                net.v_enc = (st[0] / 2.0 ** p.FE).astype(np.float32)
                net.cur = [(st[1][k] * u[k]).astype(np.float32) for k in range(4)]
                net.volt = [(st[2][k] * u[k]).astype(np.float32) for k in range(4)]
                net.spk = [st[3][k].astype(np.float32) for k in range(4)]
                a = net.act(obs[None])[0]
                r = rec[nm]
                ci = [c[0] for c in o["cnt"][1:]]
                cf = [(lr[0] * net.T).round().astype(int) for lr in net.last_layer_rates]
                r["spk_eq"].append([bool(np.array_equal(x, y)) for x, y in zip(ci, cf)])
                r["neur"].append([float((x == y).mean()) for x, y in zip(ci, cf)])
                da = np.abs(a - a_int)
                r["da"].append(float(da.mean())); r["lsb"].append(bool(da.max() <= lsb * 1.0001 + 2.0 ** -p.FA))
                r["d05"].append(bool(da.max() < 0.05))
        for nm, r in rec.items():
            out[f"s{wi}|{nm}"] = dict(n=len(r["da"]), all_spikes_equal_per_layer=np.mean(r["spk_eq"], 0).tolist(),
                                      neuron_agreement_per_layer=np.mean(r["neur"], 0).tolist(),
                                      mean_abs_da=float(np.mean(r["da"])), frac_within_1_decoder_lsb=float(np.mean(r["lsb"])),
                                      frac_max_da_lt_0p05=float(np.mean(r["d05"])))
            print(wi, nm, {k: (np.round(v, 4).tolist() if isinstance(v, list) else round(v, 4)) for k, v in out[f's{wi}|{nm}'].items()},
                  flush=True)
    path = os.path.join(ROOT, "archive", "F5_walker_fpga", "results", "onestep_agreement.json")
    json.dump(out, open(path, "w"), indent=1)
    print("->", path)


if __name__ == "__main__":
    main()
