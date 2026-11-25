"""E1 energy re-cost of the T2 direct-input + membrane-readout spiking students
(archive/T2_student_v2/seeds_energy, task 3).

Two stages:

  --measure  (WSL GPU or CPU; needs the T2 dataset cache, NMC_T2_DATA / NMC_T2_CACHE as for
             t2_train_snn_seq.py). Runs every student with the REFERENCE PyTorch LIFNet path
             (the one the closed-loop evaluator uses, not the Triton kernel) on the held-out
             validation decisions of the seed-0 split (135 episodes, 44,442 decisions, faults
             on, exactly the trainer's val set) and counts spikes per decision per hidden layer.
             Also: ReLU zero fraction (gamma) of MLP r9 + motion on the same decisions (with
             its own motion input), the old rate/vote student's per-tick rates, and an exactness
             check that the direct input is constant across ticks (so the first-layer current
             W x can be computed once per decision and held).
             -> archive/T2_student_v2/seeds_energy/spikes.json
  (default)  pure arithmetic with src/nmc/eval/energy_v2.py on spikes.json + the closed-loop
             rates in archive/T2_student_v2/eval_r3.csv -> energy.md

Run:  NMC_T2_DATA=~/t2data NMC_T2_CACHE=~/t2cache python scripts/t2_energy_recost.py --measure
      python scripts/t2_energy_recost.py
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np

OUT = ROOT / "archive" / "T2_student_v2" / "seeds_energy"
CK = "assets/t2/carry"
TS = (20, 10, 5, 2, 1)
# direct + membrane reset students: T -> list of checkpoints (seed order 0, 1, 2)
DM = {20: ["seq_T20_reset_dm", "seq_T20_reset_dm_seed1", "seq_T20_reset_dm_seed2"],
      10: ["seq_T10_reset_dm", "seq_T10_reset_dm_seed1", "seq_T10_reset_dm_seed2"],
      5: ["seq_T5_reset_dm", "seq_T5_reset_dm_seed1", "seq_T5_reset_dm_seed2"],
      2: ["seq_T2_reset_dm"],
      1: ["seq_T1_reset_dm", "seq_T1_reset_dm_seed1", "seq_T1_reset_dm_seed2"]}
KD = {20: ["seq_T20_reset_dm_kd"], 5: ["seq_T5_reset_dm_kd"]}
OLD_SNN = "assets/t2/snn_nomotion_seed0.pt"
MLP_R9 = "assets/t2/mlp_r9_motion.pt"
FAMS = ("dropout", "sensor_bias", "sensor_range", "goal_drift")


# ----------------------------------------------------------------------------- measure
def measure(args):
    import torch
    import t2_data
    import t2_train_snn_seq as tr
    from nmc.controllers.snn import LIFNet
    from nmc.controllers.mlp import MLPPolicy
    from nmc.encoding.spike_encoding import encode_nav_obs_direct
    torch.set_num_threads(1)
    dev = torch.device(args.device)

    def load(motion):
        cdir = os.environ.get("NMC_T2_CACHE", "")
        f = Path(cdir) / f"t2_r0123456789_f1_m{int(motion)}_s0_{'-'.join(FAMS)}.npz" if cdir else None
        if f is not None and f.exists():
            z = np.load(f)
            return z["X"], z["E"]
        X, yh, ys, E, R = t2_data.build(list(range(10)), faults=True, motion=motion, seed=0, families=FAMS)
        return X, E

    X, E = load(False)
    rng = np.random.default_rng(0)              # identical val split to the trainers (seed 0)
    eps = np.unique(E)
    val_eps = set(rng.choice(eps, max(1, len(eps) // 10), replace=False).tolist())
    va = np.array([e in val_eps for e in E])
    Xv = X[va]
    if args.max_n and len(Xv) > args.max_n:
        Xv = Xv[np.random.default_rng(1).choice(len(Xv), args.max_n, replace=False)]
    print(f"val decisions: {len(Xv)} of {int(va.sum())}", flush=True)
    res = {"n_decisions": int(len(Xv)), "students": {}}

    # 1) exactness: direct input constant across ticks -> layer-1 current identical per tick
    ex = {}
    for T in (20, 5):
        r = encode_nav_obs_direct(Xv[0], T)
        ex[f"encode_nav_obs_direct_T{T}_all_ticks_equal"] = bool(np.all(r == r[0:1]))
    ck = torch.load(ROOT / CK / "seq_T20_reset_dm.pt", weights_only=False)
    net = LIFNet(ck["in_dim"], tuple(ck["hidden"]), ck["n_pops"], ck["pop_size"], neuron="alif",
                 readout="membrane")
    net.load_state_dict(ck["state_dict"]); net.eval()
    xs = torch.as_tensor(np.stack([encode_nav_obs_direct(o, 20) for o in Xv[:256]]), dtype=torch.float32)
    with torch.no_grad():
        I = torch.stack([net.fc[0](xs[:, t]) for t in range(20)])      # per tick, as forward()
    ex["layer1_current_bitwise_equal_across_ticks_256obs"] = bool(torch.equal(I, I[0:1].expand_as(I)))
    ex["layer1_has_bias"] = net.fc[0].bias is not None
    tr.ENCODING = "direct"
    feat_np = np.stack([encode_nav_obs_direct(o, 1)[0] for o in Xv[:256]])
    feat_t = tr.direct_features(torch.as_tensor(Xv[:256]), motion=False).numpy()
    ex["trainer_vs_eval_direct_features_maxabs"] = float(np.abs(feat_np - feat_t).max())
    res["exactness"] = ex
    print(json.dumps(ex), flush=True)

    xg = torch.as_tensor(Xv, device=dev)

    def run_net(path, chunk=4096):
        ck = torch.load(ROOT / path, weights_only=False)
        net = LIFNet(ck["in_dim"], tuple(ck["hidden"]), ck["n_pops"], ck["pop_size"],
                     neuron=ck.get("neuron", "lif"), readout=ck.get("readout", "vote")).to(dev)
        net.load_state_dict(ck["state_dict"]); net.eval()
        T = ck["tsteps"]
        tr.ENCODING = ck.get("encoding", "rate")
        gen = torch.Generator(device=dev); gen.manual_seed(0)
        nl = len(net.lif)
        cnt = [[] for _ in range(nl)]
        silent = [[] for _ in range(nl)]          # fraction of neurons with 0 spikes in a decision
        enc_cnt = []
        with torch.no_grad():
            for k in range(0, len(xg), chunk):
                x = tr.torch_encode(xg[k:k + chunk], T, motion=False, gen=gen)
                out, spikes = net(x)
                for li in range(nl):
                    per_n = torch.stack([s[li] for s in spikes]).sum(0)          # (B, N) counts
                    cnt[li].append(per_n.sum(1).cpu().numpy())
                    silent[li].append((per_n == 0).float().mean(1).cpu().numpy())
                if tr.ENCODING == "rate":
                    enc_cnt.append(x.sum((0, 2)).cpu().numpy())
        cnt = [np.concatenate(c) for c in cnt]
        d = {"T": T, "encoding": tr.ENCODING, "readout": ck.get("readout", "vote"),
             "in_dim": ck["in_dim"], "hidden": list(ck["hidden"]),
             "spikes_per_decision": [float(c.mean()) for c in cnt],
             "spikes_p95": [float(np.percentile(c, 95)) for c in cnt],
             "silent_frac": [float(np.concatenate(z).mean()) for z in silent],
             "rate_per_tick": [float(c.mean() / (T * n)) for c, n in
                               zip(cnt, [m.out_features for m in net.fc[:nl]])]}
        if enc_cnt:
            e = np.concatenate(enc_cnt)
            d["enc_spikes_per_decision"] = float(e.mean())
            d["enc_rate_per_tick"] = float(e.mean() / (T * ck["in_dim"]))
        return d

    names = [n for T in TS for n in DM[T]] + [n for T in KD for n in KD[T]]
    for n in names:
        p = f"{CK}/{n}.pt"
        if not (ROOT / p).exists():
            print(f"skip (missing) {p}", flush=True)
            continue
        res["students"][f"snn:{p}"] = run_net(p)
        print(n, res["students"][f"snn:{p}"]["spikes_per_decision"], flush=True)
    res["students"][f"snn:{OLD_SNN}"] = run_net(OLD_SNN)
    print("old", res["students"][f"snn:{OLD_SNN}"], flush=True)

    # 2) MLP r9 + motion: ReLU zero fraction on the same decisions (its own motion input)
    Xm, Em = load(True)
    assert np.array_equal(Xm[:, :37], X[:, :37])
    Xmv = Xm[va]
    if args.max_n and len(Xmv) > args.max_n:
        Xmv = Xmv[np.random.default_rng(1).choice(len(Xmv), args.max_n, replace=False)]
    ck = torch.load(ROOT / MLP_R9, weights_only=False)
    pol = MLPPolicy(ck["obs_dim"], 4, hidden=tuple(ck.get("hidden", (512, 512))))
    pol.load_state_dict(ck["state_dict"]); pol.eval()
    zs = []
    with torch.no_grad():
        z = torch.as_tensor(Xmv)
        for m in pol.body:
            z = m(z)
            if isinstance(m, torch.nn.ReLU):
                zs.append(float((z == 0).float().mean()))
    res["mlp_r9"] = {"obs_dim": int(ck["obs_dim"]), "relu_zero_frac": zs, "gamma": float(np.mean(zs))}
    print("mlp r9", res["mlp_r9"], flush=True)
    (OUT / "spikes.json").write_text(json.dumps(res, indent=1))


# ----------------------------------------------------------------------------- price
def closed_loop_rates():
    """mean hidden rate per neuron per tick (evaluator column) and success, per student."""
    rows = list(csv.DictReader(open(ROOT / "archive" / "T2_student_v2" / "eval_r3.csv")))
    by = {}
    for r in rows:
        by.setdefault(r["student"], []).append(r)
    out = {}
    for s, rr in by.items():
        rates = [float(r["rate"]) for r in rr if r["rate"] not in ("", None)]
        out[s] = {"n": len(rr), "success": float(np.mean([int(r["reached"]) for r in rr])),
                  "rate": float(np.mean(rates)) if rates else float("nan")}
    return out


def price():
    from nmc.eval.energy_v2 import (DEFAULT_SCENARIOS, mlp_energy, snn_energy, snn_direct_energy,
                                    qnn_twin_energy, twin_bits)
    sp = json.loads((OUT / "spikes.json").read_text())
    cl = closed_loop_rates()
    SRAM, REGS = DEFAULT_SCENARIOS[3], DEFAULT_SCENARIOS[4]
    E1_MLP_FC = [(37, 512), (512, 512), (512, 4), (512, 1)]     # E1 rows (incl. value head)
    R9_FC = [(sp["mlp_r9"]["obs_dim"], 512), (512, 512), (512, 4)]   # T2 MLP r9 (policy only)
    GAMMA_E1 = 0.561
    g_r9 = sp["mlp_r9"]["gamma"]
    nj = lambda r: (r.compute_pj + r.memory_pj) / 1e3

    # references, E1 conventions (checked against the published E1 / E1c numbers)
    ref = {"dense int8 MLP (E1, 37-512-512-4+v)": nj(mlp_energy(E1_MLP_FC, SRAM)),
           "sparse int8 MLP, gamma 0.561 (E1 shape)": nj(qnn_twin_energy(
               E1_MLP_FC, 20, SRAM, a_bits=8, mul_scaling="int8", gamma=GAMMA_E1)),
           f"dense int8 MLP r9 (T2, {R9_FC[0][0]}-512-512-4)": nj(mlp_energy(R9_FC, SRAM)),
           f"sparse int8 MLP r9, measured gamma {g_r9:.3f}": nj(qnn_twin_energy(
               R9_FC, 20, SRAM, a_bits=8, mul_scaling="int8", gamma=g_r9))}
    twins = {T: {"dense twin (E1)": nj(qnn_twin_energy(E1_MLP_FC, T, SRAM)),
                 "sparse twin g0.561 (E1)": nj(qnn_twin_energy(E1_MLP_FC, T, SRAM, gamma=GAMMA_E1)),
                 "dense twin (r9)": nj(qnn_twin_energy(R9_FC, T, SRAM)),
                 "sparse twin (r9, meas. g)": nj(qnn_twin_energy(R9_FC, T, SRAM, gamma=g_r9))}
             for T in TS}
    assert abs(ref["dense int8 MLP (E1, 37-512-512-4+v)"] - 2037) < 1.0
    assert abs(twins[20]["dense twin (E1)"] - 2012) < 1.0 and abs(twins[20]["sparse twin g0.561 (E1)"] - 967) < 1.5

    def dm_rows(name_list, T):
        rows = []
        for n in name_list:
            key = f"snn:{CK}/{n}.pt"
            if key not in sp["students"]:
                continue
            d = sp["students"][key]
            s1, s2 = d["spikes_per_decision"]
            c = cl.get(key, {})
            # closed-loop scaling: the evaluator logs mean(L1, L2) rate; keep the offline
            # L1:L2 ratio and rescale both so their mean matches closed loop
            off_mean = 0.5 * (d["rate_per_tick"][0] + d["rate_per_tick"][1])
            k = c.get("rate", float("nan")) / off_mean if off_mean > 0 else float("nan")
            e = {}
            for tag, hold in (("tick", False), ("hold", True)):
                for sc_tag, sc in (("sram", SRAM), ("regs", REGS)):
                    e[f"{tag}_{sc_tag}"] = nj(snn_direct_energy(41, (512, 512), 4, (s1, s2), T, sc,
                                                                hold_input=hold))
                    if np.isfinite(k):
                        e[f"{tag}_{sc_tag}_cl"] = nj(snn_direct_energy(41, (512, 512), 4,
                                                                       (s1 * k, s2 * k), T, sc,
                                                                       hold_input=hold))
            # strict structural QNN twin of THIS net: 41-512-512-4, B(T)-bit activations, int8
            # input, no LayerNorm, zero-skipping at the SNN's own silent-neuron fraction of L1
            g_self = d["silent_frac"][0]
            e["self_twin"] = nj(qnn_twin_energy([(41, 512), (512, 512), (512, 4)], T, SRAM,
                                                gamma=g_self, layernorm_dims=()))
            e["self_twin_dense"] = nj(qnn_twin_energy([(41, 512), (512, 512), (512, 4)], T, SRAM,
                                                      layernorm_dims=()))
            rows.append({"name": n, "T": T, "s1": s1, "s2": s2, "silent1": g_self,
                         "silent2": d["silent_frac"][1], "r1": d["rate_per_tick"][0],
                         "r2": d["rate_per_tick"][1], "cl_rate": c.get("rate", float("nan")),
                         "off_mean_rate": off_mean, "cl_scale": k,
                         "success": c.get("success", float("nan")), "n_eval": c.get("n", 0),
                         "macs_l1": 41 * 512 * T, "synops": s1 * 512 + s2 * 4, **e})
        return rows

    rows = {T: dm_rows(DM[T], T) for T in TS}
    kd_rows = {T: dm_rows(KD[T], T) for T in KD}
    old = sp["students"][f"snn:{OLD_SNN}"]
    old_pre = [old["enc_rate_per_tick"], old["rate_per_tick"][0], old["rate_per_tick"][1]]
    OLD_FC = [(73, 512), (512, 512), (512, 64)]
    old_e = {"sram": nj(snn_energy(OLD_FC, old_pre, [512, 512, 64], 20, SRAM)),
             "regs": nj(snn_energy(OLD_FC, old_pre, [512, 512, 64], 20, REGS))}

    def ms(v):
        v = [x for x in v if np.isfinite(x)]
        if not v:
            return "–"
        return f"{np.mean(v):.0f}" if len(v) == 1 else f"{np.mean(v):.0f} ± {np.std(v, ddof=1):.0f}"

    L = ["# Energy re-cost of the direct-input + membrane-readout SNN students (E1 model v2)\n",
         "Generated by `scripts/t2_energy_recost.py` (pricing: `src/nmc/eval/energy_v2.py`, "
         "new function `snn_direct_energy`; spike counts: `spikes.json`).\n",
         f"Spike counts: reference PyTorch `LIFNet` on the {sp['n_decisions']:,} held-out validation "
         "decisions of the seed-0 split (faults on). Closed-loop column: the evaluator's mean "
         "hidden rate per neuron per tick (mean of the two hidden layers) over the 150 paired "
         "faulted episodes (`eval_r3.csv`).\n",
         "## Exactness of the hold-the-input variant\n"]
    for k, v in sp["exactness"].items():
        L.append(f"* `{k}`: {v}")
    L += ["",
          "## Measured activity per decision\n",
          "| student | T | L1 spikes | L2 spikes | L1 rate/tick | L2 rate/tick | mean rate offline | mean rate closed loop | L1 MACs (per tick) | SynOps L2+L3 |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for T in TS:
        for r in rows[T] + kd_rows.get(T, []):
            L.append(f"| {r['name']} | {T} | {r['s1']:.1f} | {r['s2']:.1f} | {r['r1']:.4f} | {r['r2']:.4f} | "
                     f"{r['off_mean_rate']:.4f} | {r['cl_rate']:.4f} | {r['macs_l1']:,} | {r['synops']:,.0f} |")
    L.append(f"| snn_nomotion_seed0 (old, rate/vote) | 20 | {old['spikes_per_decision'][0]:.1f} | "
             f"{old['spikes_per_decision'][1]:.1f} | {old['rate_per_tick'][0]:.4f} | {old['rate_per_tick'][1]:.4f} | "
             f"enc {old['enc_rate_per_tick']:.4f} | {cl.get('snn:' + OLD_SNN, {}).get('rate', float('nan')):.4f} | – | – |")
    L += ["",
          "## Reference rows (nJ per decision, int8 weights, SRAM, E1 conventions)\n",
          "| reference | nJ |", "|---|---|"]
    for k, v in ref.items():
        L.append(f"| {k} | {v:.0f} |")
    L.append(f"| old SNN student (rate/vote, T = 20), state SRAM / registers | {old_e['sram']:.0f} / {old_e['regs']:.0f} |")
    L += ["", "QNN twins (B = ceil(log2(T+1)) bit activations, E1c model):\n",
          "| T | B | dense twin (E1 shape) | sparse twin γ = 0.561 (E1 shape) | dense twin (r9 shape) | sparse twin (r9 shape, measured γ) |",
          "|---|---|---|---|---|---|"]
    for T in TS:
        t = twins[T]
        L.append(f"| {T} | {twin_bits(T)} | {t['dense twin (E1)']:.0f} | {t['sparse twin g0.561 (E1)']:.0f} | "
                 f"{t['dense twin (r9)']:.0f} | {t['sparse twin (r9, meas. g)']:.0f} |")
    L += ["",
          "## SNN energy per decision (nJ; mean ± SD over training seeds; offline spike counts)\n",
          "`tick` = first-layer analog MAC recomputed every tick (41 × 512 × T); `hold` = computed "
          "once per decision and held (exact, see above). SRAM = neuron state in SRAM; regs = "
          "neuron state in registers.\n",
          "| T | seeds | tick, SRAM | tick, regs | **hold, SRAM** | **hold, regs** | dense int8 MLP (E1) | sparse MLP γ 0.561 | sparse twin γ 0.561 | hold-SRAM vs sparse MLP | hold-SRAM vs sparse twin |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    summary = {}
    for T in TS:
        rr = rows[T]
        if not rr:
            continue
        hs = np.mean([r["hold_sram"] for r in rr])
        summary[T] = {k: [r[k] for r in rr] for k in ("tick_sram", "tick_regs", "hold_sram", "hold_regs",
                                                       "tick_sram_cl", "hold_sram_cl", "hold_regs_cl")
                      if all(k in r for r in rr)}
        sm = ref["sparse int8 MLP, gamma 0.561 (E1 shape)"]
        st = twins[T]["sparse twin g0.561 (E1)"]
        L.append(f"| {T} | {len(rr)} | {ms([r['tick_sram'] for r in rr])} | {ms([r['tick_regs'] for r in rr])} | "
                 f"**{ms([r['hold_sram'] for r in rr])}** | **{ms([r['hold_regs'] for r in rr])}** | "
                 f"{ref['dense int8 MLP (E1, 37-512-512-4+v)']:.0f} | {sm:.0f} | {st:.0f} | "
                 f"{sm / hs:.2f}× | {st / hs:.2f}× |")
    for T in KD:
        for r in kd_rows[T]:
            L.append(f"| {T} (KD) | 1 | {r['tick_sram']:.0f} | {r['tick_regs']:.0f} | {r['hold_sram']:.0f} | "
                     f"{r['hold_regs']:.0f} | | | | | |")
    L += ["", "Ratios > 1 mean the SNN is cheaper.\n",
          "## Against its own structural QNN twin\n",
          "Twin = the same 41-512-512-4 shape, int8 weights, B = ceil(log2(T+1))-bit activations "
          "(an SNN neuron's spike count over T ticks), int8 analog input, no LayerNorm, and "
          "zero-skipping at the SNN's own measured fraction of L1 neurons that stay silent for the "
          "whole decision (so the twin is exactly as sparse as the SNN, Yan et al.'s fair "
          "baseline).\n",
          "| T | L1 silent / decision | L2 silent / decision | SNN hold, SRAM | twin, zero-skipping | twin, dense | SNN advantage vs zero-skipping twin |",
          "|---|---|---|---|---|---|---|"]
    for T in TS:
        rr = rows[T]
        if rr:
            L.append(f"| {T} | {ms([100 * r['silent1'] for r in rr])}% | {ms([100 * r['silent2'] for r in rr])}% | "
                     f"{ms([r['hold_sram'] for r in rr])} | {ms([r['self_twin'] for r in rr])} | "
                     f"{ms([r['self_twin_dense'] for r in rr])} | "
                     f"{np.mean([r['self_twin'] / r['hold_sram'] for r in rr]):.2f}× |")
    L += ["",
          "## Same, with spike counts rescaled to the closed-loop rate (sensitivity)\n",
          "| T | hold, SRAM (CL) | hold, regs (CL) | tick, SRAM (CL) | closed-loop / offline rate |",
          "|---|---|---|---|---|"]
    for T in TS:
        rr = rows[T]
        if rr and all("hold_sram_cl" in r for r in rr):
            L.append(f"| {T} | {ms([r['hold_sram_cl'] for r in rr])} | {ms([r['hold_regs_cl'] for r in rr])} | "
                     f"{ms([r['tick_sram_cl'] for r in rr])} | {ms([100 * r['cl_scale'] for r in rr])}% |")
    # breakdown of one representative net per T (seed 0), hold + SRAM
    L += ["", "## Where the energy goes (seed 0, hold, state in SRAM; nJ)\n",
          "| T | L1 MAC + weights | L2/L3 SynOps + weights | ALIF state compute | state memory | readout + other |",
          "|---|---|---|---|---|---|"]
    from nmc.eval.energy_v2 import ARITH, BITS, mem_pj_per_value
    for T in TS:
        if not rows[T]:
            continue
        r = rows[T][0]
        n_w = 41 * 512 + 512 * 512 + 512 * 4
        wm = mem_pj_per_value(n_w, 8)
        l1 = 41 * 512 * (0.2 + 0.1 + wm) / 1e3
        syn = r["synops"] * (0.1 + wm) / 1e3
        a16, m16 = ARITH["int16"]
        stc = 1024 * T * (4 * m16 + 5 * a16) / 1e3
        st_size = (1024 * 2 + 8 + 512) * 2
        pv = mem_pj_per_value(st_size, 16)
        stm = (1024 * T * 4 + 4 * T * 4 + (1 + T) * 512) * pv / 1e3
        other = r["hold_sram"] - (l1 + syn + stc + stm)
        L.append(f"| {T} | {l1:.0f} | {syn:.0f} | {stc:.0f} | {stm:.0f} | {other:.0f} |")
    (OUT / "energy.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    js = {"ref": ref, "twins": {str(k): v for k, v in twins.items()}, "old_snn": old_e,
          "rows": {str(T): rows[T] for T in TS}, "kd_rows": {str(T): kd_rows[T] for T in KD},
          "gamma_r9": g_r9}
    (OUT / "energy.json").write_text(json.dumps(js, indent=1))
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--measure", action="store_true")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--max-n", type=int, default=0, help="subsample val decisions (0 = all)")
    args = ap.parse_args()
    if args.measure:
        measure(args)
    else:
        price()


if __name__ == "__main__":
    main()
