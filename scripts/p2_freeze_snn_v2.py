"""P2 task 1 -- freeze SNN v2, calibrate its threshold-adaptation statistics, measure its
closed-loop activity and price its energy per decision (E1 model v2).

Stages (run in order; each is idempotent):
  --freeze   copy assets/t2/s3/s5/seq_T5_reset_dm_sd{,_seed1,_seed2}_s5r2.pt to
             assets/snn_v2/snn_v2_seed{0,1,2}.pt and write a manifest (source path, sha256 of
             source and copy, checkpoint config, evaluation numbers from
             archive/T2_student_v2/eval_r3.csv) to assets/snn_v2/manifest.json and
             archive/P2_snn_v2/snn_v2_manifest.json.
  --calib    clean per-neuron firing-rate statistics for ThreshAdaptSNNv2: 512 decisions
             (fixed RNG) of fault-free T2 training-set episodes (data/t2/round9.npz, student-
             driven states; events encoded per episode in order on the CLEAN observations),
             reference LIFNet forward -> assets/snn_v2/snn_v2_seed{n}_calib.npz.
  --measure  closed loop on the 150 paired faulted evaluation seeds (30000-30149, faults from
             nmc.envs.faults exactly as scripts/t2_eval_students.py) with the frozen
             SNNv2Controller: per-episode outcome + spikes / events / silent fractions.
             Also checks that every episode reproduces the eval_r3.csv row of the source
             checkpoint (reached, collision, kind, steps, rate) -> measure.csv.
  --price    energy per decision from the measured counts (src/nmc/eval/energy_v2.py,
             snn_events_energy) vs the MLP r9 rows -> energy.md / energy.json.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np

SRC = ["assets/t2/s3/s5/seq_T5_reset_dm_sd_s5r2.pt",
       "assets/t2/s3/s5/seq_T5_reset_dm_sd_seed1_s5r2.pt",
       "assets/t2/s3/s5/seq_T5_reset_dm_sd_seed2_s5r2.pt"]
DST_DIR = ROOT / "assets" / "snn_v2"
OUT = ROOT / "archive" / "P2_snn_v2"
EVAL = ROOT / "archive" / "T2_student_v2" / "eval_r3.csv"
MLP_R9 = "mlp:assets/t2/mlp_r9_motion.pt"
FAMS = ("none", "dropout", "sensor_bias", "sensor_range", "goal_drift")
MEAS_FIELDS = ["net", "seed", "family", "severity", "onset", "reached", "collision", "kind", "fell",
               "steps", "t", "rate", "match_eval_r3", "l1_spikes", "l2_spikes", "silent1",
               "silent2", "input_events", "event_channels", "analog_nonzero", "decisions"]


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def eval_rows():
    by = {}
    for r in csv.DictReader(open(EVAL)):
        by.setdefault(r["student"], []).append(r)
    return by


def summarize(rows):
    n = len(rows)
    out = {"n": n, "success": float(np.mean([int(r["reached"]) for r in rows])),
           "dynamic_collisions": int(sum(r["kind"] == "dynamic" for r in rows)),
           "static_collisions": int(sum(r["kind"] == "static" for r in rows)),
           "mean_hidden_rate": float(np.mean([float(r["rate"]) for r in rows if r["rate"] != ""]))
           if rows and rows[0]["rate"] != "" else None, "by_family": {}}
    for f in FAMS:
        rr = [r for r in rows if r["family"] == f]
        out["by_family"][f] = {"n": len(rr), "success": float(np.mean([int(r["reached"]) for r in rr]))}
    return out


# ----------------------------------------------------------------------------- freeze
def freeze():
    import torch
    DST_DIR.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    ev = eval_rows()
    man = {"name": "SNN v2 (frozen navigator, R4 phase 0)", "frozen": time.strftime("%Y-%m-%d"),
           "recipe": "direct analog input (41) + sigma-delta LiDAR motion events (theta 0.01, 64 ch) "
                     "-> ALIF 512 -> ALIF 512 -> 4 leaky-integrator outputs (membrane readout), "
                     "T = 5, state reset per decision, 2 SNN-driven DAgger rounds",
           "eval_source": str(EVAL.relative_to(ROOT)).replace("\\", "/"),
           "eval_protocol": "150 paired faulted seeds 30000-30149 (one sampled fault per seed, "
                            "p_none 0.2), scripts/t2_eval_students.py", "nets": []}
    for i, s in enumerate(SRC):
        src = ROOT / s
        dst = DST_DIR / f"snn_v2_seed{i}.pt"
        if not dst.exists() or sha256(dst) != sha256(src):
            shutil.copy2(src, dst)
        ck = torch.load(dst, weights_only=False)
        cfg = {k: v for k, v in ck.items() if k not in ("state_dict", "hist")}
        n_par = int(sum(v.numel() for v in ck["state_dict"].values()))
        man["nets"].append({"net": i, "path": str(dst.relative_to(ROOT)).replace("\\", "/"),
                            "source": s, "sha256_source": sha256(src), "sha256": sha256(dst),
                            "n_params": n_par, "config": cfg,
                            "eval_r3": summarize(ev["snn:" + s])})
    succ = [n["eval_r3"]["success"] for n in man["nets"]]
    man["eval_r3_mean"] = {"success_mean": float(np.mean(succ)), "success_sd": float(np.std(succ, ddof=1)),
                           "per_net": succ}
    man["mlp_r9_reference"] = summarize(ev[MLP_R9])
    js = json.dumps(man, indent=1, default=str)
    (DST_DIR / "manifest.json").write_text(js)
    (OUT / "snn_v2_manifest.json").write_text(js)
    print(js[:3000])


# ----------------------------------------------------------------------------- calib
def calib(n_obs=512, seed=12345):
    import torch
    from nmc.controllers.snn_v2 import load_snn_v2, snn_v2_path, calib_path
    from nmc.encoding.lidar_events import encode_episode
    from nmc.encoding.spike_encoding import encode_nav_obs_direct
    torch.set_num_threads(4)
    z = np.load(ROOT / "data" / "t2" / "round9.npz")
    obs, ep = z["obs"], z["ep"]
    feats = []
    for e in np.unique(ep):                      # rows are in episode order
        idx = np.where(ep == e)[0]
        X = obs[idx].astype(np.float64)
        evc = encode_episode(X, "sd:theta=0.01,nmax=3,leak=1.0")
        d = np.stack([encode_nav_obs_direct(o, 1)[0] for o in X])
        feats.append(np.concatenate([d, evc], 1))
    F = np.concatenate(feats).astype(np.float32)
    rng = np.random.default_rng(seed)
    sel = rng.choice(len(F), size=min(n_obs, len(F)), replace=False)
    for n in range(3):
        net, ck = load_snn_v2(snn_v2_path(n))
        assert ck["events"] == "sd:theta=0.01,nmax=3,leak=1.0"
        T = ck["tsteps"]
        x = torch.as_tensor(np.repeat(F[sel][None], T, axis=0))            # (T, B, 105)
        with torch.no_grad():
            _, spikes = net(x)
        out = {}
        for l in range(len(net.lif)):
            cnt = torch.stack([s[l] for s in spikes]).sum(0).numpy() / T
            out[f"r_star_L{l}"] = cnt.mean(0)
            out[f"sigma_L{l}"] = cnt.std(0)
        out["n_obs"] = len(sel)
        out["source"] = "data/t2/round9.npz clean observations, seed 12345"
        np.savez(calib_path(snn_v2_path(n)), **out)
        print(f"net {n}: r* L0 {out['r_star_L0'].mean():.4f} L1 {out['r_star_L1'].mean():.4f}; "
              f"sigma L0 {out['sigma_L0'].mean():.4f} L1 {out['sigma_L1'].mean():.4f}")


# ----------------------------------------------------------------------------- measure
def measure_one(net, seed):
    import torch
    torch.set_num_threads(1)
    from nmc.envs.go2_nav_env import Go2NavEnv, Go2NavConfig
    from nmc.envs.faults import sample_fault, apply_fault
    from nmc.controllers.snn_v2 import SNNv2Controller, snn_v2_path
    f = sample_fault(np.random.default_rng(seed))
    env = Go2NavEnv(Go2NavConfig(shift_time_s=1e9, episode_len_s=60.0))
    obs = env.reset(seed=seed)
    obs = obs[0] if isinstance(obs, tuple) else obs
    ctrl = SNNv2Controller(snn_v2_path(net), seed=seed)
    ctrl.reset_episode()
    k, info = 0, {}
    while True:
        a = ctrl.act(apply_fault(obs, f, k))
        obs, r, term, trunc, info = env.step(a)
        ctrl.observe(r, obs, term or trunc)
        k += 1
        if term or trunc:
            break
    env.close()
    st = ctrl.spike_stats()
    return {"net": net, "seed": seed, "family": f.family, "severity": round(f.severity, 3),
            "onset": f.onset, "reached": int(bool(info.get("reached"))),
            "collision": int(bool(info.get("collision"))), "kind": info.get("collision_kind") or "",
            "fell": int(bool(info.get("fell"))), "steps": k, "t": round(info.get("t", 0), 2),
            "rate": round(ctrl.mean_hidden_rate(), 5),
            "l1_spikes": st["layer_spikes_per_decision"][0], "l2_spikes": st["layer_spikes_per_decision"][1],
            "silent1": st["silent_frac"][0], "silent2": st["silent_frac"][1],
            "input_events": st["input_events_per_decision"],
            "event_channels": st["input_event_channels_per_decision"],
            "analog_nonzero": st["analog_nonzero_per_decision"], "decisions": ctrl.n_decisions}


def measure(workers):
    ev = eval_rows()
    ref = {(i, int(r["seed"])): r for i, s in enumerate(SRC) for r in ev["snn:" + s]}
    tasks = [(n, s) for n in range(3) for s in range(30000, 30150)]
    rows = []
    t0 = time.time()
    with ProcessPoolExecutor(workers) as ex:
        futs = [ex.submit(measure_one, n, s) for n, s in tasks]
        for i, fu in enumerate(as_completed(futs)):
            r = fu.result()
            e = ref[(r["net"], r["seed"])]
            r["match_eval_r3"] = int(all(str(r[k]) == e[k] for k in ("reached", "collision", "kind", "steps"))
                                     and abs(r["rate"] - float(e["rate"])) < 1e-5)
            rows.append(r)
            if (i + 1) % 50 == 0:
                print(f"[{i + 1}/{len(tasks)}] {time.time() - t0:.0f}s", flush=True)
    rows.sort(key=lambda r: (r["net"], r["seed"]))
    with open(OUT / "measure.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, MEAS_FIELDS)
        w.writeheader()
        w.writerows(rows)
    print(f"reproduces eval_r3.csv: {sum(r['match_eval_r3'] for r in rows)}/{len(rows)} episodes")


# ----------------------------------------------------------------------------- price
def price():
    from nmc.eval.energy_v2 import (DEFAULT_SCENARIOS, mlp_energy, qnn_twin_energy,
                                    snn_direct_energy, snn_events_energy, ARITH, BITS,
                                    mem_pj_per_value)
    SRAM, REGS = DEFAULT_SCENARIOS[3], DEFAULT_SCENARIOS[4]
    nj = lambda r: (r.compute_pj + r.memory_pj) / 1e3
    rows = list(csv.DictReader(open(OUT / "measure.csv")))
    sp_old = json.loads((ROOT / "archive/T2_student_v2/seeds_energy/spikes.json").read_text())
    g_r9 = sp_old["mlp_r9"]["gamma"]
    T = 5
    # exactness: the new function reduces to snn_direct_energy without events
    for sc in (SRAM, REGS):
        a = nj(snn_direct_energy(41, (512, 512), 4, (171.5, 90.1), T, sc, hold_input=True))
        b = nj(snn_events_energy(41, 0, (512, 512), 4, (171.5, 90.1), 0, T, sc, hold_input=True,
                                 encoder=False))
        assert abs(a - b) < 1e-9, (a, b)
    per_net = []
    for n in range(3):
        rr = [r for r in rows if int(r["net"]) == n]
        w = np.array([int(r["decisions"]) for r in rr], float)          # decision-weighted means
        m = lambda k: float(np.sum(w * np.array([float(r[k]) for r in rr])) / w.sum())
        d = {"net": n, "episodes": len(rr), "decisions": int(w.sum()),
             "success": float(np.mean([int(r["reached"]) for r in rr])),
             "match": int(sum(int(r["match_eval_r3"]) for r in rr)),
             "s1": m("l1_spikes"), "s2": m("l2_spikes"), "silent1": m("silent1"), "silent2": m("silent2"),
             "events": m("input_events"), "event_ch": m("event_channels"), "analog_nz": m("analog_nonzero")}
        d["r1"], d["r2"] = d["s1"] / (512 * T), d["s2"] / (512 * T)
        for tag, sc in (("sram", SRAM), ("regs", REGS)):
            d[f"full_{tag}"] = nj(snn_events_energy(41, 64, (512, 512), 4, (d["s1"], d["s2"]), d["events"],
                                                    T, sc, hold_input=True))
            d[f"tick_{tag}"] = nj(snn_events_energy(41, 64, (512, 512), 4, (d["s1"], d["s2"]), d["events"],
                                                    T, sc, hold_input=False))
            d[f"noev_{tag}"] = nj(snn_events_energy(41, 64, (512, 512), 4, (d["s1"], d["s2"]), 0, T, sc,
                                                    hold_input=True, encoder=False))
            d[f"enc_only_{tag}"] = d[f"full_{tag}"] - nj(snn_events_energy(
                41, 64, (512, 512), 4, (d["s1"], d["s2"]), d["events"], T, sc, hold_input=True, encoder=False))
        # structural QNN twin with zero-skipping at the SNN's own silent fraction; input =
        # 41 analog + the mean number of nonzero event channels (the twin may skip zeros too)
        d["twin_skip"] = nj(qnn_twin_energy([(41 + d["event_ch"], 512), (512, 512), (512, 4)], T, SRAM,
                                            gamma=d["silent1"], layernorm_dims=()))
        d["twin_dense"] = nj(qnn_twin_energy([(105, 512), (512, 512), (512, 4)], T, SRAM,
                                             layernorm_dims=()))
        per_net.append(d)
    R9 = [(101, 512), (512, 512), (512, 4)]
    a16, m16 = ARITH["int16"]
    # MLP r9 motion-channel front end (nmc.envs.faults.motion_channels): 32 differences over
    # a 4-decision lag, ON/OFF split, x25 scale and clip -> per ray 1 ADD + 2 x (1 MUL + 2 ADD);
    # 8-scan history ring buffer: 1 write + 1 read of 32 values per decision
    r9_pre = (32 * (a16 + 2 * (m16 + 2 * a16))
              + 2 * 32 * mem_pj_per_value(8 * 32 * 2, 16)) / 1e3
    ref = {"dense int8 MLP r9 (101-512-512-4)": nj(mlp_energy(R9, SRAM)),
           f"sparse int8 MLP r9, measured ReLU-zero fraction {g_r9:.3f}": nj(qnn_twin_energy(
               R9, 20, SRAM, a_bits=8, mul_scaling="int8", gamma=g_r9)),
           "MLP r9 motion-channel front end (added to both rows below)": r9_pre}
    ref_tot = {"dense int8 MLP r9 + front end": ref["dense int8 MLP r9 (101-512-512-4)"] + r9_pre,
               "sparse int8 MLP r9 + front end": list(ref.values())[1] + r9_pre}

    def ms(k, fmt="{:.0f}"):
        v = [d[k] for d in per_net]
        return (fmt + " ± " + fmt).format(np.mean(v), np.std(v, ddof=1))

    L = ["# SNN v2 energy per decision (E1 model v2, measured closed-loop activity)\n",
         "Generated by `scripts/p2_freeze_snn_v2.py --price` from `measure.csv` (frozen SNN v2 "
         "driving the 150 paired faulted evaluation seeds per net, `SNNv2Controller` = the "
         "evaluator's forward). Pricing: `src/nmc/eval/energy_v2.py::snn_events_energy` (new; "
         "reduces to `snn_direct_energy` exactly without events, asserted). int8 weights, int32 "
         "accumulators, int16 state; 45 nm Horowitz constants. Means are decision-weighted.\n",
         "## Measured activity per decision (closed loop, 150 faulted episodes per net)\n",
         "| net | decisions | L1 spikes | L2 spikes | L1 rate/tick | L2 rate/tick | L1 silent | L2 silent | input events | nonzero event ch. | reproduces eval_r3 |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for d in per_net:
        L.append(f"| {d['net']} | {d['decisions']:,} | {d['s1']:.1f} | {d['s2']:.1f} | {d['r1']:.4f} | "
                 f"{d['r2']:.4f} | {100 * d['silent1']:.1f}% | {100 * d['silent2']:.1f}% | {d['events']:.2f} | "
                 f"{d['event_ch']:.2f} | {d['match']}/{d['episodes']} |")
    L += ["", "## Energy per decision (nJ; mean ± SD over the 3 nets)\n",
          "`hold` = layer-1 current (analog MAC + event accumulates) computed once per decision and "
          "held over the T = 5 ticks (exact: the input is constant over the ticks); `tick` = "
          "recomputed every tick. SRAM / regs = neuron state in SRAM / registers.\n",
          "| variant | state SRAM | state in registers |", "|---|---|---|",
          f"| **SNN v2, hold, events + encoder counted** | **{ms('full_sram')}** | **{ms('full_regs')}** |",
          f"| SNN v2, tick (no hold) | {ms('tick_sram')} | {ms('tick_regs')} |",
          f"| same net priced without the event input (old S1 accounting) | {ms('noev_sram')} | {ms('noev_regs')} |",
          f"| of which sigma-delta encoder front end | {ms('enc_only_sram', '{:.2f}')} | {ms('enc_only_regs', '{:.2f}')} |"]
    full = np.mean([d["full_sram"] for d in per_net])
    L += ["", "## Against the MLP r9 (the T2 MLP student, 81.3% on the same seeds)\n",
          "| reference | nJ / decision | SNN v2 (hold, SRAM) advantage |", "|---|---|---|"]
    for k, v in ref.items():
        L.append(f"| {k} | {v:.1f} | |")
    for k, v in ref_tot.items():
        L.append(f"| **{k}** | **{v:.0f}** | **{v / full:.2f}×** |")
    L += ["", "## Against its own structural QNN twin (Yan et al. fair baseline)\n",
          "Twin = same 105-512-512-4 shape, int8 weights, B = 3-bit activations (T = 5), zero-"
          "skipping at the SNN's own measured fraction of L1 neurons silent for the whole decision; "
          "its input layer skips zero event channels too (41 + measured nonzero event channels).\n",
          "| net | SNN v2 hold, SRAM | twin, zero-skipping | twin, dense | SNN advantage vs zero-skipping twin |",
          "|---|---|---|---|---|"]
    for d in per_net:
        L.append(f"| {d['net']} | {d['full_sram']:.0f} | {d['twin_skip']:.0f} | {d['twin_dense']:.0f} | "
                 f"{d['twin_skip'] / d['full_sram']:.2f}× |")
    (OUT / "energy.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    (OUT / "energy.json").write_text(json.dumps({"per_net": per_net, "ref": ref, "ref_tot": ref_tot,
                                                 "gamma_r9": g_r9}, indent=1))
    sys.stdout.buffer.write(("\n".join(L) + "\n").encode("utf-8"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--freeze", action="store_true")
    ap.add_argument("--calib", action="store_true")
    ap.add_argument("--measure", action="store_true")
    ap.add_argument("--price", action="store_true")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    if a.freeze:
        freeze()
    if a.calib:
        calib()
    if a.measure:
        measure(a.workers)
    if a.price:
        price()


if __name__ == "__main__":
    main()
