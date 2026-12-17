"""I11v2 — Cluster-bootstrap evaluation (matching scripts/i11_eval.py over the 200 fresh test maps),
learned synaptic-delay visualization, summary figures, and side-by-side verification GIFs + strips.

Usage:
  PYTHONPATH=src python scripts/i11v2_eval_and_gifs.py eval --split val --device cuda
  PYTHONPATH=src python scripts/i11v2_eval_and_gifs.py freeze
  PYTHONPATH=src python scripts/i11v2_eval_and_gifs.py eval --split test --boot 10000 --device cuda
  PYTHONPATH=src python scripts/i11v2_eval_and_gifs.py gifs
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import imageio.v2 as imageio  # noqa: E402
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from i11v2_spiking_delay import (  # noqa: E402
    ARCH,
    MOD_DIR,
    PRED_DIR,
    RES_DIR,
    build_model,
    load_episodes_packed,
    predict_split,
)
from la_energy import SC_REGS, SC_SRAM  # noqa: E402
from nmc.eval.energy_v2 import ARITH, BITS, mem_pj_per_value  # noqa: E402
from nmc.forecast.data import CONDS, DATA, load_episodes  # noqa: E402
from nmc.forecast.range_forecast import ANG, DT, HNAMES, HORIZONS, RMAX  # noqa: E402

FIG_DIR = ARCH / "figures"
GIF_DIR = ARCH / "gifs"
ANA_DIR = ARCH / "analysis"
for _d in (FIG_DIR, GIF_DIR, ANA_DIR, PRED_DIR):
    _d.mkdir(parents=True, exist_ok=True)


def compute_exact_e1v2(kind: str, evt_rate: float, hid_rates: list[float]) -> dict:
    """Exact E1-v2 45 nm int8 accounting (matching scripts/i11_energy.py: SC_REGS headline & SC_SRAM)."""
    r1, r2, r3 = hid_rates
    c = 48
    n_rays = 32
    if kind.startswith("snn"):
        # Synaptic weight counts (int8)
        w_in = c * 6 * 5            # 1,440 (DCLS delay conv)
        w_rec = c * c * 3           # 6,912
        w_c2 = c * c * 5            # 11,520
        w_c3 = c * c * 5            # 11,520
        w_hd = 3 * 3 * (c * 2)      # 864
        n_w = w_in + w_rec + w_c2 + w_c3 + w_hd  # 32,256 weights

        syn_in = n_rays * w_in * evt_rate
        syn_hid = n_rays * (w_rec * r1 + w_c2 * r1 + w_c3 * r2 + w_hd * 0.5 * (r2 + r3))
        syn_tot = syn_in + syn_hid
        dense_syn = n_rays * n_w
        n_alif = n_rays * c * 3     # 4,608 ALIF neurons
        n_out = n_rays * 9          # 288 readout membranes

        def _calc(sc):
            add_a, _ = ARITH[sc.acc_prec]
            s_add, s_mul = ARITH[sc.state_prec]
            bits, st_bits = BITS[sc.w_prec], BITS[sc.state_prec]
            w_mem = mem_pj_per_value(n_w * bits / 8, bits, sc.dram_weights) if sc.memory else 0.0
            e_in_pj = syn_in * (add_a + w_mem)
            e_hid_pj = syn_hid * (add_a + w_mem)
            # ALIF: 4 MUL + 5 ADD per neuron; membrane readout: 1 MUL + 1 ADD
            e_neu_pj = n_alif * (4 * s_mul + 5 * s_add) + n_out * (s_mul + s_add)
            e_st_mem = 0.0
            if sc.memory and not sc.state_in_regs:
                # 3 state vars per ALIF (v, a, thr) + 1 per readout
                st_bytes = (n_alif * 3 + n_out) * st_bits / 8
                pv = mem_pj_per_value(st_bytes, st_bits)
                e_st_mem = (n_alif * 3 + n_out) * 2 * pv
            e_tot_nj = (e_in_pj + e_hid_pj + e_neu_pj + e_st_mem) / 1e3
            e_dense_nj = (dense_syn * (add_a + w_mem) + e_neu_pj + e_st_mem) / 1e3
            return dict(total_nj=round(e_tot_nj, 1), input_nj=round(e_in_pj / 1e3, 1),
                        hidden_nj=round(e_hid_pj / 1e3, 1), neuron_nj=round((e_neu_pj + e_st_mem) / 1e3, 1),
                        dense_equiv_nj=round(e_dense_nj, 1))

        regs = _calc(SC_REGS)
        sram = _calc(SC_SRAM)
        return dict(
            protocol="E1-v2 45nm int8/int32acc/int16state (exact match to i11_energy.py)",
            n_weights=n_w, evt_rate=round(evt_rate, 4), hid_rates=[round(x, 4) for x in hid_rates],
            synops=round(syn_tot, 1), dense_ops=dense_syn,
            input_nj=regs["input_nj"], hidden_nj=regs["hidden_nj"], neuron_nj=regs["neuron_nj"],
            total_nj=regs["total_nj"], sram_state_nj=sram["total_nj"], dense_equiv_nj=regs["dense_equiv_nj"],
        )
    else:
        # Matched non-spiking CNN + GRU control (dense int8 MACs)
        w_in = c * 6 * 5             # 1,440
        w_c2 = c * c * 5             # 11,520
        w_gru = 3 * (c * c + c * c)  # 13,824 (z, r, n gates: W_ih + W_hh)
        w_c3 = c * c * 5             # 11,520
        w_hd = 3 * 3 * (c * 2)       # 864
        n_w = w_in + w_c2 + w_gru + w_c3 + w_hd  # 39,168 weights
        macs = n_rays * n_w          # 1,253,376 dense MACs/step

        def _calc_cnn(sc):
            _, mul_w = ARITH[sc.w_prec]
            add_a, _ = ARITH[sc.acc_prec]
            bits = BITS[sc.w_prec]
            w_mem = mem_pj_per_value(n_w * bits / 8, bits, sc.dram_weights) if sc.memory else 0.0
            e_comp = macs * (mul_w + add_a)
            e_mem = macs * w_mem
            # Activation buffer read/write (3 layers * 32 * 48)
            acts = n_rays * c * 4 + n_rays * 9
            e_mem += 2 * acts * mem_pj_per_value(8 * 1024, bits) if sc.memory else 0.0
            return round((e_comp + e_mem) / 1e3, 1)

        return dict(
            protocol="E1-v2 45nm int8/int32acc dense CNN-GRU",
            n_weights=n_w, macs=macs,
            total_nj=_calc_cnn(SC_REGS), sram_state_nj=_calc_cnn(SC_SRAM),
        )


def fake_quant_int8_model(model: torch.nn.Module):
    """Per-tensor symmetric int8 fake quantization on all conv/linear weights (for int8 parity check)."""
    m = copy.deepcopy(model)
    with torch.no_grad():
        for name, p in m.named_parameters():
            if "weight" in name and p.ndim >= 2:
                sc = p.abs().max().clamp_min(1e-8) / 127.0
                p.copy_(torch.round(p / sc).clamp(-127, 127) * sc)
    return m


def cluster_eval(pred: np.ndarray, haz_prob: np.ndarray | None, data: dict, haz_thr: float = 0.5, n_boot: int = 2000):
    """Exact cluster-bootstrap evaluation over maps (meta[:, 1]), matching scripts/i11_eval.py."""
    meta = data["meta"]
    clusters, cid = np.unique(meta[:, 1], return_inverse=True)
    cond = meta[:, 2]
    Y, V, M = data["Y"], data["V"], data["M"]
    nC = len(clusters)

    # Compute per-cluster sufficient statistics for 1s (hi=1) and all horizons
    res = {}
    rng = np.random.default_rng(0)
    bw = np.zeros((n_boot, nC), dtype=np.float64)
    for b in range(n_boot):
        bw[b] = np.bincount(rng.integers(0, nC, size=nC), minlength=nC)

    for hi, hn in enumerate(HNAMES):
        va = np.broadcast_to(V[:, hi:hi + 1], Y[:, hi].shape)
        mm = va & M[:, hi]
        e2 = (pred[:, hi] - Y[:, hi]) ** 2
        e1 = np.abs(pred[:, hi] - Y[:, hi])

        sse_all = np.bincount(cid, weights=(e2 * va).sum(1), minlength=nC)
        n_all = np.bincount(cid, weights=va.sum(1), minlength=nC)
        sse_m = np.bincount(cid, weights=(e2 * mm).sum(1), minlength=nC)
        sae_m = np.bincount(cid, weights=(e1 * mm).sum(1), minlength=nC)
        n_m = np.bincount(cid, weights=mm.sum(1), minlength=nC)

        all_rmse = float(np.sqrt(sse_all.sum() / n_all.sum()))
        m_rmse = float(np.sqrt(sse_m.sum() / n_m.sum()))
        m_mae = float(sae_m.sum() / n_m.sum())

        b_m_rmse = np.sqrt((bw @ sse_m) / (bw @ n_m))
        b_m_mae = (bw @ sae_m) / (bw @ n_m)
        b_all_rmse = np.sqrt((bw @ sse_all) / (bw @ n_all))

        # Hazard detection (< 1 m) on mover rays
        yt = (Y[:, hi] < 1.0) & mm
        pt_r = (pred[:, hi] < 1.0) & mm
        tp_r = int((pt_r & yt).sum()); fp_r = int((pt_r & ~yt).sum()); fn_r = int((~pt_r & yt).sum())
        f1_r = (2 * tp_r) / max(2 * tp_r + fp_r + fn_r, 1)

        hz_info = dict(range_f1=round(f1_r, 4), range_prec=round(tp_r / max(tp_r + fp_r, 1), 4),
                       range_rec=round(tp_r / max(tp_r + fn_r, 1), 4))
        if haz_prob is not None:
            pt_h = (haz_prob[:, hi] >= haz_thr) & mm
            tp_h = int((pt_h & yt).sum()); fp_h = int((pt_h & ~yt).sum()); fn_h = int((~pt_h & yt).sum())
            f1_h = (2 * tp_h) / max(2 * tp_h + fp_h + fn_h, 1)
            hz_info.update(spk_f1=round(f1_h, 4), spk_prec=round(tp_h / max(tp_h + fp_h, 1), 4),
                           spk_rec=round(tp_h / max(tp_h + fn_h, 1), 4))

        # Per-condition mover RMSE
        per_c = {}
        for ci, cn in enumerate(CONDS):
            cm = mm & (cond[:, None] == ci)
            per_c[cn] = round(float(np.sqrt(e2[cm].mean())), 4)

        res[hn] = dict(
            all_rmse=round(all_rmse, 4),
            all_rmse_ci=[round(float(np.percentile(b_all_rmse, 2.5)), 4), round(float(np.percentile(b_all_rmse, 97.5)), 4)],
            mover_rmse=round(m_rmse, 4),
            mover_rmse_ci=[round(float(np.percentile(b_m_rmse, 2.5)), 4), round(float(np.percentile(b_m_rmse, 97.5)), 4)],
            mover_mae=round(m_mae, 4),
            mover_mae_ci=[round(float(np.percentile(b_m_mae, 2.5)), 4), round(float(np.percentile(b_m_mae, 97.5)), 4)],
            per_cond_mover_rmse=per_c,
            hazard_1m=hz_info,
            _sse_m=sse_m, _sae_m=sae_m, _n_m=n_m,
        )
    return res, bw


def paired_reduction(res_m, res_ref, bw, hn="1s"):
    """Paired cluster-bootstrap 95% CI for rho_rmse = 1 - rmse_m / rmse_ref and rho_mae = 1 - mae_m / mae_ref."""
    sm, sr, nm = res_m[hn]["_sse_m"], res_ref[hn]["_sse_m"], res_m[hn]["_n_m"]
    am, ar = res_m[hn]["_sae_m"], res_ref[hn]["_sae_m"]
    rm_pt = 100.0 * (1.0 - math.sqrt(sm.sum() / sr.sum()))
    ma_pt = 100.0 * (1.0 - am.sum() / ar.sum())
    b_rm = 100.0 * (1.0 - np.sqrt((bw @ sm) / (bw @ sr)))
    b_ma = 100.0 * (1.0 - (bw @ am) / (bw @ ar))
    return dict(
        rmse_red_pct=round(rm_pt, 2),
        rmse_red_ci=[round(float(np.percentile(b_rm, 2.5)), 2), round(float(np.percentile(b_rm, 97.5)), 2)],
        mae_red_pct=round(ma_pt, 2),
        mae_red_ci=[round(float(np.percentile(b_ma, 2.5)), 2), round(float(np.percentile(b_ma, 97.5)), 2)],
    )


import math  # noqa: E402


def cmd_eval(split: str, boot: int, device_str: str):
    device = torch.device(device_str if (device_str == "cpu" or torch.cuda.is_available()) else "cpu")
    data = load_episodes_packed(split)
    print(f"Loaded {split}: {len(data['R']):,} frames, {len(data['starts'])} eps, event density={data['E'].mean()*100:.2f}%", flush=True)

    # Load locked I11 baseline predictions (persistence, blob, I11 v1 snn_s0)
    raw_res = {}
    clean_out = {}
    for base_name in ("persistence", "blob", "snn_s0"):
        pf = DATA / f"preds_{split}" / f"{base_name}.npy"
        if pf.exists():
            P = np.load(pf)
            r, bw = cluster_eval(P, None, data, n_boot=boot)
            raw_res[base_name] = r
            clean_out[base_name] = {h: {k: v for k, v in d.items() if not k.startswith("_")} for h, d in r.items()}

    # Evaluate all trained I11v2 checkpoints found in MOD_DIR
    for ck_path in sorted(MOD_DIR.glob("*.pt")):
        ck = torch.load(ck_path, weights_only=False, map_location=device)
        kind, seed = ck["kind"], ck["seed"]
        name = f"{kind}_s{seed}"
        thr = float(ck["best"]["haz_thr_1s"])
        model = build_model(kind).to(device)
        model.load_state_dict(ck["state_dict"])
        P, H, ev_r, hid_r = predict_split(model, data, device, batch_eps=16, snap=True)
        print(f"  evaluated {name} (ev={ev_r*100:.1f}%, hid={[round(x*100,1) for x in hid_r]}%)", flush=True)
        en = compute_exact_e1v2(kind, ev_r, hid_r)
        np.save(PRED_DIR / f"{split}_{name}_range.npy", P.astype(np.float16))
        np.save(PRED_DIR / f"{split}_{name}_haz.npy", H.astype(np.float16))
        r, bw = cluster_eval(P, H, data, haz_thr=thr, n_boot=boot)
        raw_res[name] = r
        clean_out[name] = {
            **{h: {k: v for k, v in d.items() if not k.startswith("_")} for h, d in r.items()},
            "energy": en,
            "haz_thr_val": round(thr, 3),
        }
        if "blob" in raw_res:
            clean_out[name]["vs_blob_1s"] = paired_reduction(r, raw_res["blob"], bw, "1s")
        if "persistence" in raw_res:
            clean_out[name]["vs_pers_1s"] = paired_reduction(r, raw_res["persistence"], bw, "1s")

        # Also check int8 fake-quantized parity for snn_delay_s0
        if name == "snn_delay_s0":
            mq = fake_quant_int8_model(model).to(device)
            Pq, Hq, ev_q, hid_q = predict_split(mq, data, device, batch_eps=16, snap=True)
            rq, _ = cluster_eval(Pq, Hq, data, haz_thr=thr, n_boot=boot)
            clean_out[name + "_int8"] = {
                **{h: {k: v for k, v in d.items() if not k.startswith("_")} for h, d in rq.items()},
                "energy": compute_exact_e1v2(kind, ev_q, hid_q),
                "vs_blob_1s": paired_reduction(rq, raw_res["blob"], bw, "1s") if "blob" in raw_res else {},
            }
            del mq
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # Add 3-seed group summaries (matching I11 v1's exact 3-seed cluster-bootstrap protocol!)
    group_sse = {}
    for g in ("snn_delay", "snn_nodelay", "cnn_delay"):
        seeds_g = [f"{g}_s{s}" for s in (0, 1, 2) if f"{g}_s{s}" in raw_res]
        if len(seeds_g) >= 2:
            # Group mean RMSE/MAE/allRMSE/HazF1/Energy + exact paired cluster-bootstrap CI vs blob
            sr_blob = raw_res["blob"]["1s"]["_sse_m"]
            ar_blob = raw_res["blob"]["1s"]["_sae_m"]
            n_m = raw_res["blob"]["1s"]["_n_m"]
            b_rm_g = np.mean([np.sqrt((bw @ raw_res[k]["1s"]["_sse_m"]) / (bw @ n_m)) for k in seeds_g], axis=0)
            b_ma_g = np.mean([(bw @ raw_res[k]["1s"]["_sae_m"]) / (bw @ n_m) for k in seeds_g], axis=0)
            b_rb = np.sqrt((bw @ sr_blob) / (bw @ n_m))
            b_ab = (bw @ ar_blob) / (bw @ n_m)
            pt_rm = float(np.mean([clean_out[k]["1s"]["mover_rmse"] for k in seeds_g]))
            pt_ma = float(np.mean([clean_out[k]["1s"]["mover_mae"] for k in seeds_g]))
            pt_all = float(np.mean([clean_out[k]["1s"]["all_rmse"] for k in seeds_g]))
            pt_hf = float(np.mean([clean_out[k]["1s"]["hazard_1m"]["spk_f1"] for k in seeds_g]))
            pt_hr = float(np.mean([clean_out[k]["1s"]["hazard_1m"]["spk_rec"] for k in seeds_g]))
            pt_hp = float(np.mean([clean_out[k]["1s"]["hazard_1m"]["spk_prec"] for k in seeds_g]))
            pt_e = float(np.mean([clean_out[k]["energy"]["total_nj"] for k in seeds_g]))
            b_red_rm = 100.0 * (1.0 - b_rm_g / b_rb)
            b_red_ma = 100.0 * (1.0 - b_ma_g / b_ab)
            group_sse[g] = (b_rm_g, b_ma_g, pt_rm, pt_ma)
            clean_out[f"{g}_mean"] = {
                "n_seeds": len(seeds_g),
                "seeds": seeds_g,
                "1s": {
                    "mover_rmse": round(pt_rm, 4),
                    "mover_rmse_sd": round(float(np.std([clean_out[k]["1s"]["mover_rmse"] for k in seeds_g])), 4),
                    "mover_mae": round(pt_ma, 4),
                    "all_rmse": round(pt_all, 4),
                    "hazard_1m": {"spk_f1": round(pt_hf, 4), "spk_prec": round(pt_hp, 4), "spk_rec": round(pt_hr, 4)},
                },
                "energy": {"total_nj": round(pt_e, 1)},
                "vs_blob_1s": {
                    "rmse_red_pct": round(100.0 * (1.0 - pt_rm / clean_out["blob"]["1s"]["mover_rmse"]), 2),
                    "rmse_red_ci": [round(float(np.percentile(b_red_rm, 2.5)), 2), round(float(np.percentile(b_red_rm, 97.5)), 2)],
                    "mae_red_pct": round(100.0 * (1.0 - pt_ma / clean_out["blob"]["1s"]["mover_mae"]), 2),
                    "mae_red_ci": [round(float(np.percentile(b_red_ma, 2.5)), 2), round(float(np.percentile(b_red_ma, 97.5)), 2)],
                },
            }
    if "snn_delay" in group_sse and "snn_nodelay" in group_sse:
        b_d = 100.0 * (1.0 - group_sse["snn_delay"][0] / group_sse["snn_nodelay"][0])
        clean_out["snn_delay_mean"]["vs_nodelay_1s"] = dict(
            rmse_red_pct=round(100.0 * (1.0 - group_sse["snn_delay"][2] / group_sse["snn_nodelay"][2]), 2),
            rmse_red_ci=[round(float(np.percentile(b_d, 2.5)), 2), round(float(np.percentile(b_d, 97.5)), 2)],
        )
    if "snn_delay" in group_sse and "cnn_delay" in group_sse:
        b_c = 100.0 * (1.0 - group_sse["snn_delay"][0] / group_sse["cnn_delay"][0])
        clean_out["snn_delay_mean"]["vs_cnn_1s"] = dict(
            rmse_red_pct=round(100.0 * (1.0 - group_sse["snn_delay"][2] / group_sse["cnn_delay"][2]), 2),
            rmse_red_ci=[round(float(np.percentile(b_c, 2.5)), 2), round(float(np.percentile(b_c, 97.5)), 2)],
        )

    # Add direct paired comparisons: snn_delay_s0 vs snn_nodelay_s0 and vs cnn_delay_s0
    if "snn_delay_s0" in raw_res and "snn_nodelay_s0" in raw_res:
        clean_out["snn_delay_s0"]["vs_nodelay_1s"] = paired_reduction(raw_res["snn_delay_s0"], raw_res["snn_nodelay_s0"], bw, "1s")
    if "snn_delay_s0" in raw_res and "cnn_delay_s0" in raw_res:
        clean_out["snn_delay_s0"]["vs_cnn_1s"] = paired_reduction(raw_res["snn_delay_s0"], raw_res["cnn_delay_s0"], bw, "1s")

    out_json = ANA_DIR / f"eval_{split}.json"
    out_json.write_text(json.dumps(clean_out, indent=1))
    print(f"\n=== I11v2 {split.upper()} SUMMARY (1 s horizon) ===")
    hdr = f"{'method':20s} | {'mRMSE 1s':>8s} | {'vs blob':>14s} | {'mMAE 1s':>8s} | {'allRMSE':>8s} | {'HazF1(R)':>12s} | {'E(nJ)':>7s}"
    print(hdr)
    print("-" * len(hdr))
    for name, d in clean_out.items():
        d1 = d["1s"]
        vb = d.get("vs_blob_1s", {})
        vb_s = f"{vb['rmse_red_pct']:+5.1f}% [{vb['rmse_red_ci'][0]:.1f},{vb['rmse_red_ci'][1]:.1f}]" if vb else "ref"
        hz = d1["hazard_1m"]
        hf = hz.get("spk_f1", hz.get("range_f1", 0.0))
        hr = hz.get("spk_rec", hz.get("range_rec", 0.0))
        en = d.get("energy", {}).get("total_nj", float("nan"))
        print(f"{name:20s} | {d1['mover_rmse']:8.3f} | {vb_s:>14s} | {d1['mover_mae']:8.3f} | {d1['all_rmse']:8.3f} | {hf:.3f} ({hr:.2f}) | {en:7.1f}")

    # Plot learned synaptic delay histogram + summary figure if snn_delay_s0 exists
    ck0 = MOD_DIR / "snn_delay_s0.pt"
    if ck0.exists() and split == "test":
        make_i11v2_figures(clean_out, ck0)


def make_i11v2_figures(clean_out: dict, ck0_path: Path):
    # 1. Learned integer synaptic delay histogram
    ck = torch.load(ck0_path, weights_only=False, map_location="cpu")
    d_logits = ck["state_dict"]["delay_in.delay_logit"]
    d_int = torch.round(7.0 * torch.sigmoid(d_logits)).long().numpy().ravel()
    counts = np.bincount(d_int, minlength=8)
    fig, ax = plt.subplots(figsize=(7.4, 4.1))
    ax.bar(np.arange(8), counts, color="#2E9F7F", edgecolor="#164E3E")
    for i, c in enumerate(counts):
        ax.text(i, c + max(counts) * 0.025, f"{c}", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax.set_xticks(np.arange(8), [f"d={i}\n({i*40} ms)" for i in range(8)], fontsize=8.5)
    ax.set_ylim(0, max(counts) * 1.16)
    ax.set_ylabel("Number of synaptic weights")
    ax.set_title("Learned Integer Synaptic Delays in I11v2 (1-Bit Shift-Register Taps)")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_i11v2_learned_delays.png", dpi=150)
    plt.close(fig)

    # 2. 5-panel comparison: prefer 3-seed means when available, else s0
    use_mean = all(f"{g}_mean" in clean_out for g in ("snn_nodelay", "snn_delay", "cnn_delay"))
    order = (
        [k for k in ("persistence", "blob", "snn_s0", "snn_nodelay_mean", "snn_delay_mean", "cnn_delay_mean") if k in clean_out]
        if use_mean else
        [k for k in ("persistence", "blob", "snn_s0", "snn_nodelay_s0", "snn_delay_s0", "cnn_delay_s0") if k in clean_out]
    )
    labels = {
        "persistence": "Persist.",
        "blob": "Blob\nTrack",
        "snn_s0": "I11 v1\nSNN",
        "snn_nodelay_s0": "v2 SNN\nNoDel",
        "snn_delay_s0": "v2 SNN\nDelay",
        "cnn_delay_s0": "v2 CNN\nCtrl",
        "snn_nodelay_mean": "v2 SNN\nNoDel (3s)",
        "snn_delay_mean": "v2 SNN\nDelay (3s)",
        "cnn_delay_mean": "v2 CNN\nCtrl (3s)",
    }
    cols = {"persistence": "#888888", "blob": "#DD8452", "snn_s0": "#4C72B0",
            "snn_nodelay_s0": "#8172B3", "snn_delay_s0": "#2E9F7F", "cnn_delay_s0": "#C44E52",
            "snn_nodelay_mean": "#8172B3", "snn_delay_mean": "#2E9F7F", "cnn_delay_mean": "#C44E52"}
    fig, axs = plt.subplots(1, 5, figsize=(18.0, 4.4))
    x = np.arange(len(order))
    c_list = [cols[k] for k in order]
    x_lbl = [labels[k] for k in order]

    # Exact E1-v2 energy (SC_REGS headline: i11_energy.py for baselines, eval_test.json for v2)
    e_map = {"persistence": 0.0, "blob": 0.9, "snn_s0": 511.0}
    for k in order:
        if "energy" in clean_out[k]:
            e_map[k] = clean_out[k]["energy"]["total_nj"]

    vals = [
        ([clean_out[k]["1s"]["mover_rmse"] for k in order], "Mover RMSE @ 1 s (m)\n(lower is better)", "1. Mover Range RMSE", False),
        ([clean_out[k]["1s"]["mover_mae"] for k in order], "Mover MAE @ 1 s (m)\n(lower = less hedging)", "2. Mover Range MAE", False),
        ([clean_out[k]["1s"]["all_rmse"] for k in order], "All-Ray RMSE @ 1 s (m)\n(static wall preservation)", "3. All-Ray RMSE", False),
        ([clean_out[k]["1s"]["hazard_1m"].get("spk_f1", clean_out[k]["1s"]["hazard_1m"].get("range_f1", 0.0)) for k in order],
         "Near-Hazard (<1 m) F1 @ 1 s\n(higher is better)", "4. Spiking Hazard F1", False),
        ([e_map[k] for k in order], "Energy / forecast (nJ)\n(E1-v2 45 nm int8, log)", "5. Energy (E1-v2)", True),
    ]
    for ax, (vs, yl, tit, is_e) in zip(axs, vals):
        if is_e:
            # Show learned models + blob cleanly on log scale (clip 0 to 0.1 for visual bar floor)
            vs_plot = [max(v, 0.2) for v in vs]
            ax.bar(x, vs_plot, 0.56, color=c_list)
            ax.set_yscale("log")
            ax.set_ylim(0.15, max(vs_plot) * 3.2)
            for i, v in enumerate(vs):
                txt = "0" if v == 0 else (f"~{v:.1f}" if v < 5 else f"{v:.0f}")
                ax.text(i, max(v, 0.2) * 1.18, txt, ha="center", va="bottom", fontsize=8, fontweight="bold")
        else:
            ax.bar(x, vs, 0.56, color=c_list)
            ax.set_ylim(0, max(vs) * 1.18)
            for i, v in enumerate(vs):
                ax.text(i, v + max(vs) * 0.018, f"{v:.3f}", ha="center", va="bottom", fontsize=8)
        ax.set_xticks(x, x_lbl, fontsize=7.8)
        ax.set_ylabel(yl, fontsize=8.5)
        ax.set_title(tit, fontsize=9.5, fontweight="bold")
        ax.grid(axis="y", alpha=0.25)
    fig.suptitle("I11v2 Test Split (200 Fresh Maps, 649,884 Frames) — 1 s World-Forecast Horizon", fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_i11v2_comparison.png", dpi=150)
    plt.close(fig)
    print("Saved I11v2 figures ->", FIG_DIR, flush=True)


def cmd_freeze():
    """Lock SHA-256 hashes of all trained checkpoints and val hazard thresholds before one-shot test eval."""
    ckpts = {}
    for p in sorted(MOD_DIR.glob("*.pt")):
        ck = torch.load(p, weights_only=False, map_location="cpu")
        ckpts[p.name] = dict(
            sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
            kind=ck["kind"],
            seed=ck["seed"],
            best_ep=ck["best"]["ep"],
            val_mover_rmse_1s=round(float(ck["best"]["val_metrics"]["mover_rmse_1s"]), 4),
            haz_thr_1s=round(float(ck["best"]["haz_thr_1s"]), 4),
        )
    frozen = dict(
        frozen_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        plan_sha256=(ARCH / "PLAN.sha256").read_text().strip() if (ARCH / "PLAN.sha256").exists() else None,
        checkpoints=ckpts,
    )
    out = ARCH / "frozen.json"
    out.write_text(json.dumps(frozen, indent=2))
    print(f"FROZEN {len(ckpts)} checkpoints -> {out}", flush=True)


def _find_clips(eps, conds=("none", "pursuer")):
    """Mechanical clip selection matching scripts/i11_gifs.py (never chosen by forecast quality)."""
    clips = []
    for c in conds:
        for k, d in enumerate(eps):
            if d["cond"] != c:
                continue
            P, MV = d["pose"], d["movers"]
            for t in range(40, len(P) - 45):
                hit = False
                for j in range(MV.shape[1]):
                    if np.isnan(MV[t, j, 0]) or np.isnan(MV[t + 1, j, 0]):
                        continue
                    rel = MV[t, j] - P[t, :2]
                    dist = np.linalg.norm(rel)
                    bear = (np.arctan2(rel[1], rel[0]) - P[t, 2] + np.pi) % (2 * np.pi) - np.pi
                    vel = (MV[t + 1, j] - MV[t, j]) / DT
                    lat = abs(vel[0] * (-rel[1]) + vel[1] * rel[0]) / max(dist, 1e-6)
                    if 1.0 <= dist <= 2.6 and abs(bear) < np.pi / 2 and lat >= 0.2:
                        hit = True
                        break
                if hit:
                    clips.append((k, t))
                    break
            if any(eps[x[0]]["cond"] == c for x in clips):
                break
    return clips


def cmd_gifs():
    """Render side-by-side verification GIFs + 6-frame strips comparing Truth, Blob, I11 v1 SNN, and I11v2 Delay SNN + Spiking Hazard Alarm."""
    eps = load_episodes("test", keep_movers=True)
    off = np.cumsum([0] + [len(d["R"]) for d in eps])
    pd = DATA / "preds_test"
    p_blob = np.load(pd / "blob.npy", mmap_mode="r")
    p_v1 = np.load(pd / "snn_s0.npy", mmap_mode="r")
    p_v2 = np.load(PRED_DIR / "test_snn_delay_s0_range.npy", mmap_mode="r")
    h_v2 = np.load(PRED_DIR / "test_snn_delay_s0_haz.npy", mmap_mode="r")
    ck0 = torch.load(MOD_DIR / "snn_delay_s0.pt", weights_only=False, map_location="cpu")
    haz_thr = float(ck0["best"]["haz_thr_1s"])

    HI = 1
    H = HORIZONS[HI]
    COL = {"true": "#111111", "blob": "#DD8452", "v1_snn": "#4C72B0", "v2_delay": "#1A9850"}
    clips = _find_clips(eps, conds=("none", "pursuer"))
    meta = []

    for ci, (k, t0) in enumerate(clips):
        d = eps[k]
        sl = slice(off[k], off[k + 1])
        preds = {
            "true": d["Y"],
            "blob": np.asarray(p_blob[sl], dtype=np.float32),
            "v1_snn": np.asarray(p_v1[sl], dtype=np.float32),
            "v2_delay": np.asarray(p_v2[sl], dtype=np.float32),
        }
        haz = np.asarray(h_v2[sl], dtype=np.float32)
        ts = list(range(max(16, t0 - 28), min(len(d["R"]) - 1, t0 + 44), 2))
        frames = []
        fig, (ax, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.6), dpi=96, gridspec_kw={"width_ratios": [1.0, 1.15]})
        deg = np.degrees(ANG)
        clip_rmse = {n: [] for n in ("blob", "v1_snn", "v2_delay")}

        for t in ts:
            P, MV, ST = d["pose"], d["movers"], d["statics"]
            x, y, yaw = P[t]
            a = yaw + ANG
            u = np.stack([np.cos(a), np.sin(a)], 1)
            mv = d["mover"][t, HI] & d["valid"][t, HI]
            for n in clip_rmse:
                if mv.any():
                    clip_rmse[n].append(float(np.sqrt(np.mean((preds[n][t, HI][mv] - d["Y"][t, HI][mv]) ** 2))))

            # Left panel: top-down world + 1 s predicted ray endpoints + Spiking Hazard Alarm rings
            ax.clear()
            ax.set_xlim(x - 4.0, x + 4.0); ax.set_ylim(y - 4.0, y + 4.0); ax.set_aspect("equal")
            ax.add_patch(plt.Rectangle((-4.9, -4.9), 9.8, 9.8, fill=False, lw=2, color="#555"))
            for sx, sy in ST:
                ax.add_patch(plt.Circle((sx, sy), 0.4, color="#4a6fb5", alpha=0.75))
            for j in range(MV.shape[1]):
                if not np.isnan(MV[t, j, 0]):
                    ax.add_patch(plt.Circle(MV[t, j], 0.4, color="#f28e2b", alpha=0.85))
                if t + H < len(MV) and not np.isnan(MV[t + H, j, 0]):
                    ax.add_patch(plt.Circle(MV[t + H, j], 0.4, fill=False, ls="--", lw=1.4, color="#e6550d"))
            R = d["R"][t]
            for i in range(32):
                ax.plot([x, x + R[i] * u[i, 0]], [y, y + R[i] * u[i, 1]], color="#dddddd", lw=0.6, zorder=1)
            for name, lbl in (("blob", "Blob"), ("v1_snn", "I11 v1"), ("v2_delay", "I11v2 SNN"), ("true", "Truth")):
                r = preds[name][t, HI]
                mk = "x" if name == "true" else "o"
                sz = np.where(mv, 28, 7)
                ax.scatter(x + r * u[:, 0], y + r * u[:, 1], s=sz, color=COL[name], marker=mk, zorder=3 if name != "true" else 5, label=lbl)
            # Highlight rays where I11v2's Spiking Hazard Alarm fires!
            alarm = haz[t, HI] >= haz_thr
            if alarm.any():
                ra = preds["v2_delay"][t, HI][alarm]
                ax.scatter(x + ra * u[alarm, 0], y + ra * u[alarm, 1], s=72, facecolors="none", edgecolors="#d62728", linewidths=1.8, zorder=6, label="Spk Alarm")
            ax.add_patch(plt.Polygon([[x + 0.35 * np.cos(yaw), y + 0.35 * np.sin(yaw)],
                                      [x + 0.25 * np.cos(yaw + 2.5), y + 0.25 * np.sin(yaw + 2.5)],
                                      [x + 0.25 * np.cos(yaw - 2.5), y + 0.25 * np.sin(yaw - 2.5)]], color="k", zorder=7))
            e_str = "  ".join(f"{n}:{clip_rmse[n][-1]:.2f}m" for n in ("blob", "v1_snn", "v2_delay") if clip_rmse[n])
            ax.set_title(f"{d['cond']} env={d['env_seed']} t={t * DT:.2f}s (1s forecast)\nMover RMSE: {e_str}", fontsize=8.5, fontweight="bold")
            ax.set_xticks([]); ax.set_yticks([])

            # Right panel: bearing profile + 1 m hazard threshold + Spiking Alarm markers
            ax2.clear()
            for i in np.where(mv)[0]:
                ax2.axvspan(deg[i] - 5.6, deg[i] + 5.6, color="#f28e2b", alpha=0.14, lw=0)
            ax2.axhline(1.0, color="#d62728", ls=":", lw=1.1, alpha=0.8, label="1 m hazard")
            for name, lbl, ls, lw in (
                ("true", "Truth (1 s)", "--", 1.8),
                ("blob", "Blob Tracker", "-", 1.3),
                ("v1_snn", "I11 v1 SNN", "-", 1.2),
                ("v2_delay", "I11v2 Delay SNN", "-", 2.0),
            ):
                ax2.plot(deg, preds[name][t, HI], color=COL[name], ls=ls, lw=lw, label=lbl)
            if alarm.any():
                ax2.scatter(deg[alarm], np.full(int(alarm.sum()), 0.22), marker="^", s=46, color="#d62728", zorder=6, label="Spiking Alarm (<1 m)")
            ax2.set_xlim(-180, 180); ax2.set_ylim(0, 8.2)
            ax2.set_xlabel("Ray bearing (deg, 0 = ahead)", fontsize=8)
            ax2.set_ylabel("1 s world-forecast range (m)", fontsize=8)
            ax2.set_title("Per-Ray 1 s Range Forecast & Spiking Hazard Alarm", fontsize=8.5, fontweight="bold")
            ax2.tick_params(labelsize=7)
            ax2.legend(fontsize=6.5, loc="upper right", ncol=2)

            fig.tight_layout()
            fig.canvas.draw()
            frames.append(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())
        plt.close(fig)

        g = GIF_DIR / f"i11v2_crossing_{ci}_{d['cond']}.gif"
        imageio.mimsave(g, frames, duration=0.12, loop=0)
        pick = np.linspace(0, len(frames) - 1, 6).astype(int)
        row1 = np.concatenate([frames[i] for i in pick[:3]], 1)
        row2 = np.concatenate([frames[i] for i in pick[3:]], 1)
        imageio.imwrite(GIF_DIR / f"i11v2_crossing_{ci}_{d['cond']}_strip.png", np.concatenate([row1, row2], 0))
        info = dict(
            gif=g.name, cond=d["cond"], env_seed=int(d["env_seed"]), t0=int(t0),
            clip_mean_mover_rmse={n: round(float(np.mean(v)), 3) for n, v in clip_rmse.items() if v},
        )
        meta.append(info)
        print("Saved GIF:", info, flush=True)
    (GIF_DIR / "clips.json").write_text(json.dumps(meta, indent=2))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    ev = sub.add_parser("eval")
    ev.add_argument("--split", choices=("val", "test"), required=True)
    ev.add_argument("--boot", type=int, default=2000)
    ev.add_argument("--device", default="cuda")
    sub.add_parser("freeze")
    sub.add_parser("gifs")
    sub.add_parser("figs")
    args = ap.parse_args()
    if args.cmd == "eval":
        cmd_eval(args.split, args.boot, args.device)
    elif args.cmd == "freeze":
        cmd_freeze()
    elif args.cmd == "gifs":
        cmd_gifs()
    elif args.cmd == "figs":
        make_i11v2_figures(json.loads((ANA_DIR / "eval_test.json").read_text()), MOD_DIR / "snn_delay_s0.pt")


if __name__ == "__main__":
    main()
