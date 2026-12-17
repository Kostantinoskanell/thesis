"""P5-FPGA-int4: Validate exact 4-bit integer Prodromakis memristor-aware S_star in MuJoCo and export
bit-exact binary test vectors for Vitis HLS (`fpga/hls/p5_int4/sstar_int4_core.cpp`) & Vivado post-route synthesis.

Usage:
  PYTHONPATH=src python scripts/p5_fpga_int4.py
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from nmc.fpga.dsnn_int import _rsr_np, quant_rows  # noqa: E402
from nmc.fpga.i10_int import (  # noqa: E402
    HDR_WORDS,
    N_ACT,
    N_ENC,
    N_H,
    N_IN,
    i32_words,
    pack_frames,
    sstar_domain,
    sstar_ref,
)
from nmc.locomotion.terrain_mujoco import Go2TerrainSim, build_model, load_tiles  # noqa: E402
from nmc.locomotion.terrain_students import load_student  # noqa: E402

CKPT_P5 = ROOT / "data" / "p5_memristor" / "sstar_memaware_L16_s0.pt"
TILES_PATH = ROOT / "assets" / "t1_terrain" / "t1s_final" / "tiles_5001.npz"
TV_DIR = Path("C:/Users/hapos/p5_int4_build/tv")
OUT_DIR = ROOT / "archive" / "P5_prodromakis_sstar_memristor" / "fpga_int4"
TV_DIR.mkdir(parents=True, exist_ok=True)
OUT_DIR.mkdir(parents=True, exist_ok=True)

MAGIC_P5I4 = 0x50354934  # 'P5I4'
LANES = 8


def build_dsnn_int4(student, M=8, FXI=12, SR=20, FA=12, SD=24, FL=15):
    """Exact 4-bit integer model (symmetric int4 {-7..+7} weights, identical arithmetic to DSNNInt)."""
    net = student.net
    mean = student.obs_mean.detach().float().cpu().numpy()
    std = student.obs_std.detach().float().cpu().numpy()

    def lif_consts(L, unit):
        dc = torch.sigmoid(L.p_dc.detach()).double()
        dv = torch.sigmoid(L.p_dv.detach()).double()
        th = (F.softplus(L.p_th.detach()) + 1e-3).double()
        return (
            torch.round(dc * 2 ** FL).long().numpy(),
            torch.round(dv * 2 ** FL).long().numpy(),
            torch.round(th / unit).long().numpy(),
        )

    We, se = quant_rows(net.enc.fc.weight, bits=4)
    ue = se * 2.0 ** -FXI
    BE = torch.round(net.enc.fc.bias.detach().double() / ue).long().numpy()
    DCe, DVe, THe = lif_consts(net.enc, ue)

    W0, s0 = quant_rows(net.layers[0].fc.weight, bits=4)
    Wp, sp = quant_rows(net.fuse_p.weight, bits=4)
    u0 = s0 * 2.0 ** -M
    W_list = [W0.numpy()]
    B_list = [torch.round(net.layers[0].fc.bias.detach().double() / u0).long().numpy()]
    RP = torch.round(sp / s0 * 2.0 ** (M - FXI + SR)).long().numpy()
    c_list = [lif_consts(net.layers[0], u0)]
    for L in net.layers[1:]:
        Wk, sk = quant_rows(L.fc.weight, bits=4)
        uk = sk * 2.0 ** -M
        W_list.append(Wk.numpy())
        B_list.append(torch.round(L.fc.bias.detach().double() / uk).long().numpy())
        c_list.append(lif_consts(L, uk))

    Wo, so = quant_rows(net.out.weight, bits=4)
    uo = so * 2.0 ** -M
    BO = torch.round(net.out.bias.detach().double() / uo).long().numpy()
    DO = torch.round(torch.sigmoid(net.p_do.detach()).double() * 2 ** FL).long().numpy()
    MD = torch.round(uo * 2.0 ** (FA + SD)).long().numpy()

    A = dict(
        We=We.numpy(), BE=BE, DCe=DCe, DVe=DVe, THe=THe,
        Wp=Wp.numpy(), RP=RP,
        W=W_list, B=B_list,
        DC=[x[0] for x in c_list], DV=[x[1] for x in c_list], TH=[x[2] for x in c_list],
        Wo=Wo.numpy(), BO=BO, DO=DO, MD=MD,
        T=net.T, M=M, FXI=FXI, SR=SR, FA=FA, SD=SD, FL=FL, P=net.proprio_dim,
    )
    # Verify int4 range [-7, +7] on every weight matrix!
    for name, w in [("We", A["We"]), ("Wp", A["Wp"]), ("W0", A["W"][0]), ("W1", A["W"][1]), ("W2", A["W"][2]), ("Wo", A["Wo"])]:
        assert int(w.min()) >= -7 and int(w.max()) <= 7, f"{name} out of int4 range: [{w.min()}, {w.max()}]"
    sstar_domain(A)
    return A, mean, std


def pack_premajor_int4(W_out_in: np.ndarray) -> np.ndarray:
    """(n_out, n_in) int4 -> uint32 words, row i = input i, nibble l = output 8w + l."""
    W = np.asarray(W_out_in, np.int64)
    n_out, n_in = W.shape
    nw = (n_out + LANES - 1) // LANES
    Wp = np.zeros((n_in, nw * LANES), np.int64)
    Wp[:, :n_out] = W.T
    nib = (Wp & 0xF).astype(np.uint32).reshape(n_in, nw, LANES)
    out = np.zeros((n_in, nw), dtype=np.uint32)
    for l in range(LANES):
        out |= nib[..., l] << (4 * l)
    return out.reshape(-1)


def p5_int4_params_words(A: dict) -> np.ndarray:
    hdr = np.zeros(HDR_WORDS, np.int64)
    hdr[:9] = [MAGIC_P5I4, 1, A["T"], A["M"], A["FXI"], A["SR"], A["FA"], A["SD"], A["FL"]]
    parts = [
        hdr.astype(np.uint64).astype(np.uint32),
        i32_words(A["BE"]), i32_words(A["DCe"]), i32_words(A["DVe"]), i32_words(A["THe"]),
        i32_words(A["RP"]),
    ]
    for k in range(3):
        parts += [i32_words(A["B"][k]), i32_words(A["DC"][k]), i32_words(A["DV"][k]), i32_words(A["TH"][k])]
    parts += [i32_words(A["BO"]), i32_words(A["DO"]), i32_words(A["MD"])]
    parts += [
        pack_premajor_int4(A["We"]),
        pack_premajor_int4(A["Wp"]),
        pack_premajor_int4(A["W"][0]),
        pack_premajor_int4(A["W"][1]),
        pack_premajor_int4(A["W"][2]),
        pack_premajor_int4(A["Wo"]),
    ]
    return np.concatenate(parts).astype(np.uint32)


def main():
    print(f"Loading P5 memristor-aware S_star: {CKPT_P5}", flush=True)
    student = load_student(str(CKPT_P5))
    student.eval()
    A, mean, std = build_dsnn_int4(student)
    params_w = p5_int4_params_words(A)
    print(f"Packed int4 params: {len(params_w):,} words ({len(params_w)*4/1024:.1f} KB total, weights=74.8 KB)", flush=True)

    # 1. Closed-loop MuJoCo validation of EXACT 4-bit integer FPGA arithmetic across all 4 P5 terrains (16 eps each = 64 eps)
    #    on fresh P5 test seeds 195000+ AND log 500 real stair-climbing frames as HLS test vectors!
    tiles = load_tiles(str(TILES_PATH))
    val_summary = {}
    tv_xqs, tv_exps = [], []
    spike_sums = np.zeros(4, dtype=np.float64)
    n_tot_steps = 0

    for cell in ("flat", "rough_04", "slope_up_20", "stairs_up_10"):
        tile = tiles[cell]
        sim = Go2TerrainSim(build_model(tile["h"], tile["x0"], tile["y0"], tile["res"]))
        cx, cy = float(tile["center"][0]), float(tile["center"][1])
        falls, crosses, progs = 0, 0, []
        for s in range(16):
            rng = np.random.default_rng(195000 + s)
            sim.heading_target = 0.0
            sim.reset((cx + rng.uniform(-0.20, 0.20), cy + rng.uniform(-0.20, 0.20)), rng.uniform(-0.15, 0.15))
            fell = False
            for _step in range(500):
                obs = sim.obs().astype(np.float32)
                xn = np.clip((obs - mean) / (std + 0.01), -6.0, 6.0)
                xq = np.clip(np.round(xn * (1 << A["FXI"])), -32768, 32767).astype(np.int64)
                out_w, _ = sstar_ref(A, xq, want_spikes=False)
                act = out_w[:N_ACT].astype(np.float32) / float(1 << A["FA"])
                spike_sums += out_w[N_ACT:N_ACT + 4]
                n_tot_steps += 1
                if cell == "stairs_up_10" and len(tv_xqs) < 500:
                    tv_xqs.append(xq)
                    tv_exps.append((out_w & 0xFFFFFFFF).astype(np.uint32))
                sim.step(act)
                if sim.base_contact() or sim.tilted():
                    fell = True
                    break
            falls += int(fell)
            prog = float(sim.d.qpos[0] - cx)
            progs.append(prog)
            crosses += int((not fell) and prog >= 2.0)
        val_summary[cell] = dict(
            falls=falls, n=16, fall_pct=round(100.0 * falls / 16, 1),
            cross_pct=round(100.0 * crosses / 16, 1),
            mean_prog_m=round(float(np.mean(progs)), 2),
        )
        print(f"  MuJoCo int4 [{cell:12s}]: falls={falls:2d}/16 ({val_summary[cell]['fall_pct']:4.1f}%) | "
              f"cross={val_summary[cell]['cross_pct']:5.1f}% | prog={val_summary[cell]['mean_prog_m']:.2f} m", flush=True)

    tot_falls = sum(v["falls"] for v in val_summary.values())
    tot_cross = sum(int(round(v["cross_pct"] * 16 / 100.0)) for v in val_summary.values())
    rates = (spike_sums / (n_tot_steps * np.array([64 * 2, 256 * 2, 256 * 2, 256 * 2]))).tolist()
    val_summary["overall"] = dict(
        falls=tot_falls, n=64, fall_pct=round(100.0 * tot_falls / 64, 1),
        cross_pct=round(100.0 * tot_cross / 64, 1),
        spike_rates_per_tick=[round(r, 4) for r in rates],
    )
    print(f"OVERALL EXACT INT4 FPGA ARITHMETIC: falls={tot_falls}/64 ({val_summary['overall']['fall_pct']}%) | "
          f"cross={val_summary['overall']['cross_pct']}% | rates={[round(r*100,2) for r in rates]}%", flush=True)

    # 2. Export binary test vectors for Vitis HLS csim
    params_w.tofile(TV_DIR / "params.bin")
    F_words = pack_frames(np.stack(tv_xqs, 0))
    np.concatenate([np.array([len(tv_xqs)], dtype=np.uint32), F_words.reshape(-1)]).tofile(TV_DIR / "frames.bin")
    np.stack(tv_exps, 0).reshape(-1).astype(np.uint32).tofile(TV_DIR / "expected.bin")
    (OUT_DIR / "mujoco_int4_validation.json").write_text(json.dumps(val_summary, indent=2))
    print(f"Exported {len(tv_xqs)} stair-climbing test vectors -> {TV_DIR}", flush=True)


if __name__ == "__main__":
    main()
