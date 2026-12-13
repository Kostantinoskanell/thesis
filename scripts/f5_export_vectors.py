"""F5 task 2: test vectors for the walker IP (fpga/hls/walker_infer.cpp) from real closed-loop walking.

The integer golden model (nmc.fpga.walker_int.WalkerInt) drives the MuJoCo Go2 (the IP's own closed loop) on a
few episodes; every alive control step is recorded as (flags, obs_q[48]) -> expected STEP output words.
Episodes: fwd 0.6, fwd 1.0, back 0.5, yaw L 0.8, yaw R 0.8, stop (300 steps each, seeds 95200-95205) and one
L9 switch episode (fwd -> stop -> back -> yaw -> diagonal, 1000 steps, seed 95250). Seeds are disjoint from
the L9 / LRTMA / X2 ranges and from the F5 validation set (95000-95153).
One directory per walker seed: fpga/hls/tv_walker/s<k>/ (git-ignored: contains the weights).
Plus an open-loop stress family fpga/hls/tv_walker/stress/ (walker s0 weights, --stress): 6,000 frames of one held
observation (a standing pose; drives the encoder IF state into its VENC_BITS saturation), then 1,000 frames of
uniformly random int16 observations (dense encoder spiking, large layer-0 sums), with new episodes every 500 frames.

Files (little-endian uint32 words):
  params.bin   HDR_WORDS header (walker_int.HDR_FIELDS order), C[480] (int32), K[480], LUT[LUTN], B0[128], B1[128],
               B2[128], B3[120] (int32), BD[12] (int32), then int8 bytes packed 4 per word: WD[12][10],
               W0[480][128], W1[128][128], W2[128][128], W3[128][120] (pre-major: row = presynaptic neuron)
  frames.bin   n_frames, then per frame: flags (bit 0 = new episode), obs_q[48] as 24 words (int16 pairs, low half
               = even index)
  expected.bin per frame OUT_WORDS words: ACT[12] (int32), spike counts enc/L0/L1/L2/L3, Fletcher checksums of V,
               CUR0, VOLT0, ..., CUR3, VOLT3
  meta.txt     provenance
Run: OMP_NUM_THREADS=1 python scripts/f5_export_vectors.py [--walkers 0,1,2] [--steps 300]
"""
from __future__ import annotations

import argparse
import hashlib
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src")); sys.path.insert(0, os.path.join(ROOT, "scripts"))

import numpy as np

from nmc.fpga.walker_int import HDR_FIELDS, HDR_WORDS, OUT_WORDS, WalkerInt, build_params
from nmc.locomotion.l9_io import load_policy
from nmc.locomotion.l9_protocol import SWITCH
from nmc.locomotion.mujoco_walker import Episode, run_episodes

TV_EPS = [("fwd0.6", (0.6, 0.0, 0.0)), ("fwd1.0", (1.0, 0.0, 0.0)), ("back0.5", (-0.5, 0.0, 0.0)),
          ("yawL0.8", (0.0, 0.0, 0.8)), ("yawR0.8", (0.0, 0.0, -0.8)), ("stop", (0.0, 0.0, 0.0))]


def u32(a) -> np.ndarray:
    return (np.asarray(a, np.int64) & 0xFFFFFFFF).astype("<u4")


def pack_bytes(*arrs) -> np.ndarray:
    b = np.concatenate([np.asarray(a, np.int64).reshape(-1) for a in arrs]) & 0xFF
    b = b.astype(np.uint8)
    pad = (-b.size) % 4
    b = np.concatenate([b, np.zeros(pad, np.uint8)])
    return b.view("<u4")


def params_words(p) -> np.ndarray:
    assert np.all(np.abs(p.BD) < 2 ** 31)
    parts = [u32(p.header()), u32(p.C), u32(p.K), u32(p.LUT), *[u32(b) for b in p.B], u32(p.BD),
             pack_bytes(p.WD), pack_bytes(*p.Wq)]
    return np.concatenate(parts)


def record(pol: WalkerInt, eps, n_steps):
    pol.record = True
    run_episodes(pol, eps, n_steps=n_steps)
    frames, expect = [], []
    for b in range(len(eps)):
        for st in pol.trace:
            if not st["alive"][b]:
                break
            oq = st["obs_q"][b]
            w = np.empty(1 + 24, np.int64)
            w[0] = int(st["first"][b])
            lo = oq[0::2] & 0xFFFF
            hi = oq[1::2] & 0xFFFF
            w[1:] = lo | (hi << 16)
            frames.append(w)
            expect.append(WalkerInt.out_words(st["out"], b))
    return np.array(frames), np.array(expect)


def write_stress(a):
    ckpt = os.path.join(ROOT, "assets", "lrtma", "t2c_sp_s0.pt")
    p = build_params(load_policy(ckpt), M=a.M, FZ=a.FZ)
    w = WalkerInt(p)
    w.reset(1)
    rng = np.random.default_rng(95300)
    held = w.quantise_obs(np.r_[np.zeros(6), [0, 0, -1.0], np.zeros(36), [0.0, 0.0, 0.0]][None])[0]
    frames, expect = [], []
    for n in range(7000):
        oq = held if n < 6000 else rng.integers(-32768, 32768, 48)
        first = (n % 500) == 0 if n >= 6000 else n == 0
        out = w.step_int(oq[None], new_episode=np.array([first]))
        fw = np.empty(25, np.int64)
        fw[0] = int(first)
        fw[1:] = (oq[0::2] & 0xFFFF) | ((oq[1::2] & 0xFFFF) << 16)
        frames.append(fw)
        expect.append(WalkerInt.out_words(out, 0))
    F, E = np.array(frames), np.array(expect)
    d = os.path.join(a.out, "stress")
    os.makedirs(d, exist_ok=True)
    params_words(p).tofile(os.path.join(d, "params.bin"))
    np.concatenate([u32([len(F)]), u32(F.reshape(-1))]).tofile(os.path.join(d, "frames.bin"))
    u32(E.reshape(-1)).tofile(os.path.join(d, "expected.bin"))
    with open(os.path.join(d, "meta.txt"), "w") as f:
        f.write(f"open-loop stress, walker {os.path.relpath(ckpt, ROOT)}: 6000 held frames + 1000 random int16 "
                f"frames (seed 95300), new episode at 0 and every 500 frames from 6000\n")
        f.write(f"golden-model saturation events {w.sat[0]}\nranges {w.ranges}\n")
    print(f"stress: {len(F)} frames, saturations {w.sat[0]} -> {d}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--walkers", default="0,1,2")
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--M", type=int, default=3)
    ap.add_argument("--FZ", type=int, default=8)
    ap.add_argument("--out", default=os.path.join(ROOT, "fpga", "hls", "tv_walker"))
    ap.add_argument("--stress", action="store_true", help="also write the open-loop stress family")
    a = ap.parse_args()
    if a.stress:
        write_stress(a)
    for wi in [int(x) for x in a.walkers.split(",")]:
        ckpt = os.path.join(ROOT, "assets", "lrtma", f"t2c_sp_s{wi}.pt")
        p = build_params(load_policy(ckpt), M=a.M, FZ=a.FZ)
        eps = [Episode(cmd=c, seed=95200 + i, tag=k) for i, (k, c) in enumerate(TV_EPS)]
        F1, E1 = record(WalkerInt(p), eps, a.steps)
        F2, E2 = record(WalkerInt(p), [Episode(cmd=SWITCH[0][1], seed=95250, tag="switch", schedule=SWITCH)], 1000)
        F = np.concatenate([F1, F2]); E = np.concatenate([E1, E2])
        assert E.shape[1] == OUT_WORDS
        d = os.path.join(a.out, f"s{wi}")
        os.makedirs(d, exist_ok=True)
        params_words(p).tofile(os.path.join(d, "params.bin"))
        np.concatenate([u32([len(F)]), u32(F.reshape(-1))]).tofile(os.path.join(d, "frames.bin"))
        u32(E.reshape(-1)).tofile(os.path.join(d, "expected.bin"))
        sha = hashlib.sha256(open(ckpt, "rb").read()).hexdigest()
        hdr = dict(zip(HDR_FIELDS, p.header()[:len(HDR_FIELDS)].tolist()))
        with open(os.path.join(d, "meta.txt"), "w") as f:
            f.write(f"walker {os.path.relpath(ckpt, ROOT)} sha256 {sha}\n")
            f.write(f"frames {len(F)} (episodes: {', '.join(k for k, _ in TV_EPS)} x <= {a.steps} steps, seeds "
                    f"95200-95205; switch 1000 steps seed 95250; alive steps only)\n")
            f.write(f"new-episode frames {int(F[:, 0].sum())}\n")
            f.write(f"header {hdr}\nLUTN {p.LUTN} HDR_WORDS {HDR_WORDS} OUT_WORDS {OUT_WORDS}\n")
            f.write(f"scales {p.scales}\n")
        print(f"s{wi}: {len(F)} frames, {int(F[:, 0].sum())} episodes -> {d}")


if __name__ == "__main__":
    main()
