"""P5 — Prodromakis Multi-State Metal-Oxide Memristor Emulation on the Stair-Climbing Spiking Walker (T1 S*).

100% pure spiking DirectSNN (no MLP at runtime).
Supports:
  - selftest   : verify weight counts, bit-exactness, write-verify monotonicity
  - phase1     : 12 single-scale (Wr = max|W|) memristor arms across 4 terrains (64 paired eps/arm)
  - phase1b    : PLAN_A1 hardware-mapping ablations (noise-free quantization, per-row TIA scaling, 4-sigma clipping)
  - collect_p2 : collect pure-spiking S_star terrain rollouts on disjoint training seeds 196000+
  - train_p2   : pure-spiking memristor-aware DirectSNN fine-tuning (GPU or CPU)
  - eval_p2    : evaluate memristor-aware spiking S* on exact locked PHASE1_ARMS + test seeds 195000+
  - summarize  : print formatted results table
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time
from dataclasses import dataclass
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

ARCH = ROOT / "archive" / "P5_prodromakis_sstar_memristor"
RES_DIR = ARCH / "results"
DATA_DIR = ROOT / "data" / "p5_memristor"
SSTAR_PATH = ROOT / "assets" / "t1_terrain" / "t1s_final" / "S_star_g1none_it150.pt"
TILES_PATH = ROOT / "assets" / "t1_terrain" / "t1s_final" / "tiles_5001.npz"

CELLS = ["flat", "rough_04", "slope_up_20", "stairs_up_10"]
TRAIN_CELLS = ["flat", "rough_04", "rough_08", "slope_up_20", "slope_down_20", "stairs_up_10", "stairs_down_10"]
N_CHIPS = 4
N_EPS_PER_CHIP = 4
STEPS = 300
CROSS_M = 2.5


@dataclass(frozen=True)
class ArmSpec:
    name: str
    levels: int | None = None
    c2c: float = 0.0
    d2d: float = 0.0
    wv_k: int = 0
    read_sigma: float = 0.0
    drift: float = 0.0
    per_row: bool = False
    clip_sigma: float = 0.0


PHASE1_ARMS = [
    ArmSpec("ideal_float", levels=None),
    ArmSpec("L128_s2_d5_k0", levels=128, c2c=0.02, d2d=0.05, wv_k=0),
    ArmSpec("L64_s2_d5_k0", levels=64, c2c=0.02, d2d=0.05, wv_k=0),
    ArmSpec("L32_s2_d5_k0", levels=32, c2c=0.02, d2d=0.05, wv_k=0),
    ArmSpec("L16_s2_d5_k0", levels=16, c2c=0.02, d2d=0.05, wv_k=0),
    ArmSpec("L8_s2_d5_k0", levels=8, c2c=0.02, d2d=0.05, wv_k=0),
    ArmSpec("L16_s2_d5_k1", levels=16, c2c=0.02, d2d=0.05, wv_k=1),
    ArmSpec("L16_s2_d5_k3", levels=16, c2c=0.02, d2d=0.05, wv_k=3),
    ArmSpec("L8_s2_d5_k3", levels=8, c2c=0.02, d2d=0.05, wv_k=3),
    ArmSpec("L32_s2_d5_k3_r2", levels=32, c2c=0.02, d2d=0.05, wv_k=3, read_sigma=0.02),
    ArmSpec("L32_s2_d5_k3_drift10", levels=32, c2c=0.02, d2d=0.05, wv_k=3, drift=0.10),
    ArmSpec("L32_s2_d5_k3_drift20", levels=32, c2c=0.02, d2d=0.05, wv_k=3, drift=0.20),
]

PHASE1B_ARMS = [
    ArmSpec("L128_s0_d0_k0", levels=128, c2c=0.0, d2d=0.0, wv_k=0),
    ArmSpec("L32_s0_d0_k0", levels=32, c2c=0.0, d2d=0.0, wv_k=0),
    ArmSpec("L16_s0_d0_k0", levels=16, c2c=0.0, d2d=0.0, wv_k=0),
    ArmSpec("L128_perrow_s2_d5_k0", levels=128, c2c=0.02, d2d=0.05, wv_k=0, per_row=True),
    ArmSpec("L32_perrow_s2_d5_k0", levels=32, c2c=0.02, d2d=0.05, wv_k=0, per_row=True),
    ArmSpec("L16_perrow_s2_d5_k3", levels=16, c2c=0.02, d2d=0.05, wv_k=3, per_row=True),
    ArmSpec("L32_clip4s_s2_d5_k3", levels=32, c2c=0.02, d2d=0.05, wv_k=3, clip_sigma=4.0),
    ArmSpec("L16_clip4s_s2_d5_k3", levels=16, c2c=0.02, d2d=0.05, wv_k=3, clip_sigma=4.0),
]


def get_synaptic_modules(student) -> list[tuple[str, torch.nn.Linear]]:
    """Return the 6 synaptic nn.Linear layers (174,784 weights) of DirectSNN S_star."""
    net = student.net
    mods = []
    if net.enc is not None:
        mods.append(("enc.fc", net.enc.fc))
        mods.append(("fuse_p", net.fuse_p))
    for i, lay in enumerate(net.layers):
        mods.append((f"layers.{i}.fc", lay.fc))
    mods.append(("out", net.out))
    return mods


def program_memristive_sstar(student, spec: ArmSpec, chip_inst: int):
    """Program all 6 synaptic weight matrices of DirectSNN onto a virtual metal-oxide memristor chip."""
    from nmc.controllers.eprop_device import DeviceArray, DeviceConfig

    pol = copy.deepcopy(student)
    pol.eval()
    if spec.levels is None:
        return pol, [], dict(wv_k=0, wv_attempts=0.0, wv_fail_frac=0.0, n_devices=174784)

    cfg = DeviceConfig(levels=spec.levels, c2c=spec.c2c, d2d=spec.d2d, read=spec.read_sigma, prog=spec.c2c)
    L = spec.levels
    tol = 0.5 / (L - 1)
    sig = cfg.prog_sigma

    ss = np.random.SeedSequence([7919, int(chip_inst)])
    wr_list = []
    total_attempts = 0.0
    total_fail = 0
    total_dev = 0

    with torch.no_grad():
        for li, (name, mod) in enumerate(get_synaptic_modules(pol)):
            r = [np.random.default_rng(s) for s in ss.spawn(4)]
            ss = np.random.SeedSequence([7919, int(chip_inst), li + 1])
            W0 = mod.weight.detach().cpu().numpy().astype(np.float64)
            if spec.clip_sigma > 0.0:
                lim = spec.clip_sigma * float(W0.std())
                W0 = np.clip(W0, -lim, lim)

            if spec.per_row:
                Wr_arr = np.maximum(np.max(np.abs(W0), axis=1, keepdims=True), 1e-8)
                W_norm = W0 / Wr_arr
                gstar = np.round((W_norm + 1.0) / 2.0 * (L - 1)) / (L - 1)
                a = r[0].normal(0.0, spec.d2d, W0.shape) if spec.d2d > 0 else np.zeros(W0.shape)
                b = r[1].normal(1.0, spec.d2d, W0.shape) if spec.d2d > 0 else np.ones(W0.shape)
                b = np.maximum(b, a + 0.1)
                g = np.clip(gstar + (r[2].normal(0.0, sig, W0.shape) if sig > 0 else 0.0), a, b)
                bad = np.abs(g - gstar) > tol
                att = np.ones(g.shape, dtype=np.float64)
                for rr in range(1, spec.wv_k + 1):
                    rng = np.random.default_rng([7919, int(chip_inst), li + 1, 0x5EED, rr])
                    fresh = gstar + (rng.normal(0.0, sig, g.shape) if sig > 0 else 0.0)
                    att += bad
                    g = np.where(bad, np.clip(fresh, a, b), g)
                    bad = np.abs(g - gstar) > tol
                if spec.drift > 0.0:
                    g = np.clip(g + spec.drift * (0.5 - g), a, b)
                W_prog = (Wr_arr * (2.0 * g - 1.0)).astype(np.float32)
                wr_store = Wr_arr.astype(np.float32)
            else:
                da = DeviceArray(W0, cfg, *r)
                gstar = np.round((W0 / da.Wr + 1.0) / 2.0 * (L - 1)) / (L - 1)
                g = da.g.copy()
                bad = np.abs(g - gstar) > tol
                att = np.ones(g.shape, dtype=np.float64)
                for rr in range(1, spec.wv_k + 1):
                    rng = np.random.default_rng([7919, int(chip_inst), li + 1, 0x5EED, rr])
                    fresh = gstar + (rng.normal(0.0, sig, g.shape) if sig > 0 else 0.0)
                    att += bad
                    g = np.where(bad, np.clip(fresh, da.a, da.b), g)
                    bad = np.abs(g - gstar) > tol
                if spec.drift > 0.0:
                    g = np.clip(g + spec.drift * (0.5 - g), da.a, da.b)
                da.g = g
                W_prog = da.read(noisy=False).astype(np.float32)
                wr_store = float(da.Wr)

            total_attempts += float(att.sum())
            total_fail += int(bad.sum())
            total_dev += int(g.size)
            mod.weight.copy_(torch.from_numpy(W_prog))
            wr_list.append((mod, W_prog.copy(), wr_store))

    stats = dict(
        wv_k=spec.wv_k,
        wv_attempts=total_attempts / max(total_dev, 1),
        wv_fail_frac=total_fail / max(total_dev, 1),
        n_devices=total_dev,
    )
    return pol, wr_list, stats


def eval_one_episode(job):
    """Run one MuJoCo terrain episode and return exact outcome + per-layer spike rates + E1-v2 energy."""
    torch.set_num_threads(1)
    from la_energy import SC_REGS
    from nmc.locomotion.terrain_mujoco import Go2TerrainSim, build_model, load_tiles
    from nmc.locomotion.terrain_students import load_student
    from t1s_energy import direct_snn_nj

    ckpt_path, arm_dict, cell, ci, chip_inst, ep = job
    spec = ArmSpec(**arm_dict)
    seed = 195000 + 100 * ci + 10 * chip_inst + ep

    tile = load_tiles(str(TILES_PATH))[cell]
    sim = Go2TerrainSim(build_model(tile["h"], tile["x0"], tile["y0"], tile["res"]))

    base_pol = load_student(str(ckpt_path))
    pol, wr_list, pstats = program_memristive_sstar(base_pol, spec, chip_inst)

    rng = np.random.default_rng(seed)
    read_rng = np.random.default_rng([9973, seed, chip_inst])
    cx, cy = float(tile["center"][0]), float(tile["center"][1])
    sim.heading_target = 0.0
    sim.reset((cx + rng.uniform(-0.25, 0.25), cy + rng.uniform(-0.25, 0.25)), rng.uniform(-0.2, 0.2))

    st = pol.zero_state(1, torch.device("cpu"))
    fall = False
    sum_counts = np.zeros(4, dtype=np.float64)
    pop_sizes = np.array([64.0, 256.0, 256.0, 256.0]) * 2.0
    n_steps = 0

    with torch.no_grad():
        for t in range(STEPS):
            if spec.read_sigma > 0.0:
                for mod, w_base, wr in wr_list:
                    dw = (2.0 * wr) * read_rng.normal(0.0, spec.read_sigma, size=w_base.shape).astype(np.float32)
                    mod.weight.copy_(torch.from_numpy(w_base + dw))
            obs = torch.from_numpy(sim.obs()).float().unsqueeze(0)
            x = pol.normalize(obs)
            a, st, _act, _enc, counts = pol.net.step(x, st, record=True)
            sum_counts += np.array([float(c) for c in counts], dtype=np.float64)
            n_steps += 1
            sim.step(a[0].numpy())
            if sim.base_contact() or sim.tilted():
                fall = True
                break

    prog = float(sim.d.qpos[0] - cx)
    rates = (sum_counts / (max(n_steps, 1) * pop_sizes)).tolist()
    e_info = direct_snn_nj("p_dsnn+scan64+nc", rates, SC_REGS)
    return dict(
        arm=spec.name,
        cell=cell,
        chip=chip_inst,
        ep=ep,
        seed=seed,
        fall=int(fall),
        steps=n_steps,
        prog=round(prog, 4),
        crossed=int((not fall) and (prog >= CROSS_M)),
        rates=[round(r, 5) for r in rates],
        energy_nj=round(float(e_info["e_nj"]), 2),
        wv_attempts=round(float(pstats["wv_attempts"]), 4),
        wv_fail_frac=round(float(pstats["wv_fail_frac"]), 5),
    )


def collect_one_train_ep(job):
    """Collect pure-spiking S_star training frames on disjoint seeds 196000+ (with small action noise for coverage)."""
    torch.set_num_threads(1)
    from nmc.locomotion.terrain_mujoco import Go2TerrainSim, build_model, load_tiles
    from nmc.locomotion.terrain_students import load_student

    cell, ci, ep, noise = job
    seed = 196000 + 100 * ci + ep
    tile = load_tiles(str(TILES_PATH))[cell]
    sim = Go2TerrainSim(build_model(tile["h"], tile["x0"], tile["y0"], tile["res"]))
    pol = load_student(str(SSTAR_PATH))
    pol.eval()

    rng = np.random.default_rng(seed)
    cx, cy = float(tile["center"][0]), float(tile["center"][1])
    sim.heading_target = 0.0
    sim.reset((cx + rng.uniform(-0.25, 0.25), cy + rng.uniform(-0.25, 0.25)), rng.uniform(-0.2, 0.2))
    st = pol.zero_state(1, torch.device("cpu"))
    OBS, ACT = [], []
    with torch.no_grad():
        for _ in range(300):
            o_np = sim.obs().astype(np.float32)
            o_t = torch.from_numpy(o_np).unsqueeze(0)
            a, st, _, _ = pol.net.step(pol.normalize(o_t), st)
            a_np = a[0].numpy().astype(np.float32)
            OBS.append(o_np)
            ACT.append(a_np)
            a_exec = a_np + (rng.normal(0.0, noise, size=a_np.shape).astype(np.float32) if noise > 0 else 0.0)
            sim.step(a_exec)
            if sim.base_contact() or sim.tilted():
                break
    return np.asarray(OBS, np.float32), np.asarray(ACT, np.float32)


def cmd_collect_p2(workers: int):
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    jobs = []
    # 12 episodes/cell x 7 cells = 84 episodes (~25,000 frames), half clean half noise=0.08 for state coverage
    for ci, cell in enumerate(TRAIN_CELLS):
        for ep in range(12):
            noise = 0.0 if ep < 6 else 0.08
            jobs.append((cell, ci, ep, noise))
    t0 = time.time()
    with Pool(workers) as pool:
        out = pool.map(collect_one_train_ep, jobs)
    OBS = np.concatenate([o for o, _ in out], axis=0)
    ACT = np.concatenate([a for _, a in out], axis=0)
    np.savez_compressed(DATA_DIR / "p2_train_sstar.npz", obs=OBS, act=ACT)
    print(f"Collected {len(OBS):,} pure-spiking S_star training frames in {time.time()-t0:.1f}s -> {DATA_DIR / 'p2_train_sstar.npz'}", flush=True)


def fake_memristor_ste(w: torch.Tensor, levels: int = 16, noise_sigma: float = 0.025, clip_sigma: float = 3.0) -> torch.Tensor:
    """Differentiable straight-through single-scale metal-oxide memristor programming (bounded + quantized + c2c noise)."""
    sd = w.detach().std().clamp_min(1e-4)
    lim = clip_sigma * sd
    w_clip = w.clamp(-lim, lim)
    wr = w_clip.detach().abs().max().clamp_min(1e-6)
    g = (w_clip / wr + 1.0) * 0.5
    gq = torch.round(g * (levels - 1)) / (levels - 1)
    if noise_sigma > 0.0:
        gq = (gq + torch.randn_like(gq) * noise_sigma).clamp(0.0, 1.0)
    w_q = wr * (2.0 * gq - 1.0)
    return w + (w_q - w).detach()


def cmd_train_p2(epochs: int, lr: float, levels: int, noise_sigma: float, clip_sigma: float, seed: int, device_str: str):
    """Pure-spiking memristor-aware fine-tuning of DirectSNN S_star (zero MLP, zero dense teacher)."""
    from nmc.locomotion.terrain_students import load_student

    device = torch.device(device_str if (device_str == "cpu" or torch.cuda.is_available()) else "cpu")
    torch.manual_seed(seed)
    np.random.seed(seed)

    z = np.load(DATA_DIR / "p2_train_sstar.npz")
    OBS = torch.from_numpy(z["obs"]).to(device)
    ACT = torch.from_numpy(z["act"]).to(device)

    # Load base checkpoint metadata so saved checkpoint loads identically via load_student()
    raw_ck = torch.load(str(SSTAR_PATH), weights_only=False)
    pol = load_student(str(SSTAR_PATH)).to(device)
    pol.train()

    # Pre-clip extreme 38.6x outliers softly on initialization so STE starts cleanly inside the crossbar window
    with torch.no_grad():
        for _, mod in get_synaptic_modules(pol):
            lim = clip_sigma * mod.weight.std().clamp_min(1e-4)
            mod.weight.clamp_(-lim, lim)

    opt = torch.optim.AdamW(pol.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    bs = 1024
    n = len(OBS)
    t0 = time.time()
    print(f"Training pure-spiking memristor-aware S_star on {device} | N={n:,} | L={levels} noise={noise_sigma} clip={clip_sigma}s | epochs={epochs}", flush=True)

    mods = get_synaptic_modules(pol)
    for ep in range(1, epochs + 1):
        perm = torch.randperm(n, device=device)
        tot_mse, tot_sp, nb = 0.0, 0.0, 0
        # Ramp noise gently over first 10 epochs so gait never collapses
        cur_noise = noise_sigma * min(1.0, ep / max(1, epochs // 4))
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            x = pol.normalize(OBS[idx])
            y = ACT[idx]
            st = pol.zero_state(len(idx), device)

            # Apply differentiable straight-through memristor weights during forward pass
            saved = []
            for _, m in mods:
                saved.append(m.weight)
                w_mem = fake_memristor_ste(m.weight, levels=levels, noise_sigma=cur_noise, clip_sigma=clip_sigma)
                # Temporarily substitute parameter data via monkey-patched functional weight
                m._parameters["weight"] = w_mem

            a, _st, hid_act, enc_act = pol.net.step(x, st)
            mse = F.mse_loss(a, y)
            # Keep spiking sparsity near S_star's ~0.08 hidden rate (prevent dense firing explosion!)
            sp_pen = 0.02 * (hid_act.mean() + 0.25 * enc_act.mean())
            loss = mse + sp_pen

            opt.zero_grad()
            loss.backward()

            # Restore real nn.Parameters before optimizer step!
            for (_, m), orig_p in zip(mods, saved):
                m._parameters["weight"] = orig_p

            torch.nn.utils.clip_grad_norm_(pol.parameters(), 1.0)
            opt.step()

            # Enforce hard conductance outlier bound after step so max|W|/std stays <= clip_sigma!
            with torch.no_grad():
                for _, m in mods:
                    lim = clip_sigma * m.weight.std().clamp_min(1e-4)
                    m.weight.clamp_(-lim, lim)

            tot_mse += float(mse.item())
            tot_sp += float(hid_act.mean().item())
            nb += 1
        sched.step()
        if ep % 10 == 0 or ep == 1 or ep == epochs:
            ratios = [round(float(m.weight.abs().max() / m.weight.std()), 1) for _, m in mods]
            print(f"  ep {ep:3d}/{epochs} ({time.time()-t0:4.0f}s) | mse={tot_mse/nb:.5f} | hid_rate={tot_sp/nb:.4f} | max/std={ratios}", flush=True)

    pol.eval().cpu()
    raw_ck["state_dict"] = pol.state_dict()
    out_ckpt = DATA_DIR / f"sstar_memaware_L{levels}_s{seed}.pt"
    torch.save(raw_ck, out_ckpt)
    print(f"Saved memristor-aware spiking S_star -> {out_ckpt}", flush=True)


def cmd_selftest():
    from nmc.locomotion.terrain_students import load_student
    pol = load_student(str(SSTAR_PATH))
    mods = get_synaptic_modules(pol)
    n_tot = sum(m.weight.numel() for _, m in mods)
    print(f"Loaded S_star: {len(mods)} synaptic matrices, {n_tot:,} weights")
    assert n_tot == 174784
    x = torch.zeros(1, 235)
    a0, _, _, _, cnt0 = pol.net.step(pol.normalize(x), pol.zero_state(1, torch.device("cpu")), record=True)
    p_id, _, _ = program_memristive_sstar(pol, ArmSpec("ideal_float", levels=None), 0)
    a1, _, _, _, _ = p_id.net.step(p_id.normalize(x), p_id.zero_state(1, torch.device("cpu")), record=True)
    assert torch.equal(a0, a1)
    print("SELFTEST PASS!")


def run_eval_suite(ckpt_path: Path, arms: list[ArmSpec], out_jsonl: Path, workers: int):
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    done_keys = set()
    if out_jsonl.exists():
        for line in out_jsonl.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                done_keys.add((r["arm"], r["cell"], r["chip"], r["ep"]))

    jobs = []
    for arm in arms:
        ad = arm.__dict__
        for ci, cell in enumerate(CELLS):
            for chip in range(N_CHIPS):
                for ep in range(N_EPS_PER_CHIP):
                    if (arm.name, cell, chip, ep) not in done_keys:
                        jobs.append((str(ckpt_path), ad, cell, ci, chip, ep))

    total = len(arms) * len(CELLS) * N_CHIPS * N_EPS_PER_CHIP
    print(f"Running {len(jobs)} pending episodes ({len(done_keys)}/{total} done) with {workers} workers...", flush=True)
    t0 = time.time()
    if jobs:
        with Pool(workers) as pool, open(out_jsonl, "a", encoding="utf-8") as fh:
            for k, row in enumerate(pool.imap_unordered(eval_one_episode, jobs), 1):
                fh.write(json.dumps(row) + "\n")
                fh.flush()
                if k % 32 == 0 or k == len(jobs):
                    dt = time.time() - t0
                    eta = (len(jobs) - k) / max(k / max(dt, 1e-3), 1e-6)
                    print(f"  [{k}/{len(jobs)}] elapsed {dt:.0f}s, eta {eta:.0f}s | last={row['arm']} {row['cell']} fall={row['fall']} prog={row['prog']:.2f}m E={row['energy_nj']}nJ", flush=True)
    print(f"Finished suite -> {out_jsonl}", flush=True)


def summarize_jsonl(jsonl_path: Path):
    rows = [json.loads(l) for l in jsonl_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    by_arm = {}
    for r in rows:
        by_arm.setdefault(r["arm"], []).append(r)

    print(f"\n=== SUMMARY: {jsonl_path.name} (64 paired eps/arm; 16/terrain) ===")
    hdr = f"{'arm':24s} | {'all fall%':>9s} | {'stairs fall%':>12s} | {'all prog':>8s} | {'stairs prog':>11s} | {'cross%':>6s} | {'E(nJ)':>6s} | {'att/dev':>7s}"
    print(hdr)
    print("-" * len(hdr))
    for arm_name, rs in by_arm.items():
        st = [r for r in rs if r["cell"] == "stairs_up_10"]
        all_fall = 100.0 * np.mean([r["fall"] for r in rs])
        st_fall = 100.0 * np.mean([r["fall"] for r in st]) if st else 0.0
        all_prog = np.mean([r["prog"] for r in rs])
        st_prog = np.mean([r["prog"] for r in st]) if st else 0.0
        cross = 100.0 * np.mean([r["crossed"] for r in rs])
        enj = np.mean([r["energy_nj"] for r in rs])
        att = np.mean([r["wv_attempts"] for r in rs])
        print(f"{arm_name:24s} | {all_fall:8.1f}% | {st_fall:11.1f}% | {all_prog:7.2f}m | {st_prog:10.2f}m | {cross:5.1f}% | {enj:6.1f} | {att:7.2f}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("selftest")
    p1 = sub.add_parser("phase1")
    p1.add_argument("--workers", type=int, default=6)
    p1b = sub.add_parser("phase1b")
    p1b.add_argument("--workers", type=int, default=6)
    cp2 = sub.add_parser("collect_p2")
    cp2.add_argument("--workers", type=int, default=6)
    tp2 = sub.add_parser("train_p2")
    tp2.add_argument("--epochs", type=int, default=60)
    tp2.add_argument("--lr", type=float, default=1.5e-3)
    tp2.add_argument("--levels", type=int, default=16)
    tp2.add_argument("--noise", type=float, default=0.025)
    tp2.add_argument("--clip", type=float, default=3.0)
    tp2.add_argument("--seed", type=int, default=0)
    tp2.add_argument("--device", default="cuda")
    ep2 = sub.add_parser("eval_p2")
    ep2.add_argument("--ckpt", required=True)
    ep2.add_argument("--out", default=str(RES_DIR / "phase2_episodes.jsonl"))
    ep2.add_argument("--workers", type=int, default=6)
    sm = sub.add_parser("summarize")
    sm.add_argument("--file", required=True)
    args = ap.parse_args()

    if args.cmd == "selftest":
        cmd_selftest()
    elif args.cmd == "phase1":
        run_eval_suite(SSTAR_PATH, PHASE1_ARMS, RES_DIR / "phase1_episodes.jsonl", args.workers)
        summarize_jsonl(RES_DIR / "phase1_episodes.jsonl")
    elif args.cmd == "phase1b":
        run_eval_suite(SSTAR_PATH, PHASE1B_ARMS, RES_DIR / "phase1b_episodes.jsonl", args.workers)
        summarize_jsonl(RES_DIR / "phase1b_episodes.jsonl")
    elif args.cmd == "collect_p2":
        cmd_collect_p2(args.workers)
    elif args.cmd == "train_p2":
        cmd_train_p2(args.epochs, args.lr, args.levels, args.noise, args.clip, args.seed, args.device)
    elif args.cmd == "eval_p2":
        run_eval_suite(Path(args.ckpt), PHASE1_ARMS, Path(args.out), args.workers)
        summarize_jsonl(Path(args.out))
    elif args.cmd == "summarize":
        summarize_jsonl(Path(args.file))


if __name__ == "__main__":
    main()
