"""I10 test vectors (archive/I10_activity_power/PLAN.md). CPU only (MuJoCo), no GPU.

  python scripts/i10_vectors.py collect --set test     # closed-loop integer S_star, seeds 101000 + 10 cell + ep
  python scripts/i10_vectors.py collect --set train    # dense-twin distillation data, seeds 102000 + 10 cell + ep
  python scripts/i10_vectors.py sstar                  # S_star vectors (csim + power window) + bit-exact check
  python scripts/i10_vectors.py dense                  # train + quantise the dense twin, its vectors
Output: $I10_BUILD/tv/{sstar,dense}/{csim,window}/ (default C:/Users/hapos/i10_build), data npz in $I10_BUILD/data,
and small JSON summaries in archive/I10_activity_power/results/.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from multiprocessing import Pool

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import numpy as np  # noqa: E402

BUILD = os.environ.get("I10_BUILD", "C:/Users/hapos/i10_build")
SSTAR = os.path.join(ROOT, "assets", "t1_terrain", "t1s_final", "S_star_g1none_it150.pt")
TILES = os.path.join(ROOT, "assets", "t1_terrain", "t1s_final", "tiles_5001.npz")
RES = os.path.join(ROOT, "archive", "I10_activity_power", "results")
TEST_CELLS = ["flat", "rough_04", "slope_up_20", "stairs_up_10"]
TRAIN_CELLS = ["flat", "rough_04", "rough_08", "slope_up_20", "slope_down_20", "stairs_up_10", "stairs_down_10",
               "stairs_up_15", "boxes_10"]
WIN0, WINLEN = 150, 16


def run_episode(job):
    import torch
    torch.set_num_threads(1)
    from nmc.fpga.dsnn_int import DSNNInt
    from nmc.locomotion.terrain_mujoco import Go2TerrainSim, build_model, load_tiles
    from nmc.locomotion.terrain_students import load_student
    cell, ci, ep, seed, steps, noise = job[:6]
    cond = job[6] if len(job) > 6 else "nominal"
    tile = load_tiles(TILES)[cell]
    sim = Go2TerrainSim(build_model(tile["h"], tile["x0"], tile["y0"], tile["res"]))
    if cond == "ice":   # PLAN_A1: floor friction 0.15, floor priority 2 (the floor alone sets foot friction)
        import mujoco
        sim.m.geom_priority[sim.terrain_geom] = 2
        sim.m.geom_friction[sim.terrain_geom, 0] = 0.15
    elif cond == "weakRL":   # PLAN_A1: rear-left KP, KD, torque limits x 0.6 (per-joint PD, as LC5)
        _patch_weak(sim, "RL", 0.6)
    m = DSNNInt(load_student(SSTAR))
    rng = np.random.default_rng(seed)
    cx, cy = tile["center"][0], tile["center"][1]
    sim.heading_target = 0.0
    sim.reset((cx + rng.uniform(-0.25, 0.25), cy + rng.uniform(-0.25, 0.25)), rng.uniform(-0.2, 0.2))
    XQ, ACT = [], []
    fall = False
    for t in range(steps):
        o = torch.from_numpy(sim.obs()).unsqueeze(0)
        xq = m.quant_input(o)
        a_int, _ = m.step_q(xq, track=False)
        XQ.append(xq[0].numpy().astype(np.int64))
        ACT.append(a_int[0].numpy().astype(np.int64))
        a = a_int[0].double().numpy() / 2 ** m.FA
        if noise > 0:  # training data only: perturb the executed action for state coverage (labels are clean)
            a = a + rng.normal(0, noise, size=a.shape)
        sim.step(a)
        if sim.base_contact() or sim.tilted():
            fall = True
            break
    return dict(cell=cell, ci=ci, ep=ep, seed=seed, XQ=np.array(XQ), ACT=np.array(ACT), fall=fall,
                prog=float(sim.d.qpos[0] - cx))


def _patch_weak(sim, leg, gain):
    import types
    import mujoco
    from nmc.locomotion import terrain_mujoco as TM
    kp, kd, sat, elim = (np.full(12, v) for v in (TM.KP, TM.KD, TM.SAT, TM.ELIM))
    idx = [i for i, n in enumerate(TM.MJ_JOINTS) if n.startswith(leg + "_")]
    for arr in (kp, kd, sat, elim):
        arr[idx] *= gain

    def step(self, action_isaac):
        a = np.asarray(action_isaac, dtype=np.float64)
        self.last_action = a.copy()
        tgt = (TM.DEFAULT_Q_ISAAC + TM.ACTION_SCALE * a)[TM.I2M]
        for _ in range(TM.DECIM):
            q, qd = self.d.qpos[self.qadr], self.d.qvel[self.vadr]
            tau = kp * (tgt - q) - kd * qd
            v = np.clip(qd, -TM.VLIM, TM.VLIM)
            hi = np.minimum(sat * (1.0 - v / TM.VLIM), elim)
            lo = np.maximum(sat * (-1.0 - v / TM.VLIM), -elim)
            self.d.ctrl[:] = np.clip(tau, lo, hi)
            mujoco.mj_step(self.m, self.d, nstep=self.sub)
        return 0.0
    sim.step = types.MethodType(step, sim)


def fault(a):
    """PLAN_A1: faulted (ice, weakRL) and flat-healthy traces of the integer S_star; S_star window vectors."""
    from nmc.fpga import i10_int as I
    from nmc.fpga.dsnn_int import DSNNInt
    from nmc.locomotion.terrain_students import load_student
    conds = ["ice", "weakRL", "nominal"]
    jobs = [("flat", ci, e, 103000 + 10 * ci + e, 300, 0.0, c) for ci, c in enumerate(conds) for e in range(8)]
    with Pool(a.workers) as p:
        res = p.map(run_episode, jobs)
    m = DSNNInt(load_student(SSTAR))
    A = I.sstar_arrays(m)
    params = I.sstar_params_words(A)
    info = {}
    for ci, c in enumerate(conds):
        rs = [r for r in res if r["ci"] == ci]
        XW, src = [], []
        for r in rs:
            if len(r["XQ"]) >= WIN0 + WINLEN and len(XW) < 4:
                XW.append(r["XQ"][WIN0:WIN0 + WINLEN]); src.append(int(r["seed"]))
        assert len(XW) == 4, (c, [len(r["XQ"]) for r in rs])
        XW = np.concatenate(XW)
        ow = np.array([I.sstar_ref(A, x)[0] for x in XW])
        assert np.array_equal(ow[:, :12], m.step_np(XW))
        name = {"nominal": "window_flat"}.get(c, f"window_{c}")
        I.write_tv(os.path.join(BUILD, "tv", "sstar", name), params, XW, ow)
        sizes = np.array([64, 256, 256, 256])
        info[c] = dict(tv=name, seeds=src, falls=[bool(r["fall"]) for r in rs], steps=[len(r["XQ"]) for r in rs],
                       prog=[round(r["prog"], 2) for r in rs],
                       rates_window=(ow[:, 12:16].sum(0) / (len(XW) * 2 * sizes)).tolist())
    json.dump(info, open(os.path.join(RES, "vectors_fault.json"), "w"), indent=1)
    print(json.dumps(info, indent=1))


def collect(a):
    os.makedirs(os.path.join(BUILD, "data"), exist_ok=True)
    if a.set == "test":
        jobs = [(c, ci, e, 101000 + 10 * ci + e, 300, 0.0) for ci, c in enumerate(TEST_CELLS) for e in range(2)]
    else:
        jobs = [(c, ci, e, 102000 + 10 * ci + e, 500, 0.1 if e % 2 else 0.0)
                for ci, c in enumerate(TRAIN_CELLS) for e in range(4)]
    t0 = time.time()
    with Pool(a.workers) as p:
        res = p.map(run_episode, jobs)
    out = {}
    for r in res:
        k = f"{r['cell']}|{r['ep']}"
        out[f"XQ|{k}"] = r["XQ"]
        out[f"ACT|{k}"] = r["ACT"]
        print(f"{k}: seed {r['seed']} steps {len(r['XQ'])} fall {r['fall']} prog {r['prog']:.2f} m", flush=True)
    np.savez_compressed(os.path.join(BUILD, "data", f"i10_{a.set}.npz"), **out)
    os.makedirs(RES, exist_ok=True)
    json.dump({f"{r['cell']}|{r['ep']}": dict(seed=r["seed"], steps=len(r["XQ"]), fall=r["fall"], prog=r["prog"])
               for r in res}, open(os.path.join(RES, f"episodes_{a.set}.json"), "w"), indent=1)
    print(f"collect {a.set}: {len(res)} episodes, {time.time() - t0:.0f} s")


def window_frames(Z):
    """PLAN: frames 150-165 of episode 0 of each test cell (episode 1 if episode 0 is too short)."""
    XQ, src = [], []
    for c in TEST_CELLS:
        for ep in (0, 1):
            x = Z[f"XQ|{c}|{ep}"]
            if len(x) >= WIN0 + WINLEN:
                XQ.append(x[WIN0:WIN0 + WINLEN])
                src.append(f"{c}|{ep}")
                break
        else:
            raise RuntimeError(f"no episode of {c} reaches step {WIN0 + WINLEN}")
    return np.concatenate(XQ), src


def all_test_frames(Z):
    keys = [f"{c}|{e}" for c in TEST_CELLS for e in (0, 1)]
    return np.concatenate([Z[f"XQ|{k}"] for k in keys]), np.concatenate([Z[f"ACT|{k}"] for k in keys])


def sstar(a):
    import torch
    from nmc.fpga import i10_int as I
    from nmc.fpga.dsnn_int import DSNNInt
    from nmc.locomotion.terrain_students import load_student
    m = DSNNInt(load_student(SSTAR))
    A = I.sstar_arrays(m)
    I.sstar_domain(A)
    params = I.sstar_params_words(A)
    Z = np.load(os.path.join(BUILD, "data", "i10_test.npz"))
    XQ, ACT = all_test_frames(Z)
    ref = m.step_np(XQ)
    assert np.array_equal(ref, ACT), "closed-loop torch ACT != step_np"
    outs = np.array([I.sstar_ref(A, x)[0] for x in XQ])
    assert np.array_equal(outs[:, :12], ref), "sstar_ref != DSNNInt.step_np"
    I.write_tv(os.path.join(BUILD, "tv", "sstar", "csim"), params, XQ, outs)
    XW, src = window_frames(Z)
    ow, spikes = [], []
    for x in XW:
        o, s = I.sstar_ref(A, x, want_spikes=True)
        ow.append(o)
        spikes.append(s)
    ow = np.array(ow)
    I.write_tv(os.path.join(BUILD, "tv", "sstar", "window"), params, XW, ow)
    sizes = [64, 256, 256, 256]
    rates_win = (ow[:, 12:16].sum(0) / (len(XW) * 2 * np.array(sizes))).tolist()
    rates_all = (outs[:, 12:16].sum(0) / (len(XQ) * 2 * np.array(sizes))).tolist()
    # per-tick spike vectors of the window (activity figure)
    sp = {f"t{t}_l{l}": np.array([s[t][l] for s in spikes], np.uint8) for t in range(2) for l in range(4)}
    np.savez_compressed(os.path.join(BUILD, "data", "i10_window_spikes.npz"), XQ=XW, **sp)
    sat = int(np.sum(np.abs(outs[:, :12]) > (1 << 31)))
    info = dict(params_words=int(params.size), csim_frames=int(len(XQ)), window_frames=int(len(XW)),
                window_source=src, rates_window=rates_win, rates_all_test=rates_all,
                act_words_over_int32=sat, check="sstar_ref == DSNNInt.step_np on all frames; closed-loop ACT == step_np")
    json.dump(info, open(os.path.join(RES, "vectors_sstar.json"), "w"), indent=1)
    print(json.dumps(info, indent=1))


def dense(a):
    import torch
    from nmc.fpga import i10_int as I
    torch.manual_seed(0)
    np.random.seed(0)
    Zt = np.load(os.path.join(BUILD, "data", "i10_train.npz"))
    keys = sorted({k.split("|", 1)[1] for k in Zt.files})
    Xtr = np.concatenate([Zt[f"XQ|{k}"] for k in keys]).astype(np.float64) / 4096.0
    Ytr = np.concatenate([Zt[f"ACT|{k}"] for k in keys]).astype(np.float64) / 4096.0
    Z = np.load(os.path.join(BUILD, "data", "i10_test.npz"))
    XQ, ACT = all_test_frames(Z)
    Xte, Yte = XQ.astype(np.float64) / 4096.0, ACT.astype(np.float64) / 4096.0
    net = I.DenseTwin().double()
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-4)
    X, Y = torch.from_numpy(Xtr), torch.from_numpy(Ytr)
    n = len(X)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.iters)
    for it in range(a.iters):
        idx = torch.randint(0, n, (512,))
        loss = ((net(X[idx]) - Y[idx]) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if it % 1000 == 0 or it == a.iters - 1:
            with torch.no_grad():
                te = float(((net(torch.from_numpy(Xte)) - torch.from_numpy(Yte)) ** 2).mean())
            print(f"it {it} train {float(loss.detach()):.5f} test {te:.5f}", flush=True)
    net = net.float()
    with torch.no_grad():
        _, hs = net(X.float(), return_hidden=True)
    scales = [float(np.percentile(h.numpy(), 99.99)) / 127.0 for h in hs]
    D = I.DenseInt(net, scales)
    out_te, hs_te = D.forward(XQ)
    with torch.no_grad():
        yf = net(torch.from_numpy(Xte).float()).double().numpy()
    act_i = out_te[:, :12] / 4096.0
    XW, src = window_frames(Z)
    ow, hw = D.forward(XW)
    params = D.params_words()
    I.write_tv(os.path.join(BUILD, "tv", "dense", "csim"), params, XQ, out_te)
    I.write_tv(os.path.join(BUILD, "tv", "dense", "window"), params, XW, ow)
    torch.save(dict(state_dict=net.state_dict(), scales=scales), os.path.join(BUILD, "data", "dense_twin.pt"))
    np.savez_compressed(os.path.join(BUILD, "data", "i10_window_dense_act.npz"), **{f"h{k + 1}": h for k, h in enumerate(hw)})
    info = dict(train_frames=int(n), test_frames=int(len(XQ)), iters=a.iters, act_scales=scales,
                shifts=dict(S1=D.S1, S2=D.S2, S3=D.S3, S4=D.S4, SD=D.SD),
                mae_float_vs_sstar=float(np.abs(yf - Yte).mean()), mae_int_vs_sstar=float(np.abs(act_i - Yte).mean()),
                mae_int_vs_float=float(np.abs(act_i - yf).mean()),
                nonzero_frac_test=[float((h > 0).mean()) for h in hs_te],
                nonzero_frac_window=[float((h > 0).mean()) for h in hw],
                sat127_frac_window=[float((h >= 127).mean()) for h in hw],
                params_words=int(params.size), window_source=src)
    json.dump(info, open(os.path.join(RES, "vectors_dense.json"), "w"), indent=1)
    print(json.dumps(info, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["collect", "sstar", "dense", "fault"])
    ap.add_argument("--set", default="test", choices=["test", "train"])
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--iters", type=int, default=3000)
    a = ap.parse_args()
    os.makedirs(RES, exist_ok=True)
    {"collect": collect, "sstar": sstar, "dense": dense, "fault": fault}[a.mode](a)


if __name__ == "__main__":
    main()
