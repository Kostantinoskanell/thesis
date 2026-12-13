"""F5 task 5: the L-ReS-RMA adapter in integer arithmetic -- closed-loop check, agreement and test vectors.

Arms (D43 locked configuration: use_manifold=False, phys_scale 0.85, Pathway A on the host in float):
  Frozen           float t2c_sp walker, no adapter
  ReS-float        D43 `LRTMAWalker(adapter_kind="res_rma")` (float extractor + adapter)
  int-Frozen       F5 integer walker (= walker_infer IP), no adapter
  int-ReS          F5 integer walker + F5 integer extractor/adapter (= loco_adapter IP) + host Pathway A
Conditions (scripts/lrtma_eval.py LOCO_CONDS): none, weak_RL_0.6, weak_FR_0.5, weak_FL_0.5. Episodes: the 16 L9 commands
x seeds 95400-95401 (F5 range, disjoint from D43's 71000/72000 and X2's 75000 blocks), walkers s0-s2.
Modes:
  --mode validate  closed loop -> archive/F5_walker_fpga/results/adapter_<arm>_<cond>_s<k>.json
  --mode export    test vectors fpga/hls/tv_adapter/s<k>/ from int-ReS closed-loop walking under weak_RL_0.6 and
                   none (obs_q stream -> expected words), plus an open-loop agreement table int vs float adapter on
                   the same observation stream (results/adapter_agreement.json)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src")); sys.path.insert(0, os.path.join(ROOT, "scripts"))

import numpy as np

CONDS = ["none", "weak_RL_0.6", "weak_FR_0.5", "weak_FL_0.5"]
ARMS = ["Frozen", "ReS-float", "int-Frozen", "int-ReS"]
RES = os.path.join(ROOT, "archive", "F5_walker_fpga", "results")


class IntStack:
    """Integer walker + integer L-ReS-RMA (e_hat) + host Pathway A; NpPopSAN-style policy interface."""

    def __init__(self, wseed: int, adapter: bool = True, record: bool = False):
        from nmc.fpga.loco_adapter_int import LocoAdapterInt, build_adapter_params
        from nmc.fpga.walker_int import WalkerInt, build_params
        from nmc.locomotion.l9_io import load_policy
        self.walker = WalkerInt(build_params(load_policy(os.path.join(ROOT, "assets", "lrtma", f"t2c_sp_s{wseed}.pt"))))
        self.adapter = LocoAdapterInt(build_adapter_params(os.path.join(ROOT, "assets", "lrtma", f"s2_res_rma_s{wseed}.pt"))) \
            if adapter else None
        self.name, self.kind = "int-ReS" if adapter else "int-Frozen", "snn"
        self.record = record
        self.trace = []

    def reset(self, n, mask=None):
        self.walker.reset(n, mask)
        if self.adapter is not None:
            self.adapter.reset(n, mask)
        self._first = np.ones(n, bool)
        self.last_e_hat = np.zeros((n, 6))

    def on_dead(self, dead):
        self.walker.on_dead(dead)
        self.alive = ~np.asarray(dead, bool)

    def rates(self):
        return self.walker.rates()

    def act(self, obs):
        from nmc.locomotion.lrtma import physics_compensate_action
        first = self._first.copy()
        a_nom = self.walker.act(obs)            # quantises obs internally (same obs_q as below)
        if self.adapter is None:
            self._first[:] = False
            return a_nom
        oq = self.walker.quantise_obs(obs)
        o = self.adapter.step(oq, first)
        self._first[:] = False
        self.last_e_hat = o["e_hat"] / 2.0 ** 16
        if self.record:
            self.trace.append(dict(obs_q=oq, first=first, out=o, alive=getattr(self, "alive", np.ones(len(obs), bool)).copy()))
        return physics_compensate_action(a_nom, obs, self.last_e_hat, phys_scale=0.85)


def build(arm, wseed, B, seed):
    from lrtma_eval import build_walker
    if arm == "Frozen":
        return build_walker("Frozen", wseed, B, seed)
    if arm == "ReS-float":
        return build_walker("L-ReS-RMA", wseed, B, seed)
    if arm == "int-Frozen":
        return IntStack(wseed, adapter=False)
    if arm == "int-ReS":
        return IntStack(wseed, adapter=True)
    raise ValueError(arm)


def run_cond(pol, cond, eps, n_steps=1000):
    from lrtma_collect import PerEnvBodyShiftBatch
    from lrtma_eval import apply_cond_to_batch
    from nmc.locomotion.mujoco_walker import FALL_HEIGHT, FALL_UPZ, SETTLE
    B = len(eps)
    env = PerEnvBodyShiftBatch(B)
    for i, ep in enumerate(eps):
        env.reset_env(i, np.random.default_rng(ep.seed), randomize=True)
        env.cmd[i] = ep.cmd
    pol.reset(B)
    alive = np.ones(B, bool); fall = np.full(B, -1)
    VB = np.zeros((n_steps, B, 2)); WZ = np.zeros((n_steps, B)); CMD = np.zeros((n_steps, B, 3))
    eerr = np.zeros(B); ecnt = np.zeros(B)
    for t in range(n_steps):
        e_true = apply_cond_to_batch(env, cond, t)
        obs = env.obs()
        act = pol.act(obs)
        if hasattr(pol, "last_e_hat") and t >= 50:
            err = np.abs(np.asarray(pol.last_e_hat) - e_true[None]).mean(1)
            eerr[alive] += err[alive]; ecnt[alive] += 1
        env.step(act, active=alive)
        h, upz, _, vb, wz = env.base_quantities()
        VB[t], WZ[t], CMD[t] = vb, wz, env.cmd
        fell = alive & ((upz < FALL_UPZ) | (h < FALL_HEIGHT))
        fall[fell] = t
        alive &= ~fell
        if hasattr(pol, "on_dead"):
            pol.on_dead(~alive)
        if not alive.any():
            break
    rows = []
    for i, ep in enumerate(eps):
        L = n_steps if fall[i] < 0 else int(fall[i]) + 1
        st = slice(SETTLE, L)
        xy = float(np.linalg.norm(VB[st, i] - CMD[st, i, :2], axis=1).mean()) if L > SETTLE else float("nan")
        wze = float(np.abs(WZ[st, i] - CMD[st, i, 2]).mean()) if L > SETTLE else float("nan")
        rows.append(dict(tag=ep.tag, seed=ep.seed, cmd=list(ep.cmd), fell=bool(fall[i] >= 0), steps=L, xy_err=xy,
                         wz_err=wze, task_fail=bool(fall[i] >= 0 or not (xy <= 0.35)),
                         e_mae=float(eerr[i] / max(ecnt[i], 1))))
    return rows


def eps_set():
    from lrtma_eval import build_loco_episodes
    return build_loco_episodes(seed_start=95400, n_seeds_per_cmd=2)


def job(task):
    arm, cond, wseed = task
    import torch
    torch.set_num_threads(1)
    t0 = time.time()
    eps = eps_set()
    pol = build(arm, wseed, len(eps), 95400 + 17 * wseed)
    rows = run_cond(pol, cond, eps)
    rec = dict(arm=arm, cond=cond, walker_seed=wseed, episodes=rows, seconds=time.time() - t0)
    if isinstance(pol, IntStack) and pol.adapter is not None:
        rec["adapter_ranges"] = pol.adapter.ranges
        rec["adapter_saturations"] = pol.adapter.sat
    json.dump(rec, open(os.path.join(RES, f"adapter_{arm}_{cond}_s{wseed}.json"), "w"))
    return f"{arm} {cond} s{wseed}: falls {sum(r['fell'] for r in rows)}/{len(rows)} task-fail " \
           f"{sum(r['task_fail'] for r in rows)} ({time.time() - t0:.0f} s)"


def write_adapter_dir(d, p, F, E, meta):
    from f5_export_vectors import pack_bytes, u32
    os.makedirs(d, exist_ok=True)
    np.concatenate([u32(p.header()), u32(p.BETA), u32(p.RHO), u32(p.BA), u32(p.VTH), u32(p.BE), u32(p.MBE),
                    pack_bytes(p.Wi, p.Wr, p.We)]).tofile(os.path.join(d, "params.bin"))
    np.concatenate([u32([len(F)]), u32(np.asarray(F).reshape(-1))]).tofile(os.path.join(d, "frames.bin"))
    u32(np.asarray(E).reshape(-1)).tofile(os.path.join(d, "expected.bin"))
    with open(os.path.join(d, "meta.txt"), "w") as f:
        f.write(meta + f"\nscales {p.scales}; MI {p.MI} SI {p.SI} MR {p.MR} SR {p.SR} SE {p.SE}\n")


def export_from_walker_tv(a):
    """Open-loop vectors: the adapter run over the recorded walker observation streams fpga/hls/tv_walker/*
    (nominal closed-loop walking s0-s2 and the stress set: held + random int16 observations). No MuJoCo."""
    from nmc.fpga.loco_adapter_int import LocoAdapterInt, build_adapter_params
    for name in ["s0", "s1", "s2", "stress"]:
        k = 0 if name == "stress" else int(name[1])
        Fw = np.fromfile(os.path.join(ROOT, "fpga", "hls", "tv_walker", name, "frames.bin"), "<u4")
        n = int(Fw[0]); Fw = Fw[1:].reshape(n, 25).astype(np.int64)
        oq = np.empty((n, 48), np.int64)
        oq[:, 0::2] = Fw[:, 1:] & 0xFFFF; oq[:, 1::2] = (Fw[:, 1:] >> 16) & 0xFFFF
        oq = np.where(oq >= 32768, oq - 65536, oq)
        p = build_adapter_params(os.path.join(ROOT, "assets", "lrtma", f"s2_res_rma_s{k}.pt"))
        ad = LocoAdapterInt(p); ad.reset(1)
        E = []
        for t in range(n):
            o = ad.step(oq[t:t + 1], np.array([bool(Fw[t, 0] & 1)]))
            E.append(LocoAdapterInt.out_words(o, 0))
        d = os.path.join(ROOT, "fpga", "hls", "tv_adapter", f"w{name}")
        write_adapter_dir(d, p, Fw, np.array(E), f"adapter s2_res_rma_s{k}.pt over the walker vectors tv_walker/{name} "
                          f"({n} frames, {int((Fw[:, 0] & 1).sum())} episodes); saturations {ad.sat}")
        print(name, n, "frames, saturations", ad.sat, "ranges", {q: v for q, v in ad.ranges.items()}, flush=True)


def export(a):
    """Vectors from int-ReS closed loop (weak_RL_0.6 then none, 600 steps, 4 commands) + open-loop agreement."""
    import torch
    torch.set_num_threads(1)
    from nmc.fpga.loco_adapter_int import OUT_WORDS, LocoAdapterInt, build_adapter_params
    from nmc.locomotion.lrtma import LocoReafferenceExtractor, LocoReSRMA
    from nmc.locomotion.mujoco_walker import Episode
    agree = {}
    for wseed in [int(x) for x in a.walkers.split(",")]:
        frames, expect, obs_float = [], [], []
        for ci, cond in enumerate(["weak_RL_0.6", "none", "weak_FL_0.5"]):
            eps = [Episode(cmd=c, seed=95500 + 10 * ci + i, tag=k) for i, (k, c) in
                   enumerate([("fwd0.6", (0.6, 0, 0)), ("back0.5", (-0.5, 0, 0)), ("yawL0.8", (0, 0, 0.8)), ("stop", (0, 0, 0))])]
            pol = IntStack(wseed, adapter=True, record=True)
            obs_log = []
            orig_act = pol.act

            def act_logged(obs, _f=orig_act, _l=obs_log):
                _l.append(np.asarray(obs, np.float64).copy())
                return _f(obs)
            pol.act = act_logged
            run_cond(pol, cond, eps, n_steps=a.steps)
            for b in range(len(eps)):
                for t, st in enumerate(pol.trace):
                    if not st["alive"][b]:
                        break
                    oq = st["obs_q"][b]
                    fw = np.empty(25, np.int64)
                    fw[0] = int(st["first"][b])
                    fw[1:] = (oq[0::2] & 0xFFFF) | ((oq[1::2] & 0xFFFF) << 16)
                    frames.append(fw)
                    expect.append(LocoAdapterInt.out_words(st["out"], b))
                    obs_float.append((obs_log[t][b], bool(st["first"][b])))
        p = build_adapter_params(os.path.join(ROOT, "assets", "lrtma", f"s2_res_rma_s{wseed}.pt"))
        F, E = np.array(frames), np.array(expect)
        assert E.shape[1] == OUT_WORDS
        d = os.path.join(ROOT, "fpga", "hls", "tv_adapter", f"s{wseed}")
        write_adapter_dir(d, p, F, E, f"adapter assets/lrtma/s2_res_rma_s{wseed}.pt, walker t2c_sp_s{wseed}; int-ReS closed "
                          f"loop, conditions weak_RL_0.6 / none / weak_FL_0.5 x fwd0.6, back0.5, yawL0.8, stop, <= {a.steps} "
                          f"steps, seeds 95500-95523; {len(F)} frames, {int(F[:, 0].sum())} episodes")
        # open-loop agreement: float D43 extractor + adapter (and its fake-quantised INT8 mode) on the same float obs
        ad = __import__("torch").load(os.path.join(ROOT, "assets", "lrtma", f"s2_res_rma_s{wseed}.pt"), map_location="cpu",
                                      weights_only=False)
        res = {}
        for mode in ("float", "int8q24"):
            net = LocoReSRMA(in_dim=32, hidden=96, latent_dim=8)
            net.load_state_dict(ad["state_dict"]); net.eval()
            if mode == "int8q24":
                net.quantize_int8_()
            ext = LocoReafferenceExtractor(1)
            st = None
            eh_f, eh_i, ft_f, ft_i = [], [], [], []
            with torch.no_grad():
                for k, (o, first) in enumerate(obs_float):
                    if first:
                        ext.reset(1); st = net.init_state(1)
                    feat, _ = ext.step(o[None].astype(np.float32))
                    _, e, _, st = net.step(torch.from_numpy(feat), st)
                    eh_f.append(e.numpy()[0]); ft_f.append(feat[0])
                    eh_i.append(E[k, :6].astype(np.int32) / 2.0 ** 16)
            eh_f, eh_i = np.array(eh_f), np.array(eh_i)
            res[mode] = dict(n=len(eh_f), e_mae=float(np.abs(eh_f - eh_i).mean()),
                             e_max=float(np.abs(eh_f - eh_i).max()),
                             e_corr=[float(np.corrcoef(eh_f[:, c], eh_i[:, c])[0, 1]) if eh_f[:, c].std() > 0 else None
                                     for c in range(6)],
                             e_mean_float=eh_f.mean(0).tolist(), e_mean_int=eh_i.mean(0).tolist())
        agree[f"s{wseed}"] = res
        print(f"s{wseed}: {len(F)} frames -> {d}; agreement {json.dumps(res['float'])[:300]}", flush=True)
    json.dump(agree, open(os.path.join(RES, "adapter_agreement.json"), "w"), indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="validate", choices=["validate", "export", "tv_walker"])
    ap.add_argument("--arms", default=",".join(ARMS))
    ap.add_argument("--conds", default=",".join(CONDS))
    ap.add_argument("--walkers", default="0,1,2")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--steps", type=int, default=400)
    a = ap.parse_args()
    if a.mode == "export":
        export(a)
        return
    if a.mode == "tv_walker":
        export_from_walker_tv(a)
        return
    tasks = [(arm, c, int(w)) for w in a.walkers.split(",") for c in a.conds.split(",") for arm in a.arms.split(",")]
    with ProcessPoolExecutor(a.workers) as ex:
        for msg in ex.map(job, tasks):
            print(msg, flush=True)


if __name__ == "__main__":
    main()
