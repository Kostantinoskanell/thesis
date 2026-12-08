"""X2 EXPLORATORY design probe (seeds 74900-74903, disjoint from screening 74000-74099 and eval 75000-75099):
time-averaged reafference features under Frozen-TM, to set the Heuristic-A grid RANGES only (no choice is made here)."""
import json, sys, os
os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from x2_pathwayA import PathAWalker, LOCO_CONDS, ROOT
from lrtma_collect import PerEnvBodyShiftBatch
from lrtma_eval import apply_cond_to_batch, build_loco_episodes
from nmc.locomotion.mujoco_walker import FALL_HEIGHT, FALL_UPZ

def job(a):
    cond, ws = a
    eps = build_loco_episodes(74900, 4); B = len(eps)
    env = PerEnvBodyShiftBatch(B); pol = PathAWalker({"mode": "zero"}, ws)
    for i, ep in enumerate(eps):
        env.reset_env(i, np.random.default_rng(ep.seed), randomize=True); env.cmd[i] = ep.cmd
    pol.reset(B); alive = np.ones(B, bool)
    acc = np.zeros((B, 10)); cnt = np.zeros(B); fell = np.zeros(B, int)
    for t in range(1000):
        apply_cond_to_batch(env, cond, t)
        obs = env.obs(); o32 = obs.astype(np.float32)
        act = pol.act(obs)
        # pol.ext was stepped inside act(); recompute features from its state: use a private extractor copy
        reaff = pol._last_reaff
        if t >= 100:
            f = np.concatenate([reaff[:, 24:28] / 1.5, reaff[:, 20:24], reaff[:, 29:31]], 1)
            acc[alive] += f[alive]; cnt[alive] += 1
        env.step(act, active=alive)
        h, upz, _, _, _ = env.base_quantities()
        fl = alive & ((upz < FALL_UPZ) | (h < FALL_HEIGHT)); fell[fl] = 1; alive &= ~fl
        if not alive.any(): break
    m = acc / np.maximum(cnt, 1)[:, None]
    return [dict(cond=cond, ws=ws, tag=ep.tag, seed=ep.seed, fell=int(fell[i]), n=int(cnt[i]), f=m[i].round(4).tolist()) for i, ep in enumerate(eps)]

# capture reaff: monkeypatch estimate to stash the extractor output (probe only)
_orig = PathAWalker.estimate
def _est(self, o32, B):
    reaff, _ = self.ext.step(o32); self._last_reaff = reaff
    return np.zeros((B, 6), np.float32)
PathAWalker.estimate = _est

if __name__ == "__main__":
    tasks = [(c, w) for c in LOCO_CONDS for w in (0, 1, 2)]
    rows = []
    with ProcessPoolExecutor(4) as ex:
        for r in ex.map(job, tasks): rows += r
    out = sys.argv[1]
    with open(out, "w") as f:
        for r in rows: f.write(json.dumps(r) + "\n")
    names = ["urel_FR", "urel_FL", "urel_RR", "urel_RL", "ur_FR", "ur_FL", "ur_RR", "ur_RL", "slip_v", "slip_w"]
    print("cond fell% | mean features over episodes with >=100 alive steps (t>=100)")
    for c in LOCO_CONDS:
        sub = [r for r in rows if r["cond"] == c and r["n"] > 50]
        F = np.array([r["f"] for r in sub])
        print(f"{c:18s} fell {100*np.mean([r['fell'] for r in rows if r['cond']==c]):5.1f} n={len(sub)} " +
              " ".join(f"{n}={v:+.2f}" for n, v in zip(names, F.mean(0))))
    # per-cond 90th pct of max leg urel and slip_v (false-positive scale)
    for c in LOCO_CONDS:
        sub = [r for r in rows if r["cond"] == c and r["n"] > 50]
        F = np.array([r["f"] for r in sub])
        print(f"{c:18s} max-urel p10/p50/p90 {np.percentile(F[:, :4].max(1), [10, 50, 90]).round(2)} slip_v p10/50/90 {np.percentile(F[:, 8], [10, 50, 90]).round(2)}")
