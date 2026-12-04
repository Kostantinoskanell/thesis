"""L-C4: extract navigator-issued walker command streams from the L-C2 full-stack DAgger rounds R1 (training env seeds
80000-82999; original walker t2c_sp_s{k} driven by navigator net k) for open-loop replay in PPO (scripts/lc4_ppo.py).

Each 50 Hz tick's command obs[45:48] is mapped to its SNN v2 action id (0 forward, 1 left, 2 right, 3 brake); episodes
are cut at the `first` flags (padding dropped). Output npz: ids int8 (N,), starts int64 (episode start offsets), lens.
Run: .venv/bin/python scripts/lc4_streams.py data/lc4_data/navcmd_streams.npz
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CMDS = np.array([(0.6, 0.0, 0.0), (0.3, 0.0, 1.0), (0.3, 0.0, -1.0), (0.0, 0.0, 0.0)])


def extract(path):
    d = np.load(path)
    O, M, F = d["obs"], d["mask"], d["first"]
    S, E = M.shape
    lab = np.full((S, E), -1, np.int8)
    for j, c in enumerate(CMDS):
        lab[np.all(np.isclose(O[:, :, 45:48], c), -1)] = j
    eps = []
    # columns are consecutive pieces of one seed-ordered stream (lc2_collect.pack): concatenate column-major
    stream = lab.T.reshape(-1); first = F.T.reshape(-1).copy(); mask = M.T.reshape(-1) > 0
    first[np.arange(E) * S] = False                     # column starts are artificial, not episode starts
    first[0] = True
    idx = np.flatnonzero(first)
    for a, b in zip(idx, np.r_[idx[1:], len(stream)]):
        seg = stream[a:b][mask[a:b]]
        if len(seg) > 0:
            assert (seg >= 0).all()
            eps.append(seg)
    return eps


def main(out):
    eps = []
    for k in range(3):
        e = extract(os.path.join(ROOT, "data", "lc2_data", f"r1_s{k}.npz"))
        print(f"r1_s{k}: {len(e)} episodes, {sum(map(len, e))} ticks", flush=True)
        eps += e
    lens = np.array([len(e) for e in eps]); starts = np.r_[0, np.cumsum(lens)[:-1]]
    ids = np.concatenate(eps).astype(np.int8)
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    np.savez_compressed(out, ids=ids, starts=starts, lens=lens,
                        meta=json.dumps({"src": "data/lc2_data/r1_s{0,1,2}.npz", "episodes": len(eps), "ticks": int(len(ids)),
                                         "frac": np.bincount(ids, minlength=4).tolist()}))
    print(json.dumps({"episodes": len(eps), "ticks": int(len(ids)), "frac": (np.bincount(ids, minlength=4) / len(ids)).round(3).tolist()}))


if __name__ == "__main__":
    main(sys.argv[1])
