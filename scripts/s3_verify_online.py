"""R3 S3: offline == online check for the LiDAR event encoders.

1. Recorded rounds: for episodes of data/t2/round<r>.npz (teacher- and student-driven), the
   offline input built by scripts/t2_data.episode_inputs(obs_clean, recorded fault,
   events=spec) is compared with what the evaluator's Student (scripts/t2_eval_students.py,
   checkpoint with an "events" key) feeds its network when it is stepped through the same
   corrupted observations one decision at a time (fresh Student per episode).
2. Closed loop: a few live episodes (held-out seeds 200100+) are driven by the Student; the
   clean observations and the network inputs are recorded, then the episode is rebuilt
   offline from the clean observations + fault and compared.

The event columns must be bitwise identical; the 41 direct columns are compared too (the
trainer computes them in torch float32, the Student in numpy float64 -> float32, as for
every S1 student; the max abs difference is reported).

Usage: python scripts/s3_verify_online.py --ckpt assets/t2/s3/seq_T5_reset_dm_ego.pt
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import t2_data  # noqa: E402
from t2_eval_students import Student  # noqa: E402
from t2_train_snn_seq import direct_features  # noqa: E402
from nmc.envs.faults import apply_fault, sample_fault  # noqa: E402


class Tap:
    """records the (T, 1, F) input of every forward call of the Student's network."""

    def __init__(self, st):
        self.xs = []
        f = st.net.forward

        def fwd(x, *a, **k):
            self.xs.append(x[:, 0].numpy().copy())
            return f(x, *a, **k)
        st.net.forward = fwd


def compare(offline, online, n_ev):
    on = np.stack(online)                                          # (n, T, F)
    assert np.all(on == on[:, :1]), "input not constant across ticks"
    on = on[:, 0]
    ev_eq = np.array_equal(offline[:, 37:], on[:, 41:])
    dfeat = direct_features(torch.from_numpy(offline), True).numpy()
    d_dir = float(np.abs(dfeat[:, :41] - on[:, :41]).max())
    d_full = float(np.abs(dfeat - on).max())
    return ev_eq, d_dir, d_full, int(n_ev)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--rounds", default="0,3,9,101")
    ap.add_argument("--per-round", type=int, default=3)
    ap.add_argument("--live", type=int, default=3)
    args = ap.parse_args()
    spec = "snn:" + args.ckpt
    ck = torch.load(ROOT / args.ckpt, weights_only=False)
    ev_spec = ck["events"]
    print(f"checkpoint {args.ckpt}  events {ev_spec}")
    ok = True
    for r in map(int, args.rounds.split(",")):
        d = np.load(ROOT / "data" / "t2" / f"round{r}.npz", allow_pickle=True)
        for k in range(args.per_round):
            m = d["ep"] == k
            obs = d["obs"][m]
            f = t2_data.fault_from_row(d["fault"][k])
            off = t2_data.episode_inputs(obs, f, False, ev_spec)
            st = Student(spec, 0); tap = Tap(st)
            for i, o in enumerate(obs):
                st.act(apply_fault(o, f, i))
            ev_eq, d_dir, d_full, nev = compare(off, tap.xs, st.n_events)
            ok &= ev_eq
            print(f"round {r:3d} ep {k}: {len(obs):4d} decisions, fault {f.family:12s} events "
                  f"{nev:5d}  event cols identical {ev_eq}  max|direct diff| {d_dir:.2e}")
    from nmc.envs.go2_nav_env import Go2NavEnv, Go2NavConfig
    for s in range(200100, 200100 + args.live):
        f = sample_fault(np.random.default_rng(s))
        env = Go2NavEnv(Go2NavConfig(shift_time_s=1e9, episode_len_s=60.0))
        obs = env.reset(seed=s)
        obs = obs[0] if isinstance(obs, tuple) else obs
        st = Student(spec, s); tap = Tap(st)
        clean, i = [], 0
        while True:
            clean.append(np.asarray(obs, np.float32).copy())
            a = st.act(apply_fault(obs, f, i))
            obs, _, term, trunc, info = env.step(a)
            i += 1
            if term or trunc:
                break
        env.close()
        off = t2_data.episode_inputs(np.stack(clean), f, False, ev_spec)
        ev_eq, d_dir, d_full, nev = compare(off, tap.xs, st.n_events)
        ok &= ev_eq
        print(f"live seed {s}: {i:4d} decisions, fault {f.family:12s} events {nev:5d}  "
              f"event cols identical {ev_eq}  max|direct diff| {d_dir:.2e}  "
              f"reached {bool(info.get('reached'))}")
    print("ALL EVENT COLUMNS IDENTICAL" if ok else "MISMATCH")


if __name__ == "__main__":
    main()
