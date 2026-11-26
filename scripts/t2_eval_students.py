"""T2 step 4 -- paired closed-loop evaluation of students (no teacher in the loop).

Every evaluation seed s gets ONE fault, sampled deterministically from s (p_none = 0.2,
families dropout / bias / range / drift, onset uniform in [0, 36] s), identical for all
students; env.reset(seed=s) gives identical layouts. So comparisons are paired.

Students (name -> checkpoint):
  "old MLP"         assets/mlp_frozen_go2.pt         (A*-teacher DAgger MLP, M2)
  "old SNN"         assets/snn_seeds/snn_seed0.pt    (A*-teacher ALIF SNN, M3)
  "mlp:<path>"      a T2 MLP student (t2_train_mlp.py; obs_dim 37 or 101 with motion)
  "snn:<path>"      a T2 SNN student (t2_train_snn.py; motion flag in the checkpoint).
                    Checkpoints from t2_train_snn_seq.py with "carry": True keep the
                    membrane/adaptation state across act() calls (reset per episode:
                    a fresh Student is built for every episode); all others reset the
                    state at every decision, exactly as before. Optional checkpoint keys
                    "encoding": "direct" (analog input, no spike encoder) and
                    "readout": "membrane" (leaky-integrator outputs) are honoured too.
                    Checkpoints with an "events" key (R3 S3, direct encoding only) run a
                    nmc.encoding.lidar_events encoder on every corrupted observation (state
                    carried across steps, fresh per episode) and append its channels to the
                    direct input, exactly as scripts/t2_data.py builds them offline.

Writes archive/T2_student_v2/eval_<tag>.csv (resumable): student, seed, family,
severity, onset, reached, collision, kind, fell, steps, t, rate (SNN mean hidden rate).
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
OUT = ROOT / "archive" / "T2_student_v2"
FIELDS = ["student", "seed", "family", "severity", "onset", "reached", "collision", "kind",
          "fell", "steps", "t", "rate"]


class Student:
    """act(obs_corrupted) with internal LiDAR history for the motion channels."""

    def __init__(self, spec, seed):
        import torch
        torch.set_num_threads(1)     # tiny per-step forwards: threads only add contention
        from nmc.controllers.mlp import MLPPolicy
        self.kind, self.motion, self.hist, self.snn = "mlp", False, [], None
        if spec == "old MLP":
            ck = torch.load(ROOT / "assets/mlp_frozen_go2.pt", weights_only=True)
            self.pol = MLPPolicy(ck["obs_dim"], ck["n_actions"], hidden=tuple(ck.get("hidden", (512, 512))))
            self.pol.load_state_dict(ck["state_dict"]); self.pol.eval()
            return
        if spec.startswith("mlp:"):
            ck = torch.load(ROOT / spec[4:], weights_only=False)
            self.pol = MLPPolicy(ck["obs_dim"], 4, hidden=tuple(ck.get("hidden", (512, 512))))
            self.pol.load_state_dict(ck["state_dict"]); self.pol.eval()
            self.motion = bool(ck.get("motion", False))
            return
        from nmc.controllers.snn import LIFNet, SNNNavController
        path = ROOT / ("assets/snn_seeds/snn_seed0.pt" if spec == "old SNN" else spec[4:])
        ck = torch.load(path, weights_only=False)
        net = LIFNet(in_dim=ck["in_dim"], hidden=tuple(ck["hidden"]), n_pops=ck["n_pops"],
                     pop_size=ck["pop_size"], neuron=ck.get("neuron", "lif"),
                     readout=ck.get("readout", "vote"))
        net.load_state_dict(ck["state_dict"]); net.eval()
        self.encoding = ck.get("encoding", "rate")      # "direct" = analog input current
        self.kind, self.motion = "snn", bool(ck.get("motion", False))
        self.carry = bool(ck.get("carry", False))
        self.carry_adapt = bool(ck.get("carry_adapt", True))
        self.snn = SNNNavController(net, n_steps=ck["tsteps"], plasticity_enabled=False, seed=seed,
                                    carry_state=self.carry, carry_adapt=self.carry_adapt)
        self.net, self.T, self.rng = net, ck["tsteps"], np.random.default_rng(seed)
        self.state = None            # carried membrane state (motion path), episode start
        self.events = None           # R3 S3 LiDAR event encoder (checkpoint key "events")
        if ck.get("events"):
            from nmc.encoding.lidar_events import LidarEventEncoder
            assert self.encoding == "direct" and not self.motion
            self.events = LidarEventEncoder(ck["events"])
            self.n_events = 0        # input events (+ LGMD spikes) emitted this episode

    def act(self, o):
        import torch
        from nmc.envs.faults import motion_channels
        self.hist.append(o[:32]); self.hist = self.hist[-8:]
        if self.kind == "mlp":
            x = o if not self.motion else np.concatenate([o, motion_channels(np.array(self.hist))])
            with torch.no_grad():
                return int(self.pol(torch.as_tensor(x, dtype=torch.float32)[None])[0].argmax(-1))
        if not self.motion and self.encoding == "rate":
            return self.snn.act(o)
        from nmc.encoding.spike_encoding import encode_nav_obs, encode_nav_obs_direct
        from train_snn_go2 import MAX_RATE_P
        if self.encoding == "direct":
            r = encode_nav_obs_direct(o, self.T)                  # constant analog current
        else:
            r = encode_nav_obs(o, self.T, rng=self.rng)
        if self.events is not None:
            ev = self.events.step(o)
            self.n_events += int(self.events.last_events.sum() + self.events.last_lgmd.sum())
            r = np.concatenate([r, np.repeat(ev[None], self.T, axis=0)], axis=1)
        if self.motion:
            m = motion_channels(np.array(self.hist))
            if self.encoding == "direct":
                mr = np.repeat(m[None].astype(np.float32), self.T, axis=0)
            else:
                mr = (self.rng.random((self.T, m.size)) < (m * MAX_RATE_P)[None]).astype(np.float32)
            r = np.concatenate([r, mr], axis=1)
        x = torch.as_tensor(r).unsqueeze(1)
        with torch.no_grad():
            if self.carry:
                out_sum, spikes, self.state = self.net.step(x, self.state, carry_adapt=self.carry_adapt)
            else:
                out_sum, spikes = self.net(x)
        self.snn._account(r, spikes)
        return self.net.decode(out_sum)

    def rate(self):
        if self.snn is None:
            return ""
        st = self.snn.spike_stats()
        lr = st["layer_rates"]
        return round(float(np.mean(lr[:-1])) if len(lr) > 1 else 0.0, 5)


def run(spec, seed):
    sys.path.insert(0, str(ROOT / "scripts"))
    from nmc.envs.go2_nav_env import Go2NavEnv, Go2NavConfig
    from nmc.envs.faults import sample_fault, apply_fault
    f = sample_fault(np.random.default_rng(seed))
    env = Go2NavEnv(Go2NavConfig(shift_time_s=1e9, episode_len_s=60.0))
    obs = env.reset(seed=seed)
    obs = obs[0] if isinstance(obs, tuple) else obs
    st = Student(spec, seed)
    k, info = 0, {}
    while True:
        a = st.act(apply_fault(obs, f, k))
        obs, r, term, trunc, info = env.step(a)
        k += 1
        if term or trunc:
            break
    env.close()
    return {"student": spec, "seed": seed, "family": f.family, "severity": round(f.severity, 3),
            "onset": f.onset, "reached": int(bool(info.get("reached"))),
            "collision": int(bool(info.get("collision"))), "kind": info.get("collision_kind") or "",
            "fell": int(bool(info.get("fell"))), "steps": k, "t": round(info.get("t", 0), 2),
            "rate": st.rate()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--students", required=True, help="comma-separated specs")
    ap.add_argument("--episodes", type=int, default=150)
    ap.add_argument("--seed0", type=int, default=30000)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--tag", default="main")
    args = ap.parse_args()
    path = OUT / f"eval_{args.tag}.csv"
    done = set()
    if path.exists():
        with open(path) as fh:
            done = {(r["student"], int(r["seed"])) for r in csv.DictReader(fh)}
    specs = args.students.split(",")
    tasks = [(s, args.seed0 + i) for i in range(args.episodes) for s in specs
             if (s, args.seed0 + i) not in done]
    print(f"{len(done)} done, {len(tasks)} to run", flush=True)
    new = not path.exists()
    t0 = time.time()
    with open(path, "a", newline="") as fh, ProcessPoolExecutor(args.workers) as ex:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        if new:
            w.writeheader()
        futs = [ex.submit(run, s, sd) for s, sd in tasks]
        for i, fu in enumerate(as_completed(futs)):
            row = fu.result(); w.writerow(row); fh.flush()
            if (i + 1) % 20 == 0:
                print(f"[{i + 1}/{len(tasks)}] {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
