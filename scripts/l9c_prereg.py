"""L9c pre-registrations (written BEFORE the corresponding heldout_c evaluation; refuses to overwrite).

usage: .venv/bin/python scripts/l9c_prereg.py wv|ppo
Writes archive/L9c_device_walker/prereg_l9c_<name>.json and .sha256 (sha256 of the JSON bytes).
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
A = os.path.join(ROOT, "archive", "L9c_device_walker")


def sha(p):
    return hashlib.sha256(open(os.path.join(ROOT, p), "rb").read()).hexdigest()


COMMON_CODE = ["scripts/l9c_walktest.py", "scripts/l9c_device.py", "src/nmc/locomotion/l9c_protocol.py",
               "src/nmc/locomotion/l9b_protocol.py", "scripts/l9_stats.py", "scripts/l9_walktest.py",
               "scripts/l9_variants.py", "src/nmc/locomotion/mujoco_walker.py", "src/nmc/locomotion/np_popsan.py",
               "src/nmc/locomotion/l9_protocol.py", "scripts/l9_energy.py", "scripts/l9_analysis.py",
               "src/nmc/controllers/eprop_device.py"]

STATS = ("unit = training seed x heldout_c episode; device comparisons paired by seed x chip x episode, each "
         "(seed, chip) one bootstrap 'seed' (L9 phase 2b / L9b convention); hierarchical bootstrap 10,000 reps, "
         "95 % percentile CI, 90 % CI for TOST (scripts/l9_stats.py, unchanged); p for Holm = sign-flip "
         "permutation on per-episode means (20,000 flips); planar error / CoT compared on episodes in which both "
         "sides survived (L9 convention) and therefore ALSO task failure (fell or planar err > 0.35 m/s) is "
         "reported; energy = E1-v2 int8 nJ/step from closed-loop spike rates (scripts/l9_energy.py).")

SETS = dict(verdict="heldout_c (src/nmc/locomotion/l9c_protocol.py): FRESH, 140 episodes (10 canonical commands x "
                    "seeds 17000-17009, 6 novel x 17100-17104, 10 switching 17150-17159); never run before this lock",
            smoke="pilot_c (seeds 190-192, canonical) -- code smoke tests only")

POLICIES = dict(base="data/l9_final/t2c_sp_s{k}.pt (L9 distilled walker, un-fine-tuned)",
                dq16="data/l9b_qat/t2c_sp_s{k}_dq16.pt (L9b device-aware fine-tuned at L16 s2 d5)",
                dq32="data/l9b_qat/t2c_sp_s{k}_dq32.pt (L9b device-aware fine-tuned at L32 s2 d5)",
                dq16r2="data/l9b_qat/t2c_sp_s{k}_dq16r2.pt (L9b 2nd device-DAgger round) -- DESCRIPTIVE only",
                seeds=[0, 1, 2])

WV = dict(
    name="L9c experiment 1: write-verify programming with k = 0 / 1 / 3 retries for the spiking Go2 walker",
    frozen_utc=None,
    question="L9b found that the 2 % programming error matters as much as the level count (untuned walker: L32 "
             "noise-free 6 % falls vs L32 s2 d5 51 %). Does a write-verify-retry programming loop (Alibart et al. 2012 "
             "style adaptive tuning; the 'write-verify-retry' proposed in L9b's 'Next') remove that part of the damage, "
             "for the untuned and for the device-fine-tuned walkers?",
    device_model="scripts/l9c_device.py docstring: L9/L9b/D-A DeviceArray programming (nearest of L uniform levels, "
                 "N(0, sigma_prog = c2c) residual error, d2d 5 % conductance window clip, same seeds per layer x chip) "
                 "followed by K verify-and-retry passes; verify accepts |g - g*| <= half a level step (0.5/(L-1)); "
                 "failing devices are re-programmed from scratch with a fresh N(0, sigma_prog) draw, last attempt kept; "
                 "K = 0 is bit-identical to L9's 'dev:' (selftest). Tolerance fixed a priori (not tuned).",
    devices={"L16 s2 d5": "chips 0-4, k in {0, 1, 3}", "L32 s2 d5": "chips 0-4, k in {0, 1, 3}",
             "references": "float, L16@0, L32@0 (noise-free programming: deterministic, 1 chip; retries are inert there)"},
    policies=POLICIES,
    variants=("'devwv:L{16|32} s2 d5 k{0|1|3}@{0..4}', 'dev:L16@0', 'dev:L32@0', '' (float); every policy x seed runs "
              "every variant, so k0/k1/k3 share the chip (d2d windows and pass-0 errors) and episodes"),
    hypotheses=dict(
        W1="dq16 @ L16 s2 d5: Delta falls (k3 - k0) < 0",
        W2="dq32 @ L32 s2 d5: Delta falls (k3 - k0) < 0",
        W3="base @ L32 s2 d5: Delta falls (k3 - k0) < 0",
        W4="base @ L16 s2 d5: Delta falls (k3 - k0) < 0",
        decision="each W holds iff 95 % CI upper < 0 AND Holm-adjusted (over W1-W4) permutation p < 0.05 (L9b rule)",
        E="equivalence to noise-free programming (secondary, per policy at its own grid: dq16 @ L16, dq32 @ L32, "
          "base @ L32): falls (k3 noisy - noise-free) 90 % CI inside +-5 pts (TOST). Paired by seed x episode, each "
          "noisy chip compared to the single noise-free programming of the same seed.",
        S="'survives' (secondary, L9b margins) for every policy x noisy device at k3: vs the FLOAT base walker, "
          "Delta falls 95 % CI upper <= +5 pts AND Delta planar error 95 % CI upper <= +0.03 m/s",
        reported=["k1 vs k0 and k3 vs k1 (dose-response), descriptive",
                  "task failure, planar / yaw error, CoT (translational), int8 nJ/step per cell; paired Delta (k3 - k0) "
                  "for task failure, planar error, CoT, nJ",
                  "programming overhead: fraction of devices failing verify after each pass, attempts per device",
                  "dq16r2 rows (descriptive)"]),
    statistics=STATS,
    sets=SETS,
    code_sha256={p: sha(p) for p in COMMON_CODE},
    held_out_status=("no heldout_c episode of any policy has been run. Smoke test only (pilot_c, base s0, chip 0, "
                     "L32 s2 d5): k0 11/30 falls, k3 0/30 -- seen before this lock; it fixed nothing (tolerance and "
                     "K values were set before it), but it is disclosed."),
)

PPO_ARGS = dict(iters=1000, envs=256, horizon=48, epochs=4, minibatches=4, lr=3e-5, clip=0.2, gamma=0.99,
                lam_gae=0.95, log_std0=-2.3, bc0=1.0, bc1=0.0, bc_scale=50.0, power_w=0.0, fall_penalty=5.0,
                ckpt_every=250, pg_mask_diverged=1e-3)

PPO = dict(
    name="L9c experiment 2: PPO with device programming in the loop (dPPO), starting from dq16",
    frozen_utc=None,
    arms=dict(
        dPPO16=dict(script="scripts/l9c_ppo.py", init="data/l9b_qat/t2c_sp_s{k}_dq16.pt", seed_arg="--seed k",
                    out="data/l9c_ppo/t2c_sp_s{k}_dppo16.pt",
                    args=dict(PPO_ARGS, dev_levels=16, dev_c2c=0.02, dev_d2d=0.05),
                    note="a fresh simulated chip (L16, 2 % programming error, 5 % d2d) per PPO iteration "
                         "(rng [31337, seed, it]; never an evaluation chip); rollout through the programmed weights; "
                         "update with the chip's error pattern held fixed (straight-through)"),
        cPPO16=dict(script="scripts/l9c_ppo.py", init="data/l9b_qat/t2c_sp_s{k}_dq16.pt", seed_arg="--seed k",
                    out="data/l9c_ppo/t2c_sp_s{k}_cppo16.pt", args=dict(PPO_ARGS, dev_levels=0),
                    note="control: identical PPO without device programming (isolates 'device in the loop' from "
                         "'more training')"),
        seeds=[0, 1, 2],
        recipe_origin="L9b PPO-fp recipe (prereg_ppo.json, sha 572260ee...) unchanged + device option + the "
                      "pg-mask fix; hyper-parameters fixed a priori, no tuning; evaluated checkpoint = FINAL iterate",
        fix="--pg-mask-diverged 1e-3: (step, env) samples from the first step at which the torch replay of the "
            "spiking actor differs from the NumPy rollout (rare float-rounding spike flips, ~1 env in 256 every few "
            "iterations) are dropped from the policy-gradient term (they produced PPO ratios up to 1e10 in L9b's "
            "PPO-fp logs). Debug-log docs/debug-log/2026-12-03_l9-ppo-replay-divergence.md. Smoke-tested 4 iterations "
            "(code runs; default off is bit-identical to the old script)."),
    comparator="dq16_s{k} (same k), the PPO starting point",
    evaluation=dict(
        set="heldout_c (verdict); devices float, L16@0, 'dev:L16 s2 d5@0-4', 'dev:L32 s2 d5@0-4', and write-verify "
            "'devwv:L16 s2 d5 k3@0-4' (descriptive); policies dq16, dPPO16, cPPO16 (3 seeds each); same chips for all"),
    hypotheses=dict(
        P1="dPPO16 vs dq16 under L16 s2 d5 (5 chips): Delta falls 95 % CI upper < 0",
        P2="dPPO16 vs cPPO16 under L16 s2 d5: Delta falls 95 % CI upper < 0",
        decision="each holds iff 95 % CI upper < 0 AND Holm-adjusted (over P1-P2) permutation p < 0.05",
        P3="secondary (reported with its own verdict, not in the Holm family): dPPO16 vs dq16 under L16 s2 d5: "
           "Delta task failure 95 % CI upper < 0",
        reported=["planar / yaw error, CoT (translational), int8 nJ/step per arm x device; paired deltas",
                  "float and noise-free L16, L32 s2 d5 (transfer), write-verify k3 (combination), 'survives' vs float base",
                  "training curves, falls during training, replay-divergence diagnostics, 250/500/750 checkpoints "
                  "not evaluated on heldout_c (no checkpoint selection)",
                  "video: dPPO16 s0 on a noisy chip, frames inspected"]),
    statistics=STATS,
    sets=SETS,
    code_sha256={p: sha(p) for p in COMMON_CODE + ["scripts/l9c_ppo.py", "scripts/l9b_ppo.py", "scripts/l9_ppo.py",
                                                     "scripts/l9b_qat.py"]},
    held_out_status=("no dPPO16 / cPPO16 checkpoint exists; no heldout_c episode of any policy has been run. Two "
                     "3-iteration pilots (data/l9c_pilot/, seed 99, dq16 s0) and two 4-iteration diagnostics (scratch) "
                     "only checked code paths and found the replay-divergence issue."),
)


def main():
    which = sys.argv[1]
    spec = {"wv": WV, "ppo": PPO}[which]
    out = os.path.join(A, f"prereg_l9c_{which}.json")
    if os.path.exists(out):
        raise SystemExit(f"refusing to overwrite {out}")
    spec = dict(spec, frozen_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    b = json.dumps(spec, indent=1, sort_keys=True).encode()
    open(out, "wb").write(b)
    h = hashlib.sha256(b).hexdigest()
    open(out.replace(".json", ".sha256"), "w").write(f"{h}  prereg_l9c_{which}.json\n")
    print(which, h)


if __name__ == "__main__":
    main()
