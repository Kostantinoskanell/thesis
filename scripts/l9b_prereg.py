"""L9b pre-registrations (written BEFORE the corresponding held-out evaluation; refuses to overwrite).

usage: .venv/bin/python scripts/l9b_prereg.py ppo|qat
Writes archive/L9b_walker_followups/prereg_<name>.json and .sha256 (sha256 of the JSON bytes).
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
A = os.path.join(ROOT, "archive", "L9b_walker_followups")


def sha(p):
    return hashlib.sha256(open(os.path.join(ROOT, p), "rb").read()).hexdigest()


COMMON_CODE = ["scripts/l9b_walktest.py", "src/nmc/locomotion/l9b_protocol.py", "scripts/l9_stats.py",
               "scripts/l9_walktest.py", "scripts/l9_variants.py", "src/nmc/locomotion/mujoco_walker.py",
               "src/nmc/locomotion/np_popsan.py", "src/nmc/locomotion/l9_protocol.py", "scripts/l9_energy.py"]

STATS = ("unit = training seed x held-out episode; paired by seed and episode (and device instance where "
         "applicable, treated like L9 phase 2b: each (seed, instance) is one bootstrap 'seed'); hierarchical "
         "bootstrap 10,000 reps, 95 % percentile CI (scripts/l9_stats.py, unchanged); non-metric comparisons "
         "of planar error use episodes in which both sides survived (L9 convention).")

PPO = dict(
    name="L9b follow-up 1: pre-registered L7-style PPO fine-tune of t2c_sp with a fall penalty",
    frozen_utc=None,
    arm=dict(script="scripts/l9b_ppo.py", init="data/l9_final/t2c_sp_s{k}.pt", seeds=[0, 1, 2], seed_arg="--seed k",
             out="data/l9b_ppo/t2c_sp_s{k}_ppofp.pt",
             args=dict(iters=1000, envs=256, horizon=48, epochs=4, minibatches=4, lr=3e-5, clip=0.2, gamma=0.99,
                       lam_gae=0.95, log_std0=-2.3, bc0=1.0, bc1=0.0, bc_scale=50.0, power_w=0.0,
                       fall_penalty=5.0, ckpt_every=250),
             notes=["actor = distilled t2c_sp (PopSAN T2 carry, lambda 0.3 + enc 0.3 firing penalties kept in the loss); "
                    "critic = asymmetric MLP on privileged state (L9 l9_ppo.py, unchanged)",
                    "BC to the teacher at visited states, coefficient decaying linearly 1 -> 0 over the run (L7/L9)",
                    "fall penalty: extra terminal reward -5 at a fall (the healthy-state value is ~2.2 at reward "
                    "~1.08/s x dt / (1 - 0.99)), on top of the Playground termination term",
                    "budget 1000 x 256 x 48 = 12.3 M samples (6.8x L9's exploratory 1.8 M)",
                    "hyper-parameters fixed a priori (L9's lr 3e-5 etc.); one 4-iteration smoke test only checked "
                    "that the code runs (no performance-based choice)",
                    "evaluated checkpoint = FINAL iterate (no checkpoint selection); intermediate checkpoints are "
                    "saved for diagnostics only"]),
    comparator="distilled t2c_sp_s{k} (same k), float, same episodes",
    sets=dict(primary="L9 held-out set (140 episodes, seeds 9000-9159)",
              secondary="heldout_b (fresh, 140 episodes, seeds 9200-9359; replication)"),
    criteria=dict(
        C1="CoT reduction: Delta CoT (PPO - distilled, translational commands, both survived) 95 % CI upper < 0",
        C2="falls non-inferior: Delta fall rate (PPO - distilled) 95 % CI upper <= +2.0 percentage points",
        C3="tracking not worse: Delta planar velocity error 95 % CI upper <= +0.010 m/s",
        verdict="SUCCESS iff C1 and C2 and C3 hold on the PRIMARY set (intersection-union test, no multiplicity "
                "correction needed); the secondary set is reported as replication (same three criteria, "
                "reported separately, not part of the verdict)"),
    descriptive=["yaw-rate error, jitter, height, per-foot touchdown rate, H1 'walks' criterion (L9)",
                 "int8 energy (E1-v2, scripts/l9_energy.py) from closed-loop spike rates",
                 "CoT vs the teacher (TOST +-10 % of the teacher's CoT, as L9)",
                 "comparison with L9's exploratory PPO (no fall penalty, 300 x 128) -- descriptive only",
                 "video check: GIF of PPO s0 on held-out fwd 1.0 and back 0.5 episodes, frames inspected",
                 "per-seed values for every metric"],
    statistics=STATS,
    code_sha256={p: sha(p) for p in COMMON_CODE + ["scripts/l9b_ppo.py", "scripts/l9_ppo.py"]},
    held_out_status="no PPO-fp checkpoint exists yet; no held-out episode of any L9b policy has been run",
)


GATE = dict(
    name="L9b follow-up 3: ThreshAdapt gated by a different efference signal under the weak rear-left leg",
    frozen_utc=None,
    walker="data/l9_final/t2c_sp_s{0,1,2}.pt (float), ThreshAdapt = L9 'ta' (unchanged), calibration = L9 <ckpt>_l9calib.npz",
    signals=dict(fa="fore-aft asymmetry [a_FR - a_RR, a_FL - a_RL] (6-d)",
                 ld="leg deviation: a_leg - mean over legs, left hips mirrored (12-d)"),
    gate="L9 tag mechanics unchanged (EMA 2^-6, g = |EMA|/clean RMS, lo = clean p95, hi = 2 lo, update x (1-c), "
         "reverse 2^-5 c); clean RMS / p95 from the SELECTION set, no shift (data/l9b_gate/*_gatecal.npz, "
         "computed before this file was frozen; no shifted rollout of the new gates has been run)",
    shift="weak rear-left leg, kp/kd/torque x 0.6 (L9 lb_severity.json, unchanged)",
    screening=dict(set="L9 screening set (seeds 150-152, 30 episodes x 3 walker seeds)",
                   runs="Frozen, ta, tagfa, tagld under the weak leg and with no shift",
                   rule="choose the signal s in {fa, ld} with the most falls removed relative to ta under the weak "
                        "leg (falls_ta - falls_tag_s, pooled over 3 seeds), among signals whose mean gate closure "
                        "with no shift is <= 5 %; ties -> fa. If no eligible signal removes >= 1 fall, the held-out "
                        "test is NOT run as confirmatory (reported as exploratory only)."),
    heldout=dict(set="L9 held-out set (140 episodes x 3 seeds), weak leg x 0.6 and no shift",
                 G1="Delta falls (tag_s - ta) under the weak leg: 95 % CI upper < 0 (the gate removes harm)",
                 G2="Delta falls (tag_s - Frozen) under the weak leg: 95 % CI upper <= +5 pts (non-inferior to Frozen)",
                 G3="no shift: Delta planar error (tag_s - Frozen) reported (L9: ta cost +0.074)",
                 verdict="gate WORKS iff G1 and G2; G1 alone = 'reduces harm'; descriptive: closure fractions, "
                         "payload / friction shifts (L9 severities) reported without a test"),
    statistics=STATS,
    code_sha256={p: sha(p) for p in COMMON_CODE + ["scripts/l9b_gate.py"]},
)


QAT = dict(
    name="L9b follow-up 2: device-aware fine-tuning of t2c_sp for coarse memristive programming (16 and 32 levels)",
    frozen_utc=None,
    arms=dict(
        dq16="t2c_sp_s{k} fine-tuned with L16 s2 d5 device programming in the forward pass",
        dq32="t2c_sp_s{k} fine-tuned with L32 s2 d5 device programming in the forward pass"),
    recipe=dict(script="scripts/l9b_qat_train.sh <L> <k> (scripts/l9b_qat.py, scripts/l9b_collect_dev.py)",
                seeds=[0, 1, 2], out="data/l9b_qat/t2c_sp_s{k}_dq{L}.pt",
                steps=["Q1: warm start t2c_sp_s{k}; 4 epochs BC on L9's union U + the walker's own L9 DAgger round "
                       "(own_t2c_sp_s{k}.npz), lr 2e-4 -> 2e-5 cosine, lambda 0.3 / enc 0.3 (parent's), torch seed k",
                       "device-DAgger round: 256 envs x 1000 steps, the Q1 student deployed under 'dev:L{L} s2 d5@{100+k}' "
                       "(device instance never used in evaluation), beta 0, pushes as L9, collection seed 10200000+100L+k",
                       "Q2: 4 more epochs on U + own + device round, same schedule, torch seed k+1000"],
                forward="straight-through device programming of every synaptic layer: Wr = max|W|, nearest of L levels, "
                        "+ N(0, 0.02) programming error, d2d 5 % on the conductance window, fresh draws every step",
                pilot="one selection-set pilot (s0, L16, Q1 only, data/l9b_qat/pilot_L16_s0_q1.pt): falls under L16 "
                      "36/50 -> 3/50; the recipe was frozen after this pilot, unchanged"),
    evaluation=dict(
        devices={"L16": ["dev:L16@0"], "L16 s2 d5": [f"dev:L16 s2 d5@{i}" for i in range(5)],
                 "L32": ["dev:L32@0"], "L32 s2 d5": [f"dev:L32 s2 d5@{i}" for i in range(5)]},
        note="noise-free programming is deterministic (instances identical) -> 1 instance; noisy devices 5 "
             "instances (chips) 0-4; the SAME instance seeds program both the fine-tuned and the un-fine-tuned walker",
        policies="base = t2c_sp_s{k} (L9, un-fine-tuned), dq16_s{k}, dq32_s{k}; each under every device above, "
                 "plus float (no programming) and descriptive extras (L8, L64)",
        sets=dict(primary="L9 held-out set (140 eps)", secondary="heldout_b (fresh 140 eps, replication)")),
    hypotheses=dict(
        H1="dq16 vs base under L16: Delta falls < 0",
        H2="dq16 vs base under L16 s2 d5: Delta falls < 0",
        H3="dq32 vs base under L32: Delta falls < 0",
        H4="dq32 vs base under L32 s2 d5: Delta falls < 0",
        decision="each H holds iff the 95 % CI upper bound < 0 AND the Holm-adjusted (over H1-H4) sign-flip "
                 "permutation p < 0.05 (primary set)",
        secondary_metric="task failure (fell OR planar error > 0.35 m/s, l9b_protocol.TASK_FAIL_XY) tested the same way "
                         "(reported, not part of the decision); planar error on both-survived episodes reported",
        S="'survives' (descriptive verdict per arm x device): dq_L under device vs FLOAT un-fine-tuned t2c_sp: "
          "Delta falls 95 % CI upper <= +5 pts AND Delta planar error 95 % CI upper <= +0.03 m/s (L9 fixed-point margins)"),
    statistics=STATS,
    code_sha256={p: sha(p) for p in COMMON_CODE + ["scripts/l9b_qat.py", "scripts/l9b_qat_train.sh",
                                                     "scripts/l9b_collect_dev.py", "scripts/l9_distill.py",
                                                     "src/nmc/controllers/eprop_device.py"]},
    held_out_status="no held-out episode of any device-fine-tuned walker has been run; L9's held-out device results "
                    "for the base walker (L16, L16 s2 d5) are known (they motivated this follow-up)",
)


GATE_PE = dict(
    name="L9b follow-up 3b: ThreshAdapt gated by a REAFFERENCE signal (servo tracking error) under the weak leg",
    frozen_utc=None,
    history="prereg_gate.json's screening rule failed (fa/ld gates closed on <= 0.3 % of steps under the weak leg, "
            "0 falls removed) -> fa/ld not tested on held-out. A third signal was then designed post hoc and screened "
            "on the SAME screening seeds (150-152): pe = leg deviation of (previous joint target - measured joint "
            "angle), 12-d (scripts/l9b_gate.py sig_pe; clean calibration on the selection set, *_gatecal_pe.npz). "
            "Screening: closure 10-21 % under the weak leg, <= 0.8 % clean; falls Frozen 26/90, ta 42/90, tagpe 32/90. "
            "The signal choice is therefore post hoc (not an efference copy: it needs joint encoders); the "
            "held-out test below is pre-registered and the held-out set has not been run with any gate.",
    heldout=dict(set="L9 held-out set (140 episodes x 3 seeds), weak rear-left leg x 0.6 and no shift; "
                     "secondary: heldout_b",
                 G1="Delta falls (tagpe - ta) under the weak leg: 95 % CI upper < 0",
                 G2="Delta falls (tagpe - Frozen) under the weak leg: 95 % CI upper <= +5 pts",
                 G3="no shift: Delta planar error (tagpe - Frozen) and (tagpe - ta) reported",
                 verdict="gate WORKS iff G1 and G2; G1 alone = 'reduces harm'; payload 7 kg and friction 0.35 "
                         "(L9 severities) reported descriptively"),
    statistics=STATS,
    code_sha256={p: sha(p) for p in COMMON_CODE + ["scripts/l9b_gate.py"]},
)


QAT_R2 = dict(
    name="L9b follow-up 2b: does a second device-DAgger round close dq16's remaining gap?",
    frozen_utc=None,
    motivation="dq16 (prereg_qat.json) cut falls under L16 s2 d5 from 70.4 % to 16.4 % (held-out) but did not 'survive' "
               "(+16.4 pts vs float); falls concentrate at fwd 1.0 / yaw / switching. Chosen AFTER seeing those held-out "
               "results -> the recipe choice is post hoc, the test below is pre-registered before any r2 checkpoint exists.",
    recipe="scripts/l9b_qat_r2.sh <k>: collect 256 x 1000 with dq16_s{k} under 'dev:L16 s2 d5@{200+k}' (chip never "
           "used in evaluation), seed 10301600+k; then 4 epochs on U + own + device round 1 + device round 2, lr 2e-4 -> 2e-5 "
           "cosine, torch seed k+2000 -> data/l9b_qat/t2c_sp_s{k}_dq16r2.pt",
    evaluation="same devices / chips / sets as prereg_qat.json (L16@0, L16 s2 d5@0-4, L32@0, L32 s2 d5@0-4, float, L8, L64)",
    hypotheses=dict(R1="dq16r2 vs dq16 under L16 s2 d5: Delta falls 95 % CI upper < 0",
                    R2="dq16r2 vs dq16 under L16: Delta falls 95 % CI upper < 0",
                    decision="each on the primary (L9) held-out set; Holm over R1-R2 on the sign-flip p must also be < 0.05",
                    S="'survives' as in prereg_qat.json (vs float base: falls upper <= +5 pts, planar upper <= +0.03) reported"),
    statistics=STATS,
    code_sha256={p: sha(p) for p in COMMON_CODE + ["scripts/l9b_qat.py", "scripts/l9b_qat_r2.sh", "scripts/l9b_collect_dev.py"]},
)


def main():
    which = sys.argv[1]
    spec = {"ppo": PPO}.get(which) or globals().get(which.upper())
    out = os.path.join(A, f"prereg_{which}.json")
    if os.path.exists(out):
        raise SystemExit(f"refusing to overwrite {out}")
    spec = dict(spec, frozen_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    b = json.dumps(spec, indent=1, sort_keys=True).encode()
    open(out, "wb").write(b)
    h = hashlib.sha256(b).hexdigest()
    open(out.replace(".json", ".sha256"), "w").write(f"{h}  prereg_{which}.json\n")
    print(which, h)


if __name__ == "__main__":
    main()
