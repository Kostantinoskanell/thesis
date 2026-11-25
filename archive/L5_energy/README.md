# L5 — energy of the spiking *locomotion* controller (H2)

_2026-07-22 · does the spiking Go2 policy actually cost less energy than the MLP?_

## Question (H2)
The whole point of a spiking controller is energy: it does sparse **accumulate** (AC)
ops only when neurons spike, vs the MLP's dense **multiply-accumulate** (MAC) every
forward pass. The nav layer's ALIF-SNN fired at ~1.4% and was dramatically cheaper. Does
the *locomotion* policy (the distilled PopSAN walker from L4) inherit that advantage?

## Method (Zhao et al. 2025 / Horowitz 2014, 45 nm)
`scripts/l5_energy_analysis.py`. Measure per-layer firing rates on 4096 **real walking
observations**, then:
- **spiking SynOps** = Σ_layer (in × out × pre-firing-rate × T) accumulate ops, +
  encoder Gaussian currents (48×in_pop MULs) + decoder (act×out_pop MACs).
- **MLP** = Σ_layer (in × out) = 40,448 MACs, once per decision.
- energy = SynOps·0.9 pJ (AC) + MUL·3.7 pJ + MAC·4.6 pJ.

Walking is re-verified for every policy by trajectory (`--force-command 0.5,0,0`,
`l4_traj_metrics.py`: sustained base height ≈0.19 m + body vx tracks 0.5 + multi-metre
**path length**) — never by reward. (Note: net displacement `bp[-1]-bp[0]` is a red
herring — the Play env wraps position on reset, so it reads ~0.49 m for *every* run,
walker or belly-flop; path length is the real travel metric.)

## Finding: the naive distilled walker is NOT efficient — it fires densely
| policy | mean hidden firing | T | val-MSE | SynOps | energy | vs MLP | walks? |
|---|---|---|---|---|---|---|---|
| **dense** (L4 DAgger walker) | 62.7% | 8 | 0.025 | 362,830 | 328.9 nJ | **0.57× (costlier)** | ✅ path 19.1 m |
| **+ firing penalty** (λ=0.05) | 44.2% | 8 | 0.029 | 294,011 | 266.9 nJ | **0.70× (costlier)** | ✅ path 19.0 m |
| **+ penalty, T=5** (λ=0.03) | 47.7% | 5 | 0.038 | 195,335 | 178.1 nJ | **1.04× cheaper** | ✅ path 18.3 m |
| **+ penalty, T=4** (λ=0.05) | 44.7% | 4 | 0.049 | 149,382 | 136.8 nJ | 1.36× cheaper | ❌ path 2.6 m (belly-flop) |
| MLP baseline | — | — | — | 40,448 MAC | 186.1 nJ | 1.0× | ✅ |

Two structural reasons the spiking policy starts out *more expensive*:
1. **Dense firing.** Behavior cloning only matches actions — nothing pressures the net to
   spike sparsely, so it fires at 62.7% (vs the nav ALIF-SNN's 1.4%). At that rate the
   AC-vs-MAC advantage evaporates.
2. **Population-coding + T overhead.** The encoder inflates obs 48→480 (in_pop=10), so
   `fc[0]` alone is 480×128, and every SynOp is paid **T times** per decision. At T=8 this
   dominates.

## What recovers H2 — and the energy↔fidelity tradeoff it exposes
- **Firing-rate penalty** (a differentiable mean-spike-activity term added to the
  distillation loss, `PopSpikingActorNet.forward_with_activity` + `--firing-penalty`)
  halves firing (62.7%→44%) at negligible gait cost (val-MSE 0.025→0.029, still walks). But
  that alone only reaches 0.70× — still costlier — because the T=8 population overhead
  dominates.
- **Reducing T is the dominant energy lever, but it trades against gait fidelity.** T=4
  makes the SNN 1.36× cheaper but **breaks walking** — the coarser rate code (val-MSE
  jumps to 0.049) sends it back into the belly-flop (base 0.167 m, vx 0.007, path 2.6 m).
- **T=5 is the minimum T that preserves the gait** → **1.04× cheaper than the MLP while
  still walking** (base 0.190 m, vx 0.476, path 18.3 m; `sparse_t5_walk.gif`). This is the
  sweet spot: **a walking spiking Go2 locomotion policy (distilled from an MLP teacher) that is also
  (marginally) more energy-efficient than its dense-MLP equivalent at 45 nm digital.**

## Honest framing
- The 1.04× margin is **thin** at 45 nm digital — locomotion does not get the nav layer's
  order-of-magnitude win. Continuous, precise motor control resists the sparse-firing
  regime (it needs denser firing and several timesteps for action fidelity), whereas coarse
  discrete navigation is naturally sparse. **This echoes the L4 finding** (R-STDP recovers
  navigation but destabilizes locomotion): the locomotion layer is a harder, more delicate
  substrate for neuromorphic methods than the navigation layer. Both milestones tell the
  same story — nav is the natural fit; loco is achievable but marginal.
- **45 nm digital SynOps is a conservative proxy.** On neuromorphic hardware (Loihi) the
  advantage is far larger — event-driven execution, much cheaper AC, and no dense
  weight-memory movement (PopSAN reports ~140× energy vs GPU on Loihi). So 1.04× is a
  digital-ASIC floor, not the neuromorphic ceiling.

## UPDATE (2026-07-23): re-measured on the UPRIGHT walker (crouch fixed, user feedback)
The distilled walker above was faithful but visibly crouched (0.19 m base height) because
its *teacher* only walked at 0.184 m — the flat-velocity reward never demanded a taller
stance. Retrained the teacher itself with a base-height reward (target 0.30 m; see
`archive/L4_gait_check/README.md`'s "UPRIGHT FIX"), verified it walks tall (0.279–0.305 m),
and re-ran the full L4→L5 pipeline (recollect → distill → DAgger → firing-penalty → T-sweep)
on top of it. Every number below is re-verified by trajectory (path length + height + vx),
not reward, exactly as before.

| policy | height | firing | T | energy | vs MLP | walks? |
|---|---|---|---|---|---|---|
| dense upright (DAgger) | 0.305 m | 63.7% | 8 | 321.8 nJ | 0.58× (costlier) | ✅ 3/3, path 19.2 m |
| + firing penalty (upright) | 0.301 m | 33.9% | 8 | 220.5 nJ | 0.84× (costlier) | ✅ 3/3, path 18.6 m |
| **+ penalty, T=5 v2 (upright)** | **0.302 m** | 49.2% | 5 | **178.5 nJ** | **1.04× cheaper** | ✅ **3/3, path 19.8 m** |

**The energy story is unchanged after fixing the crouch: T=5 is still the minimum T that
keeps the gait, and it is still ~1.04× cheaper than the MLP** — the same margin as the
crouched version, now at the correct standing height. One real wrinkle surfaced along the
way: the **first** T=5 upright retrain (λ=0.05, 40 epochs) was fragile — 2/3 held-command
episodes eventually fell (at step 763 and 959 of 1000) despite walking cleanly up to that
point, plausibly because a taller stance (higher center of mass) has less balance margin at
a coarse T=5 rate code. A gentler retrain (λ=0.015, 60 epochs, `l4_sparse_t5_upright_v2.pt`)
fixed it — **3/3 episodes × 1000 steps, 0 falls** — despite nearly identical offline val-MSE
(0.047 vs 0.050), another instance of this thesis's repeated lesson that **offline loss does
not predict closed-loop robustness; only rolling it out does.** Video:
`sparse_t5_upright_walk.gif`. Best checkpoint: `data/l4_sparse_t5_upright_v2.pt`.

(A T=6 variant, `data/l4_sparse_t6_upright.pt`, reaches a similar 1.05× cheaper at a better
offline val-MSE (0.038 vs 0.047) — plausibly a more robust operating point given the T=5
fragility above — but was NOT walk-verified in Isaac, so it's noted here as a promising
untested lead, not a claimed result.)

## UPDATE 2 (2026-07-23): re-measured after fixing the dragging rear leg
User feedback watching the video: the rear-right leg looked like it was dragging, not
stepping. Quantified with a new per-leg amplitude/jitter check
(`scripts/l4_leg_amplitude.py`) and confirmed the teacher itself had the asymmetry (RR hip
swing 0.123 vs 0.25–0.32 for the other three legs) — same root-cause pattern as the crouch.
Fixed by adding Isaac Lab's `feet_slide` reward term (penalizes foot velocity while in
contact) to the teacher; a first attempt at weight −1.0 completely froze the gait (all
joint amplitudes collapsed to ~0.01, vx→0), corrected to the standard −0.1 used in Isaac
Lab's own humanoid configs. Re-ran the full pipeline (see `archive/L4_gait_check/README.md`
"DRAGGING REAR LEG FIX" for the full story) — every energy number holds again:

| policy | height | firing | T | energy | vs MLP | walks? |
|---|---|---|---|---|---|---|
| dense v3 (teacher-fixed, DAgger) | 0.338 m | 64.5% | 8 | 344.8 nJ | 0.54× (costlier) | ✅ 3/3, path 20.5 m |
| + firing penalty (v3) | 0.33 m | 36.9% | 8 | 252.1 nJ | 0.74× (costlier) | ✅ 3/3, path — |
| **+ penalty, T=5 (v3)** | **0.338 m** | 48.3% | 5 | **181.0 nJ** | **1.03× cheaper** | ✅ **3/3, path 20.5 m** |

Same story, same margin, now on a gait with a substantially reduced rear-leg drag (RR hip
amplitude went from smallest-of-four to *largest*-of-four; RR calf moved from smallest+
jitteriest to squarely mid-pack; RR's thigh joint alone retains a partial, honest residual
asymmetry — not a perfect fix, but the whole-leg "dragging" look is resolved, confirmed both
by these numbers and by rendering + inspecting a multi-frame stride sequence, not just a
GIF thumbnail). Video: `sparse_t5_v3_walk.gif`. Best checkpoint: `data/l4_sparse_t5_v3.pt`.

## Reproduce
```
# firing-rate-regularized distillation at chosen T (nmc env, CPU):
python scripts/l4_distill_spiking.py --data data/l4_distill_data.npz,data/l4_dagger_data.npz \
   --init-weights data/l4_dagger_spiking.pt --out data/l4_sparse_t5_spiking.pt \
   --T 5 --firing-penalty 0.03 --epochs 40 --lr 5e-4
# energy:
python scripts/l5_energy_analysis.py --student data/l4_sparse_t5_spiking.pt --T 5
# walk-verify (WSL isaac env) + metrics:
wsl bash scripts/wsl_isaac_l4.sh --mode baseline --T 5 \
   --load-weights <abs>/data/l4_sparse_t5_spiking.pt --force-command 0.5,0,0 \
   --episodes 3 --dump-traj <abs>/data/l4_sparse_t5_walktest.npz
python scripts/l4_traj_metrics.py data/l4_sparse_t5_walktest.npz
python scripts/l4_render_traj_mujoco.py data/l4_sparse_t5_walktest.npz archive/L5_energy/sparse_t5_walk.gif
```

---
**Erratum (2026-11-25, found during L8, `archive/L8_temporal_shrink/README.md` §1).** Every
"path ≈ 19–20.5 m" figure in this file is **double-counted**. The saved trajectory includes the
post-reset sample, a ~10 m jump back to the spawn point, which the path-length sum counted as
walking. The true distance is ≈ 10.5 m per 20 s episode, consistent with vx ≈ 0.52 m/s. The
walking verdicts (no falls, height, velocity error) are unaffected. The numbers above are left
as originally recorded so the history stays auditable.
