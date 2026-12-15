# 2026-12-14 — T1: spiking DAgger students fall behind their MLP controls (update-starved)

## Symptom (DAgger recipe v1, seed 0, iteration 200 of 600, β 0.22)
| arm | MSE | student-control falls / episode endings | terrain level |
|---|---|---|---|
| p_snn | 0.89 | 31/33 | 4.10 |
| p_mlp | 0.16 | 0/7 | 4.99 |
| b_snn | 0.58 | 32/32 | 3.98 |
| b_mlp | 0.035 | 0/12 | 6.09 |

* The SNN curves plateaued around iterations 90–130, then rose as β handed control over.
* At iteration 60 (β still 1, pure teacher data) p_snn was at 0.96 vs p_mlp 0.11 and b_snn 0.63 vs b_mlp 0.05,
  so the SNNs were under-fitting before DAgger mixing started.

## Diagnosis
I loaded the iteration-200 checkpoint on CPU and ran it on the Isaac dump obs. It is not saturation of the
input scan: only 0.02 % of normalised inputs hit the ±6 clamp, and the encoder rate was 12 %.

**The hidden weights had barely moved.** Weight std vs init (`weight_gain` 3 × U(±1/√fan_in)):
* fc0: 0.040 vs 0.036
* fc1: 0.106 vs 0.108
* fc2: 0.149 vs 0.153
* fc3: 0.153 vs 0.153

Gradients were also sparse: only 12–25 % of hidden membrane voltages lay inside the ±0.5 surrogate window,
and hidden firing sat at 33–46 %. λ = 0.3 was not lowering it at all; λ is not the main cause, the
optimiser hardly moved.

**Update budget.** v1 gave 6 Adam steps of 1024 windows per iteration: 1.2k updates by iteration 200 and
3.6k by 600. L9's working `t2c_sp` recipe (`scripts/l9_distill.py`) used:
* batch 32 windows;
* about 100k updates (15 + 15 + 10 epochs over ≈ 2.6M states);
* stage A at λ 0.015, then λ 0.3;
* no gradient clipping.

MLPs converge on the v1 budget; surrogate-gradient SNNs need far more updates. β then decayed while the
SNN was still far from the teacher, so student control fell and the DAgger states got harder (MSE rose
again).

**Speed.** An eager SNN training step costs ≈ 240 ms at any batch size (64–1024), because it is
kernel-launch bound (32 time steps × T 2 × 4 layers). The MLP costs 24 ms. Captured as a CUDA graph
(L9 did the same), the SNN step costs 26 ms at batch 128.

## Fix: recipe v2 = attempt A of the stop rule (PLAN §7)
Applied to all 5 arms and every seed (equal budget):
* 64 graphed Adam steps of 128 windows per iteration: 38k updates per arm over 600 iterations, about 11× v1
  and about L9's number of windows;
* β 1 until 15 %, then to 0 at 45 %;
* λ 0.015 until 15 %, then to 0.3 by 45 % (L9 stage A → B);
* no gradient clipping.

Bug found in the v2 smoke: zeroing grads with `set_to_none=False` before CUDA-graph capture makes the
captured backward pass *accumulate* gradients across replays (MLP MSE rose 1.6 → 2.4). Use
`set_to_none=True`, as L9 and the PyTorch recipe do.

The v1 seed-0 run was stopped at iteration ≈ 230 and set aside in `assets/t1_terrain/students_v1_oldrecipe_s0/`.

## Lessons
* Compare *update counts*, not iterations or samples, when porting a recipe between an MLP and an SNN.
* Check a stalled network's weight statistics against their initial values first; that is cheaper than
  guessing hyper-parameters.
* Kernel-launch-bound SNN training needs CUDA graphs (or a fused kernel); the batch size is then almost free.

## Update ~12:05: attempt A (recipe v2) judged, and it fails
* The v2 weights *did* move, but BC MSE on pure teacher data plateaued from iteration ≈ 60 at 0.33 (p_snn)
  and 0.21 (b_snn), against 0.03 and 0.012 for the MLPs.
* Under student control (β → 0) the MSE rose to ≈ 0.55. Student-control falls were 65–68 % of episode
  endings over iterations 276–325.
* Quick screen (16 eps): p_snn 1.00 / 0.88 / 1.00 / 0.75 and b_snn 1.00 / 1.00 / 1.00 / 0.31 on flat /
  rough_04 / slope_up_20 / stairs_up_10.
* Video: p_snn walks slowly (65 % of commanded) and stalls, then falls, on 10 cm stairs. b_snn falls at the
  first stair.
* New hypothesis: **representation-limited**, not update-limited:
  - dense hidden firing (≈ 0.45);
  - near one-hot input quantisation from the T = 2 deterministic IF encoder;
  - first-layer fan-in of 2350 vs 480 in L9.
* A one-variable-at-a-time BC pilot picks attempt B (PLAN §7.3).

## Update ~13:30: attempt B (hidden 256-256-256) also fails, so the SNN students are scrapped (binding stop rule)
* A BC-only pilot picked width as the best single change. BC MSE fell 0.325 → 0.150, the MLP is at 0.011.
* Under student control the wide SNNs ended where attempt A did:
  - MSE 0.535 / 0.532;
  - student-control falls 62 / 64 %;
  - quick-screen stairs_up_10 success 0.69 (p) / 0.38 (b).
* Video: a real trot on flat at ~77 % of commanded speed. On 10 cm stairs it climbs crouched with
  knocks, or pitches over (p); b falls at the first step.

**Most likely cause:**
* a precision floor of the T = 2 rate code (L9 had an SNN/MLP MSE gap of 13× already on flat ground: 0.013 vs 0.001);
* combined with compounding error under DAgger.
Terrain actions need finer corrections (foot clearance at step edges). Under student control the visited
states drift to stumbles the teacher rarely shows, and the SNN fits those worse still. Firing stays
dense (≈ 0.45–0.49 hidden): the 0.3 penalty cannot pull rates down when the MSE term is ≈ 0.5 (in L9 it was ≈ 0.01).

**Not tried** (outside the 2-attempt budget; candidates for a later track):
* longer T with a stochastic or graded encoder;
* a non-spiking (analog) input layer for the 187-ray scan;
* PPO fine-tuning of the SNN after DAgger (closed-loop RL corrects compounding error);
* a scan front-end that compresses 187 → ~32 features before the population code;
* learnable thresholds / adaptive LIF.

## Update 15:01: T1-S. The precision floor was architectural, and the carried state was its largest part
A one-change-at-a-time BC pilot (PLAN §8.2; seed 99; 80 iterations at β = 1) gave these MSEs:

| variant | BC MSE |
|---|---|
| PopSAN anchor | 0.279 |
| direct-current input + membrane readout (DIET-SNN / ILC-SAN style) | 0.141 |
| + spiking scan encoder | 0.132 |
| + ALIF / BN / count readout | 0.087–0.092 |
| + T = 4 | 0.066 |
| **no carried state** | **0.031** |

The MLP is at 0.011. With carry, the BPTT windows (32 steps, burn-in 8) must keep the membrane state consistent
across control steps. At T = 2 the per-step state is dominated by the history, and the fit stalls. L9 on flat
ground could afford this; terrain cannot.

Lesson: test the "carried state" default explicitly. It is not free, even though it was right for L9.
