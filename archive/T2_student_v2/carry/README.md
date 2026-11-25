# T2 carry — membrane-state carry, sequence training, and the readout/encoding fix for the spiking student

**Date:** 2026-11-25 · **Part of:** T2 (student v2), R3 plan S1/S2 · **Status:** done (single
training seed per cell; one extra seed for the two headline cells). Closed-loop rows are in
`../eval_r3.csv`. Every key cell has 150 paired seeds. The rate-coded carry cells that failed
clearly were stopped at 75 (n per row in `results.md`).

![closed-loop success vs T](success_vs_T.gif)

## TL;DR

1. **The specified carry fails on the navigator.** Here "carry" means the ALIF membrane *and*
   the threshold adaptation are kept from one decision's last tick to the next decision's first
   tick. It loses 37–51 pts of closed-loop success at T = 20/10/5 against the reset students.
   * Mechanism (measured offline, `diag_readout.md`): the carried adaptation keeps the
     thresholds high, so the spiking population-vote output goes **silent in 62–84% of
     decisions**.
   * A silent output decodes to action 0 (forward), so the robot drives into walls: 63–92% of
     episodes end in a static collision.
   * The L8 walker had no adaptation and no vote readout, which is why carry worked there.
2. **Carrying the membrane only (adaptation restarts each decision) does not rescue it either.**
   * Offline it is the best rate-coded variant: +2–3 pts val accuracy, the output stays awake.
   * Closed loop it is 52% at T = 10 (n = 150). That equals the old T = 20 student (−2 pts) and
     beats the T = 10 reset student (34%), but it collapses at T = 20 (17%) and T = 5 (20%).
   * With the direct + membrane fix below, carry costs **19–43 pts** against reset at every T:
     74 → 53% (T = 20), 73 → 49% (T = 10), 65 → 46% (T = 5), 79 → 35% (T = 1).
   * Our reading is a copycat / causal-confusion effect. The carried state contains the last
     decision, and on teacher trajectories "repeat the last action" is a strong predictor. It
     scores well offline but compounds the student's own errors closed loop (static collisions
     at T = 20 rise from 6 to 28 of 150).
   * Carry would need on-policy (DAgger) data collected *with the carry student driving*. That is
     not done here.
3. **Under-training is not the gap.**
   * The longer T = 20 reset run with the old trainer's sampling and gradient (30 epochs,
     warm-up + cosine) peaks at epoch 4 (val 0.628). Its training loss then *rises* from 0.27
     to 0.325, and closed loop it reaches only 34% (−20 pts).
   * The sequence-trainer reset baseline (T = 20) matches the old student offline (0.632 vs
     0.629) and closed loop (48%, −6 pts, CI includes 0).
   * The rate-coded population-vote student sits barely above the uniform-output loss (0.29 vs
     0.33). Its output casts ~1–5 votes per decision, with **tied maxima in 36–59% of
     decisions**.
4. **The lead's readout/encoding fix closes most of the gap.** The fix is direct analog input
   instead of the Bernoulli/TTFS encoder (DIET-SNN), plus 4 leaky-integrator output neurons
   whose time-averaged membrane is the logit.
   * Offline val goes 0.63 → **0.71** at every T from 20 down to **1**.
   * Closed loop at T = 20: **74% and 76% (two training seeds) vs 54%, i.e. +20 / +22 pts**
     [CI +10 … +32]. That is within 5–7 pts of the MLP's 81%.
   * The hidden spike rate falls 3× (0.028 → 0.009).
   * Shrinking T no longer costs much: T = 10 → 73%, T = 5 → 65%, T = 2 → 73%,
     **T = 1 → 79% / 68% (two seeds)**. The best T = 1 seed is −2.7 pts vs the MLP
     [−8.7, +3.3], so the gap is statistically closed for that seed.
   * Seed spread at T = 1 is ~11 pts, so treat T = 1 as "70–79%".
   * Caveat: at T = 1 with reset, the network is a one-tick binary-activation feed-forward net.
     The temporal dynamics contribute nothing; it is a spiking-hardware-friendly quantised MLP.
5. TET (per-tick KL, weight 1) did not help: 66.7% vs 74.0% at n = 150, offline identical.

## 1. What was added (code)

| file | change |
|---|---|
| `src/nmc/controllers/snn.py` | `LIFNet.zero_state()`, `LIFNet.step(x_seq, state, carry_adapt=True)`. Runs one decision from a given state and returns the state after the last tick. `state=None` is exactly `forward()`. `carry_adapt=False` is the membrane-only ablation. Optional `readout="membrane"`: n_pops non-spiking leaky integrators (β = 0.95), out_sum = Σ_t membrane, logits = out_sum / T, decode = argmax. `SNNNavController(carry_state=…, carry_adapt=…)` + `reset_state()`. Default paths are unchanged (verified below). |
| `src/nmc/encoding/spike_encoding.py` | `encode_nav_obs_direct()`: the 41 normalised features (nearness ×32, goal/heading/ω ON/OFF, v/V_max), i.e. exactly the probabilities that drive the rate channels, repeated as a constant current at every tick. |
| `src/nmc/controllers/alif_fused.py` (new) | Triton kernel for the ALIF time loop and its exact BPTT adjoint, plus `fused_lifnet_ticks()`. The network is feed-forward, so each layer's input for all ticks is one matmul; only the elementwise membrane recursion is sequential. The per-tick PyTorch loop took ~9 s per optimiser step on the CPU-saturated host; the kernel takes ~0.06 s. Optional gradient-only switches: `detach_reset`, `gperiod` (cut BPTT at decision boundaries), `aperiod` (adaptation-only reset). The membrane readout is computed as one matmul with a decay matrix. |
| `scripts/t2_train_snn_seq.py` | Sequence trainer. Same data (`t2_data.build`, rounds 0–9, faults on), same validation-episode split, same loss (soft KL + 0.1 CE) as `t2_train_snn.py`. Truncated BPTT over windows of K = 16 consecutive decisions plus a burn-in of ⌈100 ticks / T⌉ decisions without loss. Random window phase per epoch; state at rest at the window start or the true episode start. Flags: `--tsteps --carry/--no-carry --no-carry-adapt --motion --K --burnin --encoding {rate,direct} --readout {vote,membrane} --tet --detach-reset --grad-cut --clip --select {best,last}`. GPU spike encoder, verified exact against `_encode_batch` given the same uniforms. Validation reports `val_reset` (every decision from rest) and `val_carry` (whole episodes with the state carried) every epoch. |
| `scripts/t2_eval_students.py` | `Student` honours the checkpoint keys `carry`, `carry_adapt`, `encoding`, `readout`. The state is carried across `act()` calls and reset per episode (a new Student per episode). Old specs are unchanged. |
| `scripts/t2_carry_report.py`, `scripts/t2_carry_diag.py` | Tables and figures, and offline readout diagnostics. |
| `scripts/wsl_t2_carry.sh`, `scripts/wsl_t2_dm.sh` | Training drivers (WSL GPU). |

## 2. Verification

* **Old path bit-identical** (`bitcheck_forward.txt`). Before editing `snn.py`, 16 arrays were
  saved: output sums, spikes and membranes from `forward()` and `forward(return_mem=True)`, for
  the T2 ALIF checkpoint and a random LIF net, at T = 5 and 20, on 64 real observations. After
  every later edit (step API, carry_adapt, membrane readout) all 16 are `np.array_equal` to
  the saved arrays. Also equal to `forward()`: `step(x, None)`, `step(x, zero_state())`, and two
  half-windows chained through `step` (which confirms the carry semantics).
* **Old closed-loop path unchanged.** Seeds 30105 and 30004 of `snn:assets/t2/snn_nomotion_seed0.pt`
  were re-run with the modified evaluator. Steps, outcome, collision kind and rate all match the
  existing `eval_r3.csv` rows exactly.
* **Fused kernel** (`pilots/fused_kernel_check_*.txt`). Forward spikes are identical to
  `LIFNet.step` chaining, in carry and reset mode. Weight-gradient relative error is ≤ 3e-5 in
  fp64. The fp32 run had one spike flip, caused by different cuBLAS rounding, in a 120-tick carry
  sequence; fp64 removes it. Membrane-only carry and the membrane readout: outputs within 2e-5,
  gradients within 2e-5. Chunked carried validation equals the continuous run.
* **Evaluator carry/direct/membrane paths**: the `Student.act` action sequence equals manual
  `LIFNet.step` chaining (60 decisions). The direct encoder (numpy) matches the trainer's torch
  version to 6e-8.

## 3. Training

Data: 436k decisions, 1215 train / 135 val episodes (same split as `snn_nomotion_seed0`).
Majority-class val accuracy = 0.577, so **offline accuracy is a weak metric**: 0.58–0.63 is
close to "always forward".

**Attempt 1 (Adam 2e-3, full surrogate BPTT, last epoch; `attempt1_lr2e-3/`).**
* Carry runs diverged: training loss *rose* every epoch.
* The membrane-only carry peaked at epoch 1 (val 0.651) and ended at loss 0.60.
* Pilots (`pilots/`, 1–2 epochs each) ruled out the obvious causes:
  * lr 5e-4 / 2e-4 and grad-clip 1 still diverged;
  * a warm start from snn_nomotion_seed0 stayed at the collapse level;
  * an output-rate floor regulariser made it worse (loss 0.6);
  * cutting BPTT at decision boundaries was still slowly rising.
* What worked was **not propagating the surrogate gradient through the reset/adaptation spike
  terms** (`--detach-reset`, as in Zenke & Vogels 2021) at lr 5e-4.

**Final recipe** (`wsl_t2_carry.sh`, `wsl_t2_dm.sh`): 12 epochs, Adam 5e-4 cosine, clip 1,
`--detach-reset`, batch 32 windows (512 loss decisions), K = 16, and the **best-val epoch kept**
(in the run's own mode). The same recipe is used for reset and carry. Each run takes ~8–10 min
on the RTX 4060 with 4 jobs in parallel. The "long" baseline instead uses the old trainer's
sampling and gradient: K = 1 shuffled decisions, batch 256, no detach, 30 epochs, lr 1e-3 with
warm-up + cosine.

![training curves](fig_training_curves.png)

Offline summary (from `results.md`):

| run | val (run mode) | note |
|---|---|---|
| snn_nomotion_seed0 (old trainer, rate/vote, T=20) | 0.629 | final loss 0.288 (uniform output = 0.33) |
| seq reset rate/vote T = 20 / 10 / 5 | 0.632 / 0.621 / 0.612 | reproduces the old student |
| seq reset rate/vote T = 20, long (30 ep, old sampling) | 0.628 (epoch 4) | loss rises 0.27 → 0.325: more training makes it worse |
| carry (membrane + adaptation) T = 20 / 10 / 5 | 0.605 / 0.596 / 0.579 | T = 5 ≈ majority class |
| carry membrane only T = 20 / 10 / 5 | 0.650 / 0.657 / 0.614 | best rate-coded offline |
| **direct + membrane, reset, T = 20 / 10 / 5 / 2 / 1** | **0.709 / 0.709 / 0.707 / 0.700 / 0.709** | seed 1 at T = 20: 0.709; loss 0.18–0.20 |
| direct + membrane, carry, T = 20 / 10 / 5 / 1 | 0.701 / 0.697 / 0.695 / 0.681 | |
| direct + membrane + TET, T = 20 | 0.708 | |

## 4. Why the rate-coded vote readout starves, and how carry makes it worse (`diag_readout.md`)

Whole validation episodes, each net in its own mode:

| net | votes / decision | all-zero votes | tied max | hidden rate L1 / L2 |
|---|---|---|---|---|
| snn_nomotion_seed0 (T = 20 reset) | 4.72 | 4.5% | 49.5% | 0.048 / 0.005 |
| seq T = 20 reset | 1.13 | 14.5% | 36.0% | 0.099 / 0.028 |
| seq T = 10 reset | 0.63 | 50.9% | 59.2% | 0.071 / 0.019 |
| carry T = 20 / 10 / 5 | 0.63 / 0.43 / 0.19 | **61.9 / 70.8 / 83.5%** | 64–84% | 0.11–0.18 / 0.008–0.016 |
| carry membrane only T = 20 | 5.75 | 1.0% | 39.0% | 0.014 / 0.009 |
| direct + membrane T = 20 / 5 / 1 (reset) | — (analog logits) | — | 0.0 / 0.3 / 0.6% | 0.012 / 0.007 · 0.067 / 0.035 · 0.112 / 0.093 |

* With ALIF and a spike-count vote, one output spike raises that neuron's threshold by 1.5 for
  ~50 ticks.
* Carrying the adaptation therefore keeps exactly the populations that just voted suppressed at
  the start of the next decision. It anti-correlates consecutive votes, while the teacher's
  actions persist, and pushes the output into silence.
* Ties and silence decode to action 0 (forward).

## 5. Closed loop (paired protocol, 2 workers, faults on)

The full table with paired bootstrap CIs, collision and fall rates, and success by fault family
is in `results.md`; the rows are in `../eval_r3.csv`. Key rows:

| controller (no motion input unless noted) | T | n | success | Δ vs snn_nomotion_seed0 (paired, 95% CI) | Δ vs MLP r9 | hidden rate |
|---|---|---|---|---|---|---|
| MLP r9 + motion | — | 150 | **81.3%** | +27.3 [+18.7, +36.0] | — | — |
| snn_nomotion_seed0 (old trainer, rate/vote, reset) | 20 | 150 | 54.0% | — | −27.3 | 0.028 |
| seq reset, rate/vote | 20 / 10 / 5 | 150 | 48.0 / 34.0 / 38.7% | −6.0 [−15.3, +3.3] / −20.0 / −15.3 | −33 / −47 / −43 | 0.066 / 0.047 / 0.058 |
| seq reset, rate/vote, long (30 ep, old sampling) | 20 | 150 | 34.0% | −20.0 [−30.0, −10.0] | −47.3 | 0.045 |
| **carry (membrane + adaptation)**, rate/vote | 20 / 10 / 5 | 75 | 13.3 / 5.3 / 0.0% | −37.3 / −45.3 / −50.7 | −65 / −73 / −79 | 0.067 / 0.081 / 0.101 |
| carry membrane only, rate/vote | 20 / 10 / 5 | 77 / 150 / 75 | 16.9 / 52.0 / 20.0% | −33.8 / −2.0 [−12.0, +8.0] / −30.7 | −62 / −29 / −59 | 0.012 / 0.012 / 0.016 |
| **reset, direct + membrane** | 20 | 150 | **74.0%** | **+20.0 [+10.0, +30.0]** | −7.3 [−14.7, 0.0] | 0.009 |
| reset, direct + membrane (seed 1) | 20 | 150 | **76.0%** | +22.0 [+12.0, +32.0] | −5.3 [−12.7, +2.0] | 0.009 |
| reset, direct + membrane | 10 / 5 / 2 | 150 | 72.7 / 65.3 / 72.7% | +18.7 / +11.3 / +18.7 | −8.7 / −16.0 / −8.7 | 0.020 / 0.050 / 0.102 |
| **reset, direct + membrane** | **1** | 150 | **78.7%** | +24.7 [+14.7, +34.0] | **−2.7 [−8.7, +3.3]** | 0.101 |
| reset, direct + membrane (seed 1) | 1 | 150 | 68.0% | +14.0 [+4.0, +24.0] | −13.3 | 0.091 |
| carry, direct + membrane | 20 / 10 / 5 / 1 | 150 | 53.3 / 48.7 / 46.0 / 35.3% | −0.7 / −5.3 / −8.0 / −18.7 | −28 / −33 / −35 / −46 | 0.017 / 0.025 / 0.024 / 0.065 |
| reset, direct + membrane + TET | 20 | 150 | 66.7% | +12.7 [+2.7, +22.7] | −14.7 | 0.010 |

Outcomes: the carry (membrane + adaptation) students end 63–92% of episodes in **static**
collisions (they drive forward into walls). The direct + membrane reset students have the fewest
static collisions of all SNNs (5–13 of 150, against 28–34 of 150 for the direct + membrane carry students at T ≥ 5, and 56 at T = 1).

## 6. Honest reading

* **Carry is not a fix for the navigator's T problem.**
  * L8 showed carry helps a periodic locomotion policy with LIF neurons and a continuous rate
    decoder.
  * Here the readout is a discrete population vote over ALIF neurons. Carrying adaptation
    silences it, and carrying the membrane alone mostly lets the net copy its previous action.
  * Both look fine or better offline, on teacher trajectories, and both fail closed loop. This
    is the M13 lesson again (offline accuracy hides closed-loop error amplification).
  * Untested remedies: DAgger rounds collected *with the carry student driving*, which is the
    only principled fix for copycat; a learnable carry gain α (R3 S2) starting at 0; or carrying
    hidden layers only.
* **What the navigator needed was the input/readout, not the dynamics.**
  * Removing the Bernoulli encoder and reading out a membrane potential takes the offline loss
    from barely-above-uniform (0.29) to 0.18. Closed loop is +20 / +22 pts at T = 20 (two
    seeds), leaving a 5–7 pt gap to the MLP. The MLP also has the motion channels; these SNNs
    do not.
  * Offline accuracy becomes independent of T, and closed loop varies only within ~65–79% from
    T = 20 down to T = 1. So M13's "T reduction costs 7–14 pts" was mostly an encoder-noise
    effect, not an intrinsic property of short spike windows.
* **Caveats.**
  * One training seed per cell; seed 1 was run only for the two headline cells (T = 20 and
    T = 1 direct + membrane reset). They differ by 2 and 11 pts.
  * The kept epoch is chosen on offline val, which we just showed is a weak predictor of closed
    loop.
  * T = 1 with reset has no temporal dynamics (one tick of Heaviside units); its "SNN-ness" is
    binary activations and event-driven layers 2–3. The analog first layer is a dense int8 MAC
    (41 × 512 per tick), so energy must be re-costed in the E1 model, not taken from
    spike-count alone.
  * Spikes per decision at T = 1 are ≈ 57 (L1) + 48 (L2), against ≈ 496 + 53 for
    snn_nomotion_seed0 at T = 20.
  * No motion channels in these runs; the MLP reference uses them.
* `seq_T20_carrymem` has 77 rows: 2 extra seeds were finished before the queue was stopped.
* **Leftover rows.** `../eval_r3.csv` contains 19 rows for
  `snn:assets/t2/carry/snn_T20_carry.pt`. That checkpoint came from the aborted attempt 1; it was
  deleted, so the rows are not reproducible. They are excluded from every table here.

## 7. Spike rates per T (evaluator `rate` column = mean hidden-layer rate per neuron per tick)

See the `hidden rate` column in `results.md`.
* Rate-coded reset: 0.067 (T = 20), 0.048 (10), 0.058 (5).
* Full carry: 0.067 / 0.081 / 0.101 (the hidden layers fire *more* while the output is silent).
* Membrane-only carry: 0.012–0.016.
* Direct + membrane reset: 0.009 (T = 20), 0.020 (10), 0.050 (5), 0.102 (2), 0.101 (1). The
  rate rises as T falls, but spikes per decision (rate × T) fall.
* Direct + membrane carry: 0.017 / 0.025 / 0.024 / 0.065 (T = 20 / 10 / 5 / 1).

## 8. Commands

```bash
# WSL, GPU (data copied once to ~/t2data; dataset cache in ~/t2cache)
sed -i 's/\r$//' scripts/wsl_t2_carry.sh scripts/wsl_t2_dm.sh
bash scripts/wsl_t2_carry.sh     # rate/vote: carry, carry-membrane-only, reset at T=20/10/5 + long reset
bash scripts/wsl_t2_dm.sh        # direct+membrane: reset T=20/10/5, carry T=20/10/5, TET
# extra cells (same recipe as wsl_t2_dm.sh):
python scripts/t2_train_snn_seq.py --seed 0 --tsteps 2 --no-carry --epochs 12 --lr 5e-4 --clip 1.0 \
    --detach-reset --select best --encoding direct --readout membrane --out assets/t2/carry/seq_T2_reset_dm.pt
#   likewise --tsteps 1 (seq_T1_reset_dm), --seed 1 (seq_T20_reset_dm_seed1, seq_T1_reset_dm_seed1),
#   --tsteps 1 --carry (seq_T1_carry_dm)
NMC_T2_DATA=~/t2data NMC_T2_CACHE=~/t2cache python scripts/t2_carry_diag.py assets/t2/snn_nomotion_seed0.pt assets/t2/carry/seq_*.pt

# Windows, closed loop (2 workers, appends to archive/T2_student_v2/eval_r3.csv; resumable)
python scripts/t2_eval_students.py --students snn:assets/t2/carry/seq_T1_reset_dm.pt --episodes 150 --workers 2 --tag r3
python scripts/t2_carry_report.py   # results.md, fig_training_curves.png, success_vs_T.gif
```

Files: checkpoints in `assets/t2/carry/seq_*.pt`; training logs in `train_seq_*.log`; eval log
in `eval_carry.log`; pilots in `pilots/`; the aborted first attempt in `attempt1_lr2e-3/`.
