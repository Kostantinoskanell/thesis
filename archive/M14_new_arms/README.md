# M14: three new comparison arms and controls (implemented and smoke-tested, not yet evaluated)

Status (2026-11-25): four new controller names are registered in `scripts/powered_retest.py`
(the P1 runner). The existing controllers and the episode-CSV format are **unchanged**,
so new rows pair with the running P1 rows by `(net, seed, ep)`. Each arm ran once in a
single 200-decision smoke episode (`scripts/smoke_new_arms.py`) to show that its
mechanism is active. **No success-rate results exist yet.**

![mechanism](arms_mechanism.gif)

Static version: `arms_mechanism.png`. Raw traces: `smoke_trace.npz`. Console log: `smoke_output.txt`.

| P1 name | Code | What adapts | Plastic state |
|---|---|---|---|
| `ThreshAdapt SNN` | `src/nmc/controllers/thresh_adapt.py` (new) | per-neuron ALIF firing threshold, weights frozen | 1024 threshold offsets |
| `e-prop readout SNN` | `EPropNavController(..., plastic_layers=(-1,))` | readout weights 512->64 only, hidden core frozen | 32,768 synapses |
| `Meta SNN eta0` | `MetaPlasticSNNController(..., eta_scale=0)` | nothing (control) | 0 |
| `Meta SNN shufmod` | `MetaPlasticSNNController(..., mod_shuffle="perm")` | same as Meta SNN, but the third factor carries no information | 70,144 synapses |

---

## A. ThreshAdapt SNN: homeostatic threshold test-time adaptation

**Motivation.** Synaptic online plasticity (R-STDP, e-prop) gave no significant recovery
in M5 or P1. Recent SNN test-time-adaptation work adapts the neurons' operating point
instead of the synapses:

- **Threshold Modulation** (Zhao et al., IJCNN 2025, arXiv:2505.05375) adjusts firing
  thresholds online through a "neuronal dynamics-inspired normalization". It needs no
  source data and no labels, and the authors present it as neuromorphic-compatible.
- **SPACE** (Luo et al., NeurIPS 2025, arXiv:2504.02298) does source-free, single-instance
  TTA. It makes spike-based local feature maps consistent across augmented views.

The closed-loop, label-free version of the threshold idea is **homeostatic intrinsic
plasticity** (Triesch 2005; Zhang & Li 2019 for SNNs). Each hidden neuron is pulled back
toward the firing rate it had on clean data.

**Rule.** Applied once per decision `n` (T = 20 ticks), for adapted layer `l` and neuron `j`:

```
r_j(n)  = spikes_j in window / T                       instantaneous rate
rbar_j <- rbar_j + alpha (r_j(n) - rbar_j)              slow rate (EMA), init = r*_j
z_j     = clip((rbar_j - r*_j) / max(sigma*_j, 1/T), -3, 3)
dth_j  <- clip((1 - lam) dth_j + eta * m(n) * z_j, -dmax, +dmax)
v_th_j  = 1.0 + dth_j      (ALIF: thr = v_th_j + beta_adapt a_j, subtractive reset)
```

- A neuron firing faster than its clean rate gets a higher threshold, and a slower one gets a
  lower threshold.
- Weights are never written.
- The offsets persist across episodes, as the weights of the plastic arms do. They decay back
  to 0 with time constant 1/lam once rates are back to normal.

**Calibration.** The clean target rate `r*` and spread `sigma*` come from a stored
calibration (`calib="dataset"`, default). It uses 512 fixed observations from the network's
own clean training set (`data/imitation_go2_dagger.npz`), encoded with a fixed, separate RNG.
This is "source statistics", like BatchNorm running stats. It needs no environment access and
no knowledge of when the fault starts, and it leaves the controller's encoder RNG
untouched. `calib="online"` instead uses the first 12 decisions of episode 0. P1 has only
<= 13 clean decisions before the fault at 0.5 s, and they are all from the start pose, so
that estimate is noisy and biased. It is kept only as an option.

Measured on net 0: `r*` averages 0.017 (L0) and 0.015 (L1). Every neuron's `sigma*` is
below 1/T = 0.05, so the floor sets the scale and **z is effectively the deviation in
spikes per decision**.

**Optional third-factor gate.** `gate="surprise"` sets `m = min(1, |delta| / (2 EMA|delta|))`.
Here `delta` is the TD error of the same linear critic R-STDP and e-prop use. With the gate,
thresholds adapt mostly when outcomes are surprising. Default: `gate="none"` (pure homeostasis).

**Defaults.** Chosen by reasoning, not tuned. All are powers of two, so the FPGA needs only
shifts.

| param | value | reason |
|---|---|---|
| `layers` | (0, 1) | the two 512-unit hidden layers. The 64-unit readout encodes the action vote, which a fault may legitimately change, so it is not adapted. |
| `alpha` | 2^-3 | rate EMA over about 8 decisions (0.3 s): smooths single-decision Poisson noise but is faster than the adaptation itself |
| `eta` | 2^-8 | a deviation of +1 spike/decision saturates `dth` in about 64-74 decisions (about 3 s). Much smaller deviations need 10+ s. That is well inside a 60 s episode, and slow enough to average over the 10-50-decision correlation time of fault-free rate fluctuations. |
| `lam` | 2^-8 | decay time 256 decisions (10 s). With `lam = eta`, the equilibrium is `dth = z`. |
| `dmax` | 2^-2 | +-0.25 on v_th0 = 1: up to 25% for quiet neurons (thr about 1), about 5-10% of the effective ALIF threshold of active ones (thr about 2.5-5). The bound means a mis-calibrated neuron can never be silenced or made tonic. **This is the most consequential knob**: check `frac_saturated`. |
| `sigma_floor` | 1/T | one spike per decision. Neurons that are silent on clean data still get a finite z. |
| `z_clip` | 3 | saturates outliers |

**FPGA cost.** Per adapted neuron: 3 registers (`rbar`, `dth`, `r*`) plus one constant
(`1/sigma*`, or a shift when floored). The spike counter already exists for the
population vote and energy accounting. Each decision costs about 4 add/shift operations per
neuron. In total that is 1024 x 4 x 16 bit = 8 KB, with **no per-synapse state**. By
comparison, the synaptic arms keep one or two eligibility registers per plastic synapse
(70k synapses for layers (0, -1)).

## B. e-prop readout SNN: e-prop on the readout only

**Motivation.** Ambrosini et al. (arXiv:2601.21548, 2026) learned closed-loop air hockey
on a mixed-signal neuromorphic processor in a hardware-in-the-loop setup. They used fixed,
random recurrent connectivity and trained **only the readout layer** with a local e-prop
rule. The arm tests whether that cheaper recipe matches or beats our two-layer e-prop
(input + readout).

**Rule.** It is `EPropNavController` unchanged (`src/nmc/controllers/eprop_snn.py`), with
`plastic_layers=(-1,)` and the same `eta=0.005` and `anchor=0.005` as the P1 "e-prop SNN"
(D19). The only difference is the plastic scope. The learning signal at the readout is the
contrastive TD credit itself (`readout_credit`), so no feedback alignment is involved.
Non-plastic layers skip the eligibility bookkeeping.

```
dW_readout = eta * L_j * sum_t e_ji(t),   L = readout_credit(chosen pop, TD error)
W <- clip(W + dW + anchor (W0 - W), +-2 max|W0|)
```

**FPGA cost.** 512 x 64 = 32,768 synapses, each with 2 eligibility registers (`eps_a` and
`e_acc`), plus 512 presynaptic traces. That is about 47% of the (0, -1) arm's 70,144
synapses. The 73->512 input layer runs inference only.

## C. Controls for the meta-learned rule (`Meta SNN`, M10)

Motivation:

- Plastic Transformers (Chaudhary, arXiv:2510.21908) report that Hebbian plasticity is
  "sharply gated around salient events". Its abstract compares only against static weights;
  check the full text for a freeze or shuffle ablation before citing one.
- Reviewers of Najarro & Risi argue that Hebbian weights may simply "relax to a fixed
  point" rather than learn.

Two controls separate *plasticity driven by reward* from *any weight motion*:

- **`Meta SNN eta0`.** Loads the meta-learned theta with `eta_scale=0`, which sets
  `frozen=True` (the M10 ES "frozen (eta=0)" reference). The initial state is the pretrained
  W0, and the kappa anchor term is identically zero. **The smoke test confirms it is
  bit-exact with Frozen SNN** (0/200 decisions differ on the same observations). In P1 its
  rows must therefore equal the Frozen SNN rows exactly. It is a harness and code-path check:
  any difference is a bug, not an effect. Running a few seeds is enough.
- **`Meta SNN shufmod`.** Plasticity runs exactly as in Meta SNN, but the reward entering
  the modulator (and `r_bar`) is replaced by a uniformly drawn sample from the last 512
  rewards (`mod_shuffle="perm"`). The marginal reward distribution is preserved, so the
  modulator's statistics are unchanged, but the reward's timing relative to the
  eligibility trace is destroyed. `mod_shuffle="sign"` (random sign on the current reward)
  is available but changes the reward's mean, so it is not the default. The shuffle uses
  its own RNG (`default_rng([seed, 0x5F])`), so the encoder spike rasters stay identical.
- **Weight-trajectory logger.** `MetaPlasticSNNController(log_weights=True)` appends
  `{ep, steps, dW_L<i>, dWrel_L<i>}` (`||W-W0||_F`, absolute and relative to `||W0||_F`) per
  plastic layer at the end of every episode to `ctrl.weight_log`. It is off by default.
  `powered_retest.py --weight-log` writes these per-episode norms for **any** plastic arm
  (Meta, e-prop, R-STDP, and threshold norms for ThreshAdapt) to side-car CSVs:
  `archive/P1_powered_retest/weightlog/<shift>_<sev><tag>/<controller>_net<n>_seed<s>.csv`.
  The episode CSV is untouched. This is what's needed to plot divergence per fault family.

All defaults reproduce the M10 controller exactly (`eta_scale=1`, `mod_shuffle=None`,
`log_weights=False`).

---

## What each outcome would mean

| Comparison (paired, P1 protocol) | Outcome | Interpretation |
|---|---|---|
| ThreshAdapt vs Frozen, under shift | ThreshAdapt > Frozen | Adapting the neurons' operating point recovers part of the loss where synaptic plasticity did not. This is a strong hardware story: 8 KB, no per-synapse state. |
| | ThreshAdapt = Frozen | The fault does not show up as a rate change per neuron. The smoke episode hints at this: mean hidden rate 0.0160 -> 0.0147 under 20% dropout. Dropout changes *which* evidence arrives, not how much activity there is, so the fix has to be remapping, not gain control. |
| ThreshAdapt vs Frozen, `--shift none` | ThreshAdapt < Frozen | Homeostasis is fighting natural, fault-free rate variation (calibration-set states vs episode states). The smoke run shows this risk: `dth` grows before the fault at a similar rate as after it. A larger dead-zone or slower `eta` would be needed. This control is **required** before interpreting the shifted result. |
| e-prop readout vs e-prop (0, -1) | readout = full | Input-layer plasticity contributes nothing. Use the 2x cheaper readout-only recipe. |
| | readout < full | Input remapping is needed. This is consistent with the M4 finding that readout plasticity cannot undo dropout. |
| | readout > full | Hidden-layer plasticity was interfering. The Ambrosini-style recipe is preferable. |
| Meta vs shufmod vs Frozen | Meta > shufmod = Frozen | The gain needs an informative third factor: genuine reward-driven learning. |
| | Meta = shufmod > Frozen | The gain comes from reward-independent drift of the Hebbian terms (c, d, g0), which is homeostatic or unsupervised. The "learning" claim has to be reframed. |
| | Meta = eta0 | Plasticity contributes nothing at test time. |
| eta0 vs Frozen | any row differs | Bug in the harness or the RNG. |
| weight log per family | `||W-W0||` plateaus at a family-independent level | "Relaxes to a fixed point": the plasticity is not specific to the fault. |
| | plateaus differ by family | The weight trajectories carry information about which fault occurred. |

---

## Smoke test (single process, 1 episode per arm, 2026-11-25)

```
python scripts/smoke_new_arms.py        # ~55 s total incl. imports
python scripts/m14_plot_mechanism.py    # PNG + GIF
```

Setup: net 0, controller seed 7000, env seed 700000. Sensor dropout 0.20 (beams 8..) at
decision 60, 200 decisions. **No meta-trained theta exists yet** (`archive/M10_meta_plasticity/`
is empty), so the Meta arms use the ES starting point `default_theta()` (R-STDP-like,
eta = 1e-3). Their weight motion is therefore tiny and says nothing about a trained rule.
"Differing from Frozen" uses an open-loop replay of a fresh Frozen SNN on the recorded
observations, so it needs no extra simulation.

```
net0 seed7000 env seed 700000; sensor dropout 0.20 (beams 8..) at decision ~60; <= 200 decisions; theta = default_theta() (no meta-trained theta yet)

== ThreshAdapt SNN: 200 decisions, ended 'timeout', fault at decision 60, 6.1 s
   hidden/readout rates pre-fault : L0 0.0160, L1 0.0141, L2 0.0073
   hidden/readout rates post-fault: L0 0.0147, L1 0.0140, L2 0.0070
   decisions differing from Frozen SNN replay: 4/60 pre-fault, 26/140 post-fault
   at fault onset: dth_l2_L0=0.8591, dth_absmean_L0=0.02531, frac_saturated_L0=0, dth_l2_L1=0.9182, dth_absmean_L1=0.0241, frac_saturated_L1=0
   at end        : dth_l2_L0=2.025, dth_absmean_L0=0.05917, frac_saturated_L0=0.01953, dth_l2_L1=1.468, dth_absmean_L1=0.04287, frac_saturated_L1=0
   L0: clean target rate r* mean 0.0167 (sigma* mean 0.0500); final dth mean -0.0180, min -0.2500, max +0.2500, saturated 0.020
   L1: clean target rate r* mean 0.0153 (sigma* mean 0.0500); final dth mean -0.0123, min -0.2323, max +0.2473, saturated 0.000

== e-prop readout SNN: 200 decisions, ended 'timeout', fault at decision 60, 5.2 s
   hidden/readout rates pre-fault : L0 0.0160, L1 0.0138, L2 0.0075
   hidden/readout rates post-fault: L0 0.0149, L1 0.0140, L2 0.0076
   decisions differing from Frozen SNN replay: 0/60 pre-fault, 0/140 post-fault
   at fault onset: dW_L2=0.001671, dWrel_L2=6.761e-05
   at end        : dW_L2=0.008308, dWrel_L2=0.0003362

== Meta SNN eta0: 200 decisions, ended 'timeout', fault at decision 60, 4.4 s
   hidden/readout rates pre-fault : L0 0.0160, L1 0.0138, L2 0.0075
   hidden/readout rates post-fault: L0 0.0149, L1 0.0140, L2 0.0076
   decisions differing from Frozen SNN replay: 0/60 pre-fault, 0/140 post-fault
   at fault onset: dW_L0=0, dWrel_L0=0, dW_L2=0, dWrel_L2=0
   at end        : dW_L0=0, dWrel_L0=0, dW_L2=0, dWrel_L2=0
   bit-exact vs Frozen SNN (same obs): True; max|dW| 0

== Meta SNN shufmod: 200 decisions, ended 'timeout', fault at decision 60, 6.8 s
   hidden/readout rates pre-fault : L0 0.0160, L1 0.0138, L2 0.0075
   hidden/readout rates post-fault: L0 0.0149, L1 0.0140, L2 0.0076
   decisions differing from Frozen SNN replay: 0/60 pre-fault, 0/140 post-fault
   at fault onset: dW_L0=0.0002091, dWrel_L0=6.16e-06, dW_L2=0.0001787, dWrel_L2=7.232e-06
   at end        : dW_L0=0.0003038, dWrel_L0=8.948e-06, dW_L2=0.0002184, dWrel_L2=8.84e-06
   reference (true modulator, open-loop replay) at end: dW_L0=0.0005017, dWrel_L0=1.478e-05, dW_L2=0.0002423, dWrel_L2=9.807e-06
   weight_log (per-episode logger): [{'ep': 0, 'steps': 200, 'dW_L0': 0.0003037725400645286, 'dWrel_L0': 8.947654626331259e-06, 'dW_L2': 0.00021843546710442752, 'dWrel_L2': 8.839816553077688e-06}]
```

**Reading the smoke test.** It shows one episode only: the mechanisms are active, nothing
more.

1. **ThreshAdapt** changes thresholds (mean |dth| 0.059 in L0 by the end, 2% of L0 neurons
   saturated) and changes 26 of 140 post-fault decisions relative to Frozen. However, `dth`
   was already growing before the fault (0.025 by decision 60, 4 decisions changed), and its
   slope does not increase at fault onset. In this episode the homeostatic signal is driven
   as much by "this episode's states differ from the calibration set" as by the fault.
   Hence the `--shift none` control.
2. **e-prop readout** moves the readout weights (relative change 3e-4) but changes no action
   in 200 decisions. At eta = 0.005, any effect has to build up over the 30-episode lifetime.
   The jump at the final step happens because the time-limit truncation is treated as
   terminal (`v_ns = 0`) in `EPropNavController.observe`. This is pre-existing behaviour,
   shared with "e-prop SNN" and R-STDP, and deliberately left unchanged to keep P1 comparable.
3. **Meta eta0** is bit-exact with Frozen SNN, as designed.
4. **Meta shufmod**: plasticity runs (`||W-W0||` 3.7e-4 vs 5.6e-4 for the true modulator on
   the same stream). With the untrained `default_theta()` the motion is too small to change
   actions. The logger records one row per episode.

## How to evaluate (later; P1 currently occupies the CPU)

Run these after the current `episodes_sensor_0.2.csv` job finishes. Using the same
`--shift/--severity/--seeds/--seed0/--nets/--eps` appends to the same CSV. The resume logic
skips finished tasks, and new names are new tasks, so the rows pair with the existing P1
units. Don't run them while P1 is still writing that CSV.

```
# A + B, primary fault (sensor dropout 0.20), with per-episode plastic-state norms
python scripts/powered_retest.py --shift sensor --severity 0.20 --seeds 40 --controllers "ThreshAdapt SNN,e-prop readout SNN" --weight-log

# clean-condition control for A/B (does adaptation hurt when nothing is wrong?)
python scripts/powered_retest.py --shift none --severity 0 --seeds 20 --controllers "Frozen SNN,ThreshAdapt SNN,e-prop readout SNN"

# C, needs the meta-trained theta (state.json contains key "theta"); keep "Meta SNN" itself in the same CSV
python scripts/powered_retest.py --shift sensor --severity 0.20 --seeds 40 --controllers "Meta SNN,Meta SNN shufmod" --theta archive/M10_meta_plasticity/<tag>/state.json --weight-log
python scripts/powered_retest.py --shift sensor --severity 0.20 --seeds 5 --controllers "Meta SNN eta0" --theta archive/M10_meta_plasticity/<tag>/state.json   # bit-exactness check vs Frozen rows

# other fault families, for the per-family weight-divergence plot
python scripts/powered_retest.py --shift sensor_bias --severity 3.0 --seeds 40 --controllers "ThreshAdapt SNN,e-prop readout SNN,Meta SNN,Meta SNN shufmod" --theta archive/M10_meta_plasticity/<tag>/state.json --weight-log

# analysis (new names were added to ORDER/COLORS; they enlarge the Holm family,
# so report the pre-registered P1 comparisons from a run without them)
python scripts/powered_analysis.py --csv archive/P1_powered_retest/episodes_sensor_0.2.csv
```

Wall-clock in the smoke run (single process, machine otherwise loaded): ThreshAdapt
6.1 s, e-prop readout 5.2 s, eta0 4.4 s, shufmod 6.8 s per 200 decisions. All are in the
same range as the existing arms.

## Files

- new: `src/nmc/controllers/thresh_adapt.py`, `scripts/smoke_new_arms.py`, `scripts/m14_plot_mechanism.py`, this folder
- changed (additive; defaults unchanged): `src/nmc/controllers/meta_plastic.py` (`eta_scale`, `mod_shuffle`, `shuffle_buf`, `log_weights`, `weight_norms()`), `scripts/powered_retest.py` (4 new names, `plastic_norms()`, `--weight-log`), `scripts/powered_analysis.py` (new names in ORDER/COLORS)
