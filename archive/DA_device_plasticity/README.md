# D-A — Device-aware plasticity: e-prop on memristive synapses

> **Audit caveat 2026-12-03 (W2, `../AU_experiment_audit/`).** Noiseless (linear, no c2c/d2d) device arms are deterministic per programmed net, so their effective sample size is **3 nets, not 120 units** — CIs/p-values in those rows are too narrow (e.g. Frozen dev L8 31.3 % comes from net 2 alone). The realistic noisy-device arms are unaffected. Programming error also breaks frozen-net standstill deadlocks (timeouts), which inflates Frozen-dev rows. Re-analysis with net as the unit pending (W2).

> **Net-as-unit re-analysis 2026-12-03 (W2, `../BL_deadlock_baselines/analysis/da_n3.md`, n = 3, df 2).** These survive: the ideal e-prop gain (p 0.01), L64 e-prop dev > Frozen dev (p 0.02), and e-prop dev L32/L16 > the Frozen float net. These **do not** survive: 'L32 linear keeps 101 %' (per net 30 / 117 / 149 %, p 0.11), 'L16 linear +2.3' (p 0.33) and 'L8 linear breaks learning' (p 0.23). **State L32 retention on the realistic arm** (91 %, sign-consistent across nets: +4.6 / +12.8 / +10.4).

**Date:** 2026-11-26 (model, pilot) · 2026-11-28 (powered grid tier 1, W1, PC 2) · **Part of:** R4
(`archive/R4_experiment_design/README.md`, row D-A) · **Motivation:** R5
(`archive/R5_prodromakis_link/README.md`) · **Status:** model, verification, pilot and **powered
grid tier 1 (120 units) done** — see "Powered grid tier 1 — result" below. Tier 2 not launched.

> **Erratum (2026-11-28).** The pilot reading "e-prop on realistic 16-level devices recovers +8.8
> [+0.5, +17.0]" (n = 8 units) overstated the effect about four-fold. At 120 units it is **+2.4
> [+0.4, +4.5]**, i.e. 24 % of the ideal gain. **32 levels** are what is needed to keep the gain
> (91–101 %). The pilot line "64 levels keep the full ideal gain" is also revised: 74 % [55, 96].

![D-A pilot](fig_da_pilot.png)

## Question

P1 found that online e-prop (TD third factor) improves the old ALIF navigators by +10.1 pts
under 20% LiDAR dropout (120 paired units). That result assumes ideal float64 weight updates.
On an in-memory (memristive crossbar) substrate the plastic weights are conductances with few
levels, a nonlinear and asymmetric pulse response, and noisy writes. **How much of the ideal
e-prop gain survives such devices, and which device parameters are the limit?**

## Model (`src/nmc/controllers/eprop_device.py`)

`EPropDeviceController` subclasses the ideal `EPropNavController`. Only the weight storage and
the write path change. The forward pass, eligibility traces, TD critic, readout credit and
symmetric feedback are inherited unchanged, and each plastic layer's `consolidate` is
swapped for a device write.

| element | choice | justification / source |
|---|---|---|
| plastic weights | input layer (73→512) and readout (512→64), as in P1; the 512×512 middle layer stays ideal (it is frozen in P1 too) | only plastic weights need programmable devices |
| conductance | normalised g ∈ [a, b], nominal a = Gmin = 0, b = Gmax = 1 | with a linear weight map only relative conductance matters; the on/off ratio drops out |
| weight map | **one device per weight + a fixed mid-scale reference column**: W = Wr (2g − 1), Wr = max\|W0\| per layer (`w1`) | Symmetric, and covers every pretrained weight without clipping. A single device supports both update directions with the asymmetric P/D model directly (NeuroSim's single-device + reference-column scheme). A differential pair G+ − G− with potentiation-only updates (Burr et al., IEEE TED 2015) needs periodic occasional-reset refresh, which adds a second mechanism not under test. |
| levels | N ∈ {8, 16, 32, 64}; P = N − 1 pulses span the full range | NeuroSim definition ("# of conductance states") |
| nonlinear, asymmetric step | g_P(x) = a + (b−a)(1 − e^{−ν_P x})/(1 − e^{−ν_P}), g_D(x) = b − (b−a)(1 − e^{−ν_D x})/(1 − e^{−ν_D}), x = pulses / P. n pulses move the state along the curve from its equivalent pulse number (closed form: u' = u e^{−ν δ} + (1 − e^{−ν δ})/(1 − e^{−ν})). ν = 0 is linear; ν_P ≠ ν_D allowed (`nl2-4`) | Exponential saturating LTP/LTD model of NeuroSim (Chen, Peng & Yu, IEEE TCAD 2018; Yu, Proc. IEEE 2018). Potentiation steps shrink near Gmax and depression steps near Gmin. For ν > 0, an up-step and a down-step from the same state differ in size, i.e. the update is state-dependent and asymmetric. Multi-state metal-oxide synapses with this behaviour: Serb et al., *Nat Commun* 7, 12611 (2016). |
| update → pulses | n = SR(ΔW / ΔW_step), ΔW_step = 2Wr/(N−1). Open loop: the controller does not know the device state. | **Stochastic rounding** (Gupta et al., ICML 2015; the stochastic pulse coding of Gokmen & Vlasov's RPU, *Front. Neurosci.* 2016). One e-prop update is far below one level (see verification), so a threshold / deterministic rounding would silence learning. SR keeps E[n·ΔW_step] = ΔW. |
| cycle-to-cycle noise | each pulse adds N(0, σ_c2c) (fraction of the nominal range); n pulses add N(0, σ_c2c √\|n\|) | NeuroSim `RealDevice::Write` convention |
| device-to-device | a, b ~ N(nominal, σ_d2d); ν ~ ν · LogNormal(0, 2σ_d2d); fixed per device, seeded per (net, seed) unit | NeuroSim d2d variation of Gmax/Gmin and nonlinearity. The 2× on ν is our assumption. |
| read noise (optional) | N(0, σ_read) on g at every read (once per decision) | off in the pilot |
| initial programming | write-and-verify to the nearest of N uniform target conductances, clipped to the device's own [a, b], plus residual error N(0, σ_prog), default σ_prog = σ_c2c | Alibart, Gao & Strukov, *Nanotechnology* 2012 (adaptive write-verify tuning) |
| anchor | the e-prop anchor pulls toward the float pretrained W0 (a digital reference copy) and is merged into ΔW before the pulse conversion | identical to ideal e-prop |
| bounds | device bounds [a, b] replace the ideal ±2·max\|W0\| clip | physical |

**Literature ranges** (NeuroSim V2.0 benchmark table, Luo, Peng & Yu, "MLP+NeuroSim V3.0",
ICCAD 2019, Table 4):

| device | levels | NL label (LTP / LTD) | σ_c2c |
|---|---|---|---|
| Ag:a-Si | 97 | 2.4 / −4.88 | 3.5% |
| TaOx/HfOx | 128 | 0.04 / −0.63 | 3.7% |
| PCMO | 50 | 3.68 / −6.76 | < 1% |
| AlOx/HfO2 | 40 | 1.94 / −0.61 | 5% |
| GST PCM | 100–120 | 0.105 / 2.4 | 1.5% |
| EpiRAM | 64 | 0.5 / −0.5 | 2% |
| HZO FeFET | 32 | 1.75 / 1.46 | < 0.5% |

NeuroSim's "NL label" is a monotone function of the same exponential shape parameter A (it
is mapped to A through a lookup table in the simulator). It is **not numerically identical**
to our ν = P/A. Here ν sets the ratio of the first to the last step of a full sweep, e^{ν(P−1)/P}:
ν = 2 gives 6.5×, ν = 3 gives 16×, ν = 5 gives 100×. The pilot's ν ∈ {0, 2, 3} and σ_c2c ∈ {0, 2%, 5%} span the table from
near-linear (TaOx/HfOx, EpiRAM) to strongly nonlinear devices (Ag:a-Si, PCMO), and from low
to high c2c. Levels 8–64 sit at or below the reported state counts, which is the conservative
side.

**Anchor-only control** (`Anchor dev ...`, eta = 0). Same devices, but only the anchor term
anchor·(W0 − W) is written. The anchor pulls each programmed device toward its unquantised
float value. Stochastic rounding turns this pull into occasional pulses, so the device dithers
and its time average approaches W0. That is a device-only effect without TD credit. In the
pilot it was not negligible: at L64 the arm issued 1–3.5 pulses per device per episode
(panel e). This arm separates the dithering from credit-assigned learning.

**Naming** (registered in `scripts/powered_retest.py`, opt-in by name):
`"<Frozen|e-prop|Anchor> dev L<N|inf> [nl<P>[-<D>]] [s<c2c %>] [d<d2d %>] [r<read %>] [p<prog %>] [w<range>] SNN"`.
Missing tokens are 0 / ideal; `w` defaults to 1. Devices are seeded by (net, seed), so
`Frozen dev L16 nl2 s2 d5 SNN` and `e-prop dev L16 nl2 s2 d5 SNN` start from **identical
programmed weights** on every unit. The Frozen arm is the matched baseline. All names are
ASCII (the CSVs are written with the Windows default codepage).

## Verification

**Unit tests:** `tests/test_eprop_device.py`, 14 tests, all pass. They check:
* the linear model gives uniform, reversible steps;
* for ν > 0, LTP steps shrink monotonically toward Gmax and LTD steps toward Gmin, P pulses
  still span the full range, and the first/last step ratio equals e^{ν(P−1)/P};
* a state-dependent asymmetry: near Gmin an up-step is larger than a down-step, near Gmax the reverse;
* ν_D does not affect LTP;
* n pulses at once equal n single pulses;
* programming error is ≤ half a level with ≤ N distinct values;
* the continuous ideal limit is exact to 1e-14;
* stochastic rounding is unbiased;
* the c2c spread scales as σ√n;
* d2d draws are fixed per seed and the state stays within [a, b];
* name parsing.

Pulse-response curves: panel (a) of the figure.

**Ideal limit reproduces ideal e-prop** (`scripts/da_verify.py` → `verify.json`,
`verify_update_stats.json`; net 0, seed 7000). The ideal limit is `e-prop dev Linf w2 SNN`:
continuous, linear, noiseless, device bounds equal to the ideal ±2 max|W| clip.

| check | result |
|---|---|
| closed loop, 2 episodes, dropout 0.20 (env seeds 700000, 700001; weights carried over) | **identical action sequences** (1501 and 88 steps), identical outcomes (timeout; dynamic collision; both also equal the P1 CSV rows); max \|W_dev − W_ideal\| at the end 6.6e-12 (input layer), 7.0e-14 (readout) |
| open loop, 400 dataset observations, learning on (synthetic reward +0.02 / −0.01, the scale of the progress reward) | identical actions for the first **265** steps; max \|ΔW\| 7.4e-16 after step 1, 5.5e-13 at step 50, 1.9e-10 at step 100 |
| float-tolerance control: ideal e-prop vs itself with every plastic weight moved by **one ulp** | first action mismatch at step **278** (4 random ±1-ulp sign patterns: 278–291); max \|ΔW\| 1.2e-12 at step 50, 4.9e-10 at step 100 |
| `e-prop dev L1048576 w2 SNN` (N = 2^20) | the initial error is the quantisation bound (9e-6); first mismatch at step 79 |
| device-programmed frozen in the ideal limit (`Frozen dev Linf`) vs float frozen | 100% identical actions, weight error 3e-16 |

*Reading.* The online e-prop dynamics amplify any round-off difference by about ×1.1 per
decision. The wrapper's mapping W ↔ g adds ~3 ulp at programming. A 1-ulp perturbation of
ideal e-prop itself diverges just as fast (same growth curve, first mismatch 278–291 vs 265).
So the wrapper is equivalent to ideal e-prop **within float tolerance**: in closed loop it
gives identical actions over 1589 decisions, and in open loop its deviation tracks a 1-ulp
twin. Bit-identity beyond a few hundred learning steps is not achievable for any
reimplementation, the ideal controller included.

**Size of one e-prop update in device levels** (ideal e-prop, 400 observations, measured
against an L16 step): input layer median 7.5e-5 levels, p99 0.038, ≥ ½ level in 0.07% of
synapse-updates; readout median 1.4e-8, p99 8.9e-5, never ≥ ½ level. Two consequences:
* a deterministic (round-to-nearest / threshold) write would almost never fire, so
  stochastic rounding is required;
* on a 16-level device learning becomes rare, full-level, unbiased jumps, mostly in the
  input layer.

**Programming the pretrained weights alone** (no learning; 400 observations, 3 device draws,
same encoder RNG as the float network):

| device (programming only) | actions identical to float frozen | rel. RMSE input layer | rel. RMSE readout |
|---|---|---|---|
| Linf | 100.0% (min 100.0%) | 0.0% | 0.0% |
| L64 | 87.2% (min 86.0%) | 5.7% | 11.3% |
| L32 | 82.1% (min 79.8%) | 11.6% | 23.1% |
| L16 | 77.6% (min 77.2%) | 24.0% | 50.0% |
| L8 | 52.9% (min 51.5%) | 54.3% | 125.4% |
| L16 nl2 s2 d5 | 72.4% (min 69.8%) | 34.7% | 70.2% |
| L8 nl3 s5 d5 | 53.2% (min 44.8%) | 82.8% | 175.6% |
| L16 w2 | 56.2% (min 55.2%) | 50.2% | 115.1% |
| L16 w0.7 | 79.3% (min 77.0%) | 17.1% | 34.0% |
| L16 w0.5 | 82.4% (min 79.2%) | 14.9% | 25.6% |
| L8 w0.5 | 73.2% (min 71.8%) | 27.1% | 54.9% |
| L32 nl2 s2 d5 | 74.2% (min 70.5%) | 27.5% | 54.4% |
| L64 nl2 s2 d5 | 75.6% (min 73.5%) | 25.6% | 50.5% |
| L16 s1 | 74.7% (min 72.5%) | 27.1% | 55.8% |
| L16 s5 | 57.2% (min 47.5%) | 66.9% | 132.9% |

* The pretrained weights are heavy-tailed (layer max ≈ 12–25 × median), so a range that covers
  max|W0| spends most levels on a few large weights.
* At 16 levels a quarter of the actions change before any learning, and at 8 levels half do.
  Clipping the range to half the max (`w0.5`) recovers part of this (L16: 77.6 → 82.4%;
  L8: 52.9 → 73.2%) at the price of saturating the largest weights.
* A 2% programming error costs about as much as going from 64 to 16 levels.
* **This is why the device-programmed frozen arm, not the float frozen net, is the right
  baseline for each device arm.**

**Default paths unchanged (bit-check).**
* `scripts/powered_retest.py`: the HEAD copy and the working tree produce identical rows for
  `run_task("Frozen SNN" | "e-prop SNN", net 0, seed 7000, sensor 0.2, 2 eps)`, and both
  equal the P1 CSV rows.
* Without `--out` the runner still resolves to
  `archive/P1_powered_retest/episodes_sensor_0.2.csv`. A zero-seed dry run found
  "960 tasks already done", and the file's md5 was unchanged.
* `EPropNavController`, `eprop.py` and the existing controllers were not modified. The device
  code is a new module, reached only through names containing `" dev L"`.

## Pilot (net 0 × 8 seeds 7000–7007 × 30 episodes, sensor dropout 0.20)

The pilot ran as four part files so that no more than 3 workers ran at a time. They are
merged with `python scripts/da_figures.py --merge`.

```
python scripts/powered_retest.py --shift sensor --severity 0.20 --nets 0 --seeds 8 --eps 30 --weight-log \
  --out archive/DA_device_plasticity/episodes_pilot_<part>.csv --workers <w> --controllers "<arms>"
  a : "e-prop SNN,e-prop dev L64 SNN,e-prop dev L16 nl2 s2 d5 SNN,e-prop dev L8 nl3 s5 d5 SNN"  (2 workers)
  b : "Frozen SNN,Frozen dev L16 nl2 s2 d5 SNN,Frozen dev L8 nl3 s5 d5 SNN"                     (1 worker)
  c : "Anchor dev L16 nl2 s2 d5 SNN"                                                            (2 workers)
  b2: "Frozen dev L16 nl2 s2 d5 SNN,Frozen dev L8 nl3 s5 d5 SNN"  (re-run, 3 workers, chained after c)
```

**Reproducibility.** The pilot's `Frozen SNN` and `e-prop SNN` rows are **100% identical** to
the P1 rows for the same units: steps, outcome and collision kind all match, over 210 and
240 episodes. The P1 rows can therefore be reused in the powered grid.

### Pilot incident (my error, fixed)

* **What went wrong.** Part b's worker was spawned before I added the `Anchor` mode. That
  change made `parse_device_name` return a mode string instead of a bool. The old `build()`
  in that worker then passed the string `"Frozen"` as `learn=`. A non-empty string is truthy.
* **Effect.** Part b's **"Frozen dev" arms actually learned**. They are row-for-row identical
  to the matching e-prop dev arms (180/180 episodes), so they are **invalid**.
* **Fixes.**
  * `EPropDeviceController` now raises `TypeError` unless `learn` is a bool.
  * `da_figures.py --merge` takes only the `Frozen SNN` rows from part b.
  * The two Frozen dev arms are being re-run into `episodes_pilot_b2.csv`.
* **Part b is still running.** The permission classifier refused my attempt to stop it. It
  finishes on its own, and its invalid rows are ignored.

### Pilot results so far (valid arms only)

| arm | units | success | Δ vs Frozen [95% CI] | matched baseline | Δ vs matched [95% CI] | gain retained |
|---|---|---|---|---|---|---|
| Frozen SNN | 7 | 21.4% | — | — | — | — |
| e-prop SNN | 8 | 26.7% | +5.2 [-7.3, +17.8] | Frozen (float) | +5.2 [-7.3, +17.8] | — |
| e-prop dev L64 SNN | 8 | 27.9% | +7.1 [-1.3, +15.6] | Frozen (float) | +7.1 [-1.3, +15.6] | 136% |
| e-prop dev L16 nl2 s2 d5 SNN | 8 | 25.4% | +3.3 [-3.6, +10.2] | — | — | nan% |
| e-prop dev L8 nl3 s5 d5 SNN | 8 | 11.2% | -10.5 [-17.9, -3.0] | — | — | nan% |
| Anchor dev L16 nl2 s2 d5 SNN | 5 | 16.0% | -7.3 [-25.0, +10.3] | — | — | nan% |

* "Δ vs Frozen" is paired on the units that both arms share. Frozen SNN has 7 of 8 seeds
  because part b had not finished.
* With n = 8 units the confidence intervals are ±7–12 pts. This is a feasibility pilot, not
  a test.
* On these units the ideal gain is +5.2 pts. P1's net-0 average over 40 seeds was +7.9.
* Units 7000–7004 have all arms. On them:
  * Frozen: 23.3%;
  * ideal e-prop: 24.0%;
  * e-prop L64 linear: 28.0%;
  * e-prop L16 nl2 s2 d5: 25.3%;
  * **anchor-only L16: 16.0%**;
  * e-prop L8 nl3 s5 d5: 12.0%.

**What the pilot already shows.**

1. **The model runs end to end.** Device arms cost about the same as ideal e-prop: about
   8 min per 30-episode task with 3 workers running at once.
2. **64 linear levels keep the ideal behaviour.** Success is 27.9% vs 26.7% for ideal e-prop,
   and +7.1 pts vs the float frozen net. This holds even though L64 moves the weights much
   further than ideal e-prop. Drift from the start state is 10–20% of ‖W0‖ for L64 vs 1–13%
   for ideal (panel d). The extra drift is the stochastic-rounding pulses.
3. **8 levels with strong nonlinearity and 5% c2c fail.** Success is 11.2%, −10.5 pts vs
   the float frozen net [−17.9, −3.0]. The offline check predicted this: programming alone
   already changes 47% of actions, with a relative RMSE of 83% on the input layer.
4. **16 levels with ν = 2, 2% c2c and 5% d2d sit between** (25.4%). Whether that is a
   retained gain or programming luck needs the matched `Frozen dev L16` arm from the re-run.
5. **The anchor-only control is not neutral.** On 5 units it is 7–9 pts *below* both e-prop
   dev L16 and the float frozen net. Writing without TD credit hurts. This is consistent with
   P1's shufTD control, where update noise alone did not help.
6. **Action agreement overstates the damage.** Changing only the Bernoulli encoder seed
   already changes **28–31%** of the float network's actions (agreement 69–72%, 3 seeds). That
   is more than L16 programming changes (22%). The right measure is closed-loop success, which
   is why the matched frozen arms are needed.

**To finish the pilot** (no new code). Once `run_pilot_b2.log` reports "done in", run:

```
python scripts/da_figures.py --merge
```

It rebuilds `episodes_pilot.csv`, `pilot_table.md` (now including "Δ vs matched" and "gain
retained") and `fig_da_pilot.png`.

### Final pilot table (2026-11-26, after the corrected Frozen-dev re-run `episodes_pilot_b2.csv`)

| arm | units | success | Δ vs Frozen [95% CI] | matched baseline | Δ vs matched [95% CI] | gain retained |
|---|---|---|---|---|---|---|
| Frozen SNN | 8 | 21.2% | — | — | — | — |
| Frozen dev L16 nl2 s2 d5 SNN | 8 | 16.7% | -4.6 [-15.6, +6.5] | — | — | — |
| Frozen dev L8 nl3 s5 d5 SNN | 8 | 17.1% | -4.2 [-17.8, +9.5] | — | — | — |
| e-prop SNN | 8 | 26.7% | +5.4 [-5.1, +15.9] | Frozen (float) | +5.4 [-5.1, +15.9] | — |
| e-prop dev L64 SNN | 8 | 27.9% | +6.7 [-0.5, +13.8] | Frozen (float) | +6.7 [-0.5, +13.8] | 123% |
| e-prop dev L16 nl2 s2 d5 SNN | 8 | 25.4% | +4.2 [-1.9, +10.3] | Frozen dev L16 | +8.8 [+0.5, +17.0] | 162% |
| e-prop dev L8 nl3 s5 d5 SNN | 8 | 11.2% | -10.0 [-16.3, -3.7] | Frozen dev L8 | -5.8 [-15.8, +4.1] | -108% |
| Anchor dev L16 nl2 s2 d5 SNN | 8 | 17.1% | -4.2 [-14.4, +6.0] | Frozen dev L16 | +0.4 [-7.4, +8.2] | 8% |

**Reading (pilot: 1 net × 8 seeds, so wide CIs; it motivates the grid and is not a claim):**

* **Programming the pretrained weights into realistic 16-level devices costs about 4–5 pts on
  its own** (−4.6, n.s.).
* **e-prop running on those same devices recovers more than that: +8.8 [+0.5, +17.0] vs the
  matched device-programmed frozen net.** On-chip learning would therefore compensate both the
  fault *and* the device programming error. That is a useful argument for in-memory plastic
  synapses, but it needs the powered grid.
* **The anchor-only control (η = 0, only the anchor term written) gives +0.4.** Stochastic-rounding
  dither toward W0 does not explain the gain, consistent with P1's TD-shuffle result.
* **Harsh devices (8 levels, strong nonlinearity, 5% c2c noise) break learning**: −10.0 vs float
  frozen.
* **Ideal-like devices (64 levels, linear) keep the full ideal gain** (+6.7 vs +5.4).
* The "gain retained" percentages are unstable at n = 8 (ideal gain +5.4 ± 10). Do not quote them.

## Powered grid design (tier 1 run 2026-11-27/28 in W1 — result in the next section; tier 2 not launched)

**Units.**
* Tier 1: 3 nets × 40 seeds (7000–7039) = 120 units, the same as P1.
  * The P1 `Frozen SNN` and `e-prop SNN` rows are reused, not re-run (they are
    bit-reproducible, shown above).
  * MDE at 80% power ≈ 2.8 pts, about 28% of the ideal 10.1-pt gain.
* Tier 2: 3 nets × 20 seeds = 60 units (MDE ≈ 3.7 pts).

| tier | arms | units | tasks |
|---|---|---|---|
| **1: level × realism** | e-prop dev + Frozen dev at **L64, L32, L16, L8**, linear, no noise (8 arms) · **L32 nl2 s2 d5**, **L16 nl2 s2 d5**, **L8 nl3 s5 d5**, e-prop + Frozen dev (6 arms) · **Anchor dev L16 nl2 s2 d5** (1 arm) | 120 | 15 × 120 = **1800** |
| **2: one-factor sweeps at L32** | nonlinearity: e-prop dev L32 nl1 / nl3 / nl5 / nl1-4 (asymmetric). Without noise, ν does not change programming, so the matched baseline is tier 1's Frozen dev L32 (4 arms) · c2c: e-prop + Frozen dev L32 s1 / s5; s2 is in the realistic combination (4 arms) · range: e-prop + Frozen dev L16 w0.5 (2 arms) · read noise: e-prop dev L32 nl2 s2 d5 r1 + Frozen dev L32 nl2 s2 d5 r1 (2 arms) | 60 | 12 × 60 = **720** |

**Runtime at 14 workers.**
* Measured: P1 at 16 workers took ≈ 20 min per 30-episode e-prop task (322 min for 240
  tasks). The pilot at 3 workers took ≈ 8 min.
* Assumed for 14 workers: ≈ 18 min per task, i.e. ≈ 47 tasks/h.
* Estimates:
  * tier 1: 1800 tasks ≈ **38 h**;
  * tier 2: 720 tasks ≈ **15 h**;
  * both: ≈ 53 h.
* Cheaper option: tier 1 at 60 units, ≈ 19 h (MDE 3.7 pts ≈ 37% of the gain).
* **Recommended:** run tier 1 at 120 units first, then decide on tier 2 from the retention
  curve.

**Pre-registered read-out** (R4 D-A row):
* gain retained = (e-prop dev − matched Frozen dev) / (ideal e-prop − Frozen), paired on unit
  means, with a bootstrap CI over units;
* "gain significant" = Holm-corrected paired t-test of e-prop dev vs its matched Frozen dev
  (`scripts/powered_analysis.py` on the D-A CSV);
* report the minimum number of levels and the maximum c2c at which the gain stays
  significant;
* the anchor-only arm must not reproduce the gain. If it does, the device "gain" is
  dithering, not learning.

**Command (tier 1; not run):**

```
python scripts/powered_retest.py --shift sensor --severity 0.20 --nets 0,1,2 --seeds 40 --eps 30 \
  --workers 14 --weight-log --out archive/DA_device_plasticity/episodes_grid_t1.csv --controllers \
"e-prop dev L64 SNN,Frozen dev L64 SNN,e-prop dev L32 SNN,Frozen dev L32 SNN,e-prop dev L16 SNN,Frozen dev L16 SNN,e-prop dev L8 SNN,Frozen dev L8 SNN,e-prop dev L32 nl2 s2 d5 SNN,Frozen dev L32 nl2 s2 d5 SNN,e-prop dev L16 nl2 s2 d5 SNN,Frozen dev L16 nl2 s2 d5 SNN,e-prop dev L8 nl3 s5 d5 SNN,Frozen dev L8 nl3 s5 d5 SNN,Anchor dev L16 nl2 s2 d5 SNN"
# then append the P1 Frozen SNN / e-prop SNN rows (episodes_sensor_0.2_P1core.csv) for the analysis
```

## Powered grid tier 1 — result (W1, 2026-11-28, PC 2, MuJoCo 3.17.0)

![D-A grid tier 1](grid_t1/fig_retention.png)

**What ran.** The pre-registered tier-1 grid above: 15 device arms + `Frozen SNN` + `e-prop SNN`,
3 nets × seeds 7000–7039 × 30 episodes (120 units, 61,200 episodes), sensor dropout 0.20, 10
workers, 349 + 255 min. Interim at 60 units (`grid_t1/interim_60/`), then the same resumable run
was extended, as planned. **Deviation from the design:** the P1 float rows were *re-run* on PC 2
instead of reused, because PC-1 rows are not bit-reproducible on Linux
(`docs/debug-log/2026-11-27_cross-platform-nonreproducibility.md`). Read-out script:
`scripts/da_grid_analysis.py` → `grid_t1/grid_t1_analysis.md`, `grid_t1_summary.json`.

**Checks.** Frozen-dev arms really do not learn: 0 write pulses in all their weight logs and a
constant programmed-vs-float deviation within every file. The ideal gain replicates P1:
e-prop − Frozen = **+10.2 [+8.6, +11.8]** (P1 on PC 1: +10.1); per net +9.1 / +12.2 / +9.2.

| device | e-prop dev | matched Frozen dev | Δ [95 % CI] | Holm p | TOST ±5 p | **gain retained [95 % CI]** | rel. programming error L0 / L2 |
|---|---|---|---|---|---|---|---|
| L64 linear | 26.8 % | 19.3 % | +7.5 [+5.8, +9.3] | 1e-13 | 1 | **74 % [55, 96]** | 0.07 / 0.12 |
| L32 linear | 26.1 % | 15.9 % | +10.3 [+8.4, +12.2] | 6e-18 | 1 | **101 % [78, 129]** | 0.13 / 0.25 |
| L16 linear | 22.1 % | 19.8 % | +2.3 [+0.5, +4.1] | 0.028 | 0.002 | **23 % [5, 42]** | 0.28 / 0.54 |
| L8 linear | 14.6 % | 31.3 % | −16.7 [−19.8, −13.8] | 3e-18 | 1 | negative | 0.63 / 1.37 |
| L32 nl2 s2 d5 | 25.3 % | 16.0 % | +9.3 [+7.1, +11.4] | 5e-13 | 1 | **91 % [68, 118]** | 0.31 / 0.58 |
| L16 nl2 s2 d5 | 20.4 % | 18.0 % | +2.4 [+0.4, +4.5] | 0.028 | 0.010 | **24 % [3, 46]** | 0.40 / 0.75 |
| L8 nl3 s5 d5 | 7.2 % | 19.9 % | −12.8 [−15.6, −10.1] | 1e-14 | 1 | negative | 0.95 / 1.90 |
| Anchor L16 nl2 s2 d5 (η = 0) | 16.9 % | 18.0 % | −1.1 [−3.0, +0.8] | 0.29 | 6e-5 | −10 % | — |

Float references: Frozen SNN 17.5 %, e-prop SNN 27.7 %. MDE80 2.5–4.4 pts per contrast.

**Pre-registered verdicts.**
* Minimum levels with a significant gain: **16** (linear and realistic), but at 16 levels only about
  a quarter of the gain survives and the effect is also TOST-equivalent to 0 within ±5 pts
  (significant *and* small). **32 levels keep essentially all of it**, with realistic
  nonlinearity, 2 % cycle-to-cycle and 5 % device-to-device variation.
* Harsh 8-level devices break learning (below the frozen float net as well: 14.6 / 7.2 vs 17.5 %).
* Anchor-only does not reproduce the gain (TOST-equivalent to 0): the device gain is learning, not
  stochastic-rounding dither toward W0.

**Exploratory observations (seen after the data; not pre-registered).**
1. **The programmed-weight error is not what limits learning.** Realistic L32 has about the same
   programming error as linear L16 (0.31 vs 0.28 relative, L0) yet keeps 91 % vs 23 % of the gain.
   The update resolution (one level = 1/32 vs 1/16 of the range) matters more than the static
   error, consistent with the verification finding that at 16 levels updates become rare,
   full-level jumps.
2. **"Frozen dev L8" = 31.3 % vs Frozen SNN 17.5 %** comes from net 2 alone (+34.3; nets 0/1 −0.9,
   +8.1). Linear programming is deterministic per net, so every device-cost contrast rests on
   **3 programmed networks**, not 120 units; one heavily perturbed weak network got lucky. This also
   inflates the L8 "vs matched" deficit; against Frozen SNN e-prop dev L8 is −2.7 / −5.0 / −1.0 per net.
3. L32 linear is driven by nets 1–2 (+14.3, +13.8; net 0 +2.8).
4. A unit learns with ≈ 2×10⁷ write pulses per 30 episodes on each plastic layer
   (`grid_t1/weightlog_summary_lastep.csv`); this is the number a device-energy estimate would use.
   *Erratum 2026-12-03:* these pulse counts summed a cumulative counter. A unit issues about 1–1.7×10⁶ pulses per plastic layer per 30 episodes, not 2×10⁷ (`docs/debug-log/2026-12-03_da-tier1-cumulative-pulse-counter.md`). No success result is affected.

**Implication for hardware (Chapter 6, D26).** For on-chip e-prop on memristive synapses, target
≥ 32 conductance levels (≈ 5 bits); 16-level devices need an accumulate-then-write scheme (D26) to
recover update resolution. Tier 2 (one-factor sweeps at L32) and a D26 accumulate-then-write arm at
L16 are the recommended next runs; not launched this weekend.

**Files.** `grid_t1/episodes_grid_t1.csv` (all rows), `arms.txt`, `run_grid_t1_{a,b}.log`,
`grid_t1_analysis.md`, `grid_t1_summary.json`, `fig_retention.png`, `retention.gif`,
`weightlog_summary_lastep.csv` (raw per-episode logs, 12 MB, kept locally, gitignored),
`interim_60/` (60-unit snapshot + note).

### Pending: SNN v2 device run

**SNN v2 run** (R4 D-A part ii, on the strongest R4 shift). This comes after phase 1. It
needs an SNN v2 e-prop controller, which does not exist yet. The device wrapper itself only
assumes the `EPropNavController` interface.

## Files

* `src/nmc/controllers/eprop_device.py`: new. Device model and `EPropDeviceController`.
* `scripts/powered_retest.py`: adds the `" dev L"` registry branch, `--out`, and weight logs
  written next to the `--out` file. Defaults are unchanged.
* `scripts/da_verify.py`: ideal-limit equivalence, 1-ulp twin, programming table and update
  sizes. Writes `verify.json`, `verify_update_stats.json` and `verify.log`.
* `scripts/da_figures.py`: writes `fig_da_pilot.png` and `pilot_table.md`. `--merge` rebuilds
  `episodes_pilot.csv`.
* `tests/test_eprop_device.py`: 14 unit tests.
* `episodes_pilot_{a,b,b2,c}.csv`, merged into `episodes_pilot.csv`.
* `run_pilot_*.log`.
* `weightlog/sensor_0.2/*.csv`: per episode, drift from W0 and from the programmed state,
  plus pulse and write-event counts.


