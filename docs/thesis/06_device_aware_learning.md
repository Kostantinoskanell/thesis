# Chapter 6 — Device-aware learning: does on-chip e-prop survive memristive synapses?

> Status: **draft** for §6.1–§6.4 (pilot) and **§6.5 powered grid (120 units, 2026-11-28,
> verified)**. §6.5 corrects the pilot's 16-level reading. Pilot numbers copied from `archive/DA_device_plasticity/README.md` and
> `pilot_table.md`, and recomputed from `episodes_pilot.csv` (unit means, paired Δ) on
> 2026-11-27.
>
> Citation note: the device-model references (NeuroSim; Serb et al. 2016; Burr et al. 2015;
> Gokmen & Vlasov 2016; Gupta et al. 2015; Alibart et al. 2012; Luo, Peng & Yu 2019; Guo,
> Prodromakis, Wang et al. 2025) are cited in the archive but are **not yet in
> `docs/references/`**. They are marked `[cite-TODO]` and must be added and verified before the
> chapter is final.

## 6.1 Question

P1 (Chapter 5) found that online e-prop with a TD third factor improves the old ALIF navigators by
+10.1 pts under 20 % LiDAR dropout (120 paired units). That result assumes ideal float64 weight
updates. On an in-memory (memristive crossbar) substrate the plastic weights are conductances
with few levels, a nonlinear and asymmetric pulse response, and noisy writes. **How much of the
ideal e-prop gain survives such devices, and which device parameters are the limit?** [src:
archive/DA_device_plasticity/README.md "Question"]

Motivation: the Prodromakis-group link identified multi-state metal-oxide memristive synapses
(Serb et al., *Nat Commun* 2016 `[cite-TODO]`) as a physical substrate for exactly the plastic
weights this thesis uses, and a device-aware plasticity test as the cheapest way to make that
link quantitative [src: archive/R5_prodromakis_link/README.md "Verdict"]. The broader framing
(memristor ↔ crossbar ↔ in-memory learning, device non-idealities in on-chip learning) is in
`docs/references/memristors_hardware.md` (Shooshtari et al. 2025/2026 review; arXiv 2408.14680
on on-chip learning under device variations).

## 6.2 Device model

`EPropDeviceController` subclasses the ideal e-prop controller; only weight storage and the
write path change. The forward pass, eligibility traces, TD critic, readout credit and feedback
are inherited unchanged [src: archive/DA_device_plasticity/README.md "Model"].

| element | choice |
|---|---|
| plastic weights | input layer (73→512) and readout (512→64) of the old ALIF nets, as in P1; the 512×512 middle layer stays ideal (it is frozen in P1 too) |
| weight map | one device per weight + a fixed mid-scale reference: W = W_r(2g − 1), W_r = max\|W0\| per layer, g ∈ [0, 1] normalised |
| levels | N ∈ {8, 16, 32, 64}; P = N − 1 pulses span the range |
| nonlinear, asymmetric step | exponential saturating LTP/LTD (NeuroSim form `[cite-TODO]`), shape ν (ν = 0 linear); ν = 2 gives a 6.5× first-to-last step ratio, ν = 3 16×, ν = 5 100× |
| update → pulses | n = SR(ΔW / ΔW_step), **stochastic rounding**, open loop (no device read-back) |
| cycle-to-cycle noise | N(0, σ_c2c) per pulse (fraction of range), √\|n\| scaling for n pulses |
| device-to-device | Gmin, Gmax ~ N(nominal, σ_d2d); ν ~ ν·LogNormal(0, 2σ_d2d); fixed per device and seeded per unit |
| initial programming | write-and-verify to the nearest of N levels + residual N(0, σ_prog), default σ_prog = σ_c2c |
| anchor | the e-prop anchor pulls toward the float W0 (a digital reference copy) and is merged into ΔW before pulse conversion |

*Table 6.1 — Device model [src: archive/DA_device_plasticity/README.md "Model"].*

**Naming.** `"<Frozen|e-prop|Anchor> dev L<N> [nl<P>] [s<c2c %>] [d<d2d %>] SNN"`, e.g.
`e-prop dev L16 nl2 s2 d5` = 16 levels, ν = 2, 2 % c2c, 5 % d2d. Devices are seeded by
(net, seed), so `Frozen dev X` and `e-prop dev X` start from **identical programmed weights**.
The device-programmed frozen arm is the matched baseline for each device arm.

**Anchor-only control** (`Anchor dev …`, η = 0): only the anchor term is written. Stochastic
rounding turns the anchor pull into occasional pulses that dither each device toward its float
value. This arm separates device dithering from credit-assigned learning.

**Parameter ranges.** The pilot's ν ∈ {0, 2, 3} and σ_c2c ∈ {0, 2 %, 5 %} span the NeuroSim
benchmark table from near-linear (TaOx/HfOx, EpiRAM) to strongly nonlinear devices (Ag:a-Si,
PCMO); levels 8–64 are at or below reported state counts, the conservative side. NeuroSim's "NL
label" is a monotone function of the same exponential shape parameter but not numerically equal
to ν [src: archive/DA_device_plasticity/README.md "Literature ranges"].

## 6.3 Verification

[src: archive/DA_device_plasticity/README.md "Verification"]

* **14 unit tests** (`tests/test_eprop_device.py`): linear model uniform and reversible;
  for ν > 0 steps shrink monotonically toward the bounds and the first/last ratio equals
  e^{ν(P−1)/P}; state-dependent asymmetry; programming error ≤ half a level; exact continuous
  limit (1e-14); unbiased stochastic rounding; c2c spread ∝ σ√n; name parsing.
* **Ideal limit reproduces ideal e-prop within float tolerance.** In closed loop
  (`e-prop dev Linf w2`), identical action sequences over 1589 decisions and identical outcomes
  (also equal to the P1 CSV rows). In open loop with learning on, the first action mismatch is at
  step 265; a 1-ulp perturbation of ideal e-prop itself diverges at steps 278–291. Bit identity
  beyond a few hundred learning steps is not achievable for any reimplementation.
* **One e-prop update is far below one device level** (vs an L16 step: input-layer median
  7.5e-5 levels, p99 0.038; readout median 1.4e-8). A deterministic write would almost never
  fire, so stochastic rounding is required; learning on a 16-level device becomes rare,
  full-level, unbiased jumps, mostly in the input layer.
* **Programming the pretrained weights alone is already costly.** Actions identical to the
  float frozen net: L64 87.2 %, L32 82.1 %, L16 77.6 %, L8 52.9 %; L16 nl2 s2 d5 72.4 %;
  L8 nl3 s5 d5 53.2 % (400 observations, 3 device draws). The pretrained weights are heavy-tailed
  (layer max ≈ 12–25 × median). For reference, changing only the Bernoulli encoder seed of the
  float net already changes 28–31 % of actions, so action agreement overstates damage; the right
  measure is closed-loop success against the matched device-programmed frozen arm.
* **Defaults unchanged.** The P1 runner's default path produces identical rows before and after
  the change; device code is reached only through names containing `" dev L"`.

**Pilot incident (fixed).** In the first pilot run, a worker spawned before an API change passed
the string `"Frozen"` as the boolean `learn=` argument; a non-empty string is truthy, so the
"Frozen dev" arms actually learned (180/180 episodes row-identical to the e-prop dev arms). The
controller now raises `TypeError` unless `learn` is a bool, the invalid rows are excluded, and
the two Frozen-dev arms were re-run [src: archive/DA_device_plasticity/README.md "Pilot
incident"]. This bug is one of the process lessons in Chapter 10.

## 6.4 Pilot result (1 net × 8 seeds × 30 episodes, dropout 0.20)

**This is a feasibility pilot (n = 8 units per arm, CIs ±7–12 pts), not a test.** The pilot's
`Frozen SNN` and `e-prop SNN` rows are 100 % identical to the P1 rows for the same units, so
the P1 rows can be reused in the powered grid [src: archive/DA_device_plasticity/README.md
"Pilot", "Reproducibility"].

| arm | success | Δ vs float Frozen [95 % CI] | matched baseline | Δ vs matched [95 % CI] |
|---|---|---|---|---|
| Frozen SNN (float) | 21.2 % | — | — | — |
| Frozen dev L16 nl2 s2 d5 | 16.7 % | −4.6 [−15.6, +6.5] | — | — |
| Frozen dev L8 nl3 s5 d5 | 17.1 % | −4.2 [−17.8, +9.5] | — | — |
| e-prop SNN (float) | 26.7 % | +5.4 [−5.1, +15.9] | Frozen (float) | +5.4 [−5.1, +15.9] |
| e-prop dev L64 (linear, noiseless) | 27.9 % | +6.7 [−0.5, +13.8] | Frozen (float) | +6.7 [−0.5, +13.8] |
| **e-prop dev L16 nl2 s2 d5** | 25.4 % | +4.2 [−1.9, +10.3] | Frozen dev L16 | **+8.8 [+0.5, +17.0]** |
| e-prop dev L8 nl3 s5 d5 | 11.2 % | **−10.0 [−16.3, −3.7]** | Frozen dev L8 | −5.8 [−15.8, +4.1] |
| Anchor dev L16 nl2 s2 d5 | 17.1 % | −4.2 [−14.4, +6.0] | Frozen dev L16 | +0.4 [−7.4, +8.2] |

*Table 6.2 — Final pilot table after the corrected Frozen-dev re-run [src:
archive/DA_device_plasticity/README.md "Final pilot table"; pilot_table.md]. The archive's
"gain retained" column is omitted on purpose: the archive itself says these percentages are
unstable at n = 8 and must not be quoted.*

![D-A pilot](../../archive/DA_device_plasticity/fig_da_pilot.png)
*Figure 6.1 — Pulse-response curves, pilot success, weight drift and pulse counts. [src:
archive/DA_device_plasticity/fig_da_pilot.png]*

**Reading (hypothesis-generating only)** [src: archive/DA_device_plasticity/README.md "Reading"]:

* Programming the pretrained weights into realistic 16-level devices costs about 4–5 pts on its
  own (−4.6, not significant).
* *(Superseded by §6.5: at 120 units this is +2.4 [+0.4, +4.5].)* e-prop running on those same devices recovers more than that: +8.8 [+0.5, +17.0] vs the matched
  device-programmed frozen net. If confirmed, on-chip learning would compensate both the fault
  *and* the programming error — an argument for in-memory plastic synapses that needs the
  powered grid.
* The anchor-only control gives +0.4, so stochastic-rounding dither toward W0 does not explain
  the gain (consistent with P1's TD-shuffle control).
* Harsh devices (8 levels, ν = 3, 5 % c2c) break learning: −10.0 vs the float frozen net.
* Ideal-like devices (64 linear levels) keep the ideal gain (+6.7 vs +5.4 on these units).
* On these 8 units the ideal gain is +5.4 pts, below P1's net-0 average over 40 seeds (+7.9):
  the pilot units are not representative enough to estimate retention.

## 6.5 Powered device grid, tier 1

> Run 27–28 Nov 2026 on PC 2 (weekend Track A), 120 units, verified by the lead; numbers from
> `archive/DA_device_plasticity/README.md` "Powered grid tier 1 — result" and
> `grid_t1/grid_t1_analysis.md`. **This result corrects the pilot reading of §6.4** (16 levels).

### 6.5.1 Design (pre-registered in the archive before launch)

[src: archive/DA_device_plasticity/README.md "Proposed powered grid";
WEEKEND_PROMPT_2026-11-28.md §6 Track A]

* **15 arms:** e-prop dev + Frozen dev at L64 / L32 / L16 / L8, linear and noiseless (8 arms);
  L32 nl2 s2 d5, L16 nl2 s2 d5, L8 nl3 s5 d5, e-prop + Frozen dev (6 arms); Anchor dev L16 nl2
  s2 d5 (1 arm).
* P1 protocol (old nets, dropout 0.20); the P1 Frozen / e-prop rows are reused
  (bit-reproducible).
* Seeds 7000–7019 first (60 units, MDE ≈ 3.7 pts) → interim analysis → extend the same resumable
  run to 7020–7039 (120 units, MDE ≈ 2.8 pts, about 28 % of the ideal 10.1-pt gain).
* Pre-check before launch: Frozen-dev arms have learning off (`learn` must be a bool).

### 6.5.2 Pre-registered read-out

* **Gain retained** = (e-prop dev − matched Frozen dev) / (ideal e-prop − Frozen), paired on
  unit means, bootstrap CI over units.
* **Gain significant** = Holm-corrected paired t-test of e-prop dev vs its matched Frozen dev.
* Report the **minimum number of levels** and the **maximum c2c** at which the gain stays
  significant.
* The anchor-only arm must not reproduce the gain; if it does, the device "gain" is dithering,
  not learning.

### 6.5.3 Result

Deviation from the design: the float `Frozen SNN` / `e-prop SNN` rows were re-run on PC 2 instead of
reused, because PC-1 rows are not bit-reproducible on Linux. The ideal gain replicates P1:
**+10.2 [+8.6, +11.8]** (P1: +10.1). Frozen-dev arms were verified not to learn (0 write pulses).

| device | e-prop dev | matched Frozen dev | Δ [95 % CI] | Holm p | gain retained [95 % CI] |
|---|---|---|---|---|---|
| L64 linear | 26.8 % | 19.3 % | +7.5 [+5.8, +9.3] | 1e-13 | 74 % [55, 96] |
| L32 linear | 26.1 % | 15.9 % | +10.3 [+8.4, +12.2] | 6e-18 | **101 % [78, 129]** |
| L16 linear | 22.1 % | 19.8 % | +2.3 [+0.5, +4.1] | 0.028 | 23 % [5, 42] |
| L8 linear | 14.6 % | 31.3 % | −16.7 [−19.8, −13.8] | 3e-18 | negative |
| L32 nl2 s2 d5 | 25.3 % | 16.0 % | +9.3 [+7.1, +11.4] | 5e-13 | **91 % [68, 118]** |
| L16 nl2 s2 d5 | 20.4 % | 18.0 % | +2.4 [+0.4, +4.5] | 0.028 | 24 % [3, 46] |
| L8 nl3 s5 d5 | 7.2 % | 19.9 % | −12.8 [−15.6, −10.1] | 1e-14 | negative |
| Anchor L16 nl2 s2 d5 | (η = 0) | 18.0 % | −1.1 [−3.0, +0.8] | 0.29 (TOST p 6e-5) | ≈ 0 ✓ |

*Figure 6.2: gain retained vs levels [src: archive/DA_device_plasticity/grid_t1/fig_retention.png].*

**Reading.** The learning gain survives realistic devices **at 32 levels** (≈ 5 bits), with
nonlinearity ν = 2, 2 % cycle-to-cycle and 5 % device-to-device variation. At 16 levels the gain
is still statistically significant but only about a quarter survives, and it is also equivalent
to zero within ±5 pts; the pilot's +8.8 (n = 8) overstated it about four-fold. Harsh 8-level devices
break learning. The anchor-only control is equivalent to zero, so the gain is learning, not
dithering. *Exploratory:* realistic L32 has about the same static programming error as linear L16
(0.31 vs 0.28 relative) yet keeps 91 % vs 23 % of the gain, so update resolution, not programming
error, is what limits learning — which points to accumulate-then-write schemes (D26) for 16-level
devices. Device-cost contrasts rest on 3 programmed networks (programming is deterministic per
net); the apparent +13.8 of "Frozen dev L8" comes from one network.

**Tier 2** (one-factor sweeps at L32: nonlinearity, c2c, range, read noise; 60 units) is
recommended only after reading the tier-1 retention curve and is **not** part of this weekend
[src: archive/DA_device_plasticity/README.md "Proposed powered grid"].

### 6.5.4 SNN v2 device run — not started

The R4 D-A row also asks for a device-aware run on SNN v2 under the strongest R4 shift. Since
synaptic e-prop gives no gain on SNN v2 (Chapter 5, §5.3–§5.4), there is no ideal gain to retain
there; this part should be re-scoped (e.g. device-aware ThreshAdapt, whose state is 1,024
threshold offsets rather than synapses) or dropped. `TODO`: decision for the student.

## 6.6 Discussion paragraphs (draft)

**Why it matters for hardware.** The FPGA chapter (9) stores weights digitally at int8; the
device-aware result asks what happens one step further, when plastic weights are analog
conductances. The powered grid shows that a credit-assigned online rule keeps its full gain on realistic
32-level devices but only a quarter of it at 16 levels; the pilot's suggestion that learning also
compensates the programming error did not survive powering (device-cost contrasts are small and
rest on 3 programmed networks).

**Volatile devices as adaptive encoders.** The second Prodromakis link is an
adaptive-threshold delta-modulation encoder built from volatile memristors (Guo, Prodromakis,
Wang et al. 2025 `[cite-TODO]`), structurally the sigma-delta encoder of SNN v2 with a
self-adapting threshold [src: archive/R5_prodromakis_link/README.md]. Its software analogue is an
arm of S4′ (Chapter 5 §5.5.3: equivalent accuracy, 28–40 % fewer input events).

**Honest scope.** The model is a behavioural device model (NeuroSim-style), not a circuit or
physics simulation; read noise and IR drop are not modelled in the pilot; the plastic layers are
those of the old networks.
