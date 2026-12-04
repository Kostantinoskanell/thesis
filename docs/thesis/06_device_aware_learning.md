# Chapter 6 — Device-aware learning: does on-chip e-prop survive memristive synapses?

> Status: **draft** for §6.1–§6.4 (pilot) and **§6.5 powered grid (120 units, 2026-11-28,
> verified)**. §6.5 corrects the pilot's 16-level reading. Pilot numbers copied from `archive/DA_device_plasticity/README.md` and
> `pilot_table.md`, and recomputed from `episodes_pilot.csv` (unit means, paired Δ) on
> 2026-11-27. Grid numbers from the same README ("Powered grid tier 1 — result") and
> `grid_t1/grid_t1_analysis.md`. §6.5.5 (accumulate-then-write, D-A2) filled 2026-12-04 from the
> verified W2 archive; its θ = 1 amendment (amendment 2) was added on 2026-12-04 from `archive/DA2_accumulate_write/amend2/README.md`. W2 also added a
> net-as-unit re-analysis of the noiseless tier-1 arms and a pulse-count erratum (§6.5.3). §6.6 links to
> the walker results of Chapter 7 §7.9–§7.10 (L9b, L9c).
>
> Citation note (updated 2026-12-03): of the device-model references cited in the archive, two are
> now in `docs/references/`: NeuroSim, in its current version V1.5 (Read et al. 2025,
> `memristors_hardware.md`; the archive cites the 2018 TCAD paper and the 2019 V3.0 benchmark
> table, which are not yet listed), and Guo, Prodromakis, Wang et al. 2025
> (`neuromorphic_robotics.md`). Serb et al. 2016, Burr et al. 2015, Gokmen & Vlasov 2016, Gupta et
> al. 2015, Alibart et al. 2012 and Luo, Peng & Yu 2019 are still `[cite-TODO]` and must be added and
> verified before the chapter is final. Demirag et al. 2021 and Rasch et al. 2024, used in §6.5.5
> and §6.6, are listed.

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

[src: archive/DA_device_plasticity/README.md "Powered grid design"; WEEKEND_PROMPT_2026-11-28.md §6
Track A]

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

| device | e-prop dev | matched Frozen dev | Δ [95 % CI] | Holm p | TOST ±5 p | gain retained [95 % CI] | rel. programming error L0 / L2 |
|---|---|---|---|---|---|---|---|
| L64 linear | 26.8 % | 19.3 % | +7.5 [+5.8, +9.3] | 1e-13 | 1 | 74 % [55, 96] | 0.07 / 0.12 |
| L32 linear | 26.1 % | 15.9 % | +10.3 [+8.4, +12.2] | 6e-18 | 1 | **101 % [78, 129]** | 0.13 / 0.25 |
| L16 linear | 22.1 % | 19.8 % | +2.3 [+0.5, +4.1] | 0.028 | 0.002 | 23 % [5, 42] | 0.28 / 0.54 |
| L8 linear | 14.6 % | 31.3 % | −16.7 [−19.8, −13.8] | 3e-18 | 1 | negative | 0.63 / 1.37 |
| L32 nl2 s2 d5 | 25.3 % | 16.0 % | +9.3 [+7.1, +11.4] | 5e-13 | 1 | **91 % [68, 118]** | 0.31 / 0.58 |
| L16 nl2 s2 d5 | 20.4 % | 18.0 % | +2.4 [+0.4, +4.5] | 0.028 | 0.010 | 24 % [3, 46] | 0.40 / 0.75 |
| L8 nl3 s5 d5 | 7.2 % | 19.9 % | −12.8 [−15.6, −10.1] | 1e-14 | 1 | negative | 0.95 / 1.90 |
| Anchor L16 nl2 s2 d5 (η = 0) | 16.9 % | 18.0 % | −1.1 [−3.0, +0.8] | 0.29 | 6e-5 | −10 % (≈ 0) | — |

*Table 6.3 — Tier-1 grid, 120 paired units per contrast (3 nets × seeds 7000–7039 × 30 episodes,
61,200 episodes, PC 2). Float references: Frozen SNN 17.5 %, e-prop SNN 27.7 %. MDE80 2.5–4.4 pts
per contrast [src: archive/DA_device_plasticity/README.md "Powered grid tier 1 — result"]. **W2 caveat:**
the noiseless (linear) rows have n_eff = 3 programmed nets, so their CIs and p-values are too narrow;
see the net-as-unit re-analysis below.*

![D-A grid tier 1](../../archive/DA_device_plasticity/grid_t1/fig_retention.png)
*Figure 6.2 — Gain retained vs levels [src: archive/DA_device_plasticity/grid_t1/fig_retention.png].*

**Reading.** The learning gain survives realistic devices **at 32 levels** (≈ 5 bits), with
nonlinearity ν = 2, 2 % cycle-to-cycle and 5 % device-to-device variation. At 16 levels the gain
is still statistically significant but only about a quarter survives, and it is also equivalent
to zero within ±5 pts; the pilot's +8.8 (n = 8) overstated it about four-fold. Harsh 8-level devices
break learning. The anchor-only control is equivalent to zero, so the gain is learning, not
dithering. *Exploratory:* realistic L32 has about the same static programming error as linear L16
(0.31 vs 0.28 relative) yet keeps 91 % vs 23 % of the gain, so update resolution, not programming
error, is what limits learning — which points to accumulate-then-write schemes (D26) for 16-level
devices (tested pre-registered in W2, §6.5.5: the buffer restores 95 % at realistic L16). Device-cost contrasts rest on 3 programmed networks (programming is deterministic per
net); the apparent +13.8 of "Frozen dev L8" over the float Frozen net (*derived*: 31.3 − 17.5) comes
from net 2 alone (+34.3; nets 0/1 −0.9, +8.1), which also inflates the L8 "vs matched" deficit
(against the float Frozen net, e-prop dev L8 is −2.7 / −5.0 / −1.0 per net). Likewise, L32 linear is
driven by nets 1–2 (+14.3, +13.8; net 0 +2.8). *Also exploratory:* one unit learns with ≈ 1–1.7×10⁶
write pulses per plastic layer per 30 episodes (≈ 25–45 per synapse) — the number a device write-energy
or endurance estimate would start from. *(Erratum, W2: the archive's original figure, ≈ 2×10⁷, summed a
cumulative counter and was ≈ 16× too high; no success result is affected.)* [src:
archive/DA_device_plasticity/README.md "Exploratory observations" item 4 and its erratum;
docs/debug-log/2026-12-03_da-tier1-cumulative-pulse-counter.md].

**W2 re-analysis with the programmed net as the unit** (n = 3, df 2) [src:
archive/BL_deadlock_baselines/README.md §6; archive/DA_device_plasticity/README.md header notes]. The
noiseless (linear) arms are deterministic per net, so their 120-unit CIs overstate the certainty. At
n = 3 the ideal e-prop gain survives (p 0.01), as do "L64 linear e-prop dev > Frozen dev" (p 0.02) and
"e-prop dev L32/L16 linear > the float Frozen net" (p 0.031 / 0.015). **"L32 linear keeps 101 %" does
not** (per net 30 / 117 / 149 %, p 0.11), nor do "L16 linear +2.3" (p 0.33) and "L8 linear breaks
learning" (p 0.23). The realistic arms seed programming noise and d2d per unit (120 instances) and are
unaffected; realistic L32 is sign-consistent across nets (+4.6 / +12.8 / +10.4) and realistic L16 +2.4
survives at df 2 (p 0.012). **The "32 levels keep the gain" conclusion therefore rests on the realistic
L32 arm (91 %).** The audit also found that programming error alone breaks frozen-net standstill
deadlocks (Frozen dev L16 − Frozen float timeouts −8.0 / −16.9 / −9.8 per net), so the matched
Frozen-dev baselines already have fewer deadlocks than the float frozen net (Chapter 5 §5.6.1).

**Tier 2** (one-factor sweeps at L32: nonlinearity, c2c, range, read noise; 60 units) was designed
but **not** launched [src: archive/DA_device_plasticity/README.md "Powered grid design"]. Consequence
for the claims above: the maximum c2c at which the gain survives — one of the pre-registered
read-outs — is **not** answered by tier 1 (c2c was varied only jointly with levels, nonlinearity and
d2d), and read noise was never on.

### 6.5.4 SNN v2 device run — not started

The R4 D-A row also asks for a device-aware run on SNN v2 under the strongest R4 shift. Since
synaptic e-prop gives no gain on SNN v2 (Chapter 5, §5.3–§5.4), there is no ideal gain to retain
there; this part should be re-scoped (e.g. device-aware ThreshAdapt, whose state is 1,024
threshold offsets rather than synapses) or dropped. `TODO`: decision for the student.

### 6.5.5 Accumulate-then-write at 16 and 8 levels (D-A2)

> W2, PC 2, 3 Dec 2026; pre-registration sha `e5825d60…` frozen before any screening or evaluation
> episode, amendment 1 `a4105fe3…` written before its runs (post-hoc-motivated, secondary); 120 paired
> units per arm (P1 protocol: old nets 0–2 × seeds 7000–7039 × 30 episodes, dropout 0.20); the lead
> recomputed the primary contrasts from the raw CSVs and viewed the replay GIFs [src:
> archive/DA2_accumulate_write/README.md; archive/W2_session_2026-12-03/README.md entry 3 Dec 22:35].

**Mechanism.** The anchored e-prop update, in units of the nominal device step, is stochastically
rounded into a per-synapse **12-bit** digital buffer (width chosen on screening seeds by a pre-registered
error rule); when |acc| ≥ ½ step the device receives round-to-nearest pulses and the nominal amount is
subtracted (open loop, no read-back, as in Demirag et al. 2021). Devices, programming and RNG streams are
identical to tier 1, so tier 1's Frozen-dev arms are the matched baselines [src: same "Design"].

| arm | success | Δ vs matched Frozen dev [95 % CI] | Holm p | gain retained [95 % CI] | tier-1 SR retained | buffer − SR [95 % CI] | verdict |
|---|---|---|---|---|---|---|---|
| A1 L16 nl2 s2 d5 (realistic) | 27.6 % | **+9.7 [+7.5, +11.8]** | 4e-14 | **95 % [70, 125]** | 24 % [3, 46] | +7.2 [+5.2, +9.2] | **FULL recovery** (TOST vs ideal p 0.001) |
| A2 L8 nl3 s5 d5 (harsh) | 22.6 % | +2.7 [−0.3, +5.6] | 0.083 | 26 % [−4, 56] | −125 % [−163, −95] | +15.4 [+13.6, +17.2] | better than SR; gain vs frozen device n.s. |
| A3 L16 linear (noiseless) | 28.0 % | +8.3 [+6.5, +10.1] | 2e-14 | 81 % [60, 109] | 23 % [5, 42] | +6.0 [+4.1, +7.8] | FULL recovery as pre-registered, but n_eff = 3 (below) |
| A4 anchor-only L16 realistic (η = 0) | — | +0.7 [−1.5, +2.8] | p 0.53 | — | — | — | ≈ 0 (TOST p 9e-5): no gain without TD credit |

*Table 6.4 — D-A2 [src: archive/DA2_accumulate_write/README.md "Results", §6]. Ideal gain on these units
+10.2 [+8.5, +11.9]; matched baselines Frozen dev 18.0 % (A1), 19.9 % (A2), 19.7 % (A3). Power: MDE80
2.6–4.3 pts per contrast.*

* **16 levels are rescued.** With the buffer, realistic 16-level devices keep the whole ideal gain
  (TOST-equivalent to it within ±5); per-update stochastic rounding kept a quarter. The static
  programming error is identical in the SR and buffered arms, so this confirms tier 1's exploratory
  reading: the 16-level limit was the per-update write resolution, not the level count.
  *Exploratory:* A1 − ideal float e-prop = −0.1 [−2.2, +2.1].
* **8 levels stay weak.** The buffer moves harsh 8-level devices from −125 % to 26 % of the gain, but the
  gain over the matched frozen device is not significant. *Exploratory:* A2 − Frozen float = +5.1
  [+3.3, +6.9], partly because the matched baseline itself sits 2.4 pts above the float frozen net.
* **Not deadlock escape** (secondary outcome split, requested after the audit, §5.6.1): A1's +9.7 comes
  from fewer static collisions (−10.1 [−12.3, −7.8]) and falls (−3.5 [−4.6, −2.4]); its timeouts *rise*
  (+2.0 [+0.4, +3.6]). A1 is consistent across the three nets (+10.2 / +8.8 / +10.0; net-level mean +9.7
  [+7.9, +11.5], df 2).
* **The linear arm is weaker evidence than its table row.** A3's programming is deterministic per net,
  so n_eff = 3; with net as the unit its gain is **not significant** (+8.3 [−2.3, +18.8]), and its flat
  learning curve (DiD −1.8) plus its write traffic suggest part of it may be dither between two adjacent
  levels rather than learning [src: same "Per-net view"].
* **Cost.** 12 bit/synapse = 0.84 Mbit (103 KiB, ≈ 23 BRAM36) for the 70,144 plastic synapses of the
  old net (0.67 Mbit ≈ 18 BRAM36 for SNN v2's 55,808) — 3× the bits of the 4-bit device weight it
  serves, which erodes the density argument for 16-level devices; 32-level devices without a buffer are
  the cheaper route where available [src: same "Write traffic and buffer cost"].
* **Write ping-pong (found after the evaluation).** With θ = ½ step and nominal carry, the residual after
  a write sits at the opposite threshold, and sign-alternating updates make most writes immediate
  reversals (87.5–99 % on a screening unit). Write traffic per unit: realistic L16 3× the SR arm
  (3.95×10⁶ vs 1.26×10⁶ pulses on the input layer), linear L16 235× (3.15×10⁸). A strict ">" threshold
  (amendment 1, A5/A6, 120 units each) keeps the gain (88 % [63, 118] and 89 % [68, 116], each
  TOST-equivalent to its "≥" twin) but cuts the traffic by only 7–24 %. [src: same "Headline", §6].
* **θ = 1-step hysteresis (amendment 2, pre-registered sha `1177095b…`, 120 units per arm).** The verdict is
  **"ping-pong was helping"**. Realistic L16 with θ = 1 keeps only **38 % [16, 61]** of the gain (+3.8
  [+1.7, +5.9] vs the matched frozen device), significantly below the ½-step buffer (−5.8 [−7.7, −4.0],
  p 2e-8; not TOST-equivalent). Its write traffic is 0.27× the ½-step buffer's. Adding read-back
  write-verify gives 54 % [32, 81]. On harsh L8, θ = 1 breaks learning: −10.8 [−13.8, −7.9] vs the frozen
  device (−106 %). Over 30 episodes, 86 % of θ = 1 writes still reverse the previous write (89 % at ½ step),
  so hysteresis makes writes rarer but does not remove the ping-pong. The earlier one-unit screening
  observation does not hold. Exploratory: across arms, gain retained tracks write count (SR 24 %, θ = 1 38 %,
  θ = 1 + verify 54 %, ½ step 95 %). Amendment 3 then tested this dither reading directly, and **it does not hold**
  [src: archive/DA2_accumulate_write/amend3/README.md; lock `8ab5fecf…`, 120 units]:
  * learning-free ±1 dither at A1's extra write rate, added to θ = 1, *lowers* success (−6.2 [−7.8, −4.6] vs θ = 1, below the frozen device);
  * delaying reversing writes by up to 50 decisions removes 37 % of the ½-step traffic, and the result stays TOST-equivalent to the ½-step buffer (86 % retained; −0.9 [−2.9, +1.0]).

  Both pre-registered verdicts are formally inconclusive: the traffic cut missed the 0.5 target, and there was no "hurts" category. The exploratory reading is that the ½-step buffer works because credited updates reach the device promptly, not because of dither.

**Hardware guidance (D26 outcome).** ≥ 32 levels without a buffer, or 16 levels plus a 12-bit buffer
at the ½-step threshold, which costs about 3× SR write traffic. Hysteresis is **not** recommended (amendment 2), and learning-free write dither must not be added (amendment 3). A 50-decision cancel window saves about a third of the writes at no detectable cost.
Where endurance or write energy binds, prefer ≥ 32 levels with plain SR. The reference-offset sensitivity (D26 (d)) is still open
[src: docs/references/sota_decisions.md D26 "Outcome 2026-12-03"].

## 6.6 Discussion paragraphs (draft)

**Why it matters for hardware.** The FPGA chapter (9) stores weights digitally at int8; the
device-aware result asks what happens one step further, when plastic weights are analog
conductances. The powered grid shows that a credit-assigned online rule keeps its full gain on realistic
32-level devices but only a quarter of it at 16 levels when every update is written as a stochastically
rounded pulse; a 12-bit accumulate-then-write buffer restores the 16-level gain (95 % [70, 125]) at the
price of 12 extra bits per synapse and, with a ½-step threshold, 3× the write traffic (§6.5.5). Harsh
8-level devices stay weak either way. The pilot's suggestion that learning also compensates the
programming error did not survive powering (device-cost contrasts are small and rest on 3 programmed
networks).

**Inference vs learning on the same devices.** The walker of Chapter 7 gives the complementary
data point for *frozen* weights programmed into the same device model: as distilled, it needs ≥ 64
levels (16 levels: 69.0 % held-out falls), and only device-aware fine-tuning for the target level
count brings 16-level programming down to 7.4 % falls (16.4 % with 2 % write noise and 5 % d2d), still
not float-equivalent [src: archive/L9_mujoco_spiking_walker/README.md §5b;
archive/L9b_walker_followups/README.md §3]. In W2, PPO with a fresh simulated noisy chip in every rollout
brought noisy 16-level falls to 3.0 %, write-verify with 3 retries made a 32-level-tuned walker
equivalent to noise-free programming, and on-chip gradient adaptation through 16-level devices bought
no more than write-verify (exploratory) — the inference-side echo of this chapter's "≥ 32 levels, or
buffer the updates" [src: archive/L9c_device_walker/README.md TL;DR; Chapter 7 §7.10.1]. So the precision a crossbar must offer depends on the
network and on whether the weights are learned on-chip or merely stored; the two numbers are from
different networks and tasks and must not be merged into one "levels needed" figure. Chapter 10
§10.4 discusses both in the compute-in-memory context.

**Volatile devices as adaptive encoders.** The second Prodromakis link is an
adaptive-threshold delta-modulation encoder built from volatile memristors (Guo, Prodromakis,
Wang et al. 2025; `neuromorphic_robotics.md`), structurally the sigma-delta encoder of SNN v2 with a
self-adapting threshold [src: archive/R5_prodromakis_link/README.md]. Its software analogue is an
arm of S4′ (Chapter 5 §5.5.3: TOST-equivalent accuracy on lidar_yaw and sensor bias, inconclusive on
the trained faults (−2.2 [−5.8, +1.3], TOST p 0.068), 28–40 % fewer input events).

**Honest scope.** The model is a behavioural device model (NeuroSim-style), not a circuit or
physics simulation. Read noise was off in the pilot and in tier 1; IR drop, conductance drift,
retention and endurance are not modelled; the mid-scale reference conductance is assumed exact,
although reference precision is a first-order issue in real arrays (Rasch et al. 2024)
[src: docs/references/memristors_hardware.md "R6 sweep"]. Write-and-verify is used only for the
initial programming, never inside the online loop (where it would be far costlier); the D-A2 buffer is
open loop (no read-back), and drift/refresh are not modelled. The plastic
layers are those of the old networks, under one fault (dropout 0.20); no device run exists on SNN v2
(§6.5.4).
