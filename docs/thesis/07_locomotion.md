# Chapter 7 — A spiking locomotion policy for the Go2

> Status: **draft (results prose)**. Numbers copied from the cited archives and rechecked
> against their tables on 2026-11-27 (§7.1–§7.7) and 2026-12-03 (§7.8–§7.9). **Every Isaac-Lab
> L-track result (§7.2–§7.6) is from one training seed per configuration**, except the T = 1 carry
> replicate in L8 (§7.5); this is flagged at every claim. L-A arm selection used the same 17-episode
> test that reports the results, so L-A numbers are optimistic. The weekend MuJoCo port (L9, §7.8;
> Isaac Lab is not installable on the weekend PC) and its follow-ups (L9b, §7.9) supply 3-seed,
> held-out, pre-registered results. §7.10 holds `TODO(W2)` slots for the device-walker study (L9c)
> and the full-stack run (L-C), both in progress on 3 Dec 2026.

## 7.1 Question (HL)

Can the walking policy itself be spiking, and is it then cheaper than the MLP it replaces?
R4 sharpened this into the L-A hypothesis: a rhythm prior (CPG) plus a spiking residual policy
makes the walker (i) sparse enough to beat the int8 MLP on compute energy at T ≥ 2, and (ii) not
worse in mechanical cost of transport. Pre-registered L-A criteria: **walks 5/5 commands,
compute energy < int8 MLP at T ≥ 2, CoT ≤ 0.18** [src: archive/R4_experiment_design/README.md §2,
§5].

The L-track runs closed loop in Isaac Lab / PhysX; MuJoCo is used only for kinematic replay
videos of the recorded trajectories (the Isaac RTX renderer does not start on the WSL machine)
[src: archive/L8_temporal_shrink/README.md §1].

## 7.2 Direct PPO of a spiking actor fails — and why that was hidden

A PopSAN actor (population-coded input, LIF hidden layers, population decoder; Tang et al.
2020) with an MLP critic was trained with PPO in Isaac Lab (L3). It plateaued at reward ≈ 8
against the MLP's 36.25 [src: ROADMAP.md rows L1, L3]. For a while this was read as a capacity
ceiling. Rendering a rollout showed otherwise: the base collapsed from 0.40 m to ≈ 0.11 m within
≈ 0.5 s and stayed there, mean |vx| ≈ 0.02 m/s, 0.49 m travelled in 20 s — a **belly-flop local
optimum** that collected alive/orientation reward without walking [src:
archive/L4_gait_check/README.md "Finding"; docs/references/sota_decisions.md D12/D13 correction].
Anti-crouch shaping raised the base to 0.24 m, after which the policy found a second stationary
optimum (standing still), even with 4× velocity reward and more entropy [src:
archive/L4_gait_check/README.md "RESOLUTION"].

![belly-flop](../../archive/L4_gait_check/walk_crouch.gif)
*Figure 7.1 — The "reward ≈ 8" policy, replayed: it does not walk. [src:
archive/L4_gait_check/walk_crouch.gif]*

This is consistent with the literature: direct PPO of a spiking quadruped actor has been done
(Jiang et al. 2023, A1) with multi-stage temporal shrinking and auxiliary losses over ~1.5M
iterations, and teacher-guided spiking RL is mainstream (ES-Parkour 2025; Van den Berghe et al.
NeurIPS 2025, who report that early crashes prevent membrane warm-up) [src:
docs/references/sota_review_2026-11.md §4]. We claim no novelty for a spiking Go2 walker per se.

## 7.3 Distillation + DAgger walks

Behaviour cloning of the walking MLP teacher (128k pairs) produced a walking spiking policy;
DAgger under held forward commands (153.6k student-state / teacher-label pairs) made it robust to
sustained commands. After two teacher fixes driven by watching the videos — a taller stance
(base-height reward, target 0.30 m) and a `feet_slide` penalty of −0.1 against a dragging rear
leg — the final dense walker (T = 8) ran 3/3 × 1000 steps with 0 falls, base height 0.338 m,
vx 0.523 (err 0.041) [src: archive/L4_gait_check/README.md "RESOLUTION", "UPRIGHT FIX",
"DRAGGING REAR LEG FIX"]. A first `feet_slide` weight of −1.0 froze the gait entirely (path
0.61 m in 20 s), an example of over-strong shaping [src: same].

*Erratum:* the L4/L5 "path ≈ 19–20.5 m" figures are double-counted (the trajectory dump includes
a ≈ 10 m jump back to the spawn point); the true distance is ≈ 10.5 m per 20 s episode. Walking
verdicts are unaffected [src: archive/L8_temporal_shrink/README.md TL;DR; archive/L5_energy/README.md erratum].

![spiking walker](../../archive/L4_gait_check/dagger_walk_forward_v3.gif)
*Figure 7.2 — Final DAgger-distilled spiking walker (T = 8). [src: archive/L4_gait_check/]*

## 7.4 Plasticity on the gait destabilises it

On the walking DAgger-distilled policy, under low friction (0.06) and a sustained vx = 0.3
command, the frozen walker had 0/6 falls (return ≈ 7.6). R-STDP (TD third factor, elastic
anchor) made it worse in every setting tried: at η = 0.01 readout-only, falls at episode lengths
73 and 852; at the gentlest η = 0.003 with anchor 0.02, episodes 1–2 held and episodes 3–6 all
collapsed (length 85) [src: archive/L4_gait_check/rstdp_terrain_result.md]. This is a
small-n result (6 episodes per setting), reported as a qualitative negative.

*Note on a number in circulation:* the repository front page quotes "fall rate rises 25 % → 53 %"
for R-STDP on the gait. That figure comes from the first L4 cut (D13) on the **non-walking**
PPO policy, which D13 itself later marks as ill-posed and uninformative [src:
docs/references/sota_decisions.md D13; README.md "L — locomotion layer"]. The thesis should cite
the walking-substrate result above, not the 25 → 53 % figure.

## 7.5 Energy and temporal shrinking (L5, L8)

**L5 (arithmetic-only, fp32, 45 nm).** The dense distilled walker fired at 62.7 % and cost
328.9 nJ vs 186.1 nJ for the MLP (0.57×, costlier). A firing-rate penalty plus T = 5 reached
178.1 nJ (1.04× cheaper) on the first teacher and 181.0 nJ (1.03×) on the final v3 teacher; T = 4
broke walking [src: archive/L5_energy/README.md].

**L8 (temporal shrinking with and without carried membrane state).** Same data and recipe, only
T and the carry flag change; one training seed per configuration plus a seed-1 replicate of the
T = 1 carry walkers [src: archive/L8_temporal_shrink/README.md].

* On the forward test (held vx = 0.5, 3 × 20 s), reset walkers walk down to T = 2, and carry
  walkers down to T = 1 (0/3 falls, 0.356 m, vx 0.532). T = 1 with reset falls 2/3.
* On a 5-command test (fwd 0.5, fwd 1.0, diagonal, arc, backward), only the T = 8 reset walker
  matches the MLP (0/5 falls). With carry, T = 3 and T = 2 pass all five; T = 1 + carry falls in
  1–2 of 5. **The robust floor is T = 2–3 with carry.**
* Energy flips with the accounting (Chapter 8): under v1 (fp32 arithmetic only) T = 1 + carry is
  4.0× cheaper than the MLP; under v2 (int8, weights in SRAM) every dense walker at T ≥ 2 is
  3–12× more expensive than the int8 MLP. Only the sparse T = 1 + carry walker (λ = 0.1 on hidden
  and encoder firing) crosses break-even: **79.2 nJ vs 127.4 nJ for the int8 MLP (1.61×)**, and
  1.50× vs a 1-bit QNN twin; the seed-1 replicate gives 79.4 nJ (1.60×). Its command-set
  robustness differs by seed (1/5 vs 0/5 falls): **the energy claim replicates; the robustness
  claim at T = 1 does not**.
* Robot level: every walking spiking gait draws more joint power than the MLP (13.2–18.2 W vs
  11.8 W; mechanical CoT 0.18–0.22 vs 0.15).

[src: archive/L8_temporal_shrink/README.md TL;DR, §3, §4, §4b, §5]

![energy and quality vs T](../../archive/L8_temporal_shrink/energy_quality_vs_T.gif)
*Figure 7.3 — L8: compute energy and walking quality vs T. [src: archive/L8_temporal_shrink/]*

## 7.6 L-A: CPG + spiking residual walker (one seed)

### 7.6.1 Design

[src: archive/LA_cpg_residual/README.md §2]

* **CPG prior:** a master phase and four trot-locked leg oscillators; each joint's nominal target
  is a K = 3 Fourier series in its leg phase with coefficients linear in command features (588
  coefficients), fitted by least squares to the MLP teacher's gait (230k samples). The rhythm
  explains **65 %** of the teacher's action variance. Sensory phase feedback (Kuramoto-type,
  k_fb = 4 rad/s) entrains the oscillator to the measured gait phase. CPG cost: 2.16 nJ per step.
* **Residual policy:** the L8 recipe (PopSAN, 3 × 128 LIF, carried state), 50 inputs (48-d
  proprioception + sin/cos φ), 17 outputs (12 residual joint targets, frequency modulation, 4
  per-leg amplitudes). Firing penalty λ.
* **Controls:** MLP + CPG (separates "CPG" from "spiking") and **no-CPG on the same data** (the
  unchanged L8 recipe trained on the same teacher-labelled states; separates "CPG" from "more /
  broader data").
* **Walk test:** batched, 17 episodes per policy (fwd 0.5 × 5; fwd 1.0, diagonal, arc, back
  −0.4 × 3 each); "walks 5/5" = every replicate of every command survives. Energy: L8's
  E1-v2 accounting (int8 weights, weights in SRAM, neuron state in registers), CPG cost included;
  int8 MLP teacher = 127.4 nJ.

### 7.6.2 Results

| policy | T | cmds | falls | fwd CoT (batched) | E (nJ) | int8-MLP / policy |
|---|---|---|---|---|---|---|
| MLP teacher | – | 5/5 | 0/17 | 0.169 | 127.4 | 1.00× |
| MLP + CPG, feedback | – | 5/5 | 0/17 | 0.200 | 133.5 | 0.95× |
| **CPG + SNN, fb, λ 0.3** | 3 | **5/5** | **0/17** | 0.211 | **152.9** | **0.83×** |
| CPG + SNN, fb, λ 0.3 | 2 | 3/5 | 3/17 | 0.220 | 115.1 | 1.11× |
| no CPG, same data, λ 0.3 | 3 | 5/5 | 0/17 | 0.240 | 112.0 | 1.14× |
| **no CPG, same data, λ 0.3** | 2 | **5/5** | **0/17** | 0.274 | **80.0** | **1.59×** |
| L8 t2_carry (reference) | 2 | 4/5 | 2/17 | 0.206 | 450.1 | 0.28× |

*Table 7.1 — Selected rows of the final batched walk test [src: archive/LA_cpg_residual/README.md
§4.1; results_table.md].*

| | MLP | CPG + SNN T3 λ0.3 | CPG + SNN T2 λ0.3 | no-CPG T2 λ0.3 |
|---|---|---|---|---|
| L8 single-env forward test: CoT | **0.154** | **0.179** | 0.186 | 0.236 |
| batched fwd 0.5, 5 replicates: CoT | 0.169 / 0.186 (anchor) | 0.211 | 0.220 | 0.274 |
| action jitter (batched) | 0.162 | 0.206 | 0.229 | 0.266 |

*Table 7.2 — Cost of transport and jitter [src: archive/LA_cpg_residual/README.md TL;DR].*

**Verdict against the pre-registered criteria — no arm meets all three** [src:
archive/LA_cpg_residual/README.md TL;DR]:

| criterion | CPG + SNN T3 λ0.3 | CPG + SNN T2 λ0.3 | no-CPG T2 λ0.3 (control) |
|---|---|---|---|
| walks 5/5 (all 17 episodes) | yes | no (3 falls) | yes |
| energy < int8 MLP at T ≥ 2 | no (152.9 nJ) | yes (115.1) | yes (80.0) |
| CoT ≤ 0.18 | borderline (0.179 single-env; 0.211 batched) | no | no |

**HL(i), energy: not supported for the CPG.** The no-CPG control on the same data reaches
80.0 nJ (1.59× cheaper than the int8 MLP) with 0/17 falls; the energy win comes from the broader
DAgger data plus the strong λ = 0.3 sparsity penalty, not from the rhythm prior. At matched λ
the CPG version costs more, because its 500-wide encoder and 170 outputs (vs 480 and 120) fire
constantly on the phase inputs (λ = 0.3, T = 3: 31.5k vs 24.1k SynOps). Offline, CPG and no-CPG
students reproduce the teacher's joint targets equally well (MSE 0.061 vs 0.060); the residual
(35 % of the variance) is the part that demands precision, so the prior does not lower the
precision demand that forces dense firing [src: archive/LA_cpg_residual/README.md TL;DR, §4.3].

**HL(ii), CoT: partly supported.** At matched sparsity the rhythm prior lowers jitter and CoT
(single-env 0.179–0.186 vs 0.219–0.236), but no spiking walker reaches the MLP's 0.154; there is
an energy ↔ CoT trade-off between the two best spiking walkers (153 nJ / CoT 0.179 vs 80 nJ /
CoT 0.236 single-env) [src: archive/LA_cpg_residual/README.md §5].

**What the CPG did buy:** a low-dimensional per-leg handle (amplitudes α_l, frequency df) at no
robustness cost with an MLP residual — the handle L-B weak-leg adaptation needs. Sensory phase
feedback was necessary: it cut falls from 5/17 to 1/17 for the same network [src:
archive/LA_cpg_residual/README.md TL;DR, §4.2].

![L-A energy vs CoT](../../archive/LA_cpg_residual/fig_energy_cot.png)
*Figure 7.4 — Compute energy vs CoT and falls. [src: archive/LA_cpg_residual/]*

![forward walk](../../archive/LA_cpg_residual/walk_fwd_0.gif)
*Figure 7.5 — Forward 0.5 m/s: MLP teacher | CPG + SNN T3 λ0.3 | CPG + SNN T2 λ0.3 (MuJoCo
kinematic replay). All stand at 0.33–0.36 m and step with all four legs. [src:
archive/LA_cpg_residual/README.md §4.4]*

### 7.6.3 Caveats (copied in substance from the archive)

[src: archive/LA_cpg_residual/README.md §5 item 4; WEEKEND_PROMPT_2026-11-28.md §3]

* **One training seed per arm.** Differences of 0–3 falls out of 17 are probably within
  seed-to-seed noise.
* **Arms were selected on the same 17-episode test** that reports them → optimistic.
* Single-env CoT numbers are one episode each; flat ground; Play task (no noise or pushes) at test.
* Energy is analytical; int8 deployment was not closed-loop verified.
* DAgger rounds were collected with CPG students in the loop, which favours the CPG arms (so the
  no-CPG control's win is, if anything, conservative).

## 7.7 Robot-level perspective

The controller's compute energy (≤ 1.6 µJ per step × 50 Hz ≈ 0.08 mW) is about five orders of
magnitude below the motor power, and the jitter-induced extra joint power (~2–5 W) is ~10⁵× the
compute saving (~50 nJ × 50 Hz ≈ 2.5 µW) [src: archive/L8_temporal_shrink/README.md §5 item 4;
archive/LA_cpg_residual/README.md §5 item 2]. On a Go2, compute energy is a chip argument, not a
battery-life argument; a spiking walker must not raise CoT. Every nJ number in this chapter
should therefore be read next to its CoT.

## 7.8 The spiking walker in the navigator's simulator (L9, MuJoCo)

> Weekend Track E′ (27–28 Nov 2026, PC 2), verified by the lead (falls, tracking deltas and the
> L-B result recomputed from the per-episode files; gait checked in frame strips). Isaac Lab was
> not available, so the Isaac items of the original plan (L-A seeds 1–2 in Isaac) were replaced by
> a MuJoCo port that answers the same questions [src: archive/L9_mujoco_spiking_walker/README.md].

**Set-up.** DAgger distillation from the Playground-trained MLP walker (the navigator's own
locomotion layer) in MuJoCo; six pre-registered arms × 3 training seeds (MLP student, T2 + carry
λ0.015, sparse T1 + carry, no-CPG T2 λ0.3, CPG + SNN T2/T3 λ0.3); selection on a selection set
only, then a held-out set of 140 episodes (new seeds, 6 unseen commands, 10 command-switching
episodes). Pre-registration sha `c2e88200…` (before any held-out episode), choice lock `6502d640…`.

**Held-out results (3 seeds × 140 episodes).**
* **Chosen walker `t2c_sp` (no-CPG T2 λ0.3): 0/420 falls**, height 0.30 m, all feet step (~2 Hz),
  **26.3 nJ per step at int8** (L8/L-A E1-v2 accounting, unchanged) vs 127.4 nJ for an int8 MLP of
  the student's size and 1143 nJ for the int8 teacher. Tracking is worse than the teacher:
  planar error +0.046 m/s [+0.041, +0.051] (teacher 0.083), so the energy margin is at unequal
  quality. The MLP student is equivalent to the teacher on every metric, so the gap comes from the
  rate code, not the data.
* **CPG + SNN arms** give the lowest-power gait (CoT −0.34 [−0.39, −0.29] vs teacher) but more falls
  (24/420, 20/420, mostly at 1.0 m/s) and 2.3× the compute energy of the matched no-CPG arm —
  replicating L-A in a second simulator: the CPG smooths the gait, sparsity gives the energy win.
* **Fixed point:** int8 and int6 are TOST-equivalent to float; int4 per tensor breaks it (+21.9 pts
  falls). **Memristive programming:** 64 levels fine; 16 and 8 levels destroy the walker
  (+63 to +81 pts falls over the 16- and 8-level configurations, 840 episodes each); write noise and
  d2d add little on top of the level count, and nonlinearity is inert for frozen weights. An
  exploratory follow-up refuted a "no zero level" explanation (17 levels are as bad as 16). As
  distilled, the walker needs ≥ 64 levels; §7.9 shows device-aware fine-tuning relaxes this. (The
  navigator's *learning* gain needs ≥ 32 levels, Chapter 6; the two are different networks and
  different uses of the devices — stored vs learned weights — and are not directly comparable.)
* **L-B weak leg:** ThreshAdapt *raises* falls under a weak rear-left leg, 33.1 → 57.6 % (+24.5
  [+17.1, +32.9], Holm p < 1e-3); a D30-style left/right efference gate never closes under this shift
  (≤ 1.6 % of steps), so it does not help. Threshold homeostasis should not be used on the walker.
* **Exploratory:** L-C demo (20 episodes) — the frozen SNN v2 navigator reached 16/20 goals on the
  spiking walker (3 collisions, 1 fall) vs 17/20 on the stock MLP walker (3 collisions, 0 falls); far
  too small for any claim. L7-style BC-regularised PPO (3 seeds, settings chosen after one smoke
  test) changed CoT by −0.106 [−0.137, −0.078] to the teacher's level at +3/420 falls, gait checked by
  video; §7.9 repeats it pre-registered.

**Caveats.** Mechanical CoT in MuJoCo (~2) is not comparable to Isaac (~0.15): the XML joint
damping absorbs most actuator power (105 W of 110 W at 0.5 m/s), so CoT is compared only within
MuJoCo. Energy is analytical (E1-v2), from closed-loop held-out spike rates. The friction shift was
inert in the first L-B run (contact-priority bug, fixed additively and re-run with the
pre-registered rule unchanged; debug-log 2026-11-28). Why the MuJoCo walker fires so much more
sparsely than the Isaac one (hidden 3.2 % vs 15.6 % in L-A) is untested (candidate causes: longer
training on a larger union, training from scratch, a different teacher) [src:
archive/L9_mujoco_spiking_walker/README.md §4, §8].

## 7.9 Follow-ups on the MuJoCo walker (L9b): PPO, device-aware fine-tuning, a reafference gate

> PC 2, 28 Nov 2026; five confirmatory tests, each sha256-locked before its held-out run; verdicts
> on L9's held-out set (pre-registered), with every test repeated on a **fresh** replication set
> (`heldout_b`, reset seeds 9200–9359) because L9's held-out set had already been looked at; fall
> counts, PPO metrics and gate contrasts recomputed from the per-episode files by the lead [src:
> archive/L9b_walker_followups/README.md].

**Device-aware fine-tuning (pre-registered, sha `51620163…`).** `t2c_sp` was fine-tuned with the
D-A device programming in its forward pass (nearest of L levels, 2 % programming error, 5 % d2d,
redrawn every optimiser step; straight-through gradients to float shadow weights) plus one DAgger
round collected on a simulated chip never used in evaluation. Evaluation programs fine-tuned and
untuned walkers with the *same* chips (5 chips for noisy devices), paired by seed × chip × episode.

| held-out falls | float | L64 | L32 | L32 s2 d5 | L16 | L16 s2 d5 | L8 |
|---|---|---|---|---|---|---|---|
| untuned `t2c_sp` | 0.0 % | 0.2 % | 6.2 % | 51.3 % | 69.0 % | 70.4 % | 80.5 % |
| dq16 (tuned at L16 s2 d5) | 8.6 % | 9.8 % | 9.5 % | 21.0 % | **7.4 %** | **16.4 %** | 30.2 % |
| dq32 (tuned at L32 s2 d5) | 1.7 % | 6.4 % | **2.9 %** | **14.4 %** | 8.1 % | 25.1 % | 51.2 % |

*Table 7.3 — [src: archive/L9b_walker_followups/README.md §3]. Bold = the tuned walker on its own
target grid.*

* Three of four pre-registered hypotheses hold (tuned − untuned under the same programming, 95 % CI
  upper bound < 0 and Holm p < 0.05): L16 −61.7 pts [−76.4, −42.1]; noisy L16 −54.0 [−65.7, −42.8];
  noisy L32 −36.9 [−46.6, −27.0]; replication within 2 pts. Noise-free L32 does **not** hold (−3.3
  [−10.0, +2.9]; the untuned walker already falls only 6 % there).
* **Not float-equivalent:** no arm × device meets the descriptive "survives" margins (≤ +5 pts falls
  and ≤ +0.03 m/s planar error vs the float walker). A second device-DAgger round (recipe chosen
  post hoc, test pre-registered) brings L16 to 2.4 % and noisy L16 to 9.8 % falls, but by tracking
  worse (task failures unchanged; planar error +0.037 m/s vs float at L16).
* A tuned walker is **tied to its level grid**: dq16 in float falls 8.6 %; dq32 at L64 falls more
  (6.4 %) than at its own L32 (2.9 %).
* The 2 % programming error matters as much as the level count: untuned L32 falls 6 % noise-free
  vs 51 % with noise. Energy stays 29–32 nJ/step under the target device (the untuned walker's
  firing *rises* to 50–56 nJ at L16).

**Pre-registered PPO with a fall penalty (sha `572260ee…`).** Decaying BC, asymmetric privileged
critic, −5 terminal reward at a fall, 12.3 M samples per seed, 3 seeds, final iterate (no
selection). Verdict set: CoT −0.199 [−0.244, −0.154] (−9 %, now 5 % *below* the teacher), planar
error −0.024 [−0.033, −0.016] m/s (about half the gap to the teacher), falls +0.7 [+0.0, +1.9] pts
(3/420): all three criteria met. **On the replication set the falls criterion fails** (5 vs 1 /
420, upper bound +3.6 > +2 pts). The fall penalty did not remove the falls (all at fwd 0.8–1.0);
part of the CoT gain is walking closer to the commanded speed (joint power rises 119 → 123 W);
compute rises 26.3 → 32.9 nJ/step (still 3.9× below the int8 MLP). Trot preserved on video.

**L-B gate with other signals.** Two further efference-copy signals (fore-aft and leg-deviation
asymmetry of the walker's own targets) closed on ≤ 0.3 % of weak-leg steps in the pre-registered
screen and were not tested: the walker does not change its commands for a weak leg, so no
command-based signal can see the fault. A post-hoc **reafference** signal (servo tracking error;
held-out test pre-registered) closes on 20.5 % of weak-leg steps and removes about 80 % of
ThreshAdapt's harm (−19.8 pts [−28.6, −11.4] vs ThreshAdapt; replication −17.4), but it still
falls more than doing nothing (+4.8 [+0.7, +8.6] vs Frozen; criterion G2 fails). Verdict: "reduces
harm", not "works". There is still no setting in which threshold homeostasis helps the walker.

## 7.10 Pending (W2): device walker and full stack

* **L9c — device walker** (`archive/L9c_device_walker/`, running 3 Dec 2026): write-verify
  programming with k = 0/1/3 retries at L16/L32 for the untuned and L9b-tuned walkers, PPO with
  device programming in the loop, and (exploratory) on-chip adaptation; pre-registered on a fresh
  held-out set. `TODO(W2)`: fill after verification.
* **L-C — full stack** (`archive/LC_full_stack/`, running 3 Dec 2026): the SNN v2 navigator commanding
  the spiking walker `t2c_sp` (float and int8) vs the MLP teacher walker and a kinematic-unicycle
  reference; success, falls, energy per metre; fresh seeds ≥ 12000. `TODO(W2)`: fill after
  verification. Until then the only full-stack evidence is the 20-episode exploratory demo of §7.8.

## 7.11 Summary

| step | result | claim strength | source |
|---|---|---|---|
| direct spiking PPO | belly-flop, then stand-still optima | robust negative (several variants), rendered | archive/L4_gait_check/README.md |
| distillation + DAgger | walks (3/3 × 1000 steps, 0.338 m) | single seed | archive/L4_gait_check/README.md |
| R-STDP on the gait | destabilises (episodes collapse) | qualitative, small n | archive/L4_gait_check/rstdp_terrain_result.md |
| L8 temporal shrink | T = 2–3 with carry robust; sparse T = 1 carry 79.2 nJ (1.61×) | energy replicated (2 seeds); robustness not | archive/L8_temporal_shrink/README.md |
| L-A CPG residual | HL not supported; no-CPG control 80.0 nJ (1.59×), CoT 0.236 | single seed, test-set selection | archive/LA_cpg_residual/README.md |
| L9 MuJoCo walker `t2c_sp` | 0/420 held-out falls, 26.3 nJ/step int8 (4.8× below int8 MLP) at worse tracking (+0.046 m/s, not ≡); CPG arms: lower CoT, more falls, 2.3× energy; int8 ≡ float; ≥ 64 device levels needed as distilled; ThreshAdapt harmful under a weak leg (+24.5 pts falls) | 3 seeds, pre-registered selection, held-out | archive/L9_mujoco_spiking_walker/README.md |
| L9b follow-ups | device-aware fine-tuning: L16 falls 69.0 → 7.4 %, noisy L16 70.4 → 16.4 % (not float-equivalent); pre-registered PPO: CoT −9 %, tracking −0.024 m/s, falls criterion fails on replication; reafference gate reduces but does not remove ThreshAdapt harm | 3 seeds, pre-registered, replicated on a fresh set | archive/L9b_walker_followups/README.md |
| L9c, L-C | `TODO(W2)` | — | archive/L9c_device_walker/, archive/LC_full_stack/ |
