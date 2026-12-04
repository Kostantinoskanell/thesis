# Chapter 7 — A spiking locomotion policy for the Go2

> Status: **draft (results prose)**. Numbers copied from the cited archives and rechecked
> against their tables on 2026-11-27 (§7.1–§7.7) and 2026-12-03 (§7.8–§7.9). **Every Isaac-Lab
> L-track result (§7.2–§7.6) is from one training seed per configuration**, except the T = 1 carry
> replicate in L8 (§7.5); this is flagged at every claim. L-A arm selection used the same 17-episode
> test that reports the results, so L-A numbers are optimistic. The weekend MuJoCo port (L9, §7.8;
> Isaac Lab is not installable on the weekend PC) and its follow-ups (L9b, §7.9) supply 3-seed,
> held-out, pre-registered results. §7.10 (filled 2026-12-04) reports the W2 device-walker study (L9c),
> the full-stack run (L-C) and its closed-loop DAgger follow-up (L-C2), and weak-leg adaptation as
> designed (L-B), all pre-registered and verified by the lead.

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
  (The other L-B arms of the R4 design — CPG modulation, R-STDP, a DR walker — were run in W2, §7.10.4.)
* **Exploratory:** L-C demo (20 episodes) — the frozen SNN v2 navigator reached 16/20 goals on the
  spiking walker (3 collisions, 1 fall) vs 17/20 on the stock MLP walker (3 collisions, 0 falls); far
  too small for any claim. *(Superseded by the pre-registered 12,000-episode L-C run, §7.10.2: −5.9 pts
  vs the teacher walker, H1 fails.)* L7-style BC-regularised PPO (3 seeds, settings chosen after one smoke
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
  worse (task failures unchanged; planar error +0.037 m/s vs float at L16). *Erratum (W2, found by
  L9c):* L9b's "Δ task failure" columns were computed on episodes both arms survived; on all episodes
  the second round's task-failure change is −2.2 [−6.4, +1.8] (reported +2.1), so "unchanged" stays
  qualitatively true, and the first-round contrasts understate the improvement (e.g. dq16 − untuned at
  L16: −70.0 [−81.7, −55.7], reported −23.6). No verdict changes; all H/R decisions are on falls
  [src: archive/L9b_walker_followups/README.md "Errata 2026-12-03" (1)].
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
*Caveat (W2):* this PPO training suffered a rare GPU-vs-NumPy replay divergence of the spiking actor
(~10 % of iterations, PPO ratios up to 9e10), so training was noisier than intended; the held-out numbers
measure the final policies and stand [src: archive/L9b_walker_followups/README.md "Errata 2026-12-03" (2)].

**L-B gate with other signals.** Two further efference-copy signals (fore-aft and leg-deviation
asymmetry of the walker's own targets) closed on ≤ 0.3 % of weak-leg steps in the pre-registered
screen and were not tested: the walker does not change its commands for a weak leg, so no
command-based signal can see the fault. A post-hoc **reafference** signal (servo tracking error;
held-out test pre-registered) closes on 20.5 % of weak-leg steps and removes about 80 % of
ThreshAdapt's harm (−19.8 pts [−28.6, −11.4] vs ThreshAdapt; replication −17.4), but it still
falls more than doing nothing (+4.8 [+0.7, +8.6] vs Frozen; criterion G2 fails). Verdict: "reduces
harm", not "works". There is still no setting in which threshold homeostasis helps the walker.

## 7.10 W2: device walker (L9c), full stack (L-C, L-C2) and weak-leg adaptation (L-B)

> Filled 2026-12-04 from the verified, committed W2 archives (PC 2, MuJoCo 3.17.0). Every number below is
> copied from the archive README named in its source tag; the lead re-checked locks/timing and recomputed
> the headline numbers from the per-episode files for each of them [src:
> archive/W2_session_2026-12-03/README.md log entries 10:26, 15:18, 16:16 (3 Dec) and 02:50 (4 Dec)].

### 7.10.1 Device walker (L9c)

**Design.** Two sha256 locks frozen at 10:15:16 on 3 Dec, before the first result on a **fresh** verdict
set `heldout_c` (140 episodes with L9's structure, reset seeds 17000–17159, never run before the locks).
Device model as L9b (nearest of L levels, 2 % programming error, 5 % d2d); 5 evaluation chips for noisy
devices, every policy and retry count on the *same* chips; hierarchical bootstrap with (seed, chip) as
the resampled unit; task failure (fell, or planar error > 0.35 m/s) always reported next to falls
[src: archive/L9c_device_walker/README.md §2].

**Write-verify-retry programming (pre-registered, sha `d07248c3…`).** Each device is read back and
re-programmed up to k times if it is more than ½ level step off target (2100 episodes per noisy cell,
420 otherwise):

| policy @ device | falls k = 0 → k = 3 | Δ falls [95 % CI] | holds? |
|---|---|---|---|
| W1 dq16 @ L16 s2 d5 | 15.9 → 11.4 % | −4.5 [−8.9, −0.2] | yes (small) |
| W2 dq32 @ L32 s2 d5 | 14.1 → 3.5 % | −10.7 [−18.0, −4.7] | yes |
| W3 untuned `t2c_sp` @ L32 s2 d5 | 51.9 → 19.0 % | −32.9 [−42.0, −23.6] | yes |
| W4 untuned `t2c_sp` @ L16 s2 d5 | 70.0 → 66.0 % | −4.0 [−11.6, +2.9] | **no** (CI crosses 0) |

*Table 7.4 — [src: archive/L9c_device_walker/README.md §3]. Holm p < 2e-4 for W1–W3 (0.00035 for W4,
which fails on the bootstrap CI).*

* Retries fix **programming noise** at 32 levels: dq32 at k = 3 is TOST-equivalent (±5 pts) to
  noise-free L32 programming (+1.6, 90 % CI [−0.2, +3.4]); the untuned walker loses ~60 % of its falls.
* At 16 levels the residual damage is the **level grid itself**: the untuned walker falls as often
  noise-free (66.4 %) as noisy, and dq16's k = 3 falls (11.4 %) sit near its noise-free 8.3 %
  (noisy k3 vs noise-free: +3.0, 90 % CI up to +6.5, not equivalent).
* Cost: one-time programming, 1.11 attempts per device at L16 and 1.67 at L32 (k = 3). No k = 3 arm
  meets the pre-registered "survives vs float" criterion; the closest (dq32 @ L32 s2 d5 k3: +3.5
  [+1.7, +5.7] pts falls, +0.024 [+0.016, +0.031] m/s planar error) misses both margins by < 1 pt /
  0.001 m/s [src: same §3].

**Device-in-the-loop PPO (pre-registered, sha `55588012…`).** PPO from L9b's dq16 with a *fresh*
simulated noisy 16-level chip programmed into the rollout at every iteration (dPPO16; L9b PPO-fp recipe,
1000 iterations, 3 seeds, final iterate), against the same PPO without devices (cPPO16):

| policy | falls / task failures, float | L16 | **L16 s2 d5** | L16 s2 d5 k3 | L32 s2 d5 | nJ/step @ L16 s2 d5 |
|---|---|---|---|---|---|---|
| dq16 (L9b, start) | 7.1 / 13.3 % | 8.3 / 9.3 % | 15.9 / 20.2 % | 11.4 / 13.5 % | 20.8 / 25.0 % | 31.7 |
| cPPO16 (no devices) | 0.5 / 0.5 % | 26.7 / 49.5 % | 45.1 / 68.1 % | 31.9 / 57.8 % | 23.5 / 32.4 % | 59.3 |
| **dPPO16** | 2.6 / 8.1 % | 1.2 / 1.2 % | **3.0 / 7.2 %** | 2.2 / 3.8 % | 5.1 / 12.3 % | 41.8 |

*Table 7.5 — [src: archive/L9c_device_walker/README.md §4]. Noisy cells 2100 episodes, others 420.*

* P1 dPPO16 − dq16 on noisy L16 chips: falls **−12.9 [−18.0, −8.2]** pts (Holm p < 2e-4), task failure
  −13.0 [−18.2, −7.9] (P3 holds), planar error −0.030 [−0.039, −0.021] m/s; per seed 80 → 14,
  143 → 20, 111 → 29 falls / 700.
* P2 dPPO16 − cPPO16: **−42.1 [−52.5, −31.9]**. Float-only PPO walks *better* in float (0.5 % falls) but
  drifts off the 16-level grid (45.1 % on chips): any further float training of a device-tuned walker
  must keep the device in the loop — L9b's "tied to its grid" finding, sharpened.
* Cost: **+10.1 [+9.7, +10.5] nJ/step** (31.7 → 41.8; spike rates rise), still 3× below the int8 MLP
  (127.4 nJ). Not float-equivalent: at noise-free L16 dPPO16 misses the planar margin by 0.0003 m/s
  (+0.018 [+0.004, +0.0303]); with k = 3 on noisy chips falls are within +5 pts (+2.2 [+0.9, +4.0]) but
  planar error is +0.033 [+0.024, +0.042] m/s [src: same §4].
* *Failure GIFs (checked frame by frame in the archive):* device-induced falls first under-track, then
  pitch nose-down while rolling to one side and tip over a single front leg, on a chip-specific side;
  write-verify delays dq16's fall on one chip (5.5 s instead of 2.1 s) but does not prevent it;
  dPPO16's rare falls are lateral rolls at top speed [src: same §4b].

**On-chip adaptation (exploratory, not pre-registered).** dq16 adapted in situ on each of its 15
evaluation chips (one DAgger round, the BC gradient written as D-A device pulses): falls 15.9 → 11.3 %
(−4.6 [−10.8, +1.3], n.s.), the same as write-verify k = 3 at more energy (+2.1 nJ/step) and worse CoT
(+0.094), with 0.08 write pulses per device. At 16 levels one pulse is 13 % of the weight range, so
in-situ gradient learning has little room — the same conclusion Chapter 6 reached for the navigator
[src: same §5].

**Bugs found by L9c that touch earlier sections.** (1) The PPO update replayed rollouts through a GPU
copy of the spiking actor while actions came from the NumPy copy; a rare spike flip produced PPO ratios
up to ~1e10 in ~10 % of L9b PPO-fp iterations. L9/L9b training was therefore noisier than intended; their
held-out numbers measure the final policies and stand (L9c used an additive mask). (2) The L9b "Δ task
failure" columns were computed on both-survived episodes; corrected in the L9b erratum, no verdict
changes (§7.9) [src: archive/L9c_device_walker/README.md §6;
docs/debug-log/2026-12-03_l9-ppo-replay-divergence.md; docs/debug-log/2026-12-03_l9b-taskfail-both-survived.md].

### 7.10.2 Full neuromorphic stack (L-C)

**Design (pre-registered, sha `937b97fe…`, written 28 Nov before any evaluation episode).** The frozen
SNN v2 navigator (nets 0–2) drives, on the same 3,000 fresh env seeds per arm (14000 + 1000k + i),
(a) a kinematic unicycle, (b) the Playground MLP teacher walker (= the P2 condition), (c) the spiking
walker `t2c_sp` in float and (d) in int8; 12,000 episodes, 120 units per arm (net × block of 25 seeds).
Primary: H1 (c) − (b) TOST ±5 (pre-registered expectation: equivalent); H2/H3 (c)/(d) − (a)
non-inferior at −10 pts. The run was interrupted twice by a per-episode memory leak (the W1 crash); the
remaining episodes ran through an execution-only wrapper that calls `gc.collect()` after each episode,
and 96 re-run episodes were identical on every field except wall time [src:
archive/LC_full_stack/README.md "Design", "Caveats" 1; docs/references/sota_decisions.md D33].

| arm | success [95 % CI] | collision (static / dynamic) | fall | time to goal (succ.) | µJ/m |
|---|---|---|---|---|---|
| (a) kinematic unicycle | 81.8 % [80.5, 83.0] | 18.2 % (1.8 / 16.4) | 0.0 % | 11.39 s | 42.3 |
| (b) MLP teacher walker | 80.9 % [79.5, 82.3] | 18.5 % (1.2 / 17.3) | 0.5 % | 12.70 s | 170.2 |
| (c) spiking walker, float | 75.1 % [73.6, 76.5] | 22.3 % (2.2 / 20.1) | 2.7 % | 15.23 s | 59.2 |
| (d) spiking walker, int8 | 75.7 % [74.2, 77.2] | 20.2 % (1.9 / 18.3) | 4.1 % | 15.01 s | 58.6 |

*Table 7.6 — L-C, 12,000 episodes [src: archive/LC_full_stack/README.md "Results"]. µJ/m = analytical
E1-v2 int8 compute energy per metre (navigator in SRAM, walker state in registers); the teacher walker
runs in float but is priced as int8, which favours (b).*

* **H1 fails.** (c) − (b) = **−5.9 [−7.4, −4.3]** pts, 90 % CI [−7.2, −4.6], TOST p 0.86; the spiking
  walker is significantly *worse* than the teacher inside the stack (same sign on all 3 nets: −7.3 /
  −4.8 / −5.5). The deficit is about the size of the margin, neither inside it nor entirely outside.
* **H2 and H3 hold**: −6.7 [−8.3, −5.1] and −6.1 [−7.7, −4.5] vs perfect tracking (lower bounds > −10).
  int8 ≡ float on success (+0.6 [−0.8, +2.1], TOST); exploratory: int8 falls more (+1.4 [+0.5, +2.4]).
* The teacher arm's 80.9 % reproduces P2's SNN v2 success on fresh seeds, and the teacher walker costs no
  detectable success against perfect tracking (−0.8 [−2.0, +0.3]).
* **Energy:** 59 vs 170 µJ/m, −111.0 [−111.5, −110.5] µJ/m (**−65 %**). Once the walker is spiking the
  navigator dominates (55 of 59 µJ/m), and because the spiking walker is slower the navigator spends more
  decisions per metre (55 vs 47 µJ/m).
* Secondary (Holm over 8): the spiking walker falls more (+2.2 [+1.5, +2.8]), collides more (+3.7
  [+2.2, +5.2], mostly with moving obstacles), tracks worse (+0.067 m/s planar) and is slower (+2.43 s to
  goal) [src: archive/LC_full_stack/README.md "Secondary family"].
* *Exploratory:* of the 349 episodes the teacher reaches and the spiking walker fails, 246 end in a
  dynamic-obstacle collision, 40 static, 63 falls. The archive's first reading ("sluggish yaw makes
  evasive turns late") was tested by L-C2 and is **not supported** (below).

This supersedes the 20-episode exploratory demo of §7.8: L9's 0/420 held-out falls in isolation do not
transfer to navigation.

### 7.10.3 Closed-loop DAgger on navigator command streams (L-C2)

**Design (pre-registered, sha `9d343dbc…`).** Two DAgger rounds of `t2c_sp` on the command streams the
navigator actually issues (1000 full-stack rollouts per round and seed, teacher-labelled, L9 stage-C
fine-tune settings, nothing tuned), then a fresh 12,000-episode full-stack evaluation (seeds 86000+,
120 units per arm); verdict "does not help" if LC2 − original is not significant after Holm [src:
archive/LC2_closed_loop_dagger/README.md "Design"].

* **Negative.** LC2 − original `t2c_sp`: **+1.5 [+0.1, +3.0]** pts (paired t 0.044, **Holm p 0.087**, below
  the design MDE of 2.3 pts); LC2 − teacher **−5.0 [−6.4, −3.6]** (TOST p 0.50); gap closure 0.23
  [0.02, 0.43]. Pre-registered verdict: **does not help**. The gain is carried mostly by seed 0 (+3.3 /
  +0.1 / +1.2).
* What did change (Holm over 9): yaw-rate tracking −0.061 rad/s (−17 %), planar −0.025 m/s (−13 %),
  falls 3.6 → 1.9 % (−1.7 [−2.4, −0.9]), time to goal −0.65 s; energy kept (55.5 vs 170.0 µJ/m, ratio
  0.327 [0.325, 0.328]); int8 ≡ float (−0.7 [−2.0, +0.7]).
* What did not: **moving-obstacle collisions** (+0.5 [−0.7, +1.8]); LC2 still loses +3.3 [+2.0, +4.6]
  pts of them against the teacher.
* L-C replicates on fresh seeds: original − teacher −6.5 [−7.8, −5.2] (L-C: −5.9).
* Isolated walking: non-inferior on the L9 held-out set (2/420 vs 0/420 falls), but falls
  non-inferiority **fails on the replication set** (5/420 vs 1/420, upper bound +3.6 > +2 pts); all
  LC2 falls are at 0.8–1.0 m/s, faster than the navigator ever commands.
* *Exploratory mechanism (post hoc, crude Poisson normalisation, no CI):* per second in the arena,
  moving-obstacle collisions are as frequent for the teacher as for the spiking walkers (1.39 / 1.40 /
  1.50 per 100 s for teacher / original / LC2); the spiking walkers are slower (0.399–0.418 vs 0.464
  m/s) and so exposed longer. LC2 cut yaw error by 17 % and collisions did not move, so "late turns" is
  not supported; the likelier lever is forward-speed tracking (needs a speed-matched teacher control)
  [src: archive/LC2_closed_loop_dagger/README.md "Results", "Caveats"; docs/references/sota_decisions.md
  D33 amendment].

### 7.10.4 Weak-leg adaptation as designed (L-B)

> Pre-registered (sha `c1900b34…`, rule choice `fd9e16b4…`, DR checkpoint lock `c5091176…`; evaluation
> started after all three); 72,000 episodes: 10 arms × 3 shifts × 3 walker seeds × 40 blocks × 20
> consecutive 20-s episodes; primary metric = late-window (episodes 11–20) task failure on all episodes,
> rear-left leg × 0.6 (kp, kd and torque limit) [src: archive/LB_weak_leg/README.md TL;DR, §2]. Deviation:
> the DR hashes went into a separate lock file instead of `choice.json` (lead log, 4 Dec 02:50).

| contrast (weak RL × 0.6) | Δ late task failure [95 % hierarchical CI] | reading |
|---|---|---|
| P1 per-leg reward-modulated amplitude/phase/offset (rm) − frozen | **+29.4 [+22.5, +36.2]** | harm |
| P2 rm − its perturbation-only control | +28.5 [+21.7, +35.0] | the learning hurts, not the noise |
| P3 CPG amplitude/phase modulation − frozen CPG walker | **+11.2 [+5.8, +17.2]** | harm |
| P5 R-STDP (L4 port) − frozen | +2.2 [−1.2, +5.2] | TOST-equivalent (±5) |
| **P6 DR-trained walker − frozen** | **−15.8 [−18.7, −13.3]** | helps (40.8 → 25.0 % task failure; falls 29.8 → 15.0 %) |
| P7 DR − nominal fine-tune control | −13.8 [−19.0, −9.3] | it is the DR data, not the extra training |

*Table 7.7 — [src: archive/LB_weak_leg/README.md TL;DR, §3a].*

* **No online rule adapts the walker.** All learning curves go the wrong way (DiD rm +16.7, CPG +6.9,
  R-STDP +1.7), and both modulation rules destabilise the healthy gait (falls 35.5 % vs 0.3 %; CPG
  walker 25.7 % vs 5.8 %). Every screened rule configuration was already worse than frozen; the
  mechanical choice rule was applied anyway, as pre-registered.
* **DR helps, partly.** It removes the in-place left-turn falls (94 → 4 %) and half of the step-left
  falls, but not the forward heading drift (exploratory, per command). On the secondary front-right ×
  0.5 fault the DR benefit is small (−4.2 [−7.7, −0.5]).
* ThreshAdapt (exploratory reference): +41.8 [+36.2, +47.1] task failure, the direction of L9's +24.5-pt
  fall harm. "No threshold homeostasis on the walker" stands.
* Caveat: the speed/yaw tracking reward the rules optimise is only loosely tied to falls; a
  fall-risk-driven rule would be a new design, not a re-tune [src: docs/references/sota_decisions.md D31
  L-B amendment].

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
| L9c device walker | device-in-the-loop PPO: noisy L16 falls 15.9 → 3.0 % (−12.9 [−18.0, −8.2]; float-only PPO 45.1 %), +10.1 nJ/step; write-verify k = 3 fixes programming noise at 32 levels (dq32 14.1 → 3.5 %, ≡ noise-free) but not at 16 (grid-limited); on-chip adaptation ≈ write-verify (expl.); not float-equivalent | 3 seeds, 2 pre-registered locks, fresh held-out set | archive/L9c_device_walker/README.md |
| L-C full stack | SNN v2 + spiking walker 75.1 % vs teacher walker 80.9 %: −5.9 [−7.4, −4.3], **H1 (≡ ±5) fails**; within 10 pts of a kinematic robot (H2/H3 hold); 59 vs 170 µJ/m (−65 %) | 12,000 episodes, 120 units, pre-registered | archive/LC_full_stack/README.md |
| L-C2 closed-loop DAgger | +1.5 [+0.1, +3.0] vs original walker (Holm p 0.087, "does not help"); yaw error −17 %, falls halved, moving collisions unchanged; slower walking = longer exposure (expl.) | 12,000 episodes, pre-registered | archive/LC2_closed_loop_dagger/README.md |
| L-B as designed | no online rule adapts (rm +29.4, CPG modulation +11.2 pts task failure, R-STDP ≡); DR walker −15.8 [−18.7, −13.3] | 72,000 episodes, 3 seeds, pre-registered | archive/LB_weak_leg/README.md |
