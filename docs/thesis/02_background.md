# Chapter 2 — Background

> Status: **outline + key paragraphs**. Citations are restricted to works listed in
> `docs/references/*.md`; the file each one comes from is given in brackets. Per
> `docs/references/README.md`, every entry must be opened and its venue/authors/year confirmed
> before final citation. Works used in later chapters but **not yet** in `docs/references/` are
> listed at the end (§2.9) and must be added first.

## 2.1 Spiking neurons

*Outline:* LIF dynamics (membrane leak β, threshold, reset — subtractive vs hard); adaptive LIF
(ALIF: a threshold that rises with each spike and decays, giving a slower state variable);
non-spiking leaky-integrator readouts; time steps T per decision; per-decision reset vs carried
state. SNNs as the "third generation" (Maass 1997) [snn_learning.md].

*Key paragraph.* The navigator in this thesis uses ALIF neurons. An ALIF neuron j carries a
membrane potential and an adaptation variable a_j; its effective threshold is v_th + β_a·a_j, so
a neuron that has just fired becomes harder to excite. This gives the network a memory on the
time scale of the adaptation constant without recurrent weights. Networks of such neurons can
adapt to changing inputs through their state alone, without any synaptic change (LSNN, Bellec et
al. 2018; Subramoney et al. 2024) [sota_review_2026-11.md §2]. This mechanism matters for the
thesis twice: it is the plausible explanation for the early ALIF > LIF result, and threshold
adaptation (a slow, homeostatic version of the same idea) turns out to be the only online
mechanism with effects on the final navigator (Chapter 5).

## 2.2 Training spiking networks

*Outline:* surrogate gradients and BPTT (Neftci, Mostafa & Zenke 2019) [snn_learning.md];
snnTorch (Eshraghian et al. 2023) [snn_learning.md]; learnable time constants and thresholds for
control (Huebotter et al. 2025) [sota_review_2026-11.md §4]; membrane-voltage readouts (ILC-SAN,
Chen et al. 2024) [neuromorphic_robotics.md; sota_review_2026-11.md §4]; temporal shrinking
(Jiang et al. 2023) [neuromorphic_robotics.md]; closed-loop error amplification of reset SNNs
and carried membrane state (CRPI, Xu et al., ICML 2026) [sota_review_2026-11.md R2 update].

*Imitation and distillation.* All navigators and walkers in this thesis are students of a
privileged teacher. Soft-label policy distillation (Rusu et al. 2016; Czarnecki et al. 2019)
[sota_review_2026-11.md R2 update] and DAgger-style data aggregation (the student drives, the
teacher labels) address covariate shift; the imitation-gap literature (e.g. A2D, ADVISOR,
TGRL) [sota_review_2026-11.md R2 update] explains why a privileged teacher can demand behaviour a
student cannot observe. Teacher-guided spiking RL is mainstream (ES-Parkour 2025; Van den Berghe
et al., NeurIPS 2025) [sota_review_2026-11.md §4]. Fault-aware training with corrupted inputs and
clean labels follows Sensor Dropout (Liu et al., CoRL 2017) and TAME-Nav (2026)
[sota_review_2026-11.md R2 update].

## 2.3 Input encodings for spiking controllers

*Outline:* Bernoulli rate codes and their sampling noise; time-to-first-spike; deterministic
direct (analog current) input (DIET-SNN) [sota_decisions.md D23]; population coding (PopSAN, Tang
et al. 2020) [neuromorphic_robotics.md]; delta / sigma-delta event codes (O'Connor & Welling)
[sota_decisions.md D23]; homeostatic dynamic thresholds for LiDAR faults (BDETT)
[sota_decisions.md D23].

*Key paragraph.* A rate code turns an analog reading into a random spike count; at a few spikes
per decision its relative noise is tens of percent. This explains both the early noise-robustness
failure of the rate-coded navigator (H4 refuted, Chapter 10 §10.1) and why the motion signal could not be
read. A sigma-delta encoder instead emits an event only when the accumulated change exceeds a
threshold θ, so a static scene produces no events and a change produces a sparse, exact burst.
SNN v2 combines direct analog input for absolute nearness with sigma-delta events for change
(Chapter 4).

## 2.4 Online plasticity: three-factor rules, homeostasis and meta-learning

*Outline:*
1. STDP (Bi & Poo 1998) [snn_learning.md].
2. Three-factor rules: eligibility trace × modulator. R-STDP with reward or TD error; why a
   scalar third factor scales poorly — no per-synapse direction, variance growing with the
   number of plastic synapses (Frémaux & Gerstner 2016) [sota_review_2026-11.md §3]; R-STDP for
   robot adaptation (Juarez-Lora et al. 2022) [snn_learning.md].
3. e-prop (Bellec et al. 2020): eligibility from the neuron's own dynamics, an online
   approximation of BPTT; the STDP–e-prop bridge (arXiv 2201.07602) [snn_learning.md].
4. Homeostatic / threshold adaptation: test-time threshold modulation for SNNs (Zhao et al. 2025)
   and SPACE (Luo et al. 2025) [sota_review_2026-11.md §2; snn_learning.md].
5. Meta-learned plasticity: evolved Hebbian rules (Najarro & Risi 2020; Pedersen & Risi 2021),
   Hebbian Attractor Networks on a Go1 (Dittrich, van Diggelen & Floreano 2026), FireFly-P (2026),
   SpikePropamine / Synaptic Motor Adaptation (Schmidgall & Hays) [sota_review_2026-11.md §1–§2].
6. Adaptation without plasticity: RMA (Kumar et al. 2021); in-context adaptation through neuron
   dynamics (Subramoney et al. 2024) [sota_review_2026-11.md §2].
7. Stability: loss of plasticity (Dohare et al. 2024); plastic networks destabilise locomotion
   (Schmidgall & Hays 2021); stability–plasticity and controlled forgetting (Allred & Roy 2020)
   [sota_review_2026-11.md §3; snn_learning.md].

*Key paragraph.* R-STDP and e-prop share one structure: a per-synapse eligibility trace
multiplied by a learning signal. They differ in where the eligibility comes from (spike-timing
correlations vs the neuron's pseudo-derivative) and in how specific the learning signal is (one
broadcast scalar vs per-neuron feedback). This shared structure is what lets a single hardware
datapath implement either (Chapter 9). The 2024–2026 literature found by the R1 review contains
no case of a hand-designed rule of this family beating a frozen controller on closed-loop
continuous control; the successes use meta-learned rules, vector learning signals or adaptation
through neuron state [src: archive/R1_thesis_review/README.md §0, §4]. This thesis tests the
hand-designed rules with powered, paired experiments, and adds homeostatic threshold adaptation
as a low-dimensional alternative.

## 2.5 Spiking control of legged robots

*Outline:* PopSAN (Tang et al. 2020, 140× energy vs a GPU on Loihi) [neuromorphic_robotics.md];
fully spiking legged robots with temporal shrinking (Jiang et al. 2023 — A1, Cassie, MIT
Humanoid in simulation) [neuromorphic_robotics.md; sota_review_2026-11.md correction]; MDC-SAN,
NoisySAN [neuromorphic_robotics.md]; ES-Parkour; Van den Berghe et al. 2025; the only other
spiking hierarchy on a legged robot (Steffen et al. 2026) [sota_review_2026-11.md §4]; CPG priors
(Bellegarda et al. AllGaits; Han & Sengupta 2026; Wang et al., Nat Commun 2026 — open-loop code,
used as related work only) [sota_review_2026-11.md R2 update]; spiking CPG on a real Petoi Bittle
(Hashemkhani et al. 2025) [sota_review_2026-11.md §4]. No spiking locomotion policy on a real
Go2/A1/ANYmal was found [sota_review_2026-11.md §4].

*Key paragraph (to write):* why direct RL of spiking actors is hard (early crashes prevent
membrane warm-up; stationary optima), and why distillation + DAgger is the standard route.

## 2.6 Spiking navigation and neuromorphic robotics

*Outline:* SNN path planning with rapid adaptation and e-prop on a real robot (Espino, Bain &
Krichmar 2024) [neuromorphic_robotics.md; sota_review_2026-11.md §3]; spiking DDPG LiDAR mapless
navigation on Loihi (Tang et al. 2020) [sota_review_2026-11.md §4]; membrane leak for LiDAR
obstacle avoidance (Ali et al. 2025) [neuromorphic_robotics.md]; neuromorphic flight
(Paredes-Vallés et al. 2024); LENS on Speck (Hines et al. 2025); SpikingNav (2026)
[sota_review_2026-11.md §4]; STDP robot with memristive devices (Lobov et al. 2020)
[neuromorphic_robotics.md].

## 2.7 Energy accounting for SNNs

*Outline:* Horowitz (2014) per-operation and SRAM/DRAM energies; memory dominates (Lemaire et al.
2022); break-even spike rates vs data-reusing ANNs (Dampfhoffer et al. 2023); QNN twins
(Yan et al., IEEE TCAD 2026); NeuroBench metrics (Yik et al. 2025); STEP (Shen et al. 2025);
hardware-aware estimates (Höfflin & Wassner 2025) [all sota_review_2026-11.md §6, R2 update].

*Key paragraph.* Counting synaptic operations and pricing them at an fp32 add makes almost any
sparse SNN look an order of magnitude cheaper than a dense fp32 MLP. Three corrections change
this: a deployed ANN is int8, and an int8 MAC is cheaper than an fp32 add; weight fetches from
memory cost one to two orders of magnitude more than the arithmetic; and every neuron updates
its state every tick whether or not it spikes. The fair comparison is therefore against a
quantised ANN — ideally a twin with the SNN's effective activation precision that can also skip
zeros — under a memory model. Chapter 8 applies this and shows how much the verdict depends on
it.

## 2.8 Neuromorphic hardware: FPGAs and memristive devices

*Outline:* TrueNorth (Merolla et al. 2014) and Loihi (Davies et al. 2018) [memristors_hardware.md];
FPGA SNN surveys (2023, 2025) [fpga_acceleration.md]; on-chip learning FPGA designs — FireFly-P
(2026), Spiker-LL (2026, Zynq-7020), ReckOn (ASIC 2022 and Zynq ports), Minitaur (Neil & Liu
2014) [fpga_acceleration.md; sota_review_2026-11.md §5]; the memristor (Strukov et al. 2008),
memristors for in-memory computing and SNNs (Shooshtari et al. review), crossbar arrays, device
non-idealities in on-chip learning (arXiv 2408.14680) [memristors_hardware.md]; FPGA emulation of
PCM devices at Patras (Petropoulos … Antonakopoulos 2020; Bougioukou … Antonakopoulos 2025)
[sota_review_2026-11.md §5].

*Key paragraph (to write):* why recent designs keep forward pass and learning together in PL;
why static board power and the lack of rail sensing make measured energy per decision the honest
metric.

## 2.9 Statistical methodology for RL evaluation

*Outline:* rliable (Agarwal et al. 2021); empirical design in RL (Patterson et al. 2024); seed
counts and tests (Colas et al. 2018/2019); TOST equivalence testing (Lakens 2017); HDI + ROPE
(Kruschke 2018); GLMMs (Bolker et al. 2009) [sota_review_2026-11.md §7].

*Key paragraph.* A null result is only informative if the experiment could have detected the
effect it rules out. The thesis therefore states the minimum detectable effect of every
comparison, and reports nulls as equivalence tests against a ±5-pt margin (two one-sided tests):
"equivalent" means the 90 % interval lies inside ±5 pts, not merely that p > 0.05. Training seeds
are the replicates; evaluation episodes within a unit are not independent.

## 2.10 Citations still to add to `docs/references/` before use

These are used in the archives and in Chapters 3–7 but are not in `docs/references/*.md` yet:
Ross et al. 2011 (DAgger); Triesch 2005 and Zhang & Li 2019 (intrinsic plasticity); Baronig et
al. 2025 (SE-adLIF); NeuroSim (Chen, Peng & Yu 2018; Luo, Peng & Yu 2019); Serb et al. 2016;
Burr et al. 2015; Gokmen & Vlasov 2016; Gupta et al. 2015 (stochastic rounding); Alibart, Gao &
Strukov 2012; Guo, Prodromakis, Wang et al. 2025 (arXiv 2512.05701); the MuJoCo / Menagerie /
Playground and Isaac Lab platform papers (Isaac Lab arXiv 2511.04831 is in `locomotion.md`).
`TODO`: Track F (weekend literature) may add some of these.
