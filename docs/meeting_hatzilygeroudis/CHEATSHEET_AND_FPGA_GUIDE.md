# Simple Study Cheat-Sheet & FPGA Meeting Guide (Prof. Hatzilygeroudis)

Read this once before your meeting. It explains **what the thesis does in plain English**, gives **2-sentence answers to the tough questions**, and lists **which FPGA hardware to check for in the lab or ask to order**.

> **Corrected 2026-12-08 after the Track 3 audit** (lead + 3 independent audits; see the errata blocks in `archive/RTMA_spiking_adaptation/`, `archive/RTMA_v2_heavy/`, `archive/LRTMA_locomotion/` and the D41–D43 amendments in `docs/references/sota_decisions.md`). Several earlier claims on this page were wrong or overstated. The numbers below are the corrected ones. Read **PART 6 — Honest limitations** before the meeting.

---

## PART 1 — The Whole Thesis in 2 Minutes (No Jargon)

Imagine a **Unitree Go2 robot dog** navigating a room full of static and moving obstacles in a physics simulator (MuJoCo). Instead of standard dense neural networks, it runs **two brain-inspired Spiking Neural Networks (SNNs)** that communicate with sparse pulses ("spikes"):

```
  [LiDAR + Goal] ──▶  TOP BRAIN (25 Hz SNN Navigator)    ──▶ one of 4 discrete actions
                            ▲                                 (mapped to velocity commands)
                    Helper 1: ReS-RMA-v2
                (corrects rotated LiDAR, steering bias, command delay)
                            │
                            ▼
  [Joints + IMU] ──▶ BOTTOM BRAIN (50 Hz Spiking Walker) ──▶ 12 joint position targets
                            ▲
                 Helper 2: L-ReS-RMA   +   Helper 3: VSR
            (weak legs, ice)              (push recovery, exploratory)
```

### The Story in 4 Simple Steps (Memorize These 4)
1. **The Problem:** Real robots get damaged or disturbed mid-mission. A LiDAR sensor rotates `30°`, steering drifts, a leg motor loses 50 % torque, the floor turns to ice, or someone pushes the robot.
2. **What did not work first (Chapters 5–9, our motivation):** Standard neuromorphic online learning, **R-STDP** and **e-prop**, changes thousands of weights while the robot runs. On the strong SNN v2 navigator it was **at best protective, not adaptive**. It mostly avoided harm without recovering performance.
   - *Survivors worth mentioning:* P1's e-prop gain on sensor dropout (older, weaker nets) is real and survives the BL deadlock control. D34's threshold integral gives +12.9 on steer_bias without changing any weight. ThreshAdapt's trap gain is partly deadlock escape (BL).
   - *Why it struggles:* one scalar reward ("you crashed") cannot tell 55,000 weights *which* one was wrong. Updating them on hardware also costs a lot: the F2 engine is an estimated 117 BRAM36 / 126 DSP48 for forward core + plasticity (C-sim only).
3. **Track 3 approach (freeze the brains, add small spiking helpers):**
   We keep all **535,296 weights** of the two main networks **frozen** and add **3 small spiking helper modules** driven by **reafference** (*comparing what the robot TOLD its body to do with what ACTUALLY happened*). Each helper outputs a shift estimate, and **hand-designed pathways** turn that estimate into a correction: LiDAR un-rotation, a Jacobian threshold trim, a learned threshold manifold, and torque compensation for legs.
   - **Helper 1 — Navigation (`ReS-RMA-v2`, 96 neurons, 0 weight writes):** compares commanded vs measured motion to estimate LiDAR rotation, steering bias and delay.
     - *Result (`32,640` eps, PC 1):* mean **`+15.5 pts`** over 13 shift conditions vs the frozen navigator (exploratory summary). It is Holm-significant vs Frozen on 11/13. Versus a non-spiking CNN adapter it is numerically ≥ on 13/14 conditions (11 higher, 2 ties, 1 lower), but **0/14 differences are significant**. Pooled: +3.3 [+1.0, +5.7] pts (exploratory). The CNN was an older, un-retrained recipe, so this is not yet a fair architecture comparison.
   - **Helper 2 — Locomotion (`L-ReS-RMA`, 96 neurons, 0 weight writes):** compares commanded vs measured joint angles to estimate which leg is weak or whether the floor is slippery. A hand-designed torque compensation (Pathway A) then acts on it.
     - *Result (`8,640` loco eps):* mean task-failure change **−19.3 pts (float) / −20.3 pts (INT8)** across 9 shifts. Per condition the change ranges from **−59.4** (weak front-left leg) to **+6.2** (4 kg payload, worse). That **ties** the CNN adapter (−19.33 vs −19.21).
     - Forward heading drift on surviving weak-rear-leg walks drops ≈60 % (0.088 → 0.035 rad/s), which is a reduction, not elimination.
     - Caveats: these walkers are weaker than the archived ones, which inflates the gains. Part of the gain may come from Pathway A alone, and a control for that (X2) is running.
     - *Full stack (`3,780` eps, 45 paired units):* only on `nav_weak_RL_0.5`, goal-reaching rises from 4.4 % (8/180) to 21.1 % (L-ReS-RMA, 4.8×) and 33.3 % (L-Re-SMA, 7.6×). On dual-leg weakness, falls drop significantly, but the goal-reaching gain is n.s. On nominal navigation, L-ReS-RMA is −7.8 pts [−17.8, +3.9] and dynamic collisions rise 17.2 → 35.0 %.
   - **Helper 3 — Push-recovery reflex (`VSR`, 256 neurons, 0 weight writes, exploratory):** inspired by the brainstem balance reflex. Its gate is almost always off during calm standing (0.39 % duty) but on 20.8 % of the time while walking, and in weak-leg walking it fires before the kick.
     - *Result (post hoc, 4,752 VSR episodes):* overall survival **44.1 % (float) / 44.3 % (INT8) vs 48.7 % for the 44× more expensive MLP teacher**. On 4 rotating kicks while standing: float VSR 44.4 %, INT8 52.8 %, teacher 58.3 %, Frozen 18.1 %. The VSR was designed after seeing the first sweep and tested on the same seeds, so this is exploratory.
   - *(We also built **`Re-SMA`**, a plasticity comparator with only **704–896 plastic synapses** instead of 55,000–76,000. On navigation, v2 no longer collapses on steer_neg, and its mean gain is +11.2 pts (exploratory). On locomotion its weak-leg estimate is worse than guessing zero, so its full-stack gain looks like generic stiffening rather than fault inference.)*
4. **Why this matters for FPGA hardware (estimates, not yet synthesised):**
   - **Zero online weight writes**, so no weight-update datapath or stochastic-rounding hardware is needed.
   - **Simulated 8-bit integer (`INT8`) adapters** (PyTorch fake-quantisation of the adapter weights; the SNN and front end stay float). Navigation is equivalent to float within ±5 pts (90 % CI [−2.22, +0.67], fails the stricter ±2). Locomotion is within ±5 (90 % CI [−3.02, +0.83], fails ±2). Push recovery has no INT8-vs-float equivalence test, and single cells swing ±8–12 pts.
   - **Ternary spikes (`−1, 0, +1`)**, so multiplications become **add / subtract / skip** in FPGA logic.
   - **Activity rises under faults:** the nav adapter fires 10.4 % at nominal vs 29.2 % under shift (2.8×); the loco adapter 2.3×.

---

## PART 2 — 8 Key Terms Explained in 1 Line Each

| Term | Plain-English Meaning |
| :--- | :--- |
| **SNN / ALIF** | Spiking Neural Network with *Adaptive Leaky Integrate-and-Fire* neurons: neurons accumulate charge and fire a `1`-bit pulse only when crossing a threshold (which adapts up when busy). |
| **Reafference** | Biology term for *"expected sensory feedback vs. actual sensory feedback"*, e.g. "I told my front-right leg to bend 30°, it only bent 15°, so that leg is weak." |
| **`ReS-RMA`** | **Reafferent Spiking Rapid Motor Adaptation.** Our main candidate adapter: 96 spiking neurons infer the fault *in their live activity* with **zero weight changes**. |
| **`Re-SMA`** | **Reafferent Spiking Meta-Adaptation.** Our plasticity comparator: updates **704–896 readout synapses** online using a 3-factor local rule (`79×–86×` fewer synapses than e-prop/R-STDP). |
| **`VSR`** | **Vestibular Spiking Reflex.** A gated balance reflex for push recovery (exploratory, post hoc). |
| **`INT8` / `Q8.16`** | Fixed-point hardware math: weights stored as 8-bit integers (`−128..+127`), neuron voltages stored as 24-bit fixed-point numbers (no floating-point hardware). |
| **BRAM36 / DSP48 / LUT** | The 3 main resources inside an FPGA chip: **BRAM36** = on-chip SRAM blocks (stores weights), **DSP48** = hardware multiply-accumulate units, **LUT** = general logic fabric. |
| **HIL (Hardware-in-the-Loop)** | Running MuJoCo physics on your PC, sending sensor data over Ethernet/UDP to the FPGA board, letting the FPGA compute the SNN + adaptation, and sending the action back live. |

---

## PART 3 — 6 Questions Prof. Hatzilygeroudis Might Ask (Ready Answers)

1. **"If your `ReS-RMA` weights are frozen online, is it still 'adaptation'?"**
   - *"It is in-context adaptation, as in Rapid Motor Adaptation: the spiking neurons' states track the fault online within about 0.2–1 s without changing weights. We also compare against `Re-SMA`, which uses online 3-factor synaptic plasticity on 704–896 readout synapses. I should add that the corrections themselves go through hand-designed pathways, and a control that tests those pathways with a simple hand-crafted estimator is running now."*
2. **"Why didn't standard R-STDP or e-prop work earlier?"**
   - *"A scalar reward does not tell 55,000+ synapses which joint or sensor shifted, and on the strong SNN v2 the rules were at best protective. The estimated hardware cost is also high: about 117 BRAM36 / 126 DSP48 for the F2 engine including the forward core. Moving adaptation to a low-dimensional reafferent estimate avoids weight updates, though whether it beats a plain hand-crafted estimator is what we are testing next."*
3. **"Why is an SNN better than a normal CNN here?"**
   - *"So far we cannot say it is better. Against a non-spiking 1D-CNN adapter, the spiking adapter is numerically ahead on 11 of 14 navigation conditions but none of the differences is significant, and on locomotion they tie. The CNN was also trained with an older, smaller recipe. What the spiking adapter does have is lower estimated energy: about 2.9× less than a streaming CNN by our analytic model. A matched CNN baseline is next."*
4. **"Did you test it in real integer hardware precision, or just PyTorch floats?"**
   - *"In simulation: we fake-quantised the adapter weights to INT8 with 24-bit Q8.16 states in PyTorch, inside closed-loop MuJoCo; the main SNN and front end stayed float. Navigation and locomotion are equivalent to float within ±5 pts, but not within the stricter ±2. Nothing has run on an FPGA yet."*
5. **"Why do you need a physical FPGA now if simulation already works?"**
   - *"Synthesis and place-and-route don't need a board. The free Vivado/Vitis licence covers them (`fpga/README.md` §5b), so I can get real LUT/BRAM/DSP reports first. The board is needed for Hardware-in-the-Loop latency (H3d) and for power: H3a compares the PL against event-driven code on the board's ARM, and H3e (expected negative) checks whether static board power dominates."*
6. **"Can it run on a real robot later?"**
   - *"Possibly, as a bonus. The Go2 Sport-Mode SDK accepts velocity commands over Ethernet, and our navigator's 4 discrete actions map onto velocity commands. That would be an optional demo after HIL."*

---

## PART 4 — FPGA Hardware Guide: What Exists, What Fits, What to Ask

### Back-of-envelope estimates (no synthesis yet)

All numbers below are **analytic estimates** (BRAM ≈ int8 parameters ÷ 4608; DSP counts hard-coded in the Track 3 energy scripts). There is **no HLS code for any Track 3 module yet**; only the older F1/F2 cores exist (C-sim bit-exact).

| Module | Weights (`int8`) | On-Chip BRAM36 (est.) | DSP48 (est.) | Online Weight Writes | Source |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Nav Base (`SNN v2`)** | 317,952 | 81 (F1 frozen inference) | ≈22 (F2 forward-core table; the 32 in the Track 3 scripts is hard-coded) | 0 | `fpga/README.md` §4, F2 `resource_estimate.md` |
| **Nav Adapter (`ReS-RMA-v2-INT8`)** | 12,576 adapter + 17,440 manifold | +7 | +6 (hard-coded) | **0** | D42/D43 estimate |
| **Loco Base (`PopSAN t2c_sp`)** | 217,344 | ~52 (**guess, no source**; weights alone ÷ 4608 ≈ 48) | ~24 (**guess, no source**) | 0 | — |
| **Loco Adapter (`L-ReS-RMA-INT8`)** | 13,632 | +3 | +6 (hard-coded) | **0** | D43 estimate |
| **Push Reflex (`VSR-INT8`)** | 24,832 | ≥6 by the ÷4608 rule (archive says +2) | not estimated | **0** | — |
| **Both adapters (D43 total, nav + loco)** | — | **+10** | **+12** | **0** | D43 (estimate) |
| **Full stack, both layers + VSR** | ≈603,776 | **≈148–152 BRAM36** | ≈58–72 (partly guessed) | **0** | sum of the rows above |

Full stack ≈148–152 BRAM36 is **more than** a Zynq-7020 (140) and more than a KV260 without its UltraRAM (144). It fits an **Ultra96-V2 (ZU3EG: 216 BRAM36, 360 DSP)**, or a KV260 if the loco weights go into URAM.

*(For comparison: the F2 plasticity engine is an estimated **117 BRAM36 / 126 DSP48** for the **whole engine**, i.e. forward core + ThreshAdapt + e-prop, C-sim only. ThreshAdapt alone is ≈5 BRAM / 2 DSP. On SNN v2, e-prop gave no gain (−0.4).)*

### Which FPGA Boards Work (and Which Do Not)

| Tier | Board (Chip) | Resources (LUT / BRAM36 / DSP) | Fits Your Thesis? (estimate) | Approx. Price (EU) | Notes |
| :---: | :--- | :--- | :--- | :---: | :--- |
| **Good to order** | **AMD Kria KV260 Vision AI Starter Kit** *(Zynq UltraScale+ K26)* | 117k LUT / **144 BRAM + 64 UltraRAM** / **1,248 DSP** | Nav stack and loco stack yes. **Both layers together only if loco weights go into URAM** (≈148–152 BRAM-equivalents > 144 BRAM) | **~€250–280** *(+ €20 PSU)* | Quad ARM A53, Ubuntu, Gigabit Ethernet, on-board power monitoring, PYNQ support. |
| **Also fits both layers** | **Avnet Ultra96-V2** *(Zynq UltraScale+ ZU3EG)* | 70k LUT / **216 BRAM** / 360 DSP | Yes, ≈70 % BRAM for the full-stack estimate | check price | Same chip family as the F2 ZU3EG column in `fpga/README.md`. |
| **Great if in lab** | **TUL PYNQ-Z2**, **PYNQ-Z1** *(Zynq-7020)* | 53k LUT / **140 BRAM** / 220 DSP | Nav stack (≈88–91 BRAM) **or** loco stack, **not both** | ~€150–200 | Common in labs. Gigabit Ethernet + Python PYNQ. Needs an external INA260/INA228 power sensor (~€18). |
| **Great if in lab** | **Digilent Arty Z7-20** or **ZedBoard** *(Zynq-7020)* | 53k LUT / **140 BRAM** / 220 DSP | Same chip as PYNQ-Z2: one layer at a time | ~€300–340 | Don't *buy* one new when a KV260 is cheaper and larger, but borrowing is fine. |
| **Luxury if in lab** | **ZCU102 / ZCU104** *(Zynq UltraScale+)* | 230k–274k LUT / 312–912 BRAM / 1,728–2,520 DSP | Yes, with lots of headroom | €1,500–3,000 | Only if the lab already owns one. Built-in PMBus power rails. |
| **Too small** | **Basys 3, Arty A7-35T** *(Artix-7 35T)*, **Zybo Z7-10** *(Zynq-7010)* | 17–21k LUT / **50–60 BRAM** / 80–90 DSP | No: `SNN v2` alone needs ≈81 BRAM36 | — | Avoid borrowing these; weights won't fit on-chip. |

### Optional €18 Accessory (Only Needed for PYNQ-Z2 / Arty Z7-20)
- **Adafruit INA260** (or **INA228**) I2C current/voltage/power breakout (~€18) + a DC breakout cable + jumper wires. It plugs into the board's I2C pins so you can log milliwatts from Python.

---

## PART 5 — How to Approach Prof. Hatzilygeroudis (5-Minute Meeting Script)

1. **Open with progress (30 sec):**
   > *"Professor, the simulation side of the thesis is largely complete. Track 3 alone ran about 80,000 MuJoCo episodes. The navigation and locomotion suites had their design locked in advance; the push-recovery reflex (about 4,750 episodes) was added afterwards, so I treat it as exploratory. I made an 81-second video showing the robot under sensor faults, weak legs and pushes. Can I show it to you?"*
2. **Play `thesis_demo_reel.mp4` on your laptop (≈81 s).**
   - The clips are selected best-case episodes. Say so once, and point at the spike rasters and the weak-leg recovery.
3. **Give the 30-second summary right after the video:**
   > *"Classic R-STDP and e-prop were at best protective on our strong pretrained SNN and need large weight-update circuits. Freezing the main SNN weights and adding small reafferent spiking adapters gives large gains on rotated LiDAR and steering bias, and big cuts in weak-leg failures. Against a CNN adapter it is a tie so far, at an estimated ≈3× lower adapter energy. INT8 adapter quantisation is equivalent to float within ±5 pts in simulation. Two control experiments are running now: one against the properly locked D34 baseline, and one that tests whether a simple hand-crafted estimator does as well."*
4. **Make the concrete hardware ask (1 min):**
   > *"The big remaining piece is Milestone M7′/M8: synthesising the INT8 spiking core in Vitis HLS / Vivado (I can do that on my PC with the free licence), then Hardware-in-the-Loop over Ethernet with MuJoCo, and power measurement: PL vs the same network as event-driven code on the board's ARM, plus idle vs active power.*
   > *First, **do we already have a Zynq-7020 board (PYNQ-Z1/Z2, Arty Z7-20, ZedBoard) or a Zynq UltraScale+ board (KV260, Ultra96-V2, ZCU104) in the lab** that I could borrow?*
   > *A Zynq-7020 runs one layer at a time (navigation or locomotion). If we want both on one chip, the options are an **Ultra96-V2** or a **KV260 (~€260 + power supply)** with the locomotion weights in UltraRAM. (If the budget is tight, a **PYNQ-Z2 ~€170 + an €18 INA260 power sensor** is enough for the navigation stack.)"*
5. **Close cleanly:**
   > *"The older HLS C++ forward core already passes bit-exact C-simulation in the repo. While we sort out the board, I will write HLS versions of the new INT8 adapters, which don't exist yet, and run synthesis to replace my estimates with real numbers."*

---

## PART 6 — Honest limitations (say these before he finds them)

1. **The "D34" baseline in the Track 3 runs was not the locked D34** (different gate and integral settings, close to a variant S5 rejected). All "beats D34" claims are suspended until the re-baseline (X1) reports.
2. **The CNN comparison is not matched.** The CNN reused an older training recipe with ≈3× fewer samples, a shorter receptive field, and nonzero output at nominal. The spiking adapter is not significantly better on any condition.
3. **"Unseen" shifts are held-out combinations of the trained families.** Each family (LiDAR rotation, steering bias, latency) has its own hand-designed correction pathway. There are no new kinds of shift. No test-time information leak was found.
4. **Locomotion gains go through a hand-designed torque compensation (Pathway A).** A simple hand-crafted estimator may get most of the gain; that control (X2) is running. The fresh walkers are also weaker than the archived walker, which inflates the gains.
5. **Statistics.** Many headline numbers (mean Δ, "% of oracle", CNN contrasts) were not pre-registered and are exploratory. Two pre-registered navigation hypotheses (in-family, OOD composition) fail as written, and one pre-registered condition was dropped. Full stack has 45 paired units: nominal safety cannot be claimed (dynamic collisions roughly doubled, success −7.8 [−17.8, +3.9]).
6. **Push recovery (VSR) is post hoc** (designed after the first sweep, same seeds, teacher rows triplicated) and stays below the teacher overall (44 % vs 49 %).
7. **INT8 is simulated** (PyTorch fake-quant of the adapters), equivalent within ±5 pts, not ±2. **All energy, BRAM and DSP numbers are analytic estimates**; no synthesis, no HLS for Track 3, nothing has run on a board.
8. **Platform.** Track 3 ran on PC 1 with MuJoCo 3.10.0 (project pin 3.17.0). Comparisons to earlier W1/W2 archives are cross-platform.
