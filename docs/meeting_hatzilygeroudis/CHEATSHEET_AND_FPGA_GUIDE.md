# Simple Study Cheat-Sheet & FPGA Meeting Guide (Prof. Hatzilygeroudis)

Read this once before your meeting — it explains **everything your thesis does in plain English**, gives you **2-sentence answers to every tough question**, and tells you **exactly what FPGA hardware to check in the lab or ask to order**.

---

## PART 1 — The Whole Thesis in 2 Minutes (No Jargon!)

Imagine a **Unitree Go2 robot dog** navigating a room full of static and moving obstacles inside a real physics simulator (MuJoCo). Instead of standard heavy neural networks, it runs **two brain-inspired Spiking Neural Networks (SNNs)** that communicate with sparse electrical pulses ("spikes"):

```
  [LiDAR + Goal] ──▶  TOP BRAIN (25 Hz SNN Navigator)    ──▶ "Go forward / turn left"
                            ▲
                    Helper 1: ReS-RMA-v2
                (fixes twisted LiDAR, steering drift, lag)
                            │
                            ▼
  [Joints + IMU] ──▶ BOTTOM BRAIN (50 Hz Spiking Walker) ──▶ 12 Leg Motor Torques
                            ▲
                 Helper 2: L-ReS-RMA   +   Helper 3: VSR
            (fixes weak/broken legs & ice)  (catches 150–300 N kicks!)
```

### The Story in 4 Simple Steps (Memorize These 4!)
1. **The Problem:** Real robots break or get disturbed mid-mission — a LiDAR sensor twists `30°`, steering drifts, a leg motor loses 50% power, the floor turns to ice, or someone kicks the robot sideways.
2. **What Failed First (Chapters 5–9 — Our Motivation):** Standard textbook neuromorphic online learning (**R-STDP** and **e-prop** — changing 55,000–76,000 neural weights on the fly while walking) **failed across 400,000+ test episodes**.
   - *Why?* One scalar reward ("you fell!" or "you crashed!") cannot tell 55,000 weights *which* weight was wrong, and rewriting 55,000 weights every step burns huge FPGA memory and DSPs.
3. **Our Novel Solution (Track 3 — Freeze the Brains, Add 3 Tiny Spiking Helpers):**
   Instead of rewriting the **535,000 weights** inside the two main brains, we **FREEZE 100% of them** and plug in **3 tiny spiking helper modules** driven by **Reafference** (*comparing what the robot TOLD its body to do vs. what ACTUALLY happened*):
   - **Helper 1 — Navigation (`ReS-RMA-v2`, 96 neurons, 0 weight writes):** Watches commanded velocity vs. actual LiDAR/gyro motion → instantly spots twisted LiDAR, steering drift, or delay → gently shifts how the Top Brain reads LiDAR and fires spikes.
     - *Result (`32,640` eps):* **`+15.5 pts` average recovery** (85% of a cheating Oracle), **beats a standard non-spiking CNN on 13 out of 14 tests** while using **`13×` less adapter energy**!
   - **Helper 2 — Locomotion (`L-ReS-RMA`, 96 neurons, 0 weight writes):** Watches commanded joint angles vs. actual joint angles → instantly identifies *which* leg is weak (even unseen dual-leg weakness or mid-stride leg swaps!) or if the floor is icy → boosts torque on only the weak leg.
     - *Result (`12,420` eps):* Cuts failure by **`−20` to `−59 pts`**, slashes heading drift **`7.3×`**, beats non-spiking CNN at **`13.7×` less energy**, and makes **full-stack navigation jump `4.8×–7.6×`**!
   - **Helper 3 — Push-Recovery Reflex (`VSR`, 256 neurons, 0 weight writes):** Inspired by the mammalian **brainstem balance reflex**. Sleeps **99.6% OFF** during calm standing (`~0 nJ`) and wakes in **20 ms (1 tick)** when a `150–300 N` kick hits → fires a fast balance step.
     - *Result (`15,840` eps):* Matches the **`44×` heavier MLP teacher** on standing (`58.3%`), walking (`50.0%`), 4 rotating `182 N` kicks (`52.8%` vs Frozen `18.1%`), AND broken-leg kicks (`54.2%`)!
   - *(We also built **`Re-SMA`** — a tiny genuine-plasticity comparator with only **704–896 plastic synapses** instead of 55,000–76,000 — proving that when you confine plasticity to a tiny latent bottleneck, even synaptic plasticity works!)*
4. **Why This Is Huge for FPGA Hardware:**
   - **Zero online weight writes** (no complex floating-point / stochastic-rounding weight-update hardware!).
   - **Already proven in 8-bit integer (`INT8`)** with **zero accuracy loss** in closed-loop physics!
   - Uses **ternary bipolar spikes (`−1, 0, +1`)** → multiplication becomes simple **add / subtract / skip** in FPGA LUTs!
   - **Wake-on-fault sparsity:** Quiet when healthy (`2.3×–2.8×` more spikes only when a fault hits; VSR is `99.6%` OFF while standing!).

---

## PART 2 — 8 Key Terms Explained in 1 Line Each

| Term | Plain-English Meaning |
| :--- | :--- |
| **SNN / ALIF** | Spiking Neural Network with *Adaptive Leaky Integrate-and-Fire* neurons: neurons accumulate charge and fire a `1`-bit pulse only when crossing a threshold (which adapts up when busy). |
| **Reafference** | Biology term for *"expected sensory feedback vs. actual sensory feedback"* — e.g., "I told my front-right leg to bend 30°, it only bent 15° → that leg is weak!" |
| **`ReS-RMA`** | **Reafferent Spiking Rapid Motor Adaptation.** Our flagship adapter: 96 spiking neurons infer the fault *in their live electrical activity* with **zero weight changes**. |
| **`Re-SMA`** | **Reafferent Spiking Meta-Adaptation.** Our plasticity comparator: updates **704–896 tiny readout synapses** online using a 3-factor local rule (`79×–86×` fewer synapses than e-prop/R-STDP). |
| **`VSR`** | **Vestibular Spiking Reflex.** Our wake-on-impact brainstem reflex that sleeps when calm and fires a 20 ms balance step when the robot is kicked. |
| **`INT8` / `Q8.16`** | Fixed-point hardware math: weights stored as 8-bit integers (`−128..+127`), neuron voltages stored as 24-bit fixed-point numbers (no slow floating-point hardware!). |
| **BRAM36 / DSP48 / LUT** | The 3 main resources inside an FPGA chip: **BRAM36** = fast on-chip SRAM blocks (stores weights), **DSP48** = hardware multiply-accumulate units, **LUT** = general logic fabric. |
| **HIL (Hardware-in-the-Loop)** | Running MuJoCo physics on your PC, sending sensor data over Ethernet/UDP to the real FPGA board, letting the FPGA compute the SNN spikes + adaptation, and sending the motor action back live. |

---

## PART 3 — 6 Questions Prof. Hatzilygeroudis Might Ask (Ready Answers)

1. **"Wait — if your `ReS-RMA` weights are frozen online, is it still 'adaptation'?"**
   - *"Yes — it's dynamical in-context adaptation (like Rapid Motor Adaptation / cerebellar working memory): the spiking neurons' membrane states adapt online in 0.2–1 s without changing weights. And we ALSO compare directly against `Re-SMA`, which uses genuine online 3-factor synaptic plasticity on 704–896 readout synapses, showing where each wins."*
2. **"Why didn't standard R-STDP or e-prop work earlier?"**
   - *"Because scalar reward doesn't tell 55,000+ synapses which joint or sensor shifted, and updating that many weights on hardware requires `33 BRAM / 94 DSP` and stochastic rounding. Moving adaptation to a low-dimensional reafferent bottleneck solved both the accuracy wall and the hardware wall."*
3. **"Why is an SNN better than a normal CNN here?"**
   - *"In our controlled comparison against a non-spiking 1D-CNN (`CNN-RMA`), our dual-bank bipolar spiking adapter actually beat the CNN on 13/14 navigation shifts and matched/beat it on locomotion — while using **13× less adapter energy** and firing sparsely only when a fault occurs."*
4. **"Did you test it in real integer hardware precision, or just PyTorch floats?"**
   - *"We already tested full closed-loop `INT8` weights + 24-bit `Q8.16` neuron states across thousands of MuJoCo episodes on navigation, locomotion, and push recovery — statistically equivalent to float (TOST ±2 pts pass on navigation; actually #1 online arm on locomotion!)."*
5. **"Why do you need a physical FPGA now if simulation already works?"**
   - *"Because right now all our energy (`13×`, `44×`) and latency numbers are analytical 45 nm estimates. To finish Hypothesis H3 rigorously, we need real Vivado place-and-route LUT/BRAM/DSP reports, real Hardware-in-the-Loop timing over Ethernet, and real measured Watts/Joules on an actual chip vs. CPU/GPU."*
6. **"Can it run on a real robot later?"**
   - *"Yes — the Unitree Go2 Sport-Mode SDK accepts `[vx, vy, vyaw]` over Ethernet, so once the FPGA runs our Navigation SNN + `ReS-RMA-v2-INT8`, we can optionally do a live Sport-Mode demo on the lab Go2 as a bonus."*

---

## PART 4 — FPGA Hardware Guide: What Exists, What Fits, What to Ask

### Exact Silicon Footprint of Your Thesis Stack (`INT8 + Q8.16`)
| Module | Weights (`int8`) | On-Chip BRAM36 | DSP48 | Online Weight Writes |
| :--- | :---: | :---: | :---: | :---: |
| **Nav Base (`SNN v2`)** | 317,952 | 84 | 32 | 0 |
| **Nav Adapter (`ReS-RMA-v2-INT8`)** | 30,016 | +7 | +6 | **0** |
| **Loco Base (`PopSAN t2c_sp`)** | 217,344 | ~52 | ~24 | 0 |
| **Loco Adapter (`L-ReS-RMA-INT8`)** | 13,632 | +3 | +6 | **0** |
| **Push Reflex (`VSR-INT8`)** | 24,832 | +2 | +4 | **0** |
| **Navigation Stack Total** | 347,968 | **91 BRAM36** | **38 DSP48** | **0** |
| **BOTH Layers Combined (Full Stack)** | 603,776 | **~148 BRAM36** *(or 91 BRAM + 20 URAM)* | **~72 DSP48** | **0** |

*(Compare to older F2 e-prop plasticity alone: **117 BRAM36 / 126 DSP48** just for navigation — and zero accuracy gain!)*

### Which FPGA Boards Work (and Which Ones Do NOT!)

| Tier | Board (Chip) | Resources (LUT / BRAM36 / DSP) | Fits Your Thesis? | Approx. Price (EU) | Notes |
| :---: | :--- | :--- | :--- | :---: | :--- |
| **BEST TO ORDER** | **AMD Kria KV260 Vision AI Starter Kit** *(Zynq UltraScale+ K26)* | 117k LUT / **144 BRAM + 64 UltraRAM** / **1,248 DSP** | **YES — BOTH Nav + Loco + VSR simultaneously on 1 chip!** | **~€250–280** *(+ €20 PSU)* | **Cheaper than Arty Z7-20!** Quad ARM A53, Ubuntu Linux, Gigabit Ethernet, **built-in power monitoring**, official PYNQ support! |
| **GREAT IF IN LAB** | **TUL PYNQ-Z2** *(Zynq-7020)* | 53k LUT / **140 BRAM** / 220 DSP | **YES — Nav stack (65% BRAM) & Loco stack individually!** | ~€150–200 | Very common in university labs! Gigabit Ethernet + Python PYNQ. Needs ~€18 external INA260/INA228 power sensor. |
| **GREAT IF IN LAB** | **Digilent Arty Z7-20** or **ZedBoard** *(Zynq-7020)* | 53k LUT / **140 BRAM** / 220 DSP | **YES — identical chip to PYNQ-Z2** | ~€300–340 | Don't *buy* Arty Z7-20 new when KV260 is cheaper & 5× bigger — **but gladly borrow one if the lab already owns it!** |
| **LUXURY IF IN LAB** | **ZCU102 / ZCU104** *(Zynq UltraScale+)* | 230k–274k LUT / 312–912 BRAM / 1,728–2,520 DSP | **YES — massive headroom** | €1,500–3,000 | Only if the lab already owns one — built-in PMBus power rails! |
| **❌ TOO SMALL** | **Basys 3, Arty A7-35T, Zybo Z7-10, PYNQ-Z1** *(Artix-35T / Zynq-7010)* | 20k LUT / **50–60 BRAM** / 80–90 DSP | **NO — `SNN v2` needs 91 BRAM36!** | — | **Politely avoid borrowing these** — weights won't fit on-chip without slow DDR spilling. |

### Optional €18 Accessory (Only Needed if Using PYNQ-Z2 / Arty Z7-20)
- **Adafruit INA260** (or **INA228**) I2C High-Side Current/Voltage/Power Breakout (~€18) + standard USB-A/DC breakout cable + jumper wires → plugs into the board's Pmod/Arduino I2C pins to log real milliwatts directly in Python!

---

## PART 5 — Exactly How to Approach Prof. Hatzilygeroudis (5-Minute Meeting Script)

1. **Open with progress (30 sec):**
   > *"Professor, the entire simulation side of the thesis is now complete and pre-registered across over 80,000 episodes. I made a 90-second video showing the robot adapting live to sensor faults, broken legs, and kicks — can I show it to you?"*
2. **Play `thesis_demo_reel.mp4` on your laptop (85 sec).**
   - Let the 3D MuJoCo robots, live spiking rasters, and 4-kick gauntlet do the heavy lifting! You barely have to talk while it plays — just point once at the green wake-on-impact pulses and the broken-leg recovery!
3. **Give the 30-second punchline right after the video:**
   > *"Earlier we showed that classic R-STDP and e-prop fail on strong pretrained SNNs and need huge weight-update circuits. By freezing the main SNN weights and adding these tiny reafferent spiking adapters, we beat a non-spiking CNN at 13× lower estimated energy — and we already verified full `INT8` fixed-point precision in closed loop."*
4. **Make the concrete, easy-to-approve Hardware Ask (1 min):**
   > *"Now the only big piece left is Milestone M7′/M8 — synthesizing our `INT8` spiking core in Vitis HLS / Vivado, running Hardware-in-the-Loop over Ethernet with MuJoCo, and measuring real Watts/Joules vs. CPU and GPU.*
   > *First, **do we already have a Zynq-7020 board (like a PYNQ-Z2, Arty Z7-20, or ZedBoard) or a Zynq UltraScale+ board (KV260 / ZCU104) in the lab** that I could borrow?*
   > *If we don't have one with at least 140 BRAM blocks free, the best value option to order is an **AMD Kria KV260 Starter Kit (~€260 + power supply)** — it's actually cheaper than an Arty Z7-20, fits BOTH navigation and locomotion SNNs on one chip simultaneously, runs Ubuntu + Ethernet out of the box, and has onboard power monitoring. (Or if budget is tighter, a **PYNQ-Z2 ~€170 + an €18 INA260 power sensor** also fits cleanly.)"*
5. **Close cleanly:**
   > *"I already have the older HLS C++ core passing bit-exact C-simulation in the repo, so while we sort out the board I will port the new `ReS-RMA-v2-INT8` and `L-ReS-RMA+VSR-INT8` adapters into Vitis HLS so we're ready to flash it on day one."*
