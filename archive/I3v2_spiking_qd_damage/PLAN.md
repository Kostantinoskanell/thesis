# I3v2 PLAN — Spiking Quality-Diversity Damage-Recovery Repertoire (Ice & Dead-Leg Limp)

Written and locked 2026-12-17 before any I3v2 training or evaluation.  
Directly solves the `I3` dead-leg wall (`archive/I3_dead_leg/`: gain-boosting a dead/saturated leg fails) and connects our purely-spiking neuromorphic quadruped stack to **Prof. Chatzilygeroudis’s Quality-Diversity / Reset-Free Trial-and-Error damage-recovery paradigm** (Allard, Smith, Chatzilygeroudis et al., *ACM TELO* 2023).

## 1. Purely-Spiking 3-Gait Repertoire (`DirectSNN`, Same Architecture & FPGA Footprint as `S*`)
Every gait in the repertoire is a standalone **100 % purely-spiking `DirectSNN`** (`48+187 → 64 → 256 → 256 → 256 → 12`, `T=2`, no MLP at runtime):
1. **`G0` (Healthy Stair-Climbing `S*`):** Existing locked `assets/t1_terrain/t1s_final/S_star_g1none_it150.pt`.
2. **`G1` (Spiking Ice Gait, `sstar_ice_qd.pt`):** Pure PPO RL fine-tune of `S*` in Isaac Lab (`2,048` envs, `150` iters) on ultra-slippery ice (`static_friction ∈ [0.08, 0.22]`, `dynamic_friction ∈ [0.06, 0.18]`, zero teacher imitation).
3. **`G2` (Spiking 3-Legged Dead-RL Limp, `sstar_deadRL_qd.pt`):** Pure PPO RL fine-tune of `S*` in Isaac Lab (`2,048` envs, `150` iters) with the Rear-Left leg (`RL_hip/thigh/calf`) severely damaged or completely dead (`g_RL ∈ {0.0, 0.05..0.20}` torque/PD scale, zero teacher imitation).

## 2. Online Spiking Reafference Trial-and-Error Selector (MuJoCo Sim-to-Sim, Disjoint Seeds `202000–202015`)
In real MuJoCo (`Go2TerrainSim`, flat terrain, `16` eps/condition × `4` conditions = `64` eps/arm):
* **Fault Conditions (onset at `t = 1.5 s` mid-walk!):**
  1. `healthy` (`μ = 1.0`, `g_RL = 1.0`)
  2. `ice_012` (`μ = 0.12`, `g_RL = 1.0`)
  3. `weak_RL_020` (`μ = 1.0`, `g_RL = 0.20`)
  4. `dead_RL_000` (`μ = 1.0`, `g_RL = 0.0` — completely dead Rear-Left leg!)
* **Online Trial-and-Error Selector (onboard-only, zero privileged info):**
  * Monitors two physical reafference residuals: (a) **RL joint tracking residual** (`|q_target_RL − q_meas_RL|`) vs. healthy legs (detects damaged/dead RL leg in `< 0.4 s`!), and (b) **forward slip / yaw-wobble residual** (`|v_cmd − v_meas|` + roll/yaw instability, detects ice!).
  * Compares **4 arms** head-to-head:
    1. **`Single S*` (no switching)** — baseline
    2. **`Heuristic-Boost` (`I3` gain boost on weak leg)** — fails on `dead_RL_000` (`0 × boost = 0`)
    3. **`Spiking Reafference QD Selector` (ours, onboard-only)** — switches between `{G0, G1, G2}` using reafferent fault detection + trial-and-error confirmation
    4. **`Oracle Gait Switcher`** — upper bound knowing exact fault onset

## 3. Hypotheses & Visual Verification
* **H1 (3-Legged Spiking Walk Works!):** `G2` (`sstar_deadRL_qd.pt`) walks forward (`≥ 2.0 m`) on a **completely dead Rear-Left leg (`g_RL = 0.0`)** in real MuJoCo with `< 25 %` falls (vs. `Single S*` and `Heuristic-Boost` collapsing!).
* **H2 (Ice Survival):** `G1` (`sstar_ice_qd.pt`) improves crossing & reduces falls/slip on `ice_012` (`μ = 0.12`) over `Single S*`.
* **H3 (Online QD Selection):** `Spiking Reafference QD Selector` recovers `≥ 70 %` of the `Oracle` gain across all 4 conditions with `0 %` false-switch harm on `healthy`.
* **Visual Verification:** Side-by-side MuJoCo GIF + contact strip of **Single `S*` collapsing on dead RL leg (`0.0×`)** vs. **Spiking QD Repertoire switching to `G2` and limping forward on 3 legs**!
