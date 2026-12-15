# L-C5 plan: can the T1 spiking terrain walker S_star replace the L9 spiking walker under the SNN v2 navigator?

Written 2026-12-15 ~13:25 EET, before any evaluation episode (seeds 170000+). The sha256 of this file is in
`PLAN.sha256`. Nothing below may change after that hash; any deviation is logged in README "Deviations".

## 0. Baseline caveat (read first)
* **The best L9-based stack (L-C2, `data/lc2_final/lc2_s{k}.pt`) is not on this PC.** The L9 originals
  (`data/l9_final/t2c_sp_s{k}.pt`) and the L-C4 walkers are not here either. The coordinator confirmed that no copy
  exists on Windows or WSL.
* **Baseline (b) is therefore `assets/lrtma/t2c_sp_s{k}.pt`.** These are three L9-recipe walkers (PopSAN T2, carry,
  λ 0.3) trained for L-RTMA, the same weights F5 used.
  - The L-RTMA README records that they are **weaker than the archived t2c_sp**: full-stack Frozen `nav_none`
    63.9 % vs 75.1 % in L-C.
  - So "(c) non-inferior to (b)" does **not** show that S_star is at least as good as the best L9 stack (L-C2 76.4 %,
    L-C t2c_sp 75.1 %).
* **Two descriptive bridges to the archived stacks** (neither is a paired comparison with the archived stacks):
  1. **Teacher anchor (t).** The Playground MLP teacher walker (= L-C arm b) is run on the same seeds here. S_star −
     teacher (paired, this PC) can be set beside the archived gaps:
     - L-C t2c_sp − teacher: −5.9 [−7.4, −4.3];
     - L-C2 LC2 − teacher: −5.0 [−6.4, −3.6].
  2. **Archived numbers.** The README will list the archived L-C / L-C2 success, fall and collision rates next to
     ours. Their seeds, walker weights, OS and MuJoCo version (3.17 vs 3.10) differ, so they are context only.
* **The throughput pilot outcomes were seen before this plan was written.** Pilot: 6 units, seeds 178000–178024 and
  179000–179024, nets 0–1, arms a / b_l9 / c_sstar; success a 88 %, b 68 %, c 84 % of 50 each. The 8 smoke-test
  episodes (seeds 179900–179903) were seen too. All of these seeds are disjoint from the evaluation seeds.

## 1. Arms (same frozen navigator, paired env seeds)
All arms use the Go2NavEnv D3 arena, the p2_shifts `none` config, and lc_core.run_episode (hash-locked L-C episode
logic, used read-only).

| arm id | role | walker | notes |
|---|---|---|---|
| `a_kin` | (a) upper bound | kinematic unicycle | lc_core arm a_kin |
| `b_l9` | (b) **baseline** | L9-recipe `t2c_sp_s{k}` (assets/lrtma), float | lc_core arm c_snn with WALKER_CKPT = assets/lrtma; Playground Go2, 250 Hz physics |
| `c_sstar` | (c) **test** | T1 S_star (`S_star_g1none_it150.pt`) | **primary**; height scan sees floor + cylinders + walls |
| `c2_sstar_fl` | secondary, descriptive | S_star | floor-only height scan |
| `t_teacher` | descriptive anchor | Playground MLP teacher walker | = L-C arm b |
| `b_l9_ice`, `c_sstar_ice` | robustness, descriptive | as b / c | floor μ 0.15 from t = 0 |
| `b_l9_weak`, `c_sstar_weak` | robustness, descriptive | as b / c | rear-left kp, kd and torque limit × 0.6 from t = 0 |

**Walker–navigator pairing.** Walker seed k goes with navigator net k (L-C rule) for the L9 walkers. S_star is a single
network and is used under all three nets.

## 2. Integration decisions (details and evidence in README)
1. **Command interface.**
   - The navigator's ACTIONS command (vx, vy, wz) goes **directly** into S_star's 3-dim command observation slot:
     body-frame m/s and rad/s, z-up, + = left (CCW).
   - The bridge's heading controller is removed.
   - Isaac cfg: `heading_command: true`, `rel_heading_envs: 1.0`, ranges lin_vel_x/y ±1.0, ang_vel_z ±1.0. During
     training the yaw command was always clip(0.5 · heading error, ±1), i.e. inside [−1, 1]. The navigator's ±1.0 rad/s
     at 0.3 m/s and its 0.6 m/s forward are inside the trained ranges.
   - Sign check: `results/cmdcheck.json`.
2. **Height scan.** Primary (c): rays hit geom group 0 (floor) and group 4 (cylinders 0.51 m tall, walls 0.5 m), so the
   walker sees them as walls. Secondary (c2): floor only, as in the T1 bridge.
3. **Physics and timing.**
   - S_star runs on the T1 bridge model: Menagerie Go2, PD 25 / 0.5 with the Isaac DC-motor box, action scale 0.25,
     dt 0.005 with 4 sub-steps, decimation 4 = 50 Hz.
   - Stiff foot contact, no joint damping or frictionloss, floor priority 0 (the foot's friction 0.8 / condim 6 governs).
   - Navigator 25 Hz, walker 50 Hz, command held for 2 walker ticks (zero-order hold, as L-C).
   - Proof that the arena model is the validated bridge model: closed-loop S_star rollout on the arena model
     (obstacles parked) vs `Go2TerrainSim(build_model(None))`, max |Δqpos| = 0.0 over 300 steps (`lc5_core.parity_check`).
4. **Terminations** are Go2NavEnv's, for every arm: obstacle or wall contact = collision; base height < 0.15 m or
   up_z < 0.3 = fall; goal radius 0.6 m; 60 s limit. T1's trunk-floor contact is logged as `base_contacts`
   (diagnostic, not a termination).
5. **Ice.**
   - L9 mechanism (`mujoco_walker.apply_shift` / Go2NavEnv): floor priority 2, floor sliding friction 0.15.
   - Applied to both walkers from t = 0.
   - S_star never trained below μ 0.3.
6. **Weak leg.** L9 / L-B mechanism: kp, kd and torque limit of RL hip/thigh/calf × 0.6.
   - (b): `apply_shift(model, Shift(weak_leg="RL", weak_gain=0.6))` on the position servos.
   - (c): the PD runs in Python, so KP, KD, SAT and ELIM of the 3 RL joints are scaled by 0.6.

## 3. Seeds, size, units
* **Seeds.** Env seed for net k, index i: 170000 + 1000 k + i (fresh range; L-C scheme).
* **Unit** = (net, block of 25 consecutive i). Block b = i in [25 b, 25 b + 25).
* **Nominal arms** `a_kin, b_l9, c_sstar, t_teacher, c2_sstar_fl`:
  - blocks 0–39 × nets 0–2 = **3000 episodes per arm** (the L-C size; 120 units per arm);
  - sized from the measured throughput (6 workers: about 1.1 / 1.7 / 3.3 s per episode for a / b / c), roughly 1.5 h.
* **Robustness arms** (`*_ice`, `*_weak`): blocks 0–3 × nets 0–2 = **300 episodes per arm** (12 units), paired with
  each other and with the nominal seeds.
* **Run order.** Block-major, with all nominal arms advancing together. Robustness runs after the nominal set.
* **Minimum to report** (if time runs out): every complete paired block. The minimum target is ≥ 300 paired
  episodes per arm (blocks 0–3).
* **Resumable.** One file per finished unit (`results/units/*.jsonl`, written atomically). Progress is logged in
  `PROGRESS.md`.

## 4. Metrics (per episode; unit metric = block mean, or ratio of sums for energy)
* **Outcomes:** success (reached), collision (static / dynamic), fall, timeout.
* **Time to goal:** successful episodes. In paired contrasts, only episodes reached in both arms.
* **Command tracking:** lc_core `track_xy` (planar body-velocity error vs the (vx, vy) command) and `track_wz`
  (|yaw rate − command|), per 50 Hz tick, plus "settled" variants.
* **Compute energy per metre** (E1-v2 int8, headline = navigator SRAM + walker state in registers, as L-C):
  - navigator: P2 accounting from its measured activity;
  - L9: `l9_energy.energy_row` from closed-loop rates;
  - S_star: `t1s_energy.direct_snn_nj("p_dsnn+scan64+nc", closed-loop per-layer rates)`, as `t1s_energy_final.py`.

## 5. Analysis (`scripts/lc5_analysis.py`, frozen with this plan)
**Primary, fixed in advance.**
* Contrast: (c) − (b) success, paired by unit.
* **Non-inferior at −5 pts** if both hold:
  - the one-sided paired t (H0: Δ ≤ −5) gives p < 0.05;
  - the 95 % bootstrap CI lower bound (10 000 unit resamples) is > −5.
* Fixed reading:
  - **non-inferior → "S_star can replace the L9-recipe walker (b) in the stack"**, subject to the §0 caveat;
  - otherwise → "S_star cannot be shown to replace it".

**Secondary family (Holm over 10 rows, two-sided paired t on units):**
* (c) − (a) success;
* (b) − (a) success;
* (c) − (b): fall, collision, dynamic collision, static collision, time to goal (both reached), tracking xy,
  tracking wz, µJ/m headline.

**Descriptive only (no tests, no verdicts):**
* (c2) − (c) success / collision / fall, and (c2) − (b) success;
* (c) − (t) and (b) − (t) success, and (c) − (t) fall / collision, set beside the archived L-C / L-C2 gaps;
* the robustness tables: (c) − (b) under ice and under the weak leg, for success, fall, collision and tracking.
  S_star is expected to have trouble on ice, and this will be reported as it is.

**Numbers check.** Every number in the README is re-checked against `results/episodes.csv`.

## 6. Video
* **Pre-declared clip rule** (first matching episode in seed order over net 0, then nets 1 and 2, nominal = c_sstar):
  - **success:** the first reached episode;
  - **failure:** the first non-reached episode;
  - **ice:** the first c_sstar_ice episode;
  - **weak leg:** the first c_sstar_weak episode;
  - **also:** b_l9 on the same seed as the failure clip.
* Each clip is a GIF at 360 px width with a 6-frame strip PNG, an index, and a replay check of the logged row.
* I view every strip and write a one-line verdict per clip.

## 7. Hashes at plan time (sha256)
```
f391d7ebcbcd37832824d0f85173036ebafb20ca1efe267919bfe60ab25ff2a6  scripts/lc5_core.py
af6ce03bafd76609e0475e95b10b84527aeddda113fcc2aa9b1787b35f426b89  scripts/lc5_run.py
8e3c74b96cfc1c928441e40e955aa56f1405938678498dd32e76fb32a75b1bc1  scripts/lc5_analysis.py
e2158fc69dc2341449dac94b4d4ae8c197b1366b43d833e1d3122f442b0887ac  scripts/lc5_render.py
b7fc459cc334cce30230aa4f1d1e7000f3181bb6c15986f9dae17a380bebdd4b  scripts/lc_core.py
72ab92a53109cfbd19e4cd9ef162daa50f614cb6e42592e455161b62021b341f  scripts/lc_analysis.py
eb581dd4de70c6582570695d55f6ce3b574449d309c2c7e5a3afac4c5675da2d  src/nmc/envs/go2_nav_env.py
56c778d7f25afafef8116b4f790488b49bc0d811bc36b9bb1dca7523b2542d62  src/nmc/locomotion/terrain_mujoco.py
1a7dfda9eca3368b05716623e99eea8360e3cb5afcfaf5030912520cee90544f  src/nmc/locomotion/terrain_snn2.py
efcd89e44a77d91dcb678c1d9b8b16ad94e0a9c533bf9ffcf54d098981301ddb  src/nmc/locomotion/terrain_students.py
d3df1337170f40858c0db0ce033663ecdfe74e6bbc15a8071b7ec425efc2e25c  scripts/t1s_energy.py
502068122389dccc577ab5f925068910d28a7155e6b51450212bcfd874952750  assets/t1_terrain/t1s_final/S_star_g1none_it150.pt
65fa1064492bb6c9d3c8c9d05f44720cb637f6537e8bd3062e98b1994d207200  assets/lrtma/t2c_sp_s0.pt
1094b7f84d4e1dc15f1f165492d1a84c887a73d03026f041fe8c744049f0142c  assets/lrtma/t2c_sp_s1.pt
cc174f4b04d525f66e727e10815e08205d1b5653058ecf571f4414044107736a  assets/lrtma/t2c_sp_s2.pt
a7dad956c5811eff0c9c6326ac61f7a27e7367f6e4069927d75422c348b20267  assets/snn_v2/snn_v2_seed0.pt
4fb0731958aff16425a988a398c26380cc4b42ff161b125e28723792a0ae9c49  assets/snn_v2/snn_v2_seed1.pt
6d42273c9c572be7e5ae81fb21f36aac19161d8f54670e14845208541539b8bb  assets/snn_v2/snn_v2_seed2.pt
3ec53111e6eb6a0fc2e9cea8897c74de31b04b1d2888b6a21aae2b467dce7be6  assets/go2_policy_export.npz
```
Environment: Windows 11, conda env `nmc`, MuJoCo 3.10, CPU only, 6 worker processes.
