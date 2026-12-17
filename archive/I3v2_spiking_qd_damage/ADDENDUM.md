# I3v2 Addendum — Anti-Parking Reward Shaping (v1 → v2)

- **Timestamp:** 2026-12-17
- **Trigger:** Visual inspection of v1's side-by-side MuJoCo verification strip (`gif_i3v2_deadRL_3leg_rescue_strip.png`) and `summary_v1_parked.json`.
- **v1 Diagnosis (saved in `results/summary_v1_parked.json`):**
  - `Spiking_QD_Reaff` detected the mid-walk dead rear-left leg (`g_RL = 0.0`) in **255 ms** and dropped `dead_RL_000` falls from **56.2%** (`Single_S*`) and **81.2%** (`Heuristic_Boost`) down to **0.0%** (`0/16` falls).
  - `Oracle_QD` likewise dropped `ice_012` falls from **50.0%** to **6.2%** and `dead_RL_000` falls to **0.0%**.
  - However, under stock `T1-Go2-Rough-Teacher-v0` rewards, standing still (`v_x = 0`) still earns positive survival + zero-yaw reward (`~+1.2/s`), causing both `G1 (ice)` and `G2 (dead_rl)` to converge to the exact same "safe-parking" local optimum previously observed in `I3` (`1.0–1.2 m` total progress, `0%` crossing ≥ 2 m).
- **v2 Fix (same locked test seeds `202000–202015`, same 4 arms & conditions, same `S*` purely-spiking architecture):**
  1. Added explicit per-step forward-velocity shaping in `scripts/i3v2_train_qd_gaits.py`:
     `+0.02 * (3.5 * exp(-((v_x - cmd_x)/0.25)^2) + 2.5 * clip(v_x, -0.2, 0.75) - 2.2 * 1[v_x < 0.22])`,
     making stationary parking strictly negative return while strongly rewarding forward locomotion (`v_x = 0.45–0.75 m/s`) on both `μ = 0.12` ice and 3-legged `dead_RL_000`.
  2. Raised the `SpikingReafferenceQDSelector` symmetric slip threshold from `0.42` to `0.58` to eliminate the `3/16` false switches observed on healthy episodes.
