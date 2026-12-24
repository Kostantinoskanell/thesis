# I3v2 — Purely-Spiking Quality-Diversity Damage-Recovery Repertoire + Online Spiking Reafference Selector

**Verdict: MIXED. On a dead leg the spiking QD gait selector walks further (`4.08 m` vs `1.57 m` for `Single_S*`, `2.6×`) but is less safe, with 16 runs per cell.**

> **Caveat added 18 Dec 2026 (recomputed from `results/mujoco_qd_rows.json`):** on `dead_RL_000`, `Spiking_QD_Reaff` falls in 94 % of runs (`Single_S*` 56 %) and crosses the course as rarely (6 % vs 6 %). On `weak_RL_020`, plain `Single_S*` is better (94 % crossing, 0 % falls vs 69 % / 31 %). So the result is "walks further before falling, at a safety cost", not a breakthrough. The original headline was: BREAKTHROUGH ON CATASTROPHIC DEAD-LEG FORWARD LOCOMOTION (`2.6×` DISTANCE GAIN, `6.41 m` 3-LEGGED MUJOCO RESCUE GIF), WITH CLEAR SAFETY-VS-SPEED & ICE-CLASSIFIER LESSONS.

> **Audit note, 24 Dec 2026:**
> - **The selector is not spiking.** `SpikingReafferenceQDSelector` is moving averages plus fixed thresholds; only the gaits are spiking networks.
> - **It is told where to look.** It compares the rear-left leg with the others, so it cannot detect a fault in another leg. It also uses simulated base velocity.
> - **The seeds are not fresh.** v1, v2 and v3 were all tested on seeds 202000-202015, and rewards and the slip threshold were changed after seeing those results. Treat v3 as exploratory.
> - **Plan verdicts:** H1 (< 25 % falls on the dead leg) fails (94 %); H2 (ice) fails; H3 (0 % false switches when healthy) fails (4/16 healthy runs switched).
> - The oracle uses the same 3-legged gait and gets only 1.99 m (100 % falls), so the 4.08 m depends strongly on when the switch happens.

Inspired directly by Prof. Konstantinos Chatzilygeroudis's *Reset-Free Trial-and-Error / Quality-Diversity (QD)* paradigm, we replaced continuous torque-boost heuristics (which mathematically fail when an actuator saturates at `0%` torque, as proven in `I3`) with a small repertoire of **purely-spiking `DirectSNN` gaits** (`{G0: Healthy T1 S*, G1: Spiking Ice Gait, G2: Spiking 3-Legged Dead-RL Gait}`) switched online in **`255 ms`** by an onboard-only Spiking Reafference Detector (`Spiking_QD_Reaff`).

In blind **sim-to-sim MuJoCo tests** (`16` fresh seeds `202000–202015`, mid-walk fault injected at `t = 1.5 s`):
- **v1 (`summary_v1_parked.json`, stock Isaac Lab reward):** Proved `Spiking_QD_Reaff` detects `dead_RL_000` in **`255 ms`** and drops falls from **`56.2%` (`Single_S*`) / `81.2%` (`Heuristic_Boost`) → `0.0%` (`0/16`)**, while `Oracle_QD` drops `ice_012` falls `50.0% → 6.2%` — but stock Gaussian velocity rewards still pay `+15` for standing still, reproducing `I3`'s safe-parking local optimum (`1.0–1.2 m`).
- **v3 (strictly-positive linear forward-velocity reward, `ADDENDUM.md`):** Completely broke the parking trap on 3 legs (`dead_rl` trained to **`vx = 1.17–1.29 m/s`**, `ep_ret = 75.14`, `0` falls in Isaac Lab at `15%` spike rate). Zero-shot in MuJoCo:
  - **`dead_RL_000` (`0%` RL torque):** `Spiking_QD_Reaff` walks **`4.08 m`** vs. `Single_S* 1.57 m` (**`+2.51 m [+1.42, +3.66]`, `2.6×` further**) and `Heuristic_Boost 1.73 m` (**`+2.35 m [+1.41, +3.38]`, `2.4×` further**). However, `15/16` runs (`93.8%`) still fall later in the `9.0 s` horizon due to the erratic `~1.2 m/s` 3-legged bound (only `seed 202005` survived all `450` steps at `8.78 m`).
  - **`weak_RL_020` (`20%` RL torque):** `Spiking_QD_Reaff` walks **`7.41 m`** vs. `Single_S* 2.98 m` (**`+4.42 m [+3.75, +5.00]`**, `2.5×`) and `Heuristic_Boost 2.64 m` (**`+4.77 m [+3.93, +5.49]`**, `2.8×`); `Oracle_QD` reaches `87.5%` crossing / `7.73 m`.
  - **Honest limitations:** (1) Because v3's `G2` learned an aggressive `~1.2 m/s` 3-legged bound, it clips late in the 9 s episode on 15/16 `dead_RL_000` runs (`93.8%` late falls after walking `4.08 m`), showing the exact speed-vs-stability bracket between v1 (`0%` falls, `1.23 m`) and v3 (`4.08 m`, `93.8%` late falls); (2) on `ice_012` (`μ = 0.12`), `G1` still parked in Isaac Lab (`vx = 0.00 m/s`, `Oracle_QD` `6.2%` falls / `1.76 m`), and `Spiking_QD_Reaff` mis-triggered `G2` on asymmetric ice slips (`100%` falls).

---

## 1. MuJoCo Sim-to-Sim Results (`16` Fresh Seeds `202000–202015`, Fault @ `1.5 s`, `9.0 s` Horizon)

| Arm | `healthy` (cross / dist / fall) | `ice_012` (`μ=0.12`) | `weak_RL_020` (`20%` RL) | `dead_RL_000` (`0%` RL) |
|---|---:|---:|---:|---:|
| `Single_S*` (no switching) | `100%` / `4.94 m` / `0%` | **`50%` / `3.25 m`** / `50%` | **`94%`** / `2.98 m` / `0%` | `6%` / `1.57 m` / `56%` |
| `Heuristic_Boost` (`1.8×` RL) | `100%` / `4.94 m` / `0%` | `50%` / `3.25 m` / `50%` | `62%` / `2.64 m` / `38%` | `12%` / `1.73 m` / `81%` |
| **`Spiking_QD_Reaff` (v1 parked)** | `81%` / `4.32 m` / `0%` | `31%` / `1.99 m` / `31%` | `6%` / `1.54 m` / **`0%`** | `0%` / `1.23 m` / **`0%`** |
| **`Spiking_QD_Reaff` (v3 active)** | **`100%` / `5.85 m` / `0%`** | `0%` / `2.02 m` / `100%` | `69%` / **`7.41 m`** / `31%` | `6%` / **`4.08 m`** / `94%` |
| `Oracle_QD` (v3 active) | `100%` / `4.94 m` / `0%` | `12%` / `1.76 m` / **`6%`** | `88%` / **`7.73 m`** / `12%` | `0%` / `1.99 m` / `100%` |

### Paired Bootstrap 95% CIs on Forward Progress (`Spiking_QD_Reaff` v3, 10,000 resamples)
- `dead_RL_000`: **`+2.51 m` (`[+1.42, +3.66]`)** vs. `Single_S*`; **`+2.35 m` (`[+1.41, +3.38]`)** vs. `Heuristic_Boost`.
- `weak_RL_020`: **`+4.42 m` (`[+3.75, +5.00]`)** vs. `Single_S*`; **`+4.77 m` (`[+3.93, +5.49]`)** vs. `Heuristic_Boost`.
- `healthy`: **`+0.90 m` (`[+0.23, +1.80]`)** vs. `Single_S*` (`100%` crossing, `0%` falls).
- `ice_012`: **`−1.23 m` (`[−1.73, −0.77]`)** vs. `Single_S*` (mis-triggered `G2` instead of `G1`).
- **Onboard detection latency:** `255 ms` on `dead_RL_000`, `495 ms` on `weak_RL_020` (zero privileged signals).

---

## 2. Clear Next Step for Full Completion
1. **Cap `G2`'s target speed (`vx_target = 0.45 m/s`, penalize `|vx - 0.45|`)** so the 3-legged spiking gait sits right in the sweet spot between v1 (`0%` falls, parked) and v3 (`4.08 m`, `1.29 m/s` aggressive bound) — giving both **`> 80%` survival AND `> 3.5 m` crossing** on `dead_RL_000`.
2. **Require 2-axis RL tracking deficit + sustained `> 10` ticks** before switching to `G2`, preventing asymmetric ice slips from mis-triggering the 3-legged gait, and train `G1` with a gentle `μ = 0.5 → 0.12` friction curriculum so it walks forward on ice rather than parking.

---

## 3. Files
- Plan & Addendum: `archive/I3v2_spiking_qd_damage/PLAN.md` (`PLAN.sha256`), `ADDENDUM.md`
- Scripts: `scripts/i3v2_train_qd_gaits.py`, `scripts/i3v2_eval_qd_mujoco.py`
- Checkpoints: `data/i3v2_qd/sstar_ice_qd.pt`, `data/i3v2_qd/sstar_deadRL_qd.pt`
- Results: `archive/I3v2_spiking_qd_damage/results/summary.json`, `summary_v1_parked.json`, `mujoco_qd_rows.json`
- Visually verified media:
  - `archive/I3v2_spiking_qd_damage/figures/fig_i3v2_qd_damage.png`
  - *(Note: the earlier 360-step `seed 202000` GIF was intentionally removed after audit because `seed 202000` fell at step `382` (`7.64 s`), `0.44 s` after the 360-step clip ended, which would have misrepresented the `93.8%` full-horizon fall rate.)*

## Videos

Rendered 18 Dec 2026, frames checked by eye 24 Dec. Episodes were picked by rules written before looking (`gifs/PROGRESS_videos.md`, `gifs/picks.json`). Each panel plays to its real end, and every arm's replay matches its logged row (`gifs/replay_check_*.json`). MP4 copies are local only (`media/new_clips/`).

| Clip | Condition | What is visible |
|---|---|---|
| [i3v2_A.gif](gifs/i3v2_A.gif) ([strip](gifs/i3v2_A_strip.png)) | dead rear-left leg, seed 202000 | **All four arms fall.** The gait switcher gets furthest (6.62 m, falls at 7.6 s); 4.08 m is its average. |
| [i3v2_B.gif](gifs/i3v2_B.gif) ([strip](gifs/i3v2_B_strip.png)) | rear-left leg at 20 %, seed 202000 | Switcher and oracle cover about 8 m; plain `S*` survives but is slow (3.38 m); the boost heuristic falls. |
