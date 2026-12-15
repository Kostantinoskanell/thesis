# T1 teacher PPO crash, twice: "normal expects all elements of std >= 0.0" was NaN, not a negative std

**Milestone:** T1 (terrain walker), teacher training (`T1-Go2-Rough-Teacher-v0`, 4096 envs, seed 1).

## Symptom
| run | started | died | last iteration | mean terrain level at death |
|---|---|---|---|---|
| 1 (stock scalar std) | 2026-12-13 23:02 | 23:34 | 170 | 0.85 |
| 2 (log std) | 2026-12-14 00:42 | 01:16 | 197 | 0.91 |

Both runs died with the same traceback: `ppo.update → actor(...) → distribution.sample → torch.normal`,
`RuntimeError: normal expects all elements of std >= 0.0`.

The logged averages looked healthy right up to the crash:
* mean action std 0.60;
* value loss 0.02;
* reward 11–13.

The chain script then logged `chain exit 0`, so the crash looked like a clean finish.

## Wrong first diagnosis (run 1 → run 2)
I assumed the stock `noise_std_type="scalar"` std parameter had crossed zero for one joint, and
switched to `"log"`. That was **wrong**:
* rsl_rl 5.4.2 `modules/distribution.py` clamps the std to ≥ 1e-6 in *both* parameterisations
  (`std_param.clamp(...)` / `log_std_param.clamp(...)`), so a negative std is impossible.
* `torch.normal` raises the same message for a **NaN** std.

So the policy parameters had become NaN.

## Actual cause
My T1 additions read the height scanner's `ray_hits_w` **unclipped**:
* the terrain-relative anti-crouch reward: stock `mdp.base_height_l2` with `sensor_cfg`, i.e.
  target + mean of the hit z;
* the critic's privileged "base height above scan" term.

A ray that misses the terrain mesh returns ±inf, and that happens to a robot past the edge of the
generated map. The mean of the hits is then inf, so the reward is −inf. The policy's own
`height_scan` term is protected by its stock `clip=(-1, 1)`; these two terms were not.

rsl_rl's per-step guard `check_nan` checks **only NaN**, so the ±inf passed through. In the next
update it went inf → returns/advantages NaN → NaN gradients → NaN weights, and the following
`sample()` raised.

Why around iterations 170–200: early in training the curriculum demotes most robots to the
level-0 row (mean level ≈ 0.9), which is the edge row of the 10 × 20 tile grid. The stock rough
config has no out-of-bounds termination, so some robots walked off the mesh.

## Fix (our files only; Isaac Lab and rsl_rl untouched)
1. `terrain_isaac_cfg._safe_ground_z`:
   * The mean ground height uses only finite hits. If no hit is finite, it falls back to "no
     height penalty".
   * The reward (`base_height_l2_safe`) is bounded at ≤ 1 per step, and the critic term is
     clipped to [−1, 2].
2. Termination `terrain_out_of_bounds` (stock Isaac Lab mdp term, `distance_buffer` 3 m,
   `time_out=True`), as in Isaac Lab's own Spot config. Robots stop before they leave the mesh.
3. A guard in `scripts/t1_train_teacher.py`: at runtime, in-process only, it replaces rsl_rl's
   `check_nan` with a check that also catches ±inf. It zeroes non-finite obs/reward entries in
   place and logs `[t1_guard] ...` counts. With fixes 1–2 it should never fire; if it does, the
   log shows it.
4. `scripts/t1_teacher_chain.sh` now loops:
   * It resumes from the highest checkpoint of any run dir after any trainer exit.
   * It records the trainer's exit code and gives up only after 3 attempts with no new
     checkpoint.
   * A flock prevents two copies.
5. The log-std change is kept (harmless).

Run 2 was resumed from its `model_150.pt` at 01:47. That checkpoint is compatible: same actor,
critic and log-std shapes. The reward/termination change applies from iteration 150 onward.
This is documented in the T1 README as a deviation.

## Lessons
* "std >= 0" from `torch.normal` usually means NaN. Read the library code (here, the clamp)
  before "fixing" the parameterisation.
* Any reward or observation that touches `ray_hits_w` needs a finite mask: the stock observation
  is clipped, but the stock `base_height_l2(sensor_cfg=...)` is not.
* A chain that prints `exit 0` after `if/else` reports the exit code of the last `echo`, not of
  the trainer. Capture `$?` immediately.
