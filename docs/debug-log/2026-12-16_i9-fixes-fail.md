# 2026-12-16: I9 Step 3. None of the pre-registered fixes removes S_star's yaw wobble; the yaw PI fixes the under-turn

Pre-registered (`archive/I9_yaw_wobble/PLAN.md`, locked 15 Dec 20:08). Main seeds 9103 / 9203; flat + rough_04;
13 commands; 32 episodes per cell; same spawns for every arm. Data `assets/t1_terrain/i9/main/`; analysis
`archive/I9_yaw_wobble/step3_results.md`.

* **(a) Output EMA, beta 0.25 (chosen on the tuning seed).** No-turn yaw error 0.064 (S_star 0.061); 2/14 no-turn
  cells within 1.5x the teacher (S_star 3/14). FAIL.
  - On the tuning seed, larger beta made it worse and then unstable: 5 / 18 / 188 falls at beta 0.40 / 0.55 / 0.70.
  - A plausible reason: S_star's input contains its own last action. A lagged action is a state it never saw in
    training, and the low-pass adds phase lag to the gait.
* **(b) Yaw-rate PI on the command, kp 0.6, ki 0.5.**
  - No-turn yaw error 0.056 (ratio to the teacher 1.60 [1.53, 1.67]); 3/14 no-turn cells pass. FAIL on the
    wobble bar.
  - It **fixes the under-turn**: turn gain 0.99 / 0.99 / 0.95 / 0.89 at +0.5 / +1.0 / -0.5 / -1.0 rad/s
    (S_star 0.75 / 0.89 / 0.54 / 0.74; teacher 1.09 / 1.04 / 0.28 / 0.69).
  - Best C1 count: 8/26 (S_star 6/26). No falls, no regression.
* **(c) Learned readout carry.** 6/26 C1 cells; not more than PI's 8 → not claimed.
  - No-turn yaw error 0.061, unchanged.
  - Turn gain is partly improved: 0.88 / 0.93.
  - The refit control without carry: 5/26, wobble 0.062.
* (a+b) together: 6/26, wobble 0.059. int8 versions: same picture (PI int8 7/26).
* Every arm passes the fall TOST (margin 0.02) and the regression bar (flat, rough, slope, stairs_up_10; float and
  int8). Energy 319-325 nJ / step for all spiking arms (equal within 1.5 %).

**Why the fixes miss.** Step 2 showed that the wobble is white, per-step threshold jitter, mostly above 4 Hz. A PI
loop with a 0.1 s gyro filter can only correct the slow part: the bias and the under-turn. The EMA cannot low-pass
the jitter without changing what S_star sees and does. The carry learned alpha of about 0.2-0.3, too little smoothing
to matter. The only intervention that removed the wobble in Step 2 was replacing the 4 hip-abduction outputs with the
teacher's. That points to the spiking network's output precision on those 4 channels (e.g. more ticks, or a
higher-resolution or population readout for hip abduction) as the place to fix it. Untested.
