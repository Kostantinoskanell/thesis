# 2026-12-14: stair failures. Test of "it hits its face on the step edges because it takes too many quick, small steps"

**Hypothesis (user, via the coordinator):** on stairs the spiking walker hits its face / body on the step edges because it takes too
many quick, small steps.

**Method.** `scripts/t1s_gaitstats.py` (new).
* Recorded Isaac episodes are replayed kinematically on the exported tile height maps.
* Window: 1 s after spawn → crossing (or episode end).
* Footstep metrics: touch-downs per foot per second (stride frequency), stride length (foot x between its
  touch-downs), swing / stance durations, and, for up-swings, the apex over the next step top and the min foot gap
  over the riser.
* Body contacts: sample points on every non-foot collision geom (head cylinder + sphere, trunk box, hips, thighs,
  upper shin) come within 1.5 cm of the height map. Isaac resolves contacts, so replayed bodies touch rather than
  penetrate. The flat cells are the false-positive check: **0 events in all 34 flat episodes**.
* `t1_gait.py`'s `steps` field was the number of 50 Hz control ticks, not footsteps. It is renamed
  `n_ticks_50hz`; JSONs written before 18:30 still carry `steps` with that meaning.

**Data.**
* s1_b: blind spiking DAgger student; 16 episodes per cell.
* g1_none: perceptive spiking G1 winner; 16 per cell.
* teacher: the Isaac screen recordings, **only 2 per cell**.
* Screening seeds 1234 / 100.
* Figure `archive/T1_terrain_walker/t1s/gait_cadence.png`; numbers in `gait_cadence.json`.

| cell | arm | stride Hz/foot | stride length (m) | swing (s) | apex over step top (cm) | min gap over riser (cm) | head / hip / thigh / shin events per episode | episodes with head or trunk contact |
|---|---|---|---|---|---|---|---|---|
| flat | s1_b / g1_none / teacher | 1.50 / 1.32 / 1.60 | .31 / .31 / .33 | .10 / .12 / .12 | n/a | n/a | 0 | 0 |
| stairs 10 | s1_b | 1.54 | 0.18 | 0.16 | 5.3 | 4.2 | **3.3** / 0 / 0.9 / 2.4 | **15/16** |
| stairs 10 | g1_none | 1.68 | 0.25 | 0.16 | 7.4 | 4.6 | 0.25 / 0 / 0.4 / 1.1 | 3/16 |
| stairs 10 | teacher | 1.85 | 0.28 | 0.15 | 4.7 | 3.4 | 0 / 0 / 2 / **10** | 0/2 |
| stairs 15 | s1_b | 1.25 | **0.025** | 0.18 | 2.3 | 5.8 | **12.4 / 7.9** / 1.0 / 5.1 | **16/16** |
| stairs 15 | g1_none | 1.00 | 0.22 | 0.16 | 7.8 | 6.3 | 0.44 / 0 / 0.5 / 1.9 | 6/16 |
| stairs 15 | teacher | 0.76 | 0.26 | 0.15 | 7.6 | 7.0 | 1 / 0 / 1.5 / **10** | 1/2 |

No up-swing in any arm came within 1 cm of the riser: there is no toe-stubbing.

**Verdict.**
1. **"Hits its face / body on the step edges": CONFIRMED for the blind student, weak for the perceptive one.**
   * Blind s1_b: head within 1.5 cm of the terrain in 15/16 (10 cm) and 16/16 (15 cm) stair episodes, at 3.3 and
     12.4 events per episode, plus hip contacts (7.9 per episode) on 15 cm.
   * Its 15 cm failure (timeline in the figure) is six head-on-riser bumps between 3.4 and 10 s, then shin / thigh /
     trunk contact and a tip-over at 12.7 s.
   * Perceptive g1_none: 0.25–0.44 head events per episode. Its 15 cm failure is a clean **freeze** in front of the
     first riser: all four feet down from ≈ 3 s and no body contact.
   * The teacher shows almost no head contact, but it brushes step edges with its **shins** about 10 times per episode
     (n = 2 per cell).
2. **"Too many quick steps": REJECTED.** On 10 cm stairs the students' stride frequency (1.54 / 1.68 Hz) is *lower*
   than the teacher's (1.85 Hz). Swing durations are equal across all three (0.15–0.16 s).
3. **"Small steps": partly.**
   * The blind student's stride is short: 0.18 m vs the teacher's 0.28 m on 10 cm. On 15 cm it is 0.025 m, i.e.
     stepping in place against the riser, which is how it hits its head.
   * The perceptive student's stride (0.25 / 0.22 m) is close to the teacher's.
   * The blind student's short stride most likely reflects that it cannot see the step: it bumps into the step, then
     shuffles.
4. **Inherited traits.** All three walk with very short swings (≈ 0.15 s, far below the 0.5 s air-time target of
   Rudin et al. 2022). The teacher also touches step edges with its shins. Both fit the teacher's reward: the stock
   Isaac Lab Go2 rough config **disables the collision term** (`undesired_contacts = None`) and **cuts
   `feet_air_time` to 0.01** (Isaac Lab base 0.125; tracking 1.5).

Caveats:
* The teacher has only 2 episodes per cell, so its numbers are indicative.
* The 1.5 cm proximity threshold on a 2 cm height grid cannot tell touching from near-touching. Flat = 0 rules out a
  systematic artefact, not ±1 cm misclassification at risers.

**Consequence.** A fix is proposed in PLAN §8.3d: restore the Rudin et al. 2022 collision penalty (extended to head and
hips) and the Isaac Lab base feet-air-time weight in the RL stage. It is tested against the pre-planned S3 by a rule
fixed before running.
