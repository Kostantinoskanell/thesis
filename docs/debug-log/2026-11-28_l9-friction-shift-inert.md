# 2026-11-28 — L9: floor-friction shift was inert in the MuJoCo walk-test harness

**Symptom.** In L9 phase 2c (L-B), the friction family (floor μ 0.35 / 0.25 / 0.15) gave exactly the
same per-episode numbers as no shift (0 falls, planar error 0.129 to the last digit), for the walker
and for the teacher.

**Cause.** `src/nmc/locomotion/mujoco_walker.apply_shift` only changed `geom_friction` of the floor.
In the Playground Go2 XML the floor *and* the foot geoms have `priority="1"`; with equal priority
MuJoCo combines contact friction by element-wise max, so contact friction stayed at the foot's 0.8
whatever the floor was set to (checked: `data.contact[k].friction[0] == 0.8` with floor μ 0.15).
`Go2NavEnv` already handles this (floor priority raised to 2, `go2_nav_env.py` l. 243–246); the L9
harness did not copy it.

**Consequences.**
* The friction rows of `results/phase2/lb_screen.json` and `lb_eval.json` are void (no shift was
  applied). The weak-leg and payload families are unaffected (actuator / mass parameters).
* Erratum to the pre-registration text: the nominal contact friction is **0.8** (foot, max rule),
  not "floor μ 0.6" as written in `preregistration.json` → protocol. Nominal physics are unchanged
  (and identical to the teacher's Playground training scene), only the description was wrong.

**Fix (additive, defaults unchanged).** `apply_shift` now raises the floor priority to 2 when (and
only when) a friction shift is requested; verified contact friction = requested μ, and the teacher
trajectory changes (fwd 0.6, 4 s: x 1.97 m nominal, 2.14 m at μ 0.6, 1.02 m at μ 0.15). Nominal
and weak-leg / payload runs are bit-identical before/after (the code path is not touched).

**Re-run.** Friction screening and evaluation re-run with the fix, the pre-registered severity rule
applied unchanged (`lb_severity_friction_fix.json`); reported as "re-run after a bug fix".
