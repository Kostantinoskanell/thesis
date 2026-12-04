# 2026-12-03 — L9b/L9c: paired "Δ task failure" was computed on both-survived episodes only

**Symptom.** In L9c's first PPO analysis, the falls of dPPO16 vs dq16 under L16 s2 d5 dropped by
−12.9 pts, and the cell table showed task failures dropping 20.2 → 7.2 %. Yet the paired Δ task
failure was −2.1 [−5.2, +0.7]. Those cannot both be right.

**Cause.** `scripts/l9_stats.paired()` keeps the L9 convention for every metric other than `"fell"`: by
default (`both_survive=True`) it uses only episodes in which **both** arms survived. That is intended
for planar error and CoT. Task failure is defined as "fell OR planar error > 0.35 m/s", so it must use
all episodes. With the default, "Δ task failure" silently became "Δ rate of planar-error failures among
episodes both arms survived". `scripts/l9b_analysis.py` (written 28 Nov) calls
`paired(A, B, "taskfail")` without `both_survive=False`; `scripts/l9c_analysis.py` copied the pattern.

**Damage.**
* L9c: caught before any number was archived. Fixed (`both_survive=False` on all 6 task-failure calls)
  and all three analyses re-run. Corrected P3: −13.0 [−18.2, −7.9] pts → **holds**.
* L9b (committed README `archive/L9b_walker_followups`): no verdict changes, because every H/R
  decision is on falls. The "Δ task failure" columns understate the improvement. L9 held-out set:

  | test | reported | corrected (all episodes) |
  |---|---|---|
  | H1 dq16 − base @ L16 | −23.6 [−39.7, −13.7] | −70.0 [−81.7, −55.7] |
  | H2 dq16 − base @ L16 s2 d5 | −39.5 [−49.8, −28.9] | −62.8 [−70.2, −55.2] |
  | H3 dq32 − base @ L32 | −5.5 [−16.6, 0.0] | −8.6 [−23.8, +2.9] |
  | H4 dq32 − base @ L32 s2 d5 | −25.2 [−35.7, −15.1] | −46.9 [−54.4, −39.3] |
  | R1 dq16r2 − dq16 @ L16 s2 d5 | +2.1 [−0.4, +5.0] | −2.2 [−6.4, +1.8] |
  | R2 dq16r2 − dq16 @ L16 | +0.5 [0.0, +2.1] | −3.8 [−8.3, 0.0] |

  L9b §3b's sentence "task failures are unchanged (+2.1 [−0.4, +5.0] pts)" stays qualitatively true
  (corrected −2.2, CI crosses 0), but the number is wrong. The "Δ task failure" columns of L9b's survives
  tables have the same issue. The pooled task-failure *rates* in L9b's cell tables (computed by `nf()`)
  are correct. **Erratum to add to the L9b README (lead):** the numbers above.

**Fix.** Additive, in the new L9c script only: `paired(..., "taskfail", both_survive=False)`.
`l9_stats.py` and `l9b_analysis.py` are unchanged (hashed in earlier locks).

**Lesson.** A default that is right for one metric family (conditional-on-survival errors) is wrong for
an outcome that *includes* survival. Cross-check every paired delta against the difference of the
pooled cell rates. They should agree to within pairing noise; here they differed by 4–5×.
