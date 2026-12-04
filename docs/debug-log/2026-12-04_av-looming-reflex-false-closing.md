# 2026-12-04 — AV: looming reflex saw "closing" obstacles in a static world (interpolation + grazing beams); and a numpy-bool crash in the locked choice script

**Symptom 1 (before the AV pre-registration).** The LiDAR looming reflex (`src/nmc/controllers/looming_reflex.py`)
failed its own unit test: a robot turning on the spot among static obstacles triggered 4 "threats". In a shadow-mode
run on throw-away env seeds 5,990,000–009 with all movers removed, the most sensitive setting (excess closing
> 0.15 m/s, TTC < 2 s) flagged 5.9 % of decisions.

**Cause.** (a) Ego-rotation compensation linearly interpolated the old scan between beams 11.25° apart. Across a
disc edge, two interpolations (truth vs compensation) differ by several cm, which over a 0.12 s lag reads as
0.3–0.5 m/s of closing. (b) The static-world prediction "range shrinks by v·cos θ" holds for a point. For a beam
grazing a disc's side, the hit point slides along the surface and the range shrinks faster.

**Fix.** The shifted old scan is now the lower envelope of the two bracketing beams (conservative). The screening
grid's excess-closing thresholds were raised from (0.15, 0.3) to (0.3, 0.5) m/s, giving 0.2–2.7 % false-threat
decisions with no movers. This is recorded in the prereg's `pre_prereg_runs`, and the sanity output is in
`archive/AV_avoidability/reflex_sanity.json`. Every moving collision in the sanity run (6/6) still had a threat
flagged 2.0–0.2 s before impact.

**Symptom 2 (after the screening).** `scripts/av_choose.py` (hash-locked in the prereg) crashed in `json.dumps`:
`chosen_beats_frozen_on_screen` was a `numpy.bool_`. **Fix:** wrapped it in `bool()`. The rule and the data are
unchanged, and the choice was written 1 min later. The locked original is in
`archive/AV_avoidability/logs/av_choose.py.prereg_locked`, and the deviation is listed in the AV README.

**Lesson.** Range-rate on a 32-beam scan is only as good as its ego-motion model. Test the static world first,
both turning and translating. Cast numpy scalars before JSON.
