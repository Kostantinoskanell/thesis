# 2026-12-03 — D-A tier 1: "≈ 2×10⁷ write pulses per unit" summed a cumulative counter (≈ 16× too high)

**Found by:** Track D-A2 (accumulate-then-write), while building the write-pulse comparison table.

**Symptom.** `archive/DA_device_plasticity/grid_t1/weightlog_summary_lastep.csv` has columns
`pulses_total_L0/L2` of ≈ 1.5–2.7×10⁷ per unit, quoted in the tier-1 README ("A unit learns with
≈ 2×10⁷ write pulses per 30 episodes on each plastic layer"). The per-episode raw logs
(`grid_t1/weightlog/sensor_0.2/*.csv`) show `pulses_L0` *rising monotonically* from episode to
episode (e.g. e-prop dev L64 net 1 seed 7021: 96,962 → 112,884 → 124,488 … → 1,582,842 at ep 29).

**Cause.** `DeviceArray.n_pulses` / `n_events` are never reset: the controller lives for the whole
30-episode task, so `weight_norms()` reports a **cumulative** count. The `pulses_total_*` columns were
built by summing that cumulative column over the 30 episodes (a triangular sum), not by taking the
last value. This is the "cumulative counter misread as per-episode rate" class listed in the
weekend prompt §8.

**Correct numbers** (last-episode value = total over 30 episodes, mean over 120 units):

| arm | pulses L0 | pulses L2 | (wrong `pulses_total` L0 / L2) |
|---|---|---|---|
| e-prop dev L64 | 1.73×10⁶ | 1.07×10⁶ | 2.67 / 1.69 ×10⁷ |
| e-prop dev L32 nl2 s2 d5 | 1.50×10⁶ | 0.92×10⁶ | 2.38 / 1.56 ×10⁷ |
| e-prop dev L16 nl2 s2 d5 | 1.26×10⁶ | 0.92×10⁶ | 2.02 / 1.53 ×10⁷ |
| e-prop dev L8 nl3 s5 d5 | 1.51×10⁶ | 1.25×10⁶ | 2.39 / 2.02 ×10⁷ |
| Anchor dev L16 nl2 s2 d5 | 1.06×10⁶ | 0.94×10⁶ | 1.74 / 1.55 ×10⁷ |

So a unit issues **≈ 1–1.7×10⁶ pulses per plastic layer per 30 episodes** (≈ 25–45 per synapse),
not 2×10⁷. No success-rate result, test or verdict of tier 1 is affected (the counter is a side-car).

**Fix.** Nothing in the code is wrong (cumulative is documented as "cumulative pulse counts" in
`weight_norms`). D-A2's analysis (`scripts/da2_analysis.py`) uses the last-episode value. The tier-1
README sentence (exploratory observation 4) needs an erratum — text proposed in the D-A2 report; the
tier-1 directory was not edited by D-A2 (own-directory rule).

**Lesson.** Name cumulative side-car columns `*_cum`, and check a counter's monotonicity across
episodes before aggregating it.
