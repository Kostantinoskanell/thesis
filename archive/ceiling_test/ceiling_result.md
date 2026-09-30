# Ceiling test: can a network retrained offline on the shifted sensor recover?

Sensor dropout 0.20 (contiguous block from beam 8, onset t=0.5 s), 5 seeds x 15 episodes per cell, same seeding as M5. Screen-level only (detects large effects, not small ones).

| variant | shifted: success (mean +/- SD over seeds) | unshifted: success |
|---|---|---|
| Frozen MLP (original) | 20.0% +/- 15.6% | 45.3% +/- 5.6% |
| Frozen SNN (original) | 20.0% +/- 17.6% | 42.7% +/- 12.1% |
| MLP retrained on shifted sensor | 40.0% +/- 8.2% | 30.7% +/- 13.8% |
| SNN retrained on shifted sensor | 37.3% +/- 15.3% | 36.0% +/- 16.1% |

- MLP retrained on shifted sensor vs Frozen MLP (original), shifted: +20.0% (Welch p = 0.044, uncorrected, screen-level)
- SNN retrained on shifted sensor vs Frozen SNN (original), shifted: +17.3% (Welch p = 0.137, uncorrected, screen-level)