# E1b -- int8 post-training quantisation, closed-loop check

4 seeds x 20 episodes per cell, identical layouts for fp32 and int8 (paired). MLP: int8 weights + int8 dynamic activations. SNN: int8 weights (binary spikes; membrane state left in float).

| network | condition | fp32 | int8 | delta (paired) | paired p |
|---|---|---|---|---|---|
| MLP | no shift | 56.2% | 52.5% | -3.7 pts | 0.571 |
| MLP | dropout 0.20 | 26.2% | 30.0% | +3.7 pts | 0.058 |
| SNN | no shift | 51.2% | 52.5% | +1.3 pts | 0.824 |
| SNN | dropout 0.20 | 17.5% | 21.2% | +3.7 pts | 0.391 |

Screen-level check (not powered to detect small losses); its purpose is to catch a large quantisation collapse that would invalidate the int8 energy rows.