# P5 audit, 24 Dec 2026: longer runs and a vision check

**Question.** P5 tested 6 s runs on four terrains. Does the retrained walker still match `S*` over 10 s and on harder terrain, and does it still use its height scan? (Its scan-encoder firing rate fell from 0.455 to 0.040.)

**Method.** Post hoc, not pre-registered. MuJoCo, ideal float weights (no memristor noise), 500 steps = 10 s, 0.6 m/s forward, 16 runs per cell on fresh seeds 555000-555015, same start pose for both walkers. "Vision replaced" feeds the scan of a robot standing on flat ground. Script: `scripts/p5_audit_horizon_vision.py`; rows: `rows.json`.

Falls · mean progress:

| Terrain | `S*` | P5 retrained | `S*`, vision replaced | P5 retrained, vision replaced |
| :--- | :---: | :---: | :---: | :---: |
| `stairs_up_10` | 0/16 · 4.93 m | 3/16 · 4.34 m | 0/16 · 1.62 m | 9/16 · 2.53 m |
| `stairs_up_15` | 0/16 · 2.09 m | 12/16 · 1.67 m | 0/16 · 1.23 m | 2/16 · 1.19 m |
| `boxes_10` | 0/16 · 5.34 m | 3/16 · 4.73 m | 2/16 · 3.79 m | 14/16 · 2.63 m |
| `stairs_down_25` | 6/16 · 3.76 m | 16/16 · 1.61 m | 5/16 · 4.24 m | 16/16 · 1.81 m |

**Reading.**
- 10 cm stairs: 3/16 vs 0/16 falls, which could be chance (Fisher p = 0.23).
- 15 cm stairs up (12/16 vs 0/16, p < 0.001) and 25 cm stairs down (16/16 vs 6/16, p < 0.001): the retrained walker is clearly less robust.
- It still uses its scan (replacing it makes 10 cm stairs and boxes worse), so it is not blind.
- Not tested: why. The fine-tuning penalises encoder spikes and used no 15 cm or 25 cm stairs, so both are candidate causes.
