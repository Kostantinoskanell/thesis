# 2026-12-03 — F2: weight bound wider than int8, and a dead anchor in F1's stochastic-rounding mode

**Symptom 1 (RTL).** The first Verilator run of `fpga/hdl/sr_lane.sv` returned the weight `2` for
every synapse (0 of ~30k vectors right), while the C++ engine was bit-exact with Python.

**Cause 1.** The weight bound `wb = WB >> G = round(2 · max|W|) = 254` LSB was declared as an
int8 port. 254 wraps to −2, and the two clips `[−wb, wb]` turned into `[2, −2]`, so every output became 2.
C++ and Python keep `wb` in int64, so only the RTL had the bug.

**Fix 1.** `wb` is now a 10-bit signed port; 80,896 vectors are bit-exact. Side finding: at int8,
`wb` = 254 > qmax = 127, so the "2 × initial max" weight bound is **inactive**. The int8 storage clip
(±127) is the effective bound. This matters if the bound is ever meant to regularise.

**Symptom 2 (numerics, found while designing F2).** F1's `EPropInt(round_mode="stochastic")` rounds
the elastic anchor term `rsr((W0q − Wq) · ANC, 16)` to nearest at int8 resolution. With
anchor = 0.005 (ANC = 328), that term is 0 unless |W0 − W| ≥ 100 LSB. The anchor therefore never acts.

**Fix 2 (additive).** The F2 engine (`EPropSRInt`) adds the anchor and the update in the sub-LSB
domain and rounds the sum stochastically. The test
`test_sr_writeback_unbiased_and_anchor_survives` shows the expected pull of −0.05 LSB per step in
the new engine, and no pull in the F1 mode. F1's code is unchanged; its archived e-prop vectors
use the shadow mode, so they are not affected.

**Lesson.** Port widths in hand-written RTL must come from the measured or derived value ranges
(`archive/F2_plasticity_engine/widths.csv`), not from the nominal storage type. Every term that is
smaller than one LSB needs the same treatment as the main update, or it silently vanishes.
