# I10 PLAN amendment A1 (2026-12-16 00:30 EET)

Written after the D1 / D2 power numbers and before any D3 power number, any D2b number, and any fault-trace run.
PLAN.md is unchanged (sha256 4295dfc6...727b).

1. **Optional item, navigator -> walker faults.** The optional "F4 navigator `snn_infer` healthy vs faulted" is not run:
   its IP has an AXI4-Lite control interface (the I10 testbench drives `ap_ctrl_hs` only) and needs faulted navigator
   vectors in the F1 format; that is more than the time left before the meeting justifies. Instead, descriptive only:
   the same S_star IPs D2 (event-driven) and D1 (clock-driven) on **faulted walking traces** of the integer S_star in
   MuJoCo (the I1 question "does a fault change the gated core's activity and energy?"):
   * `ice`: flat tile, floor friction 0.15 with floor priority 2 (the LC5 / L9 mechanism);
   * `weakRL`: flat tile, rear-left hip/thigh/calf KP, KD, torque limits x 0.6 (the LC5 / L-B mechanism);
   * seeds 103000 + 10 x condition + episode, episodes 0-3, 300 steps; window = frames 150-165 of each of the 4
     episodes (64 frames; an episode that ends earlier is replaced by the next seed, 103004...). Healthy reference =
     the main window (4 terrains) and, for a like-for-like flat comparison, flat-only healthy seeds 103020-103023
     with the same window rule.
   No decision rule; reported as power / latency / energy per step with spike rates.
2. **Power reporting units.** `report_power` is run with `set_units -power mW` (uW resolution) instead of the W default
   (1 mW resolution), for every design. This changes only the printed precision.
