# I11v2-CL — Closed-Loop Spiking Hazard Reflex in MuJoCo `Go2NavEnv`

**Date:** 2026-12-16 · Pre-registered [`../PLAN_CL.md`](../PLAN_CL.md) (`PLAN_CL.sha256`) · Locked screening choice [`cl_choice.json`](cl_choice.json) (`evade_steer`) · Fresh disjoint test seeds `197000–197014` (`15` seeds × `3` Frozen SNN v2 nets × `4` eps × `4` mover conditions = **`720` eps/arm, `2,160` total**) · Uncommitted.

## Honest Verdict

1. **H-CL1 (Safety vs. `Frozen SNN v2` baseline): FAILS.** Bolting a reactive override reflex (`evade_steer`) onto a frozen navigator **hurts** closed-loop performance for *both* forecasters:
   * `snn_delay_reflex` vs. `baseline`: **−11.9 pts `[−15.6, −8.3]`** success (`46.7 %` vs. `58.6 %`) and **+9.7 pts `[+6.0, +13.5]`** dynamic collisions (`48.2 %` vs. `38.5 %`).
   * `blob_reflex` vs. `baseline`: **−26.5 pts `[−31.1, −21.9]`** success (`32.1 %` vs. `58.6 %`) and **+24.7 pts `[+20.3, +29.2]`** dynamic collisions (`63.2 %` vs. `38.5 %`).
   * **Mechanism:** Interrupting a trotting quadruped's trajectory with single-step reactive turn overrides slows forward progress and exposes the robot longer to oncoming movers (consistent with `V3.1`'s finding that reactive `Evade` is worse than `Stop`). To actually beat `Frozen SNN v2` on moving obstacles, the `I11v2` spiking forecast features must be **fed into the navigator input and trained via DAgger** on `I8`'s observable-velocity MPC teacher — not bolted on as a hard override.
2. **H-CL2 (`I11v2` Spiking vs. Matched Hand-Made `blob` Control): SPIKING WINS DECISIVELY.** Through the exact same reflex pathway:
   * `snn_delay_reflex − blob_reflex`: **`+14.6 pts [+9.7, +19.4]`** higher success (`46.7 %` vs. `32.1 %`) and **`−15.0 pts [−20.1, −9.9]`** fewer dynamic collisions (`48.2 %` vs. `63.2 %`), with **`3.2×` fewer false overrides (`7.5 %` vs. `24.1 %`)**.
   * This directly confirms the offline `I11v2` result in real closed-loop physics: `blob`'s static-wall smearing (`allRMSE 1.38 m`) causes constant false alarms (crushing `none` success from `84.4 % → 52.8 %`), whereas `I11v2 snn_delay`'s event-only static-wall preservation (`allRMSE 1.02 m`) avoids phantom wall triggers (`none`: `79.4 %`).

---

## Locked Test Table (`720` eps/arm, `180` eps/condition)

| Arm | Overall Success | Dynamic Collisions | Static Collisions | Falls | Override Duty | `none` Succ / Dyn | `fast_movers` Succ / Dyn | `pursuer` Succ / Dyn | `crowd` Succ / Dyn |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`baseline` (`Frozen SNN v2`)** | **`58.6 %`** | **`38.5 %`** | `2.6 %` | `0.4 %` | `0.0 %` | `84.4 / 13.9 %` | `31.7 / 67.2 %` | `54.4 / 42.2 %` | `63.9 / 30.6 %` |
| **`snn_delay_reflex` (`I11v2`)** | **`46.7 %`** | **`48.2 %`** | `4.9 %` | `0.3 %` | **`7.5 %`** | `79.4 / 18.3 %` | `22.2 / 75.6 %` | `33.3 / 59.4 %` | `51.7 / 39.4 %` |
| `blob_reflex` (matched control) | `32.1 %` | `63.2 %` | `1.7 %` | `1.7 %` | `24.1 %` | `52.8 / 34.4 %` | `21.7 / 77.8 %` | `25.6 / 72.8 %` | `28.3 / 67.8 %` |

*Online streaming verification:* `scripts/i11v2_closed_loop.py selftest` verified `OnlineSpikingDelayForecaster` against batch `predict_split` with **`max_dp = 0.00e+00`, `max_dh = 0.00e+00`** (bit-identical).

## Files
* Code: [`scripts/i11v2_closed_loop.py`](../../../scripts/i11v2_closed_loop.py)
* Data & stats: [`cl_choice.json`](cl_choice.json), [`screen_rows.json`](screen_rows.json), [`test_rows.jsonl`](test_rows.jsonl), [`analysis.json`](analysis.json)
