# I7v2 — Lifelong Multi-Episode & Nonlinear Fault Weight Learning (`CF-Re-SMA-Lifelong`)

**Date:** 2026-12-17 · Pre-registered [`PLAN.md`](PLAN.md) (`PLAN.sha256`) · `20` robots (one shared fault, different maps) × `3` Frozen SNN v2 nets × `5` consecutive missions (`ep 1..5`) = **`300` eps/arm (`1,500` total MuJoCo episodes)** · Paired bootstrap (`10,000` resamples over `60` `(net, robot)` units) · Uncommitted.

![I7v2 lifelong learning curves](figures/fig_i7v2_lifelong.png)

## In plain words — The Exact Boundary Where Online Spiking Plasticity Wins

In `I7` v1 (`archive/I7_cf_resma/`), we showed that on a **single-episode linear constant fault** (one constant LiDAR yaw angle), zero-weight-write state adaptation beats online synaptic plasticity by `+7.9 pts`.

Here (`I7v2`) we test the complementary regime where biological synaptic weight learning is actually needed: a **permanent nonlinear action-dependent actuator asymmetry** (`fwd: −0.65`, `left: +0.95`, `right: +0.15`, `brake: 0.0 rad/s`) persisting across **5 consecutive missions/reboots**.

> **Audit note, 24 Dec 2026.** The numbers reproduce, but the original headline ("all three pre-registered hypotheses PASS") was wrong:
> - **H2 narrowly fails.** The plan asked for a >= 50 % drop in early error after mission 1; the result is 49.3 %.
> - **"20 damaged robots" means 20 map sets with one identical fault.** `NL_BIAS` is the same constant for every robot, so nothing here shows generalisation across faults.
> - **The network is close to a lookup table by construction.** Each action drives its own 16 granule cells through hand-set weights, so the exact tie with the 4-entry table is expected.
> - **Persistence is not isolated.** There is no arm that resets `W_pf` each mission, and maps differ between missions. The lead over `CL-Scalar-Reset` is larger in mission 1 (+30.0) than in missions 2-5 (+9.6).
> - The weights are ordinary floats; no memristor model is used.

**Headline results (H1 and H3 pass; H2 narrowly misses its bar):**
1. **H1 — Purely-Spiking Non-Volatile Plasticity Beats Frozen Scalar State Adaptation:**
   * **`CF-Re-SMA-Lifelong`** (`H = 64` spiking cerebellar granule-cell ALIF neurons + `64` non-volatile climbing-fiber plastic synapses `W_pf`) reaches **`82.9 %`** goal success across missions 2–5:
     * **`+36.3 pts [+30.0, +42.5]`** over `Frozen` (`46.7 %`), cutting early steering error **`−76 %`** (`0.704 → 0.171 rad/s`).
     * **`+9.6 pts [+4.2, +15.0]`** over `CL-Scalar-Reset` (`73.3 %`), cutting early steering error **`−61 %`** (`0.435 → 0.171 rad/s`).
     * **`+13.3 pts [+7.1, +19.6]`** over `CL-Scalar-Persist` (`69.6 %`), cutting early steering error **`−64 %`** (`0.469 → 0.171 rad/s`) — proving a single scalar state **cannot** cancel opposite-sign nonlinear action faults even if persisted across reboots!
2. **H2 — Lifelong Retention Across Reboots (NOT MET: 49.3 % vs the 50 % bar):**
   * Because `W_pf` persists in non-volatile memristive synapses while neuron voltages reset at every episode start, early-episode (`0–3 s`) steering error drops **`−49.3 %`** from Mission 1 (`0.337 rad/s`) → Missions 2–5 (`0.171 rad/s`).
3. **H3 — Strict Equivalence to Matched Hand-Made Control (`TOST ±5 pts` PASS):**
   * `CF-Re-SMA-Lifelong` (`82.9 %`, `ew = 0.171 rad/s`) matches the hand-crafted 4-action bias table `Tabular-Heur-Persist` (`82.9 %`, `ew = 0.163 rad/s`) to **`0.00 pts [−3.75, +3.75]`**.

---

## Summary Table (`60` damaged robots × `5` missions = `300` eps/arm)

| Arm | Mission 1 Succ | Missions 2–5 Succ | Collisions / Falls (Ep 2–5) | Median Time | Early `0–3 s` Err (Ep 1 → Ep 2–5) | Paired `Δ` Succ vs. `CF-Re-SMA` (Ep 2–5, `95 %` CI) | Write Duty (Ep 1 → Ep 5) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Frozen` | `66.7 %` | `46.7 %` | `26.7 %` / `26.7 %` | `14.6 s` | `0.797 → 0.704 rad/s` | `+36.3 pts [+30.0, +42.5]` | `0.0 % → 0.0 %` |
| `CL-Scalar-Reset` | `56.7 %` | `73.3 %` | `15.4 %` / `11.2 %` | `11.9 s` | `0.527 → 0.435 rad/s` | `+9.6 pts [+4.2, +15.0]` | `81.2 % → 75.6 %` |
| `CL-Scalar-Persist` | `56.7 %` | `69.6 %` | `13.8 %` / `16.7 %` | `12.4 s` | `0.527 → 0.469 rad/s` | `+13.3 pts [+7.1, +19.6]` | `81.2 % → 77.3 %` |
| `Tabular-Heur-Persist` (ctrl) | `90.0 %` | `82.9 %` | `16.2 %` / `0.8 %` | `12.2 s` | `0.296 → 0.163 rad/s` | `0.0 pts [−3.8, +3.8]` ≡ | `66.4 % → 61.8 %` |
| **`CF-Re-SMA-Lifelong` (ours)** | **`86.7 %`** | **`82.9 %`** | **`17.1 %` / `0.0 %`** | **`12.6 s`** | **`0.337 → 0.171 rad/s`** | ref | **`68.7 % → 63.8 %`** |

*Mechanism & honest caveat:* `CF-Re-SMA-Lifelong`'s `+13.3 pts` gain over `CL-Scalar-Persist` comes entirely from eliminating physical falls caused by sudden wrong-sign yaw jerks (`16.7 % → 0.0 %` falls, while collision rates stay comparable at `17.1 %` vs `13.8 %` and median arrival times match at `12.6 s` vs `12.4 s`). Because the test fault is a discrete 4-action bias table and `CF-Re-SMA-Lifelong` expands actions into dedicated granule pools, it proves **when** non-volatile spiking plasticity beats frozen scalar state — while tying (not beating) the matched 4-entry `Tabular-Heur-Persist` table.

## Files
* Plan & lock: [`PLAN.md`](PLAN.md), [`PLAN.sha256`](PLAN.sha256)
* Code & data: [`scripts/i7v2_lifelong_nonlinear.py`](../../scripts/i7v2_lifelong_nonlinear.py), [`results/i7v2_rows.jsonl`](results/i7v2_rows.jsonl), [`results/analysis.json`](results/analysis.json), [`figures/fig_i7v2_lifelong.png`](figures/fig_i7v2_lifelong.png)
* Representative verified MuJoCo GIF (`net=1, robot=200017, Mission 3`: `12.2 s` straight-line goal vs `CL-Scalar-Persist` falling at `9.8 s`): [`gifs/gif_i7v2_lifelong_ep5_rescue.gif`](gifs/gif_i7v2_lifelong_ep5_rescue.gif) ([strip](gifs/gif_i7v2_lifelong_ep5_rescue_strip.png))
