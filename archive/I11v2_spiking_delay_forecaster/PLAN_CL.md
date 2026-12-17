# I11v2-CL PLAN — Closed-Loop Spiking Hazard Reflex in MuJoCo `Go2NavEnv`

Written and locked 2026-12-16 before any closed-loop test evaluation.  
Tests whether `I11v2 snn_delay_s0`'s **Spiking Hazard Alarm** (`F1 = 0.709`, recall `75.6 %` on `< 1 m` 1 s hazards, `348 nJ`) reduces moving-obstacle collisions in real closed-loop MuJoCo Go2 navigation — compared head-to-head against **`Frozen SNN v2`** alone AND a **matched hand-made control (`blob` disc tracker)** driving the **exact same reflex pathway**.

## 1. Arms (Identical `Frozen SNN v2` Navigator, Identical Reflex Pathway)
1. **`baseline`:** `Frozen SNN v2` (nets `0, 1, 2`), unmodified.
2. **`blob_reflex` (matched hand-made control):** `Frozen SNN v2` + online `I11` tuned disc `blob` tracker (`seg=0.3, max_rays=4, gate=1.0, q=0.3, rm=1e-2, vmin=0.15, rad=0.5, off=0.25, gain=0.5, hcap=1.0`). Fires an alarm on ray `i` when `pred_1s[i] < 1.0` (and `pred_1s[i] < R[i] - 0.05` if closing-gated).
3. **`snn_delay_reflex` (purely spiking):** `Frozen SNN v2` + online single-step `I11v2 snn_delay_s0` (exact integer-snapped synaptic delays, `6 × 32` binary sigma-delta events, `carry=True`). Fires an alarm on ray `i` when its dedicated Spiking Hazard Alarm `P(y < 1 m) >= thr` (`thr = 0.575`, locked on `I11v2 val`).

## 2. Screening (Disjoint Seeds `197100–197101`, `3` nets × `2` eps × `4` conds = `48` eps/config)
Screen 3 simple symmetric reflex policies (applied identically to both `blob_reflex` and `snn_delay_reflex`) on front-hemisphere alarms (`|bearing| <= 68 deg`):
* `evade_steer`: if front-left alarm > front-right alarm → turn right (`2`); if front-right > front-left → turn left (`1`); if both sides alarmed → brake (`3`), overriding `forward` or turns into the hazard.
* `evade_closing`: same `evade_steer`, but only triggers on rays predicted to close (`pred_1s < R - 0.08 m`) so static walls never trigger false detours.
* `brake_only`: override `forward` (`0`) → `brake` (`3`) when front-cone (`|bearing| <= 45 deg`) alarm is active and closing (`pred_1s < R - 0.08 m`).

Select one reflex rule strictly on screening seeds (`score = success_pct - 0.5 * dyn_coll_pct`, requiring `none` success harm `<= 3 pts`), write `cl_choice.json`, then evaluate ONCE on locked test seeds.

## 3. Locked Test Evaluation (Fresh Disjoint Seeds `197000–197014`)
* **4 E4 mover conditions:** `none`, `fast_movers` (`×5`), `pursuer` (`0.45 m/s`), `crowd` (`+9`), onset `3 s`.
* **15 seeds × 3 Frozen SNN v2 nets × 4 episodes = `180` episodes per condition (`720` episodes per arm, `2,160` total).**
* **Hypotheses (paired cluster bootstrap over 45 `(net, seed)` units, 10,000 resamples):**
  * **H-CL1 (Safety vs. Baseline):** `snn_delay_reflex` reduces dynamic (moving-obstacle) collision rate vs. `baseline` (95 % CI excluding 0) without losing overall success (`Δ success >= -3 pts`).
  * **H-CL2 (Spiking vs. Matched Blob Control):** Head-to-head comparison of `snn_delay_reflex` vs. `blob_reflex` on dynamic collision rate and success rate.

## 4. Visual Verification
Render a side-by-side verification GIF + contact strip comparing `baseline` (hit by moving cylinder) vs. `snn_delay_reflex` (Spiking Hazard Alarm fires and dodges!) on the exact same test episode seed.
