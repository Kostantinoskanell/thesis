# I7v2 PLAN — Lifelong Multi-Episode & Nonlinear Fault Weight Learning (`CF-Re-SMA-Lifelong`)

Written and locked 2026-12-17 before any I7v2 evaluation.  
Directly tests **when online spiking synaptic weight learning actually beats frozen-weight state adaptation**:
1. **Nonlinear context-dependent actuator fault (`NL-Steer`):** Permanent hip/motor asymmetry where effective steering drift depends nonlinearly on commanded action (`fwd: −0.65`, `left: +0.95`, `right: +0.15`, `brake: 0.0 rad/s`). A single scalar state variable cannot cancel opposite-sign errors across actions!
2. **Lifelong 5-episode persistence (reboot / multi-mission test):** Each damaged robot runs **5 consecutive episodes** (`ep 0..4`). Working-memory state resets on reboot (`CL-Scalar-Reset`), whereas non-volatile memristive climbing-fiber plastic synapses (`W_pf`) **persist across episodes**, giving instant recovery from `t = 0.0 s` on episodes 2–5!

## 1. Matched Arms (Fresh Disjoint Seeds `200000–200019`, `20` robots × `3` nets × `5` consecutive episodes = `300` eps/arm)
All arms share the exact same `Frozen SNN v2` navigator and exact same low-level steering trim `om_cmd = om_nom - trim_hat`:
1. **`Frozen`:** No adaptation (`trim_hat = 0`).
2. **`CL-Scalar-Reset`:** Frozen-weight scalar state integrator (`b_hat += 0.08 * e_w`), resets at every episode start.
3. **`CL-Scalar-Persist`:** Same scalar integrator, persisted across episodes (isolates nonlinearity vs. persistence).
4. **`Tabular-Heur-Persist` (matched hand-made control):** Hand-crafted 4-action bias table `B[a] += 0.08 * e_w`, persisted across episodes.
5. **`CF-Re-SMA-Lifelong` (ours, purely spiking):** `H = 64` spiking cerebellar granule-cell ALIF neurons → `64` local non-volatile climbing-fiber plastic synapses `W_pf` updated online by post-trim gyro error `δ_PC = w_meas − w_nom(a)` (with deadband `0.08 rad/s` auto-braking!), persisted across episodes `0..4`.

## 2. Hypotheses (Paired Bootstrap over `60` `(net, robot)` units, `10,000` resamples)
* **H1 (Plasticity Beats Frozen Scalar State):** `CF-Re-SMA-Lifelong` beats both `CL-Scalar-Reset` and `CL-Scalar-Persist` on goal success rate and steering tracking error (95 % CI excluding 0).
* **H2 (Lifelong Persistence Across Reboots):** `CF-Re-SMA-Lifelong` reduces early-episode (`t < 3 s`) steering error by `≥ 50 %` on episodes 2–5 vs. episode 1 (and vs. `CL-Scalar-Reset`).
* **H3 (Honest Comparison vs. Hand-Made Control):** Head-to-head comparison of `CF-Re-SMA-Lifelong` vs. `Tabular-Heur-Persist` (TOST `±5 pts`).
