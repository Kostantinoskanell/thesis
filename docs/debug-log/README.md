# Debug Log

One dated entry per serious problem: **symptom → cause → fix → lesson**. These are the
"war stories" — invaluable for the thesis's methodology/limitations section and for not
re-solving the same problem twice.

| Date | Issue | File |
|------|-------|------|
| 2026-07-17 | PyBullet won't install on Python 3.13 (Windows) | [pybullet-python313](2026-07-17_pybullet-python313.md) |
| 2026-07-17 | M1 smoke test infinite loop (episode-clock reset) | [smoke-test-infinite-loop](2026-07-17_smoke-test-infinite-loop.md) |
| 2026-07-17 | Navigation expert: 5 failed attempts → A* + defensive braking | [expert-tuning-collisions](2026-07-17_expert-tuning-collisions.md) |
| 2026-07-17 | `conda run python -c` fails on multi-line scripts | [conda-run-inline-newlines](2026-07-17_conda-run-inline-newlines.md) |
| 2026-07-17 | Quadruped CPG trot collapses (metric said PASS, GIF said fell) | [quadruped-gait-collapse](2026-07-17_quadruped-gait-collapse.md) |
| 2026-07-17 | MuJoCo Go2 collapses holding home pose (torque vs position actuators) | [go2-torque-actuators](2026-07-17_go2-torque-actuators.md) |
| 2026-07-17 | No plug-and-play pretrained RL Go2 policy on Windows/MuJoCo | [go2-locomotion-no-pretrained](2026-07-17_go2-locomotion-no-pretrained.md) |
| 2026-07-17 | MuJoCo Playground↔MJX↔Warp version conflict (RL timebox) | [playground-mjx-warp-conflict](2026-07-17_playground-mjx-warp-conflict.md) |
| 2026-07-17 | A* teacher freezes after shift (dense field disconnects free space) | [astar-freeze-after-shift](2026-07-17_astar-freeze-after-shift.md) |
| 2026-07-17 | BC student: 86% step accuracy but 23% closed-loop success → DAgger | [bc-covariate-shift-dagger](2026-07-17_bc-covariate-shift-dagger.md) |
| 2026-07-18 | Obstacles/walls invisible in every non-debug render (geom group 4) | [obstacles-invisible-geomgroup4](2026-07-18_obstacles-invisible-geomgroup4.md) |
| 2026-11-26 | Ego-motion-cancelled LiDAR events: 96% in the toy, ~30% on real 32-ray scans (occlusion edges) | [ego-cancel-toy-vs-real-lidar](2026-11-26_ego-cancel-toy-vs-real-lidar.md) |
| 2026-11-27 | Archived Windows episodes not bit-reproducible on Linux PC 2 (platform float; no MuJoCo version matches) | [cross-platform-nonreproducibility](2026-11-27_cross-platform-nonreproducibility.md) |
| 2026-11-27 | `eta_choice.json` sha256 differs on Linux: CRLF vs LF, content identical | [eta-choice-hash-crlf](2026-11-27_eta-choice-hash-crlf.md) |
| 2026-11-27 | D1 golden model: int64 overflow of the int16 sanity preset (caught by a test); ThreshAdapt 16-bit leak deadband | [fxp-int64-overflow-and-ta-deadband](2026-11-27_fxp-int64-overflow-and-ta-deadband.md) |

Naming convention: `YYYY-MM-DD_short-slug.md`.
- [2026-11-27 Cross-platform non-reproducibility](2026-11-27_cross-platform-nonreproducibility.md) — PC-1 Windows rows not bit-reproducible on Linux; pin MuJoCo 3.17.0, re-run references on PC 2
- [2026-11-26 P1 dropout onset erratum](2026-11-26_p1-dropout-onset-erratum.md) — 'start=8' is a beam index; the fault starts at 0.5 s
- [2026-11-28 — L9 friction shift inert (foot/floor contact priority)](2026-11-28_l9-friction-shift-inert.md)
- [2026-11-28 — L9b: importing `l9_calib.py` runs a calibration on sys.argv (no main guard)](2026-11-28_l9-calib-import-side-effect.md)
- [2026-12-03 — L9/L9b/L9c PPO: rare GPU-vs-NumPy replay divergence of the spiking actor → PPO ratios up to 1e10; additive `--pg-mask-diverged` fix](2026-12-03_l9-ppo-replay-divergence.md)
- [2026-12-03 — L-C: lc_run.py workers leak ~18 MB/episode (closure reference cycle → OOM); `max_tasks_per_child` recycling hangs on Python 3.11; fixed by per-episode `gc.collect()` wrapper `lc_run_gc.py` (execution-only, 96/96 rows bit-identical)](2026-12-03_lc-worker-memory-leak.md)
- [2026-12-03 — D-A tier 1: write-pulse totals summed a cumulative counter (≈ 16× too high; true ≈ 1–1.7×10⁶ pulses/layer/unit); no success result affected](2026-12-03_da-tier1-cumulative-pulse-counter.md)
- [2026-12-03 — F2: int8 weight-bound port wrapped in the SR lane RTL (bound inactive at int8 anyway); F1 SR mode rounds the anchor away (dead anchor); F2 engine fixes both additively](2026-12-03_f2-weight-bound-width-and-dead-anchor.md)
- [2026-12-03 — D-A2: accumulate-then-write θ = ½ threshold ping-pong (88–99 % of writes reverse; 3×/235× write traffic); strict `gt` does not fix it, θ = 1 hysteresis does (exploratory)](2026-12-03_da2-accumulator-tie-toggling.md)
- [2026-12-03 — L-C2: agent session cut by an API usage limit mid-pipeline; nohup'd training finished alone; resume audit (row counts, seed ranges, hashes) — nothing rerun or overwritten](2026-12-03_lc2-session-cut-resume.md)
- [2026-12-03 — L9b/L9c: paired Δ task failure computed on both-survived episodes only (L9b columns understated; verdicts unchanged)](2026-12-03_l9b-taskfail-both-survived.md)
- [2026-12-03 — E7: pre-registered 'meta-rule > DR-frozen' passes against a hold-out-degraded control (−5.9 vs Frozen); shuffled-modulator control keeps the gain → reward-free perturbation, not learning](2026-12-03_e7-criterion-pass-degraded-control.md)
- [2026-12-03 — L-B: one MjModel per DR shift group cost 2.8–4.5 GB per collector; per-env actuator rows swapped into one shared model instead (bit-identical with equal actions)](2026-12-03_lb-dr-collector-rss.md)
- [2026-12-04 — E2b: memory watcher summed the wrong process group (`ps -g` is not PGID); a `pkill -f` killed its own shell — never use pkill -f](2026-12-04_e2b-memwatch-pgid.md)
- [2026-12-04 — AV: LiDAR looming reflex saw closing obstacles in a static world (beam interpolation, grazing beams) — lower-envelope compensation + higher thresholds; numpy-bool crash in the locked choice script](2026-12-04_av-looming-reflex-false-closing.md)
- [2026-12-04 — L-C3: full-stack workers ~1 GB RSS each (torch per worker) + 4.1 GB distillation exceed the 5 GB budget → runner gated by exact PID while distillation runs (`gate_run.sh`); no row affected](2026-12-04_lc3-rss-budget-gating.md)
- [2026-12-04 — L-C3: full-stack workers ~1 GB RSS each (torch per worker) + 4.1 GB distillation exceed the 5 GB budget → runner gated by exact PID while distillation runs (`gate_run.sh`); no row affected](2026-12-04_lc3-rss-budget-gating.md)
- [2026-12-04 — M12p: mover-world DAgger does not raise imitation fidelity (growing val set misleads); usage-limit pause, nothing lost](2026-12-04_m12p-dagger-no-fidelity-gain.md)
- [2026-12-04 — M12f: more fine-tuning on DAgger data lowers agreement with T1 on fresh episodes (T2 best-epoch selection was implicit early stopping); unhandled no-candidate branch in the choose script](2026-12-04_m12f-dagger-overfits-onpolicy-labels.md)
- [2026-12-14 — I3: optimisers on the L9b success metric learn to stand still (8/16 commands pass at v = 0)](2026-12-14_i3-stand-still-metric-loophole.md)
