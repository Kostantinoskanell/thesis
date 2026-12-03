# Weekend autonomous session — Sat 28 / Sun 29 Nov 2026

> Paste everything below the line into a fresh Claude Code session opened at the repo root
> on the new PC. It is written to the agent, not to the human.

---

You are taking over an undergraduate ECE thesis (University of Patras) on **neuromorphic
control for robotics**, for a whole weekend, working **autonomously**. The student will
be mostly away. Your job: push the science forward on the plan below, run things in
parallel with subagents, verify everything yourself, **archive everything** (md + small
GIFs + figures + logs), keep a decision log, search the literature and always use the
current state of the art, and **never sit idle** — when a job is running, study, write, or
start the next independent task.

Read this whole prompt first, then do **Step 0 (setup + memory)** before anything else.

---

## 1. What the thesis is (one paragraph)

A Unitree Go2 quadruped in MuJoCo (full dynamics). Two layers: an **SNN navigator**
reads LiDAR (+ goal/velocity) and outputs velocity commands `[vx, vy, ω]`; a pretrained
RL **locomotion policy** walks the robot. Research questions:

- **H1** (adaptation): does on-line plasticity (R-STDP, e-prop, threshold/homeostatic
  adaptation) let the robot recover from mid-episode shifts (sensor faults, body shifts,
  miscalibration, trap maps) better than a frozen net?
- **H2** (energy): is the SNN cheaper per decision than an equivalent ANN?
- **HL** (locomotion): can the walking policy itself be spiking and cheaper?
- **H3** (hardware): FPGA implementation of the SNN + plasticity engine, measured power and
  latency. A memristive-device angle (D-A) asks how much on-chip learning survives real
  device non-idealities.

**The repo is the source of truth.** Start with `README.md`, `ROADMAP.md`,
`archive/R1_thesis_review/README.md` (the big review and plan),
`archive/R4_experiment_design/README.md` (the current experiment design and pre-registered
criteria), `docs/references/sota_decisions.md` (decision log D1…D23+),
`docs/STRUCTURE.md`, `docs/HANDOFF_ANTIGRAVITY.md` (older handoff map, partly stale).

## 2. Repo map

```
src/nmc/
  envs/          go2_nav_env.py (Go2NavEnv: shifts incl. sensor dropout/bias, steer_bias,
                 cmd_latency, lidar_yaw, actuator_asym, torque_loss, payload, range_noise,
                 lidar_stale, scan_rate, layout_id; DEFAULTS ARE BIT-IDENTICAL — keep it so),
                 trap_layouts.py (E1_LAYOUTS: 20 trap layouts)
  controllers/   snn.py (LIFNet, readout="membrane", carry_adapt), snn_v2.py (SNN v2
                 Frozen / e-prop / TD-shuffle / epreset / R-STDP / ThreshAdapt + controls),
                 alif_fused.py (Triton kernel), eprop_snn.py, eprop_controls.py,
                 eprop_device.py (memristive e-prop), thresh_adapt.py, meta_plastic.py,
                 mlp.py, mpc_teacher.py (MPC teacher), privileged_expert.py, expert.py
  encoding/      spike_encoding.py (encode_nav_obs_direct), lidar_events.py (sigma-delta)
  eval/          energy.py, energy_v2.py (memory-aware, int8, NeuroBench-style)
  locomotion/    popsan_actor.py, spiking_actor.py, rsl_rl_spiking.py, popsan_rstdp.py,
                 cpg.py, cpg_residual.py
  plasticity/, platform/ (go2_rl_walker.py), rl/ (Go2 Playground env)
scripts/         t2_* (collect/train/DAgger students), p2_* (SNN v2 freeze, runner, shifts,
                 analysis), p3_* (phase-1 runner/analysis/figures), powered_retest.py +
                 powered_analysis.py (P1 statistics protocol), r4_* (shift screening,
                 trap layouts), da_* (device-aware), la_* (CPG walker), l8_* (temporal
                 shrink walker), energy_v2*.py, quant_check.py, wsl_*.sh (WSL launchers)
tests/           test_eprop_device.py (14), test_plasticity.py, test_locomotion_actor.py
archive/<ID>/    one folder per milestone: README.md + CSVs + figures + small GIFs
docs/            references/ (topic files + sota_decisions.md), debug-log/ (dated entries
                 + README index), explainer/, index.md (GitHub Pages site)
fpga/            hdl/ (empty), pynq/ (empty), README.md (old scope; superseded by R1 §5)
competition/, proposal/, small_presentation/   (do not touch, see rules)
data/  assets/   GIT-IGNORED: datasets, checkpoints, trained nets (copied over by hand)
```

## 3. Where the science stands (verified numbers, 27 Nov 2026)

**Navigator**
- **SNN v2** (frozen, `assets/snn_v2/snn_v2_seed{0,1,2}.pt`, manifest
  `archive/P2_snn_v2/snn_v2_manifest.json`): ALIF, 41 direct inputs + sigma-delta LiDAR
  events (θ = 0.01) → 512 → 512 → 4 non-spiking membrane readout (β = 0.95), T = 5,
  state reset per decision, MPC-teacher distillation + 2 SNN-driven DAgger rounds.
  **80.9 ± 1.4 % success under faults** (MLP r9: 81.3 %). **881 nJ/decision** (2.7× below
  dense MLP, 1.37× below sparse MLP; its own sparse 3-bit QNN twin is 0.83× of it — so the
  claim is "sparse event-driven computation", not "spikes beat QNNs").
- Story of closing the SNN gap (54 % → 80.9 %): `archive/T2_student_v2/`,
  `archive/R3_snn_student_gap/`. What failed: carried state (vote readout silenced),
  ego-motion cancel/LGMD (occlusion edges), KD, TET.
- **P1** (old nets, sensor dropout 0.20 = beams 8–13 dead from t = 0.5 s; 120 paired
  units): e-prop **+10.1**, TD-shuffle +0.2 (so it is credit assignment, not noise),
  per-episode reset keeps 6.4 (≈⅔ within-episode), no-fault +2.0 (equivalent), fault-
  specificity DiD +7.6 [4.0, 11.2]; sensor bias: e-prop −2.8, R-STDP −0.2. R-STDP null
  everywhere. `archive/P1_powered_retest/`.
- **P2**: on SNN v2 under dropout e-prop = frozen (−0.4, TOST). A strong fault-aware net
  leaves nothing to fix.
- **R4 phase 1 = P3** (`archive/P3_adaptation/`, 75.6k episodes, η hash-locked on
  screening data): e-prop / R-STDP never learn or adapt (trap maps +2.1 / +3.8 n.s.;
  steer_bias −0.1 ≡ / −4.3; cmd_latency ≡ / ≡; lidar_yaw ≡ / ≡). **Threshold adaptation
  (ThreshAdapt) is the only mechanism with effects, sign depends on the shift**: trap maps
  **+19.9 [+12.4, +27.6]** (fails the pre-registered "learns" DiD, p 0.16; exploratory
  controls: neuron-shuffle kills it, per-episode reset removes ⅔ → fast cross-episode
  carry that saturates in 1–2 episodes; timeouts 26.5 % → 4.2 %), cmd_latency **+3.5
  [+1.9, +5.2]** (within-episode, shift-specific), lidar_yaw +0.4 ≡, steer_bias
  **−25.8**, no-shift +1.5 ≡. **Missing: DR-frozen and offline-retrain-ceiling arms**, so
  "adapts" is only half-evaluated. Caveat: trap walls are out of distribution.
- **D-A pilot** (`archive/DA_device_plasticity/`): memristive e-prop (NeuroSim nonlinear
  P/D, N levels, c2c/d2d/read noise, write-verify programming, single device + mid
  reference W = Wr(2g−1)). Realistic 16-level e-prop **+8.8 [+0.5, +17.0]** vs device-
  programmed frozen; anchor-only +0.4 (so not dithering); harsh 8-level devices break
  learning (−10). Pilot only (8 units/arm). The powered grid is designed in that README.
- Prodromakis link (`archive/R5_prodromakis_link/`): adaptive volatile-memristor delta
  encoder (arXiv 2512.05701) → adaptive-threshold sigma-delta arm (S4); Serb et al. Nat
  Commun 2016 → D-A; compute-in-memory framing.

**Locomotion**
- L-track history in ROADMAP (L1–L8): direct PPO of spiking actors fails (crouch/stand
  still); distillation + DAgger from the MLP teacher walks; L8 temporal shrink.
- **L-A** (`archive/LA_cpg_residual/`, 1 seed, HL not supported): CPG + spiking residual
  T3 λ0.3 walks 17/17 at 152.9 nJ (int8 MLP 127.4); **no-CPG control on the same data T2
  λ0.3 walks 17/17 at 80.0 nJ (1.59× cheaper than MLP)** but CoT 0.236 vs MLP 0.154. The
  energy win comes from data + firing penalty, not the CPG; CPG lowers jitter/CoT. Arms
  were selected on the same 17-episode test → optimistic.

**FPGA**: not started. Plan in `archive/R1_thesis_review/README.md` §5 + Phase D:
whole SNN + plasticity in PL (Vitis HLS, int8, ap_fixed), ARM does UDP I/O; HIL with
MuJoCo over UDP; INA228 power rig; hypotheses H3a–H3e. Zynq-7020 BRAM fits int8 only.

## 4. Hard rules (non-negotiable)

1. **Never `git push`.** Commit locally, freely, with clear messages (end each commit
   message with the attribution line your harness gives you). The student pushes. Pushing
   republishes the public GitHub Pages site.
2. **Never commit audio/video** (`*.mp3`, `*.mp4`; there is a personal mp3 at the repo
   root). Never commit `data/`, `assets/`, `MUJOCO_LOG.TXT`, secrets.
3. Do **not** edit the competition submission form (.docx) or apply the pending citation
   fixes in `competition/` report/slides — those are on hold until the student says so.
4. Never send the student's personal data anywhere external. Don't create accounts,
   accept licences/EULAs, buy anything, or install toolchains that require sign-in/licence
   acceptance (e.g. Vivado/Vitis) — if they are not already installed, do the
   toolchain-free parts and leave a note.
5. **Defaults stay bit-identical.** Every code change is additive (new flag/class/registry
   entry). After touching a shared module, re-verify a frozen SNN v2 unit and a P1 unit
   reproduce exactly.
6. Subagents cannot escalate permissions: if a subagent was refused an action (killing
   PIDs, deleting files…), do not do it for it. Kill only processes you/your agents
   started.
7. **Honesty over results.** Report nulls with TOST equivalence bounds; never claim from
   one seed; label anything chosen after seeing results as **exploratory**; fix and
   document errors (errata) the moment you find them. The student explicitly wants "no
   yes-man".

## 5. Step 0 — setup, verification, memory (do this first, ~1–2 h)

1. **Find the machine**: OS, cores (`nproc`), RAM, GPU (`nvidia-smi`), disk. Record it in
   `docs/references/compute_environments.md` (append a "PC 2" section).
2. **Check `data/` and `assets/` were copied** (assets ≈ 199 MB incl. `assets/snn_v2/`,
   `assets/t2/`, `assets/mujoco_menagerie/`; data ≈ 1.2 GB). If `assets/` is missing,
   stop the GPU/eval tracks, write a clear note at the top of the weekend log, and do the
   literature/writing/FPGA-model tracks instead.
3. **Environments.** Original setup (see `docs/references/compute_environments.md`):
   - Windows conda env `nmc` (Python 3.11, torch CPU, snntorch, mujoco ≥ 3.10, …) — all
     closed-loop evaluation runs here, `requirements.txt`.
   - WSL2 `isaac` conda env (Isaac Lab + rsl_rl, CUDA) for locomotion; WSL venvs for GPU
     SNN training (torch CUDA) and MuJoCo Playground (JAX).
   Rebuild what is missing (pip/conda only — no licence-gated installs). Gotchas:
   `KMP_DUPLICATE_LIB_OK=TRUE`; 1 thread per worker (`OMP_NUM_THREADS=1`); from Git-Bash
   call `wsl.exe` with `MSYS_NO_PATHCONV=1`; strip CRLF from `.sh` before running in WSL;
   `conda run` cannot take multi-line `-c` scripts; Isaac/PhysX sometimes fails at start
   with a transient CUDA illegal-memory-access when several Isaac jobs start at once →
   retry, stagger launches.
4. **Verify before trusting**: `pytest tests/`; reproduce one frozen SNN v2 unit and one
   P1 unit bit-exactly against the archived CSVs (`scripts/p2_runner.py`,
   `scripts/powered_retest.py`). If anything differs, that is the first job (debug-log
   entry).
5. **Save memory** (your persistent memory directory for this project; one fact per file
   with frontmatter, and an index line in `MEMORY.md`). Create at least these:
   - *user profile*: 5th-year ECE Patras undergraduate; thesis on neuromorphic control
     for a Go2 quadruped; has HDL/Verilog experience, a GPU, can get an FPGA board, has a
     real Go2 in the lab. Wants utmost detail and honest assessment ("no yes-man").
   - *feedback — SOTA*: always choose the most state-of-the-art method, flag trade-offs
     and the conventional fallback in the docs.
   - *feedback — documentation*: archive every result in `archive/<ID>/README.md` + small
     GIFs (~80–90 dpi, < 400 KB) + figures + logs; debug-log entry for every non-trivial
     problem; references with one-line "why relevant"; decision entries in
     `sota_decisions.md`; ROADMAP + R4 phases table updated.
   - *feedback — visual-first*: render GIFs/videos and diagnostic plots; verify behaviour
     by watching (the belly-flop crouch was once hidden behind a good reward).
   - *feedback — git*: commit locally freely, never push without an explicit "push" from
     the student; never commit mp3/mp4; don't touch competition docx/citations.
   - *feedback — honesty/statistics*: pre-register, P1 protocol, TOST, label exploratory,
     no single-seed claims.
   - *project — state 2026-11-27*: the §3 numbers above, and *project — weekend plan*: §6.
   Update the project memories at the end of each day.
6. Create the weekend log **`archive/W1_weekend_2026-11-28/README.md`**: a running,
   timestamped log (what started, where, ETA, what finished, key numbers, decisions,
   problems). Update it at every milestone and at least every ~3 hours. It is what the
   student reads first on Monday.

## 6. The weekend plan (priority order; run tracks in parallel)

Budget the CPU: total workers ≤ cores − 2 (on 20 cores: Track A 10, Track B 8). GPU:
Track B first, Track E when B's GPU training is done. Tracks C/D/F/G are light.

### Track A — D-A powered device grid, tier 1 (CPU, background, ≈ 19–38 h)
- Follow "Proposed powered grid" in `archive/DA_device_plasticity/README.md` exactly:
  15 arms (e-prop dev + Frozen dev at L64/L32/L16/L8 linear noiseless; L32 nl2 s2 d5,
  L16 nl2 s2 d5, L8 nl3 s5 d5 e-prop + Frozen dev; Anchor dev L16 nl2 s2 d5), P1 protocol
  (old nets, dropout 0.20), P1 Frozen/e-prop rows reused (bit-reproducible).
- Seeds 7000–7019 first (60 units, MDE ≈ 3.7) → interim analysis → extend the same
  resumable run to 7020–7039 (120 units). Pre-check: Frozen-dev arms really have learning
  off (`learn` must be a bool — a past bug passed the string "Frozen"), configs parse
  correctly. Read-out: gain retained per arm with bootstrap CI, Holm e-prop dev vs matched
  Frozen dev, minimum levels / maximum c2c at which the gain survives, anchor check,
  retention-vs-levels figure. Do not launch tier 2; recommend.
- Code: `src/nmc/controllers/eprop_device.py`, `scripts/powered_retest.py` (" dev L"
  branch, `--out`), `scripts/powered_analysis.py`, `scripts/da_figures.py --merge`.

### Track B — close R4 phase 1: DR-frozen + offline-retrain ceiling (GPU + ≤ 8 CPU, ≈ 1 day)
- **DR-frozen SNN v2** (3 training seeds): same recipe as SNN v2 (t2_* scripts, events,
  membrane readout, 2 SNN-driven DAgger rounds), but training/DAgger episodes randomise
  the shift class (steer_bias, cmd_latency, lidar_yaw over 0 → 1.2× the chosen severity,
  random sign/onset) + a fraction of trap/wall layouts + the original fault mix + clean
  episodes. Trap layouts for training must be disjoint from `E1_LAYOUTS` and from the 12
  η-screening layouts (`archive/P3_adaptation/eta_calibration.md`). Training seeds
  disjoint from evaluation seeds (E1 env 3,100,000+; E2/E3 800,000+; screening
  50000–60011). **Write the DR distribution down before training.**
- **Ceilings**: per shift, SNN v2 fine-tuned with that fixed shift (warm start allowed,
  documented); for traps, a net fine-tuned on disjoint trap layouts (or MPC 98.3 % as
  reference if ill-posed — say why).
- Evaluate on the identical phase-1 units with `scripts/p3_runner.py` (additive experiment
  entries; never modify the hash-locked `eta_choice.json`), plus DR no-shift pair.
  Exploratory if time: ThreshAdapt on top of DR-frozen (E1, cmd_latency).
- Finish the pre-registered criteria (R4 §5): "adapts" iff Δ vs Frozen > 0 (Holm) **and**
  Δ vs DR-frozen ≥ 0; % of ceiling recovered. Answer the E1 out-of-distribution caveat.
- Archive: `archive/P4_dr_ceiling/`.

### Track C — make threshold adaptation safe: S4′ (light CPU, after A/B are launched)
- ThreshAdapt helps (traps +19.9, latency +3.5) but costs −25.8 under steer_bias
  (static collisions 26 % → 50 % from episode 1). Design a **homeostatic gate** that
  freezes or reverses threshold drift when a local signal says it hurts (e.g. rising
  collision proximity / steering-error / TD-error sign). Search the literature first
  (intrinsic plasticity, homeostatic gating, neuromodulated threshold adaptation in SNN
  control, 2023–2026) and pick the SOTA formulation.
- Also the **adaptive-threshold sigma-delta encoder** arm (Prodromakis-linked, R5) on E3
  (lidar_yaw) and sensor bias.
- Pre-register the gate's criteria in the archive README **before** evaluating; tune only
  on screening layouts/seeds; then evaluate on all four phase-1 shifts + no-shift.
  Success = keeps the trap/latency gains and removes the steer_bias loss (TOST vs Frozen
  there). Archive: `archive/S4_homeostatic_gate/`.

### Track D — FPGA groundwork, M7′/D1 (no heavy compute)
- **D1 fixed-point golden model**: a bit-exact Python int8/ap_fixed model of the SNN v2
  forward pass (ALIF, membrane readout, sigma-delta events) and of the plasticity engine
  (ThreshAdapt and e-prop/ABCD datapath). Quantisation study: closed-loop success of int8
  (and int4/int6) SNN v2 vs float on a powered unit set (`scripts/quant_check.py` exists
  for the old nets — extend it). Memory budget vs Zynq-7020 BRAM (R1 §5).
- **HLS C++ core** (forward pass, time-multiplexed, AXI-Stream/AXI-Lite interfaces) with
  a C-simulation testbench that matches the golden model bit-exactly (g++ is enough; use
  Vitis HLS only if already installed). cocotb/Verilator/Icarus tests only if already
  installable without licences.
- Update `fpga/README.md` (it still describes the old "PL does only R-STDP update" plan).
  Literature: FireFly / FireFly-P, recent SNN-on-Zynq accelerators, event-driven SNN cores
  2024–2026. Archive: `archive/F1_fixed_point/`.

### Track E — locomotion cleanup (GPU after Track B training)
- Seeds 1–2 for the four λ = 0.3 L-A arms (CPG T3/T2, no-CPG T3/T2) and a **held-out**
  walk test (new seeds/commands) to remove the selection bias.
- L7-style PPO fine-tune (decaying BC/DAgger loss, asymmetric privileged critic) of the
  no-CPG T2 λ0.3 walker (80 nJ) to lower CoT toward ≤ 0.18 while keeping energy below the
  int8 MLP. **Verify by video** (upright ~0.30–0.35 m, all legs step, tracks the command).
- Energy with `scripts/la_energy.py` (L8 accounting). Archive into
  `archive/LA_cpg_residual/` (new section) or `archive/L9_walker_ppo/`.

### Track F — literature (continuous, whenever waiting)
- Sweep 2024–2026 for: threshold/intrinsic/homeostatic plasticity in SNN robot control;
  on-line plasticity on strong pretrained nets (why gains vanish); meta-learned plasticity
  (ABCD, ES) for robots; memristive on-chip learning with device non-idealities
  (NeuroSim, write-verify, Prodromakis group, Antonakopoulos group at Patras — FPGA PCM
  emulators); SNN quadruped locomotion and energy (PopSAN, ILC-SAN, Jiang et al. 2023,
  2025–2026 work); FPGA SNN accelerators; sigma-delta/event encoders.
- For each useful paper: add to the matching `docs/references/<topic>.md` with a one-line
  "why relevant"; if it changes a design choice, add a decision entry in
  `docs/references/sota_decisions.md` (Dnn: context → options → choice → why → fallback).
  Write a dated summary `archive/R6_literature_2026-11-28/README.md`. Never copy large
  passages; summarise.

### Track G — writing (continuous)
- Create a thesis skeleton (e.g. `thesis/` or `docs/thesis/` with one md per chapter):
  Introduction, Background, Platform, Navigator (SNN gap story), Plasticity (P1 → P2 →
  P3 → DR/ceilings; negative results framed by the literature), Device-aware learning,
  Locomotion, Energy, FPGA, Discussion, Future work.
- Draft the results chapters from the archives with exact numbers and figure references.
  Mark every claim with its archive source. Keep statistical language precise.

### Backlog (only if A–G are running/done; decide yourself, record why)
L-B weak-leg adaptation (body shifts that cause falls), E5 onset/offset, E6 dose-
response, E7 held-out family + M10 meta-ES (lower priority now that both learning rules
are null on SNN v2), CIM discussion paragraph, a short full-stack demo video (L-C).

## 6b. Full experiment catalogue (everything designed so far, with status)

The detailed design is in `archive/R4_experiment_design/README.md` §3–§5 (read it). Every
navigation experiment uses the same arms: Frozen SNN v2, DR-frozen SNN v2, e-prop,
R-STDP, ThreshAdapt, homeostatic per-ray input gate, (meta-learned ABCD rule), offline-
retrain ceiling, and mechanism controls for any winner (TD-shuffle, per-episode reset,
neuron-shuffle, no-shift pair). Work through this list after §6 A–G, choosing by expected
thesis value; record why in the weekend log.

| id | experiment | status 27 Nov | what is left |
|---|---|---|---|
| E1 | repeated trap map (20 layouts, cross-episode learning) | done (P3) | DR/ceiling (Track B); E6 dose-response of ThreshAdapt over trap difficulty; per-layout-type analysis (cul-de-sac vs sliding door vs zigzag) |
| E2a | actuator asymmetry (one leg weak → pulls to one side) | screened: causes **falls**, not nav errors | run as **L-B** on the walker |
| E2b | payload / torque loss | screened: falls | L-B |
| E2c | command latency (1 s) | done (P3): ThreshAdapt +3.5 | DR/ceiling; E6 latency sweep (0.25–2 s) |
| E2d | ice / sand | old nets only (M4c, null at rigor) | optional on SNN v2 |
| — | steer bias 0.7 rad/s | done (P3): ThreshAdapt −25.8 | Track C gate must fix it |
| E3a | LiDAR mount yaw 30° | done (P3): all ≡ | adaptive-threshold sigma-delta arm (S4) |
| E3b | Gaussian range noise | implemented (`range_noise`), **not run** | screen severity on screening seeds → full run with all arms |
| E3c | stale scans (k-step delay) | implemented (`lidar_stale`), **not run** | same |
| E3d | halved scan rate | implemented (`scan_rate`), **not run** | same |
| E4 | world shifts: faster obstacles, pursuers, denser crowds | **not implemented** | implement additively in `go2_nav_env.py`, screen, run; report dynamic-collision rate |
| E5 | onset → offset → second shift within a block | not run | forgetting / drift after offset, transfer; most relevant for ThreshAdapt (does drift hurt after the shift ends?) |
| E6 | severity sweep (dose-response) | not run | for every shift where an arm has an effect (traps, latency, steer bias): effect vs severity slope |
| E7 | held-out fault family + meta-learned rule (M10 ES, ABCD) | not run | lower priority (learning rules null on SNN v2); run a cheap version only if A–G are done |
| S4 | homeostatic per-ray input gate + adaptive-threshold sigma-delta encoder | not run | Track C |
| D-A (i) | device-aware e-prop, P1 dropout, old nets | pilot done | Track A powered grid |
| D-A (ii) | device-aware plasticity on SNN v2 at the strongest R4 effect | not run | after Track C: device-aware **threshold** adaptation (thresholds stored as memristive states) on traps / latency — new and directly hardware-relevant |
| L-A | CPG + spiking residual walker | done, 1 seed | Track E (seeds, held-out test, PPO) |
| L-B | weak-leg adaptation (60 % torque on one leg): per-leg CPG amplitude/phase/threshold adaptation vs frozen vs DR walker vs weight plasticity | not run | after Track E; heading drift, speed, falls, adaptation curve, **video** |
| L-C | full stack: SNN v2 navigator → spiking walker | not run | end of weekend if time: one video + energy per metre |
| CIM | compute-in-memory paragraph for the energy chapter | not written | Track G, cite measured per-MAC figures only |
| M12 | navigator base improvement (RL fine-tune / dynamic-obstacle-aware teacher) | not run | backlog |

## 6c. Archiving checklist — mandatory for EVERY experiment, no exceptions

The student explicitly asked for **heavy archiving, utmost detail, md + small GIFs for
everything**. Treat an experiment as unfinished until all of this exists:

1. `archive/<ID>/README.md`: question/hypothesis, design, pre-registered criteria (written
   **before** running, with the date), exact reproduce commands, environment/commit hash,
   results tables with 95 % CIs and Holm p, verdict against each criterion, mechanism
   controls, caveats/threats to validity, negative results stated plainly, file list.
2. Raw data: per-episode CSVs, run logs, JSON configs, seeds used, η/severity choice files
   (hash-lock them when they are pre-registered).
3. Figures (PNG, readable, legends never covering data): forest plot of Δ vs Frozen,
   learning curves (success per episode index), per-net / per-layout breakdown,
   failure-composition bars (reached / static collision / dynamic collision / timeout /
   fall), energy where relevant.
4. **GIFs (small, ~80–90 dpi, < 400 KB each), at least two per experiment:**
   - an **episode replay** of the robot (top-down map + LiDAR rays + trajectory; side by
     side Frozen vs the winning arm, same seed), labelled with arm/episode/outcome;
   - an **animated key figure** (forest plot or learning curves built up frame by frame);
   - for locomotion: a walking video GIF (MuJoCo replay) for every policy claimed to walk,
     forward and backward, plus a frame strip PNG.
   - for literature/reviews/statistics/energy work too: an animated summary figure.
   State in the README whether a replay is typical or a best case.
5. Debug-log entry for every non-trivial problem (`docs/debug-log/`, + index line).
6. Decision entry in `docs/references/sota_decisions.md` when a method choice was made,
   with the papers that justified it; references added to `docs/references/<topic>.md`.
7. ROADMAP row + R4 phases table updated; weekend log updated; memory updated at day end.
8. Local commit (no push), excluding `data/`, `assets/`, audio/video.

## 7. How to work

- **Parallel subagents.** Launch independent tracks as background subagents with
  precise, self-contained briefs (goal, files to read, constraints from §4, CPU/GPU
  budget, what is already ruled out, exact deliverables). One track per agent; never two
  agents on the same files. Tell each agent not to commit/push — **you** review and commit.
- **Verify every agent report yourself**: recompute the headline numbers from the raw
  CSVs, check unit counts, check pre-registered criteria compliance, look at the GIFs.
  Agents' mistakes come back in the same confident tone as their findings.
- **Never idle.** While jobs run: literature (F), writing (G), FPGA model (D), reviewing
  agent output, improving figures. When a track finishes, start the next one from §6 or
  the backlog without waiting for the student. If something unexpected comes up (a bug, a
  surprising result, a better method in the literature), handle it yourself: diagnose,
  fix, document, and continue. Only stop a track for the hard rules in §4.
- **Decisions**: when a choice is the student's in principle but blocking, pick the
  sensible, SOTA-leaning default, write it in the weekend log + `sota_decisions.md`
  ("decided autonomously on <date>, revisit"), and continue.
- **Statistics protocol** (P1): paired units (training seed × evaluation seed), paired
  t + Holm, Wilcoxon, TOST ±5 pts, learning-curve DiD, GEE slope interaction, bootstrap
  CIs, MDE at 80 % power. Use `scripts/powered_analysis.py` / `scripts/p3_analysis.py`.
  Severity and η always chosen on screening seeds/layouts that are never evaluated.
- **Archive per result**: `archive/<ID>/README.md` (question, design, pre-registered
  criteria, exact commands to reproduce, tables with CIs, verdict against criteria,
  caveats, files), raw CSVs, logs, figures (PNG), **1–3 small GIFs** (an episode replay
  and an animated key figure; < 400 KB each), and an entry in ROADMAP + the R4 phases
  table where relevant. Debug-log entry (`docs/debug-log/YYYY-MM-DD_<slug>.md`: symptom →
  cause → fix → lesson, + index line) for every non-trivial problem.
- **Commit** after each verified result (local only).

## 8. Lessons already paid for (don't repeat them)

- One seed lied repeatedly (M4 "30 %", M4c sand/ice, "T = 1 ties the MLP"). Replicate
  before claiming.
- The P1 dropout onset was misdocumented ("8 s" — it is beams 8–13 from t = 0.5 s;
  `sensor_dropout_start` is a beam index). Read the code, not the variable name.
- A string passed where a bool was expected (`learn="Frozen"`) silently made "frozen" arms
  learn. Type-check flags.
- A Windows path bug once overwrote training data files; never write outputs into input
  paths; check file sizes/hashes after writes.
- Offline loss ≠ closed-loop behaviour; good reward ≠ walking. Watch the robot.
- Legends hiding data rows, cumulative counters misread as per-episode rates — check
  every figure by eye.

## 9. End of each day and end of weekend

- Update the weekend log with: what ran, verified numbers, verdicts vs criteria, what is
  still running (with ETA and how to resume), problems + fixes, decisions taken, files
  added, commit hashes.
- Update project memories (state + plan), ROADMAP, R4 phases table, sota_decisions.
- Sunday evening: a 1-page **"Monday brief"** at the top of the weekend log — the 5 most
  important findings, what the student must decide, what to push, and the recommended
  next week.

Start now with Step 0.
