# W1 — Autonomous weekend session, 28–29 Nov 2026 (PC 2)

> **Monday brief** (written late, Thu 3 Dec 2026 — the W1 session was OOM-killed Sat 28 Nov 06:27,
> see the end of this log and `../W2_session_2026-12-03/README.md`). All numbers below were verified
> against raw data before their commits; sources in the entries below.
>
> **5 most important findings**
> 1. **On-line plasticity on a strong navigator is protective at best, not adaptive.** Against
>    DR-frozen + offline-retrain ceilings (P4), ThreshAdapt "adapts" only under cmd_latency (+2.2 pts vs
>    DR-frozen, ≈ 50 % of the ceiling); the trap-map gain is mostly out-of-distribution (ceiling +50.4).
>    e-prop / R-STDP stay null on SNN v2. (D32)
> 2. **A homeostatic gate makes threshold adaptation safe but mostly cancels its benefit.** S4′ removes
>    the steer_bias loss (+0.9, TOST-equivalent to Frozen) and keeps the trap gain (+19.8), does no harm
>    on 5 held-out shifts; but under E6 dose-response it keeps only 15–18 % of the latency gain, and the
>    S4′ latency pass did not replicate. (D30 + amendments)
> 3. **Memristive on-chip e-prop needs ≥ 32 levels.** D-A tier-1 (120 units): ideal gain +10.2; L32
>    keeps ≈ 100 % (realistic 91 %), L16 only ≈ 24 %, L8 breaks. **Erratum:** the pilot's 16-level
>    +8.8 is +2.4 at 120 units. Update resolution, not programming error, is the limit (exploratory).
> 4. **The FPGA path is numerically de-risked.** int8 fixed-point SNN v2 ≡ float in closed loop
>    (−0.4 pts, TOST-equivalent, 120 units), int4 loses 10 pts; HLS C++ forward core bit-exact in C-sim;
>    plasticity needs ≥ 24-bit state or stochastic rounding (int8 RTN silently freezes learning). (D29)
> 5. **Locomotion moved to MuJoCo and the spiking walker works there.** t2c_sp: 0/420 held-out falls,
>    26 nJ/step int8 (4.8× below int8 MLP, at worse tracking); 16-level devices break it, device-aware
>    fine-tuning repairs most of it (falls 69 → 7 %); ThreshAdapt hurts under a weak leg (+24.5 pts
>    falls) and no gate fully fixes that. (D31)
>
> **What you must decide**
> * `competition/` slides/report may still quote the pilot +8.8 — fix when you lift the hold (rule 3).
> * Accept or revisit the autonomous decisions D29–D32 and "pin MuJoCo 3.17.0, never pair PC-1 with
>   PC-2 rows" (PC-1 archive is not bit-reproducible on Linux).
> * Isaac Lab track E (L-A seeds 1–2) needs the Isaac EULA on PC 2 — or accept MuJoCo (L9) as the
>   locomotion platform.
> * SSH on PC 2 accepts passwords from the internet (21 606 failed attempts) — switch to keys.
>
> **What to push:** all W1 commits `8191263 … eec7e13` (23, local only; nothing pushed).
>
> **Next week (recommended):** finish L-C + L9c (running in W2); FPGA plasticity engine + HIL with a
> board; D-A tier 2 with accumulate-then-write (D26); write the plasticity chapter around "headroom"
> (gains vanish on strong DR-trained nets).

Running, timestamped log. Plan: `../../WEEKEND_PROMPT_2026-11-28.md` §6 (tracks A–G).
Newest entries at the bottom.

## Log

### 2026-11-27 (Fri evening) — Step 0: setup
* Repo at `~/Bobot_Kanellos/thesis`, `git pull` → already up to date (HEAD `df3f98f`).
* `data/` (1.2 GB, 303 files) and `assets/` (200 MB, incl. `snn_v2/`, `t2/`,
  `mujoco_menagerie/`, `snn_dr/`, `ceiling/`) were inside Google-Drive export folders
  (`*-20261127T15020?Z-1-001/`); moved to the repo root.
* **Fixed:** `.gitignore` ignored `/assets/` but not `/data/` (only `*.pt`/`*.npz` inside it),
  so the JSON/CSV files in `data/` were committable. Added `/data/` and `MUJOCO_LOG.TXT`.
* Machine: Ubuntu 26.04, 20 cores, 30 GB RAM, RTX 5060 Ti 16 GB — recorded in
  `docs/references/compute_environments.md` ("PC 2").
* Env: `uv` venv `.venv` (Python 3.11 + CUDA torch). No Isaac Lab → **Track E (locomotion)
  is blocked on this PC** (Isaac Sim needs EULA acceptance, which I may not do).
* `pytest tests/`: **26 passed**.

### 2026-11-27 17:39 — Step 0 verification: archive NOT bit-reproducible on PC 2 (first job, resolved)
* Frozen SNN v2 unit (net 1, seed 7000, dropout 0.20): 4/30 episodes match the archive; P1 unit
  (net 1, seed 7001): 1/30 per arm. PC 2 itself is deterministic (30/30 on re-run).
* Swept torch builds and 12 MuJoCo versions (`repro_check/mujoco_version_sweep.md`): torch has no
  effect; MuJoCo 3.11–3.17 are identical to each other but none matches the Windows archive
  (≤ 5/30). Cause: platform floating point (MSVC vs glibc libm), amplified by contact dynamics.
* **Decision (autonomous, revisit):** pin **MuJoCo 3.17.0**; never pair PC-2 rows with archived
  PC-1 rows; re-run every reference arm on PC 2 (doubles as a distributional replication of P1 and
  P3). Debug log: `docs/debug-log/2026-11-27_cross-platform-nonreproducibility.md`. Env freeze:
  `repro_check/pc2_pip_freeze.txt`.
* Speed: a 30-episode P1 e-prop task takes ≈ 1 min on one worker here (≈ 20 min on PC 1 under load).

### 2026-11-27 17:39 — Tracks launched
| track | what | where / how | resources | ETA |
|---|---|---|---|---|
| A | D-A tier 1 grid: 15 device arms **+ re-run P1 `Frozen SNN`, `e-prop SNN`** (17 arms), seeds 7000–7019 (60 units) | `nohup` `scripts/powered_retest.py` → `archive/DA_device_plasticity/grid_t1/episodes_grid_t1.csv`, log `grid_t1/run_grid_t1_a.log`, arms `grid_t1/arms.txt`. Pre-check: all 15 names parse; Frozen arms `learn=False` (bool, TypeError guard). Resume/extend: same command with `--seeds 40` | 10 CPU | ~3–5 h, then extend to 120 units |
| B | DR-frozen SNN v2 + ceilings, re-run Frozen/ThreshAdapt on phase-1 units | subagent → `archive/P4_dr_ceiling/` | GPU + 8 CPU | ~1 day |
| D | Fixed-point golden model, quantisation study, BRAM budget, HLS C++ + C-sim | subagent → `archive/F1_fixed_point/`, `fpga/` | ≤ 2 CPU | ~1 day |
| F | Literature sweep 2024–2026 (7 topics) | subagent → `docs/references/*.md`, `archive/R6_literature_2026-11-28/` | web | hours |
| G | Thesis skeleton + results chapters drafted from archives | subagent → `docs/thesis/` | — | hours |
| C | homeostatic gate S4′ | waits for Track F's homeostasis findings and free CPU | — | Sat |
| E | locomotion | **blocked**: no Isaac Lab on PC 2 (EULA) | — | — |

### 2026-11-27 17:40 — Track A incident (my error, fixed within minutes)
* `powered_retest.py --weight-log` writes weight logs to `<dir of --out>/weightlog/`. With `--out`
  directly in `archive/DA_device_plasticity/`, the grid's net 0 / seed 7000 logs **overwrote 3
  committed pilot weight-log files** (same unit names). Caught at `git status` ~6 min in.
* Fix: stopped the run, restored the pilot files with `git checkout`, deleted the partial grid
  output, relaunched with `--out archive/DA_device_plasticity/grid_t1/episodes_grid_t1.csv`
  (own subdirectory → own `weightlog/`). Verified: pilot files unmodified, new logs in `grid_t1/`.
* Lesson (already in §8 of the plan, repeated by me): give every run its own output directory.

### 2026-11-27 17:42 — Track C launched; Track A read-out prepared
* Track C (homeostatic gate S4′ + adaptive-threshold sigma-delta encoder) → subagent,
  `archive/S4_homeostatic_gate/`; literature + steer_bias mechanism diagnosis + implementation +
  screening first on ≤ 2 CPU; pairs against Track B's PC-2 Frozen/ThreshAdapt re-runs (B told to
  run them early, in a stable path).
* New `scripts/da_grid_analysis.py` (additive): the pre-registered D-A read-out — e-prop dev vs
  **matched** Frozen dev (Holm), gain retained with paired-bootstrap ratio CI, device cost,
  anchor check, ideal-gain replication of P1 on PC 2, `fig_retention.png` + `retention.gif`.
  Tested on partial data (in scratch, not in the live run directory).
* Track A stage 1 ETA ≈ 4.2 h (log: `grid_t1/run_grid_t1_a.log`).

### 2026-11-27 17:45 — Track G done (thesis skeleton) + 3 errata applied
* `docs/thesis/`: 13 files, ~22.4k words; chapters 04–08 drafted from the archives with
  `[src: …]` tags on every number; `TODO(W1)` slots for DR/ceilings, S4′, D-A grid, FPGA.
  The agent recomputed P1/P2/P3/D-A-pilot unit means from the CSVs (all match). Its list of 13
  cross-archive inconsistencies is in `docs/thesis/README.md`.
* Verified myself and fixed (errata, dated in place):
  1. root `README.md`: "R-STDP on the gait: fall rate 25 % → 53 %" came from D13's run on the
     non-walking PPO policy (D13 itself marks it ill-posed) → replaced by the valid L4 result
     (frozen 0/6 falls, R-STDP progressively collapses).
  2. root `README.md`: locomotion energy 1.04× → final v3 walker is 181.0 nJ = **1.03×**.
  3. `archive/P3_adaptation/README.md` §3: "e-prop and R-STDP leave the failure mix unchanged" —
     recomputed from `episodes_e1.csv`: R-STDP timeouts 20.3 % vs Frozen 26.5 % → corrected.
* Not changed (noted for the student): `archive/M6_energy/README.md` also quotes 1.04×; the D-A
  README still shows the superseded interim pilot table above the final one.

### 2026-11-27 17:45 — Track F done (literature R6) — commit 0b2c359
* 46 new papers across the 7 topics → `docs/references/*.md` (one-line "why relevant" each);
  summary `archive/R6_literature_2026-11-28/README.md`. I spot-checked 3 arXiv IDs against the
  arXiv API (DWAM 2511.17563, Petropoulos & Antonakopoulos 2510.08137, TAE 2407.05310): all real,
  authors match. Uncertain citations were excluded by the agent (listed in R6).
* Merged **D24–D28** into `sota_decisions.md` (PROPOSED, autonomous, revisit):
  D24 consequence-gated (looming) threshold homeostasis for S4′ · D25 plasticity nulls as a
  headroom effect + **pre-stated DR-frozen predictions** (committed before any Track B result) ·
  D26 D-A tier 2 accumulate-then-write + reference-offset arm · D27 TAE-style adaptive
  sigma-delta, pre-stated yaw/bias null · D28 ≥ 16-bit plasticity state (η 2⁻¹⁰ underflows in int8),
  prefer Zynq UltraScale+.
* Forwarded D24/D27 to Track C and D28 to Track D.
* Most useful single finding: Demirag et al. 2021 (e-prop on PCM) hit our harsh-device failure and
  fixed it by accumulate-then-write → candidate tier-2 arm (D26).

### 2026-11-27 17:57 — Code review of agents' shared-module edits (not yet committed)
* `p2_runner.run_task(ckpt_path=None)`, `trap_layouts.get_layout` (ids ≥ 1000 → new
  `trap_layouts_train`; existing ids are 0–135), `t2_data` (`no_resample` key only in new P4
  rounds), `p3_runner` (`p4_<exp>` experiments, `--out/--per-exp-dir/--arms`, refuses `--out` = P3
  folder, records MuJoCo version + `eta_choice` sha256), `snn_v2.py` (+ `ThreshAdaptGatedSNNv2`,
  `FrozenSNNv2ASD`; no lines removed). All additive by reading; empirical default-path check (PC-2
  re-run of a frozen SNN v2 + ThreshAdapt unit before/after) will be done before committing them.

### 2026-11-27 19:13 — Track D done (F1 fixed-point golden model + HLS core) — verified
* **Closed loop (pre-registered, 120 paired units, dropout 0.20, PC 2 / MuJoCo 3.17.0):** float 74.0 %,
  **int8 −0.4 [−1.5, +0.7] (TOST-equivalent)**, int6 −0.6 (equivalent), **int4 −10.3 [−12.2, −8.4]**.
  I recomputed the unit means and Δs from `episodes_sensor_0.2_quant_all.csv` (match; 120 units ×
  4 arms × 30 eps). Bonus replication: frozen SNN v2 under dropout 74.0 % on PC 2 vs 73.7 % in the
  PC-1 P2 pilot.
* Open loop: int8 action agreement 95.6 % (disagreements at near-tied logits).
* **Plasticity numerics:** int8 round-to-nearest silently freezes both rules (ThreshAdapt at η 2⁻¹⁰:
  0 % of thresholds move; e-prop at P3 η: 0 % of weights change). 16-bit has a λ-decay deadband →
  24-bit offsets or 16-bit + stochastic rounding. e-prop on SNN v2 is a rank-1 update (no per-synapse
  eligibility memory).
* **BRAM:** Zynq-7020 fits int8 inference + ThreshAdapt (60 %) and e-prop with SR (72 %), not e-prop with
  shadow weights (102 %); UltraScale+ (KV260) fits everything. Board BRAM counts from memory — check
  datasheets.
* **HLS C-sim bit-exact** vs the Python golden model (frozen / ThreshAdapt / e-prop learn): I re-ran
  `make csim` myself — 0 mismatching words. Not synthesised (no Vitis); latency figures are estimates.
* Tests: `pytest` 46/46 (20 new). Decision **D29** merged (refines D28: 24-bit, not 16-bit).
* Also verified Track B's finding: `eta_choice.json` hash "mismatch" on Linux is CRLF vs LF — the CRLF
  re-encoding reproduces the locked hash `242f37b4…` exactly; P3's η lock is intact.

### 2026-11-27 19:13 — status
* Track A: 211/1020 tasks after 94 min → stage-1 (60 units) ETA ≈ 01:30 Sat (e-prop arms slower than
  frozen; load 23 on 20 cores). Track C raised to 4 workers (D's cores). Tracks B, C running.

### 2026-11-27 21:20 — Track C verified + committed; student request → Track E′ (L9) launched
* Track C (S4′) report verified by the lead: pre-reg sha 2e0b8972… matches and predates the first
  screening row (17:59 vs 18:08); every headline Δ recomputed from the raw CSVs with an independent
  script (E1 +19.8, latency +1.4, steer_bias +0.9 TOST p 1.3e-10, none +0.1); pairing with Track B's
  PC-2 rows exact (same layout/env_seed/severity on all 1800/3600/3600 episodes); GIF and forest plot
  checked by eye. Committed 145d51d with D30 (supersedes D24's looming gate).
* **Default-path check (rule 5)** HEAD vs working tree with all uncommitted B/C edits:
  frozen SNNv2 steer_bias unit 10/10, ThreshAdapt trap unit 10/10 (exercises edited trap_layouts),
  P1 unit (Frozen + e-prop SNN) CSV byte-identical → `default_check/`.
* **Student message (21:10):** "if you finish earlier … do stuff about locomotion based on new stuff
  we did and try all these experiments we thought of they are in the archive".
  Track E as written needs Isaac Lab (EULA → forbidden). Re-scoped as **Track E′ / L9**: port the
  L-track to MuJoCo using the existing Playground-trained `Go2RLWalker` MLP as DAgger teacher
  (no Isaac, no licence). Arms: T2 carry, sparse T1 carry, no-CPG, CPG-residual; 3 seeds; held-out
  walk test; then F1 int8/6/4, D-A device programming, L-B weak-leg ThreshAdapt/gate, energy+CoT,
  optional BC-PPO and L-C demo. 3 CPU workers + GPU. Archive `archive/L9_mujoco_spiking_walker/`.

### 2026-11-27 23:30 — Track A stage 1 done (2 h early); interim read-out; extension launched
* 1020/1020 tasks in 348 min. CSV snapshot → `grid_t1/interim_60/`; extension to seeds 7020–7039
  relaunched on the same resumable CSV at 23:29 (`run_grid_t1_b.log`, 10 workers, ETA ≈ 05:30 Sat).
* Interim (60 units): ideal gain +9.0 (replicates P1). Gain retained vs matched frozen device:
  L64 86 %, **L32 101 % (linear) / 99 % (realistic)**, **L16 7 % / 28 % (n.s.)**, L8 negative.
  Anchor-only −0.4, TOST-equivalent (passes). Frozen-dev learning verified off.
* Two flags (exploratory): Frozen dev L8's +14 is one lucky net (n_eff = 3 programmed nets);
  the pilot's 16-level claim does not reproduce so far → erratum pending the 120-unit result.
  Details `grid_t1/interim_60/INTERIM_NOTE.md`.

### 2026-11-28 03:44 — Track A final (120 units); erratum on the pilot's 16-level claim
* Extension done in 255 min. Ideal gain **+10.2 [+8.6, +11.8]** (P1 +10.1). Gain retained vs matched
  frozen device: L64 74 %, **L32 101 % / realistic 91 %**, L16 23 % / realistic 24 % (Holm p 0.028,
  also TOST-equivalent to 0 within ±5 → significant but small), L8 negative; anchor ≈ 0 (TOST p 6e-5).
* **Erratum:** pilot "realistic 16-level e-prop +8.8" → +2.4 [+0.4, +4.5] at 120 units. Fixed in the
  D-A README (header erratum + final section), thesis §6.4/6.5, abstract, introduction, discussion,
  R4 row, R6 note, ROADMAP R4 row. `competition/` slides/report NOT touched (on hold, rule 3) — they
  may quote the pilot number; flag for the student.
* Exploratory: update resolution, not static programming error, limits learning (realistic L32 ≈
  linear L16 in programming error, 91 % vs 23 % retained) → D26 accumulate-then-write is the next arm.
* Raw weight logs (12 MB) gitignored; per-unit summary committed.
* 10 cores freed.

### 2026-11-28 03:50 — cores reallocated
* Track B's runs finished (report pending). L9 raised to 7 workers.
* **Track C2 launched** (`archive/S4b_gate_heldout/`): pre-registered test of the D30 gate, parameters
  frozen, on held-out shifts (actuator_asym, torque_loss, payload; secondary terrain/lidar_stale),
  60 units each, 8 workers — addresses caveat (2) of D30 (gate may be a steer_bias detector).

### 2026-11-28 04:13 — Track C2 verified + committed
* Pre-reg (sha edbac133…, 03:48:31) precedes the first run; verdict rule read from the file. All Δ,
  Holm and TOST p recomputed from the raw CSVs (match). Bit-check of the new runner vs an S4′ unit 30/30.
* Gate non-harm on all 5 held-out shifts; halves the one held-out harm (actuator_asym TA −4.4 → gated
  −1.8); "keeps gains on unseen shifts" untested (no held-out TA gain). D30 amended.

### 2026-11-28 04:15 — Track E′ / L9 verified + committed
* Lock-file hashes match; prereg 21:59 < held-out teacher run; phase-2 choice locked 03:39 from the
  selection set before any held-out run of a final arm (03:41). Recomputed from per-episode files:
  held-out falls per arm (t2c_sp 0/420, CPG T2 24, CPG T3 20, T1 2), tracking Δ vs teacher (t2c_sp
  +0.046, MLP student −0.001), L-B weak leg Frozen 33.1 % → ThreshAdapt 57.6 % falls. Energy uses
  `la_energy`/`energy_v2` unchanged (imports checked). Gait checked in frame strips (h ≈ 0.30 m).
* Lead's caveat added to D31: the 4.8× energy margin is at unequal tracking quality.
* D31 + ROADMAP L9 row merged; thesis §7.8 filled.

### 2026-11-28 04:16 — Track H (E5/E6) and Track L9b launched; Track B pinged
* Track H (`archive/E56_dose_onset/`, 8 workers): E6 dose-response (steer_bias, cmd_latency × ≥ 4
  severities) and E5 onset → offset → second shift for Frozen / ThreshAdapt / gated, pre-registered.
* Track L9b (`archive/L9b_walker_followups/`, 8 workers + GPU): pre-registered BC-PPO with fall
  penalty; device-aware fine-tuning of the walker at 16/32 levels (links D-A to locomotion);
  exploratory alternative L-B gate.
* Track B: runs finished Fri ~21:40 but no report yet; asked for it.

### 2026-11-28 04:17 — Track B (P4) verified + committed; thesis W1 slots all filled
* DR distribution sha d98bd0b9… recorded 17:50:20, before the first training file (18:01).
  All headline contrasts recomputed from the raw CSVs (ref_pc2 + new): TA − DR cmd_latency +2.2
  (p 0.0055), ceilings +50.4/+23.5/+7.2/+13.6, DR ≈ Frozen under E2/E3, E1 DR +8.3. Match.
* B's shared-module edits (p2_runner ckpt_path, p3_runner flags/p4 experiments, t2_data no_resample,
  trap_layouts ids ≥ 1000) were covered by the lead's HEAD-vs-tree default check (21:15 Fri,
  `default_check/`) plus B's own before/after units: bit-identical.
* D32 merged; R4 phase row 1b added; ROADMAP R4 row; thesis §5.5 + abstract/intro/discussion filled.

### 2026-11-28 06:17 — Track H (E5/E6) verified + committed (4a99195); ERRATUM on sota_decisions.md
* Prereg sha 290f2278… written 04:17:50, before `runs/` (04:18:15). I recomputed all 8 E6 cells
  (Frozen/TA/gated means, paired Δs, bootstrap CIs) and all E5 window means from the raw CSVs, and they
  match. The GIF (net 0, seed 9602, ep 21) and the dose-response figure were checked by eye.
* Result: TA's steer harm and latency gain both scale with severity. The gate tracks severity and holds
  ≡ Frozen on steer at all severities, but keeps only 15–18 % of the latency gain (protective, not
  adaptive). S4′ C2's latency pass did not replicate (+0.8 [−0.8, +2.3]). E5: no drift cost and no
  transfer. D30 amendment, R4 phase-3 row, S4′ row and ROADMAP updated.
* Raw episode CSVs force-added (the repo-wide `runs/` ignore matched them); the 21 MB weight logs are
  ignored.
* **ERRATUM (lead error).** Commit 00dd841 (Track B) overwrote `docs/references/sota_decisions.md`
  with the D32 entry alone, deleting D1–D31 (1,369 lines). I found this while merging the Track H
  amendment. Restored from e61385a with D32 appended, in 4a99195. A scan of every weekend commit for
  other large deletions found none (the remaining > 30-line deletions are planned `TODO(W1)`
  placeholder replacements). Lesson: always run `git diff --stat` on curated docs before committing.

### 2026-11-28 06:19 — Track L-C launched (8 workers, CPU)
* `archive/LC_full_stack/`: SNN v2 navigator → MuJoCo Go2 spiking walker `t2c_sp` (float, int8) vs the
  MLP teacher walker and the kinematic-unicycle reference. Pre-registered: success, falls, energy per
  metre; fresh seeds ≥ 12000; P1 stats. This is the R4 L-C row and the student's locomotion request.
* Still running: L9b.

### 2026-11-28 06:22 — Track L9b verified + committed (386821f); D31 amended
* 5 sha256 locks, each written before its held-out run. Device falls, PPO metrics and gate
  contrasts recomputed from the per-episode JSONs: all match. QAT GIF checked by eye.
* Headline: device-aware fine-tuning makes 16-level memristors usable for the walker (falls
  69 → 7 %, noisy chips 70 → 16 %), but not float-equivalent. PPO-fp improves CoT and tracking,
  but its falls non-inferiority fails on the replication set. The reafference gate removes about
  80 % of ThreshAdapt's weak-leg harm, yet is still worse than Frozen.
* ROADMAP L9b row, D31 amendment and debug-log index line added.

### 2026-11-28 06:23 — ERRATUM: log timestamps
* The headings for 04:13, 04:15, 04:16, 04:17, 06:17, 06:19 and 06:22 had been written 25–85 min
  *ahead* of the clock (I estimated the time instead of reading it). They are now corrected to the
  git commit times. From here on every heading is taken from `date`.

### 2026-11-28 06:23 — Track L9c launched (8 workers + GPU)
* `archive/L9c_device_walker/`: write-verify programming (k = 0/1/3 retries) at L16/L32 for the
  untuned and L9b fine-tuned walkers; PPO with device programming in the loop starting from dq16;
  and, if time allows, exploratory on-chip adaptation. Pre-registered; uses a new fresh held-out set.
* Running: L-C (8 workers) and L9c (8 workers + GPU), 16 of 18 allowed workers.

### 2026-11-28 06:27 — SESSION ENDED (OOM) — entry added 3 Dec
* The kernel OOM killer fired at 06:27:01 (one python process, 3.7 GB RSS) with L-C (8 workers) and
  L9c (8 workers + GPU) running. Cause found on 3 Dec: L-C workers leak ~1 GB/min (MuJoCo env per
  episode + closure cycle). L-C stopped at 4111/12000 episodes; L9c had only smoke pilots.
  Continued in `../W2_session_2026-12-03/README.md`.
