# P4 — training distribution of the DR-frozen and ceiling nets (written before any training)

**Written:** 2026-11-27, before any P4 training data was collected (only teacher-check episodes,
`data/p4/teacher_check/`, which are not training data) · **sha256 of this file** is recorded in
`README.md` §0 before training starts. Any later change to the plan is listed in README §9
(deviations), never edited in here.

Code that implements it: `scripts/p4_collect.py` (`DR_P`, `DR_MAX`, `DR_ONSET_S`,
`sample_condition`), labels `src/nmc/controllers/mpc_teacher_shift.py`, layouts
`src/nmc/envs/trap_layouts_train.py`, chain `scripts/p4_train_chain.sh`.

## 1. Recipe (identical to SNN v2 except for the data)

SNN v2 (`archive/P2_snn_v2`, `archive/T2_student_v2/s3_events`): direct analog input (41) +
sigma-delta LiDAR events (θ = 0.01, 64 channels) → ALIF 512 → ALIF 512 → 4 non-spiking leaky
readouts (membrane readout), T = 5, state reset at every decision; MPC-teacher distillation
(soft labels KL(softmax(−Q/0.5)) + 0.1 CE), base training from scratch 12 epochs (Adam 5e-4
cosine, clip 1, `--detach-reset`, best-validation epoch), then 2 SNN-driven DAgger rounds
(β = 0, 100 episodes each, fine-tune 4 epochs Adam 2e-4 on all rounds so far, best epoch,
validation split of the base rounds kept). Trainer `scripts/t2_train_snn_seq.py`, unchanged; the
training seed is the trainer `--seed` (0, 1, 2), as for SNN v2.

## 2. DR-frozen SNN v2 (3 training seeds s = 0, 1, 2)

| stage | data | init | schedule |
|---|---|---|---|
| base | rounds 0–9 (the original SNN v2 data: clean + original fault mix, unchanged) **+ DR round 400** (400 teacher-driven episodes from the DR distribution, shared by the 3 seeds) | scratch | 12 epochs, Adam 5e-4 |
| DAgger 1 | + round 4s1: 100 episodes from the DR distribution, **driven by the DR base net of seed s** (β = 0) | DR base | 4 epochs, Adam 2e-4, `--val-base-rounds 0..9,400` |
| DAgger 2 | + round 4s2: 100 episodes, driven by the DAgger-1 net | DAgger 1 | same |

Final nets: `assets/snn_v2_dr/snn_v2_dr_seed{s}.pt` (round ids: s = 0 → 401, 402; s = 1 → 411, 412;
s = 2 → 421, 422).

### The DR distribution (one condition per episode, independent draws)

| condition | probability | parameters |
|---|---|---|
| clean (no shift, no fault) | **0.15** | random map as in T2 |
| original SNN v2 fault mix | **0.15** | `faults.sample_fault(p_none=0)`: dropout / sensor_bias / sensor_range / goal_drift, the T2 severity ranges, onset uniform 0–36 s, applied to the student's input only (as rounds 0–9) |
| `steer_bias` | **0.20** | magnitude U(0, 0.84) rad/s (= 1.2 × R4_CHOSEN 0.7), sign ± with p ½, onset U(0, 10) s |
| `cmd_latency` | **0.20** | round(U(0, 30)) decisions (= 1.2 × 25), onset U(0, 10) s |
| `lidar_yaw` | **0.20** | magnitude U(0, 36)° (= 1.2 × 30), sign ± with p ½, onset U(0, 10) s |
| training trap layout | **0.10** | uniform over the 154 training layouts (ids 1000–1153, §4), no shift |

Composition of the whole DR training set: rounds 0–9 (~1,000 episodes plus the 2 re-corrupted
copies of round 0, all clean / fault mix) and 600 DR episodes per seed (400 shared + 200 own).
Expected DR episodes: 90 clean, 90 fault mix, 120 each of steer_bias / cmd_latency / lidar_yaw,
60 trap. The realised counts per round are reported in the README.

Onset: the evaluation onset is 3 s; the DR onset is random in 0–10 s so that the net sees the
pre-shift → shift transition at varied times (and almost every DR episode, which lasts 10–60 s,
contains the shift). Magnitudes start at 0 so that "small or no shift" is in the distribution.

## 3. Offline-retrain ceilings

Per evaluation shift X ∈ {steer_bias 0.7 rad/s, cmd_latency 25 steps, lidar_yaw 30°} (the
R4_CHOSEN severity, sign +, onset 3 s — exactly the evaluation condition, on training maps):

| stage | data | init | schedule |
|---|---|---|---|
| teacher round | round X00: 200 teacher-driven episodes under X, shared by the 3 seeds | — | — |
| fine-tune 1 | rounds 0–9 + X00 + X(s)1: 100 episodes under X **driven by SNN v2 seed s** (β = 0) | **warm start from SNN v2 seed s** (`assets/snn_v2/snn_v2_seed{s}.pt`) | 4 epochs, Adam 2e-4, `--val-base-rounds 0..9` (= SNN v2's own validation split of rounds 0–9) |
| fine-tune 2 | + X(s)2: 100 episodes under X driven by the fine-tune-1 net | fine-tune 1 | same |

Round ids: steer_bias 500 / 501, 502 / 511, 512 / 521, 522; cmd_latency 600…; lidar_yaw 700…;
trap 800…. Nets: `assets/snn_v2_ceil/ceil_{X}_seed{s}.pt`.

**Trap ceiling (E1).** The same, with mode `trap`: every episode is a uniformly drawn *training*
trap layout (never an E1 or screening layout). This is a family-level ceiling ("SNN v2 retrained
offline on trap-type layouts"). A per-layout ceiling (retraining on the 20 E1 layouts themselves)
would measure memorisation of the evaluation maps and is not run. The MPC teacher's 98.3% on the
E1 layouts (`archive/R4_shifts`) is reported as the absolute reference next to it.

Warm start from SNN v2 is a deliberate choice: the ceiling is "SNN v2 plus offline retraining on
the shift", i.e. what plasticity would ideally converge to from the same starting net.

## 4. Training trap layouts (disjoint from evaluation and screening)

`src/nmc/envs/trap_layouts_train.py`, check `scripts/p4_train_layouts_check.py` →
`train_layouts.md`: 154 layouts (U 40, end gap 32, sliding door 28, zigzag 24, door 12, V 12,
alcove 6). **No template instance (template + parameters, under any of the 8 symmetries) of an
E1 layout or of the 12 η-screening layouts is used**, because a rotated / mirrored copy is the
same ego-centric task; no signature duplicates; start / goal clearances checked.

## 5. Labels

`ShiftAwareMPCTeacher`: the T1 MPC teacher with (i) under steer_bias after onset, the identified
per-action yaw rates W(a, b) (`scripts/p4_sysid_steer.py` → `sysid_steer.json`), and (ii) under
cmd_latency after onset, every candidate prefixed with the actions already queued in the walker
(privileged), so the label is the best action to *issue now*. Identical to the T1 teacher in all
other cases (sensor shifts, faults, traps, pre-onset). Validated closed-loop before training
(`teacher_check.md`).

## 6. Seeds (all disjoint from every evaluation and screening range)

| use | env seeds |
|---|---|
| P4 collection (all rounds) | 9,000,000 + 1000·rid + i (rid 400–822 → 9,400,000–9,822,099) |
| P4 teacher check (not training data) | 9,980,000–9,983,019 |
| existing training rounds 0–9 (unchanged) | 20,000–29,149 (T2) |
| **evaluation, never used for training** | E1 3,100,000–3,101,929 · E2/E3 800,000–803,929 · SNN v2 fault eval 30,000–30,149 |
| **screening, never used** | 50,000–50,019, 60,000–60,029, 5,000,000+, 6,000,000+ (η screening 50000–50003, 60000–60011 unit seeds) |

Trainer seeds (weights init / batch order): 0, 1, 2 as SNN v2.
