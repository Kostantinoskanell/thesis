# I9 yaw wobble: progress and resume guide

Deadline: Steps 1-2 by Wed 16 Dec 16:00 (supervisor meeting Thu 17 Dec); Step 3 after. Nothing committed.
Rules: one Isaac / GPU job at a time (`scripts/i9_queue.sh` is strictly sequential and waits for a free GPU);
CPU work <= 4 processes.

## Resume
* GPU queue (idempotent; skips (tag, driver) rows already in the CSVs):
  `MSYS_NO_PATHCONV=1 wsl.exe -e bash -lc "cd ~; nohup setsid bash /mnt/c/Users/hapos/Desktop/thesis/scripts/i9_queue.sh <stage> > /home/hapos/t1/i9_queue.out 2>&1 < /dev/null & disown; sleep 5"`
  (the trailing `sleep 5` matters: without it the first launch at 19:41 died silently with an empty log.)
  Check: `wsl.exe -e bash -lc "pgrep -fa 'i9_'; cat ~/t1/i9_queue.out"`. Logs `~/t1/i9_<stage>.log`.
* Data (git-ignored): `assets/t1_terrain/i9/<stage>/`.
* Step 1 (CPU): `python scripts/i9_step1.py --csv archive/T1C_walker_checks/data/c1_raw.csv --out archive/I9_yaw_wobble/step1`
* Step 2 analysis (CPU): `python scripts/i9_step2.py --dir assets/t1_terrain/i9/s2 --out archive/I9_yaw_wobble/step2`
* Clips (CPU): `python scripts/i9_clips.py --dir assets/t1_terrain/i9/s2 --tag i9s2_9101 --arms ... --cells ... --out archive/I9_yaw_wobble/clips`

## Log
| time (12-15) | event |
|---|---|
| 19:36 | Read IDEA_BUCKET I9, leads L3, T1C README / PLAN / c1 data, T1 README, debug-log, scripts and model code. GPU idle. |
| 19:40 | `scripts/i9_probe.py` written (t1c_eval env + scoring, drivers with modifiers, per-step logs); GPU smoke test (8 drivers, 150 steps) exit 0. |
| 19:42 | Step 2 queue launched (died silently, relaunched 19:43 with `sleep 5`; running). Seeds 9101 / 9201 (fresh). |
| 19:45 | Step 1 done (`scripts/i9_step1.py` -> `step1_tables.md`, `step1_cells.csv`, `step1_yaw_split.png`). |
| 19:55-20:05 | Step 2 partial results read (S_star / teacher / p_mlp_ref / int8 / hybrids / dither). Clips for S_star, teacher, p_mlp_ref rendered (`clips/`, `scripts/i9_clips.py`). Step 3 code written: `i9_carry.py` (self-test: alpha = 0 reproduces S_star exactly), `i9_carry_train.py`, `i9_select.py`, `i9_step3.py`; queue stage s3. |
| 20:08 | **PLAN.md locked** (sha256 07a836fd...ffae7, `PLAN.sha256`; `.gitattributes` -text). No Step 3 episode before this. |
| 20:09 | Old s2 queue shell killed (its file was edited while running; the Isaac child keeps running; a watcher appends I9_S2_DONE to `~/t1/i9_queue.out` when it exits). s3 queue held back until a GPU smoke test of the carry training / carry + int8 drivers passes (`assets/t1_terrain/i9/smoke_carry.sh`). |
| 20:15 | Step 2 Isaac run finished (10 drivers, exit 0, 0 falls for every S_star variant). |
| 20:20 | Carry smoke test passed (3 training iterations; carry / carryint+EMA / PI drivers run). |
| 20:20-00:00 (16 Dec) | Pause (API rate limit); GPU idle. |
| 00:02 | PLAN hash re-verified (OK). **s3 queue launched** (`~/t1/i9_queue_s3.out`): carry -> refit -> tuning -> selection -> main -> regression. Step 2 analysis re-run (`step2_results.md/.json`, `step2_spectrum_acf.png`, `step2_interventions.png`); debug-log `docs/debug-log/2026-12-16_i9-yaw-wobble-cause.md`. Diagnostic clips (hybrid, dither, int8) rendering. |
| 00:30 | Carry (c) trained (100 iterations, ~26 min): on-policy MSE to the teacher 0.104 (iteration 0, = S_star) -> 0.08 at a harder curriculum level (3.5 -> 5.1); final alpha 0.21-0.33 on 11 outputs, FL hip abduction 0 (pinned at the clamp). Refit control c0 started. |
| 00:51 | Refit control c0 trained (100 iterations). |
| 01:12 | Tuning run done (seed 9102 / 9202; 10 drivers). The queue's selection step failed: `i9_select.py` needs pandas, which the WSL python lacks. I ran the same script, unchanged, with the Windows nmc python -> `assets/t1_terrain/i9/choice.json`: **(a) = S_ema_025 (beta 0.25), (b) = S_pi_kp06_ki05 (kp 0.6, ki 0.5)**. EMA beta 0.40 / 0.55 / 0.70 were excluded by the rule (5 / 18 / 188 falls vs S_star 0); C1 cells on the tuning seed: S_star 5, EMA 0.25 5, PI 7-9. Queue patched to skip selection when choice.json exists, then relaunched (main + regression). |
| 01:15 | Handed back to the coordinator while the main C1 eval (seed 9103) runs in the queue. **To finish:** wait for `I9_S3_ALL_DONE` in `~/t1/i9_queue_s3.out`; run `python scripts/i9_step3.py --main assets/t1_terrain/i9/main --reg assets/t1_terrain/i9/reg --choice assets/t1_terrain/i9/choice.json --out archive/I9_yaw_wobble/step3`; render clips `python scripts/i9_clips.py --dir assets/t1_terrain/i9/main --tag i9main_9103 --arms S_star,teacher,S_ema,S_pi,S_ema_pi,S_carry --cells flat__fwd06,flat__yawp05 --out archive/I9_yaw_wobble/clips`, view each strip and write verdicts; fill the STEP3_* placeholders in README.md and I9_STEP3_STATUS in docs/IDEA_BUCKET.md. |
| 01:59 | Queue finished (`I9_S3_ALL_DONE`); no Isaac or queue process left; 0 tracebacks in the main / reg logs. |
| 16 Dec (morning) | `i9_step3.py` run -> `step3_results.md/.json`, `step3_bars.png`. Clips rendered (`clips/i9main_9103_*`, 6 arms x 2 cells x side + top) and all 24 strips + 2 trails figures viewed -> `clips/index_step3.md`. README Step 3 section, debug-log `2026-12-16_i9-fixes-fail.md`, IDEA_BUCKET I9 status filled. **I9 done.** No GPU job running. Nothing committed. |
