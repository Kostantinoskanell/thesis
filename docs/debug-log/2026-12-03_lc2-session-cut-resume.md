# 2026-12-03 — L-C2: agent session cut by an API usage limit mid-track; resume audit (no rerun needed)

**Symptom.** The L-C2 agent stopped at ~10:52 EET (API usage limit) while its nohup'd training driver
(`scripts/lc2_train.sh` for seeds 0, 1, 2 in sequence) was running. When work resumed at 14:42, no `lc2_*`
process was alive, and the agent had no memory of the state of the pipeline.

**Cause.** The harness, not the code. Because the driver ran under `nohup`, it kept going after the agent
stopped and finished at 11:58 (`logs/train/progress.log`: `s2 done`).

**Audit before resuming (so nothing is duplicated or overwritten).**
* `progress.log` has a `done` line for all three seeds, and every collection log ends in its summary JSON.
  Every `train_*.log` ends in `saved -> …`.
* `data/lc2_data/r{1,2}_s{0,1,2}.npz` (~131–139 MB each), `data/lc2_ckpt/lc2_s*_r1.pt` and
  `data/lc2_final/lc2_s*.pt` all exist with `_train.json`. The six rollout JSONL files have 1000 rows each,
  with the expected seed ranges (80000+/83000+ + 1000k) and walker checkpoints.
* A coincidence that looked like a copy error: seed 1's R1 and R2 rollouts have identical outcome counts
  (770 reached / 212 collisions / 18 falls). They are distinct runs: different seed ranges (81000–81999 vs
  84000–84999), different walker checkpoints, different tick totals (698352 vs 695990) and different action MSE.
* No evaluation episode had been run before the cut (`results/episodes.jsonl` did not exist). The
  pre-registration hash and all 36 `code_sha256` entries were re-verified before the evaluation was
  launched.

**Fix.** None was needed. The evaluation was launched from the finished checkpoints.

**Lesson.** Long pipelines should keep running under `nohup` with a progress log that records completion
of each stage and outputs that refuse to overwrite. That combination makes an agent interruption cost
nothing. After any interruption, check outputs (row counts, seed ranges, `saved` lines) before relaunching.
