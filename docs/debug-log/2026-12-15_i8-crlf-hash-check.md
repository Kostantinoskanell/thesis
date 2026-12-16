# 2026-12-15: I8. AV / E4 lock checks fail on the Windows checkout (CRLF), and the first seed range was not fresh

**Symptom 1.** The first I8 timing smoke (`av_runner.run_task` on the laptop) stopped at once with
`E4 choice.json changed`.

**Cause 1.** `av_runner.severities()` compares the sha256 of `archive/E4_world_shifts/choice.json` with the hash recorded
in `choice.sha256`. That hash was taken on PC 2 (Linux, LF line endings). The Windows checkout has `core.autocrlf=true`,
so the file on disk has CRLF bytes:
* on-disk sha256 `061bc4c3…78c4`;
* with CR stripped `43c38c05…3532`, which equals the recorded hash.

`archive/AV_avoidability/choice.json` behaves the same way: LF-normalised `cf2de2a8…246a` = recorded. The content is
unchanged; only the line endings differ. (X3 hit the same thing the other way round, see `.gitattributes`.)

**Fix.** `scripts/i8_runner.py` patches `av_runner.severities` **in its own process only** with a check on LF-normalised
bytes. It then reads the values from the same file. The AV looming-reflex config is checked the same way
(`loom_cfg()`). No shared file was edited, and the AV / E4 scripts still enforce their original check on Linux.

**Symptom 2.** The I8 seed scan (`scripts/i8_seed_scan.py`, adapted from `i3_seed_scan.py`) found the first candidate
evaluation range, unit seeds 84000–84999, in `archive/LC2_closed_loop_dagger/results/collect/r2_s1.jsonl` (all 1000
values). A grep of literal numbers in scripts had missed it, because LC2 builds the range in code.

**Fix 2.** The evaluation range moved to 113000–113039 (env seeds 11,300,000–11,303,929). The scan of
91xxx / 97xxx / 101xxx / 113xxx found no data hit and no literal hit for 113xxx (`seed_scan.json`). The first scan's
output is kept in `logs/seed_scan.log`. The pilot / tuning seeds stay at 84900–84909: they are never evaluated, and LC2
used them in a different (walker) experiment.

**Lesson.**
* Lock checks written on Linux need LF normalisation on Windows. Better still, pin hashed files with `-text` in
  `.gitattributes` when they are created.
* Always run the CSV/JSONL seed-column scan before trusting a seed range. Literal greps miss ranges built in code.
