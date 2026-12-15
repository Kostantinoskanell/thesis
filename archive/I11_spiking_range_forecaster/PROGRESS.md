# I11 progress

Last update: 2026-12-16 01:35 EET. **Offline study complete; closed loop not run (gated on H1, which failed).**

## Timeline
- 15 Dec 19:40–20:20: setup, seeds (61xxx → 67xxx), collector, heuristics, pilots, PLAN lock 20:17.
- 20:20–00:00: agent paused (API rate limit); detached val collection + cv tuning finished meanwhile.
- 16 Dec 00:00–01:10: test collection, Kalman / blob tuning, 6 models, frozen.json, test scoring.
- 01:10–01:35: extra analysis, energy, figures, GIFs (strips inspected, verdicts in README §4), docs.

## Result
H1: SNN mover-ray RMSE at 1 s is 10.4 % [9.7, 11.2] below the best heuristic (the disc blob tracker). Bar: 15 %.
Verdict: **"better but below the bar"**. See README.md.

## Done / where
- README.md, PLAN.md (+ sha), frozen.json (+ sha), analysis/, figures/, gifs/, results/, logs/.
- docs/debug-log/2026-12-15_i11-seeds-and-stale-scan.md, docs/debug-log/2026-12-16_i11-result.md.
- docs/IDEA_BUCKET.md I11 status + summary row; ROADMAP.md row I11 (after LC5).
- Nothing committed. data/i11/ (6.7 GB, gitignored) holds episodes, features, predictions and checkpoints.

## Not done
- Closed loop (pre-registered gate not met).
- I8 result not available at write-up time (its eval was still running); README §5 says so.
