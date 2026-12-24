# I11v3 videos — progress notes (resume point)

## Selection rules (written 2026-12-18 BEFORE looking at any per-episode row of the clip conditions)
All 4 arms (Frozen_SNNv2, SNNv2_NoForecast, SNNv2_Blob_Ctrl, SNNv2_I11v2_Spiking) on the SAME (cond, seed, ep), side by side.
- I11-A: cond=crowd (condition with the largest reported Spiking-NoForecast gain), seed=201500, ep=0.
- I11-B: cond=pursuer, seed=201500, ep=0.
- I11-L (limitation: no better than Frozen): scan cond in (none, fast_movers, pursuer, crowd), seed ascending, ep 0..3;
  FIRST episode where Frozen_SNNv2 reached=1 and SNNv2_I11v2_Spiking reached=0.
Replay exactly as scripts/i11v3_hazard_dagger.py eval_unit; must match steps / reached / dyn_coll / stat_coll / fell.

## Status
- [x] renderer written: scripts/render_missing_videos.py (pick -> gifs/picks.json; clip <exp> <id>)
- [x] picks computed (gifs/picks.json)
- [ ] clips rendered (queue: media/new_clips/logs/queue.sh; per-clip log media/new_clips/logs/<exp>_<id>.log; done list queue_done.txt)
- [ ] contact strips viewed + verdicts
- [ ] README Videos section

## Closed 24 Dec 2026
Clips rendered, all replays match, frames checked by eye, README "Videos" section written.
