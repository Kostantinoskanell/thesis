# V3.2 videos — progress notes (resume point)

## Selection rules (written 2026-12-18 BEFORE looking at any per-episode row of the clip conditions)
All 4 arms (Frozen, CL-Heur-G, CL-SNN-G, CL-SNN-DZ) on the SAME (cond, net, seed, ep), side by side.
- V32-A (nominal): cond=none, net=0, seed=199000, ep=0.
- V32-B (large twist): cond=yaw_p75, net=0, seed=199000, ep=0.
- V32-L (limitation: under-gating an extreme twist): scan cond in (yaw_p60, yaw_m60, yaw_p75, yaw_flip_45, yaw_ramp),
  net 0..2, seed ascending, ep 0..3; FIRST unit where CL-SNN-G reached=1 and CL-SNN-DZ reached=0. If B already
  satisfies this, it doubles as L.
Replay exactly as scripts/v32_deadzone_snn.py run_eval_unit; must match steps / reached / collision.

## Status
- [x] renderer written: scripts/render_missing_videos.py (pick -> gifs/picks.json; clip <exp> <id>)
- [x] picks computed (gifs/picks.json)
- [ ] clips rendered (queue: media/new_clips/logs/queue.sh; per-clip log media/new_clips/logs/<exp>_<id>.log; done list queue_done.txt)
- [ ] contact strips viewed + verdicts
- [ ] README Videos section

## Closed 24 Dec 2026
Clips rendered, all replays match, frames checked by eye, README "Videos" section written.
