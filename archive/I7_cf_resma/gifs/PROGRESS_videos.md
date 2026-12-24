# I7 videos — progress notes (resume point)

## Selection rules (written 2026-12-18 BEFORE looking at any per-episode row of the clip conditions)
All arms (Frozen, ReS-RMA-v2, CF-Re-SMA, CL-Heur-G, CL-SNN-G) are replayed on the SAME (cond, net, seed, ep), side by side.
- I7-A (headline OOD): cond=yaw_p60, net=0, seed=198000, ep=0.
- I7-B (reversal): cond=yaw_flip_45, net=0, seed=198000, ep=0.
- I7-L (limitation: state adapter beats plastic): scan cond in (yaw_p60, yaw_m60, yaw_p75, yaw_flip_45, yaw_ramp), then net 0..2,
  seed ascending, ep 0..3; take the FIRST unit where CL-SNN-G reached=1 and CF-Re-SMA reached=0. If A or B already
  satisfies this, it doubles as L.
Replay: whole unit (eps 0..ep) re-run exactly as scripts/i7_cf_resma.py run_unit; clip = chosen ep; must match logged
steps / reached / collision / fell, else clip is discarded.

## Status
- [x] renderer written: scripts/render_missing_videos.py (pick -> gifs/picks.json; clip <exp> <id>)
- [x] picks computed (gifs/picks.json)
- [ ] clips rendered (queue: media/new_clips/logs/queue.sh; per-clip log media/new_clips/logs/<exp>_<id>.log; done list queue_done.txt)
- [ ] contact strips viewed + verdicts
- [ ] README Videos section

## Rule added AFTER viewing I7-B (2026-12-18)
I7-B (yaw_flip_45, first unit) ends at ~8 s for every arm, before the sign flip (t = 12 s), so it shows no reversal.
Added I7-B2 (rule fixed before looking at its rows): first yaw_flip_45 unit in (net 0..2, seed ascending, ep 0..3) order
where ALL five arms' logged episodes last > 350 steps (14 s, i.e. >= 2 s past the flip). This selects on episode
length (not on which arm wins), and the README says so.

## Closed 24 Dec 2026
Clips rendered, all replays match, frames checked by eye, README "Videos" section written. The extra clip I7-B2 (past the 12 s flip) was stopped before it finished and does not exist.
