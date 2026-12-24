# I3v2 videos — progress notes (resume point)

## Selection rules (written 2026-12-18 BEFORE looking at any per-episode row of the clip conditions)
All 4 arms (Single_S*, Heuristic_Boost, Spiking_QD_Reaff, Oracle_QD) on the SAME (cond, seed), side by side, every clip
runs to the logged end (fall step or 450 steps = 9.0 s).
- I3-A (dead leg, headline + honest failure): cond=dead_RL_000, seed=202000 (first test seed).
- I3-B (weak leg): cond=weak_RL_020, seed=202000.
Replay exactly as scripts/i3v2_eval_qd_mujoco.py run_one; must match fall / steps / prog_m (±0.001) / final_gait / switch_step.

## Status
- [x] renderer written: scripts/render_missing_videos.py (pick -> gifs/picks.json; clip <exp> <id>)
- [x] picks computed (gifs/picks.json)
- [ ] clips rendered (queue: media/new_clips/logs/queue.sh; per-clip log media/new_clips/logs/<exp>_<id>.log; done list queue_done.txt)
- [ ] contact strips viewed + verdicts
- [ ] README Videos section

## Closed 24 Dec 2026
Clips rendered, all replays match, frames checked by eye, README "Videos" section written.
