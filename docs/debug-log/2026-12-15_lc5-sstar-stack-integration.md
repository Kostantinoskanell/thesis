# 2026-12-15: L-C5 integration of S_star into the full stack (three traps; none reached the data)

Context: `archive/LC5_terrain_walker_stack`, `scripts/lc5_core.py`.

## 1. Go2NavEnv silently changes the floor's contact priority
**Symptom (latent; found by reading code, not from a result).** `Go2NavEnv.__init__` sets
`model.geom_priority[floor] = 2` unconditionally. This is the plumbing for its ice/sand terrain shift: it makes the
floor's friction alone set foot–ground contact.

**Why it matters for S_star.** The T1 bridge was validated with the floor at priority 0. The Menagerie foot geom has
priority 1, so foot contact uses the foot's parameters: friction 0.8 / 0.02 / 0.01, condim 6, and the stiff
solimp/solref from the 2026-12-14 fix. Inheriting priority 2 would hand the contact to the floor's parameters instead
(friction 1.0 / 0.005 / 0.0001, condim 3). That is a different contact model from the one that scored 10/10.

**Fix.** `make_sstar_env` puts the priority back to 0 for nominal runs. The ice condition sets priority 2 with μ 0.15,
the L9 mechanism.

**Check.** `lc5_core.parity_check()` runs S_star closed loop on the arena model (obstacles parked, floor-only scan)
and on the unchanged `Go2TerrainSim(build_model(None))`. Max |Δqpos| = **0.0** over 300 steps.

## 2. The bridge's heading controller overwrites the command
`Go2TerrainSim.obs()` sets `cmd[2] = clip(0.5 · heading error, ±1)` on every call; this is the Isaac
`heading_command` mode. Under the navigator, that line would replace the navigator's yaw-rate command with a
heading-hold toward yaw 0. `SStarBot.obs` is the same code without that line: the navigator's (vx, vy, wz) goes into
the command slot directly. The sign is checked in `results/cmdcheck.json` (+wz turns left for both walkers).

## 3. Missing checkpoints (not a code bug)
* `data/l9_final/t2c_sp_s*.pt` (L9/L-C), `data/lc2_final/lc2_s*.pt` (L-C2) and the L-C4 walkers are not on this PC.
* The only L9-recipe walkers here are `assets/lrtma/t2c_sp_s{0,1,2}.pt`. L-RTMA documents them as weaker than the
  archived t2c_sp (full stack 63.9 % vs 75.1 %).
* The L-C5 baseline therefore is not the best L9 stack. This caveat is stated in PLAN §0 and the README.

## 4. Own bug, fixed before any data
My L9 env factory called `p2_shifts.make_env`, which my episode wrapper had just patched to point at that same
factory. The result was a RecursionError in the smoke test. The factory now constructs `Go2NavEnv(cfg)` directly.
This is identical to `p2_shifts.make_env("none", cfg)`, because 'none' has no registered env factory.

## Lessons
* When an environment class is reused with a different robot, look for constructor side-effects on shared geoms
  (priority, friction, materials). Then prove model identity with a closed-loop bit-identity test, not by inspection.
* Monkey-patching a module function and then importing "the original" from the same module inside the patched
  call path gets the patch back. Keep a reference to the original, or call the class directly.
