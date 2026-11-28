"""L9b: episode sets for the walker follow-ups (additive; L9's l9_protocol is unchanged).

* selection / screening / heldout: exactly L9's sets (re-exported).
* heldout_b: a FRESH replication held-out set with the same structure as L9's held-out set
  (10 canonical commands x 10 seeds + 6 novel commands x 5 seeds + 10 switching episodes = 140)
  on reset seeds never used by L9 or anything else: canonical 9200-9209, novel 9300-9304,
  switch 9350-9359. Used as the pre-registered secondary (replication) set, because L9's held-out
  set was already seen by L9's exploratory PPO and device runs that motivated these follow-ups.
* TASK_FAIL_XY: "task failure" = fell OR planar error > 0.35 m/s (just above the largest
  per-episode planar error of the float t2c_sp walker on L9's SELECTION set, 0.323 m/s); catches
  the "stands still and never falls" failure that L9 found under coarse device programming.
"""
from __future__ import annotations

from nmc.locomotion.l9_protocol import CANONICAL, NOVEL, SWITCH, heldout_set, screening_set, selection_set
from nmc.locomotion.mujoco_walker import Episode

TASK_FAIL_XY = 0.35


def heldout_b_set():
    eps = [Episode(cmd=c, seed=9200 + s, tag=k) for k, c in CANONICAL.items() for s in range(10)]
    eps += [Episode(cmd=c, seed=9300 + s, tag=k) for k, c in NOVEL.items() for s in range(5)]
    eps += [Episode(cmd=SWITCH[0][1], seed=9350 + s, tag="switch", schedule=SWITCH) for s in range(10)]
    return eps


SETS = {"selection": selection_set, "heldout": heldout_set, "screening": screening_set, "heldout_b": heldout_b_set}
