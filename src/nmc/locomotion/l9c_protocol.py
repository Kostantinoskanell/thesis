"""L9c: episode sets for the device-walker experiments (additive; L9 / L9b protocols unchanged).

* selection / screening / heldout / heldout_b: exactly L9's and L9b's sets (re-exported).
* heldout_c: a FRESH held-out set (the L9c verdict set), same structure as L9's held-out set
  (10 canonical commands x 10 seeds + 6 novel commands x 5 seeds + 10 switching episodes = 140),
  on MuJoCo reset seeds never used before: canonical 17000-17009, novel 17100-17104,
  switch 17150-17159. Chosen disjoint from the walker sets (100-199, 9000-9359), from the
  navigator ranges in the repo (1000s, 9500-9639, 11900-16999 used by L-C, 20000, 30000-31xxx)
  and from collection seeds (>= 10_000_000).
* pilot_c: timing / smoke-test set on selection-range seeds 190-192 (never evaluation data).
"""
from __future__ import annotations

from nmc.locomotion.l9_protocol import CANONICAL, NOVEL, SWITCH
from nmc.locomotion.l9b_protocol import SETS as _L9B_SETS
from nmc.locomotion.l9b_protocol import TASK_FAIL_XY  # noqa: F401  (re-export)
from nmc.locomotion.mujoco_walker import Episode


def heldout_c_set():
    eps = [Episode(cmd=c, seed=17000 + s, tag=k) for k, c in CANONICAL.items() for s in range(10)]
    eps += [Episode(cmd=c, seed=17100 + s, tag=k) for k, c in NOVEL.items() for s in range(5)]
    eps += [Episode(cmd=SWITCH[0][1], seed=17150 + s, tag="switch", schedule=SWITCH) for s in range(10)]
    return eps


def pilot_c_set():
    return [Episode(cmd=c, seed=190 + s, tag=k) for k, c in CANONICAL.items() for s in range(3)]


SETS = dict(_L9B_SETS, heldout_c=heldout_c_set, pilot_c=pilot_c_set)
