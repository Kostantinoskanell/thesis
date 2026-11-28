"""L9 walk-test protocol (frozen before any held-out evaluation; hashed in the pre-registration).

Episodes: 20 s (1000 control steps at 50 Hz), Playground reset distribution drawn from the
episode seed, command held (or scheduled, `switch` episodes), flat floor (mu 0.6), no pushes,
noise-free observations. Fall = trunk tilt > 60 deg (up_z < 0.5) or trunk height < 0.15 m;
the episode stops at the fall.

Seeds are disjoint by construction:
  selection / screening : 100-199        (used to choose anything: arms, checkpoints, severities)
  held-out evaluation   : 9000-9199      (reported results only; never used for a choice)
  collection (DAgger)   : >= 10_000_000
"""
from __future__ import annotations

from nmc.locomotion.mujoco_walker import Episode

CANONICAL = {
    "fwd0.3": (0.3, 0.0, 0.0),
    "fwd0.6": (0.6, 0.0, 0.0),
    "fwd1.0": (1.0, 0.0, 0.0),
    "back0.5": (-0.5, 0.0, 0.0),
    "yawL0.8": (0.0, 0.0, 0.8),
    "yawR0.8": (0.0, 0.0, -0.8),
    "latL0.4": (0.0, 0.4, 0.0),
    "latR0.4": (0.0, -0.4, 0.0),
    "arc0.6": (0.6, 0.0, 0.5),
    "stop": (0.0, 0.0, 0.0),
}
# held-out only: commands never used for any choice
NOVEL = {
    "fwd0.8": (0.8, 0.0, 0.0),
    "back0.3": (-0.3, 0.0, 0.0),
    "diag0.4/0.3": (0.4, 0.3, 0.0),
    "arcR0.3": (0.3, 0.0, -0.6),
    "backarc": (-0.3, 0.0, 0.4),
    "latyaw": (0.0, -0.3, 0.5),
}
# command switching every 4 s (held-out only)
SWITCH = [(0, (0.6, 0.0, 0.0)), (200, (0.0, 0.0, 0.0)), (400, (-0.4, 0.0, 0.0)),
          (600, (0.0, 0.0, 0.8)), (800, (0.3, 0.3, 0.0))]

# commands whose CoT is meaningful (|v_xy| >= 0.3 m/s)
TRANSLATIONAL = [k for k, c in {**CANONICAL, **NOVEL}.items() if (c[0] ** 2 + c[1] ** 2) ** 0.5 >= 0.29]


def selection_set(n_seeds: int = 5):
    return [Episode(cmd=c, seed=100 + s, tag=k) for k, c in CANONICAL.items() for s in range(n_seeds)]


def heldout_set():
    eps = [Episode(cmd=c, seed=9000 + s, tag=k) for k, c in CANONICAL.items() for s in range(10)]
    eps += [Episode(cmd=c, seed=9100 + s, tag=k) for k, c in NOVEL.items() for s in range(5)]
    eps += [Episode(cmd=SWITCH[0][1], seed=9150 + s, tag="switch", schedule=SWITCH) for s in range(10)]
    return eps


def screening_set(n_seeds: int = 3):
    """Small set for screening shifts / severities (seeds 150-159, selection range)."""
    return [Episode(cmd=c, seed=150 + s, tag=k) for k, c in CANONICAL.items() for s in range(n_seeds)]


SETS = {"selection": selection_set, "heldout": heldout_set, "screening": screening_set}
