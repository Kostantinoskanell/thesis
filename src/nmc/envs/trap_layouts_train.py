"""P4 (archive/P4_dr_ceiling): TRAINING trap layouts for the DR-frozen and trap-ceiling nets.

Disjoint from the evaluation / screening layouts by construction:
  * no template instance (template + parameters, any symmetry) of an E1 layout
    (trap_layouts.E1_LAYOUTS) or of the 12 eta-screening layouts (archive/P3_adaptation,
    ids 12 119 122 128 118 80 39 82 123 124 55 102) is used -- not even a rotated / mirrored
    copy, because for an ego-centric LiDAR navigator in the square arena a rotated copy is the
    same task;
  * no TrapLayout.signature() equals the signature of any of the 136 CANDIDATES that belong to
    those excluded families (checked in scripts/p4_train_layouts_check.py).
Contents: (a) the 21 candidate template instances that no E1 / screening layout uses, under all
8 symmetries of the square (doors and alcoves: 2 symmetries, they are easy), and (b) 16 NEW
parameter variants of the trap templates (U, end gap, sliding door, zigzag, V) under 4
symmetries. Duplicate signatures removed. Selected in the env with layout_id = TRAIN_ID0 + i
(nmc.envs.trap_layouts.get_layout, additive branch).
"""
from __future__ import annotations

from nmc.envs.trap_layouts import (CANDIDATES, E1_LAYOUTS, ALL_SYMS, _apply, u_trap, wall_end_gap,
                                   door, slide_door, zigzag, alcove, v_trap)

TRAIN_ID0 = 1000
SCREEN_LAYOUTS = [12, 119, 122, 128, 118, 80, 39, 82, 123, 124, 55, 102]


def _family(L) -> str:
    return L.name.split("|")[0]


EXCLUDED_FAMILIES = sorted({_family(CANDIDATES[i]) for i in E1_LAYOUTS + SCREEN_LAYOUTS})

# all template instances of the candidate pool (same specs as trap_layouts._build_candidates)
_POOL = [u_trap(cx, w, d) for cx, w, d in [(0.0, 2.4, 1.6), (0.0, 3.2, 2.0), (0.5, 3.6, 2.6),
                                           (-0.5, 2.8, 2.4), (0.5, 4.4, 2.0), (0.0, 2.0, 3.0)]] \
    + [u_trap(0.3, 3.0, 2.0, gy=1.0)] \
    + [wall_end_gap(*p) for p in [(0.0, 1.6, -3.0), (0.0, 1.6, -1.5), (0.5, 2.0, -2.5), (0.0, 1.3, 0.0)]] \
    + [door(*p) for p in [(0.0, 1.2, 0.0, 0.0, 0.0), (0.0, 1.0, 0.0, 0.0, 0.0), (0.0, 1.3, 2.0, 0.0, 0.0),
                          (0.0, 1.2, 2.5, -1.0, -1.0), (0.0, 1.5, 3.2, -2.0, -2.0), (0.5, 1.1, -1.5, 1.0, 1.5)]] \
    + [slide_door(*p) for p in [(0.0, 1.6, 0.0, 0.25), (0.0, 1.6, 0.0, 0.4), (0.0, 1.4, 1.5, 0.3),
                                (0.0, 1.8, -2.0, 0.2, 0.0, -1.0), (0.0, 1.6, 0.0, 0.33)]] \
    + [zigzag(*p) for p in [(-1.2, 1.2, 1.6), (-1.5, 1.5, 2.0), (-1.0, 1.0, 1.4), (-1.5, 1.5, 2.4)]] \
    + [alcove(*p) for p in [(2.0, 2.4, 2.0), (1.6, 3.0, 2.4), (2.2, 2.0, 1.6)]] \
    + [v_trap(*p) for p in [(1.0, 2.0, 2.0), (0.5, 2.6, 2.6), (0.8, 2.2, 2.2)]] \
    + [u_trap(0.0, 2.4, 2.2), u_trap(0.0, 2.2, 2.6), wall_end_gap(0.0, 2.0, -1.0)]

# new parameter variants (P4), none equal to any pool instance
_NEW = [u_trap(0.0, 2.6, 2.4), u_trap(0.0, 2.0, 2.4), u_trap(0.2, 2.8, 2.0), u_trap(-0.3, 2.2, 2.0),
        u_trap(0.0, 3.4, 2.6),
        wall_end_gap(0.0, 1.8, -2.0), wall_end_gap(0.3, 1.8, -1.0), wall_end_gap(-0.3, 2.2, -2.0),
        wall_end_gap(0.0, 1.4, -2.5),
        slide_door(0.0, 1.5, 0.5, 0.35), slide_door(0.0, 1.7, -1.0, 0.3), slide_door(0.3, 1.5, 1.0, 0.25),
        zigzag(-1.3, 1.3, 1.8), zigzag(-1.6, 1.6, 2.2),
        v_trap(0.7, 2.4, 2.4), v_trap(1.0, 1.8, 1.8)]
_SYM4 = [(0, False), (1, True), (2, False), (3, True)]


def _build():
    excl_sigs = {CANDIDATES[i].signature() for i in range(len(CANDIDATES))
                 if _family(CANDIDATES[i]) in EXCLUDED_FAMILIES}
    out, sigs = [], set()
    pool = [(sp, ALL_SYMS if not sp["name"].startswith(("door", "alcove")) else _SYM4[:2])
            for sp in _POOL if sp["name"] not in EXCLUDED_FAMILIES]
    pool += [(sp, _SYM4) for sp in _NEW]
    for sp, syms in pool:
        assert sp["name"] not in EXCLUDED_FAMILIES
        for k, m in syms:
            L = _apply(**sp, k=k, mirror=m)
            s = L.signature()
            if s in sigs or s in excl_sigs:
                continue
            sigs.add(s)
            out.append(L)
    return out


TRAIN_LAYOUTS = _build()
