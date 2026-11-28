"""R4 E1 trap layouts for Go2NavEnv (Go2NavConfig(layout_id=k)).

A layout is a FIXED map: static walls (chains of overlapping mocap discs, so the LiDAR sees a
continuous wall and the privileged MPC teacher sees ordinary static discs), a fixed goal, a
start pose with per-episode jitter, and optional periodic movers (a disc sliding back and forth
along a segment, e.g. a sliding door). Each layout contains a structural trap for a greedy,
reactive navigator: a dead end on the straight path to the goal, a narrow gap, a doorway that a
periodic obstacle blocks, a detour that first leads away from the goal.

Layouts are generated from a few templates in a canonical frame (start on the left, goal on
the right) and then mapped by one of the 8 symmetries of the square arena (rotations by
k*90 deg, optionally mirrored), which keeps everything inside the arena. `CANDIDATES` is the
full screened list; `E1_LAYOUTS` the ids selected by the R4 phase-0' screen (frozen SNN v2
success 10-50%, MPC teacher >= 80%; archive/R4_shifts/README.md).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

WALL_R = 0.2          # wall disc radius (m)
WALL_SPACING = 0.3    # disc centre spacing along a wall (overlapping -> no LiDAR gaps)
EDGE = 4.9            # inner face of the arena boundary walls


@dataclass
class TrapLayout:
    name: str
    walls: list                       # [((x0, y0), (x1, y1)), ...] wall segments
    start: tuple
    start_yaw: float
    goal: tuple
    movers: list = field(default_factory=list)   # [((x0, y0), (x1, y1), speed m/s), ...]
    start_jitter_m: float = 0.3
    yaw_jitter_rad: float = 0.5
    wall_r: float = WALL_R

    def wall_discs(self) -> np.ndarray:
        pts = []
        for (a, b) in self.walls:
            a, b = np.asarray(a, float), np.asarray(b, float)
            n = max(int(np.ceil(np.linalg.norm(b - a) / WALL_SPACING)), 1)
            for u in np.linspace(0, 1, n + 1):
                p = a + u * (b - a)
                if all(np.linalg.norm(p - q) > 0.5 * WALL_SPACING for q in pts):
                    pts.append(p)
        return np.array(pts).reshape(-1, 2)

    def signature(self) -> tuple:
        """Geometry key: two candidates with equal signatures are the same layout (the
        mirror-symmetric templates give duplicates under the y -> -y mirror)."""
        r = lambda v: tuple(np.round(np.asarray(v, float), 2) + 0.0)
        return (tuple(sorted(r(p) for p in self.wall_discs())),
                tuple(sorted(r(np.r_[a, b, v]) for a, b, v in self.movers)),
                r(self.start), r(self.goal), round(self.start_yaw % (2 * np.pi), 2))


def _sym(k: int, mirror: bool):
    """Symmetry of the square: optional mirror y -> -y, then rotation by k*90 deg."""
    c, s = [(1, 0), (0, 1), (-1, 0), (0, -1)][k % 4]

    def pt(p):
        x, y = p
        if mirror:
            y = -y
        return (c * x - s * y, s * x + c * y)

    def yaw(a):
        if mirror:
            a = -a
        return a + k * np.pi / 2
    return pt, yaw


def _apply(name, walls, start, yaw, goal, movers=(), k=0, mirror=False, **kw) -> TrapLayout:
    pt, fy = _sym(k, mirror)
    return TrapLayout(
        name=f"{name}|r{k}{'m' if mirror else ''}",
        walls=[(pt(a), pt(b)) for a, b in walls], start=pt(start), start_yaw=float(fy(yaw)),
        goal=pt(goal), movers=[(pt(a), pt(b), v) for a, b, v in movers], **kw)


# ---------------------------------------------------------------- templates (canonical)
def u_trap(cx, w, d, gy=0.0, **kw):
    """Cul-de-sac on the straight line start -> goal, opening toward the start."""
    xb, xf = cx + d / 2, cx - d / 2
    walls = [((xb, -w / 2), (xb, w / 2)), ((xf, w / 2), (xb, w / 2)), ((xf, -w / 2), (xb, -w / 2))]
    return dict(name=f"U(cx={cx},w={w},d={d},gy={gy})", walls=walls, start=(-3.6, 0.0), yaw=0.0,
                goal=(3.6, gy), **kw)


def wall_end_gap(xw, gap, ys, **kw):
    """Wall across the arena with a single gap at the far (+y) end: start and goal on the
    -y side, so the detour first leads away from the goal."""
    walls = [((xw, -EDGE), (xw, EDGE - gap))]
    return dict(name=f"endgap(x={xw},gap={gap},ys={ys})", walls=walls, start=(-3.6, ys), yaw=0.0,
                goal=(3.6, ys), **kw)


def door(xw, g, yd, ys=0.0, yg=0.0, **kw):
    """Wall across the arena with a doorway of width g centred at y = yd."""
    walls = [((xw, -EDGE), (xw, yd - g / 2 - WALL_R)), ((xw, yd + g / 2 + WALL_R), (xw, EDGE))]
    return dict(name=f"door(x={xw},g={g},yd={yd},ys={ys},yg={yg})", walls=walls,
                start=(-3.6, ys), yaw=0.0, goal=(3.6, yg), **kw)


def slide_door(xw, g, yd, v, ys=0.0, yg=0.0, **kw):
    """Doorway periodically closed by a disc sliding along the wall line (a sliding door)."""
    d = door(xw, g, yd, ys, yg)
    d["movers"] = [((xw, yd), (xw, yd + g / 2 + 0.5), v)]
    d["name"] = f"slidedoor(x={xw},g={g},yd={yd},v={v},ys={ys},yg={yg})"
    d.update(kw)
    return d


def zigzag(x1, x2, gap, **kw):
    """Two walls with gaps at opposite ends (S-bend)."""
    walls = [((x1, -EDGE), (x1, EDGE - gap)), ((x2, -EDGE + gap), (x2, EDGE))]
    return dict(name=f"zigzag(x1={x1},x2={x2},gap={gap})", walls=walls, start=(-3.8, -2.5),
                yaw=0.0, goal=(3.8, 2.5), **kw)


def alcove(bx, bw, bd, **kw):
    """Goal inside a three-sided box whose opening faces away from the start."""
    xf, xb = bx - bd / 2, bx + bd / 2
    walls = [((xf, -bw / 2), (xf, bw / 2)), ((xf, bw / 2), (xb, bw / 2)), ((xf, -bw / 2), (xb, -bw / 2))]
    return dict(name=f"alcove(bx={bx},bw={bw},bd={bd})", walls=walls, start=(-3.6, 0.0), yaw=0.0,
                goal=(bx + 0.2, 0.0), **kw)


def v_trap(xv, half, depth, **kw):
    """Closed V (funnel) pointing at the goal, open toward the start."""
    walls = [((xv - depth, -half), (xv, 0.0)), ((xv - depth, half), (xv, 0.0))]
    return dict(name=f"V(xv={xv},half={half},depth={depth})", walls=walls, start=(-3.6, 0.0),
                yaw=0.0, goal=(3.6, 0.0), **kw)


def _build_candidates():
    specs = []
    for cx, w, d in [(0.0, 2.4, 1.6), (0.0, 3.2, 2.0), (0.5, 3.6, 2.6), (-0.5, 2.8, 2.4),
                     (0.5, 4.4, 2.0), (0.0, 2.0, 3.0)]:
        specs.append(u_trap(cx, w, d))
    specs.append(u_trap(0.3, 3.0, 2.0, gy=1.0))
    for xw, gap, ys in [(0.0, 1.6, -3.0), (0.0, 1.6, -1.5), (0.5, 2.0, -2.5), (0.0, 1.3, 0.0)]:
        specs.append(wall_end_gap(xw, gap, ys))
    for xw, g, yd, ys, yg in [(0.0, 1.2, 0.0, 0.0, 0.0), (0.0, 1.0, 0.0, 0.0, 0.0),
                              (0.0, 1.3, 2.0, 0.0, 0.0), (0.0, 1.2, 2.5, -1.0, -1.0),
                              (0.0, 1.5, 3.2, -2.0, -2.0), (0.5, 1.1, -1.5, 1.0, 1.5)]:
        specs.append(door(xw, g, yd, ys, yg))
    for xw, g, yd, v, ys, yg in [(0.0, 1.6, 0.0, 0.25, 0.0, 0.0), (0.0, 1.6, 0.0, 0.4, 0.0, 0.0),
                                 (0.0, 1.4, 1.5, 0.3, 0.0, 0.0), (0.0, 1.8, -2.0, 0.2, 0.0, -1.0)]:
        specs.append(slide_door(xw, g, yd, v, ys, yg))
    for x1, x2, gap in [(-1.2, 1.2, 1.6), (-1.5, 1.5, 2.0), (-1.0, 1.0, 1.4)]:
        specs.append(zigzag(x1, x2, gap))
    for bx, bw, bd in [(2.0, 2.4, 2.0), (1.6, 3.0, 2.4), (2.2, 2.0, 1.6)]:
        specs.append(alcove(bx, bw, bd))
    for xv, half, depth in [(1.0, 2.0, 2.0), (0.5, 2.6, 2.6)]:
        specs.append(v_trap(xv, half, depth))
    out = []
    for i, sp in enumerate(specs):
        for j, (k, m) in enumerate([(0, False), (1, True), (2, False), (3, True)]):
            if j >= 2:          # 2 orientations per template instance in the candidate pool
                break
            kk = (k + i) % 4    # vary orientation across instances
            out.append(_apply(**sp, k=kk, mirror=m))
    return out


ALL_SYMS = [(k, m) for m in (False, True) for k in range(4)]


def _build_batch2():
    """Second candidate batch (ids 58+), added after the first screen: the remaining
    symmetries of the template instances that had any variant near the 10-50% band, plus new
    parameter variants between the too-easy and too-hard instances (all 8 symmetries would be
    too many; 4 are used)."""
    near = [  # (spec, symmetries already in batch 1)
        (u_trap(0.0, 2.0, 3.0), [(1, False), (2, True)]),
        (u_trap(0.3, 3.0, 2.0, gy=1.0), [(2, False), (3, True)]),
        (wall_end_gap(0.0, 1.6, -1.5), [(0, False), (1, True)]),
        (wall_end_gap(0.5, 2.0, -2.5), [(1, False), (2, True)]),
        (slide_door(0.0, 1.6, 0.0, 0.4), [(2, False), (3, True)]),
        (slide_door(0.0, 1.4, 1.5, 0.3), [(3, False), (0, True)]),
        (zigzag(-1.5, 1.5, 2.0), [(2, False), (3, True)]),
        (v_trap(1.0, 2.0, 2.0), [(3, False), (0, True)]),
        (alcove(2.2, 2.0, 1.6), [(2, False), (3, True)]),
    ]
    new = [u_trap(0.0, 2.4, 2.2), u_trap(0.0, 2.2, 2.6), wall_end_gap(0.0, 2.0, -1.0),
           slide_door(0.0, 1.6, 0.0, 0.33), zigzag(-1.5, 1.5, 2.4), v_trap(0.8, 2.2, 2.2)]
    out = []
    for sp, used in near:
        out += [_apply(**sp, k=k, mirror=m) for (k, m) in ALL_SYMS if (k, m) not in used]
    for sp in new:
        out += [_apply(**sp, k=k, mirror=m) for (k, m) in [(0, False), (1, True), (2, False), (3, True)]]
    return out


CANDIDATES: list[TrapLayout] = _build_candidates() + _build_batch2()


# R4 phase-0' selection (archive/R4_shifts/README.md, section E1): frozen SNN v2 in 10-50% and the
# MPC teacher >= 80%, on screening seeds 60000-60009 and confirmed on fresh seeds 60010-60029
# (4 first picks that regressed above 50% on the fresh seeds were replaced: 123->121, 124->86,
# 125->93, 55->132). Deduplicated; spread over the templates:
# 6 cul-de-sacs (U), 5 end-gap detours, 5 sliding doors (periodic blocking), 2 zigzags, 2 V funnels.
E1_LAYOUTS: list[int] = [115, 64, 67, 114, 116, 11,
                         121, 120, 75, 17, 79,
                         86, 93, 90, 37, 88,
                         130, 99,
                         132, 134]


def get_layout(layout_id: int) -> TrapLayout:
    if layout_id >= 1000:       # P4 training layouts (nmc.envs.trap_layouts_train); additive
        from nmc.envs.trap_layouts_train import TRAIN_LAYOUTS, TRAIN_ID0
        return TRAIN_LAYOUTS[layout_id - TRAIN_ID0]
    return CANDIDATES[layout_id]
