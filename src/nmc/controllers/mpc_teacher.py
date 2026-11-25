"""Teacher v2 (T1): privileged sampling-MPC teacher with exact obstacle prediction.

Why: the A* teacher (PrivilegedExpert) reaches the goal in only 62% of base episodes
(22% collisions with MOVING obstacles, 10% static collisions from turn lag, 7%
timeouts; archive/D3_go2_nav_env). Its weaknesses are structural:
  * it plans a geometric path and ignores the robot's own dynamics (turn lag),
  * moving obstacles are a crude constant-velocity sweep at 0/0.3/0.6 s,
  * its only response to a crossing obstacle is "brake", which is unsafe when the
    obstacle is heading AT the robot.
Students imitate this teacher, so its 62% is the ceiling of everything downstream.

This teacher instead does model-predictive control over the 4 discrete actions:
  * Robot model: unicycle with first-order velocity lags, identified from MuJoCo
    (scripts/t1_sysid.py -> archive/T1_teacher_v2/sysid.json; 3 s open-loop position
    error median 0.12 m).
  * Obstacles: exact future of every moving obstacle INCLUDING wall bounces (the env's
    own constant-velocity + reflection rule), so prediction is exact up to the horizon.
  * Search: all 4^4 = 256 piecewise-constant action sequences (first segment 0.32 s,
    then three 0.96 s segments, horizon 3.2 s), rolled out in parallel (numpy).
  * Cost: collision (two-circle robot footprint vs discs and walls; earlier = worse)
    + soft clearance + cost-to-go from a Dijkstra field around the STATIC obstacles
    (global guidance, no local minima) + small brake penalty, with a goal-reached bonus.
  * Output: the best first action, plus Q(a) = best cost of any sequence starting with
    a, which gives SOFT LABELS softmax(-Q/T) for distillation (more information per
    sample than one hard label; Rusu et al. 2016 policy distillation).

Same act(obs, env) interface as PrivilegedExpert, so every collector/evaluator works.
"""
from __future__ import annotations

import heapq
import itertools
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[3]
_SYSID = _ROOT / "archive" / "T1_teacher_v2" / "sysid.json"

_NBRS = [(-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
         (-1, -1, 1.4142), (-1, 1, 1.4142), (1, -1, 1.4142), (1, 1, 1.4142)]


def _load_sysid():
    if _SYSID.exists():
        d = json.loads(_SYSID.read_text())
        return d["V"], d["W"], d["tau_v"], d["tau_w"]
    # fallback: values identified on 2026-11-25
    return [0.509, 0.245, 0.242, -0.054], [0.0, 1.125, -1.121, 0.019], 0.19, 0.05


@dataclass
class MPCConfig:
    arena_size_m: float = 10.0
    arena_margin_m: float = 0.8          # env.ARENA_MARGIN (bounce boundary)
    dt: float = 0.04                     # env decision period (25 Hz)
    seg_steps: tuple = (8, 24, 24, 24)   # 0.32 s + 3 x 0.96 s = 3.2 s horizon
    # robot footprint: two circles along the body axis (Go2 ~0.70 x 0.31 m + leg splay/sway)
    circle_offsets_m: tuple = (0.17, -0.17)
    circle_radius_m: float = 0.27
    hard_margin_m: float = 0.04          # clearance below this = collision in the model
    soft_margin_m: float = 0.45          # clearance below this costs quadratically
    w_collision: float = 100.0
    w_clear: float = 4.0
    w_ctg: float = 1.0                   # cost-to-go (metres of path length)
    # running cost-to-go: makes progress NOW better than the same progress later. Without
    # it the receding horizon procrastinates ("brake now, move later" is always ~as good,
    # so it braked forever; seed 1002, 2026-11-25 debug).
    w_run_ctg: float = 0.3
    w_brake: float = 0.01                # per brake step
    goal_radius_m: float = 0.5           # slightly inside the env's 0.6 m
    # static cost-to-go field
    grid_res_m: float = 0.1
    static_inflate_m: float = 0.62       # obstacle radius is added on top
    wall_inflate_m: float = 0.35
    hysteresis: float = 0.01             # bonus for keeping the previous first action
    soft_temp: float = 0.5               # temperature for soft labels
    n_random: int = 64                   # random switch-time sequences per call


class MPCTeacher:
    def __init__(self, cfg: MPCConfig | None = None):
        self.cfg = cfg or MPCConfig()
        V, W, tv, tw = _load_sysid()
        self.V, self.W = np.array(V), np.array(W)
        self.av, self.aw = self.cfg.dt / tv, self.cfg.dt / tw
        segs = list(itertools.product(range(4), repeat=len(self.cfg.seg_steps)))
        self.seqs = np.array(segs)                                   # (S, nseg)
        self.acts = np.concatenate([np.repeat(self.seqs[:, i:i + 1], n, axis=1)
                                    for i, n in enumerate(self.cfg.seg_steps)], axis=1)  # (S, N)
        self.N = self.acts.shape[1]
        self._field_key = None
        self._field = None
        self.prev_action = 0
        self.last_q = np.zeros(4)
        self.prev_plan = None                 # warm start: last chosen sequence (N,)
        self.rng = np.random.default_rng(0)

    def reset(self, seed: int = 0):
        self.prev_action = 0
        self.prev_plan = None
        self._field_key = None
        self.rng = np.random.default_rng(seed)

    def _candidates(self):
        """Fixed 4^4 lattice + random piecewise-constant sequences with random switch
        times + the previous best plan shifted by one step (MPPI-style warm start).

        Why the extra two sets (2026-11-25 debug, seeds 1002/1008): with only the fixed
        lattice the planner could not express e.g. 'turn right for 0.96 s, then go'
        starting NOW, but could express it after a 0.32 s brake (B-R-F-F). That delayed
        plan scored best at every replanning step, so the robot braked forever. Carrying
        the shifted previous plan keeps the chosen timing, so plans get executed."""
        cfg = self.cfg
        n_rand = cfg.n_random
        R = np.empty((n_rand, self.N), dtype=int)
        for i in range(n_rand):
            k = self.rng.integers(1, 4)                       # 1-3 switches
            cuts = np.sort(self.rng.choice(np.arange(2, self.N - 2), size=k, replace=False))
            vals = self.rng.integers(0, 4, size=k + 1)
            R[i] = np.repeat(vals, np.diff(np.concatenate([[0], cuts, [self.N]])))
        parts = [self.acts, R]
        if self.prev_plan is not None:
            parts.append(np.concatenate([self.prev_plan[1:], self.prev_plan[-1:]])[None, :])
        return np.concatenate(parts, axis=0)

    # ---------------------------------------------------------- static field
    def _cost_to_go(self, goal, static):
        cfg = self.cfg
        key = (round(goal[0], 2), round(goal[1], 2),
               tuple(sorted((round(o[0], 2), round(o[1], 2)) for o in static)))
        if key == self._field_key:
            return self._field
        G = int(round(cfg.arena_size_m / cfg.grid_res_m))
        s = cfg.arena_size_m / 2
        c = (np.arange(G) + 0.5) * cfg.grid_res_m - s
        X, Y = np.meshgrid(c, c, indexing="xy")          # X[r, c] = x of column c
        occ = (np.abs(X) > s - cfg.wall_inflate_m) | (np.abs(Y) > s - cfg.wall_inflate_m)
        for (ox, oy, orad) in static:
            occ |= (X - ox) ** 2 + (Y - oy) ** 2 < (orad + cfg.static_inflate_m) ** 2
        gr = int(np.clip((goal[1] + s) / cfg.grid_res_m, 0, G - 1))
        gc = int(np.clip((goal[0] + s) / cfg.grid_res_m, 0, G - 1))
        dist = np.full((G, G), np.inf)
        dist[gr, gc] = 0.0
        heap = [(0.0, gr, gc)]
        while heap:
            d, r, cc = heapq.heappop(heap)
            if d > dist[r, cc]:
                continue
            for dr, dc, w in _NBRS:
                nr, nc = r + dr, cc + dc
                if 0 <= nr < G and 0 <= nc < G and not occ[nr, nc]:
                    nd = d + w * cfg.grid_res_m
                    if nd < dist[nr, nc]:
                        dist[nr, nc] = nd
                        heapq.heappush(heap, (nd, nr, nc))
        # cells inside inflated obstacles: Euclidean fallback + penalty, so the gradient
        # still points out of them (the robot may legitimately pass closer than the inflation)
        finite = np.isfinite(dist)
        if finite.any():
            from scipy import ndimage
            idx = ndimage.distance_transform_edt(~finite, return_distances=False, return_indices=True)
            near = dist[idx[0], idx[1]]
            gap = np.hypot((np.arange(G)[:, None] - idx[0]), (np.arange(G)[None, :] - idx[1])) * cfg.grid_res_m
            dist = np.where(finite, dist, near + 2.0 * gap)
        self._field_key, self._field = key, dist
        return dist

    def _lookup(self, field_, x, y):
        cfg = self.cfg
        G = field_.shape[0]
        s = cfg.arena_size_m / 2
        c = np.clip(((x + s) / cfg.grid_res_m).astype(int), 0, G - 1)
        r = np.clip(((y + s) / cfg.grid_res_m).astype(int), 0, G - 1)
        return field_[r, c]

    # ---------------------------------------------------------- obstacles
    def _obstacle_futures(self, obst):
        """(N, M, 2) obstacle centres at each future step, reproducing env._advance_dynamic
        (velocity reflected when |p| exceeds the bounce boundary, then integrated)."""
        cfg = self.cfg
        lim = cfg.arena_size_m / 2 - cfg.arena_margin_m
        P = np.array([[o[0], o[1]] for o in obst], dtype=float)
        Vv = np.array([[o[3], o[4]] for o in obst], dtype=float)
        out = np.empty((self.N, len(obst), 2))
        # env integrates with 2 walker ticks (CTRL_DT = dt/2) per step
        sub = 2
        h = cfg.dt / sub
        for k in range(self.N):
            for _ in range(sub):
                for ax in (0, 1):
                    over = np.abs(P[:, ax]) > lim
                    Vv[over, ax] = -np.sign(P[over, ax]) * np.abs(Vv[over, ax])
                P = P + Vv * h
            out[k] = P
        return out

    # ---------------------------------------------------------- planning
    def plan(self, env):
        cfg = self.cfg
        pos, yaw, goal, obst = env.privileged_state()
        s0 = env.bot.base_state()
        static = [(o[0], o[1], o[2]) for o in obst if o[3] * o[3] + o[4] * o[4] < 1e-9]
        field_ = self._cost_to_go(goal, static)
        rad = np.array([o[2] for o in obst])
        fut = self._obstacle_futures(obst)                     # (N, M, 2)

        acts = self._candidates()
        cost = self._costs_vec(acts, pos, yaw, s0, goal, field_, rad, fut, len(obst))
        first = acts[:, 0]
        q = np.array([cost[first == a].min() if np.any(first == a) else np.inf for a in range(4)])
        adj = cost.copy()
        if self.prev_action != 3:          # never make braking sticky
            adj[first == self.prev_action] -= cfg.hysteresis
        best = int(np.argmin(adj))
        a = int(first[best])
        self.prev_plan = acts[best].copy()
        self.prev_action = a
        self.last_q = q
        return a, q

    def _costs_loop(self, acts, pos, yaw, s0, goal, field_, rad, fut, n_obst):
        """Reference (per-step loop) implementation; _costs_vec must match it."""
        cfg = self.cfg
        obst = range(n_obst)
        Vt, Wt = self.V[acts], self.W[acts]
        S = acts.shape[0]
        x = np.full(S, pos[0]); y = np.full(S, pos[1]); th = np.full(S, yaw)
        v = np.full(S, s0["vx"]); w = np.full(S, s0["yaw_rate"])
        lim = cfg.arena_size_m / 2
        cost = np.zeros(S)
        alive = np.ones(S, dtype=bool)        # not yet collided / reached
        reached = np.zeros(S, dtype=bool)
        offs = np.array(cfg.circle_offsets_m)
        for k in range(self.N):
            v += self.av * (Vt[:, k] - v)
            w += self.aw * (Wt[:, k] - w)
            x = x + v * np.cos(th) * cfg.dt
            y = y + v * np.sin(th) * cfg.dt
            th = th + w * cfg.dt
            # footprint circles (S, C)
            cx = x[:, None] + offs[None, :] * np.cos(th)[:, None]
            cy = y[:, None] + offs[None, :] * np.sin(th)[:, None]
            clear = lim - np.maximum(np.abs(cx), np.abs(cy)) - cfg.circle_radius_m   # walls
            if len(obst):
                dx = cx[:, :, None] - fut[k, None, None, :, 0]
                dy = cy[:, :, None] - fut[k, None, None, :, 1]
                d = np.sqrt(dx * dx + dy * dy) - rad[None, None, :] - cfg.circle_radius_m
                clear = np.minimum(clear, d.min(axis=2))
            clear = clear.min(axis=1)                                # (S,)
            hit = alive & (clear < cfg.hard_margin_m)
            # earlier collisions are worse; any collision dominates everything else
            cost[hit] += cfg.w_collision * (1.0 + (self.N - k) / self.N)
            soft = np.clip(cfg.soft_margin_m - clear, 0, None)
            cost += alive * cfg.w_clear * soft ** 2 * cfg.dt
            ctg = self._lookup(field_, x, y)
            cost += alive * cfg.w_run_ctg * ctg * cfg.dt
            cost += alive * cfg.w_brake * (acts[:, k] == 3)
            got = alive & (np.hypot(x - goal[0], y - goal[1]) < cfg.goal_radius_m)
            # reaching the goal at step k: terminal cost = time used (small), stop accruing
            cost[got] += -1.0 + 0.1 * k * cfg.dt
            reached |= got
            alive &= ~(hit | got)
        cost[alive] += cfg.w_ctg * self._lookup(field_, x[alive], y[alive])
        return cost

    def _costs_vec(self, acts, pos, yaw, s0, goal, field_, rad, fut, n_obst):
        """Same costs as _costs_loop, vectorised over time (3-5x faster): integrate the
        unicycle in a cheap loop, then evaluate clearance / goal / cost-to-go for all
        (sequence, step) pairs at once and mask everything after each sequence's first
        event (collision or goal), exactly as the loop's `alive` flag does."""
        cfg = self.cfg
        S, N = acts.shape
        Vt, Wt = self.V[acts], self.W[acts]
        X = np.empty((S, N)); Y = np.empty((S, N)); TH = np.empty((S, N))
        x = np.full(S, pos[0]); y = np.full(S, pos[1]); th = np.full(S, yaw)
        v = np.full(S, s0["vx"]); w = np.full(S, s0["yaw_rate"])
        for k in range(N):
            v += self.av * (Vt[:, k] - v)
            w += self.aw * (Wt[:, k] - w)
            x = x + v * np.cos(th) * cfg.dt
            y = y + v * np.sin(th) * cfg.dt
            th = th + w * cfg.dt
            X[:, k] = x; Y[:, k] = y; TH[:, k] = th
        offs = np.array(cfg.circle_offsets_m)
        c, s_ = np.cos(TH)[..., None], np.sin(TH)[..., None]
        CX = X[..., None] + offs * c                                  # (S, N, C)
        CY = Y[..., None] + offs * s_
        lim = cfg.arena_size_m / 2
        clear = lim - np.maximum(np.abs(CX), np.abs(CY)) - cfg.circle_radius_m
        if n_obst:
            # Prune obstacles the robot cannot reach within the horizon (max travel
            # <= 0.6 m/s * horizon + footprint + soft margin); they cannot change any cost.
            reach = 0.6 * N * cfg.dt + max(abs(o) for o in cfg.circle_offsets_m)                 + cfg.circle_radius_m + cfg.soft_margin_m + 0.05
            dmin = np.hypot(fut[:, :, 0] - pos[0], fut[:, :, 1] - pos[1]).min(axis=0) - rad
            keep = dmin < reach
            if keep.any():
                fk = fut[:, keep].astype(np.float32)
                rk = rad[keep]
                if np.allclose(rk, rk[0]):
                    # equal radii: min over obstacles of the squared centre distance, one sqrt
                    dx = CX.astype(np.float32)[..., None] - fk[None, :, None, :, 0]
                    dy = CY.astype(np.float32)[..., None] - fk[None, :, None, :, 1]
                    d2 = (dx * dx + dy * dy).min(axis=3)
                    d = np.sqrt(d2, dtype=np.float64) - rk[0] - cfg.circle_radius_m
                else:
                    dx = CX[..., None] - fk[None, :, None, :, 0]
                    dy = CY[..., None] - fk[None, :, None, :, 1]
                    d = (np.sqrt(dx * dx + dy * dy) - rk - cfg.circle_radius_m).min(axis=3)
                clear = np.minimum(clear, d)
        clear = clear.min(axis=2)                                     # (S, N)
        hit = clear < cfg.hard_margin_m
        got = np.hypot(X - goal[0], Y - goal[1]) < cfg.goal_radius_m
        ev = hit | got
        any_ev = ev.any(axis=1)
        k_ev = np.where(any_ev, ev.argmax(axis=1), N)                 # first event step
        kk = np.arange(N)[None, :]
        alive = kk <= k_ev[:, None]                                   # accrue up to & incl. event
        ctg = self._lookup(field_, X, Y)
        soft = np.clip(cfg.soft_margin_m - clear, 0, None)
        run = cfg.w_clear * soft ** 2 * cfg.dt + cfg.w_run_ctg * ctg * cfg.dt             + cfg.w_brake * (acts == 3)
        cost = (run * alive).sum(axis=1)
        idx = np.minimum(k_ev, N - 1)
        rows = np.arange(S)
        hit_at = any_ev & hit[rows, idx]
        got_at = any_ev & got[rows, idx]
        cost += hit_at * cfg.w_collision * (1.0 + (N - k_ev) / N)
        cost += got_at * (-1.0 + 0.1 * k_ev * cfg.dt)
        cost += (~any_ev) * cfg.w_ctg * ctg[:, -1]
        return cost

    def act(self, obs, env) -> int:
        a, _ = self.plan(env)
        return a

    def soft_label(self, q=None):
        q = self.last_q if q is None else q
        z = -(q - q.min()) / self.cfg.soft_temp
        p = np.exp(z)
        return p / p.sum()
