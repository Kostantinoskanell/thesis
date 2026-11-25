"""Figures for docs/explainer/README.md (the plain-language thesis explainer).

Writes three small animated GIFs + PNG stills to docs/explainer/:
  alif_neuron.gif / .png   -- the repo's ALIFCell equations (src/nmc/controllers/snn.py),
                              constant input, membrane vs adaptive threshold vs spikes
  pipeline.gif / .png      -- two-layer control loop + training pipeline, step by step
  mpc_teacher.gif / .png   -- toy MPC teacher: simplified standalone re-implementation of
                              src/nmc/controllers/mpc_teacher.py (same sysid robot model,
                              same 4^4 = 256 piecewise-constant action sequences, same
                              collision / clearance / cost-to-go structure, but Euclidean
                              cost-to-go instead of the Dijkstra field, no MuJoCo)
Run: C:/Users/hapos/miniconda3/envs/nmc/python.exe scripts/explainer_figures.py
"""
from __future__ import annotations

import itertools
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.patches import Circle, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "explainer"
OUT.mkdir(parents=True, exist_ok=True)
DPI = 80


# ---------------------------------------------------------------- a. ALIF neuron
def alif_figure():
    # exact ALIFCell defaults from src/nmc/controllers/snn.py
    beta, rho, beta_adapt, v_th = 0.95, 0.98, 1.5, 1.0
    n, I = 100, 0.30
    mem, a = 0.0, 0.0
    M, TH, S, A = [], [], [], []
    for _ in range(n):
        mem = beta * mem + I
        thr = v_th + beta_adapt * a
        spk = float(mem >= thr)
        TH.append(thr)
        M.append(mem)            # membrane just before reset (what crosses the threshold)
        mem = mem - spk * thr    # subtract reset
        a = rho * a + spk
        S.append(spk)
        A.append(a)
    t = np.arange(n)
    M, TH, S = map(np.array, (M, TH, S))
    isi = np.diff(np.nonzero(S)[0])

    fig, axs = plt.subplots(2, 1, figsize=(7, 3.8), dpi=DPI, sharex=True,
                            gridspec_kw={"height_ratios": [3, 1]})

    def draw(k):
        k = max(1, k)
        for ax in axs:
            ax.clear()
        axs[0].plot(t[:k], M[:k], color="tab:blue", lw=1.4, label="membrane mem[t]")
        axs[0].plot(t[:k], TH[:k], color="tab:red", lw=1.4, ls="--", label="adaptive threshold thr[t]")
        axs[0].axhline(v_th, color="grey", lw=0.8, ls=":")
        axs[0].text(n - 1, v_th - 0.12, "baseline v_th = 1", ha="right", fontsize=7, color="grey")
        axs[0].set_xlim(0, n)
        axs[0].set_ylim(0, max(TH.max(), M.max()) * 1.1)
        axs[0].set_ylabel("value")
        axs[0].legend(fontsize=7, loc="upper left")
        axs[0].set_title("ALIF neuron, constant input 0.30 (repo's ALIFCell: beta=0.95, rho=0.98, beta_a=1.5)",
                         fontsize=8)
        sp = np.nonzero(S[:k])[0]
        axs[1].vlines(sp, 0, 1, color="k", lw=1.5)
        axs[1].set_ylim(0, 1.2)
        axs[1].set_yticks([])
        axs[1].set_ylabel("spikes")
        axs[1].set_xlabel("tick (one decision = 20 ticks)")
        for d in range(20, n, 20):
            axs[1].axvline(d, color="tab:green", lw=0.6, alpha=0.5)
        fig.tight_layout()

    frames = list(range(5, n + 1, 5)) + [n] * 4
    draw(n)
    fig.savefig(OUT / "alif_neuron.png")
    FuncAnimation(fig, draw, frames=frames).save(OUT / "alif_neuron.gif", writer=PillowWriter(fps=5))
    plt.close(fig)
    return isi


# ---------------------------------------------------------------- b. pipeline
BOXES = {
    # name: (x, y, w, h, label)
    "teacher": (0.2, 6.6, 2.6, 1.1, "Privileged teacher\n(A* now -> MPC v2)"),
    "data": (3.4, 6.6, 2.6, 1.1, "Demonstrations\n(obs, action) + DAgger"),
    "train": (6.6, 6.6, 3.0, 1.1, "Train ALIF SNN\n(surrogate gradients)"),
    "lidar": (0.2, 3.9, 2.6, 1.1, "LiDAR 32 rays +\ngoal + own velocity"),
    "snn": (3.4, 3.9, 2.6, 1.1, "Navigation SNN\n73 -> 512 -> 512 -> 64"),
    "cmd": (6.6, 3.9, 3.0, 1.1, "4 commands: fwd /\nleft / right / brake"),
    "loco": (6.6, 1.2, 3.0, 1.1, "Locomotion policy\n-> 12 joint targets"),
    "robot": (3.4, 1.2, 2.6, 1.1, "Go2 in MuJoCo\n(PD motors, physics)"),
    "fault": (0.2, 1.2, 2.6, 1.1, "Mid-episode fault\n(dropout, bias, ...)"),
    "plast": (3.4, 9.0, 2.6, 0.9, "Online adaptation\n(plasticity / thresholds)"),
}
ARROWS = [("teacher", "data"), ("data", "train"), ("train", "snn"), ("lidar", "snn"),
          ("snn", "cmd"), ("cmd", "loco"), ("loco", "robot"), ("robot", "lidar"),
          ("fault", "lidar")]
STEPS = [
    (["teacher"], "1. A teacher that sees the true map plans good actions."),
    (["teacher", "data"], "2. We record what it does in every situation (and DAgger: the\n   student drives, the teacher labels the states the student visits)."),
    (["data", "train"], "3. The spiking network learns to copy the teacher from LiDAR alone."),
    (["lidar", "snn"], "4. Closed loop: LiDAR + goal are encoded as spikes, 20 ticks per decision."),
    (["snn", "cmd"], "5. A population vote picks one of 4 velocity commands, 25 times per second."),
    (["cmd", "loco", "robot"], "6. The walking policy turns the command into joint targets; physics moves the robot."),
    (["robot", "lidar"], "7. The robot moves, the LiDAR sees a new scene: the loop closes."),
    (["fault", "lidar"], "8. Halfway through, a sensor fault corrupts the input."),
    (["plast", "snn"], "9. The question: can the network adapt on its own, online, without the teacher?"),
]


def _centre(b, side):
    x, y, w, h, _ = BOXES[b]
    return {"l": (x, y + h / 2), "r": (x + w, y + h / 2), "t": (x + w / 2, y + h),
            "b": (x + w / 2, y), "c": (x + w / 2, y + h / 2)}[side]


def _arrow_pts(a, b):
    ax_, ay, aw, ah, _ = BOXES[a]
    bx, by, bw, bh, _ = BOXES[b]
    acx, acy = ax_ + aw / 2, ay + ah / 2
    bcx, bcy = bx + bw / 2, by + bh / 2
    if abs(acy - bcy) < 0.1:
        return (_centre(a, "r"), _centre(b, "l")) if acx < bcx else (_centre(a, "l"), _centre(b, "r"))
    if abs(acx - bcx) < 0.1:
        return (_centre(a, "b"), _centre(b, "t")) if acy > bcy else (_centre(a, "t"), _centre(b, "b"))
    return (_centre(a, "b"), _centre(b, "t")) if acy > bcy else (_centre(a, "t"), _centre(b, "b"))


def pipeline_figure():
    fig, ax = plt.subplots(figsize=(7.6, 6.0), dpi=DPI)

    def draw(i):
        ax.clear()
        ax.set_xlim(0, 9.8)
        ax.set_ylim(-0.6, 10.2)
        ax.axis("off")
        hl, caption = STEPS[min(i, len(STEPS) - 1)]
        if i >= len(STEPS):
            hl, caption = list(BOXES), "Top row = training (offline). Middle/bottom = the closed loop. Top box = the thesis question."
        ax.text(0.2, 8.2, "TRAINING (offline)", fontsize=7, color="grey")
        ax.text(0.2, 5.4, "CLOSED LOOP (25 Hz)", fontsize=7, color="grey")
        for name, (x, y, w, h, lab) in BOXES.items():
            on = name in hl
            ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05",
                                        fc="#ffd27f" if on else "#eef2f7",
                                        ec="#c46a00" if on else "#9aa5b1", lw=2 if on else 1))
            ax.text(x + w / 2, y + h / 2, lab, ha="center", va="center", fontsize=7.5,
                    weight="bold" if on else "normal")
        # plasticity -> SNN: routed through the gap between the teacher and data boxes
        on = "plast" in hl and "snn" in hl
        col, lw = ("#c46a00", 2) if on else ("#9aa5b1", 1)
        ax.plot([3.4, 3.1, 3.1], [9.45, 9.45, 5.35], color=col, lw=lw)
        ax.annotate("", xy=(3.75, 5.0), xytext=(3.1, 5.35),
                    arrowprops=dict(arrowstyle="->", lw=lw, color=col))
        for a, b in ARROWS:
            (x0, y0), (x1, y1) = _arrow_pts(a, b)
            on = a in hl and b in hl
            ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                        arrowprops=dict(arrowstyle="->", lw=2 if on else 1,
                                        color="#c46a00" if on else "#9aa5b1"))
        ax.text(4.9, -0.45, caption, ha="center", va="bottom", fontsize=8, wrap=True)
        fig.tight_layout()

    frames = [i for i in range(len(STEPS) + 1) for _ in range(2)] + [len(STEPS)] * 2
    draw(len(STEPS))
    fig.savefig(OUT / "pipeline.png")
    FuncAnimation(fig, draw, frames=frames).save(OUT / "pipeline.gif", writer=PillowWriter(fps=1))
    plt.close(fig)


# ---------------------------------------------------------------- c. MPC teacher toy
V = np.array([0.509, 0.245, 0.242, -0.054])   # sysid steady-state speeds per action
W = np.array([0.0, 1.125, -1.121, 0.019])     # sysid yaw rates per action
TAU_V, TAU_W, DT = 0.19, 0.05, 0.04
SEG = (8, 24, 24, 24)                         # 0.32 s + 3 x 0.96 s
SEQS = np.array(list(itertools.product(range(4), repeat=4)))
ACTS = np.concatenate([np.repeat(SEQS[:, i:i + 1], n, axis=1) for i, n in enumerate(SEG)], axis=1)
N = ACTS.shape[1]
R_ROBOT, R_OBS, LIM = 0.35, 0.4, 2.2          # single-circle robot in the toy


def obstacle_future(p, v, n):
    p, v = p.copy(), v.copy()
    out = np.empty((n, 2))
    for k in range(n):
        for ax_ in (0, 1):
            if abs(p[ax_]) > LIM:
                v[ax_] = -np.sign(p[ax_]) * abs(v[ax_])
        p = p + v * DT
        out[k] = p
    return out, v


def rollouts(state, goal, statics, dyn_fut):
    S = ACTS.shape[0]
    x, y, th, v, w = (np.full(S, s) for s in state)
    traj = np.empty((S, N, 2))
    cost = np.zeros(S)
    alive = np.ones(S, bool)
    for k in range(N):
        v += DT / TAU_V * (V[ACTS[:, k]] - v)
        w += DT / TAU_W * (W[ACTS[:, k]] - w)
        x = x + v * np.cos(th) * DT
        y = y + v * np.sin(th) * DT
        th = th + w * DT
        traj[:, k] = np.stack([x, y], 1)
        obs = np.vstack([statics, dyn_fut[k][None]])
        d = np.sqrt((x[:, None] - obs[None, :, 0]) ** 2 + (y[:, None] - obs[None, :, 1]) ** 2) - R_OBS - R_ROBOT
        clear = np.minimum(d.min(1), 3.0 - np.maximum(np.abs(x), np.abs(y)) - R_ROBOT)
        hit = alive & (clear < 0.0)
        cost[hit] += 100 * (1 + (N - k) / N)
        cost += alive * 4.0 * np.clip(0.45 - clear, 0, None) ** 2 * DT
        ctg = np.hypot(x - goal[0], y - goal[1])
        cost += alive * 0.3 * ctg * DT
        alive &= ~hit
    cost[alive] += np.hypot(x[alive] - goal[0], y[alive] - goal[1])
    return traj, cost


def mpc_figure():
    goal = np.array([2.2, 1.6])
    statics = np.array([[0.4, -0.2]])
    dyn_p, dyn_v = np.array([0.6, 1.9]), np.array([0.0, -0.38])
    state = np.array([-2.2, -1.2, 0.35, 0.0, 0.0])
    frames, path = [], [state[:2].copy()]
    for step in range(26):
        fut, _ = obstacle_future(dyn_p, dyn_v, N)
        traj, cost = rollouts(state, goal, statics, fut)
        first = SEQS[:, 0]
        q = np.array([cost[first == a].min() for a in range(4)])
        a = int(np.argmin(q))
        best = int(np.argmin(np.where(first == a, cost, np.inf)))
        frames.append(dict(state=state.copy(), dyn=dyn_p.copy(), fut=fut, traj=traj, cost=cost,
                           best=best, q=q, a=a, path=np.array(path)))
        # execute the first segment (0.32 s) on the toy model
        for k in range(SEG[0]):
            x, y, th, v, w = state
            v += DT / TAU_V * (V[a] - v)
            w += DT / TAU_W * (W[a] - w)
            state = np.array([x + v * np.cos(th) * DT, y + v * np.sin(th) * DT, th + w * DT, v, w])
            dyn_f, dyn_v = obstacle_future(dyn_p, dyn_v, 1)
            dyn_p = dyn_f[0]
        path.append(state[:2].copy())
        if np.hypot(*(state[:2] - goal)) < 0.4:
            break

    names = ["forward", "left", "right", "brake"]
    fig, (ax, axq) = plt.subplots(1, 2, figsize=(8.2, 4.2), dpi=DPI, gridspec_kw={"width_ratios": [2.2, 1]})
    cmap = plt.get_cmap("viridis_r")

    def draw(i):
        f = frames[i]
        ax.clear(); axq.clear()
        ax.set_xlim(-3, 3); ax.set_ylim(-3, 3); ax.set_aspect("equal")
        ax.add_patch(plt.Rectangle((-3, -3), 6, 6, fill=False, lw=2))
        c = np.clip(f["cost"], None, np.percentile(f["cost"], 70))
        cn = (c - c.min()) / (np.ptp(c) + 1e-9)
        for s in np.argsort(-cn)[::4]:
            ax.plot(f["traj"][s, :, 0], f["traj"][s, :, 1], color=cmap(cn[s]), lw=0.6, alpha=0.5)
        ax.plot(f["traj"][f["best"], :, 0], f["traj"][f["best"], :, 1], color="red", lw=2.2,
                label="chosen plan (3.2 s)")
        for o in statics:
            ax.add_patch(Circle(o, R_OBS, color="dimgray"))
        ax.add_patch(Circle(f["dyn"], R_OBS, color="tab:orange", alpha=0.9))
        ax.plot(f["fut"][::6, 0], f["fut"][::6, 1], ".", color="tab:orange", ms=3,
                label="moving obstacle: exact future (bounces)")
        ax.plot(*f["path"].T, "k-", lw=1.2, alpha=0.7)
        ax.add_patch(Circle(f["state"][:2], R_ROBOT, fc="tab:blue", ec="k"))
        ax.arrow(*f["state"][:2], 0.4 * np.cos(f["state"][2]), 0.4 * np.sin(f["state"][2]),
                 head_width=0.12, color="k")
        ax.plot(*goal, "*", color="gold", ms=16, mec="k")
        ax.legend(fontsize=6.5, loc="lower right")
        ax.set_title(f"t = {i * 0.32:.2f} s  |  256 rollouts, colour = cost (yellow = cheap)", fontsize=8)
        ax.set_xticks([]); ax.set_yticks([])
        cols = ["tab:green" if k == f["a"] else "lightgray" for k in range(4)]
        qd = f["q"] - f["q"].min()
        axq.barh(names, qd, color=cols)
        axq.invert_yaxis()
        axq.set_xlabel("Q(a) - min  (lower = better)", fontsize=7)
        axq.set_title("cost of best plan per first action\n-> soft label = softmax(-Q/T)", fontsize=8)
        axq.tick_params(labelsize=7)
        fig.tight_layout()

    draw(len(frames) - 1)
    fig.savefig(OUT / "mpc_teacher.png")
    fig.set_dpi(70)
    FuncAnimation(fig, draw, frames=list(range(0, len(frames), 2)) + [len(frames) - 1] * 3).save(
        OUT / "mpc_teacher.gif", writer=PillowWriter(fps=2), dpi=70)
    plt.close(fig)
    return len(frames)


if __name__ == "__main__":
    isi = alif_figure()
    print("ALIF inter-spike intervals:", isi.tolist())
    pipeline_figure()
    n = mpc_figure()
    print("MPC toy frames:", n)
    for p in sorted(OUT.glob("*.gif")):
        print(p.name, round(p.stat().st_size / 1024), "KB")
