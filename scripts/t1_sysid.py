"""T1 step 1 -- system identification of the walked Go2 for the MPC teacher.

The navigator's 4 discrete actions are velocity commands tracked by the RL walker.
A model-predictive teacher must predict where the robot will be 1-3 s ahead, so we fit
a unicycle with first-order velocity lags:

    v_{k+1} = v_k + (dt/tau_v) (V[a] - v_k)
    w_{k+1} = w_k + (dt/tau_w) (W[a] - w_k)
    x += v cos(yaw) dt, y += v sin(yaw) dt, yaw += w dt

on random piecewise-constant action sequences (no obstacles in the robot's way: the
arena is emptied by parking obstacles out of reach), then report the open-loop
position error of the fitted model at 1, 2, 3 s horizons on held-out segments.

Outputs archive/T1_teacher_v2/sysid.json, sysid.md, fig_sysid.png, sysid.gif.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from nmc.envs.go2_nav_env import Go2NavEnv, Go2NavConfig  # noqa: E402

OUT = ROOT / "archive" / "T1_teacher_v2"
OUT.mkdir(parents=True, exist_ok=True)


def collect(n_eps=6, ep_s=40.0, seed=0):
    cfg = Go2NavConfig(shift_time_s=1e9, episode_len_s=ep_s, n_static_obstacles=0,
                       n_dynamic_obstacles=0)
    env = Go2NavEnv(cfg)
    rng = np.random.default_rng(seed)
    logs = []
    for ep in range(n_eps):
        env.reset(seed=seed * 100 + ep)
        # start in the arena centre-ish is not controllable; just random segments
        rows, a, hold = [], 0, 0
        done = False
        while not done:
            if hold <= 0:
                a = int(rng.choice(4, p=[0.35, 0.25, 0.25, 0.15]))
                hold = int(rng.integers(5, 40))      # 0.2-1.6 s
            pos, yaw, _, _ = env.privileged_state()
            s = env.bot.base_state()
            rows.append((pos[0], pos[1], yaw, s["vx"], s["yaw_rate"], a))
            _, _, term, trunc, info = env.step(a)
            hold -= 1
            # keep away from the walls: if near a wall, the collision ends the episode
            done = term or trunc
        logs.append(np.array(rows))
        print(f"ep {ep}: {len(rows)} steps, ended {info}", flush=True)
    env.close()
    return logs, 1.0 / cfg.control_hz


def simulate(params, x0, acts, dt):
    V, W, tv, tw = params["V"], params["W"], params["tau_v"], params["tau_w"]
    x, y, yaw, v, w = x0
    out = []
    for a in acts:
        v += dt / tv * (V[a] - v)
        w += dt / tw * (W[a] - w)
        x += v * np.cos(yaw) * dt
        y += v * np.sin(yaw) * dt
        yaw += w * dt
        out.append((x, y, yaw, v, w))
    return np.array(out)


def fit(logs, dt):
    # Estimate tau and steady-state targets per action by least squares on
    # v_{k+1} - v_k = (dt/tau)(V[a] - v_k)  ->  linear in (dt/tau * V[a], dt/tau).
    res = {}
    for name, col in (("v", 3), ("w", 4)):
        best = None
        for tau in np.linspace(0.04, 0.8, 77):
            alpha = dt / tau
            tgt = np.zeros(4)
            sse = 0.0
            for a in range(4):
                d_all, v_all = [], []
                for L in logs:
                    m = L[:-1, 5] == a
                    d_all.append((L[1:, col] - L[:-1, col])[m])
                    v_all.append(L[:-1, col][m])
                d = np.concatenate(d_all)
                v = np.concatenate(v_all)
                # d = alpha (T - v)  ->  T = mean(d/alpha + v)
                T = float(np.mean(d / alpha + v))
                tgt[a] = T
                sse += float(np.sum((d - alpha * (T - v)) ** 2))
            if best is None or sse < best[0]:
                best = (sse, tau, tgt.copy())
        res[name] = best
    return {"V": res["v"][2].tolist(), "W": res["w"][2].tolist(),
            "tau_v": float(res["v"][1]), "tau_w": float(res["w"][1])}


def horizon_errors(params, logs, dt, horizons_s=(1.0, 2.0, 3.0), stride=10):
    errs = {h: [] for h in horizons_s}
    yaw_errs = {h: [] for h in horizons_s}
    p = {k: (np.array(v) if isinstance(v, list) else v) for k, v in params.items()}
    for L in logs:
        for k in range(0, len(L) - int(max(horizons_s) / dt) - 1, stride):
            n = int(max(horizons_s) / dt)
            sim = simulate(p, L[k, :5], L[k:k + n, 5].astype(int), dt)
            for h in horizons_s:
                j = int(h / dt) - 1
                errs[h].append(np.hypot(sim[j, 0] - L[k + j + 1, 0], sim[j, 1] - L[k + j + 1, 1]))
                dy = sim[j, 2] - L[k + j + 1, 2]
                yaw_errs[h].append(abs(np.arctan2(np.sin(dy), np.cos(dy))))
    return ({h: (float(np.median(e)), float(np.percentile(e, 90))) for h, e in errs.items()},
            {h: (float(np.median(e)), float(np.percentile(e, 90))) for h, e in yaw_errs.items()})


def main():
    logs, dt = collect()
    train, test = logs[:4], logs[4:]
    params = fit(train, dt)
    perr, yerr = horizon_errors(params, test, dt)
    out = {"dt": dt, **params,
           "pos_err_m_median_p90": {str(k): v for k, v in perr.items()},
           "yaw_err_rad_median_p90": {str(k): v for k, v in yerr.items()},
           "n_train_steps": int(sum(len(L) for L in train)),
           "n_test_steps": int(sum(len(L) for L in test))}
    (OUT / "sysid.json").write_text(json.dumps(out, indent=2))
    np.savez(OUT / "sysid_logs.npz", *logs)
    print(json.dumps(out, indent=2))

    # figure + gif: one held-out segment, model vs real, growing
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter
    L = test[0]
    n = min(len(L) - 1, int(12 / dt))
    p = {k: (np.array(v) if isinstance(v, list) else v) for k, v in params.items()}
    fig, axs = plt.subplots(1, 3, figsize=(11, 3.6), dpi=85)
    k0s = list(range(0, n - int(3 / dt), int(1.5 / dt)))

    def draw(fi):
        for ax in axs:
            ax.clear()
        axs[0].plot(L[:n, 0], L[:n, 1], "k-", lw=1.5, label="real (MuJoCo Go2)")
        for i, k in enumerate(k0s[:fi + 1]):
            sim = simulate(p, L[k, :5], L[k:k + int(3 / dt), 5].astype(int), dt)
            axs[0].plot(sim[:, 0], sim[:, 1], "-", color="tab:orange", lw=1,
                        label="model, 3 s open-loop" if i == 0 else None)
            axs[0].plot(*L[k, :2], "o", color="tab:orange", ms=3)
        axs[0].set_aspect("equal"); axs[0].set_title("trajectory"); axs[0].legend(fontsize=7)
        t = np.arange(n) * dt
        sim_full = simulate(p, L[0, :5], L[:n, 5].astype(int), dt)
        axs[1].plot(t, L[:n, 3], "k-", lw=1, label="real v")
        axs[1].plot(t, sim_full[:, 3], "-", color="tab:orange", lw=1, label="model v")
        axs[1].set_xlabel("s"); axs[1].set_title("forward speed (m/s)"); axs[1].legend(fontsize=7)
        axs[2].plot(t, L[:n, 4], "k-", lw=1, label="real w")
        axs[2].plot(t, sim_full[:, 4], "-", color="tab:orange", lw=1, label="model w")
        axs[2].set_xlabel("s"); axs[2].set_title("yaw rate (rad/s)"); axs[2].legend(fontsize=7)
        fig.suptitle(f"T1 sysid: tau_v={params['tau_v']:.2f}s tau_w={params['tau_w']:.2f}s | "
                     f"3 s pos err median {perr[3.0][0]:.2f} m (p90 {perr[3.0][1]:.2f})", fontsize=9)
        fig.tight_layout()

    draw(len(k0s) - 1)
    fig.savefig(OUT / "fig_sysid.png")
    anim = FuncAnimation(fig, draw, frames=list(range(len(k0s))) + [len(k0s) - 1] * 3)
    anim.save(OUT / "sysid.gif", writer=PillowWriter(fps=2))


if __name__ == "__main__":
    main()
