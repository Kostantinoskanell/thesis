"""I10 per-cycle activity of one control step (figure + GIF): which cycles read weight words, and how many of the
4 lanes per read do useful work (nonzero spike / nonzero activation) in D1 (clock-driven S_star), D2 (event-driven
S_star) and D3 (dense twin).

It is a SCHEDULE MODEL: the loop structure of fpga/hls/i10/*.cpp (II = 1 for every loop, csynth) driven by the
real spikes / activations of one window frame (scripts/i10_vectors.py). Pipeline fill/drain cycles are not modelled,
so the model total is a few % below the measured latency; the README reports model vs measured (netlist simulation).

  python scripts/i10_activity.py [--frame 0]  -> archive/I10_activity_power/figures/activity_step.{png,gif}
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
B = os.environ.get("I10_BUILD", "C:/Users/hapos/i10_build")
A = os.path.join(ROOT, "archive", "I10_activity_power")
# segment kinds: 0 other (I/O, LIF / requant, init), 1 weight read with all lanes useful, 2 weight read, operand 0
KIND_COL = {0: "#BBBBBB", 1: "#2E7D32", 2: "#E57373"}


def seg(lst, kind, n, useful_lanes=0):
    if n > 0:
        lst.append((kind, int(n), int(useful_lanes)))


def sstar_schedule(sp, mode, x_scan, x_prop):
    """sp[t][l]: spike vectors (enc, h0, h1, h2) per tick. mode 'clk' | 'evt'."""
    S = []
    seg(S, 0, 118 + 64)
    # input stage: 4 MACs per word; useful if the input value is nonzero
    for x, nw in ((x_scan, 16), (x_prop, 64)):
        nz = int((x != 0).sum())
        seg(S, 1, nz * nw, 4 * nz * nw)
        seg(S, 2, (len(x) - nz) * nw)
    seg(S, 0, 64 + 256 + 256)
    fan = [(64, 64), (256, 64), (256, 64), (256, 3)]   # presynaptic count, words per row
    for t in range(2):
        seg(S, 0, 64)                                     # encoder LIF
        for l in range(4):
            n_pre, nw = fan[l]
            ns = int(sp[t][l].sum())
            seg(S, 0, nw if l < 3 else 0)                 # accumulator init
            if mode == "clk":
                # rows visited in order; group into spiking / silent runs
                bits = sp[t][l].astype(int)
                for b in bits:
                    seg(S, 1 if b else 2, nw, 4 * nw if b else 0)
            else:
                seg(S, 1, ns * nw, 4 * ns * nw)
            seg(S, 0, 256 if l < 3 else 12)               # next LIF (or readout update)
    seg(S, 0, 12 + 13)
    return S


def dense_schedule(h, x_scan, x_prop):
    S = []
    seg(S, 0, 118 + 64)
    for x, nw in ((x_scan, 16), (x_prop, 64)):
        nz = int((x != 0).sum())
        seg(S, 1, nz * nw, 4 * nz * nw)
        seg(S, 2, (len(x) - nz) * nw)
    seg(S, 0, 64)
    for hin, nw, nreq in ((h[0], 64, 256), (h[1], 64, 256), (h[2], 64, 256), (h[3], 3, 12)):
        seg(S, 0, nw if nw > 3 else 0)
        for v in hin:
            seg(S, 1 if v else 2, nw, 4 * nw if v else 0)
        seg(S, 0, nreq)
    seg(S, 0, 20)
    return S


def merge(S):
    out = []
    for k, n, u in S:
        if out and out[-1][0] == k:
            out[-1] = (k, out[-1][1] + n, out[-1][2] + u)
        else:
            out.append((k, n, u))
    return out


def stats(S):
    tot = sum(n for _, n, _ in S)
    reads = sum(n for k, n, _ in S if k in (1, 2))
    useful = sum(u for _, _, u in S)
    return dict(cycles=tot, word_reads=reads, useful_lane_ops=useful, wasted_lane_ops=4 * reads - useful)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frame", type=int, default=0)
    a = ap.parse_args()
    Z = np.load(f"{B}/data/i10_window_spikes.npz")
    Hd = np.load(f"{B}/data/i10_window_dense_act.npz")
    f = a.frame
    XQ = Z["XQ"][f]
    sp = [[Z[f"t{t}_l{l}"][f] for l in range(4)] for t in range(2)]
    h = [Hd[f"h{k}"][f] for k in range(1, 5)]
    xs, xp = XQ[48:], XQ[:48]
    sched = {"D3 dense twin": merge(dense_schedule(h, xs, xp)),
             "D1 S_star clock-driven": merge(sstar_schedule(sp, "clk", xs, xp)),
             "D2 S_star event-driven": merge(sstar_schedule(sp, "evt", xs, xp))}
    st = {k: stats(v) for k, v in sched.items()}
    meas = {}
    for d, k in (("D3", "D3 dense twin"), ("D1", "D1 S_star clock-driven"), ("D2", "D2 S_star event-driven")):
        p = f"{A}/results/flow_{d}.json"
        if os.path.exists(p):
            lat = json.load(open(p))["sim"].get("latencies")
            if lat:
                meas[k] = lat[f]
    for k in st:
        st[k]["measured_latency_frame"] = meas.get(k)
    json.dump(dict(frame=f, spikes=[[int(s.sum()) for s in tk] for tk in sp], dense_nonzero=[int((x > 0).sum()) for x in h],
                   schedule=st), open(f"{A}/results/activity_frame{f}.json", "w"), indent=1)
    print(json.dumps(st, indent=1))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    tmax = max(s["cycles"] for s in st.values())

    def draw(ax, upto=None):
        ax.clear()
        for i, (name, S) in enumerate(sched.items()):
            t = 0
            for k, n, _ in S:
                if upto is not None and t >= upto:
                    break
                w = n if upto is None else min(n, upto - t)
                ax.barh(i, w / 100.0, left=t / 100.0, color=KIND_COL[k], height=0.6, linewidth=0)
                t += n
            s = st[name]
            ax.text(s["cycles"] / 100.0 + 5, i, f"{s['cycles'] / 100:.0f} us", va="center", fontsize=8)
        ax.set_yticks(range(len(sched)), list(sched), fontsize=8)
        ax.set_xlim(0, tmax / 100.0 * 1.12)
        ax.set_xlabel("time in one control step at 100 MHz (us)")
        ax.invert_yaxis()

    fig, axs = plt.subplots(2, 1, figsize=(10, 5.2), gridspec_kw=dict(height_ratios=[2.2, 1.4]))
    draw(axs[0])
    axs[0].legend(handles=[Patch(color=KIND_COL[1], label="weight read, 4 lanes useful (spike / nonzero input)"),
                           Patch(color=KIND_COL[2], label="weight read, operand zero (wasted)"),
                           Patch(color=KIND_COL[0], label="other (LIF / requant / I/O / init)")],
                  fontsize=7, loc="lower right")
    axs[0].set_title(f"One control step (window frame {f}, flat): spikes enc/h0/h1/h2 per tick = "
                     f"{[int(s.sum()) for s in sp[0]]}, {[int(s.sum()) for s in sp[1]]}", fontsize=9)
    names = list(st)
    x = np.arange(len(names))
    axs[1].bar(x - 0.2, [st[n]["useful_lane_ops"] / 1e3 for n in names], 0.4, color=KIND_COL[1], label="useful lane ops")
    axs[1].bar(x + 0.2, [st[n]["wasted_lane_ops"] / 1e3 for n in names], 0.4, color=KIND_COL[2], label="zero-operand lane ops")
    axs[1].set_xticks(x, names, fontsize=8)
    axs[1].set_ylabel("thousand lane ops / step")
    axs[1].legend(fontsize=7)
    fig.tight_layout()
    os.makedirs(f"{A}/figures", exist_ok=True)
    fig.savefig(f"{A}/figures/activity_step.png", dpi=150)
    plt.close(fig)

    # GIF: a cursor sweeping the step
    from PIL import Image
    frames = []
    n_fr = 40
    fig, ax = plt.subplots(figsize=(9, 2.6))
    for i in range(n_fr + 1):
        upto = int(tmax * i / n_fr)
        draw(ax, upto)
        ax.axvline(upto / 100.0, color="k", lw=0.8)
        lines = []
        for name, S in sched.items():
            t = r = u = 0
            for k, n, uu in S:
                if t >= upto:
                    break
                w = min(n, upto - t)
                if k in (1, 2):
                    r += w
                    u += uu * w / n if n else 0
                t += n
            lines.append(f"{name.split()[0]}: {r:,} words read, {int(u):,} useful lane ops")
        ax.set_title(" | ".join(lines), fontsize=7)
        fig.tight_layout()
        fig.canvas.draw()
        frames.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3]))
    plt.close(fig)
    frames[0].save(f"{A}/figures/activity_step.gif", save_all=True, append_images=frames[1:] + [frames[-1]] * 8,
                   duration=150, loop=0)


if __name__ == "__main__":
    main()
