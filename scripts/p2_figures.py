"""P2 pilot figure: success over the adaptation block (Frozen vs plastic SNN v2) and the
plastic arm's relative weight change per layer, drawn episode by episode -> small GIF.

Run: python scripts/p2_figures.py --stem sensor_0.2_pilot
Reads archive/P2_snn_v2/episodes_<stem>.csv and archive/P2_snn_v2/weightlog/<stem>/;
writes archive/P2_snn_v2/p2_pilot_<stem>.gif (and a static .png of the last frame).
"""
from __future__ import annotations

import argparse
import glob
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "archive" / "P2_snn_v2"
COL = {"Frozen SNNv2": "#4C72B0", "e-prop SNNv2": "#55A868", "R-STDP SNNv2": "#DD8452",
       "ThreshAdapt SNNv2": "#937860", "e-prop shufTD SNNv2": "#8C8C8C",
       "e-prop epreset SNNv2": "#CCB974", "e-prop SNNv2@matched": "#C44E52"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stem", default="sensor_0.2_pilot")
    ap.add_argument("--plastic", default="e-prop SNNv2,e-prop SNNv2@matched",
                    help="comma-separated arms whose weight change is drawn")
    a = ap.parse_args()
    df = pd.read_csv(OUT / f"episodes_{a.stem}.csv")
    df["unit"] = df.net.astype(str) + "_" + df.seed.astype(str)
    n_eps = int(df.ep.max()) + 1
    ctrls = [c for c in COL if c in df.controller.unique()]
    curves = {}
    for c in ctrls:
        m = df[df.controller == c].pivot_table(index="unit", columns="ep", values="reached")
        curves[c] = m.T.rolling(5, min_periods=1).mean().T.mean(0).values * 100
    lab = {"dWrel_L0": "input", "dWrel_L1": "hidden", "dWrel_L2": "readout"}
    wcurve, wsd, wcol, keys = {}, {}, {}, []
    for arm in a.plastic.split(","):
        wl = [pd.read_csv(f) for f in glob.glob(str(OUT / "weightlog" / a.stem /
                                                       f"{arm.replace(' ', '_')}_net*_seed*.csv"))]
        for k in [k for k in (wl[0].columns if wl else []) if k.startswith("dWrel_L")]:
            key = f"{arm}: {lab.get(k, k)}"
            keys.append(key)
            wcurve[key] = np.mean([w[k].values for w in wl], 0) * 100
            wsd[key] = np.std([w[k].values for w in wl], 0) * 100
            wcol[key] = (COL.get(arm, "k"), "-" if k == "dWrel_L0" else "--")
    ymax = max(c.max() for c in curves.values()) * 1.15
    wmax = max(wcurve[k].max() for k in keys) * 3 if keys else 1
    frames = []
    import imageio.v2 as imageio
    for e in list(range(1, n_eps + 1)) + [n_eps] * 8:
        fig, ax = plt.subplots(1, 2, figsize=(8, 3), dpi=80)
        for c in ctrls:
            ax[0].plot(range(e), curves[c][:e], color=COL[c], lw=2, label=c)
        ax[0].set_xlim(0, n_eps - 1); ax[0].set_ylim(0, ymax)
        ax[0].set_xlabel("adaptation episode"); ax[0].set_ylabel("success, 5-ep rolling (%)")
        ax[0].legend(fontsize=7, loc="lower left"); ax[0].set_title("success (PILOT)", fontsize=9)
        for k in keys:
            x = np.arange(e)
            ax[1].plot(x, np.maximum(wcurve[k][:e], 1e-5), lw=2, color=wcol[k][0], ls=wcol[k][1], label=k)
        ax[1].set_xlim(0, n_eps - 1); ax[1].set_yscale("log"); ax[1].set_ylim(1e-4, wmax)
        ax[1].set_xlabel("adaptation episode"); ax[1].set_ylabel("||W − W0|| / ||W0|| (%)")
        ax[1].set_title("weight change after each episode (mean over 30 units)", fontsize=9)
        ax[1].legend(fontsize=7, loc="upper left")
        fig.suptitle(f"P2 pilot, SNN v2, {a.stem}", fontsize=9)
        fig.tight_layout()
        fig.canvas.draw()
        frames.append(np.asarray(fig.canvas.buffer_rgba())[..., :3])
        if e == n_eps:
            fig.savefig(OUT / f"p2_pilot_{a.stem}.png", dpi=110)
        plt.close(fig)
    gif = OUT / f"p2_pilot_{a.stem}.gif"
    imageio.mimsave(gif, frames[::1], duration=0.15, loop=0)
    print(gif, gif.stat().st_size // 1024, "KB")


if __name__ == "__main__":
    main()
