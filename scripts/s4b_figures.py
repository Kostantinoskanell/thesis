"""S4b replay GIF: one held-out unit / episode driven by Frozen, ThreshAdapt and the gated arm.

  python scripts/s4b_figures.py pick  [shift]               -> applies the pre-registered GIF selection rule
  python scripts/s4b_figures.py replay <shift> <net> <seed> <ep>
Re-drives episodes 0..ep (state carried, as the runner; scripts/s4_figures.record), checks each
episode's (reached, steps) against archive/S4b_gate_heldout/runs/<shift>/ rows, writes
archive/S4b_gate_heldout/gif_<shift>_net<net>_seed<seed>_ep<ep+1>.gif (< 400 KB).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from s4_figures import record, F, TA, G  # noqa: E402
import pandas as pd  # noqa: E402

OUT = ROOT / "archive" / "S4b_gate_heldout"
SEV = {"actuator_asym": "left legs x0.6", "torque_loss": "all servos x0.57", "payload": "+9 kg",
       "terrain": "friction 0.2", "lidar_stale": "LiDAR 1.2 s old"}


def rows_of(shift):
    return pd.read_csv(OUT / "runs" / shift / f"episodes_{shift}.csv")


def pick(shift="actuator_asym"):
    d = rows_of(shift)
    for seed in sorted(d.seed.unique()):
        for net in (0, 1, 2):
            u = d[(d.seed == seed) & (d.net == net)]
            s = u.groupby("controller").reached.mean()
            if len(s) == 3 and s[TA] != s[G]:
                P = u.pivot_table(index="ep", columns="controller", values="reached")
                diff = P[(P[F] != P[TA]) | (P[F] != P[G]) | (P[TA] != P[G])]
                ep = int(diff.index[0])
                print(f"rule -> {shift} net {net} seed {seed} episode {ep + 1} (0-based {ep}); unit success "
                      f"F {s[F]:.2f} TA {s[TA]:.2f} gated {s[G]:.2f}")
                return net, int(seed), ep
    print("no unit with TA != gated -> seed 9200 net 0 episode 1")
    return 0, 9200, 0


def replay(shift, net, seed, ep):
    from r4_shift_gifs import save_gif
    pr = json.loads((OUT / "preregistration.json").read_text())
    params = pr["arms"]
    rows = rows_of(shift)
    panels, ok = [], True
    for arm in (F, TA, G):
        (fr, sc, kind), outc = record(arm, params[arm], net, seed, shift, ep)
        ref = rows[(rows.controller == arm) & (rows.net == net) & (rows.seed == seed)].sort_values("ep")
        exp = [(int(a), int(b)) for a, b in zip(ref.reached, ref.steps)][:ep + 1]
        ok &= exp == outc
        print(f"{arm}: replay matches CSV for episodes 0..{ep}: {exp == outc} ({kind})", flush=True)
        lab = {F: "Frozen", TA: "ThreshAdapt", G: "ThreshAdapt + gate"}[arm]
        panels.append((fr, sc, f"{lab}: {kind}", False))
    p = OUT / f"gif_{shift}_net{net}_seed{seed}_ep{ep + 1}.gif"
    save_gif(panels, p, ncols=3, step=10, size=2.8, fps=10, max_kb=380,
             suptitle=f"{shift} ({SEV.get(shift, '')}) from 3 s (red trail), net {net}, unit seed {seed}, "
                      f"episode {ep + 1} (held out)")
    print(p, "all replays match:", ok)


if __name__ == "__main__":
    if sys.argv[1] == "pick":
        pick(*(sys.argv[2:3] or ["actuator_asym"]))
    else:
        replay(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]))
