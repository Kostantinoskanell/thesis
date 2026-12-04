"""S5 replay GIF: one fresh steer_bias evaluation unit/episode driven by Frozen, D30-gated and the integral arm.

  python scripts/s5_figures.py pick                    -> representative-unit rule (below)
  python scripts/s5_figures.py replay <net> <seed> <ep>
Rule (fixed before looking at any replay): among ev_steer_bias units, the first (seed, net order) whose
per-unit delta(Integral - Frozen) is closest to the mean delta; episode = the first episode in which the
Frozen and Integral outcomes differ (else episode 1). Re-drives episodes 0..ep (state carried), checks
(reached, steps) against the CSV rows, writes archive/S5_integral_threshold/gif_steer_bias_net<n>_seed<s>_ep<k>.gif.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
import pandas as pd  # noqa: E402
import nmc.controllers.thresh_integral  # noqa: E402,F401
from s4_figures import record  # noqa: E402
from s5_runner import OUT, F, TA, G, INT, prereg, eval_arms  # noqa: E402

SHIFT = sys.argv[2] if len(sys.argv) > 2 and sys.argv[1] in ("pick", "pickfail") else (sys.argv[5] if len(sys.argv) > 5 else "steer_bias")
CSV = OUT / f"runs/ev_{SHIFT}/episodes_ev_{SHIFT}.csv"


def pick():
    d = pd.read_csv(CSV)
    u = d.groupby(["seed", "net", "controller"]).reached.mean().unstack()
    dd = (u[INT] - u[F])
    tgt = dd.mean()
    seed, net = (dd - tgt).abs().sort_index().idxmin()
    e = d[(d.seed == seed) & (d.net == net)].pivot_table(index="ep", columns="controller", values="reached")
    diff = e[e[F] != e[INT]]
    ep = int(diff.index[0]) if len(diff) else 0
    print(f"rule -> net {net} seed {seed} episode {ep + 1} (0-based {ep}); unit Δ {dd[(seed, net)] * 100:+.1f} "
          f"(mean Δ {tgt * 100:+.1f}); F {u.loc[(seed, net), F]:.2f} G {u.loc[(seed, net), G]:.2f} "
          f"INT {u.loc[(seed, net), INT]:.2f}")
    return int(net), int(seed), ep


def pick_fail():
    """Failure case: first unit (seed, net order) and episode in which Frozen reaches the goal and the
    integral arm does not (the integral arm's harm, if any)."""
    d = pd.read_csv(CSV)
    for (seed, net), g in d.groupby(["seed", "net"]):
        e = g.pivot_table(index="ep", columns="controller", values="reached")
        bad = e[(e[F] == 1) & (e[INT] == 0)]
        if len(bad):
            ep = int(bad.index[0])
            print(f"fail rule -> net {net} seed {seed} episode {ep + 1} (0-based {ep})")
            return int(net), int(seed), ep
    print("no episode with Frozen reached and Integral failed")


def replay(net, seed, ep):
    from r4_shift_gifs import save_gif
    arms = eval_arms(prereg())
    rows = pd.read_csv(CSV)
    panels, ok = [], True
    for arm in (F, TA, G, INT):
        (fr, sc, kind), outc = record(arm, arms[arm], net, seed, SHIFT, ep)
        ref = rows[(rows.controller == arm) & (rows.net == net) & (rows.seed == seed)].sort_values("ep")
        exp = [(int(a), int(b)) for a, b in zip(ref.reached, ref.steps)][:ep + 1]
        ok &= exp == outc
        print(f"{arm}: replay matches CSV for episodes 0..{ep}: {exp == outc} ({kind})", flush=True)
        lab = {F: "Frozen", TA: "ThreshAdapt", G: "D30-gated", INT: "gated + integral"}[arm]
        panels.append((fr, sc, f"{lab}: {kind}", False))
    p = OUT / f"gif_{SHIFT}_net{net}_seed{seed}_ep{ep + 1}.gif"
    save_gif(panels, p, ncols=4, step=10, size=2.5, fps=10, max_kb=380,
             suptitle=f"{SHIFT} from 3 s (red trail), net {net}, fresh unit seed {seed}, episode {ep + 1}")
    print(p, "all replays match:", ok)


if __name__ == "__main__":
    if sys.argv[1] == "pick":
        pick()
    elif sys.argv[1] == "pickfail":
        pick_fail()
    else:
        replay(int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]))
