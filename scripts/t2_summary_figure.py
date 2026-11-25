"""T2 summary GIF: (left) student-alone success per DAgger round during collection;
(right) paired closed-loop success under faults for each student (eval_r3.csv, Wilson CIs)."""
import csv, collections, math, re
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "archive" / "T2_student_v2"
rounds, succ = [], []
for r in range(1, 10):
    p = OUT / f"collect_round{r}.log"
    m = re.search(r"reached (\d+)/(\d+)", p.read_text().strip().splitlines()[-1])
    rounds.append(r); succ.append(int(m.group(1)) / int(m.group(2)))
beta = {1: 0.5, 2: 0.25}
rows = list(csv.DictReader(open(OUT / "eval_r3.csv")))
by = collections.defaultdict(list)
for x in rows:
    by[x["student"]].append(int(x["reached"]))
order = [("old MLP", "old MLP"), ("old SNN", "old SNN"), ("mlp:assets/t2/mlp_r3.pt", "MLP r3"),
         ("mlp:assets/t2/mlp_r3_motion.pt", "MLP r3+mot"), ("mlp:assets/t2/mlp_r6_motion.pt", "MLP r6+mot"),
         ("mlp:assets/t2/mlp_r9_motion.pt", "MLP r9+mot"), ("snn:assets/t2/snn_nomotion_seed0.pt", "SNN new"),
         ("snn:assets/t2/snn_motion_seed0.pt", "SNN new+mot")]
order = [(k, l) for k, l in order if k in by]


def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)); return (c - h) / d, (c + h) / d


fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.8), dpi=85)


def draw(f):
    a1.clear(); a2.clear()
    n1 = min(f + 1, len(rounds))
    a1.plot(rounds[:n1], [100 * s for s in succ[:n1]], "o-", color="#55A868")
    for r, s in zip(rounds[:n1], succ[:n1]):
        if r in beta:
            a1.annotate(f"β={beta[r]}", (r, 100 * s), textcoords="offset points", xytext=(0, 6), fontsize=7, ha="center")
    a1.axhline(98, ls="--", color="grey", lw=1); a1.text(1, 95, "MPC teacher 98%", fontsize=7, color="grey")
    a1.set_ylim(0, 100); a1.set_xlim(0.5, 9.5); a1.set_xlabel("DAgger round"); a1.set_ylabel("success while collecting (%)")
    a1.set_title("collection rounds (faults on, β = teacher share)", fontsize=9)
    n2 = max(0, f - len(rounds) + 2)
    for i, (k, lab) in enumerate(order[:n2]):
        v = by[k]; p = sum(v) / len(v); lo, hi = wilson(sum(v), len(v))
        col = "#4C72B0" if "SNN" in lab else ("#8C8C8C" if "old" in lab else "#55A868")
        a2.bar(i, 100 * p, color=col); a2.errorbar(i, 100 * p, yerr=[[100 * (p - lo)], [100 * (hi - p)]], color="k", capsize=3)
    a2.set_xticks(range(len(order))); a2.set_xticklabels([l for _, l in order], rotation=40, ha="right", fontsize=7)
    a2.set_ylim(0, 100); a2.set_ylabel("paired success under faults (%)")
    a2.set_title("150 paired faulted episodes (Wilson 95%)", fontsize=9)
    fig.tight_layout()


frames = list(range(len(rounds) + len(order))) + [len(rounds) + len(order) - 1] * 4
draw(frames[-1]); fig.savefig(OUT / "fig_t2_summary.png")
FuncAnimation(fig, draw, frames=frames).save(OUT / "t2_summary.gif", writer=PillowWriter(fps=2))
