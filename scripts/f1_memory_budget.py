"""F1 -- on-chip memory budget of the SNN v2 core (+ plasticity) vs candidate FPGA boards.

Counts BRAM36 tiles with the real aspect ratios (32Kx1, 16Kx2, 8Kx4, 4Kx9, 2Kx18, 1Kx36,
512x72 simple dual port), per memory bank (arrays partitioned into LANES banks for the
time-multiplexed datapath), and the ideal bit-packed lower bound. Small per-neuron arrays are
listed too (they go to LUTRAM / registers in practice but are counted as BRAM here, which is
conservative). UltraRAM (288 Kb, 4K x 72) is used for the large weight arrays when the board
has it.

Run: python scripts/f1_memory_budget.py  -> archive/F1_fixed_point/memory_budget.{csv,md}
"""
from __future__ import annotations

import math
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "archive" / "F1_fixed_point"
BRAM_CFGS = [(32768, 1), (16384, 2), (8192, 4), (4096, 9), (2048, 18), (1024, 36), (512, 72)]
URAM_DEPTH, URAM_WIDTH = 4096, 72
LANES = 16
N_IN, N_H, N_OUT = 105, 512, 4

# (name, BRAM36, URAM, DSP, LUT, board examples) -- vendor product tables (DS190 / DS891 / K26 DS987)
BOARDS = [
    ("Zynq-7010 (Arty Z7-10)", 60, 0, 80, 17_600),
    ("Zynq-7020 (PYNQ-Z2, Arty Z7-20)", 140, 0, 220, 53_200),
    ("ZU3EG (Ultra96-V2)", 216, 0, 360, 70_560),
    ("ZU5EG (Pynq-ZU)", 144, 64, 1_248, 117_120),
    ("K26 / ZU5EV-class (Kria KV260)", 144, 64, 1_248, 117_120),
]


def bram36(depth: int, width: int) -> int:
    """BRAM36 tiles for one depth x width memory (best aspect ratio)."""
    if depth == 0 or width == 0:
        return 0
    return min(math.ceil(width / w) * math.ceil(depth / d) for d, w in BRAM_CFGS)


def banked(n_words: int, width: int, lanes: int) -> int:
    """`lanes` words readable per cycle: either `lanes` separate banks or one memory whose word
    holds `lanes` values side by side (whichever needs fewer tiles)."""
    depth = math.ceil(n_words / lanes)
    return min(lanes * bram36(depth, width), bram36(depth, lanes * width))


def uram(n_words: int, width: int, lanes: int) -> int:
    """UltraRAM tiles (4K x 72), lanes packed side by side in the 72-bit word."""
    depth = math.ceil(n_words / lanes)
    return math.ceil(lanes * width / URAM_WIDTH) * math.ceil(depth / URAM_DEPTH)


def items(b: int, guard: int, elig_bits: int):
    """(group, item, words, width, lanes, big) for weight width b."""
    W0, W1, W2 = N_IN * N_H, N_H * N_H, N_H * N_OUT
    plast = W0 + W2
    return [
        ("A inference", "W0 weights", W0, b, LANES, True),
        ("A inference", "W1 weights", W1, b, LANES, True),
        ("A inference", "W2 weights", W2, b, 1, False),
        ("A inference", "membranes 2x512 + readout (int32)", 2 * N_H + 4, 32, 1, False),
        ("A inference", "adaptation a 2x512 (uint15->16)", 2 * N_H, 16, 1, False),
        ("A inference", "thresholds TH0 + KA 2x512 (int32)", 4 * N_H, 32, 1, False),
        ("A inference", "spike lists / currents (2x512 int32)", 2 * N_H, 32, 1, False),
        ("B ThreshAdapt (16-bit state)", "rbar, r*, 1/(T sigma*), dth 4x1024 (16-20 bit)", 4 * 2 * N_H, 20, 1, False),
        ("C e-prop rank-1 (input layer + readout)", f"shadow weights W0+W2 (int{b}+{guard} guard)", plast, b + guard, LANES, True),
        ("C e-prop rank-1 (input layer + readout)", f"anchor copy W0+W2 (int{b})", plast, b, LANES, True),
        ("S e-prop rank-1, stochastic rounding (no shadow)", f"anchor copy W0+W2 (int{b})", plast, b, LANES, True),
        ("S e-prop rank-1, stochastic rounding (no shadow)", "per-neuron traces P, h, ebar, L (4x512 int32) + psi LUT", 4 * N_H + 1024, 32, 1, False),
        ("C e-prop rank-1 (input layer + readout)", "per-neuron traces P, h, ebar, L (4x512 int32) + psi LUT", 4 * N_H + 1024, 32, 1, False),
        ("D per-synapse eligibility, plastic layers", f"eligibility W0+W2 ({elig_bits} bit)", plast, elig_bits, LANES, True),
        ("E all layers plastic (worst case)", f"eligibility W1 ({elig_bits} bit)", W1, elig_bits, LANES, True),
        ("E all layers plastic (worst case)", f"shadow W1 (int{b}+{guard} guard)", W1, b + guard, LANES, True),
        ("E all layers plastic (worst case)", f"anchor copy W1 (int{b})", W1, b, LANES, True),
    ]


def main():
    rows = []
    for b in (4, 6, 8, 16):
        for guard in (16,):
            for it in items(b, guard, 16):
                g, name, n, w, lanes, big = it
                rows.append({"w_bits": b, "group": g, "item": name, "words": n, "width": w, "lanes": lanes,
                             "bits": n * w, "bram36_ideal": n * w / 36864, "bram36_banked": banked(n, w, lanes),
                             "uram_banked": uram(n, w, lanes) if big else 0, "big": big})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "memory_budget.csv", index=False)

    scen = {"A frozen inference": ["A"], "A+B inference + ThreshAdapt": ["A", "B"],
            "A+B+S + e-prop rank-1, stochastic rounding (no shadow)": ["A", "B", "S"],
            "A+B+C + e-prop rank-1, 16-guard-bit shadow": ["A", "B", "C"],
            "A+B+C+D + per-synapse eligibility (plastic layers)": ["A", "B", "C", "D"],
            "A..E all 318k synapses plastic + eligibility": ["A", "B", "C", "D", "E"]}
    lines = ["# F1 -- on-chip memory budget (BRAM36 / URAM tiles; 16 parallel lanes for the big arrays)\n",
             "`banked` = real BRAM36 count with the best aspect ratio (lanes as separate banks or packed side by "
             "side in one word); `ideal` = bits / 36,864 (perfect packing). Per-neuron state is conservatively "
             "counted as BRAM. URAM boards: the big arrays go to UltraRAM (4K x 72, lanes packed in the word) "
             "largest first while URAM lasts, everything else to BRAM.\n"]
    for b in (4, 6, 8, 16):
        d = df[df.w_bits == b]
        lines += [f"\n## int{b} weights\n",
                  "| scenario | Mbit | BRAM36 ideal | BRAM36 banked | " + " | ".join(n for n, *_ in BOARDS) + " |",
                  "|---|---|---|---|" + "---|" * len(BOARDS)]
        for sname, groups in scen.items():
            s_ = d[d.group.str[0].isin(groups)]
            tot_b = int(s_.bram36_banked.sum())
            ideal = s_.bram36_ideal.sum()
            cells = []
            for name, nb, nu, *_ in BOARDS:
                if nu:
                    used_u, used_b = 0, int(s_[~s_.big].bram36_banked.sum())
                    for _, r in s_[s_.big].sort_values("bits", ascending=False).iterrows():
                        if used_u + r.uram_banked <= nu:
                            used_u += r.uram_banked
                        else:
                            used_b += r.bram36_banked
                    ok = used_b <= nb
                    cells.append(f"{'fits' if ok else 'NO'} ({used_b}/{nb} BRAM + {used_u}/{nu} URAM)")
                else:
                    cells.append(f"{'fits' if tot_b <= nb else 'NO'} ({100 * tot_b / nb:.0f} %)")
            lines.append(f"| {sname} | {s_.bits.sum() / 1e6:.2f} | {ideal:.0f} | {tot_b} | " + " | ".join(cells) + " |")
    d8 = df[df.w_bits == 8]
    lines += ["\n## Items (int8)\n", "| group | item | words | width | lanes | BRAM36 ideal | BRAM36 banked | URAM |",
              "|---|---|---|---|---|---|---|---|"]
    for _, r in d8.iterrows():
        lines.append(f"| {r.group} | {r['item']} | {r.words:,} | {r.width} | {r.lanes} | {r.bram36_ideal:.1f} | "
                     f"{r.bram36_banked} | {r.uram_banked} |")
    lines += ["\nBoards: " + "; ".join(f"{n}: {nb} BRAM36 ({nb * 36864 / 1e6:.1f} Mb), {nu} URAM, {ds} DSP, {lu} LUT"
                                        for n, nb, nu, ds, lu in BOARDS)]
    (OUT / "memory_budget.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
