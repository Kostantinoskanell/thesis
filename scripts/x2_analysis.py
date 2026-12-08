"""X2 pre-registered analysis of results/eval.jsonl -> results/analysis.json (+ printed tables).

Unit = (walker seed k in {0,1,2}, block b = ep_seed - 75000 in 0..39); unit outcome = mean over the 16 commands.
Paired contrasts on unit differences (120 units). 95 % CI: hierarchical bootstrap (resample walkers, then blocks
within each drawn walker; 10,000 reps, the same resample indices for every contrast). p: two-sided sign-flip
permutation on the 120 unit differences (20,000 flips). Holm within each pre-registered family.
TOST +-5 pts via the 90 % hierarchical CI.
"""
from __future__ import annotations

import json
import os
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from x2_pathwayA import FWD_TAGS, SHIFTS  # noqa: E402

EVAL_START, NB, NW = 75000, 40, 3
N_BOOT, N_PERM = 10_000, 20_000
CONDS = ["none"] + SHIFTS
ARMS = ["Frozen-native", "Frozen-TM", "Heuristic-A", "Constant-A", "Oracle-A"]
D43_SHARE = 19.33 / 29.51   # L-ReS-RMA mean-9 Δ / L-Oracle-TM mean-9 Δ (D43 README, task failure)


def holm(ps):
    ps = np.asarray(ps, float); m = len(ps); o = np.argsort(ps); adj = np.empty(m); run = 0.0
    for i, j in enumerate(o):
        run = max(run, (m - i) * ps[j]); adj[j] = min(1.0, run)
    return adj.tolist()


class Stats:
    def __init__(self, seed=20261208):
        rng = np.random.default_rng(seed)
        self.W = rng.integers(0, NW, size=(N_BOOT, NW))
        self.B = rng.integers(0, NB, size=(N_BOOT, NW, NB))
        self.S = rng.choice([-1.0, 1.0], size=(N_PERM, NW * NB))

    def boot(self, D):                                   # D: (NW, NB) -> (N_BOOT,) resampled means
        return D[self.W[:, :, None], self.B].mean(axis=(1, 2))

    def boot_ratio(self, Num, Den):
        return Num[self.W[:, :, None], self.B].mean(axis=(1, 2)) / Den[self.W[:, :, None], self.B].mean(axis=(1, 2))

    def perm_p(self, D):
        d = D.reshape(-1); obs = abs(d.mean())
        null = np.abs((self.S * d[None, :]).mean(axis=1))
        return float((1 + (null >= obs - 1e-12).sum()) / (1 + N_PERM))

    def contrast(self, D):
        bs = self.boot(D)
        return {"delta": float(D.mean()), "ci95": np.percentile(bs, [2.5, 97.5]).tolist(),
                "ci90": np.percentile(bs, [5, 95]).tolist(), "p_perm": self.perm_p(D),
                "per_seed": D.mean(axis=1).tolist(), "sd_unit": float(D.reshape(-1).std(ddof=1))}


def load(path):
    U = defaultdict(lambda: np.full((NW, NB, 16), np.nan))
    rows = []
    cmd_idx = {}
    with open(path) as f:
        for line in f:
            r = json.loads(line); rows.append(r)
    tags = sorted({r["cmd_tag"] for r in rows}); cmd_idx = {t: i for i, t in enumerate(tags)}
    for r in rows:
        b = r["ep_seed"] - EVAL_START
        for m in ("task_fail", "fell"):
            U[(r["arm"], r["cond"], m)][r["walker_seed"], b, cmd_idx[r["cmd_tag"]]] = r[m]
    out = {}
    for k, v in U.items():
        assert not np.isnan(v).any(), f"missing cells for {k}"
        out[k] = v.mean(axis=2) * 100.0            # (NW, NB) in %
    return rows, out


def main(path, out_json):
    rows, U = load(path)
    st = Stats()
    res = {"n_rows": len(rows), "units_per_cell": NW * NB}
    counts = defaultdict(int)
    for r in rows:
        counts[(r["arm"], r["cond"])] += 1
    assert all(counts[(a, c)] == NW * NB * 16 for a in ARMS for c in CONDS), "unbalanced design"

    def u(a, c, m="task_fail"):
        return U[(a, c, m)]

    def m9(a, m="task_fail"):
        return np.mean([u(a, c, m) for c in SHIFTS], axis=0)

    rates = {m: {a: {c: float(u(a, c, m).mean()) for c in CONDS} | {"mean9": float(m9(a, m).mean())} for a in ARMS}
             for m in ("task_fail", "fell")}
    res["rates"] = rates

    F = "Frozen-TM"
    fam = {}
    for m in ("task_fail", "fell"):
        R = {}
        # primary family (task_fail): P1 H-F mean9, P2 H-C mean9
        P = {"P1_H-F_mean9": st.contrast(m9("Heuristic-A", m) - m9(F, m)),
             "P2_H-C_mean9": st.contrast(m9("Heuristic-A", m) - m9("Constant-A", m))}
        for k, h in zip(P, holm([P[k]["p_perm"] for k in P])):
            P[k]["p_holm"] = h
        R["primary"] = P
        for name, (A, Bn) in {"H-F": ("Heuristic-A", F), "H-C": ("Heuristic-A", "Constant-A"),
                              "C-F": ("Constant-A", F), "O-F": ("Oracle-A", F), "O-H": ("Oracle-A", "Heuristic-A"),
                              "TM-native": (F, "Frozen-native")}.items():
            conds = CONDS if name == "TM-native" else SHIFTS
            fam_r = {c: st.contrast(u(A, c, m) - u(Bn, c, m)) for c in conds}
            for c, h in zip(conds, holm([fam_r[c]["p_perm"] for c in conds])):
                fam_r[c]["p_holm"] = h
            fam_r["mean9"] = st.contrast(m9(A, m) - m9(Bn, m))
            if name != "TM-native":
                fam_r["none"] = st.contrast(u(A, "none", m) - u(Bn, "none", m))
                fam_r["none"]["tost5"] = bool(-5 < fam_r["none"]["ci90"][0] and fam_r["none"]["ci90"][1] < 5)
            else:
                for c in CONDS + ["mean9"]:
                    fam_r[c]["tost5"] = bool(-5 < fam_r[c]["ci90"][0] and fam_r[c]["ci90"][1] < 5)
            R[name] = fam_r
        fam[m] = R
    res["contrasts"] = fam

    # verdicts (task_fail)
    def verdict(cn):
        if cn.get("p_holm", cn["p_perm"]) < 0.05 and cn["ci95"][1] < 0:
            return "improves"
        if cn.get("p_holm", cn["p_perm"]) < 0.05 and cn["ci95"][0] > 0:
            return "harms"
        return "n.s."
    T = fam["task_fail"]
    res["verdicts"] = {
        "P1_H-F_mean9": verdict(T["primary"]["P1_H-F_mean9"]),
        "P2_H-C_mean9": verdict(T["primary"]["P2_H-C_mean9"]),
        "H-F_per_cond": {c: verdict(T["H-F"][c]) for c in SHIFTS},
        "H-C_per_cond": {c: verdict(T["H-C"][c]) for c in SHIFTS},
        "C-F_per_cond": {c: verdict(T["C-F"][c]) for c in SHIFTS},
        "O-F_per_cond": {c: verdict(T["O-F"][c]) for c in SHIFTS},
        "nominal_tost5": {k: T[k]["none"]["tost5"] for k in ("H-F", "C-F", "O-F")},
        "parity_tost5": {c: T["TM-native"][c]["tost5"] for c in CONDS + ["mean9"]},
    }

    # headroom shares
    sh = {}
    for m in ("task_fail", "fell"):
        Fm, Om = m9(F, m), m9("Oracle-A", m)
        d = {}
        for a in ("Heuristic-A", "Constant-A"):
            Am = m9(a, m)
            bs = st.boot_ratio(Fm - Am, Fm - Om)
            d[a] = {"share": float((Fm - Am).mean() / (Fm - Om).mean()), "ci95": np.percentile(bs, [2.5, 97.5]).tolist(),
                    "oracle_headroom_pts": float((Fm - Om).mean())}
            percond = {}
            for c in SHIFTS:
                hr = float((u(F, c, m) - u("Oracle-A", c, m)).mean())
                if hr > 5.0:
                    bsc = st.boot_ratio(u(F, c, m) - u(a, c, m), u(F, c, m) - u("Oracle-A", c, m))
                    percond[c] = {"share": float((u(F, c, m) - u(a, c, m)).mean() / hr), "headroom": hr,
                                  "ci95": np.percentile(bsc, [2.5, 97.5]).tolist()}
                else:
                    percond[c] = {"share": None, "headroom": hr}
            d[a]["per_cond"] = percond
        sh[m] = d
    sh["d43_LReSRMA_share"] = D43_SHARE
    sh["d43_share_inside_heuristic_ci95"] = bool(sh["task_fail"]["Heuristic-A"]["ci95"][0] <= D43_SHARE
                                                 <= sh["task_fail"]["Heuristic-A"]["ci95"][1])
    res["headroom"] = sh

    # survived-only forward heading drift on weak_RL_0.6 (and weak_FR_0.5, weak_FL_0.5 descriptive)
    drift = {}
    for c in ("weak_RL_0.6", "weak_FR_0.5", "weak_FL_0.5", "none"):
        S = {a: np.zeros((NW, NB)) for a in ARMS}; N = {a: np.zeros((NW, NB)) for a in ARMS}
        A_ = {a: np.zeros((NW, NB)) for a in ARMS}
        for r in rows:
            if r["cond"] == c and r["cmd_tag"] in FWD_TAGS and not r["fell"]:
                k, b = r["walker_seed"], r["ep_seed"] - EVAL_START
                S[r["arm"]][k, b] += r["wz_signed"]; A_[r["arm"]][k, b] += abs(r["wz_signed"]); N[r["arm"]][k, b] += 1
        dd = {}
        for a in ARMS:
            dd[a] = {"signed": float(S[a].sum() / N[a].sum()), "abs": float(A_[a].sum() / N[a].sum()),
                     "n_survived": int(N[a].sum()),
                     "signed_ci95": np.percentile(st.boot_ratio(S[a], N[a]), [2.5, 97.5]).tolist()}
        for a in ("Heuristic-A", "Constant-A", "Oracle-A"):
            bs = st.boot_ratio(S[a], N[a]) - st.boot_ratio(S[F], N[F])
            dd[f"{a}-F_signed"] = {"delta": dd[a]["signed"] - dd[F]["signed"], "ci95": np.percentile(bs, [2.5, 97.5]).tolist()}
        # D43-style: mean |wz_signed| over ALL fwd episodes (fallen <= 2 s count as 0)
        for a in ARMS:
            v = [abs(r["wz_signed"]) for r in rows if r["cond"] == c and r["arm"] == a and r["cmd_tag"] in FWD_TAGS]
            dd[a]["d43_style_abs_all"] = float(np.mean(v))
        drift[c] = dd
    res["drift_fwd_survived"] = drift

    # estimator diagnostics (exploratory)
    diag = {}
    for a in ("Heuristic-A", "Constant-A", "Oracle-A", F):
        diag[a] = {}
        for c in CONDS:
            sub = [r for r in rows if r["arm"] == a and r["cond"] == c and r["steps"] > 100]
            E = np.array([r["e_mean"] for r in sub])
            diag[a][c] = {"e_mean": E.mean(0).round(4).tolist(),
                          "boost_on_frac": float(np.mean([r["boost_on_frac"] for r in sub])),
                          "ice_on_frac": float(np.mean([r["ice_on_frac"] for r in sub])),
                          "da_mean": float(np.mean([r["da_mean"] for r in sub])),
                          "e_mae5": float(np.mean([r["e_mae5"] for r in sub]))}
    res["estimator_diag_exploratory"] = diag

    # per-command falls/task fail (exploratory)
    pc = defaultdict(lambda: defaultdict(list))
    for r in rows:
        pc[(r["cond"], r["arm"])][r["cmd_tag"]].append(r["task_fail"])
    res["per_command_task_fail_exploratory"] = {f"{c}|{a}": {t: round(100 * np.mean(v), 1) for t, v in d.items()}
                                                for (c, a), d in pc.items()}

    # cross-check: paired delta == difference of pooled rates
    chk = []
    for c in SHIFTS:
        pooled = rates["task_fail"]["Heuristic-A"][c] - rates["task_fail"][F][c]
        chk.append(abs(pooled - T["H-F"][c]["delta"]) < 1e-9)
    res["crosscheck_paired_equals_pooled"] = bool(all(chk))

    json.dump(res, open(out_json, "w"), indent=1)

    # ---- print
    print(f"rows {len(rows)}; crosscheck paired==pooled: {res['crosscheck_paired_equals_pooled']}")
    print("\nTask failure % (120 units x 16 cmds per cell)")
    print(f"{'cond':18s} " + " ".join(f"{a:>13s}" for a in ARMS))
    for c in CONDS + ["mean9"]:
        print(f"{c:18s} " + " ".join(f"{rates['task_fail'][a][c]:13.1f}" for a in ARMS))
    print("\nFalls %")
    for c in CONDS + ["mean9"]:
        print(f"{c:18s} " + " ".join(f"{rates['fell'][a][c]:13.1f}" for a in ARMS))
    fmt = lambda x: f"{x['delta']:+6.1f} [{x['ci95'][0]:+6.1f},{x['ci95'][1]:+6.1f}] pH={x.get('p_holm', float('nan')):.4f}"
    print("\nPrimary:")
    for k, v in T["primary"].items():
        print(f"  {k}: {fmt(v)}  per-seed {np.round(v['per_seed'], 1).tolist()} -> {res['verdicts'][k]}")
    for name in ("H-F", "H-C", "C-F", "O-F", "O-H"):
        print(f"\n{name} (task fail, Holm over 9):")
        for c in SHIFTS:
            v = T[name][c]
            print(f"  {c:18s} {fmt(v)}  seeds {np.round(v['per_seed'], 1).tolist()}")
        v = T[name]["none"]
        print(f"  {'none':18s} {v['delta']:+6.1f} 90%CI [{v['ci90'][0]:+.1f},{v['ci90'][1]:+.1f}] TOST5={v['tost5']}")
        print(f"  {'mean9':18s} {fmt(T[name]['mean9'])}")
    print("\nParity Frozen-TM − Frozen-native (task fail):")
    for c in CONDS + ["mean9"]:
        v = T["TM-native"][c]
        print(f"  {c:18s} {v['delta']:+6.1f} 90%CI [{v['ci90'][0]:+.1f},{v['ci90'][1]:+.1f}] TOST5={v['tost5']}")
    print("\nHeadroom share (task fail, mean9):")
    for a in ("Heuristic-A", "Constant-A"):
        d = sh["task_fail"][a]
        print(f"  {a}: {100*d['share']:.1f}% [{100*d['ci95'][0]:.1f}, {100*d['ci95'][1]:.1f}] (oracle headroom {d['oracle_headroom_pts']:.1f} pts)")
    print(f"  D43 L-ReS-RMA share {100*D43_SHARE:.1f}% inside Heuristic CI: {sh['d43_share_inside_heuristic_ci95']}")
    print("\nSurvived-only fwd drift (signed rad/s):")
    for c, dd in drift.items():
        print(f"  {c}: " + "  ".join(f"{a}={dd[a]['signed']:+.3f}(n{dd[a]['n_survived']})" for a in ARMS))
        print("     " + "  ".join(f"{k}={dd[k]['delta']:+.3f}[{dd[k]['ci95'][0]:+.3f},{dd[k]['ci95'][1]:+.3f}]"
                                for k in dd if k.endswith("_signed")))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
