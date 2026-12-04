"""Track HR -- D25 headroom regression (analysis only, existing episode CSVs).

Question (D25, pre-stated 2026-11-27): is the per-unit plasticity gain Delta = plastic - frozen
larger where the frozen net leaves more room (lower frozen success)?

Unit = (training net, evaluation seed), 30 episodes, success = mean(reached)  -- exactly the
unit of scripts/powered_analysis.py and scripts/p3_analysis.py.

Regression to the mean (RTM): Delta_u = P_u - F_u regressed on F_u shares F_u's episode noise
with a minus sign, so the naive slope is biased negative even when plasticity adds a constant.
Estimators reported (all within net, i.e. net fixed effect or random intercept):
  naive     Delta(all 30 eps) ~ F(all 30)                         -- biased, shown for contrast
  split     Delta(even eps) ~ F(odd eps) and Delta(odd) ~ F(even), slopes averaged  -- PRIMARY
            (episodes of a frozen unit are different maps with no carried state, so the
            halves' frozen noise is independent; slope is attenuated toward 0 by the
            reliability of a 15-episode half, reported as lambda_half)
  blomqvist Delta(all) ~ F(all) with the binomial error variance added back
            (Blomqvist 1977): b = (b_naive Var F + s2e) / (Var F - s2e), s2e = mean F(1-F)/(n-1)
  xplat     Delta(all, platform A) ~ F(all, platform B), same unit, same maps, independent
            run on the other machine (PC-1 Windows vs PC-2 Linux; trajectories diverge, so the
            frozen noise is independent while map difficulty is shared). Rows are never paired
            across platforms: the other platform only supplies a unit-level covariate.

Pooled model per rule (D25 "net as random effect"), per platform, both half-assignments
averaged:  Delta^h ~ Fw + Fb + (1|net) + (1|condition), Fw = F^other - cell mean, Fb = cell mean
(cell = condition x net). Plus the literal D25 model Delta^h ~ F^other + (1|net).

Usage:  .venv/bin/python scripts/hr_headroom.py          (writes archive/HR_headroom/*)
"""
from __future__ import annotations

import json
import os
import warnings
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

ROOT = Path(__file__).resolve().parents[1]
A = ROOT / "archive"
OUT = A / "HR_headroom"
B_BOOT = 2000
RNG = np.random.default_rng(20261203)

# --------------------------------------------------------------------------- data registry
# (condition id, platform, archive label, shift label, csv, frozen arm, {rule: plastic arm}, net family)
P1 = A / "P1_powered_retest"
P3 = A / "P3_adaptation"
P4 = A / "P4_dr_ceiling"
CELLS = [
    ("P1 dropout0.2", "PC-1", "P1", "sensor_dropout_0.2", P1 / "episodes_sensor_0.2_P1core.csv",
     "Frozen SNN", {"e-prop": "e-prop SNN", "R-STDP": "R-STDP SNN"}, "P1"),
    ("P1 bias3", "PC-1", "P1", "sensor_bias_3", P1 / "episodes_sensor_bias_3.csv",
     "Frozen SNN", {"e-prop": "e-prop SNN", "R-STDP": "R-STDP SNN"}, "P1"),
    ("P1 none", "PC-1", "P1", "none", P1 / "episodes_none_0.csv",
     "Frozen SNN", {"e-prop": "e-prop SNN"}, "P1"),
    ("P2 dropout0.2", "PC-1", "P2", "sensor_dropout_0.2", A / "P2_snn_v2" / "episodes_sensor_0.2_pilot.csv",
     "Frozen SNNv2", {"e-prop": "e-prop SNNv2"}, "V2"),
]
for exp in ["e1", "steer_bias", "cmd_latency", "lidar_yaw"]:
    CELLS.append((f"P3 {exp}", "PC-1", "P3", exp, P3 / f"episodes_{exp}.csv", "Frozen SNNv2",
                  {"e-prop": "e-prop SNNv2", "R-STDP": "R-STDP SNNv2", "ThreshAdapt": "ThreshAdapt SNNv2"}, "V2"))
CELLS.append(("P3 none", "PC-1", "P3", "none", P3 / "episodes_none.csv", "Frozen SNNv2",
              {"ThreshAdapt": "ThreshAdapt SNNv2"}, "V2"))
for exp in ["e1", "steer_bias", "cmd_latency", "lidar_yaw", "none"]:
    CELLS.append((f"P4 {exp}", "PC-2", "P4", exp, P4 / "ref_pc2" / exp / f"episodes_{exp}.csv", "Frozen SNNv2",
                  {"ThreshAdapt": "ThreshAdapt SNNv2"}, "V2"))
for exp in ["e1", "cmd_latency"]:   # exploratory P4 arm: ThreshAdapt on the DR nets vs DR-frozen
    CELLS.append((f"P4 {exp} (DR nets)", "PC-2", "P4", exp, P4 / "new" / f"p4_{exp}" / f"episodes_p4_{exp}.csv",
                  "Frozen SNNv2@DR", {"ThreshAdapt": "ThreshAdapt SNNv2@DR"}, "DR"))
# perturbation controls (exploratory): same-size updates with destroyed credit / neuron mapping
CELLS.append(("P1 dropout0.2", "PC-1", "P1", "sensor_dropout_0.2", P1 / "episodes_sensor_0.2_mech.csv",
              "Frozen SNN", {"ctrl: e-prop shufTD": "e-prop shufTD SNN"}, "P1"))
for exp in ["e1", "cmd_latency"]:
    CELLS.append((f"P3 {exp}", "PC-1", "P3", exp, P3 / f"episodes_mech_{exp}_merged.csv", "Frozen SNNv2",
                  {"ctrl: ThreshAdapt shufneuron": "ThreshAdapt shufneuron SNNv2"}, "V2"))
CELLS.append(("P1 dropout0.2 (PC-2 re-run)", "PC-2", "D-A grid_t1", "sensor_dropout_0.2",
              A / "DA_device_plasticity" / "grid_t1" / "episodes_grid_t1.csv",
              "Frozen SNN", {"e-prop": "e-prop SNN"}, "P1"))

# cross-platform frozen replicates: condition -> (csv, frozen arm) on the other machine
XPLAT = {
    "P1 dropout0.2": (A / "DA_device_plasticity" / "grid_t1" / "episodes_grid_t1.csv", "Frozen SNN"),
    "P1 dropout0.2 (PC-2 re-run)": (P1 / "episodes_sensor_0.2_P1core.csv", "Frozen SNN"),
}
for exp in ["e1", "steer_bias", "cmd_latency", "lidar_yaw", "none"]:
    XPLAT[f"P3 {exp}"] = (P4 / "ref_pc2" / exp / f"episodes_{exp}.csv", "Frozen SNNv2")
    XPLAT[f"P4 {exp}"] = (P3 / f"episodes_{exp}.csv", "Frozen SNNv2")

_csv_cache: dict = {}


def read(p):
    p = Path(p)
    if p not in _csv_cache:
        _csv_cache[p] = pd.read_csv(p)
    return _csv_cache[p]


def unit_table(csv, arm):
    d = read(csv)
    d = d[d.controller == arm]
    g = d.groupby(["net", "seed"])
    n = g.size()
    t = pd.DataFrame({
        "n": n,
        "all": g.reached.mean(),
        "even": d[d.ep % 2 == 0].groupby(["net", "seed"]).reached.mean(),
        "odd": d[d.ep % 2 == 1].groupby(["net", "seed"]).reached.mean(),
    })
    return t[t.n == 30]


def build_units():
    rows = []
    for cond, plat, arch, shift, csv, frozen, rules, fam in CELLS:
        F = unit_table(csv, frozen)
        X = unit_table(*XPLAT[cond]) if cond in XPLAT else None
        for rule, arm in rules.items():
            P = unit_table(csv, arm)
            idx = F.index.intersection(P.index)
            for (net, seed) in idx:
                r = dict(cond=cond, platform=plat, archive=arch, shift=shift, rule=rule, family=fam,
                         net=f"{fam}{net}", seed=seed,
                         F=F.loc[(net, seed), "all"], P=P.loc[(net, seed), "all"],
                         F_even=F.loc[(net, seed), "even"], F_odd=F.loc[(net, seed), "odd"],
                         P_even=P.loc[(net, seed), "even"], P_odd=P.loc[(net, seed), "odd"],
                         F_x=np.nan)
                if X is not None and (net, seed) in X.index:
                    r["F_x"] = X.loc[(net, seed), "all"]
                rows.append(r)
    u = pd.DataFrame(rows)
    u["D"] = u.P - u.F
    u["D_even"] = u.P_even - u.F_even
    u["D_odd"] = u.P_odd - u.F_odd
    return u


# --------------------------------------------------------------------------- per-cell estimators
def _demean(x, g):
    return x - x.groupby(g).transform("mean")


def _slope_fe(y, x, g):
    """OLS slope of y on x with group (net) fixed effects = slope of within-net demeaned data."""
    yd, xd = _demean(y, g), _demean(x, g)
    vx = float((xd ** 2).sum())
    return float((xd * yd).sum() / vx) if vx > 0 else np.nan


def cell_estimates(c):
    g = c.net
    out = {}
    out["naive"] = _slope_fe(c.D, c.F, g)
    out["split"] = 0.5 * (_slope_fe(c.D_even, c.F_odd, g) + _slope_fe(c.D_odd, c.F_even, g))
    fe, fo = _demean(c.F_even, g), _demean(c.F_odd, g)
    v_half = 0.5 * (float((fe ** 2).mean()) + float((fo ** 2).mean()))
    cov_h = float((fe * fo).mean())
    out["lambda_half"] = cov_h / v_half if v_half > 0 else np.nan
    # Blomqvist on all 30 episodes (within net); unbiased binomial variance of a 30-ep mean
    fa = _demean(c.F, g)
    k = c.net.nunique()
    vF = float((fa ** 2).sum()) / max(len(c) - k, 1)
    s2e = float((c.F * (1 - c.F) / (30 - 1)).mean())
    out["var_true_F"] = vF - s2e
    out["reliability_all"] = (vF - s2e) / vF if vF > 0 else np.nan
    # only defined when the estimated true between-unit variance is a non-trivial part of Var F
    out["blomqvist"] = ((out["naive"] * vF + s2e) / (vF - s2e)) if (vF - s2e) > 0.2 * vF else np.nan
    if c.F_x.notna().all():
        out["xplat"] = _slope_fe(c.D, c.F_x, g)
        xa, xx = _demean(c.F, g), _demean(c.F_x, g)
        vx = float((xx ** 2).mean())
        out["lambda_x"] = float((xa * xx).mean()) / vx if vx > 0 else np.nan
        out["xplat_disatt"] = out["xplat"] / out["lambda_x"] if out["lambda_x"] > 0.1 else np.nan
    else:
        out["xplat"] = out["lambda_x"] = out["xplat_disatt"] = np.nan
    out["split_disatt"] = out["split"] / out["lambda_half"] if out["lambda_half"] > 0.1 else np.nan
    return out


def seed_clusters(seeds):
    seeds = np.asarray(seeds)
    return [np.flatnonzero(seeds == v) for v in np.unique(seeds)]


def boot_cell(c, keys, B=B_BOOT):
    """Cluster bootstrap over evaluation seeds: units with the same seed share their 30 maps (or the
    E1 layout) across nets, so the seed (all nets' units of it) is the resampling cluster."""
    clusters = seed_clusters(c.seed.values)
    res = {k: [] for k in keys}
    for _ in range(B):
        ix = np.concatenate([clusters[j] for j in RNG.integers(0, len(clusters), len(clusters))])
        cb = c.iloc[ix].reset_index(drop=True)
        e = cell_estimates(cb)
        for k in keys:
            res[k].append(e[k])
    return {k: (np.nanpercentile(v, 2.5), np.nanpercentile(v, 97.5)) for k, v in res.items()}


def mixed_cell(c):
    """D25-literal per cell: Delta^h ~ F^other + (1|net), averaged over the two half assignments."""
    ests, ses, how = [], [], "MixedLM"
    for y, x in [("D_even", "F_odd"), ("D_odd", "F_even")]:
        d = c[[y, x, "net"]].rename(columns={y: "y", x: "x"})
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                m = smf.mixedlm("y ~ x", d, groups="net").fit(reml=True)
                if not np.isfinite(m.bse["x"]):
                    raise ValueError
                ests.append(m.params["x"]); ses.append(m.bse["x"])
            except Exception:
                m = smf.ols("y ~ x + C(net)", d).fit()
                ests.append(m.params["x"]); ses.append(m.bse["x"]); how = "OLS+net FE (MixedLM failed)"
    b, se = float(np.mean(ests)), float(np.mean(ses))
    return b, (b - 1.96 * se, b + 1.96 * se), how


# --------------------------------------------------------------------------- pooled model per rule
def pooled(u, rule, platform, families=None, tag=""):
    """Pooled model per rule. Three-level split of the (other-half) frozen regressor:
    Fw = unit - cell mean (cell = condition x net), Fn = cell mean - condition mean (net within
    condition), Fc = condition mean; random intercepts for net and condition (variance components).
    Fc's coefficient is the between-condition (P1 -> P2-type) headroom slope, tested against the
    condition random effect. Both half assignments are fitted and averaged."""
    d0 = u[(u.rule == rule) & (u.platform == platform)].copy()
    if families is not None:
        d0 = d0[d0.family.isin(families)]
    if d0.cond.nunique() < 2:
        return None
    d0["cell"] = d0.cond + "|" + d0.net
    res = {}
    for name, three in [("levels", True), ("d25_literal", False)]:
        coefs = {}
        for y, x in [("D_even", "F_odd"), ("D_odd", "F_even")]:
            d = d0.copy()
            d["y"] = d[y]
            cellm = d.groupby("cell")[x].transform("mean")
            condm = d.groupby("cond")[x].transform("mean")
            d["Fw"], d["Fn"], d["Fc"], d["Fx"] = d[x] - cellm, cellm - condm, condm, d[x]
            d["one"] = 1
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                if three:
                    vc = {"cond": "0 + C(cond)"}
                    if d.net.nunique() > 1:
                        vc["net"] = "0 + C(net)"
                    m = smf.mixedlm("y ~ Fw + Fn + Fc", d, groups="one", vc_formula=vc).fit(reml=True)
                    ks = ["Fw", "Fn", "Fc"]
                else:
                    m = smf.mixedlm("y ~ Fx", d, groups="net").fit(reml=True)
                    ks = ["Fx"]
            for k in ks:
                coefs.setdefault(k, []).append((m.params[k], m.bse[k]))
        for k, v in coefs.items():
            bb = float(np.mean([q for q, _ in v])); se = float(np.mean([q for _, q in v]))
            res[f"{name}:{k}"] = (bb, bb - 1.96 * se, bb + 1.96 * se)
    # transparent condition-level OLS: condition mean Delta(even) on condition mean F(odd) (+ swap)
    from scipy import stats
    cm = d0.groupby("cond").agg(Fo=("F_odd", "mean"), Fe=("F_even", "mean"),
                                De=("D_even", "mean"), Do=("D_odd", "mean"))
    if len(cm) >= 3:
        sl = []
        for yy, xx in [("De", "Fo"), ("Do", "Fe")]:
            r = stats.linregress(cm[xx], cm[yy]); sl.append((r.slope, r.stderr))
        bb = np.mean([q for q, _ in sl]); se = np.mean([q for _, q in sl])
        tq = stats.t.ppf(0.975, len(cm) - 2)
        res["condition_OLS:F"] = (float(bb), float(bb - tq * se), float(bb + tq * se))
    # naive pooled for contrast (RTM-biased)
    d = d0.copy()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = smf.mixedlm("D ~ F", d, groups="net").fit(reml=True)
    res["naive:F"] = (float(m.params["F"]), float(m.conf_int().loc["F", 0]), float(m.conf_int().loc["F", 1]))
    res["n_units"] = int(len(d0)); res["n_cond"] = int(d0.cond.nunique()); res["n_nets"] = int(d0.net.nunique())
    res["conditions"] = sorted(d0.cond.unique().tolist())
    return res


def condition_means(u):
    """Condition x rule means (split-consistent: x = F(odd), y = Delta(even) and vice versa, averaged)."""
    g = u.groupby(["platform", "rule", "cond"])
    return pd.DataFrame({
        "n_units": g.size(),
        "F": g.F.mean(), "D": g.D.mean(),
        "F_split": g.apply(lambda c: 0.5 * (c.F_odd.mean() + c.F_even.mean())),
    }).reset_index()


# --------------------------------------------------------------------------- R7 request: ceiling fraction
def ceiling_fraction():
    """Fraction of the offline-retrain headroom (ceiling - Frozen, PC-2, P4) each rule captures.
    ThreshAdapt / DR-frozen: PC-2, paired with the ceiling on the same units (paired bootstrap).
    e-prop / R-STDP / ThreshAdapt(PC-1): numerator from P3 (PC-1, paired with PC-1 Frozen), denominator
    from P4 (PC-2); independent bootstraps (never paired across platforms)."""
    rows = []
    for exp in ["e1", "steer_bias", "cmd_latency", "lidar_yaw"]:
        ref = P4 / "ref_pc2" / exp / f"episodes_{exp}.csv"
        new = P4 / "new" / f"p4_{exp}" / f"episodes_p4_{exp}.csv"
        F2 = unit_table(ref, "Frozen SNNv2")["all"]
        C2 = unit_table(new, "Frozen SNNv2@ceil")["all"]
        idx = F2.index.intersection(C2.index)
        gap = (C2[idx] - F2[idx])
        strata = seed_clusters([i[1] for i in idx])
        arms_pc2 = {"ThreshAdapt (PC-2, paired)": unit_table(ref, "ThreshAdapt SNNv2")["all"][idx] - F2[idx],
                    "DR-frozen (PC-2, paired)": unit_table(new, "Frozen SNNv2@DR")["all"][idx] - F2[idx]}
        P3csv = P3 / f"episodes_{exp}.csv"
        F1 = unit_table(P3csv, "Frozen SNNv2")["all"]
        arms_pc1 = {f"{r} (PC-1 P3 / PC-2 ceiling)": unit_table(P3csv, a)["all"][F1.index] - F1
                    for r, a in [("e-prop", "e-prop SNNv2"), ("R-STDP", "R-STDP SNNv2"),
                                 ("ThreshAdapt", "ThreshAdapt SNNv2")]}
        g = gap.values
        for name, d in {**arms_pc2, **arms_pc1}.items():
            paired = "paired" in name
            dv = d.values
            dstr = seed_clusters([i[1] for i in d.index])
            fr = []
            for _ in range(B_BOOT):
                ig = np.concatenate([strata[j] for j in RNG.integers(0, len(strata), len(strata))])
                idd = ig if paired else np.concatenate([dstr[j] for j in RNG.integers(0, len(dstr), len(dstr))])
                fr.append(dv[idd].mean() / g[ig].mean())
            dm, gm = dv.mean(), g.mean()
            bs = [dv[np.concatenate([dstr[j] for j in RNG.integers(0, len(dstr), len(dstr))])].mean() for _ in range(B_BOOT)]
            rows.append(dict(shift=exp, arm=name, delta=100 * dm,
                             delta_lo=100 * np.percentile(bs, 2.5), delta_hi=100 * np.percentile(bs, 97.5),
                             gap=100 * gm, frac=dm / gm,
                             frac_lo=np.percentile(fr, 2.5), frac_hi=np.percentile(fr, 97.5),
                             n_units=len(dv)))
        bs = [g[np.concatenate([strata[j] for j in RNG.integers(0, len(strata), len(strata))])].mean() for _ in range(B_BOOT)]
        rows.append(dict(shift=exp, arm="ceiling (PC-2, paired)", delta=100 * g.mean(),
                         delta_lo=100 * np.percentile(bs, 2.5), delta_hi=100 * np.percentile(bs, 97.5),
                         gap=100 * g.mean(), frac=1.0, frac_lo=np.nan, frac_hi=np.nan, n_units=len(g)))
    return pd.DataFrame(rows)


def offline_headroom_regression():
    """Exploratory: does the per-unit OFFLINE headroom H_u = ceiling_u - Frozen_u (PC-2) predict Delta_u?
    ThreshAdapt PC-2: split halves (H from odd, Delta from even and vice versa).
    e-prop / R-STDP / ThreshAdapt PC-1: Delta (PC-1, all eps) ~ H (PC-2, all eps) -- independent noise."""
    rows = []
    for exp in ["e1", "steer_bias", "cmd_latency", "lidar_yaw"]:
        ref = P4 / "ref_pc2" / exp / f"episodes_{exp}.csv"
        new = P4 / "new" / f"p4_{exp}" / f"episodes_p4_{exp}.csv"
        F2, C2, T2 = unit_table(ref, "Frozen SNNv2"), unit_table(new, "Frozen SNNv2@ceil"), unit_table(ref, "ThreshAdapt SNNv2")
        idx = F2.index.intersection(C2.index).intersection(T2.index)
        H = pd.DataFrame({h: C2.loc[idx, h] - F2.loc[idx, h] for h in ["all", "even", "odd"]})
        D = pd.DataFrame({h: T2.loc[idx, h] - F2.loc[idx, h] for h in ["all", "even", "odd"]})
        net = pd.Series([f"V2{i[0]}" for i in idx], index=idx)
        jobs = {"ThreshAdapt (PC-2, split)": (D, H, True)}
        P3csv = P3 / f"episodes_{exp}.csv"
        F1 = unit_table(P3csv, "Frozen SNNv2")
        for r, a in [("e-prop", "e-prop SNNv2"), ("R-STDP", "R-STDP SNNv2"), ("ThreshAdapt", "ThreshAdapt SNNv2")]:
            Pp = unit_table(P3csv, a)
            jobs[f"{r} (PC-1 Delta ~ PC-2 H)"] = (pd.DataFrame({"all": Pp.loc[idx, "all"] - F1.loc[idx, "all"]}), H, False)

        def est(D_, H_, split, ix):
            g = net.iloc[ix].reset_index(drop=True)
            if split:
                a = _slope_fe(D_["even"].iloc[ix].reset_index(drop=True), H_["odd"].iloc[ix].reset_index(drop=True), g)
                b = _slope_fe(D_["odd"].iloc[ix].reset_index(drop=True), H_["even"].iloc[ix].reset_index(drop=True), g)
                return 0.5 * (a + b)
            return _slope_fe(D_["all"].iloc[ix].reset_index(drop=True), H_["all"].iloc[ix].reset_index(drop=True), g)

        strata = seed_clusters([i[1] for i in idx])
        for name, (D_, H_, split) in jobs.items():
            b0 = est(D_, H_, split, np.arange(len(idx)))
            bs = [est(D_, H_, split, np.concatenate([strata[j] for j in RNG.integers(0, len(strata), len(strata))]))
                  for _ in range(B_BOOT)]
            rows.append(dict(shift=exp, arm=name, slope=b0, lo=np.nanpercentile(bs, 2.5),
                             hi=np.nanpercentile(bs, 97.5), n_units=len(idx)))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- main
def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0
    for r, i in enumerate(o):
        run = max(run, min(1, (m - r) * p[i])); adj[i] = run
    return adj


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    u = build_units()
    u.to_csv(OUT / "units.csv", index=False)

    # ---- provenance counts
    prov = u.groupby(["platform", "archive", "cond", "rule"]).agg(
        units=("seed", "size"), nets=("net", "nunique"), F=("F", "mean"), D=("D", "mean")).reset_index()
    prov.to_csv(OUT / "provenance_counts.csv", index=False)

    # ---- per-cell table
    keys = ["naive", "split", "blomqvist", "xplat", "lambda_half", "split_disatt", "xplat_disatt"]
    rows = []
    for (plat, rule, cond), c in u.groupby(["platform", "rule", "cond"], sort=False):
        c = c.reset_index(drop=True)
        e = cell_estimates(c)
        ci = boot_cell(c, keys)
        mb, mci, how = mixed_cell(c)
        r = dict(platform=plat, rule=rule, cond=cond, n_units=len(c), F=c.F.mean(), D=c.D.mean(),
                 mixed_split=mb, mixed_lo=mci[0], mixed_hi=mci[1], mixed_how=how,
                 var_true_F=e["var_true_F"], reliability_all=e["reliability_all"], lambda_x=e["lambda_x"])
        for k in keys:
            r[k] = e[k]; r[k + "_lo"], r[k + "_hi"] = ci[k]
        # bootstrap p for split slope != 0 (two-sided, percentile inversion approx via normal)
        se = (r["split_hi"] - r["split_lo"]) / (2 * 1.96)
        from scipy import stats
        r["split_p"] = float(2 * stats.norm.sf(abs(r["split"]) / se)) if se > 0 else np.nan
        rows.append(r)
    cells = pd.DataFrame(rows)
    cells["split_p_holm_in_rule"] = np.nan
    for (plat, rule), idx in cells.groupby(["platform", "rule"]).groups.items():
        cells.loc[idx, "split_p_holm_in_rule"] = holm(cells.loc[idx, "split_p"].values)
    cells.to_csv(OUT / "cell_slopes.csv", index=False)

    # ---- pooled models
    pooled_res = {}
    for plat in ["PC-1", "PC-2"]:
        for rule in ["e-prop", "R-STDP", "ThreshAdapt"]:
            r = pooled(u, rule, plat)
            if r is not None:
                pooled_res[f"{plat}|{rule}"] = r
    # exploratory: e-prop / R-STDP within one net family (removes the P1-net vs SNN v2 confound)
    for rule in ["e-prop", "R-STDP"]:
        for fam in ["P1", "V2"]:
            r = pooled(u, rule, "PC-1", families=[fam])
            if r is not None:
                pooled_res[f"PC-1|{rule}|{fam} nets only"] = r
    (OUT / "pooled_models.json").write_text(json.dumps(pooled_res, indent=1))

    # ---- RTM demonstration by simulation (null: Delta constant, true F varies between units)
    sim = []
    for _ in range(500):
        n_u = 120
        p = np.clip(RNG.normal(0.5, 0.05, n_u), 0.01, 0.99)
        fy = RNG.binomial(1, p[:, None], (n_u, 30)); py = RNG.binomial(1, np.clip(p + 0.03, 0, 1)[:, None], (n_u, 30))
        F, P = fy.mean(1), py.mean(1)
        Fe, Fo, Pe, Po = fy[:, ::2].mean(1), fy[:, 1::2].mean(1), py[:, ::2].mean(1), py[:, 1::2].mean(1)
        g = pd.Series(np.zeros(n_u))
        naive = _slope_fe(pd.Series(P - F), pd.Series(F), g)
        split = 0.5 * (_slope_fe(pd.Series(Pe - Fe), pd.Series(Fo), g) + _slope_fe(pd.Series(Po - Fo), pd.Series(Fe), g))
        vF = F.var(ddof=1); s2e = (F * (1 - F) / 29).mean()
        blq = (naive * vF + s2e) / (vF - s2e) if vF - s2e > 1e-4 else np.nan
        sim.append((naive, split, blq))
    sim = np.array(sim)
    sim_summary = {k: dict(mean=float(np.nanmean(sim[:, i])), sd=float(np.nanstd(sim[:, i])))
                   for i, k in enumerate(["naive", "split", "blomqvist"])}
    (OUT / "rtm_null_simulation.json").write_text(json.dumps(
        {"setup": "120 units, true frozen p ~ N(0.5, 0.05), plastic = p + 0.03 (true slope 0), 30 Bernoulli eps, 500 reps",
         **sim_summary}, indent=1))

    # ---- R7 request: ceiling fraction + offline headroom regression
    cf = ceiling_fraction(); cf.to_csv(OUT / "ceiling_fraction.csv", index=False)
    oh = offline_headroom_regression(); oh.to_csv(OUT / "offline_headroom_regression.csv", index=False)

    cm = condition_means(u); cm.to_csv(OUT / "condition_means.csv", index=False)
    print(prov.to_string())
    print(cells[["platform", "rule", "cond", "n_units", "F", "D", "naive", "split", "split_lo", "split_hi",
                 "blomqvist", "xplat", "xplat_lo", "xplat_hi", "lambda_half", "lambda_x", "mixed_split",
                 "split_p_holm_in_rule"]].round(3).to_string())
    print(json.dumps(pooled_res, indent=1))
    print(json.dumps(sim_summary, indent=1))
    print(cf.round(3).to_string()); print(oh.round(3).to_string())


if __name__ == "__main__":
    main()
