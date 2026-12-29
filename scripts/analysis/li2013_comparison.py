#!/usr/bin/env python3
"""Comparison of the v3 Survey cubes with Li et al. (2013, Icarus 226, 1252), tests A and B.

Fit logic, control comparison, multistart and floor come from ``refit_hapke_regions.py``
(imported, not copied). CV_trend / CV_other is the formula of ``fit_metrics`` in
``notebooks/hapke_helpers.py`` (10-deg incidence groups, ``inc // 10``); that file runs
notebook imports at load time, so the formula is restated here and the control compares its
result with the values the notebooks printed.

TEST A, theta_bar fixed (B0 = 1.03, h = 0.04, Hapke-2002 H-function as in every notebook fit)
  1. Control: the free Case 1 fit (statistical, floor) must reproduce results/
     hapke_case_regions.csv under the rules of refit_hapke_regions.compare; any flag stops the
     run (exit 3) before a fixed fit is made.
  2. theta_bar fixed at each value of THETA_PROFILE (17.5 = Li's Case 1), w and g free. The
     Weighting objects are built once per region: the floor is the one of the FREE statistical
     fit, and the same objects go into every fit (weights_sha256 is recorded per row).
  chi2 = 2 cost = sum((resid x weight)^2). With statistical weights sigma is std/sqrt(n) of up to
  millions of pixels, so chi2_nu ~ 2e4 and delta chi2 is not a likelihood ratio; the ratio
  chi2 / chi2_free and delta chi2 / chi2_nu_free are given beside it.

TEST B, no fit: I/F predicted with LI2013 (their Table 2, clear filter).
  Li et al. used the isotropic multiple-scattering form (their Section 6.1), so h_function =
  "isotropic" is the prediction with their model; "hapke2002" (this pipeline's default) is a
  sensitivity row only.
  Scale factor (fixed in advance): the one s that minimises sum((obs - s pred)^2) over bins,
  unweighted like Li's fits. Rule: the radiometry agrees if |s - 1| <= 0.05. scale_pix and
  scale_stat (same formula, squared residuals weighted by n_pixels and by n_pixels/std^2) were
  added after the review as information; the rule does not use them.

Ratios are observed/model per bin; group means are the mean of the per-bin ratios, unweighted
and weighted by n_pixels. Angle groups are lower-edge inclusive.

Usage (compute node only, via scripts/submit/submit_li2013_comparison.sh):
  li2013_comparison.py region --region 50 --cube <cube> --notebook-csv <csv> --outdir <dir>
  li2013_comparison.py combine --partdir <dir> --results results
  li2013_comparison.py report --results results     (li2013_comparison.md from the three CSVs)
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import os
import socket
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import refit_hapke_regions as rr  # noqa: E402

REGIONS = (50, 60, 70, 80)
THETA_LI = 17.5
THETA_PROFILE = (0.1, 5.0, 10.0, 15.0, 17.5, 20.0, 22.5, 25.0, 27.5, 30.0)
WEIGHTINGS = ("floor", "statistical")
MAX_IE_EDGES = (0.0, 30.0, 50.0, 65.0, 80.0)
RULE_TOL = 0.05

# Li et al. (2013) Table 2, disk-resolved, clear filter; theta_bar in degrees.
LI2013 = {
    "li_case1": {"w": 0.511, "g": -0.294, "theta_bar": 17.5, "B0": 1.03, "h": 0.04},
    "li_case3": {"w": 0.491, "g": -0.233, "theta_bar": 18.3, "B0": 1.66, "h": 0.076},
}
H_FUNCTIONS = {"isotropic": True, "hapke2002": False}   # value: HapkeModel.isotropic_h

OUTPUTS = {"fixed_theta": "li2013_fixed_theta.csv",
           "residuals": "li2013_residuals_by_angle.csv",
           "direct": "li2013_direct_comparison.csv"}


# ---------------------------------------------------------------- shared formulas

def fixed_case(theta: float) -> str:
    return f"case1_theta{theta:g}"


def cases_with_fixed_theta() -> dict:
    """refit_hapke_regions.CASES plus one case per fixed theta_bar (w, g free)."""
    fixed, bounds = rr.CASES["case1"]
    out = dict(rr.CASES)
    for t in THETA_PROFILE:
        out[fixed_case(t)] = (dict(fixed, theta_bar=t),
                              {p: bounds[p] for p in bounds if p != "theta_bar"})
    return out


def cv_split(resid, obs, inc_deg, bin_deg: float = 10) -> tuple[float, float]:
    """(CV_trend, CV_other) in percent; hapke_helpers.fit_metrics."""
    ibin = (inc_deg // bin_deg).astype(int)
    trend = np.zeros_like(resid)
    for b in np.unique(ibin):
        sel = ibin == b
        trend[sel] = resid[sel].mean()
    other = resid - trend
    return (float(100 * np.sqrt(np.mean(trend ** 2)) / obs.mean()),
            float(100 * np.sqrt(np.mean(other ** 2)) / obs.mean()))


def metrics(obs, pred, inc_deg) -> dict:
    resid = obs - pred
    trend, other = cv_split(resid, obs, inc_deg)
    return {"cv_rmse_pct": float(100 * np.sqrt(np.mean(resid ** 2)) / obs.mean()),
            "frms_pct": float(100 * np.sqrt(np.mean((resid / obs) ** 2))),
            "cv_trend_pct": trend, "cv_other_pct": other}


def weighted_median(x, w) -> float:
    """Smallest x whose cumulative weight reaches half of the total."""
    o = np.argsort(x)
    c = np.cumsum(np.asarray(w, dtype=float)[o])
    return float(np.asarray(x)[o][np.searchsorted(c, 0.5 * c[-1])])


def ratio_stats(ratio, n) -> dict:
    n = np.asarray(n, dtype=float)
    mw = float(np.sum(n * ratio) / n.sum())
    return {"ratio_mean": float(ratio.mean()), "ratio_median": float(np.median(ratio)),
            "ratio_std": float(ratio.std()),
            "ratio_mean_pix": mw, "ratio_median_pix": weighted_median(ratio, n),
            "ratio_std_pix": float(np.sqrt(np.sum(n * (ratio - mw) ** 2) / n.sum()))}


def best_scale(obs, pred, w=1.0) -> float:
    """s minimising sum(w (obs - s pred)^2)."""
    return float(np.sum(w * obs * pred) / np.sum(w * pred ** 2))


def angle_groups(ratio, n, inc, emi, pha) -> list[dict]:
    """Mean observed/model per 10-deg group of i, e, phase and per MAX_IE_EDGES group."""
    ten = tuple(np.arange(0.0, 181.0, 10.0))
    rows = []
    for axis, x, edges in (("incidence", inc, ten), ("emission", emi, ten),
                           ("phase", pha, ten), ("max_ie", np.maximum(inc, emi), MAX_IE_EDGES)):
        seen = 0
        for lo, hi in zip(edges[:-1], edges[1:]):
            s = (x >= lo) & (x < hi)
            if not s.any():
                continue
            seen += int(s.sum())
            st = ratio_stats(ratio[s], n[s])
            rows.append({"axis": axis, "lo_deg": lo, "hi_deg": hi, "n_bins": int(s.sum()),
                         "n_pixels": int(n[s].sum()), "mean_obs_over_model": st["ratio_mean"],
                         "std_obs_over_model": st["ratio_std"],
                         "mean_obs_over_model_pix": st["ratio_mean_pix"]})
        if seen != len(x):
            raise ValueError(f"{axis}: {len(x) - seen} bins outside the groups")
    return rows


def li_predict(geom, case: str, h_function: str) -> np.ndarray:
    m = rr.HapkeModel(enable_shoe=True, enable_roughness=True,
                      fixed_parameters=dict(LI2013[case]),
                      isotropic_h=H_FUNCTIONS[h_function])
    return m._reflectance_numpy(geom)


def direct_row(obs, pred, n, std, inc_deg) -> dict:
    s = best_scale(obs, pred)
    a, b = metrics(obs, pred, inc_deg), metrics(obs, s * pred, inc_deg)
    return dict(ratio_stats(obs / pred, n),
                cv_rmse_pct=a["cv_rmse_pct"], frms_pct=a["frms_pct"],
                scale=s, cv_rmse_scaled_pct=b["cv_rmse_pct"], frms_scaled_pct=b["frms_pct"],
                cv_trend_scaled_pct=b["cv_trend_pct"], cv_other_scaled_pct=b["cv_other_pct"],
                rule_scale_within_5pct=bool(abs(s - 1.0) <= RULE_TOL),
                scale_pix=best_scale(obs, pred, n), scale_stat=best_scale(obs, pred, n / std ** 2))


# ---------------------------------------------------------------- one region

def _worker_init(cube: str, cases: dict) -> None:
    rr.CASES.update(cases)
    rr._init(cube)


def build_weights(df, floor=None) -> dict:
    stat = rr.Weighting.statistical(df["n_pixels"].to_numpy(), df["std_iof"].to_numpy())
    return {"statistical": stat} if floor is None else {
        "statistical": stat, "floor": stat.with_systematic_floor(floor=floor)}


def run_region(region: int, cube: str, nb_rows: dict, workers: int, common: dict) -> dict:
    """All rows of one region; raises ControlFailed if the free fit does not reproduce."""
    cases = cases_with_fixed_theta()
    _worker_init(cube, cases)
    df = pd.read_parquet(cube)
    geom, obs = rr._G["geom"], rr._G["obs"]
    n = df["n_pixels"].to_numpy()
    inc = np.rad2deg(geom.incidence)        # CV_trend / CV_other: as hapke_helpers does it
    # Angle groups: the cube's own degrees (deg -> rad -> deg moves 60 to 59.99...).
    ang = [df[c].to_numpy() for c in ("mean_incidence", "mean_emission", "mean_phase")]
    fits, control = [], []
    with ProcessPoolExecutor(max_workers=workers, initializer=_worker_init,
                             initargs=(cube, cases)) as pool:
        free = {"statistical": rr.multistart(pool, "case1", build_weights(df)["statistical"])}
        floor = float(rr.Weighting.derive_systematic_floor(
            residuals=obs - rr.predict("case1", free["statistical"]["fitted"]),
            group_by=df["mean_incidence"].to_numpy(), n_bins=rr.FLOOR_BINS))
        weights = build_weights(df, floor)          # the only weights used below
        free["floor"] = rr.multistart(pool, "case1", weights["floor"])

        for wname, r in free.items():
            vals = {"n_bins": float(len(obs))}
            for p in ("w", "g", "theta_bar"):
                vals[p], vals[f"{p}_err"] = r["fitted"][p], r["errors"][p]
            vals.update(chi2_nu=r["chi2_nu"], cost=r["objective"],
                        **metrics(obs, rr.predict("case1", r["fitted"]), inc))
            if wname == "floor":
                vals["systematic_floor_iof"] = floor
            control += rr.compare(region, "case1", wname, vals, nb_rows[("case1", wname)], common)
        bad = [c for c in control if c["flag"] or c["notebook_value"] == ""]
        if bad:
            raise ControlFailed(control, bad)

        results = {}
        for wname in WEIGHTINGS:
            results[(wname, None)] = ("case1", free[wname])
            for t in THETA_PROFILE:
                c = fixed_case(t)
                results[(wname, t)] = (c, rr.multistart(pool, c, weights[wname]))

    residuals = []
    for (wname, t), (case, r) in results.items():
        model = rr._model(case)
        model.parameters.update(r["fitted"])
        if t is not None and ("theta_bar" in r["fitted"] or model.parameters["theta_bar"] != t):
            raise RuntimeError(f"theta_bar did not stay fixed at {t}")
        pred = model._reflectance_numpy(geom)
        chi2, chi2_free = 2 * r["objective"], 2 * free[wname]["objective"]
        k = len(r["fitted"])
        fits.append(dict(
            region=region, weighting=wname, theta_mode="free" if t is None else "fixed",
            theta_bar=model.parameters["theta_bar"],
            theta_bar_err=r["errors"].get("theta_bar", ""),
            w=r["fitted"]["w"], w_err=r["errors"]["w"], g=r["fitted"]["g"],
            g_err=r["errors"]["g"], B0=model.parameters["B0"], h=model.parameters["h"],
            n_bins=len(obs), k=k, **metrics(obs, pred, inc), chi2=chi2,
            delta_chi2=chi2 - chi2_free, chi2_over_free=chi2 / chi2_free,
            delta_chi2_over_chi2nu_free=(chi2 - chi2_free) / free[wname]["chi2_nu"],
            chi2_nu=r["chi2_nu"], at_limit=",".join(p for p, v in r["edges"].items() if v),
            systematic_floor_iof=floor if wname == "floor" else "",
            weights_sha256=hashlib.sha256(weights[wname].values.tobytes()).hexdigest(),
            **common))
        if t in (None, THETA_LI):
            residuals += [dict(test="A", region=region, model=case if t else "case1_free",
                               weighting=wname, h_function="hapke2002", **g, **common)
                          for g in angle_groups(obs / pred, n, *ang)]

    direct = []
    for case in LI2013:
        for hf in H_FUNCTIONS:
            pred = li_predict(geom, case, hf)
            direct.append(dict(region=region, model=case, h_function=hf, **LI2013[case],
                               n_bins=len(obs), n_pixels=int(n.sum()), phase_min_deg=ang[2].min(),
                               phase_max_deg=ang[2].max(), **direct_row(obs, pred, n, df["std_iof"].to_numpy(), inc),
                               **common))
            residuals += [dict(test="B", region=region, model=case, weighting="none (no fit)",
                               h_function=hf, **g, **common)
                          for g in angle_groups(obs / pred, n, *ang)]
    return {"control": control, "fixed_theta": fits, "residuals": residuals, "direct": direct}


class ControlFailed(RuntimeError):
    def __init__(self, control, bad):
        super().__init__(f"{len(bad)} control values do not reproduce the notebook CSV")
        self.control, self.bad = control, bad


# ---------------------------------------------------------------- command line

def write_new(path: Path, rows: list[dict]) -> None:
    """Write a CSV; an existing file is an error (nothing is ever overwritten)."""
    with open(path, "x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def _commit() -> str:
    def git(*a):
        return subprocess.run(["git", "-C", str(rr.REPO), *a], capture_output=True, text=True,
                              check=True).stdout.strip()
    dirty = git("status", "--porcelain", "--", "src", "scripts/analysis")
    return git("rev-parse", "HEAD") + ("+dirty" if dirty else "")


def cmd_region(a) -> int:
    host = socket.gethostname()
    if host.startswith("login"):
        print(f"refusing to run on the login node ({host})", file=sys.stderr)
        return 2
    cube = Path(a.cube).resolve()
    if f"_i{a.region}_e{a.region}_grv221108_v3_nocut" not in cube.name:
        print(f"{cube.name} is not the v3 nocut cube of region {a.region}", file=sys.stderr)
        return 1
    with open(a.notebook_csv, newline="") as f:
        nb = {(r["case"], r["weighting"]): r for r in csv.DictReader(f)
              if r["geometry"] == "v3_grv221108" and r["dark_cut"] == "nocut"
              and Path(r["cube_path"]).name == cube.name}
    common = {"cube": cube.name, "cube_sha256": hashlib.sha256(cube.read_bytes()).hexdigest(),
              "code_commit": _commit(), "host": host,
              "run_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}
    out = Path(a.outdir)
    out.mkdir(parents=True, exist_ok=True)
    try:
        res = run_region(a.region, str(cube), nb, a.workers, common)
    except ControlFailed as exc:
        write_new(out / f"region_{a.region}_control_FAILED.csv", exc.control)
        print(f"STOP: {exc}", file=sys.stderr)
        for r in exc.bad:
            print("FLAG", r["weighting"], r["quantity"], r["notebook_value"], r["refit_value"],
                  r["flag"] or "no notebook value", file=sys.stderr)
        return 3
    for name, rows in res.items():
        write_new(out / f"region_{a.region}_{name}.csv", rows)
    print(f"region {a.region}: control {len(res['control'])} values, 0 flagged; "
          + ", ".join(f"{k} {len(v)}" for k, v in res.items()))
    return 0


def cmd_combine(a) -> int:
    targets = {k: Path(a.results) / v for k, v in OUTPUTS.items()}
    exists = [str(p) for p in targets.values() if p.exists()]
    if exists:
        print(f"refusing to overwrite {exists}", file=sys.stderr)
        return 1
    for name, target in targets.items():
        rows = []
        for r in REGIONS:
            with open(Path(a.partdir) / f"region_{r}_{name}.csv", newline="") as f:
                rows += list(csv.DictReader(f))
        write_new(target, rows)
        print(f"{target}: {len(rows)} rows")
    return 0


# Published clear-filter values that do not use Li et al.: effective solar flux 1.347 W m-2 nm-1
# x effective width 682 nm (Schroeder et al. 2014, arXiv:1701.09027, p. 7).
F_SOLAR, F_SOLAR_SCHROEDER = 892.0, 1.347 * 682.0


def _table(head: list[str], rows: list[list]) -> list[str]:
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head),
            *("| " + " | ".join(str(c) for c in r) + " |" for r in rows), ""]


def _span(x, fmt: str) -> str:
    return f"{min(x):{fmt}} to {max(x):{fmt}}"


def _outside(x) -> int:
    return int(((x - 1).abs() > RULE_TOL).sum())


def report(results: Path) -> str:
    t, r, d = (pd.read_csv(results / OUTPUTS[k]) for k in ("fixed_theta", "residuals", "direct"))
    free = t[t.theta_mode == "free"].set_index(["weighting", "region"])
    f175 = t[(t.theta_mode == "fixed") & (t.theta_bar == THETA_LI)].set_index(
        ["weighting", "region"])
    iso = d[d.h_function == "isotropic"].set_index(["model", "region"])
    commits = sorted(set(t.code_commit) | set(r.code_commit) | set(d.code_commit))
    L = ["# Comparison with Li et al. (2013): tests A and B", "",
         "Generated by `scripts/analysis/li2013_comparison.py report` from the three "
         "`li2013_*.csv` files beside it; do not edit. Fits and predictions at commit "
         + ", ".join(f"`{c[:7]}`" for c in commits) + ".", "",
         "Data: the four v3 nocut cubes (icq0256, i,e < 50/60/70/80, phase "
         f"{d.phase_min_deg.min():.1f}-{d.phase_max_deg.max():.1f} deg). B0 = 1.03, h = 0.04 "
         "fixed in test A. Li et al. (2013, Icarus 226, 1252; arXiv:1310.4165) Table 2, clear "
         "filter: Case 1 w 0.511, g -0.294, theta_bar 17.5, B0 1.03, h 0.04; Case 3 w 0.491, "
         "g -0.233, theta_bar 18.3, B0 1.66, h 0.076.", "",
         "## Test A: theta_bar fixed", "",
         "Control: the free Case 1 fits (floor, statistical, four regions) reproduce "
         "`hapke_case_regions.csv` with no flag. Within a region and weighting every fit uses "
         "the same weights; the floor is the one of the free fit.", ""]
    for wname in WEIGHTINGS:
        rows = []
        for reg in REGIONS:
            for lab, x in (("free", free.loc[(wname, reg)]), ("fixed", f175.loc[(wname, reg)])):
                tb = (f"{x.theta_bar:.2f} +- {x.theta_bar_err:.2f}" if lab == "free"
                      else f"{x.theta_bar:g} (fixed)")
                rows.append([f"< {reg}", tb, f"{x.w:.4f} +- {x.w_err:.4f}",
                             f"{x.g:.4f} +- {x.g_err:.4f}", f"{x.cv_rmse_pct:.3f}",
                             f"{x.frms_pct:.3f}", f"{x.cv_trend_pct:.3f}",
                             f"{x.cv_other_pct:.3f}", f"{x.chi2:.4g}",
                             "" if lab == "free" else
                             f"{x.delta_chi2:.4g} (x {x.chi2_over_free:.3f})"])
        L += [f"**{wname} weighting**", "",
              *_table(["i,e", "theta_bar (deg)", "w", "g", "CV-RMSE %", "fRMS %", "CV_trend %",
                       "CV_other %", "chi2", "chi2 - free (ratio)"], rows)]
    prof = t[t.theta_mode == "fixed"].set_index(["weighting", "region", "theta_bar"]).sort_index()
    L += ["**Profile: chi2 / chi2 of the free fit** (w, g and all metrics per step are in "
          "`li2013_fixed_theta.csv`)", "",
          *_table(["theta_bar"] + [f"{w} < {reg}" for w in WEIGHTINGS for reg in REGIONS],
                  [[f"{th:g}"] + [f"{prof.loc[(w, reg, th)].chi2_over_free:.3f}"
                                  for w in WEIGHTINGS for reg in REGIONS]
                   for th in THETA_PROFILE])]

    def cell(reg, axis, lo, model, wname, hf):
        q = r[(r.region == reg) & (r.axis == axis) & (r.lo_deg == lo) & (r.model == model)
              & (r.weighting == wname) & (r.h_function == hf)]
        return f"{q.mean_obs_over_model.iloc[0]:.3f}"

    cols = [("free, floor", "case1_free", "floor", "hapke2002"),
            ("17.5, floor", "case1_theta17.5", "floor", "hapke2002"),
            ("free, stat.", "case1_free", "statistical", "hapke2002"),
            ("17.5, stat.", "case1_theta17.5", "statistical", "hapke2002"),
            ("Li Case 1", "li_case1", "none (no fit)", "isotropic"),
            ("Li Case 3", "li_case3", "none (no fit)", "isotropic")]
    names = {"max_ie": "max(i,e)", "incidence": "i", "emission": "e", "phase": "phase"}

    def group_rows(reg, axis):
        q = r[(r.region == reg) & (r.axis == axis) & (r.model == "case1_free")
              & (r.weighting == "floor")]
        return [[f"< {reg}", f"{names[axis]} {x.lo_deg:g}-{x.hi_deg:g}", x.n_bins]
                + [cell(reg, axis, x.lo_deg, *c[1:]) for c in cols] for x in q.itertuples()]

    head = ["i,e", "group (deg)", "bins"] + [c[0] for c in cols]
    L += ["## Mean observed/model by angle (tests A and B)", "",
          "Mean of the per-bin ratio, unweighted (pixel-weighted means, and i, e, phase groups "
          "for every region, are in `li2013_residuals_by_angle.csv`).", "",
          *_table(head, [x for reg in REGIONS for x in group_rows(reg, "max_ie")]),
          "10-deg groups, i,e < 80:", "",
          *_table(head, [x for ax in ("incidence", "emission", "phase")
                         for x in group_rows(80, ax)]),
          "## Test B: observed / Li prediction, no fit", "",
          "Li et al. used isotropic multiple scattering (their Section 6.1), so that H-function "
          "is used here. `h_function = hapke2002` rows in the CSV repeat it with this "
          "pipeline's default. Scale = the one factor that minimises the unweighted squared "
          "residuals; rule: within +-5 %.", ""]
    rows = []
    for case in LI2013:
        for reg in REGIONS:
            x = iso.loc[(case, reg)]
            rows.append([case, f"< {reg}", f"{x.ratio_mean:.3f}", f"{x.ratio_median:.3f}",
                         f"{x.ratio_std:.3f}", f"{x.ratio_mean_pix:.3f}",
                         f"{x.ratio_median_pix:.3f}", f"{x.ratio_std_pix:.3f}",
                         f"{x.cv_rmse_pct:.2f}", f"{x.scale:.4f}", f"{x.cv_rmse_scaled_pct:.2f}",
                         "yes" if x.rule_scale_within_5pct else "NO",
                         f"{x.scale_pix:.4f}", f"{x.scale_stat:.4f}"])
    L += _table(["Li case", "i,e", "mean", "median", "std", "mean (px)", "median (px)",
                 "std (px)", "CV-RMSE %", "scale", "CV-RMSE % scaled", "within 5 %",
                 "scale, px-weighted", "scale, 1/sigma2-weighted"], rows)
    k = F_SOLAR / F_SOLAR_SCHROEDER
    h02 = d[d.h_function == "hapke2002"]
    best = {w: ", ".join(f"{prof.loc[(w, reg)].chi2.idxmin():g}" for reg in REGIONS)
            for w in WEIGHTINGS}
    L += ["## Facts and limits", "",
          f"- theta_bar = 17.5 raises chi2 by a factor {_span(f175.loc['floor'].chi2_over_free, '.3f')} "
          f"(floor) and {_span(f175.loc['statistical'].chi2_over_free, '.3f')} (statistical). The "
          f"lowest profile step is {best['floor']} deg (floor) and {best['statistical']} deg "
          "(statistical) for i,e < 50, 60, 70, 80.",
          f"- With theta_bar = 17.5, w = {_span(f175.w, '.3f')} and g = {_span(f175.g, '.3f')} "
          "(Li Case 1: 0.511, -0.294).",
          "- chi2 is not a likelihood here: the residuals are systematic, not random. chi2_nu is "
          "about 1 for the free floor fit by construction (the floor is its own residual "
          "scatter) and "
          f"{_span(free.loc['statistical'].chi2_nu, '.2g')} for statistical weights. Li et al. give +-9 deg for theta_bar "
          "from twice the minimum chi2 (their Section 6.4, F2 filter; other filters similar). "
          f"The free theta_bar here ({_span(free.theta_bar, '.1f')}) is inside 17.5 +- 9, and the "
          "chi2 increase at 17.5 is below that factor of 2. The +- values in the tables above are "
          "formal fit errors, a different and much narrower definition.",
          f"- Radiometry rule: the scale factor is {_span(iso.scale, '.3f')} (isotropic H) and "
          f"{_span(h02.scale, '.3f')} (Hapke 2002 H); "
          f"{int(d.rule_scale_within_5pct.sum())} of {len(d)} are within +-5 %.",
          "- **The verdict depends on the weighting of the scale factor.** The brief did not name "
          "one; unweighted bins (as in Li's fits) were chosen before the run. With pixel weights "
          f"the scale is {_span(iso.scale_pix, '.3f')} ({_outside(iso.scale_pix)} of {len(iso)} "
          f"isotropic rows outside 5 %), with 1/sigma^2 weights {_span(iso.scale_stat, '.3f')} "
          f"({_outside(iso.scale_stat)} of {len(iso)} outside). The pixel-weighted mean ratio is "
          f"{_span(iso.ratio_mean_pix, '.3f')} ({_outside(iso.ratio_mean_pix)} of {len(iso)} "
          "outside).",
          "- **The rule is not an independent check of the radiometry.** The I/F of these cubes "
          "uses f_solar = 892 W m-2, which the project records as derived by an \"albedo anchor\" "
          "from Li et al. (2013) Table 2 Case 3 (ARCHITECTURE_DECISIONS.md, deleted in "
          "`f54f5bc`; CLAUDE.md says Table 2). The same note lists cross-checks of 846 "
          "(blackbody) and 930 W m-2 (ASTM E490). Agreement in the overall level is therefore partly built in. The "
          "dependence on angle is not affected by f_solar.",
          "- For orientation only: Schroeder et al. (2014, arXiv:1701.09027, p. 7) give a clear-"
          "filter solar flux of 1.347 W m-2 nm-1 and an effective width of 682 nm, which they "
          "got by matching one Vesta image to a predicted I/F of 0.184 from a scaled "
          f"ground-based spectrum. The product, {F_SOLAR_SCHROEDER:.1f} W m-2, would multiply every "
          f"I/F and scale factor by {k:.4f} (scale {_span(iso.scale * k, '.3f')}, isotropic H). "
          "That the band-integrated radiance of the 1B images corresponds to this width is an "
          "assumption, not checked.",
          "- Test A uses the Hapke (2002) H-function like all fits of this project, Li et al. the "
          "isotropic one. Li et al. fitted i,e < 80 deg and phase 7.7 to ~80 deg; the cubes reach "
          f"{d.phase_max_deg.max():.0f} deg.",
          "- These tests do not say why the free theta_bar is higher than Li's.", ""]
    return "\n".join(L)


def cmd_report(a) -> int:
    with open(Path(a.results) / "li2013_comparison.md", "x") as f:
        f.write(report(Path(a.results)))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("region")
    r.add_argument("--region", type=int, required=True, choices=REGIONS)
    r.add_argument("--cube", required=True)
    r.add_argument("--notebook-csv", required=True)
    r.add_argument("--outdir", required=True)
    r.add_argument("--workers", type=int, default=os.cpu_count())
    c = sub.add_parser("combine")
    c.add_argument("--partdir", required=True)
    c.add_argument("--results", required=True)
    p = sub.add_parser("report")
    p.add_argument("--results", required=True)
    a = ap.parse_args(argv)
    return {"region": cmd_region, "combine": cmd_combine, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
