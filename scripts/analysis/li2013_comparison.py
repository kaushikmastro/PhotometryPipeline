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
  unweighted like Li's fits. Rule: the radiometry agrees if |s - 1| <= 0.05.

Ratios are observed/model per bin; group means are the mean of the per-bin ratios, unweighted
and weighted by n_pixels. Angle groups are lower-edge inclusive.

Usage (compute node only, via scripts/submit/submit_li2013_comparison.sh):
  li2013_comparison.py region --region 50 --cube <cube> --notebook-csv <csv> --outdir <dir>
  li2013_comparison.py combine --partdir <dir> --results results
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


def best_scale(obs, pred) -> float:
    return float(np.sum(obs * pred) / np.sum(pred ** 2))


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


def direct_row(obs, pred, n, inc_deg) -> dict:
    s = best_scale(obs, pred)
    a, b = metrics(obs, pred, inc_deg), metrics(obs, s * pred, inc_deg)
    return dict(ratio_stats(obs / pred, n),
                cv_rmse_pct=a["cv_rmse_pct"], frms_pct=a["frms_pct"],
                scale=s, cv_rmse_scaled_pct=b["cv_rmse_pct"], frms_scaled_pct=b["frms_pct"],
                cv_trend_scaled_pct=b["cv_trend_pct"], cv_other_scaled_pct=b["cv_other_pct"],
                rule_scale_within_5pct=bool(abs(s - 1.0) <= RULE_TOL))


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
    inc, emi, pha = (np.rad2deg(a) for a in (geom.incidence, geom.emission, geom.phase))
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
                          for g in angle_groups(obs / pred, n, inc, emi, pha)]

    direct = []
    for case in LI2013:
        for hf in H_FUNCTIONS:
            pred = li_predict(geom, case, hf)
            direct.append(dict(region=region, model=case, h_function=hf, **LI2013[case],
                               n_bins=len(obs), n_pixels=int(n.sum()), phase_min_deg=pha.min(),
                               phase_max_deg=pha.max(), **direct_row(obs, pred, n, inc),
                               **common))
            residuals += [dict(test="B", region=region, model=case, weighting="none (no fit)",
                               h_function=hf, **g, **common)
                          for g in angle_groups(obs / pred, n, inc, emi, pha)]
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
    a = ap.parse_args(argv)
    return cmd_region(a) if a.cmd == "region" else cmd_combine(a)


if __name__ == "__main__":
    sys.exit(main())
