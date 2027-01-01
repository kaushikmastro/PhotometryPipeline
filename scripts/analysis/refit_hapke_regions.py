#!/usr/bin/env python3
"""Independent refit of the region notebooks' Hapke fits, for validation only.

Re-does, in a script and with this checkout's ``src/photometry`` only (no notebook, no
``notebooks/hapke_helpers.py``), the fits that ``notebooks/hapke_region_<X>.ipynb`` print,
and compares them with the values harvested from those notebooks into
``results/hapke_case_regions.csv``. The notebooks and that CSV are only read.

Procedure (as the notebooks' cells do it, read from their source):

- cube: the golden cube's bins; ``GeometryBatch`` from mean_incidence / mean_emission /
  mean_phase in radians; obs = mean_iof; weights ``Weighting.statistical(n_pixels,
  std_iof)``, ``robust_binned(n_pixels, iqr_iof)``, ``uniform(n_bins)``;
- cases: case1 fixes B0 = 1.03, h = 0.04; case2 fixes B0 = 1.03; case3 fixes nothing
  (w, g, theta_bar, h, B0 free); ``HapkeModel(enable_shoe=True, enable_roughness=True)``;
- multistart: 100 starts, ``np.random.default_rng(42)`` drawn fresh for each fit,
  one ``rng.uniform(lo, hi)`` per parameter in the order of the notebook's start-bounds dict;
  ``LeastSquaresFitter().fit`` from each start; the lowest objective among successful starts
  wins (first one on a tie). Starts are independent (the fitter restores the start
  parameters after each fit), so they run in parallel without changing the result;
- floor: ``Weighting.derive_systematic_floor(obs - model(statistical fit), group_by=
  mean_incidence, n_bins=10)`` of the same case, then
  ``Weighting.statistical(...).with_systematic_floor(floor)`` and a new multistart;
- CV-RMSE = 100 sqrt(mean(resid^2)) / mean(obs); fRMS = 100 sqrt(mean((resid/obs)^2)).

Output: one row per (region, case, weighting, quantity): the notebook's printed value
(verbatim from the CSV), the refit value, the difference, the notebook's 1-sigma for
parameters, and a flag:

- parameters (w, g, theta_bar, h, B0): ``> 0.1 sigma`` when |refit - notebook| exceeds
  0.1 x the notebook's error; with no finite error (parameter at a bound), the print rule
  below applies;
- everything else (errors, chi2_nu, cost, CV-RMSE, fRMS, floor): ``> print resolution``
  when |refit - notebook| exceeds half a unit of the last digit the notebook printed
  (pandas prints 6 decimals, metrics 4, the budget 3; a scientific "5.275594e+02" has
  resolution 1e-4), plus 1e-12 relative for float noise.

Usage (compute node only: CLUSTER RULE 4):
  refit_hapke_regions.py fit --region 50 --cube <cube> --notebook-csv results/hapke_case_regions.csv
      --output <part.csv> [--workers N]
  refit_hapke_regions.py combine --parts <part.csv ...> --output <validation.csv>
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import math
import os
import socket
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from photometry.core.types import GeometryBatch  # noqa: E402
from photometry.fitting.least_sq import LeastSquaresFitter  # noqa: E402
from photometry.fitting.weighting import Weighting  # noqa: E402
from photometry.models.hapke import HapkeModel  # noqa: E402

N_STARTS = 100
SEED = 42
FLOOR_BINS = 10
WEIGHTINGS = ("statistical", "robust_binned", "uniform")   # then "floor"
PARAMS = ("w", "g", "theta_bar", "h", "B0")

# The notebooks' fixed parameters and start-bounds dicts, in their order (cells "Case 1",
# "Case 2", "Case 3" of notebooks/hapke_region_<X>.ipynb, identical in all four regions).
CASES = {
    "case1": ({"B0": 1.03, "h": 0.04},
              {"w": (0.3, 0.6), "g": (-0.4, -0.2), "theta_bar": (1.0, 30.0)}),
    "case2": ({"B0": 1.03},
              {"w": (0.3, 0.6), "g": (-0.4, -0.2), "theta_bar": (1.0, 30.0),
               "h": (0.01, 0.15)}),
    "case3": ({},
              {"w": (0.3, 0.6), "g": (-0.4, -0.2), "theta_bar": (1.0, 30.0),
               "h": (0.01, 0.15), "B0": (0.1, 2.5)}),
}

FIELDS = ["region", "case", "weighting", "quantity", "notebook_value", "refit_value",
          "diff_refit_minus_notebook", "notebook_sigma", "diff_over_sigma",
          "print_resolution", "flag", "cube", "cube_sha256", "src_commit", "host",
          "refit_utc"]

_G: dict = {}   # per-process data (set by _init)


def _model(case: str) -> HapkeModel:
    return HapkeModel(enable_shoe=True, enable_roughness=True,
                      fixed_parameters=dict(CASES[case][0]))


def _init(cube: str) -> None:
    df = pd.read_parquet(cube)
    _G["geom"] = GeometryBatch(
        incidence=np.deg2rad(df["mean_incidence"].to_numpy()),
        emission=np.deg2rad(df["mean_emission"].to_numpy()),
        phase=np.deg2rad(df["mean_phase"].to_numpy()))
    _G["obs"] = df["mean_iof"].to_numpy()
    _G["fitter"] = LeastSquaresFitter()


def _one_start(task):
    case, weights, guess = task
    model = _model(case)
    model.parameters.update(guess)
    r = _G["fitter"].fit(model=model, geometry=_G["geom"], observed_reflectance=_G["obs"],
                         weights=weights)
    md = r.metadata
    return {"success": bool(md["success"]), "objective": float(r.objective_value),
            "fitted": dict(r.fitted_parameters), "errors": dict(r.parameter_errors or {}),
            "chi2_nu": float(md["reduced_chi_square"]), "nfev": int(md["nfev"]),
            "edges": {k: bool(v) for k, v in md["boundary_hits"].items()}}


def multistart(pool, case: str, weights: Weighting) -> dict:
    rng = np.random.default_rng(SEED)
    bounds = CASES[case][1]
    guesses = [{p: rng.uniform(lo, hi) for p, (lo, hi) in bounds.items()}
               for _ in range(N_STARTS)]
    best = None
    for r in pool.map(_one_start, [(case, weights, g) for g in guesses]):   # in order
        if r["success"] and (best is None or r["objective"] < best["objective"]):
            best = r
    if best is None:
        raise RuntimeError(f"{case}: no start converged")
    return best


def predict(case: str, fitted: dict) -> np.ndarray:
    m = _model(case)
    m.parameters.update(fitted)
    return m._reflectance_numpy(_G["geom"])


def print_resolution(text: str) -> float:
    """One unit of the last digit printed (e.g. "0.001720" -> 1e-6, "5.275594e+02" -> 1e-4)."""
    t = text.strip().lower()
    mant, _, exp = t.partition("e")
    dec = len(mant.split(".")[1]) if "." in mant else 0
    return 10.0 ** (-dec) * (10.0 ** int(exp) if exp else 1.0)


def _num(s: str) -> float:
    try:
        return float(s)
    except (TypeError, ValueError):
        return math.nan


def compare(region, case, wname, refit: dict, nb_row: dict | None, common: dict) -> list[dict]:
    rows = []
    for q, val in refit.items():
        nb_text = (nb_row or {}).get(q, "") or ""
        nb = _num(nb_text)
        row = dict(common, region=region, case=case, weighting=wname, quantity=q,
                   notebook_value=nb_text, refit_value=repr(val) if val == val else "nan",
                   diff_refit_minus_notebook="", notebook_sigma="", diff_over_sigma="",
                   print_resolution="", flag="")
        if nb_text == "" or not math.isfinite(nb) or not (val == val):
            if nb_text != "" and (math.isfinite(nb) != (val == val and math.isfinite(val))):
                row["flag"] = "finite in one only"
            rows.append(row)
            continue
        d = val - nb
        res = print_resolution(nb_text)
        row.update(diff_refit_minus_notebook=repr(d), print_resolution=repr(res))
        sigma = _num((nb_row or {}).get(f"{q}_err", "")) if q in PARAMS else math.nan
        if q in PARAMS and math.isfinite(sigma) and sigma > 0:
            row.update(notebook_sigma=repr(sigma), diff_over_sigma=repr(d / sigma))
            if abs(d) > 0.1 * sigma:
                row["flag"] = "> 0.1 sigma"
        elif abs(d) > 0.5 * res + 1e-12 * abs(nb):
            row["flag"] = "> print resolution"
        rows.append(row)
    return rows


def _git_commit() -> str:
    def git(*a):
        return subprocess.run(["git", "-C", str(REPO), *a], capture_output=True,
                              text=True, check=True).stdout.strip()
    c = git("rev-parse", "HEAD")
    return c + ("+dirty-src" if git("status", "--porcelain", "--", "src") else "")


def fit_cases(cube: Path, workers: int):
    """Yields (case, weighting, values, edges) for the 12 fits of one cube (docstring, "Procedure")."""
    _init(str(cube))
    df = pd.read_parquet(cube)
    obs, std, n, iqr = (df[c].to_numpy() for c in ("mean_iof", "std_iof", "n_pixels", "iqr_iof"))
    weights = {"statistical": Weighting.statistical(n, std),
               "robust_binned": Weighting.robust_binned(n, iqr),
               "uniform": Weighting.uniform(len(obs))}
    with ProcessPoolExecutor(max_workers=workers, initializer=_init,
                             initargs=(str(cube),)) as pool:
        for case in CASES:
            fits = {w: multistart(pool, case, weights[w]) for w in WEIGHTINGS}
            resid_stat = obs - predict(case, fits["statistical"]["fitted"])
            floor = Weighting.derive_systematic_floor(
                residuals=resid_stat, group_by=df["mean_incidence"].to_numpy(),
                n_bins=FLOOR_BINS)
            fits["floor"] = multistart(pool, case,
                                       weights["statistical"].with_systematic_floor(floor=floor))
            for wname, r in fits.items():
                resid = obs - predict(case, r["fitted"])
                cv = 100 * np.sqrt(np.mean(resid ** 2)) / obs.mean()
                vals = {"n_bins": float(len(obs))}
                for p in PARAMS:
                    if p in r["fitted"]:
                        vals[p] = float(r["fitted"][p])
                        vals[f"{p}_err"] = float(r["errors"].get(p, math.nan))
                vals.update(chi2_nu=r["chi2_nu"], cost=r["objective"],
                            cv_rmse_pct=float(cv),
                            frms_pct=float(100 * np.sqrt(np.mean((resid / obs) ** 2))),
                            budget_cv_total_pct=float(cv))
                if wname == "floor":
                    vals["systematic_floor_iof"] = float(floor)
                yield case, wname, vals, r["edges"]


def cmd_fit(a) -> int:
    host = socket.gethostname()
    if host.startswith("login"):
        print(f"refusing to run on the login node ({host})", file=sys.stderr)
        return 2
    cube = Path(a.cube).resolve()
    nb_rows = {}
    with open(a.notebook_csv, newline="") as f:
        for r in csv.DictReader(f):
            if (r["geometry"] == "v3_grv221108" and r["shape"] == "icq0256"
                    and r["dark_cut"] == "nocut"
                    and r["notebook"].endswith(f"hapke_region_{a.region}.ipynb")):
                nb_rows[(r["case"], r["weighting"])] = r
    if len(nb_rows) != 12:
        print(f"expected 12 notebook rows for region {a.region}, found {len(nb_rows)}",
              file=sys.stderr)
        return 1
    cubes = {Path(r["cube_path"]).name for r in nb_rows.values()}
    if cubes != {cube.name}:
        print(f"notebook rows are on {cubes}, not {cube.name}", file=sys.stderr)
        return 1
    common = {"cube": cube.name,
              "cube_sha256": hashlib.sha256(cube.read_bytes()).hexdigest(),
              "src_commit": _git_commit(), "host": host,
              "refit_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}
    out = []
    for case, wname, vals, edges in fit_cases(cube, a.workers):
        rows = compare(a.region, case, wname, vals, nb_rows[(case, wname)], common)
        edges_nb = {p: nb_rows[(case, wname)].get(f"{p}_edge", "") for p in PARAMS}
        for p, hit in edges.items():
            rows.append(dict(common, region=a.region, case=case, weighting=wname,
                             quantity=f"{p}_edge", notebook_value=edges_nb.get(p, ""),
                             refit_value=str(hit), diff_refit_minus_notebook="",
                             notebook_sigma="", diff_over_sigma="",
                             print_resolution="",
                             flag="" if edges_nb.get(p, "") in ("", str(hit))
                             else "edge differs"))
        out.extend(rows)
        print(f"region {a.region} {case} {wname}: "
              + ", ".join(f"{p}={vals[p]:.6f}" for p in PARAMS if p in vals)
              + f", chi2_nu={vals['chi2_nu']:.6f}", flush=True)
    with open(a.output, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(out)
    flagged = [r for r in out if r["flag"]]
    print(f"{a.output}: {len(out)} rows, {len(flagged)} flagged")
    for r in flagged:
        print("FLAG", r["region"], r["case"], r["weighting"], r["quantity"],
              r["notebook_value"], r["refit_value"], r["diff_over_sigma"] or r["flag"])
    return 0


def cmd_combine(a) -> int:
    rows = []
    for p in a.parts:
        with open(p, newline="") as f:
            rows.extend(csv.DictReader(f))
    if Path(a.output).exists() and not a.overwrite:
        print(f"{a.output} exists; pass --overwrite to replace this validation file",
              file=sys.stderr)
        return 1
    with open(a.output, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    fits = {(r["region"], r["case"], r["weighting"]) for r in rows}
    flagged = [r for r in rows if r["flag"]]
    print(f"{a.output}: {len(fits)} fits, {len(rows)} rows, {len(flagged)} flagged")
    for r in flagged:
        print("FLAG", r["region"], r["case"], r["weighting"], r["quantity"],
              r["notebook_value"], r["refit_value"], r["diff_over_sigma"] or r["flag"])
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fit")
    f.add_argument("--region", type=int, required=True)
    f.add_argument("--cube", required=True)
    f.add_argument("--notebook-csv", required=True)
    f.add_argument("--output", required=True)
    f.add_argument("--workers", type=int, default=os.cpu_count())
    c = sub.add_parser("combine")
    c.add_argument("--parts", nargs="+", required=True)
    c.add_argument("--output", required=True)
    c.add_argument("--overwrite", action="store_true")
    a = ap.parse_args(argv)
    return cmd_fit(a) if a.cmd == "fit" else cmd_combine(a)


if __name__ == "__main__":
    sys.exit(main())
