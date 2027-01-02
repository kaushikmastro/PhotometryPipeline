#!/usr/bin/env python3
"""Case 1 fits of the shape-resolution test (CLAUDE.md "Shape-resolution test").

The fit itself is refit_hapke_regions.py's, imported, not copied: 100 starts, seed 42, B0 = 1.03
and h = 0.04 fixed, Weighting.statistical, then the floor derived from the statistical fit's
residuals and a second multistart. Added here: the residual budget as the notebooks print it
(hapke_helpers.residual_budget): 1-D incidence, emission and phase trends in 10-deg bins
backfitted over 10 cycles; leftover = 100 rms(what remains) / mean(obs), geometry part =
sqrt(CV-RMSE^2 - leftover^2), noise = 100 rms(std / sqrt(n)) / mean(obs).

--cubes takes <label>=<cube>. Cubes other than v3_full must share the image list, region and
every build setting (golden_build metadata), or the script stops. v3_full, the production cube,
is a control: every Case 1 value the notebook printed that this script computes is compared with
--notebook-csv. An icq<q> label must match the geometry directory the cube was built from.

Compute node only (CLUSTER RULE 4).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import re
import socket
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
import refit_hapke_regions as rr  # noqa: E402

CONTROL = "v3_full"
# golden_build keys that name the inputs, not the settings
INPUT_KEYS = {"built_utc", "input_dir"}


def residual_budget(resid, obs, inc_rad, emi_rad, pha_rad, std, n, bin_deg=10, n_iter=10) -> dict:
    mu = obs.mean()

    def cv(r):
        return float(100 * np.sqrt(np.mean(np.asarray(r) ** 2)) / mu)

    groups = {k: (np.rad2deg(v) // bin_deg).astype(int)
              for k, v in (("i", inc_rad), ("e", emi_rad), ("p", pha_rad))}
    f = {k: np.zeros_like(resid) for k in groups}
    for _ in range(n_iter):
        for k, g in groups.items():
            partial = resid - sum(f[j] for j in groups if j != k)
            f[k] = pd.Series(partial).groupby(g).transform("mean").to_numpy()
    left, noise = cv(resid - sum(f.values())), cv(std / np.sqrt(n))
    return {"geometry_part_pct": math.sqrt(max(cv(resid) ** 2 - left ** 2, 0.0)),
            "leftover_pct": left, "noise_pct": noise, "leftover_over_noise": left / noise}


def settings_differences(builds: dict[str, dict]) -> list[str]:
    first = next(iter(builds))
    return [f"{k}: {first}={builds[first].get(k)!r} {q}={b.get(k)!r}"
            for q, b in builds.items() for k in sorted((set(b) | set(builds[first])) - INPUT_KEYS)
            if b.get(k) != builds[first].get(k)]


def wrong_geometry(label: str, build: dict) -> bool:
    """True unless the cube's input directory names the label's DSK, and only that one."""
    want = "icq0256" if label == CONTROL else label
    return set(re.findall(r"icq\d{4}", build["input_dir"])) != {want}


def fit_cube(label: str, cube: Path, region: int, workers: int) -> list[dict]:
    rr._init(str(cube))
    df = pd.read_parquet(cube)
    obs, std, n = (df[c].to_numpy() for c in ("mean_iof", "std_iof", "n_pixels"))
    geom = rr._G["geom"]
    build = json.loads(pq.read_schema(cube).metadata[b"golden_build"])
    stat = rr.Weighting.statistical(n, std)
    with ProcessPoolExecutor(max_workers=workers, initializer=rr._init, initargs=(str(cube),)) as pool:
        fits = {"statistical": rr.multistart(pool, "case1", stat)}
        floor = rr.Weighting.derive_systematic_floor(
            residuals=obs - rr.predict("case1", fits["statistical"]["fitted"]),
            group_by=df["mean_incidence"].to_numpy(), n_bins=rr.FLOOR_BINS)
        fits["floor"] = rr.multistart(pool, "case1", stat.with_systematic_floor(floor=floor))
    rows = []
    for wname, r in fits.items():
        resid = obs - rr.predict("case1", r["fitted"])
        row = {"shape": label, "region": region, "case": "case1", "weighting": wname}
        for p in ("w", "g", "theta_bar"):
            row[p], row[f"{p}_err"] = float(r["fitted"][p]), float(r["errors"].get(p, math.nan))
        row.update(at_limit=" ".join(p for p, h in r["edges"].items() if h), chi2_nu=r["chi2_nu"],
                   floor_iof=float(floor) if wname == "floor" else "",
                   cv_rmse_pct=float(100 * np.sqrt(np.mean(resid ** 2)) / obs.mean()),
                   frms_pct=float(100 * np.sqrt(np.mean((resid / obs) ** 2))),
                   **residual_budget(resid, obs, geom.incidence, geom.emission, geom.phase, std, n),
                   n_bins=len(df), n_pixels=int(n.sum()), n_images=build["n_images"],
                   cube=cube.name, cube_sha256=hashlib.sha256(cube.read_bytes()).hexdigest(),
                   geometry_dir=build["input_dir"], image_ids_sha256=build["image_ids_sha256"],
                   src_commit=rr._git_commit())
        rows.append(row)
        print(f"{label} region {region} {wname}: " + ", ".join(
            f"{k}={row[k]:.6g}" for k in ("w", "g", "theta_bar", "cv_rmse_pct", "frms_pct", "leftover_pct")),
            flush=True)
    return rows


def control_differences(rows: list[dict], notebook_csv: Path, region: int) -> list[str]:
    """Floor and statistical fits of the production cube vs the printed notebook values."""
    bad = []
    names = {"w": "w", "g": "g", "theta_bar": "theta_bar", "w_err": "w_err", "g_err": "g_err",
             "theta_bar_err": "theta_bar_err", "chi2_nu": "chi2_nu", "frms_pct": "frms_pct",
             "cv_rmse_pct": "budget_cv_total_pct", "leftover_pct": "budget_nongeometric_leftover_pct",
             "geometry_part_pct": "budget_geometry_explained_pct"}
    with open(notebook_csv, newline="") as fh:
        nb = {r["weighting"]: r for r in csv.DictReader(fh)
              if r["geometry"] == "v3_grv221108" and r["shape"] == "icq0256"
              and r["case"] == "case1" and r["dark_cut"] == "nocut"
              and r["notebook"].endswith(f"hapke_region_{region}.ipynb")}
    for r in rows:
        for mine, theirs in names.items():
            text = nb[r["weighting"]].get(theirs, "")
            if not text:       # the notebooks print the budget and fRMS for some fits only
                if mine in ("w", "g", "theta_bar", "w_err", "g_err", "theta_bar_err", "chi2_nu"):
                    bad.append(f"{r['weighting']} {mine}: no notebook value")
                continue
            d, half = r[mine] - float(text), 0.5 * rr.print_resolution(text)
            ok = abs(d) <= 1.01 * half
            print(f"control {r['weighting']} {mine}: {r[mine]:.6f} notebook {text} {'ok' if ok else 'DIFFERS'}")
            if not ok:
                bad.append(f"{r['weighting']} {mine}")
    return bad


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--region", type=int, required=True)
    ap.add_argument("--cubes", nargs="+", required=True)
    ap.add_argument("--notebook-csv", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    a = ap.parse_args(argv)
    if socket.gethostname().startswith("login"):
        sys.exit("compute node only")
    if a.output.exists():
        sys.exit(f"{a.output} exists (no overwrite)")
    cubes = {k: Path(v) for k, v in (c.split("=", 1) for c in a.cubes)}
    builds = {k: json.loads(pq.read_schema(p).metadata[b"golden_build"]) for k, p in cubes.items()}
    diff = settings_differences({k: b for k, b in builds.items() if k != CONTROL})
    if diff:
        sys.exit("cubes differ in more than the geometry: " + "; ".join(diff))
    for k, b in builds.items():
        if wrong_geometry(k, b):
            sys.exit(f"{k}: cube was built from {b['input_dir']}")
        if (b["incidence_max"], b["emission_max"], b["min_iof_cos"]) != (a.region, a.region, 0):
            sys.exit(f"{k}: cube is not i,e < {a.region} without a dark cut")
    rows, bad = [], []
    for k, p in cubes.items():
        got = fit_cube(k, p, a.region, a.workers)
        rows += got
        if k == CONTROL:
            bad = control_differences(got, a.notebook_csv, a.region)
    with open(a.output, "x", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{a.output}: {len(rows)} fits; control {'OK' if not bad else 'DIFFERS: ' + ', '.join(bad)}")
    return 5 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
