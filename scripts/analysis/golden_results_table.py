#!/usr/bin/env python3
"""Results table of a grind: the 12 Hapke fits (3 cases x 4 weightings) of each golden cube.

The fits are refit_hapke_regions.py's (fit_cases: 100 starts, seed 42, the notebooks' cases, bounds and weightings),
imported, not copied; here they are written as a table instead of being compared with a notebook. One row per cube,
case and weighting. A cube must be named <phase>_binned_<shape>_i<X>_e<X>_...parquet and its build metadata must name
that shape, phase and region, or nothing is written. Never overwrites. Compute node only.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import socket
import sys
from pathlib import Path

import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
import refit_hapke_regions as rr  # noqa: E402

NAME = re.compile(r"(survey|hamo|lamo)_binned_(icq\d{4})_i(\d+)_e(\d+)_.*\.parquet$")
FIELDS = ["phase", "shape", "region", "case", "weighting",
          *(f"{p}{s}" for p in rr.PARAMS for s in ("", "_err", "_at_limit")),
          "chi2_nu", "cost", "cv_rmse_pct", "frms_pct", "systematic_floor_iof", "n_bins", "n_pixels", "n_images",
          "cube", "cube_sha256", "geometry_dir", "image_ids_sha256", "cube_commit", "src_commit"]


def describe(cube: Path) -> dict:
    """What the cube is, from its name and its build metadata; they must agree."""
    m = NAME.match(cube.name)
    if not m or m[3] != m[4]:
        raise SystemExit(f"{cube.name}: not a cube name of the grind")
    b = json.loads(pq.read_schema(cube).metadata[b"golden_build"])
    phase, shape, region = m[1], m[2], int(m[3])
    d = Path(b["input_dir"])
    if d.name != phase or set(re.findall(r"icq\d{4}", b["input_dir"])) != {shape}:
        raise SystemExit(f"{cube.name}: was built from {d}")
    if (b["incidence_max"], b["emission_max"]) != (region, region):
        raise SystemExit(f"{cube.name}: holds i < {b['incidence_max']}, e < {b['emission_max']}")
    return {"phase": phase, "shape": shape, "region": region, "n_images": b["n_images"], "geometry_dir": str(d),
            "image_ids_sha256": b["image_ids_sha256"], "cube_commit": b.get("git_commit"), "cube": cube.name}


def table(cubes: list[Path], workers: int) -> list[dict]:
    rows, commit, what = [], rr._git_commit(), [describe(c) for c in cubes]       # check all before the first fit
    for cube, head in zip(cubes, what, strict=True):
        head = dict(head, cube_sha256=hashlib.sha256(cube.read_bytes()).hexdigest(), src_commit=commit,
                    n_pixels=int(rr.pd.read_parquet(cube, columns=["n_pixels"])["n_pixels"].sum()))
        for case, weighting, vals, edges in rr.fit_cases(cube, workers):
            vals = dict(vals, n_bins=int(vals["n_bins"]))
            vals.pop("budget_cv_total_pct")                                       # the same number as cv_rmse_pct
            rows.append(dict(head, case=case, weighting=weighting, **vals,
                             **{f"{p}_at_limit": hit for p, hit in edges.items()}))
            print(f"{cube.name} {case} {weighting}: "
                  + ", ".join(f"{p}={vals[p]:.5f}" for p in rr.PARAMS if p in vals), flush=True)
    return rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--cubes", nargs="+", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    a = ap.parse_args(argv)
    if socket.gethostname().startswith("login"):
        sys.exit("compute node only")
    if a.output.exists():
        sys.exit(f"{a.output} exists (no overwrite)")
    rows = table(a.cubes, a.workers)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with open(a.output, "x", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    print(f"{a.output}: {len(rows)} fits of {len(a.cubes)} cubes")
    return 0


if __name__ == "__main__":
    sys.exit(main())
