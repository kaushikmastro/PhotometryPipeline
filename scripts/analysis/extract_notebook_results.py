#!/usr/bin/env python3
"""Harvest Hapke fit results from executed notebooks into a CSV results log.

Reads each notebook's saved outputs. The notebook is never executed or written.
Every value in the table is the token exactly as the notebook printed it: nothing is
recomputed, rounded or estimated, and a value that was not printed stays blank.

Cell *source* is read only to say which fit a printed output belongs to:
- ``results_df(results).loc["case1"]`` drops the case level from the printed table, so
  the case comes from the ``.loc[...]``;
- the ``floor = ...`` line belongs to the single ``results[(case, weighting)] = ...``
  assignment in its cell;
- the residual budget belongs to the ``residual_budget(case, weighting)`` call.

Extracted outputs (the formats printed by ``notebooks/hapke_helpers.py``):
- golden-cube path (stdout line ending in ``.parquet``), which gives the region
  (``_i<N>_e<M>_`` in the file name);
- n_bins from ``'n_obs': N`` in a printed ``FitResult``, or the cube's
  ``[N rows x M columns]`` footer if no FitResult was printed;
- ``results_df`` tables: w, g, theta_bar with ``_err`` and ``_edge``, cost, red_chi2
  (chi2_nu), nfev, converged; the fitted set is the parameters that have an ``_err``
  column and a non-NaN value in that row (a table holding several cases shows NaN
  for a parameter a case did not fit; those cells are not recorded);
- ``metrics_df`` tables: k, cv_rmse_%, frms_%, bias, slope_inc/emi/pha, cv_trend_%,
  cv_other_%, BIC;
- ``phase_trend`` tables (raw_slope, corr_slope, frms, ...): frms only, into frms_pct
  (same formula as metrics_df's frms_%);
- ``floor = X I/F  (Y% of median I/F)``;
- the ``residual_budget`` printout and its CV_% table;
- the path of the ``hapke.py`` the notebook imported.

When the same field is printed more than once for one (case, weighting), the last
printed value wins and any disagreement is reported.

The CSV is a log: new rows are appended, and a row whose key (notebook, case,
weighting, dark_cut, geometry, shape) is already present is skipped unless ``--replace`` is
given. Every notebook fits each case under several weightings, so the weighting is part
of the key. ``geometry`` is the geometry product the cube was built from, read from the
cube file name (``_grv221108_v3_`` -> v3_grv221108, ``_v2_`` -> v2): the same notebook
rerun on a regenerated cube gives new rows instead of being skipped as a duplicate. A
notebook whose cube name says neither is not harvested. ``shape`` is the shape model
(DSK) that geometry was traced with, from the cube file name as well (icq0256, icq0512,
icq1024; gaskell_dsk256_110825 for v2), so the same notebook run on two meshes gives two
rows. Rows logged before a column existed get it from their own cube name (also with
``--label-only``, which harvests nothing); nothing else in them changes. The Markdown
next to the CSV is regenerated from the whole log on every run: one section per
geometry and shape (v3 first, v2 marked superseded), parameters at a fit limit flagged, and a
v2-vs-v3 (icq0256) table of the floor-weighted fits.

Usage (from the repo root, on a compute node):
    python scripts/analysis/extract_notebook_results.py \
        --notebooks notebooks/hapke_region_50.ipynb notebooks/hapke_region_60.ipynb \
        --dark-cut cos0.0156 --output results/hapke_case_regions.csv
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import nbformat

KEY = ("notebook", "case", "weighting", "dark_cut", "geometry", "shape")

COLUMNS = [
    "notebook", "case", "weighting", "dark_cut", "geometry", "shape",
    "region_i_max", "region_e_max", "cube",
    "n_images", "n_bins", "n_px",
    "fitted_parameters",
    "w", "w_err", "w_edge",
    "g", "g_err", "g_edge",
    "theta_bar", "theta_bar_err", "theta_bar_edge",
    "B0", "B0_err", "B0_edge", "B0_fitted", "h", "h_err", "h_edge", "h_fitted",
    "converged", "nfev", "cost", "chi2", "chi2_nu",
    "k", "cv_rmse_pct", "frms_pct", "cv_trend_pct", "cv_other_pct",
    "bias", "slope_inc", "slope_emi", "slope_pha", "BIC",
    "systematic_floor_iof", "systematic_floor_pct_median",
    "budget_geometry_explained_pct", "budget_nongeometric_leftover_pct",
    "budget_leftover_over_noise",
    "budget_cv_total_pct", "budget_cv_after_i_pct", "budget_cv_after_ie_pct",
    "budget_cv_after_iep_pct", "budget_cv_after_backfit_pct", "budget_cv_noise_pct",
    "hapke_module", "cube_path",
    "notebook_sha256", "notebook_commit", "harvested_utc",
]

# Columns that say where a row came from, not what a fit gave. They are left out of
# the "not printed" report.
PROVENANCE = {
    "notebook", "case", "weighting", "dark_cut", "geometry", "shape", "fitted_parameters",
    "B0_fitted", "h_fitted", "notebook_sha256", "notebook_commit", "harvested_utc",
}

HAPKE_PARAMS = ("w", "g", "theta_bar", "B0", "h")

RESULTS_COLUMNS = {
    "cost": "cost", "red_chi2": "chi2_nu", "nfev": "nfev", "converged": "converged",
    **{f"{p}{s}": f"{p}{s}" for p in HAPKE_PARAMS for s in ("", "_err", "_edge")},
}
METRICS_COLUMNS = {
    "k": "k", "cv_rmse_%": "cv_rmse_pct", "frms_%": "frms_pct",
    "cv_trend_%": "cv_trend_pct", "cv_other_%": "cv_other_pct", "bias": "bias",
    "slope_inc": "slope_inc", "slope_emi": "slope_emi", "slope_pha": "slope_pha",
    "BIC": "BIC",
}
TREND_COLUMNS = {"frms": "frms_pct"}
BUDGET_LINES = {
    "geometry-explained part": "budget_geometry_explained_pct",
    "non-geometric leftover": "budget_nongeometric_leftover_pct",
    "leftover / noise": "budget_leftover_over_noise",
}
BUDGET_TABLE = [  # (label prefix, column)
    ("total residual", "budget_cv_total_pct"),
    ("after removing i+e+p trend", "budget_cv_after_iep_pct"),
    ("after removing i+e trend", "budget_cv_after_ie_pct"),
    ("after removing i trend", "budget_cv_after_i_pct"),
    ("after i+e+", "budget_cv_after_backfit_pct"),
    ("noise of bin means", "budget_cv_noise_pct"),
]

NUM = r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?"
RE_FOOTER = re.compile(r"^\[(\d+) rows x (\d+) columns\]$")
RE_FLOOR = re.compile(rf"^floor\s*=\s*({NUM})\s*I/F\s*\(\s*({NUM})%\s*of median I/F\)")
RE_BUDGET_LINE = re.compile(rf"^\s*(.+?)\s*:\s*({NUM})\s*(%|×|x)?\s*$")
RE_N_OBS = re.compile(r"'n_obs':\s*(\d+)")
RE_REGION = re.compile(r"_i(\d+)_e(\d+)_")
RE_LOC_CASE = re.compile(r"\.loc\[\s*[\"'](\w+)[\"']\s*\]")
RE_RESULTS_ASSIGN = re.compile(
    r"results\[\(\s*[\"'](\w+)[\"']\s*,\s*[\"'](\w+)[\"']\s*\)\]\s*=(?!=)")
RE_BUDGET_CALL = re.compile(
    r"residual_budget\(\s*[\"'](\w+)[\"']\s*,\s*[\"'](\w+)[\"']")

# Geometry product a golden cube was built from, read from the cube's file name (first
# match wins). v3_grv221108: the Survey regrind with the grv221108 kernel set (Dec 28 2026);
# v2: the misregistered gaskell_dsk256_110825_v2 product (superseded, see CLAUDE.md).
GEOMETRY_FROM_CUBE = [
    (re.compile(r"_grv221108_v3_"), "v3_grv221108"),
    (re.compile(r"_v2(?:_|\.parquet$)"), "v2"),
]
GEOMETRY_ORDER = {"v3_grv221108": 0, "v2": 1}  # Markdown order; anything else after
SUPERSEDED_GEOMETRY = {"v2"}


def geometry_from_cube(name: str) -> str:
    """'v3_grv221108', 'v2', or '' if the cube name does not say."""
    for pattern, label in GEOMETRY_FROM_CUBE:
        if pattern.search(Path(name).name):
            return label
    return ""


# Shape model (DSK) the geometry was traced with, also read from the cube's file name. The three
# grv221108 meshes share the geometry label v3_grv221108; every v2 cube is on the 110825 DSK.
SHAPE_FROM_CUBE = re.compile(r"_(icq\d{4}|gaskell_dsk256_110825)_")
SHAPE_ORDER = {"icq0256": 0, "icq0512": 1, "icq1024": 2}  # Markdown order; anything else after
DEFAULT_SHAPE = "icq0256"  # production mesh, the one compared with v2


def shape_from_cube(name: str) -> str:
    """'icq0256', 'icq0512', 'icq1024', 'gaskell_dsk256_110825', or '' if not exactly one."""
    found = set(SHAPE_FROM_CUBE.findall(Path(name).name))
    return found.pop() if len(found) == 1 else ""


# --------------------------------------------------------------------------- parsing
def parse_frame(text: str):
    """Parse a pandas DataFrame ``text/plain`` repr into strings.

    Handles column wrapping (blocks separated by blank lines, ``\\`` continuations),
    named indexes and sparse MultiIndex labels. Labels and values must not contain
    spaces. Returns ``(index_names, columns, rows)`` with ``rows`` a list of
    ``(index_tuple, {column: token})``, or None if the text is not such a table.
    """
    lines = [ln.rstrip() for ln in text.splitlines()]
    lines = [ln for ln in lines if not RE_FOOTER.match(ln.strip())]
    blocks, cur = [], []
    for ln in lines:
        if ln.strip():
            cur.append(ln)
        elif cur:
            blocks.append(cur)
            cur = []
    if cur:
        blocks.append(cur)
    if not blocks:
        return None

    index_names: list[str] = []
    columns: list[str] = []
    rows: list[tuple[tuple, dict]] | None = None
    for block in blocks:
        header = block[0].rstrip("\\").split()
        body = block[1:]
        ncols = len(header)
        if not header or not body:
            return None
        names: list[str] = []
        if len(body[0].split()) <= ncols:
            names = body[0].split()
            body = body[1:]
        parsed = []
        for ln in body:
            tok = ln.rstrip("\\").split()
            if len(tok) < ncols + 1 or "..." in tok:
                return None
            parsed.append((tok[:-ncols], tok[-ncols:]))
        nlev = len(names) if names else max(len(i) for i, _ in parsed)
        prev: list[str] = []
        block_rows = []
        for idx, vals in parsed:
            if len(idx) > nlev:
                return None
            if len(idx) < nlev:  # sparse MultiIndex: outer labels repeat
                if len(prev) < nlev:
                    return None
                idx = prev[: nlev - len(idx)] + idx
            prev = idx
            block_rows.append((tuple(idx), dict(zip(header, vals, strict=True))))
        if rows is None:
            rows, index_names = block_rows, names
        else:
            if [r[0] for r in rows] != [r[0] for r in block_rows]:
                return None
            for (_, have), (_, new) in zip(rows, block_rows, strict=True):
                have.update(new)
        columns += header
    return index_names, columns, rows


def code_cells(nb) -> list[tuple[int, str, list[tuple[str, str]]]]:
    """(cell index, source, [(kind, text)]) for each code cell; kind 'stream' or 'plain'."""
    cells = []
    for i, cell in enumerate(nb.cells):
        if cell.cell_type != "code":
            continue
        outs = []
        for o in cell.get("outputs", []):
            if o.output_type == "stream":
                outs.append(("stream", o.text))
            elif o.output_type in ("execute_result", "display_data"):
                txt = o.get("data", {}).get("text/plain")
                if txt is not None:
                    outs.append(("plain", txt))
        cells.append((i, cell.source, outs))
    return cells


class Harvest:
    """Values for one notebook: notebook-level fields plus per-(case, weighting) rows."""

    def __init__(self, label: str):
        self.label = label
        self.common: dict[str, str] = {}
        self.rows: dict[tuple[str, str], dict[str, str]] = {}
        self.warnings: list[str] = []

    def put(self, key: tuple[str, str], field: str, value: str, where: str) -> None:
        row = self.rows.setdefault(key, {})
        old = row.get(field)
        if old is not None and old != value:
            self.warnings.append(
                f"{self.label}: {key[0]}/{key[1]} {field} printed as {old} and later as "
                f"{value} ({where}); kept the later value")
        row[field] = value


def _row_keys(index_names, rows, source, h: Harvest, where: str):
    """Yield ((case, weighting), values) for a results/metrics table."""
    if "case" in index_names and "weighting" in index_names:
        ci, wi = index_names.index("case"), index_names.index("weighting")
        for idx, vals in rows:
            yield (idx[ci], idx[wi]), vals
        return
    if index_names == ["weighting"]:
        cases = set(RE_LOC_CASE.findall(source))
        if len(cases) == 1:
            case = cases.pop()
            for idx, vals in rows:
                yield (case, idx[0]), vals
            return
    h.warnings.append(f"{h.label}: {where}: cannot tell which case the table belongs "
                      f"to (index {index_names}); table skipped")


def harvest_notebook(path: Path, label: str) -> Harvest:
    nb = nbformat.read(str(path), as_version=4)
    h = Harvest(label)
    cubes: dict[str, str] = {}
    n_obs: set[str] = set()
    footers: set[str] = set()
    modules: set[str] = set()

    for ci, source, outs in code_cells(nb):
        where = f"cell {ci}"
        budget_target = RE_BUDGET_CALL.findall(source)
        assigns = RE_RESULTS_ASSIGN.findall(source)
        for kind, text in outs:
            if kind == "stream":
                for ln in text.splitlines():
                    s = ln.strip()
                    if s.endswith(".parquet") and " " not in s:
                        cubes[Path(s).name] = s
                    if s.endswith("hapke.py") and " " not in s:
                        modules.add(s)
                    m = RE_FLOOR.match(s)
                    if m:
                        if len(set(assigns)) == 1:
                            key = assigns[0]
                            h.put(key, "systematic_floor_iof", m.group(1), where)
                            h.put(key, "systematic_floor_pct_median", m.group(2), where)
                        else:
                            h.warnings.append(f"{label}: {where}: floor line printed but "
                                              "its fit cannot be identified; skipped")
                    m = RE_BUDGET_LINE.match(ln)
                    if m and m.group(1) in BUDGET_LINES:
                        if len(budget_target) == 1:
                            h.put(budget_target[0], BUDGET_LINES[m.group(1)],
                                  m.group(2), where)
                        else:
                            h.warnings.append(f"{label}: {where}: budget line without a "
                                              "single residual_budget(...) call; skipped")
                continue

            # text/plain of a displayed object
            n_obs.update(RE_N_OBS.findall(text))
            for ln in text.splitlines():
                m = RE_FOOTER.match(ln.strip())
                if m:
                    footers.add(m.group(1))
            first = text.strip().splitlines()[0] if text.strip() else ""
            if first.split() == ["CV_%"]:  # residual_budget's returned table
                if len(budget_target) != 1:
                    h.warnings.append(f"{label}: {where}: CV_% table without a single "
                                      "residual_budget(...) call; skipped")
                    continue
                for ln in text.splitlines()[1:]:
                    m = re.match(rf"^(.*\S)\s+({NUM})\s*$", ln)
                    if not m:
                        continue
                    lab = m.group(1).strip()
                    for prefix, col in BUDGET_TABLE:
                        if lab.startswith(prefix):
                            h.put(budget_target[0], col, m.group(2), where)
                            break
                    else:
                        h.warnings.append(f"{label}: {where}: unknown budget row "
                                          f"'{lab}' not recorded")
                continue
            parsed = parse_frame(text)
            if parsed is None:
                continue
            index_names, columns, rows = parsed
            colset = set(columns)
            if {"w", "g", "theta_bar", "red_chi2"} <= colset:
                mapping, is_results = RESULTS_COLUMNS, True
            elif "cv_rmse_%" in colset:
                mapping, is_results = METRICS_COLUMNS, False
            elif {"raw_slope", "corr_slope", "frms"} <= colset:
                # phase_trend table: its frms is metrics_df's frms_% (same formula);
                # the only source of fRMS for a case metrics_df was not run on
                mapping, is_results = TREND_COLUMNS, False
            else:
                continue
            for key, vals in _row_keys(index_names, rows, source, h, where):
                # A table holding several cases has a column for every parameter any
                # of them fitted; a row whose value is NaN did not fit that parameter.
                absent = ({p for p in HAPKE_PARAMS if vals.get(p, "").lower() == "nan"}
                          if is_results else set())
                skip = {f"{p}{s}" for p in absent for s in ("", "_err", "_edge")}
                for col, field in mapping.items():
                    if col in vals and col not in skip:
                        h.put(key, field, vals[col], where)
                if is_results:
                    fitted = [p for p in HAPKE_PARAMS
                              if f"{p}_err" in colset and p not in absent]
                    h.put(key, "fitted_parameters", ",".join(fitted), where)
                    for p in ("B0", "h"):
                        h.put(key, f"{p}_fitted", str(p in fitted), where)

    if len(cubes) == 1:
        name, full = next(iter(cubes.items()))
        h.common.update(cube=name, cube_path=full)
        m = RE_REGION.search(name)
        if m:
            h.common.update(region_i_max=m.group(1), region_e_max=m.group(2))
    elif len(cubes) > 1:
        h.warnings.append(f"{label}: several .parquet paths printed {sorted(cubes)}; "
                          "cube left blank")
    n_bins = n_obs or footers
    if len(n_bins) == 1:
        h.common["n_bins"] = next(iter(n_bins))
    elif len(n_bins) > 1:
        h.warnings.append(f"{label}: conflicting bin counts {sorted(n_bins)}; "
                          "n_bins left blank")
    if len(modules) == 1:
        h.common["hapke_module"] = next(iter(modules))
    return h


# --------------------------------------------------------------------------- provenance
def notebook_label(path: Path) -> str:
    """Path relative to the enclosing git checkout (stable across cwd), else absolute."""
    p = path.resolve()
    for parent in p.parents:
        if (parent / ".git").exists():
            return p.relative_to(parent).as_posix()
    return p.as_posix()


def notebook_commit(path: Path) -> str:
    """Last commit touching the notebook, 'dirty' if it differs from HEAD, '' if untracked."""
    p = path.resolve()
    try:
        run = lambda *a: subprocess.run(  # noqa: E731
            ["git", "-C", str(p.parent), *a], capture_output=True, text=True, timeout=30)
        log = run("log", "-1", "--format=%h", "--", p.name)
        if log.returncode != 0 or not log.stdout.strip():
            return ""
        if run("diff", "--quiet", "HEAD", "--", p.name).returncode != 0:
            return "dirty"
        return log.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def build_rows(paths: list[Path], dark_cut: str, cube_must_contain: str | None = None,
               ) -> tuple[list[dict], list[str], list[str]]:
    """Rows for every notebook, plus warnings and the notebooks rejected because their
    printed cube name does not contain ``cube_must_contain`` (none of their rows are kept)."""
    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")  # noqa: UP017
    out, warnings, rejected = [], [], []
    for path in paths:
        label = notebook_label(path)
        sha = hashlib.sha256(path.read_bytes()).hexdigest()
        h = harvest_notebook(path, label)
        warnings += h.warnings
        cube = h.common.get("cube", "")
        if cube_must_contain is not None and cube_must_contain not in cube:
            rejected.append(f"{label}: cube {cube or '(none printed)'!r} does not contain "
                            f"{cube_must_contain!r}; not harvested")
            continue
        geometry = geometry_from_cube(cube)
        if not geometry:  # part of the key: never guessed
            rejected.append(f"{label}: cube {cube or '(none printed)'!r} does not say which "
                            "geometry product it was built from (v2, v3_grv221108); "
                            "not harvested")
            continue
        shape = shape_from_cube(cube)
        if not shape:  # part of the key too
            rejected.append(f"{label}: cube {cube!r} does not say which shape model it was "
                            "traced with (icq0256, icq0512, icq1024, gaskell_dsk256_110825); "
                            "not harvested")
            continue
        if not h.rows:
            warnings.append(f"{label}: no fit results found in the saved outputs")
        for (case, weighting), vals in sorted(h.rows.items()):
            row = dict.fromkeys(COLUMNS, "")
            row.update(h.common)
            row.update(vals)
            row.update(notebook=label, case=case, weighting=weighting, dark_cut=dark_cut,
                       geometry=geometry, shape=shape, notebook_sha256=sha,
                       notebook_commit=notebook_commit(path), harvested_utc=now)
            out.append(row)
    return out, warnings, rejected


# --------------------------------------------------------------------------- output
def merge(existing: list[dict], new: list[dict], replace: bool):
    key = lambda r: tuple(r.get(k, "") for k in KEY)  # noqa: E731
    have = {key(r): i for i, r in enumerate(existing)}
    merged = [dict(r) for r in existing]
    added, skipped, replaced = 0, [], 0
    for r in new:
        k = key(r)
        if k in have:
            if replace:
                merged[have[k]] = r
                replaced += 1
            else:
                skipped.append(k)
            continue
        have[k] = len(merged)
        merged.append(r)
        added += 1
    return merged, added, skipped, replaced


def read_csv(path: Path) -> tuple[list[dict], list[str]]:
    if not path.exists():
        return [], []
    with path.open(newline="") as f:
        reader = csv.DictReader(f)
        return list(reader), list(reader.fieldnames or [])


def label_geometry(rows: list[dict]) -> tuple[int, list[str]]:
    """Fill a blank ``geometry`` from the row's own cube name (rows logged before the
    column existed). Only that field is touched. Returns (rows labelled, problems)."""
    labelled, problems = 0, []
    for r in rows:
        if r.get("geometry"):
            continue
        g = geometry_from_cube(r.get("cube", ""))
        if g:
            r["geometry"] = g
            labelled += 1
        else:
            problems.append(f"existing row {tuple(r.get(k, '') for k in KEY)}: cube "
                            f"{r.get('cube', '')!r} gives no geometry; left blank")
    return labelled, problems


def label_shape(rows: list[dict]) -> tuple[int, list[str]]:
    """Fill a blank ``shape`` from the row's own cube name; only that field is touched."""
    labelled, problems = 0, []
    for r in rows:
        if r.get("shape"):
            continue
        s = shape_from_cube(r.get("cube", ""))
        if s:
            r["shape"] = s
            labelled += 1
        else:
            problems.append(f"existing row {tuple(r.get(k, '') for k in KEY)}: cube "
                            f"{r.get('cube', '')!r} gives no shape; left blank")
    return labelled, problems


def write_csv(path: Path, rows: list[dict], extra_cols: list[str]) -> None:
    cols = COLUMNS + [c for c in extra_cols if c not in COLUMNS]
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore", restval="")
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


def _at_limit(r: dict, p: str) -> bool:
    return r.get(f"{p}_edge", "") == "True"


def _pm(r: dict, p: str) -> str:
    v, e = r.get(p, ""), r.get(f"{p}_err", "")
    s = f"{v} ± {e}" if v and e else v
    return f"{s} ⚠ at limit" if v and _at_limit(r, p) else s


def _fixed_or_fitted(r: dict, p: str) -> str:
    if r.get(p):
        return _pm(r, p)
    if r.get(f"{p}_fitted") == "True":
        return "fitted"
    return "not fitted" if r.get(f"{p}_fitted") else ""


def _region(r: dict) -> str:
    i, e = r.get("region_i_max", ""), r.get("region_e_max", "")
    return f"i<{i}, e<{e}" if i and e else ""


# What the notebooks' cases fit, by the set of fitted parameters (from the printed tables).
FREE_SET_LABEL = {
    "w,g,theta_bar": "w, g, θ̄ (B0, h fixed)",
    "w,g,theta_bar,h": "w, g, θ̄, h (B0 fixed)",
    "w,g,theta_bar,B0,h": "all five free = Li et al. 2013 disk-resolved Case 3 (Table 2)",
}


def _free(r: dict) -> str:
    f = r.get("fitted_parameters", "")
    return FREE_SET_LABEL.get(f, f)


def _limits(r: dict) -> str:
    return ", ".join(p for p in HAPKE_PARAMS if r.get(p) and _at_limit(r, p))


def _table(rows: list[dict], spec: list[tuple[str, object]]) -> list[str]:
    head = [h for h, _ in spec]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for r in rows:
        cells = [(f(r) if callable(f) else r.get(f, "")) for _, f in spec]
        lines.append("| " + " | ".join(str(c).replace("|", "\\|") for c in cells) + " |")
    return lines


def _num(s: str) -> float | None:
    try:
        return float(s)
    except (TypeError, ValueError):
        return None


def _change(old: dict, new: dict, field: str) -> str:
    """'old → new (Δ ±x)' with the values as printed; Δ only when both are numbers."""
    a, b = old.get(field, ""), new.get(field, "")
    if not a and not b:
        return ""
    fa, fb = _num(a), _num(b)
    d = f" (Δ {fb - fa:+.4g})" if fa is not None and fb is not None else ""
    flag = lambda r: " ⚠" if r.get(field) and _at_limit(r, field) else ""  # noqa: E731
    return f"{a or '—'}{flag(old)} → {b or '—'}{flag(new)}{d}"


def old_vs_new(rows: list[dict], old: str = "v2", new: str = "v3_grv221108",
               weighting: str = "floor", new_shape: str = DEFAULT_SHAPE) -> list[str]:
    """One line per (region, case, dark cut) logged under both geometries; the new one on
    ``new_shape`` only (rows of the finer meshes have the same region, case and dark cut)."""
    pick = lambda g: {(_region(r), r["case"], r["dark_cut"]): r  # noqa: E731
                      for r in rows if r.get("geometry") == g and r["weighting"] == weighting
                      and (g != new or r.get("shape") == new_shape)}
    a, b = pick(old), pick(new)
    keys = sorted(set(a) & set(b))
    if not keys:
        return []
    spec = [("region", lambda k: k[0]), ("case", lambda k: k[1]), ("dark cut", lambda k: k[2])]
    fields = [("n_bins", "n_bins"), ("w", "w"), ("g", "g"), ("θ̄ (°)", "theta_bar"),
              ("h", "h"), ("B0", "B0"), ("χ²ν", "chi2_nu"),
              ("CV-RMSE % (budget)", "budget_cv_total_pct"),
              ("floor (I/F)", "systematic_floor_iof")]
    head = [h for h, _ in spec] + [h for h, _ in fields]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for k in keys:
        cells = [f(k) for _, f in spec] + [_change(a[k], b[k], f) for _, f in fields]
        lines.append("| " + " | ".join(c.replace("|", "\\|") for c in cells) + " |")
    return lines


def write_markdown(path: Path, rows: list[dict], csv_name: str) -> None:
    ident = [("notebook", lambda r: Path(r["notebook"]).name), ("region", _region),
             ("dark cut", "dark_cut"), ("case", "case"), ("weighting", "weighting")]
    params = ident + [
        ("free parameters", _free), ("cube", "cube"), ("n_bins", "n_bins"),
        ("w", lambda r: _pm(r, "w")), ("g", lambda r: _pm(r, "g")),
        ("θ̄ (°)", lambda r: _pm(r, "theta_bar")),
        ("B0", lambda r: _fixed_or_fitted(r, "B0")),
        ("h", lambda r: _fixed_or_fitted(r, "h")),
        ("χ²ν", "chi2_nu"), ("converged", "converged"), ("at limit", _limits),
    ]
    quality = ident + [
        ("CV-RMSE %", "cv_rmse_pct"), ("budget: CV-RMSE %", "budget_cv_total_pct"),
        ("fRMS %", "frms_pct"),
        ("CV_trend %", "cv_trend_pct"), ("CV_other %", "cv_other_pct"),
        ("floor (I/F)", "systematic_floor_iof"),
        ("floor % median", "systematic_floor_pct_median"),
        ("budget: geometry %", "budget_geometry_explained_pct"),
        ("budget: leftover %", "budget_nongeometric_leftover_pct"),
        ("leftover / noise", "budget_leftover_over_noise"),
        ("noise of bin means %", "budget_cv_noise_pct"),
    ]
    rows = sorted(rows, key=lambda r: (r.get("dark_cut", ""), r.get("notebook", ""),
                                       r.get("case", ""), r.get("weighting", "")))
    groups = sorted({(r.get("geometry", ""), r.get("shape", "")) for r in rows},
                    key=lambda g: (GEOMETRY_ORDER.get(g[0], len(GEOMETRY_ORDER)), g[0],
                                   SHAPE_ORDER.get(g[1], len(SHAPE_ORDER)), g[1]))
    limited = [r for r in rows if _limits(r)]
    text = [
        "# Hapke fit results by region",
        "",
        f"Generated from `{csv_name}` by `scripts/analysis/extract_notebook_results.py`;",
        "do not edit by hand. Values are copied verbatim from the notebooks' saved",
        "outputs; a blank cell means the notebook did not print that value. B0/h",
        "\"not fitted\" means they were held fixed, but their values were not printed.",
        "Uncertainties are 1σ from `LeastSquaresFitter` (covariance scaled by χ²ν).",
        "The CSV also has slopes, bias, BIC, the full CV budget and provenance",
        "(notebook sha256 and commit, Hapke module path, cube path).",
        "",
        "Geometry = the product the golden cube was built from (from the cube file name):",
        "`v3_grv221108` is the current Survey geometry; `v2` is superseded (misregistered",
        "by ~12 km, see CLAUDE.md \"Survey v3\") and kept for comparison only. Shape = the DSK it",
        "was traced with (also from the cube name): icq0256 is the production mesh.",
        "",
        "Cases (by the fitted parameters): case1 fits w, g, θ̄ with B0, h fixed; case2 also",
        "fits h; case3 fits all five (w, g, θ̄, B0, h), i.e. Li et al. (2013) disk-resolved Case 3",
        "(their Table 2; the four cases of their Table 3 are disk-integrated fits).",
        "",
        "**⚠ at limit**: the fitter reports the parameter on a bound (`*_edge` True); its",
        "error is then not defined (blank or NaN). The bounds applied are",
        "`HapkeModel.parameter_bounds()` (as of 2026-12-29: w 0-1, g -1-1, θ̄ 0-60°,",
        "B0 0-2, h 0.001-1); the notebooks' `bounds_case*` only draw the 100 start points",
        "of `run_multistart`, and starts outside the model bounds are clipped into them.",
        f"Rows with a parameter at a limit: {len(limited)}"
        + (": " + "; ".join(f"{r.get('geometry', '')} {r.get('shape', '')} {_region(r)} {r['case']} "
                            f"{r['weighting']} ({_limits(r)})" for r in limited)
           if limited else "") + ".",
        "",
    ]
    for g, s in groups:
        sub = [r for r in rows if (r.get("geometry", ""), r.get("shape", "")) == (g, s)]
        state = ("superseded, do not use" if g in SUPERSEDED_GEOMETRY
                 else "current" if g == "v3_grv221108" else "unlabelled")
        text += [
            f"## Geometry {g or '(blank)'}, shape {s or '(blank)'}: {state}",
            "",
            "### Fit parameters",
            "",
            *_table(sub, params),
            "",
            "### Fit quality, systematic floor and residual budget",
            "",
            *_table(sub, quality),
            "",
        ]
    comparison = old_vs_new(rows)
    if comparison:
        text += [
            f"## v2 vs v3_grv221108 ({DEFAULT_SHAPE}), floor weighting",
            "",
            "Rows of the same region, case and dark cut under both geometries. The v2 rows",
            "come from earlier runs of the same notebook files (`notebook_commit`,",
            "`notebook_sha256` in the CSV). Values as printed; Δ = v3 − v2; ⚠ = at a limit.",
            "",
            *comparison,
            "",
        ]
    path.write_text("\n".join(text))


def missing_report(rows: list[dict]) -> list[str]:
    """Fields left blank, grouped per notebook: blank in all rows vs some rows."""
    lines = []
    by_nb: dict[str, list[dict]] = {}
    for r in rows:
        by_nb.setdefault(r["notebook"], []).append(r)
    for nb, rs in by_nb.items():
        cols = [c for c in COLUMNS if c not in PROVENANCE]
        everywhere = [c for c in cols if all(not r.get(c) for r in rs)]
        lines.append(f"{nb}: not printed in any output: {', '.join(everywhere) or '-'}")
        for r in rs:
            part = [c for c in cols if not r.get(c) and c not in everywhere]
            if part:
                lines.append(f"  {r['case']}/{r['weighting']}: also blank: "
                             f"{', '.join(part)}")
    return lines


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--notebooks", nargs="+", default=[], type=Path)
    ap.add_argument("--label-only", action="store_true",
                    help="harvest nothing: only fill blank geometry/shape labels of the "
                         "rows already in --output and rewrite the Markdown")
    ap.add_argument("--dark-cut",
                    help="label for the dark-pixel cut the cubes were built with, "
                         "e.g. cos0.0156 (iof > 0.0156*cos i)")
    ap.add_argument("--output", required=True, type=Path, help="CSV log (appended)")
    ap.add_argument("--markdown", type=Path,
                    help="Markdown table (default: --output with .md suffix)")
    ap.add_argument("--replace", action="store_true",
                    help="overwrite rows whose key already exists instead of skipping")
    ap.add_argument("--cube-must-contain", metavar="TEXT",
                    help="only harvest notebooks whose printed cube file name contains "
                         "TEXT (e.g. _nocut), so a run on the wrong cube can't be logged "
                         "under this --dark-cut label; others are skipped, exit status 1")
    args = ap.parse_args(argv)

    if args.label_only == bool(args.notebooks):
        ap.error("give either --notebooks or --label-only")
    if args.notebooks and not args.dark_cut:
        ap.error("--notebooks needs --dark-cut")
    for p in args.notebooks:
        if not p.is_file():
            ap.error(f"notebook not found: {p}")
    new, warnings, rejected = build_rows(args.notebooks, args.dark_cut,
                                         args.cube_must_contain)
    existing, existing_cols = read_csv(args.output)
    labelled, problems = label_geometry(existing)
    warnings += problems
    if labelled:
        print(f"{args.output}: geometry labelled from the cube name on {labelled} existing "
              "rows (no other value changed)")
    labelled, problems = label_shape(existing)
    warnings += problems
    if labelled:
        print(f"{args.output}: shape labelled from the cube name on {labelled} existing "
              "rows (no other value changed)")
    merged, added, skipped, replaced = merge(existing, new, args.replace)
    write_csv(args.output, merged, existing_cols)
    md = args.markdown or args.output.with_suffix(".md")
    write_markdown(md, merged, args.output.name)

    print(f"{args.output}: {added} rows added, {replaced} replaced, "
          f"{len(skipped)} skipped as duplicates, {len(merged)} total; wrote {md}")
    for k in skipped:
        print(f"  duplicate key skipped (use --replace to overwrite): {k}")
    for r in rejected:
        print(f"REJECTED: {r}")
    for w in warnings:
        print(f"WARNING: {w}")
    print("\nValues not printed in the notebooks (left blank):")
    for ln in missing_report(new):
        print("  " + ln)
    return 1 if rejected else 0


if __name__ == "__main__":
    sys.exit(main())
