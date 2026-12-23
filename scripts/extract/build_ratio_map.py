"""Per-pixel measured/model I/F ratio maps on a lat/lon grid, one parquet per fit region.

For every orientation-PASS Survey image, each selected pixel's I/F is divided by the fixed
Hapke model evaluated at that pixel's own (incidence, emission, phase). The ratios are
aggregated per (latitude cell, longitude cell, image). No fitting is done: the parameters
come from a JSON config (default ``config/ratio_map_case1_floor_nocut.json``, one parameter
set per region).

Inputs and pixel selection are taken from ``build_golden_from_geometry.py``, not
re-implemented:

* images: ``select_images(<orientation CSV>, "PASS")``, read from
  ``<geometry-dir>/<image_id>_geometry.parquet`` in CSV order;
* pixels: ``pixel_filter_sql(i_max, e_max, min_iof_cos=0)``: silver cuts (i, e < 80),
  ``isfinite(iof) AND iof > 0``, NO dark cut, the region's i/e bounds and the spherical
  triangle filter. That is exactly the selection of the ``*_v2_nocut`` golden cubes.

Each image is read once. The union of all regions is selected with the widest bounds, and
each region is a flag column on that selection, written with the same SQL text
(``incidence < R AND emission < R``) that ``pixel_filter_sql`` uses.

Output, per region (``ratio_map_<phase>_<geometry>_<region>_cell<deg>deg.parquet``), one row
per (lat cell, lon cell, image):

    lat, lon              cell centre, deg. lat: planetocentric, [-90, 90].
                          lon: east-positive, [0, 360). The geometry stores
                          spiceypy.reclat longitudes in (-180, 180]; they are wrapped
                          with mod 360, so lon 359.5 is the cell [359, 360) = (-1, 0].
    image_id
    n_pixels              pixels in the cell (ratio and lat/lon finite)
    sum_iof, sum_model    sums of measured and model I/F (sum_iof / sum_model is the
                          pixel-weighted ratio of the cell)
    mean_ratio            mean of the per-pixel ratios iof / model
    std_ratio             sample std of the per-pixel ratios (ddof=1; NaN when n_pixels=1)
    mean_incidence, mean_emission, mean_phase   deg

The cell index is ``floor((lat + 90) / cell)`` and ``floor((lon mod 360) / cell)``; lat = +90
goes into the top cell. ``--cell-deg`` must divide 180 exactly.

Alongside each map:

* ``..._cell<deg>deg_bins<bin>deg.parquet``: the same pixels re-binned into the golden cube's
  (alpha, i, e) bins, with the binning SQL of ``binning_cubes.py`` (banker's rounding to bin
  centres), summed over all images, no minimum count applied. Columns alpha_grid, i_grid,
  e_grid, n_pixels, sum_iof, sum_iof2, sum_model, sum_ratio, mean_iof, mean_model. For
  validating against the golden cube (``scripts/diagnostics/validate_ratio_map.py``).
* ``..._images.csv``: per image, the raw rows, pixels in the union selection, and per region
  the pixels used and the pixels excluded (non-finite or non-positive model, non-finite
  lat/lon).
* ``..._run.json``: the build metadata (also stored in every parquet under the key
  ``ratio_map_build``). Written last: a directory without it holds an incomplete run.
  ``--overwrite`` deletes it first. Outputs of other region names are not touched.

Coordinate frame (geometry_engine.py defaults, recorded in the metadata; not stored in the
geometry files themselves): body-fixed ``IAU_VESTA`` from ``pck00010.tpc`` (BODY2000004 pole
RA 305.8 deg, Dec 41.4 deg, PM W = 292 + 1617.332776 d deg), which is also the frame of the
segments of ``vesta_gaskell_256_110825.bds``. This is not the Dawn-team "Claudia" system.

    import json, pyarrow.parquet as pq
    json.loads(pq.read_schema(path).metadata[b"ratio_map_build"])

Pilot (10 images) and full run (compute node only; refuses the login node):

    sbatch scripts/extract/submit_build_ratio_map.sh --limit-images 10 \\
        --output-dir /scratch/kaushim07/vesta_data/ratio_maps/pilot10
    sbatch scripts/extract/submit_build_ratio_map.sh
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
sys.path.insert(0, str(SCRIPT_DIR))
# The repo's own src/ first, so the model is the one at the recorded git commit.
sys.path.insert(0, str(REPO_ROOT / "src"))

import binning_cubes as bc  # noqa: E402
import build_golden_from_geometry as bg  # noqa: E402
from photometry.core.types import GeometryBatch  # noqa: E402
from photometry.models import hapke as hapke_module  # noqa: E402
from photometry.models.hapke import HapkeModel  # noqa: E402

DATA_ROOT = Path("/scratch/kaushim07/vesta_data")
DEFAULT_GEOMETRY_DIR = DATA_ROOT / "geometry/gaskell_dsk256_110825_v2/survey"
DEFAULT_ORIENTATION_CSV = DATA_ROOT / "geometry/gaskell_dsk256_110825_v2/orientation_recheck_1eda8de.csv"
DEFAULT_OUTPUT_DIR = DATA_ROOT / "ratio_maps"
DEFAULT_CONFIG = SCRIPT_DIR / "config" / "ratio_map_case1_floor_nocut.json"
DEFAULT_CELL_DEG = 1.0
METADATA_KEY = "ratio_map_build"
# Dark cut off: finite iof > 0 only (bg.POSITIVE_IOF_SQL is always applied).
MIN_IOF_COS = 0.0

COLUMNS = ["lat", "lon", "image_id", "n_pixels", "sum_iof", "sum_model", "mean_ratio",
           "std_ratio", "mean_incidence", "mean_emission", "mean_phase"]
BIN_COLUMNS = ["alpha_grid", "i_grid", "e_grid", "n_pixels", "sum_iof", "sum_iof2",
               "sum_model", "sum_ratio", "mean_iof", "mean_model"]
GEOMETRY_COLUMNS = ["image_id", "iof", "incidence", "emission", "phase", "latitude",
                    "longitude"]

FRAME = {
    "body_fixed_frame": "IAU_VESTA",
    "pck": "pck00010.tpc: BODY2000004_POLE_RA 305.8, POLE_DEC 41.4, PM 292 + 1617.332776 d",
    "dsk": "vesta_gaskell_256_110825.bds (segment frame IAU_VESTA)",
    "latitude": "planetocentric (spiceypy.reclat of the sincpt surface point), deg",
    "longitude": "east-positive, wrapped from reclat's (-180, 180] to [0, 360), deg",
    "lat_lon_columns": "cell centres",
    "source": "geometry_engine.GeometryEngine defaults (body_fixed_frame='IAU_VESTA'), "
              "dawn_dynamic.tm; not stored in the geometry parquets",
}


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Region:
    name: str
    incidence_max: float
    emission_max: float
    w: float
    g: float
    theta_bar: float  # deg (HapkeModel converts internally)
    golden_cube: str | None = None


def load_config(path: Path) -> dict:
    """Read and check the parameter config. Returns the raw dict with ``regions`` replaced
    by a list of Region."""
    cfg = json.loads(Path(path).read_text())
    for key in ("model", "fixed_parameters", "regions", "units"):
        if key not in cfg:
            raise ValueError(f"{path}: missing key {key!r}")
    if cfg["units"].get("theta_bar") != "deg":
        raise ValueError(f"{path}: units.theta_bar must be 'deg' (HapkeModel takes degrees)")
    model = cfg["model"]
    if model.get("class") != "photometry.models.hapke.HapkeModel":
        raise ValueError(f"{path}: only photometry.models.hapke.HapkeModel is supported")
    for flag in ("enable_shoe", "enable_roughness", "isotropic_h"):
        if not isinstance(model.get(flag), bool):
            raise ValueError(f"{path}: model.{flag} must be true/false")
    if not model["enable_roughness"]:
        raise ValueError(f"{path}: regions give theta_bar but enable_roughness is false")
    if model["enable_shoe"] and set(cfg["fixed_parameters"]) != {"B0", "h"}:
        raise ValueError(f"{path}: fixed_parameters must be exactly B0 and h")
    regions = []
    for r in cfg["regions"]:
        missing = {"name", "incidence_max", "emission_max", "w", "g", "theta_bar"} - set(r)
        if missing:
            raise ValueError(f"{path}: region {r.get('name')} lacks {sorted(missing)}")
        reg = Region(name=str(r["name"]), incidence_max=float(r["incidence_max"]),
                     emission_max=float(r["emission_max"]), w=float(r["w"]), g=float(r["g"]),
                     theta_bar=float(r["theta_bar"]), golden_cube=r.get("golden_cube"))
        if not (0 < reg.incidence_max <= bg.SILVER_MAX_INCIDENCE
                and 0 < reg.emission_max <= bg.SILVER_MAX_EMISSION):
            raise ValueError(f"{path}: region {reg.name}: bounds must be in (0, 80]")
        if not (0.0 <= reg.theta_bar <= 60.0):
            raise ValueError(f"{path}: region {reg.name}: theta_bar {reg.theta_bar} not in "
                             "[0, 60] deg")
        regions.append(reg)
    names = [r.name for r in regions]
    if not regions or len(set(names)) != len(names):
        raise ValueError(f"{path}: regions must be non-empty with unique names")
    return {**cfg, "regions": regions}


def make_model(cfg: dict, region: Region) -> HapkeModel:
    m = cfg["model"]
    model = HapkeModel(
        enable_shoe=m["enable_shoe"], enable_roughness=m["enable_roughness"],
        isotropic_h=m["isotropic_h"], fixed_parameters=dict(cfg["fixed_parameters"]),
        parameters={"w": region.w, "g": region.g, "theta_bar": region.theta_bar},
    )
    expected = {"w": region.w, "g": region.g, "theta_bar": region.theta_bar,
                **cfg["fixed_parameters"]}
    if model.parameters != expected:  # __post_init__ must not have substituted defaults
        raise RuntimeError(f"model parameters {model.parameters} != config {expected}")
    return model


# ---------------------------------------------------------------------------
# Pure helpers (unit-tested)
# ---------------------------------------------------------------------------


def grid_shape(cell_deg: float) -> tuple[int, int]:
    if not cell_deg > 0:
        raise ValueError(f"cell_deg={cell_deg} must be > 0 and divide 180 exactly")
    nlat = round(180.0 / cell_deg)
    if abs(180.0 / cell_deg - nlat) > 1e-9:
        raise ValueError(f"cell_deg={cell_deg} must divide 180 exactly")
    return nlat, 2 * nlat


def cell_indices(lat, lon, cell_deg: float) -> tuple[np.ndarray, np.ndarray]:
    """(lat index, lon index). lat in [-90, 90] (lat = 90 -> top cell); lon in any range,
    wrapped east-positive into [0, 360)."""
    nlat, nlon = grid_shape(cell_deg)
    lat = np.asarray(lat, dtype=np.float64)
    lon = np.asarray(lon, dtype=np.float64)
    if not (np.all(np.isfinite(lat)) and np.all(np.isfinite(lon))):
        raise ValueError("non-finite lat/lon (filter them first)")
    if np.any(np.abs(lat) > 90.0 + 1e-4):
        raise ValueError(f"latitude outside [-90, 90]: {lat[np.abs(lat) > 90.0 + 1e-4][:5]}")
    ilat = np.clip(np.floor((lat + 90.0) / cell_deg).astype(np.int64), 0, nlat - 1)
    lon360 = np.mod(lon, 360.0)
    lon360 = np.where(lon360 >= 360.0, lon360 - 360.0, lon360)  # mod(-1e-14, 360) == 360.0
    ilon = np.clip(np.floor(lon360 / cell_deg).astype(np.int64), 0, nlon - 1)
    return ilat, ilon


def cell_centres(ilat: np.ndarray, ilon: np.ndarray, cell_deg: float):
    return -90.0 + (ilat + 0.5) * cell_deg, (ilon + 0.5) * cell_deg


def aggregate_cells(image_id: str, lat, lon, iof, model, incidence, emission, phase,
                    cell_deg: float) -> pd.DataFrame:
    """One row per occupied cell of one image. All inputs are per-pixel, same length; the
    caller has already removed pixels with a non-finite ratio or lat/lon."""
    iof = np.asarray(iof, dtype=np.float64)
    model = np.asarray(model, dtype=np.float64)
    if len(iof) == 0:
        return pd.DataFrame({c: pd.Series(dtype="float64") for c in COLUMNS}).astype(
            {"image_id": "object", "n_pixels": "int64"})
    _, nlon = grid_shape(cell_deg)
    ilat, ilon = cell_indices(lat, lon, cell_deg)
    keys, inv = np.unique(ilat * nlon + ilon, return_inverse=True)
    n = np.bincount(inv, minlength=len(keys))

    def total(x):
        return np.bincount(inv, weights=np.asarray(x, dtype=np.float64), minlength=len(keys))

    ratio = iof / model
    mean_ratio = total(ratio) / n
    dev = ratio - mean_ratio[inv]  # two-pass variance
    with np.errstate(invalid="ignore", divide="ignore"):
        std_ratio = np.where(n > 1, np.sqrt(total(dev * dev) / (n - 1)), np.nan)
    lat_c, lon_c = cell_centres(keys // nlon, keys % nlon, cell_deg)
    return pd.DataFrame({
        "lat": lat_c, "lon": lon_c, "image_id": image_id, "n_pixels": n.astype(np.int64),
        "sum_iof": total(iof), "sum_model": total(model), "mean_ratio": mean_ratio,
        "std_ratio": std_ratio, "mean_incidence": total(incidence) / n,
        "mean_emission": total(emission) / n, "mean_phase": total(phase) / n,
    })[COLUMNS]


def aggregate_bins(alpha_grid, i_grid, e_grid, iof, model) -> pd.DataFrame:
    """Per (alpha, i, e) bin sums for one image (bins labelled by binning_cubes' SQL)."""
    iof = np.asarray(iof, dtype=np.float64)
    model = np.asarray(model, dtype=np.float64)
    df = pd.DataFrame({"alpha_grid": alpha_grid, "i_grid": i_grid, "e_grid": e_grid,
                       "iof": iof, "iof2": iof * iof, "model": model, "ratio": iof / model})
    g = df.groupby(["alpha_grid", "i_grid", "e_grid"], sort=False)
    out = g.agg(n_pixels=("iof", "size"), sum_iof=("iof", "sum"), sum_iof2=("iof2", "sum"),
                sum_model=("model", "sum"), sum_ratio=("ratio", "sum")).reset_index()
    out["n_pixels"] = out["n_pixels"].astype(np.int64)
    return out


def combine_bins(parts: list[pd.DataFrame]) -> pd.DataFrame:
    if not parts:
        return pd.DataFrame({c: pd.Series(dtype="float64") for c in BIN_COLUMNS})
    allb = pd.concat(parts, ignore_index=True)
    out = (allb.groupby(["alpha_grid", "i_grid", "e_grid"], sort=True)
           [["n_pixels", "sum_iof", "sum_iof2", "sum_model", "sum_ratio"]].sum().reset_index())
    out["mean_iof"] = out["sum_iof"] / out["n_pixels"]
    out["mean_model"] = out["sum_model"] / out["n_pixels"]
    return out[BIN_COLUMNS]


def selection_sql(table: str, regions: list[Region], bin_deg: float) -> str:
    """One query over one image: the union selection (widest bounds) plus a flag per
    region and the golden-cube bin labels."""
    i_max = max(r.incidence_max for r in regions)
    e_max = max(r.emission_max for r in regions)
    where = bg.pixel_filter_sql(i_max, e_max, MIN_IOF_COS)
    rnd = bc.bankers_round_expr
    flags = ",\n        ".join(
        f"(incidence < {r.incidence_max:g} AND emission < {r.emission_max:g}) AS in_{k}"
        for k, r in enumerate(regions))
    return f"""
    SELECT iof, incidence, emission, phase, latitude, longitude,
        {rnd('phase', bin_deg)} AS alpha_grid,
        {rnd('incidence', bin_deg)} AS i_grid,
        {rnd('emission', bin_deg)} AS e_grid,
        {flags}
    FROM {table}
    WHERE {where}
    """


# ---------------------------------------------------------------------------
# Per-image work (runs in worker processes)
# ---------------------------------------------------------------------------

_CON = None


def _connection():
    global _CON
    if _CON is None:
        _CON = duckdb.connect()
        _CON.execute("SET threads=1")
    return _CON


def process_image(job: tuple) -> dict:
    """Read one geometry parquet once and build every region's cells and bins."""
    image_id, path, cfg, cell_deg, bin_deg = job
    regions: list[Region] = cfg["regions"]
    tbl = pq.read_table(path, columns=GEOMETRY_COLUMNS)
    ids = tbl.column("image_id").unique().to_pylist()
    # Pixel/geometry rows must belong to the image we think they do. A 0-row file is an
    # empty image (it contributes nothing, as in the golden builder), not an error.
    if ids not in ([image_id], []):
        raise RuntimeError(f"{path}: image_id column {ids[:3]} != expected {image_id}")
    con = _connection()
    con.register("img", tbl)
    try:
        raw = con.execute(selection_sql("img", regions, bin_deg)).fetchnumpy()
    finally:
        con.unregister("img")
    # fetchnumpy returns masked arrays where there are NULLs; np.asarray would drop the mask.
    # NULL lat/lon -> NaN (counted as excluded below); a NULL anywhere else is an error
    # (iof and the angles cannot be NULL after the WHERE clause).
    sel = {}
    for name, arr in raw.items():
        if np.ma.isMaskedArray(arr) and np.ma.getmaskarray(arr).any():
            if name not in ("latitude", "longitude"):
                raise RuntimeError(f"{path}: NULL values in column {name}")
            arr = arr.astype(np.float64).filled(np.nan)
        sel[name] = np.ma.getdata(arr)
    stats = {"image_id": image_id, "n_rows_raw": tbl.num_rows, "n_union": len(sel["iof"])}
    out = {}
    for k, region in enumerate(regions):
        m = np.asarray(sel[f"in_{k}"], dtype=bool)
        iof = np.asarray(sel["iof"][m], dtype=np.float64)
        inc = np.asarray(sel["incidence"][m], dtype=np.float64)
        emi = np.asarray(sel["emission"][m], dtype=np.float64)
        pha = np.asarray(sel["phase"][m], dtype=np.float64)
        lat = np.asarray(sel["latitude"][m], dtype=np.float64)
        lon = np.asarray(sel["longitude"][m], dtype=np.float64)
        if len(iof):
            geom = GeometryBatch(incidence=np.deg2rad(inc), emission=np.deg2rad(emi),
                                 phase=np.deg2rad(pha))
            model = np.asarray(make_model(cfg, region).reflectance(geom), dtype=np.float64)
        else:
            model = np.empty(0)
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio_ok = np.isfinite(iof / model) & (model > 0)
        latlon_ok = np.isfinite(lat) & np.isfinite(lon)
        ok = ratio_ok & latlon_ok
        cells = aggregate_cells(image_id, lat[ok], lon[ok], iof[ok], model[ok], inc[ok],
                                emi[ok], pha[ok], cell_deg)
        bins = aggregate_bins(sel["alpha_grid"][m][ok], sel["i_grid"][m][ok],
                              sel["e_grid"][m][ok], iof[ok], model[ok])
        stats[f"n_{region.name}"] = int(ok.sum())
        stats[f"n_bad_model_{region.name}"] = int((~ratio_ok).sum())
        stats[f"n_bad_latlon_{region.name}"] = int((ratio_ok & ~latlon_ok).sum())
        out[region.name] = (cells, bins)
    return {"stats": stats, "regions": out}


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def output_paths(output_dir: Path, geometry_dir: Path, regions: list[Region],
                 cell_deg: float, bin_deg: float) -> dict:
    tag = f"{geometry_dir.name}_{geometry_dir.parent.name}"  # survey_gaskell_dsk256_110825_v2
    cell = f"{cell_deg:g}".replace(".", "p")
    binw = f"{bin_deg:g}".replace(".", "p")
    stem = f"ratio_map_{tag}"
    paths = {"run_json": output_dir / f"{stem}_cell{cell}deg_run.json",
             "images_csv": output_dir / f"{stem}_cell{cell}deg_images.csv"}
    for r in regions:
        paths[("map", r.name)] = output_dir / f"{stem}_{r.name}_cell{cell}deg.parquet"
        paths[("bins", r.name)] = output_dir / f"{stem}_{r.name}_cell{cell}deg_bins{binw}deg.parquet"
    return paths


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--geometry-dir", type=Path, default=DEFAULT_GEOMETRY_DIR)
    p.add_argument("--orientation-csv", type=Path, default=DEFAULT_ORIENTATION_CSV)
    p.add_argument("--status", default="PASS", help="Orientation status to keep")
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG,
                   help="JSON with the model settings and per-region parameters")
    p.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    p.add_argument("--cell-deg", type=float, default=DEFAULT_CELL_DEG,
                   help="lat/lon cell size, deg (must divide 180)")
    p.add_argument("--bin-size", type=float, default=bc.DEFAULT_BIN_DEG,
                   help="(alpha, i, e) bin width of the validation bins, deg")
    p.add_argument("--limit-images", type=int, default=None,
                   help="Use only the first N images of the orientation CSV (pilot)")
    p.add_argument("--workers", type=int, default=None,
                   help="Worker processes (default: SLURM_CPUS_PER_TASK, else 1)")
    p.add_argument("--stage-dir", type=Path, default=None,
                   help="Copy inputs chunk by chunk to this node-local dir first "
                        "(per-file watchdog, as in build_golden_from_geometry.py)")
    p.add_argument("--stage-timeout", type=float, default=60.0)
    p.add_argument("--stage-passes", type=int, default=3)
    p.add_argument("--allow-missing", action="store_true",
                   help="Skip images that are absent/unstageable instead of failing")
    p.add_argument("--overwrite", action="store_true", help="Replace existing outputs")
    p.add_argument("--allow-login-node", action="store_true",
                   help="Bypass the login-node guard (tests only)")
    args = p.parse_args(argv)
    try:
        grid_shape(args.cell_deg)
    except ValueError as exc:
        p.error(str(exc))
    if args.limit_images is not None and args.limit_images < 1:
        p.error("--limit-images must be >= 1")
    return args


def _write_parquet(df: pd.DataFrame, path: Path, meta: dict, local_dir: Path) -> None:
    table = pa.Table.from_pandas(df, preserve_index=False)
    md = dict(table.schema.metadata or {})
    md[METADATA_KEY.encode()] = json.dumps(meta).encode()
    table = table.replace_schema_metadata(md)
    local = local_dir / path.name
    t0 = time.time()
    pq.write_table(table, local)
    t1 = time.time()
    tmp = path.with_name(path.name + ".tmp")
    shutil.copyfile(local, tmp)
    tmp.replace(path)
    local.unlink()
    print(f"    wrote {path.name}: {local_dir.name} {t1 - t0:.1f} s, copy to output "
          f"{time.time() - t1:.1f} s", flush=True)


def main(argv=None) -> int:
    args = parse_args(argv)
    if not args.allow_login_node:
        bc.guard_against_login_node()
    t_start = time.time()

    cfg = load_config(args.config)
    regions: list[Region] = cfg["regions"]
    geometry_dir = args.geometry_dir.resolve()
    csv_path = args.orientation_csv.resolve()
    output_dir = args.output_dir.resolve()
    paths = output_paths(output_dir, geometry_dir, regions, args.cell_deg, args.bin_size)
    existing = [str(p) for p in paths.values() if p.exists()]
    if existing and not args.overwrite:
        print("Output exists, not overwritten (use --overwrite):\n  " + "\n  ".join(existing),
              file=sys.stderr)
        return 3
    # run.json is written last and marks a complete run. Remove the old one before anything
    # else is replaced, so a run killed half-way leaves no run.json next to mixed outputs.
    if args.overwrite:
        paths["run_json"].unlink(missing_ok=True)

    ids = bg.select_images(csv_path, args.status)
    n_status = len(ids)
    if args.limit_images is not None:
        ids = ids[:args.limit_images]
    srcs = {i: geometry_dir / f"{i}_geometry.parquet" for i in ids}
    print(f"orientation {args.status}: {n_status} images ({csv_path}); using {len(ids)}",
          flush=True)
    absent = [i for i in ids if not srcs[i].exists()]
    if absent:
        print(f"{len(absent)} image(s) absent: {absent[:10]}", file=sys.stderr)
        if not args.allow_missing:
            return 2

    workers = args.workers or int(os.environ.get("SLURM_CPUS_PER_TASK", 1))
    stage_dir = args.stage_dir.resolve() if args.stage_dir is not None else None
    if stage_dir is not None:
        stage_dir.mkdir(parents=True, exist_ok=True)
    todo = [i for i in ids if i not in absent]
    chunk = max(4 * workers, 16)
    cell_parts = {r.name: [] for r in regions}
    bin_parts = {r.name: [] for r in regions}
    stats, unstaged = [], []

    pool = ProcessPoolExecutor(max_workers=workers) if workers > 1 else None
    try:
        for c0 in range(0, len(todo), chunk):
            part = todo[c0:c0 + chunk]
            if stage_dir is not None:
                staged = bg.stage_files([srcs[i] for i in part], stage_dir / "inputs",
                                        args.stage_timeout, args.stage_passes)
                readable = {i: staged[srcs[i]] for i in part if srcs[i] in staged}
                lost = [i for i in part if i not in readable]
                if lost:
                    print(f"{len(lost)} image(s) not staged: {lost[:10]}", file=sys.stderr)
                    if not args.allow_missing:
                        return 2
                    unstaged += lost
            else:
                readable = {i: srcs[i] for i in part}
            jobs = [(i, str(readable[i]), cfg, args.cell_deg, args.bin_size)
                    for i in part if i in readable]
            results = pool.map(process_image, jobs) if pool else map(process_image, jobs)
            for res in results:
                stats.append(res["stats"])
                for name, (cells, bins) in res["regions"].items():
                    cell_parts[name].append(cells)
                    bin_parts[name].append(bins)
            if stage_dir is not None:
                for p in readable.values():
                    Path(p).unlink(missing_ok=True)
            print(f"  {min(c0 + chunk, len(todo))}/{len(todo)} images "
                  f"({time.time() - t_start:.0f} s)", flush=True)
    finally:
        if pool:
            pool.shutdown()

    used = [s["image_id"] for s in stats]
    if not used:
        print("No input images.", file=sys.stderr)
        return 2
    stats_df = pd.DataFrame(stats)
    model_dir = Path(hapke_module.__file__).resolve().parent
    tracked = [Path(__file__).name, "build_golden_from_geometry.py", "binning_cubes.py",
               str(args.config.resolve()), str(model_dir / "hapke.py"),
               str(model_dir / "base.py"), str(model_dir.parent / "core" / "types.py")]
    git_meta = bg.git_state(SCRIPT_DIR, tracked)
    git_meta["git_dirty_checked_paths"] = tracked
    if git_meta["git_script_dirty"] is None:  # e.g. a config outside the repo
        print("WARNING: git dirty check failed for", tracked, file=sys.stderr)
    meta = {
        "builder": "scripts/extract/build_ratio_map.py",
        **git_meta,
        "built_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "input_dir": str(geometry_dir),
        "orientation_csv": str(csv_path),
        "orientation_csv_sha256": bg.sha256_file(csv_path),
        "orientation_status": args.status,
        "n_images_status": n_status,
        "limit_images": args.limit_images,
        "n_images": len(used),
        "image_ids_sha256": bg.sha256_ids(used),
        "missing_images": absent + unstaged,
        "config": str(args.config.resolve()),
        "config_sha256": bg.sha256_file(args.config.resolve()),
        "model": cfg["model"],
        "model_module": str(Path(hapke_module.__file__).resolve()),
        "fixed_parameters": cfg["fixed_parameters"],
        "units": cfg["units"],
        "regions": [asdict(r) for r in regions],
        "cell_deg": args.cell_deg,
        "bin_deg": args.bin_size,
        "min_iof_cos": MIN_IOF_COS,
        "silver_incidence_max": bg.SILVER_MAX_INCIDENCE,
        "silver_emission_max": bg.SILVER_MAX_EMISSION,
        "triangle_tol_deg": bc.TRIANGLE_TOL_DEG,
        "std_ratio_ddof": 1,
        "frame": FRAME,
        "duckdb_version": duckdb.__version__,
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    # Written on local disk first, then copied into place via .tmp + rename.
    local_dir = Path(tempfile.mkdtemp(prefix="ratio_map_", dir=stage_dir))
    region_summary = {}
    for r in regions:
        cells = pd.concat(cell_parts[r.name], ignore_index=True)
        bins = combine_bins(bin_parts[r.name])
        totals = {
            "n_rows": len(cells),
            "n_pixels": int(stats_df[f"n_{r.name}"].sum()),
            "n_excluded_bad_model": int(stats_df[f"n_bad_model_{r.name}"].sum()),
            "n_excluded_bad_latlon": int(stats_df[f"n_bad_latlon_{r.name}"].sum()),
            "where": " ".join(bg.pixel_filter_sql(r.incidence_max, r.emission_max,
                                                  MIN_IOF_COS).split()),
        }
        region_summary[r.name] = totals
        rmeta = {**meta, "region": asdict(r), **totals}
        _write_parquet(cells, paths[("map", r.name)], rmeta, local_dir)
        _write_parquet(bins, paths[("bins", r.name)], rmeta, local_dir)
        print(f"{r.name}: {totals['n_rows']:,} rows, {totals['n_pixels']:,} px "
              f"(excluded: model {totals['n_excluded_bad_model']}, lat/lon "
              f"{totals['n_excluded_bad_latlon']}) -> {paths[('map', r.name)]}", flush=True)
    local_dir.rmdir()

    stats_df.to_csv(paths["images_csv"].with_name(paths["images_csv"].name + ".tmp"),
                    index=False)
    paths["images_csv"].with_name(paths["images_csv"].name + ".tmp").replace(paths["images_csv"])
    run = {**meta, "region_totals": region_summary, "elapsed_s": round(time.time() - t_start, 1),
           "workers": workers}
    tmp_json = paths["run_json"].with_name(paths["run_json"].name + ".tmp")
    tmp_json.write_text(json.dumps(run, indent=2))
    tmp_json.replace(paths["run_json"])
    print(f"done in {time.time() - t_start:.0f} s, {len(used)} images", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
