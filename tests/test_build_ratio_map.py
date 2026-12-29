"""Tests for scripts/extract/build_ratio_map.py on synthetic geometry parquets.

Expected values are computed here independently of the script: the cell of each pixel with
this file's own floor arithmetic, the region cuts from their written definition, the bins
with build_golden_from_geometry.build_sql (the golden cube's own SQL). The Hapke model is
not under test here (see test_hapke_*); it is the "truth" the I/F is generated from.

Float tolerances: the geometry files store I/F and angles as float32, as the real ones do.
The test generates I/F = model(float32 angles) in float64 and stores it as float32, so the
per-pixel ratio read back is fl32(m)/m, within 2**-24 (5.96e-8) of the truth; sums and means
of such ratios in float64 add only ~1e-16 relative per pixel. RATIO_TOL = 2**-23 leaves a
factor of 2 for that.
"""

from __future__ import annotations

import csv
import importlib.util
import json
import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = PROJECT_ROOT / "scripts" / "extract" / "build_ratio_map.py"
_spec = importlib.util.spec_from_file_location("build_ratio_map", SCRIPT_PATH)
rm = importlib.util.module_from_spec(_spec)
sys.modules["build_ratio_map"] = rm  # dataclasses (and pickling) look the module up here
_spec.loader.exec_module(rm)
bg = rm.bg  # build_golden_from_geometry, as the script imports it

from photometry.core.types import GeometryBatch  # noqa: E402
from photometry.models.hapke import HapkeModel  # noqa: E402

RATIO_TOL = 2.0 ** -23
CFG = rm.load_config(rm.DEFAULT_CONFIG)
REGIONS = CFG["regions"]


# ---------------------------------------------------------------------------
# synthetic data
# ---------------------------------------------------------------------------


def _truth_model(region, inc_deg, emi_deg, pha_deg) -> np.ndarray:
    """Hapke I/F built here from the config values (not via rm.make_model)."""
    m = HapkeModel(enable_shoe=True, enable_roughness=True, isotropic_h=False,
                   fixed_parameters={"B0": 1.03, "h": 0.04},
                   parameters={"w": region.w, "g": region.g, "theta_bar": region.theta_bar})
    geom = GeometryBatch(incidence=np.deg2rad(np.asarray(inc_deg, np.float64)),
                         emission=np.deg2rad(np.asarray(emi_deg, np.float64)),
                         phase=np.deg2rad(np.asarray(pha_deg, np.float64)))
    return np.asarray(m.reflectance(geom), np.float64)


def _geometry(n: int, rng, i_max: float = 79.0, e_max: float = 79.0):
    """Valid (i, e, alpha) in degrees, as float32: alpha from a random azimuth kept away
    from 0 and pi, so float32 rounding never touches the triangle bounds."""
    i = rng.uniform(1.0, i_max, n)
    e = rng.uniform(1.0, e_max, n)
    psi = rng.uniform(0.05, np.pi - 0.05, n)
    ir, er = np.deg2rad(i), np.deg2rad(e)
    a = np.rad2deg(np.arccos(np.cos(ir) * np.cos(er) + np.sin(ir) * np.sin(er) * np.cos(psi)))
    return (i.astype(np.float32), e.astype(np.float32), a.astype(np.float32))


def _latlon_in_cells(n: int, rng, cell_deg: float):
    """Pixels strictly inside random cells (>= 1% of a cell from any edge). Returns float32
    lat, lon in reclat's (-180, 180] convention plus the expected cell indices."""
    nlat, nlon = int(round(180 / cell_deg)), int(round(360 / cell_deg))
    ilat = rng.integers(0, nlat, n)
    ilon = rng.integers(0, nlon, n)
    lat = -90.0 + (ilat + rng.uniform(0.01, 0.99, n)) * cell_deg
    lon360 = (ilon + rng.uniform(0.01, 0.99, n)) * cell_deg
    lon = np.where(lon360 > 180.0, lon360 - 360.0, lon360)
    return lat.astype(np.float32), lon.astype(np.float32), ilat, ilon


def _write_image(gdir: Path, image_id: str, iof, inc, emi, pha, lat, lon) -> None:
    n = len(iof)
    pd.DataFrame({
        "image_id": [image_id] * n,
        "pixel_x": np.arange(n, dtype=np.int32) % 1024,
        "pixel_y": np.arange(n, dtype=np.int32) // 1024,
        "iof": np.asarray(iof, np.float32),
        "incidence": np.asarray(inc, np.float32),
        "emission": np.asarray(emi, np.float32),
        "phase": np.asarray(pha, np.float32),
        "latitude": np.asarray(lat, np.float32),
        "longitude": np.asarray(lon, np.float32),
    }).to_parquet(gdir / f"{image_id}_geometry.parquet", index=False)


def _layout(tmp_path: Path, statuses: dict[str, str]) -> tuple[Path, Path, Path]:
    gdir = tmp_path / "geom_v2" / "survey"
    gdir.mkdir(parents=True)
    csv_path = tmp_path / "geom_v2" / "orientation.csv"
    pd.DataFrame({"image_id": list(statuses), "status": list(statuses.values())}).to_csv(
        csv_path, index=False)
    return gdir, csv_path, tmp_path / "out"


def _run(gdir, csv_path, out, *extra) -> int:
    return rm.main(["--geometry-dir", str(gdir), "--orientation-csv", str(csv_path),
                    "--output-dir", str(out), "--workers", "1", "--allow-login-node", *extra])


def _paths(gdir, out, cell_deg=1.0):
    return rm.output_paths(out.resolve(), gdir.resolve(), REGIONS, cell_deg, 5.0)


# ---------------------------------------------------------------------------
# 1. I/F = model -> ratio = 1, and only with that region's parameters
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("k", range(len(REGIONS)))
def test_ratio_is_one_when_iof_equals_model(tmp_path, k) -> None:
    rng = np.random.default_rng(10 + k)
    gdir, csv_path, out = _layout(tmp_path, {"IMG_A": "PASS", "IMG_B": "PASS"})
    for image_id in ("IMG_A", "IMG_B"):
        inc, emi, pha = _geometry(3000, rng)
        lat, lon, _, _ = _latlon_in_cells(3000, rng, 5.0)
        iof = _truth_model(REGIONS[k], inc, emi, pha)
        assert np.all(iof > 0)
        _write_image(gdir, image_id, iof, inc, emi, pha, lat, lon)
    assert _run(gdir, csv_path, out, "--cell-deg", "5") == 0
    paths = _paths(gdir, out, 5.0)

    own = pd.read_parquet(paths[("map", REGIONS[k].name)])
    assert len(own) > 100 and set(own["image_id"]) == {"IMG_A", "IMG_B"}
    assert np.max(np.abs(own["mean_ratio"] - 1)) < RATIO_TOL
    assert np.max(np.abs(own["sum_iof"] / own["sum_model"] - 1)) < RATIO_TOL
    assert np.nanmax(own["std_ratio"]) < RATIO_TOL
    for j, other in enumerate(REGIONS):
        if j == k:
            continue
        # Same pixels, other parameters: the ratio must differ, so a region/parameter
        # mix-up cannot pass the check above.
        df = pd.read_parquet(paths[("map", other.name)])
        assert np.max(np.abs(df["mean_ratio"] - 1)) > 1e-3, other.name


# ---------------------------------------------------------------------------
# 2. I/F = model x albedo(cell) -> the albedo comes back in the right cell
# ---------------------------------------------------------------------------


def _albedo(ilat, ilon, nlon):
    """Distinct value per cell: 0.5 + cell_number / n_cells, spacing >= 1/64800 >> tol."""
    nlat = nlon // 2
    return 0.5 + (ilat * nlon + ilon) / (nlat * nlon)


@pytest.mark.parametrize("cell_deg", [1.0, 5.0])
def test_albedo_pattern_recovered_in_the_right_cells(tmp_path, cell_deg) -> None:
    rng = np.random.default_rng(42)
    nlon = int(round(360 / cell_deg))
    region = REGIONS[-1]  # i, e < 80: every generated pixel is inside
    gdir, csv_path, out = _layout(tmp_path, {"IMG_A": "PASS", "IMG_B": "PASS"})
    expected = []
    for image_id in ("IMG_A", "IMG_B"):
        inc, emi, pha = _geometry(20000, rng)
        lat, lon, ilat, ilon = _latlon_in_cells(20000, rng, cell_deg)
        albedo = _albedo(ilat, ilon, nlon)
        model = _truth_model(region, inc, emi, pha)
        _write_image(gdir, image_id, model * albedo, inc, emi, pha, lat, lon)
        expected.append(pd.DataFrame({
            "image_id": image_id, "lat": -90.0 + (ilat + 0.5) * cell_deg,
            "lon": (ilon + 0.5) * cell_deg, "albedo": albedo, "inc": inc.astype(np.float64),
        }))
    assert _run(gdir, csv_path, out, "--cell-deg", f"{cell_deg:g}") == 0

    got = pd.read_parquet(_paths(gdir, out, cell_deg)[("map", region.name)])
    exp = (pd.concat(expected).groupby(["image_id", "lat", "lon"])
           .agg(n=("albedo", "size"), albedo=("albedo", "first"),
                albedo_spread=("albedo", "std"), inc=("inc", "mean")).reset_index())
    assert np.nanmax(exp["albedo_spread"].fillna(0)) == 0  # one albedo per cell, by design
    both = exp.merge(got, on=["image_id", "lat", "lon"], how="outer", indicator=True)
    assert (both["_merge"] == "both").all(), both[both["_merge"] != "both"].head()
    assert (both["n"] == both["n_pixels"]).all()
    # the right value in the right cell, both as a mean of ratios and a ratio of sums
    assert np.max(np.abs(both["mean_ratio"] / both["albedo"] - 1)) < RATIO_TOL
    assert np.max(np.abs(both["sum_iof"] / both["sum_model"] / both["albedo"] - 1)) < RATIO_TOL
    # float32 angles averaged in float64 (summation order only)
    np.testing.assert_allclose(both["mean_incidence"], both["inc"], rtol=1e-12)
    assert got["lon"].between(0, 360, inclusive="left").all()
    assert got["lat"].between(-90, 90).all()


# ---------------------------------------------------------------------------
# 3. longitude wrap at 0/360 and the poles
# ---------------------------------------------------------------------------


def test_cell_indices_longitude_wrap_and_poles() -> None:
    lon = np.array([-180.0, -179.5, -0.5, 0.0, 0.5, 179.5, 180.0, 359.5, 360.0, 720.25])
    _, ilon = rm.cell_indices(np.zeros_like(lon), lon, 1.0)
    #   -180 and +180 are the same meridian -> the same cell [180, 181)
    assert ilon.tolist() == [180, 180, 359, 0, 0, 179, 180, 359, 0, 0]
    lat = np.array([-90.0, -89.5, -0.5, 0.0, 89.5, 90.0])
    ilat, _ = rm.cell_indices(lat, np.zeros_like(lat), 1.0)
    assert ilat.tolist() == [0, 0, 89, 90, 179, 179]  # lat = +90 goes into the top cell
    # mod(-1e-14, 360) is 360.0 in float64: must still land in a valid cell
    _, ilon = rm.cell_indices([0.0], [-1e-14], 1.0)
    assert ilon[0] in (0, 359)
    _, ilon = rm.cell_indices([0.0], [-1e-14], 5.0)
    assert ilon[0] in (0, 71)
    lat_c, lon_c = rm.cell_centres(np.array([0, 179]), np.array([0, 359]), 1.0)
    assert lat_c.tolist() == [-89.5, 89.5] and lon_c.tolist() == [0.5, 359.5]
    with pytest.raises(ValueError):
        rm.cell_indices([90.5], [0.0], 1.0)
    with pytest.raises(ValueError):
        rm.cell_indices([np.nan], [0.0], 1.0)
    with pytest.raises(ValueError):
        rm.grid_shape(7.0)  # does not divide 180
    for bad in (0.0, -1.0):
        with pytest.raises(ValueError):
            rm.grid_shape(bad)


def test_aggregate_cells_mean_and_sample_std() -> None:
    # cell A: ratios 1, 2, 3 -> mean 2, sample std 1; cell B: one pixel -> std NaN
    iof = np.array([0.1, 0.2, 0.3, 0.05])
    model = np.array([0.1, 0.1, 0.1, 0.1])
    df = rm.aggregate_cells("IMG", [10.5, 10.5, 10.5, -3.5], [20.5, 20.5, 20.5, 200.5],
                            iof, model, [1.0, 2.0, 3.0, 4.0], [5.0, 5.0, 5.0, 6.0],
                            [7.0, 8.0, 9.0, 10.0], 1.0)
    a = df[df["lat"] == 10.5].iloc[0]
    b = df[df["lat"] == -3.5].iloc[0]
    assert (a["lon"], a["n_pixels"], b["lon"], b["n_pixels"]) == (20.5, 3, 200.5, 1)
    assert a["mean_ratio"] == pytest.approx(2.0, rel=1e-15)
    assert a["std_ratio"] == pytest.approx(1.0, rel=1e-15)
    assert a["sum_iof"] == pytest.approx(0.6, rel=1e-15)
    assert a["sum_model"] == pytest.approx(0.3, rel=1e-15)
    assert (a["mean_incidence"], a["mean_emission"], a["mean_phase"]) == (2.0, 5.0, 8.0)
    assert b["mean_ratio"] == pytest.approx(0.5, rel=1e-15) and np.isnan(b["std_ratio"])


def test_wrap_and_poles_end_to_end(tmp_path) -> None:
    region = REGIONS[-1]
    # (lat, lon) as reclat would give them, and the expected cell centre
    cases = [((90.0, 10.2), (89.5, 10.5)), ((-90.0, -10.2), (-89.5, 349.5)),
             ((89.99, -180.0), (89.5, 180.5)), ((0.3, 180.0), (0.5, 180.5)),
             ((0.3, -0.25), (0.5, 359.5)), ((0.3, 0.25), (0.5, 0.5)),
             ((-45.7, -179.75), (-45.5, 180.5)), ((-45.7, 179.75), (-45.5, 179.5))]
    reps = 3
    lat = np.repeat([c[0][0] for c in cases], reps)
    lon = np.repeat([c[0][1] for c in cases], reps)
    inc, emi, pha = _geometry(len(lat), np.random.default_rng(3))
    gdir, csv_path, out = _layout(tmp_path, {"IMG_P": "PASS"})
    _write_image(gdir, "IMG_P", _truth_model(region, inc, emi, pha), inc, emi, pha, lat, lon)
    assert _run(gdir, csv_path, out) == 0
    got = pd.read_parquet(_paths(gdir, out)[("map", region.name)])
    exp = pd.DataFrame([c[1] for c in cases], columns=["lat", "lon"]).value_counts()
    got_counts = got.set_index(["lat", "lon"])["n_pixels"]
    assert dict(got_counts) == {k: v * reps for k, v in exp.items()}


# ---------------------------------------------------------------------------
# 4. region cuts and per-image pixel counts
# ---------------------------------------------------------------------------

# (incidence, emission, phase, iof): each row is one pixel. Expected membership is decided
# by _expected_in_region below, written from the cut definitions in the docstring of
# build_golden_from_geometry.py, with no dark cut.
_CUT_PIXELS = [
    (30.0, 20.0, 25.0, 0.10),     # inside every region
    (49.9, 10.0, 45.0, 0.10),     # i just below 50
    (50.0, 10.0, 45.0, 0.10),     # i == 50: excluded from i<50 only
    (10.0, 50.0, 45.0, 0.10),     # e == 50
    (59.9, 59.9, 30.0, 0.10),
    (60.0, 30.0, 45.0, 0.10),
    (69.9, 30.0, 45.0, 0.10),
    (70.0, 70.0, 10.0, 0.10),
    (79.9, 79.9, 20.0, 0.10),
    (80.0, 30.0, 60.0, 0.10),     # silver cut: never
    (30.0, 80.5, 60.0, 0.10),     # silver cut: never
    (40.0, 20.0, 30.0, 0.001),    # dark (a 0.0156*cos(i) cut would drop it): kept
    (40.0, 20.0, 30.0, 1e-6),     # very dark but positive: kept
    (30.0, 20.0, 25.0, 0.0),      # iof == 0: never
    (30.0, 20.0, 25.0, -0.01),    # negative: never
    (30.0, 20.0, 25.0, np.nan),   # NaN: never
    (30.0, 20.0, 25.0, np.inf),   # inf: never
    (40.0, 10.0, 25.0, 0.10),     # phase < |i - e| = 30: triangle, never
    (20.0, 10.0, 30.5, 0.10),     # phase > i + e + 0.1 = 30.1: triangle, never
    (20.0, 10.0, 30.05, 0.10),    # within the +0.1 tolerance: kept
    (35.0, 15.0, 20.0, 0.10),     # phase == |i - e|: kept (>=)
]


def _expected_in_region(px, i_max, e_max) -> bool:
    i, e, a, iof = px
    return bool(np.isfinite(iof) and iof > 0 and i < 80 and e < 80 and i < i_max
                and e < e_max and a >= abs(i - e) and a <= i + e + 0.1)


def test_region_cuts_and_per_image_counts(tmp_path) -> None:
    px = np.array(_CUT_PIXELS, dtype=np.float64)
    gdir, csv_path, out = _layout(tmp_path, {"IMG_A": "PASS", "IMG_X": "FAILED",
                                             "IMG_B": "PASS"})
    # IMG_A: every test pixel x2; IMG_B: every test pixel x5; IMG_X is FAILED: never read
    for image_id, reps in (("IMG_A", 2), ("IMG_B", 5), ("IMG_X", 7)):
        p = np.repeat(px, reps, axis=0)
        lat = np.full(len(p), 10.5)
        lon = np.full(len(p), 20.5)
        _write_image(gdir, image_id, p[:, 3], p[:, 0], p[:, 1], p[:, 2], lat, lon)
    assert _run(gdir, csv_path, out) == 0
    paths = _paths(gdir, out)
    with open(paths["images_csv"]) as fh:
        per_image = {row["image_id"]: row for row in csv.DictReader(fh)}
    assert set(per_image) == {"IMG_A", "IMG_B"}

    # sanity of the hand-made table: the regions really differ from each other
    n_exp = [sum(_expected_in_region(p, r.incidence_max, r.emission_max) for p in _CUT_PIXELS)
             for r in REGIONS]
    assert n_exp == sorted(n_exp) and len(set(n_exp)) == len(REGIONS)
    for r, n in zip(REGIONS, n_exp, strict=True):
        df = pd.read_parquet(paths[("map", r.name)])
        by_image = df.groupby("image_id")["n_pixels"].sum().to_dict()
        assert by_image == {"IMG_A": 2 * n, "IMG_B": 5 * n}, r.name
        assert int(per_image["IMG_A"][f"n_{r.name}"]) == 2 * n
        assert int(per_image["IMG_B"][f"n_{r.name}"]) == 5 * n
        assert int(per_image["IMG_B"][f"n_bad_model_{r.name}"]) == 0
        # no dark cut: the 0.001 and 1e-6 pixels are in
        assert df["sum_iof"].sum() == pytest.approx(
            7 * sum(p[3] for p in _CUT_PIXELS
                    if _expected_in_region(p, r.incidence_max, r.emission_max)), rel=1e-6)
    assert int(per_image["IMG_B"]["n_rows_raw"]) == 5 * len(_CUT_PIXELS)


def test_region_flags_match_golden_pixel_filter(tmp_path) -> None:
    """The union-plus-flag selection equals pixel_filter_sql(region) applied on its own."""
    rng = np.random.default_rng(5)
    n = 20000
    inc = rng.uniform(0, 90, n).astype(np.float32)
    emi = rng.uniform(0, 90, n).astype(np.float32)
    pha = rng.uniform(0, 120, n).astype(np.float32)
    inc[:200] = np.float32(50.0)
    emi[200:400] = np.float32(70.0)
    iof = rng.uniform(-0.02, 0.3, n).astype(np.float32)
    iof[400:450] = np.nan
    lat = rng.uniform(-90, 90, n)
    lon = rng.uniform(-180, 180, n)
    gdir, _, _ = _layout(tmp_path, {"IMG_R": "PASS"})
    _write_image(gdir, "IMG_R", iof, inc, emi, pha, lat, lon)
    f = str(gdir / "IMG_R_geometry.parquet")
    res = rm.process_image(("IMG_R", f, CFG, 1.0, 5.0))
    con = duckdb.connect()
    for r in REGIONS:
        where = bg.pixel_filter_sql(r.incidence_max, r.emission_max, 0.0)
        n_golden = con.execute(f"SELECT COUNT(*) FROM read_parquet('{f}') WHERE {where}").fetchone()[0]
        assert res["stats"][f"n_{r.name}"] == n_golden > 0, r.name


# ---------------------------------------------------------------------------
# validation bins == the golden cube's own SQL on the same files
# ---------------------------------------------------------------------------


def test_validation_bins_match_golden_builder_sql(tmp_path) -> None:
    rng = np.random.default_rng(11)
    gdir, csv_path, out = _layout(tmp_path, {"IMG_A": "PASS", "IMG_B": "PASS"})
    files = []
    for image_id in ("IMG_A", "IMG_B"):
        inc, emi, pha = _geometry(15000, rng, 85.0, 85.0)
        lat, lon, _, _ = _latlon_in_cells(15000, rng, 1.0)
        iof = (_truth_model(REGIONS[0], inc, emi, pha) * rng.uniform(0.8, 1.2, 15000))
        iof[:100] = 0.0  # never in a cube
        _write_image(gdir, image_id, iof, inc, emi, pha, lat, lon)
        files.append(str(gdir / f"{image_id}_geometry.parquet"))
    assert _run(gdir, csv_path, out) == 0
    con = duckdb.connect()
    for r in REGIONS:
        where = bg.pixel_filter_sql(r.incidence_max, r.emission_max, 0.0)
        golden = con.execute(bg.build_sql(files, where)).df()
        ours = pd.read_parquet(_paths(gdir, out)[("bins", r.name)])
        ours = ours[ours["n_pixels"] >= 10]
        m = golden.merge(ours, on=["alpha_grid", "i_grid", "e_grid"], how="outer",
                         indicator=True, suffixes=("_g", "_o"))
        assert len(m) > 20 and (m["_merge"] == "both").all(), r.name
        assert (m["n_pixels_g"] == m["n_pixels_o"]).all()
        np.testing.assert_allclose(m["mean_iof_o"], m["mean_iof_g"], rtol=1e-12)


# ---------------------------------------------------------------------------
# CLI: overwrite, limit, missing, metadata, image_id pairing
# ---------------------------------------------------------------------------


def _small_set(tmp_path, ids=("IMG_A", "IMG_B", "IMG_C")):
    rng = np.random.default_rng(1)
    gdir, csv_path, out = _layout(tmp_path, dict.fromkeys(ids, "PASS"))
    for image_id in ids:
        inc, emi, pha = _geometry(500, rng)
        lat, lon, _, _ = _latlon_in_cells(500, rng, 1.0)
        _write_image(gdir, image_id, _truth_model(REGIONS[0], inc, emi, pha), inc, emi, pha,
                     lat, lon)
    return gdir, csv_path, out


def test_refuses_overwrite_and_writes_metadata(tmp_path) -> None:
    gdir, csv_path, out = _small_set(tmp_path)
    assert _run(gdir, csv_path, out, "--limit-images", "2") == 0
    paths = _paths(gdir, out)
    before = paths[("map", "i50_e50")].stat().st_mtime_ns
    assert _run(gdir, csv_path, out) == 3                     # refused
    assert paths[("map", "i50_e50")].stat().st_mtime_ns == before
    meta = json.loads(pq.read_schema(paths[("map", "i60_e60")]).metadata[b"ratio_map_build"])
    assert meta["n_images"] == 2 and meta["limit_images"] == 2 and meta["n_images_status"] == 3
    assert meta["region"]["name"] == "i60_e60" and meta["region"]["theta_bar"] == 22.051204
    assert meta["fixed_parameters"] == {"B0": 1.03, "h": 0.04}
    assert meta["frame"]["body_fixed_frame"] == "IAU_VESTA"
    assert meta["min_iof_cos"] == 0.0 and "COS(RADIANS" not in meta["where"]
    assert meta["orientation_csv_sha256"] == bg.sha256_file(csv_path)
    assert {"git_commit", "git_script_dirty", "config_sha256", "image_ids_sha256"} <= set(meta)
    df = pd.read_parquet(paths[("map", "i60_e60")])
    assert list(df.columns) == rm.COLUMNS and set(df["image_id"]) == {"IMG_A", "IMG_B"}
    assert json.loads(paths["run_json"].read_text())["n_images"] == 2
    assert _run(gdir, csv_path, out, "--overwrite") == 0
    assert json.loads(paths["run_json"].read_text())["n_images"] == 3


def test_missing_image_fails_unless_allowed(tmp_path) -> None:
    gdir, csv_path, out = _small_set(tmp_path)
    (gdir / "IMG_B_geometry.parquet").unlink()
    assert _run(gdir, csv_path, out) == 2
    assert not out.exists() or not any(out.iterdir())
    assert _run(gdir, csv_path, out, "--allow-missing") == 0
    meta = json.loads(_paths(gdir, out)["run_json"].read_text())
    assert meta["missing_images"] == ["IMG_B"] and meta["n_images"] == 2


def test_image_id_column_must_match_file(tmp_path) -> None:
    gdir, csv_path, out = _small_set(tmp_path, ids=("IMG_A",))
    df = pd.read_parquet(gdir / "IMG_A_geometry.parquet")
    df.loc[0, "image_id"] = "IMG_OTHER"
    df.to_parquet(gdir / "IMG_A_geometry.parquet", index=False)
    with pytest.raises(RuntimeError, match="image_id"):
        _run(gdir, csv_path, out)


# ---------------------------------------------------------------------------
# config
# ---------------------------------------------------------------------------


def test_default_config_matches_results_log() -> None:
    """The committed parameters are the case1/floor/nocut rows of the results log, on the
    geometry the config says they were fitted on (v2; superseded by v3, see CLAUDE.md)."""
    log = pd.read_csv(PROJECT_ROOT / "results" / "hapke_case_regions.csv", dtype=str)
    rows = log[(log["case"] == "case1") & (log["weighting"] == "floor")
               & (log["dark_cut"] == "nocut") & (log["geometry"] == "v2")]
    assert len(rows) == 4
    for r in REGIONS:
        row = rows[rows["cube"] == r.golden_cube]
        assert float(row["region_i_max"].iloc[0]) == r.incidence_max
        assert len(row) == 1, r.name
        for p in ("w", "g", "theta_bar"):
            assert float(row[p].iloc[0]) == getattr(r, p), (r.name, p)
    m = rm.make_model(CFG, REGIONS[0])
    assert m.enable_shoe and m.enable_roughness and not m.isotropic_h
    assert m.parameters == {"w": 0.523094, "g": -0.289573, "theta_bar": 24.334434,
                            "B0": 1.03, "h": 0.04}


@pytest.mark.parametrize("mutate, match", [
    (lambda c: c["units"].update(theta_bar="rad"), "theta_bar"),
    (lambda c: c["regions"][0].update(incidence_max=85), "bounds"),
    (lambda c: c["regions"][0].pop("w"), "lacks"),
    (lambda c: c["regions"][0].update(theta_bar=0.4 * 100), None),  # 40 deg is fine
    (lambda c: c["regions"][1].update(name="i50_e50"), "unique"),
    (lambda c: c["model"].update(enable_roughness=False), "enable_roughness"),
])
def test_config_validation(tmp_path, mutate, match) -> None:
    cfg = json.loads(rm.DEFAULT_CONFIG.read_text())
    mutate(cfg)
    p = tmp_path / "cfg.json"
    p.write_text(json.dumps(cfg))
    if match is None:
        rm.load_config(p)
    else:
        with pytest.raises(ValueError, match=match):
            rm.load_config(p)


# ---------------------------------------------------------------------------
# review follow-ups: workers, exclusions, empty files, overwrite, validator
# ---------------------------------------------------------------------------


def test_two_workers_give_the_same_maps(tmp_path) -> None:
    gdir, csv_path, out = _small_set(tmp_path)
    assert _run(gdir, csv_path, out / "w1") == 0
    assert rm.main(["--geometry-dir", str(gdir), "--orientation-csv", str(csv_path),
                    "--output-dir", str(out / "w2"), "--workers", "2",
                    "--allow-login-node"]) == 0
    for r in REGIONS:
        a = pd.read_parquet(_paths(gdir, out / "w1")[("map", r.name)])
        b = pd.read_parquet(_paths(gdir, out / "w2")[("map", r.name)])
        pd.testing.assert_frame_equal(a, b)


def test_nan_and_null_latlon_are_excluded_and_counted(tmp_path) -> None:
    import pyarrow as pa

    region = REGIONS[-1]
    rng = np.random.default_rng(8)
    n = 400
    inc, emi, pha = _geometry(n, rng)
    lat, lon, _, _ = _latlon_in_cells(n, rng, 1.0)
    lat = lat.astype(np.float32)
    lat[:5] = np.nan                      # NaN, as the geometry engine writes
    null_lon = np.zeros(n, bool)
    null_lon[5:8] = True                  # NULL, which fetchnumpy returns masked
    gdir, csv_path, out = _layout(tmp_path, {"IMG_N": "PASS"})
    tbl = pa.table({
        "image_id": ["IMG_N"] * n,
        "iof": _truth_model(region, inc, emi, pha).astype(np.float32),
        "incidence": inc, "emission": emi, "phase": pha, "latitude": lat,
        "longitude": pa.array(lon, mask=null_lon),
    })
    pq.write_table(tbl, gdir / "IMG_N_geometry.parquet")
    assert _run(gdir, csv_path, out) == 0
    stats = pd.read_csv(_paths(gdir, out)["images_csv"]).iloc[0]
    assert stats[f"n_bad_latlon_{region.name}"] == 8
    assert stats[f"n_{region.name}"] == n - 8
    df = pd.read_parquet(_paths(gdir, out)[("map", region.name)])
    assert df["n_pixels"].sum() == n - 8
    assert np.max(np.abs(df["mean_ratio"] - 1)) < RATIO_TOL


def test_zero_row_file_is_an_empty_image(tmp_path) -> None:
    gdir, csv_path, out = _small_set(tmp_path, ids=("IMG_A", "IMG_E"))
    pd.read_parquet(gdir / "IMG_A_geometry.parquet").iloc[:0].to_parquet(
        gdir / "IMG_E_geometry.parquet", index=False)
    assert _run(gdir, csv_path, out) == 0
    stats = pd.read_csv(_paths(gdir, out)["images_csv"]).set_index("image_id")
    assert stats.loc["IMG_E", "n_rows_raw"] == 0
    assert (stats.loc["IMG_E", [f"n_{r.name}" for r in REGIONS]] == 0).all()


def test_failed_overwrite_leaves_no_run_json(tmp_path) -> None:
    gdir, csv_path, out = _small_set(tmp_path)
    assert _run(gdir, csv_path, out) == 0
    run_json = _paths(gdir, out)["run_json"]
    assert run_json.exists()
    df = pd.read_parquet(gdir / "IMG_C_geometry.parquet")
    df["image_id"] = "IMG_WRONG"
    df.to_parquet(gdir / "IMG_C_geometry.parquet", index=False)
    with pytest.raises(RuntimeError):
        _run(gdir, csv_path, out, "--overwrite")
    assert not run_json.exists()  # the old run.json must not vouch for these outputs


def _load_validator():
    path = PROJECT_ROOT / "scripts" / "diagnostics" / "validate_ratio_map.py"
    spec = importlib.util.spec_from_file_location("validate_ratio_map", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["validate_ratio_map"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_validator_matches_golden_builder_and_flags_other_inputs(tmp_path) -> None:
    vr = _load_validator()
    rng = np.random.default_rng(21)
    gdir, csv_path, out = _layout(tmp_path, {"IMG_A": "PASS", "IMG_B": "PASS"})
    for image_id in ("IMG_A", "IMG_B"):
        inc, emi, pha = _geometry(8000, rng, 85.0, 85.0)
        lat, lon, _, _ = _latlon_in_cells(8000, rng, 1.0)
        iof = _truth_model(REGIONS[0], inc, emi, pha) * rng.uniform(0.8, 1.2, 8000)
        _write_image(gdir, image_id, iof, inc, emi, pha, lat, lon)
    assert _run(gdir, csv_path, out) == 0
    run_json = _paths(gdir, out)["run_json"]

    def build_cubes(golden_dir, *extra):
        golden_dir.mkdir()
        for r in REGIONS:
            assert bg.main(["--geometry-dir", str(gdir), "--orientation-csv", str(csv_path),
                            "--output", str(golden_dir / r.golden_cube), "--min-iof-cos", "0",
                            "--incidence", f"{r.incidence_max:g}",
                            "--emission", f"{r.emission_max:g}", "--allow-login-node",
                            "--threads", "1", "--memory", "1GB", *extra]) == 0

    build_cubes(tmp_path / "golden")
    assert vr.main(["--run-json", str(run_json), "--golden-dir", str(tmp_path / "golden"),
                    "--allow-login-node"]) == 0
    rep = json.loads(run_json.with_name(run_json.name.replace("_run.json",
                                                              "_validation.json")).read_text())
    for r in REGIONS:
        g = rep["regions"][r.name]["golden"]
        assert rep["regions"][r.name]["provenance_mismatches"] == []
        assert g["matched_bins"] == g["golden_bins"] > 0
        assert g["bins_only_golden"] == g["bins_only_ours"] == g["n_pixels_mismatch_bins"] == 0
        assert g["max_rel_diff_mean_iof"] < 1e-12

    # a cube built with the dark cut on: other inputs, so the validator must fail loudly
    build_cubes(tmp_path / "golden_cut", "--min-iof-cos", "0.0156")
    assert vr.main(["--run-json", str(run_json), "--golden-dir", str(tmp_path / "golden_cut"),
                    "--allow-login-node"]) == 1
    rep = json.loads(run_json.with_name(run_json.name.replace("_run.json",
                                                              "_validation.json")).read_text())
    assert any("min_iof_cos" in m for m in rep["regions"]["i50_e50"]["provenance_mismatches"])


def test_golden_check_with_no_common_bins_reports_nan() -> None:
    vr = _load_validator()
    ours = pd.DataFrame({"alpha_grid": [10.0], "i_grid": [20.0], "e_grid": [30.0],
                         "n_pixels": [50], "sum_iof": [5.0], "sum_iof2": [0.6],
                         "sum_model": [5.0], "sum_ratio": [50.0], "mean_iof": [0.1],
                         "mean_model": [0.1]})
    golden = pd.DataFrame({"alpha_grid": [15.0], "i_grid": [20.0], "e_grid": [30.0],
                           "n_pixels": [50], "mean_iof": [0.1], "std_iof": [0.01]})
    g = vr.golden_check(ours, golden, 10)
    assert g["matched_bins"] == 0 and np.isnan(g["max_rel_diff_mean_iof"])
    assert g["bins_only_golden"] == g["bins_only_ours"] == 1
