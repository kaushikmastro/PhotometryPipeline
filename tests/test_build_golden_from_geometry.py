from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = PROJECT_ROOT / "scripts" / "extract" / "build_golden_from_geometry.py"

_spec = importlib.util.spec_from_file_location("build_golden_from_geometry", SCRIPT_PATH)
bg = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bg)


def _image(n: int, inc: float, emi: float, pha: float, iof, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    iof = np.full(n, iof) if np.isscalar(iof) else np.asarray(iof)
    return pd.DataFrame({
        "incidence": inc + rng.uniform(-1, 1, n),
        "emission": emi + rng.uniform(-1, 1, n),
        "phase": pha + rng.uniform(-1, 1, n),
        "iof": iof * (1 + 0.01 * rng.standard_normal(n)),
    })


@pytest.fixture
def geometry(tmp_path: Path) -> tuple[Path, Path]:
    gdir = tmp_path / "survey"
    gdir.mkdir()
    images = {
        # bright, inside every domain
        "IMG_A": (_image(50, 30, 20, 30, 0.10, 1), "PASS"),
        # dark pixels at i~40: removed by the default dark cut only
        "IMG_B": (_image(50, 40, 20, 40, 0.005, 2), "PASS"),
        # orientation FAILED: must never be read
        "IMG_C": (_image(50, 30, 20, 30, 9.99, 3), "FAILED"),
        # bright, i~65: outside i<50, inside i<80
        "IMG_D": (_image(50, 65, 20, 60, 0.08, 4), "PASS"),
        # only 5 px: below the 10 px/bin floor
        "IMG_E": (_image(5, 30, 40, 20, 0.10, 5), "PASS"),
    }
    rows = []
    for k, (df, status) in images.items():
        df.to_parquet(gdir / f"{k}_geometry.parquet")
        rows.append({"image_id": k, "status": status})
    csv = tmp_path / "orientation.csv"
    pd.DataFrame(rows).to_csv(csv, index=False)
    return gdir, csv


def _run(gdir: Path, csv: Path, out: Path, *extra: str) -> int:
    return bg.main(["--geometry-dir", str(gdir), "--orientation-csv", str(csv),
                    "--output", str(out), "--allow-login-node", "--threads", "1",
                    "--memory", "1GB", *extra])


def test_select_images_keeps_pass_in_csv_order(geometry) -> None:
    _, csv = geometry
    assert bg.select_images(csv) == ["IMG_A", "IMG_B", "IMG_D", "IMG_E"]


def test_default_build_columns_cuts_and_metadata(geometry, tmp_path) -> None:
    gdir, csv = geometry
    out = tmp_path / "cube.parquet"
    assert _run(gdir, csv, out) == 0
    df = pd.read_parquet(out)
    assert list(df.columns) == bg.COLUMNS
    assert df["n_pixels"].min() >= 10
    assert df["mean_iof"].max() < 1.0          # FAILED image (iof ~10) excluded
    assert df["mean_iof"].min() > 0.05         # dark image removed by 0.0156*cos(i)
    assert df["i_grid"].max() <= 50
    assert df[["alpha_grid", "i_grid", "e_grid"]].equals(
        df[["alpha_grid", "i_grid", "e_grid"]].sort_values(["alpha_grid", "i_grid", "e_grid"]))

    meta = json.loads(pq.read_schema(out).metadata[b"golden_build"])
    assert meta["min_iof_cos"] == 0.0156
    assert meta["n_images"] == 4
    assert meta["input_dir"] == str(gdir.resolve())
    assert "git_commit" in meta and meta["li_cut_iof"] is None
    assert meta["missing_images"] == []


def test_min_iof_cos_zero_disables_dark_cut(geometry, tmp_path) -> None:
    gdir, csv = geometry
    out = tmp_path / "cut0.parquet"
    assert _run(gdir, csv, out, "--min-iof-cos", "0") == 0
    df = pd.read_parquet(out)
    assert df["mean_iof"].min() < 0.01        # dark image now present
    meta = json.loads(pq.read_schema(out).metadata[b"golden_build"])
    assert "COS(RADIANS(incidence))" not in meta["where"]   # no dark cut ...
    assert bg.POSITIVE_IOF_SQL in meta["where"]             # ... but iof > 0 stays
    assert meta["require_finite_positive_iof"] is True


def test_duckdb_nan_compares_greater_than_zero() -> None:
    """Why POSITIVE_IOF_SQL needs isfinite(): a bare iof > 0 would keep NaN."""
    con = duckdb.connect()
    assert con.execute("SELECT 'NaN'::FLOAT > 0, 'NaN'::DOUBLE > 0").fetchall() == [(True, True)]


@pytest.mark.parametrize("min_iof_cos", ["0", "0.0156"])
def test_non_positive_and_non_finite_iof_never_enter_a_cube(tmp_path, min_iof_cos) -> None:
    """30 good pixels plus zero, negative, NaN and +-inf I/F, all in one bin."""
    gdir = tmp_path / "survey"
    gdir.mkdir()
    rng = np.random.default_rng(7)
    good = 0.10 * (1 + 0.01 * rng.standard_normal(30))
    bad = np.array([0.0, -0.0, 0.0, -1e-4, -0.02, np.nan, np.nan, np.inf, -np.inf])
    iof = np.concatenate([good, bad])
    n = len(iof)
    pd.DataFrame({
        "incidence": np.full(n, 30.2), "emission": np.full(n, 20.1),
        "phase": np.full(n, 30.3), "iof": iof,
    }).to_parquet(gdir / "IMG_BAD_geometry.parquet")
    csv = tmp_path / "orientation.csv"
    pd.DataFrame([{"image_id": "IMG_BAD", "status": "PASS"}]).to_csv(csv, index=False)

    out = tmp_path / "cube.parquet"
    assert _run(gdir, csv, out, "--min-iof-cos", min_iof_cos) == 0
    df = pd.read_parquet(out)
    assert len(df) == 1
    assert int(df["n_pixels"].iloc[0]) == 30
    assert np.isfinite(df[["mean_iof", "std_iof", "median_iof"]].to_numpy()).all()
    np.testing.assert_allclose(df["mean_iof"].iloc[0], good.mean(), rtol=1e-6)
    assert "iof > 0" in bg.pixel_filter_sql(50, 50, min_iof_cos=float(min_iof_cos))


def test_li_cut_only_acts_above_its_incidence(geometry, tmp_path) -> None:
    gdir, csv = geometry
    base, li = tmp_path / "base.parquet", tmp_path / "li.parquet"
    assert _run(gdir, csv, base, "--min-iof-cos", "0", "--incidence", "80", "--emission", "80") == 0
    # threshold above every pixel's incidence: identical cube
    assert _run(gdir, csv, li, "--min-iof-cos", "0", "--incidence", "80", "--emission", "80",
                "--li-cut-iof", "0.02", "--li-cut-min-incidence", "85") == 0
    pd.testing.assert_frame_equal(pd.read_parquet(base), pd.read_parquet(li))
    # threshold below the dark image's incidence (~40): its pixels go
    li35 = tmp_path / "li35.parquet"
    assert _run(gdir, csv, li35, "--min-iof-cos", "0", "--incidence", "80", "--emission", "80",
                "--li-cut-iof", "0.02", "--li-cut-min-incidence", "35") == 0
    assert pd.read_parquet(li35)["mean_iof"].min() > 0.05


def test_wider_domain_adds_high_incidence_bins(geometry, tmp_path) -> None:
    gdir, csv = geometry
    out = tmp_path / "i80.parquet"
    assert _run(gdir, csv, out, "--incidence", "80", "--emission", "80") == 0
    assert pd.read_parquet(out)["i_grid"].max() == 65


def test_refuses_overwrite_and_missing_pass_image(geometry, tmp_path) -> None:
    gdir, csv = geometry
    out = tmp_path / "cube.parquet"
    out.write_bytes(b"keep")
    assert _run(gdir, csv, out) == 3
    assert out.read_bytes() == b"keep"

    (gdir / "IMG_D_geometry.parquet").unlink()
    out2 = tmp_path / "cube2.parquet"
    assert _run(gdir, csv, out2) == 2 and not out2.exists()
    assert _run(gdir, csv, out2, "--allow-missing") == 0
    meta = json.loads(pq.read_schema(out2).metadata[b"golden_build"])
    assert meta["missing_images"] == ["IMG_D"] and meta["n_images"] == 3


def test_stage_dir_gives_identical_cube(geometry, tmp_path) -> None:
    gdir, csv = geometry
    a, b = tmp_path / "a.parquet", tmp_path / "b.parquet"
    assert _run(gdir, csv, a) == 0
    assert _run(gdir, csv, b, "--stage-dir", str(tmp_path / "stage")) == 0
    pd.testing.assert_frame_equal(pd.read_parquet(a), pd.read_parquet(b))


def test_li_cut_flags_must_be_paired() -> None:
    with pytest.raises(SystemExit):
        bg.parse_args(["--geometry-dir", "x", "--orientation-csv", "y", "--output", "z",
                       "--li-cut-iof", "0.02"])
    with pytest.raises(ValueError):
        bg.pixel_filter_sql(50, 50, li_cut_iof=0.02)
