"""GeometryEngine end-to-end on synthetic SPICE kernels, against analytic sphere geometry.

Everything is built in tmp_path (no /scratch, no network): a leapseconds kernel, a type-1
SCLK for Dawn (-203), a spherical Vesta (R = 250 km) with a fixed body-fixed TK frame,
stationary Sun / Vesta / Dawn states in a binary SPK, a fixed camera TK frame, and an IK for
DAWN_FC2 (-203120) with a 64 x 64 pinhole and getfov() corners in the real FC2 order
(+X,+Y), (-X,+Y), (-X,-Y), (+X,-Y). A 64 x 64 FITS + detached PDS3 label is the image.

Guards (CLAUDE.md, "CRITICAL: pixel-geometry bugs"):
  * pixel <-> geometry pairing: per-pixel incidence, emission, phase and range from
    compute_geometry() must equal the analytic ray/sphere values for that (row, col),
    with column 0 looking toward -X for Survey and +X for HAMO/LAMO.
  * X-mirror regression: the scene is asymmetric in X (Sun on the camera's +X side), so a
    mirrored column order changes incidence by tens of degrees. The pre-fix
    compute_pixel_rays (bilinear interpolation of getfov corners with column 0 = c0 =
    (+X,+Y)) is replayed and must be caught -- by the corner check, and, with that check
    bypassed, by the analytic comparison and the per-image orientation check.
  * exposure-time regression: mid-exposure ET = SCLK start + 0.5 * EXPOSURE_DURATION in
    seconds; the pre-fix code used the millisecond number as seconds (5 s late for 10 ms).

Every body is stationary (zero velocity) and every frame is fixed, so the default
LT+S aberration correction changes nothing and the analytic values are exact.
"""
from __future__ import annotations

import gc
import json
from pathlib import Path

import numpy as np
import pytest

spiceypy = pytest.importorskip("spiceypy")
pvl = pytest.importorskip("pvl")
fits = pytest.importorskip("astropy.io.fits")
pq = pytest.importorskip("pyarrow.parquet")

import photometry_etl.etl.geometry_engine as ge  # noqa: E402

AU_KM = 149_597_870.7
R_KM = 250.0
N_PIX = 64
CCD_CENTER = (31.5, 31.5)
IFOV = 0.00345                       # rad/pixel; disk radius ~ asin(250/3000)/IFOV ~ 24 px
F_SOLAR = 892.0
SCLK_START = "1/0360000000:000"
ET_SPAN = (-1.0e9, 2.0e9)            # SPK coverage, TDB seconds past J2000

SUN_FROM_VESTA = np.array([-2.36 * AU_KM, 0.0, 0.0])           # J2000, km
_obs_dir = np.array([-np.cos(np.deg2rad(45.0)), np.sin(np.deg2rad(45.0)), 0.25])
DAWN_FROM_VESTA = 3000.0 * _obs_dir / np.linalg.norm(_obs_dir)  # ~45 deg phase at centre


def _camera_axes() -> np.ndarray:
    """Columns = camera X, Y, Z in J2000. Boresight aimed 20 km off-centre (breaks any
    accidental symmetry); +X is the Sun's side, so the lit limb is on the +X side."""
    z = np.array([0.0, 0.0, 20.0]) - DAWN_FROM_VESTA
    z /= np.linalg.norm(z)
    s = SUN_FROM_VESTA - DAWN_FROM_VESTA
    x = s - np.dot(s, z) * z
    x /= np.linalg.norm(x)
    return np.column_stack([x, np.cross(z, x), z])


CAM_TO_J2000 = _camera_axes()


def _fmt(values) -> str:
    """One value per line: SPICE text-kernel lines are limited to 132 characters."""
    return "\n    ".join(repr(float(v)) for v in np.ravel(values))


def _write_kernels(kdir: Path) -> Path:
    kdir.mkdir(parents=True, exist_ok=True)
    (kdir / "lsk.tls").write_text(
        "KPL/LSK\n\\begindata\n"
        "DELTET/DELTA_T_A = 32.184\nDELTET/K = 1.657D-3\nDELTET/EB = 1.671D-2\n"
        "DELTET/M = ( 6.239996D0 1.99096871D-7 )\n"
        "DELTET/DELTA_AT = ( 32, @1999-JAN-1 33, @2006-JAN-1 34, @2009-JAN-1 35, @2012-JUL-1 )\n"
        "\\begintext\n"
    )
    (kdir / "sclk.tsc").write_text(
        "KPL/SCLK\n\\begindata\n"
        "SCLK_KERNEL_ID = ( @2026-12-01/00:00 )\n"
        "SCLK_DATA_TYPE_203 = ( 1 )\nSCLK01_TIME_SYSTEM_203 = ( 1 )\n"
        "SCLK01_N_FIELDS_203 = ( 2 )\nSCLK01_MODULI_203 = ( 4294967296 256 )\n"
        "SCLK01_OFFSETS_203 = ( 0 0 )\nSCLK01_OUTPUT_DELIM_203 = ( 2 )\n"
        "SCLK_PARTITION_START_203 = ( 0.0 )\nSCLK_PARTITION_END_203 = ( 1.0995116277760E+12 )\n"
        "SCLK01_COEFFICIENTS_203 = ( 0.0 0.0 1.0 )\n"
        "\\begintext\n"
    )
    (kdir / "vesta.tpc").write_text(
        f"KPL/PCK\n\\begindata\nBODY2000004_RADII = ( {R_KM} {R_KM} {R_KM} )\n\\begintext\n"
    )
    half = IFOV * N_PIX / 2.0              # tangent-plane half-width of the 64-pixel grid
    corners = [(half, half, 1.0), (-half, half, 1.0), (-half, -half, 1.0), (half, -half, 1.0)]
    (kdir / "frames.tf").write_text(
        "KPL/FK\n\\begindata\n"
        "NAIF_BODY_NAME += ( 'DAWN_FC2' )\nNAIF_BODY_CODE += ( -203120 )\n"
        "FRAME_TEST_VESTA_FIXED = 1400004\nFRAME_1400004_NAME = 'TEST_VESTA_FIXED'\n"
        "FRAME_1400004_CLASS = 4\nFRAME_1400004_CLASS_ID = 1400004\nFRAME_1400004_CENTER = 2000004\n"
        "TKFRAME_1400004_RELATIVE = 'J2000'\nTKFRAME_1400004_SPEC = 'ANGLES'\n"
        "TKFRAME_1400004_UNITS = 'DEGREES'\nTKFRAME_1400004_AXES = ( 3 1 3 )\n"
        "TKFRAME_1400004_ANGLES = ( 25.0 40.0 -70.0 )\n"
        "FRAME_TEST_FC2 = 1400120\nFRAME_1400120_NAME = 'TEST_FC2'\n"
        "FRAME_1400120_CLASS = 4\nFRAME_1400120_CLASS_ID = 1400120\nFRAME_1400120_CENTER = -203\n"
        "TKFRAME_1400120_RELATIVE = 'J2000'\nTKFRAME_1400120_SPEC = 'MATRIX'\n"
        # column-major: the frame's X, Y, Z axes expressed in J2000
        f"TKFRAME_1400120_MATRIX = ( {_fmt(CAM_TO_J2000.T)} )\n"
        "\\begintext\n"
    )
    (kdir / "fc2.ti").write_text(
        "KPL/IK\n\\begindata\n"
        "INS-203120_FOV_FRAME = 'TEST_FC2'\nINS-203120_FOV_SHAPE = 'RECTANGLE'\n"
        "INS-203120_BORESIGHT = ( 0.0 0.0 1.0 )\nINS-203120_FOV_CLASS_SPEC = 'CORNERS'\n"
        f"INS-203120_FOV_BOUNDARY_CORNERS = ( {_fmt(corners)} )\n"
        f"INS-203120_CCD_CENTER = ( {_fmt(CCD_CENTER)} )\n"
        f"INS-203120_IFOV = ( {_fmt((IFOV, IFOV))} )\n"
        "\\begintext\n"
    )
    spk = kdir / "bodies.bsp"
    handle = spiceypy.spkopn(str(spk), "synthetic", 0)
    for body, centre, pos in ((10, 0, np.zeros(3)), (2000004, 10, -SUN_FROM_VESTA), (-203, 2000004, DAWN_FROM_VESTA)):
        states = np.tile(np.concatenate([pos, np.zeros(3)]), (2, 1))
        spiceypy.spkw08(handle, body, centre, "J2000", ET_SPAN[0], ET_SPAN[1], f"synthetic {body}",
                        1, 2, states, ET_SPAN[0], ET_SPAN[1] - ET_SPAN[0])
    spiceypy.spkcls(handle)
    mk = kdir / "synthetic.tm"
    names = ("lsk.tls", "sclk.tsc", "vesta.tpc", "frames.tf", "fc2.ti", "bodies.bsp")
    mk.write_text("KPL/MK\n\\begindata\nKERNELS_TO_LOAD = ( " + " ".join(f"'{n}'" for n in names) + " )\n\\begintext\n")
    return mk


@pytest.fixture
def engine(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    kdir = tmp_path / "kernels"
    mk = _write_kernels(kdir)
    monkeypatch.chdir(kdir)              # metakernel paths are relative (SPICE limits string length)
    monkeypatch.setenv("GEOMETRY_CODE_COMMIT", "test")
    spiceypy.kclear()
    eng = ge.GeometryEngine(
        data_root=tmp_path / "data", metakernel_path=mk, surface_intercept_method="ELLIPSOID",
        output_subdir="geometry", body_fixed_frame="TEST_VESTA_FIXED", f_solar=F_SOLAR,
    )
    # The synthetic kernels themselves: camera frame and FOV corner order as intended.
    np.testing.assert_allclose(spiceypy.pxform("TEST_FC2", "J2000", 0.0), CAM_TO_J2000, atol=1e-15)
    signs = [tuple(np.sign(b[:2]).astype(int)) for b in np.asarray(eng.bounds)]
    assert signs == [(1, 1), (-1, 1), (-1, -1), (1, -1)]     # real DAWN_FC2 getfov order
    yield eng
    del eng
    gc.collect()                         # GeometryEngine.__del__ calls kclear()
    spiceypy.kclear()


# ---------------------------------------------------------------------------
# Analytic truth
# ---------------------------------------------------------------------------
def _angle_deg(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Angle between row vectors, via atan2(|a x b|, a.b): accurate at 0 and 180 deg."""
    return np.rad2deg(np.arctan2(np.linalg.norm(np.cross(a, b), axis=-1), np.einsum("...k,...k", a, b)))


def _analytic(col0_sign: float) -> dict[str, np.ndarray]:
    """Per-pixel sphere geometry. col0_sign = -1: column 0 looks toward camera -X (IK
    layout, Survey); +1: toward +X (HAMO/LAMO). Row 0 is +Y in both. Pixel centres sit
    at (col - CCD_CENTER[0]) * IFOV in the tangent plane."""
    rows, cols = np.mgrid[0:N_PIX, 0:N_PIX].astype(np.float64)
    x = -col0_sign * (cols - CCD_CENTER[0]) * IFOV
    y = (CCD_CENTER[1] - rows) * IFOV
    d_cam = np.stack([x, y, np.ones_like(x)], axis=-1)
    d_cam /= np.linalg.norm(d_cam, axis=-1, keepdims=True)
    d = d_cam @ CAM_TO_J2000.T
    p = DAWN_FROM_VESTA
    b = d @ p
    disc = b**2 - (p @ p - R_KM**2)
    hit = disc > 0
    t = np.where(hit, -b - np.sqrt(np.where(hit, disc, 0.0)), np.nan)
    pts = p + t[..., None] * d
    to_sun, to_obs = SUN_FROM_VESTA - pts, p - pts
    return {
        "hit": hit,
        "incidence": np.where(hit, _angle_deg(pts, to_sun), np.nan),
        "emission": np.where(hit, _angle_deg(pts, to_obs), np.nan),
        "phase": np.where(hit, _angle_deg(to_sun, to_obs), np.nan),
        "range_km": t,
    }


def _write_image(img_dir: Path, image_id: str, iof: np.ndarray, exposure: str = "10.000 <millisecond>") -> Path:
    """FITS + detached PDS3 label. Radiance chosen so calibrate_iof_data returns `iof`."""
    img_dir.mkdir(parents=True, exist_ok=True)
    sun = spiceypy.spkpos("SUN", 0.0, "J2000", "NONE", "VESTA")[0]
    d_au = spiceypy.convrt(float(np.linalg.norm(sun)), "KM", "AU")
    radiance = (iof * F_SOLAR / (np.pi * d_au**2)).astype(np.float32)
    path = img_dir / f"{image_id}.FIT"
    fits.PrimaryHDU(radiance).writeto(path)
    path.with_suffix(".LBL").write_text(
        f'PDS_VERSION_ID = PDS3\nSPACECRAFT_CLOCK_START_COUNT = "{SCLK_START}"\n'
        f"EXPOSURE_DURATION = {exposure}\nEND\n"
    )
    return path


def _scene_iof(truth: dict) -> np.ndarray:
    """Lommel-Seeliger scene, 0 off-body and on the night side."""
    with np.errstate(invalid="ignore"):
        mu0, mu = np.cos(np.deg2rad(truth["incidence"])), np.cos(np.deg2rad(truth["emission"]))
        return np.where(truth["hit"] & (mu0 > 0), 0.1 * mu0 / (mu0 + mu), 0.0)


def _engine_grid(df, col: str) -> np.ndarray:
    g = np.full((N_PIX, N_PIX), np.nan)
    g[df["pixel_y"].to_numpy(), df["pixel_x"].to_numpy()] = df[col].to_numpy()
    return g


# Expected column-0 direction per phase, pinned from the Oct 2026 DSK pilots (CLAUDE.md):
# Survey col 0 -> -X (IK layout); HAMO / LAMO col 0 -> +X. Hard-coded here on purpose (not
# read from SAMPLE_AXIS_BY_PHASE), so a change to that table has to change this test too.
PHASE_COL0_SIGN = {"survey": -1.0, "hamo": +1.0, "lamo": +1.0}

# Tolerances (from the arithmetic):
#  * range_km (float64). With LT+S, SPICE forms the observer->target vector through the
#    solar-system barycentre, |Vesta - SSB| = 2.36 AU = 3.5e8 km, so each component carries
#    ~1 ulp = 6e-8 km of rounding. A position error dp moves a ray's intercept along the
#    ray by dp / cos(e), which grows toward the limb. Allowed per pixel:
#      |d range| <= RANGE_RTOL * range + RANGE_SSB_KM / cos(e)
#    RANGE_SSB_KM = 4 ulp(3.5e8 km) = 2.4e-7 km. RANGE_RTOL = 1e-12 covers the ray/sphere
#    solve itself (discriminant cancellation |p|^2 / R^2 ~ 150 -> ~3e-14; measured 1.4e-13
#    with aberration correction NONE).
#  * angles are stored as float32 degrees: half an ulp is 3.8e-6 deg below 128 deg and
#    7.6e-6 deg up to 256 deg. The SSB rounding above tilts the normal by at most
#    (dp / cos e) / R ~ 1e-6 deg even at the worst limb pixel, so ANGLE_ATOL = 1e-5 deg.
#  * iof is float32 radiance x float32 calibration: a few float32 ulps, IOF_RTOL = 1e-6.
ANGLE_ATOL = 1e-5
RANGE_RTOL = 1e-12
RANGE_SSB_KM = 4 * float(np.spacing(2.36 * AU_KM))
IOF_RTOL = 1e-6


@pytest.mark.parametrize("phase", sorted(PHASE_COL0_SIGN))
def test_engine_geometry_matches_analytic_sphere(engine, tmp_path: Path, phase: str) -> None:
    truth = _analytic(PHASE_COL0_SIGN[phase])
    iof = _scene_iof(truth)
    image = _write_image(tmp_path / "images" / phase, "FC21B0000001_11236000000F1B", iof)

    df = engine.compute_geometry(str(image))

    got_hit = np.zeros((N_PIX, N_PIX), bool)
    got_hit[df["pixel_y"].to_numpy(), df["pixel_x"].to_numpy()] = True
    assert truth["hit"].sum() > 1000
    # Angles first, on the pixels both call on-body, so a mirrored mapping is reported as
    # an angle error (tens of degrees) rather than only as a footprint mismatch.
    both = got_hit & truth["hit"]
    for col in ("incidence", "emission", "phase"):
        np.testing.assert_allclose(_engine_grid(df, col)[both], truth[col][both], rtol=0, atol=ANGLE_ATOL, err_msg=col)
    np.testing.assert_array_equal(got_hit, truth["hit"])          # same set of on-body pixels
    hit = truth["hit"]
    rng_true = truth["range_km"][hit]
    rng_err = np.abs(_engine_grid(df, "range_km")[hit] - rng_true)
    allowed = RANGE_RTOL * rng_true + RANGE_SSB_KM / np.cos(np.deg2rad(truth["emission"][hit]))
    assert np.all(rng_err <= allowed), f"worst range error / allowed = {np.max(rng_err / allowed):.3g}"
    np.testing.assert_allclose(_engine_grid(df, "iof")[hit], iof[hit], rtol=IOF_RTOL, atol=1e-9)

    # The orientation verdict travels with the product and says PASS.
    out = tmp_path / "data" / "geometry" / phase / f"{image.stem}_geometry.parquet"
    meta = json.loads(pq.read_schema(out).metadata[b"vesta_geometry_orientation"])
    assert meta["status"] == "PASS", meta
    assert meta["sample_axis"] == ("col0_minus_x" if PHASE_COL0_SIGN[phase] < 0 else "col0_plus_x")


def test_scene_is_mirror_asymmetric() -> None:
    """Precondition for the mirror tests: reversing the columns must change the geometry by
    far more than ANGLE_ATOL, or a mirrored mapping could pass the comparison above."""
    t = _analytic(-1.0)
    both = t["hit"] & t["hit"][:, ::-1]
    assert np.nanmax(np.abs(t["incidence"] - t["incidence"][:, ::-1])[both]) > 30.0


def _pre_fix_compute_pixel_rays(bounds: np.ndarray):
    """compute_pixel_rays as it was at tag pre-mirror-fix (295b834): bilinear
    interpolation of the four getfov corners with (row 0, col 0) = c0, so for DAWN_FC2's
    corner order column 0 looks toward +X."""
    def rays_fn(image_shape, ccd_center=None, ifov=None, sample_axis=None):
        c0, c1, c2, c3 = np.asarray(bounds, dtype=np.float64)[:4]
        ny, nx = image_shape
        u, v = np.linspace(0.0, 1.0, nx), np.linspace(0.0, 1.0, ny)
        top = (1.0 - u)[:, None] * c0 + u[:, None] * c1
        bottom = (1.0 - u)[:, None] * c3 + u[:, None] * c2
        rays = (1.0 - v)[:, None, None] * top[None] + v[:, None, None] * bottom[None]
        return rays / np.linalg.norm(rays, axis=2, keepdims=True)
    return rays_fn


def test_pre_fix_ray_order_is_caught_on_survey(engine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Replays the X-mirror bug on a Survey image. First line of defence: the getfov
    corner check rejects the grid. With that check bypassed, the geometry is mirrored:
    the analytic comparison is off by tens of degrees and orientation_check says FAILED."""
    truth = _analytic(PHASE_COL0_SIGN["survey"])
    image = _write_image(tmp_path / "images" / "survey", "FC21B0000002_11236000000F1B", _scene_iof(truth))
    monkeypatch.setattr(ge, "compute_pixel_rays", _pre_fix_compute_pixel_rays(engine.bounds))

    with pytest.raises(RuntimeError, match="axis convention mismatch"):
        engine.compute_geometry(str(image))

    monkeypatch.setattr(ge, "check_rays_against_fov_corners", lambda *a, **k: None)
    df = engine.compute_geometry(str(image))
    inc = _engine_grid(df, "incidence")
    both = truth["hit"] & np.isfinite(inc)
    assert np.max(np.abs(inc - truth["incidence"])[both]) > 30.0     # >> ANGLE_ATOL
    out = tmp_path / "data" / "geometry" / "survey" / f"{image.stem}_geometry.parquet"
    meta = json.loads(pq.read_schema(out).metadata[b"vesta_geometry_orientation"])
    assert meta["status"] == "FAILED", meta


def test_unconfigured_phase_raises_before_spice(engine, tmp_path: Path) -> None:
    image = _write_image(tmp_path / "images" / "rc", "FC21B0000003_11236000000F1B", np.zeros((N_PIX, N_PIX)))
    with pytest.raises(ValueError, match="sample-axis"):
        engine.compute_geometry(str(image))
    assert not (tmp_path / "data" / "geometry" / "rc").exists()


# ET tolerance: ET ~ 3.6e8 s has a double ulp of 6e-8 s, so 1e-6 s; the pre-fix error
# for 10 ms was 4.995 s.
@pytest.mark.parametrize(
    ("exposure", "half_exposure_s"),
    [("10.000 <millisecond>", 0.005), ("250.0 <ms>", 0.125), ("2.0 <s>", 1.0)],
)
def test_mid_exposure_et_converts_milliseconds(engine, exposure: str, half_exposure_s: float) -> None:
    label = pvl.loads(f'SPACECRAFT_CLOCK_START_COUNT = "{SCLK_START}"\nEXPOSURE_DURATION = {exposure}\nEND')
    start = spiceypy.scs2e(-203, SCLK_START)
    et = engine._extract_observation_et(label)
    assert et - start == pytest.approx(half_exposure_s, abs=1e-6)


def test_mid_exposure_et_rejects_unitless_exposure(engine) -> None:
    label = pvl.loads(f'SPACECRAFT_CLOCK_START_COUNT = "{SCLK_START}"\nEXPOSURE_DURATION = 10.0\nEND')
    with pytest.raises(ValueError, match="EXPOSURE_DURATION"):
        engine._extract_observation_et(label)


# ---------------------------------------------------------------------------
# Sample-axis override (diagnostic direction tests) and kernel fingerprint (registration
# gate provenance)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("phase", sorted(PHASE_COL0_SIGN))
def test_sample_axis_override_traces_the_other_direction(engine, tmp_path: Path, phase: str) -> None:
    """compute_geometry(sample_axis=...) traces the requested column direction whatever the
    phase table says, and records the override; production calls (None) are unchanged."""
    other = -PHASE_COL0_SIGN[phase]
    axis = "col0_minus_x" if other < 0 else "col0_plus_x"
    truth = _analytic(other)
    image = _write_image(tmp_path / "images" / phase, "FC21B0000005_11236000000F1B", _scene_iof(truth))

    df = engine.compute_geometry(str(image), sample_axis=axis)

    inc = _engine_grid(df, "incidence")
    both = truth["hit"] & np.isfinite(inc)
    np.testing.assert_allclose(inc[both], truth["incidence"][both], rtol=0, atol=ANGLE_ATOL)
    out = tmp_path / "data" / "geometry" / phase / f"{image.stem}_geometry.parquet"
    meta = json.loads(pq.read_schema(out).metadata[b"vesta_geometry_orientation"])
    assert meta["sample_axis"] == axis and meta["sample_axis_source"] == "override"


def test_sample_axis_override_rejects_unknown_axis(engine, tmp_path: Path) -> None:
    image = _write_image(tmp_path / "images" / "survey", "FC21B0000006_11236000000F1B", np.zeros((N_PIX, N_PIX)))
    with pytest.raises(ValueError, match="sample_axis must be one of"):
        engine.compute_geometry(str(image), sample_axis="col0_flipped")


def test_parquet_records_kernel_fingerprint_and_grind_gate(engine, tmp_path: Path) -> None:
    """Every parquet carries the fingerprint of the kernel pool it was traced with, and
    check_grind computes the same fingerprint for a grind with the same metakernel: a gate
    made from this pilot is accepted, one with another fingerprint is refused."""
    from photometry_etl.etl import registration_gate as rg

    truth = _analytic(PHASE_COL0_SIGN["survey"])
    image = _write_image(tmp_path / "images" / "survey", "FC21B0000007_11236000000F1B", _scene_iof(truth))
    engine.compute_geometry(str(image))
    out = tmp_path / "data" / "geometry" / "survey" / f"{image.stem}_geometry.parquet"
    meta = json.loads(pq.read_schema(out).metadata[b"vesta_geometry_orientation"])
    fp = ge.kernel_fingerprint()
    assert meta["kernel_fingerprint"] == fp["sha256"] and fp["n_kernels"] >= 6
    assert meta["sample_axis_source"] == "phase_table" and meta["surface_method"] == "ELLIPSOID"
    assert meta["code_commit"] == "test"

    prov = rg.common_provenance([meta] * 5)
    gate = {**rg.gate_verdict([0.5] * 5, [True] * 5), "provenance": {**prov, "surface_method": "DSK/UNPRIORITIZED"}}
    gp = tmp_path / "gate.json"
    gp.write_text(json.dumps(gate))
    images = [str(image)] * (rg.PILOT_MAX_IMAGES + 1)
    mk = engine.metakernel_path
    # The grind loads the kernels itself (and kclears afterwards): run it last. Fingerprint
    # under ELLIPSOID == under DSK here: the method does not change the kernel pool; the DSK
    # grind path is exercised with surface_method swapped only in require_registration_gate.
    rg.require_registration_gate(gp, phases={"survey"}, n_images=len(images),
                                 surface_method="DSK/UNPRIORITIZED", code_commit="test",
                                 kernel_fingerprint=fp["sha256"])
    bad = {**gate, "provenance": {**gate["provenance"], "kernel_fingerprint": "0" * 64}}
    gp.write_text(json.dumps(bad))
    with pytest.raises(rg.RegistrationGateError, match="kernel_fingerprint"):
        rg.require_registration_gate(gp, phases={"survey"}, n_images=len(images),
                                     surface_method="DSK/UNPRIORITIZED", code_commit="test",
                                     kernel_fingerprint=fp["sha256"])
    # check_grind itself: loads the grind's kernels fresh and must fingerprint them exactly as
    # the engine that traced the pilot did (ELLIPSOID, so the verdict is "exempt")
    r = rg.check_grind(None, images, data_root=tmp_path / "data", metakernel_path=mk,
                       surface_method="ELLIPSOID")
    assert r["status"] == "exempt"
    assert r["kernel_fingerprint"] == fp["sha256"]      # same metakernel -> same fingerprint
