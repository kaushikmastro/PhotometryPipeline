"""GeometryEngine end-to-end on synthetic SPICE kernels, against analytic sphere geometry.

Everything is built in tmp_path (no /scratch, no network): a leapseconds kernel, a type-1
SCLK for Dawn (-203), a spherical Vesta (R = 250 km) with a fixed body-fixed TK frame,
stationary Sun / Vesta / Dawn states in a binary SPK, a CK camera frame (class 3, as in
dawn_v16.tf) with one near-instant type-2 CK segment per image at SCLK start + 0.200 s (as
the grv221108 FC2 CK; camera="tk" builds the old class-4 frame for the refusal test), and an
IK for DAWN_FC2 (-203120) with a 64 x 64 pinhole and getfov() corners in the real FC2 order
(+X,+Y), (-X,+Y), (-X,-Y), (+X,-Y). A 64 x 64 FITS + detached PDS3 label is the image.
A small octahedron DSK and its PCK exercise the shape/pole pair guard (registry patched).

Guards (CLAUDE.md, "CRITICAL: pixel-geometry bugs" and bug log #1, #13):
  * pixel <-> geometry pairing: per-pixel incidence, emission, phase and range from
    compute_geometry() must equal the analytic ray/sphere values for that (row, col),
    with column 0 looking toward -X in every configured phase (Dec 2026, grv221108).
  * time: label ET = SCLK start + 0.193 s (ISIS DawnFcCamera CCD clearing) + exposure/2;
    the engine evaluates at the FC2 CK epoch within 0.02 s of it, and raises (writing
    nothing) when there is none; a TK camera frame (no FC2 CK) is refused.
  * kernel set: only the given metakernel is loaded (no dawn_dynamic.tm preference), every
    kernel is recorded in the parquet metadata, and an unknown DSK/pole pair raises.
  * X-mirror regression: the scene is asymmetric in X (Sun on the camera's +X side), so a
    mirrored column order changes incidence by tens of degrees. The pre-fix
    compute_pixel_rays (bilinear interpolation of getfov corners with column 0 = c0 =
    (+X,+Y)) is replayed and must be caught -- by the corner check, and, with that check
    bypassed, by the analytic comparison and the per-image orientation check.
  * exposure-time regression: EXPOSURE_DURATION is read with its unit (ms -> s);
    the pre-fix code used the millisecond number as seconds (5 s late for 10 ms).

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


# Camera pointing comes from a type-2 CK for DAWN_FC2 (CK id -203120), as in the grv221108
# set: one short interval per "image". The image label time is SCLK start + 0.193 s +
# exposure / 2 (ISIS DawnFcCamera); the CK epoch sits CK_OFFSET_S after the SCLK start, so
# a 10 ms exposure (label time +0.198 s) snaps by +2 ms, inside FC2_CK_MAX_SNAP_S = 0.02 s.
CK_OFFSET_S = 0.200
CK_LENGTH_S = 1.0e-4
SCLK_TICKS_PER_S = 256                # SCLK01_MODULI ( 4294967296 256 ), 1 s per count


def _sclk_et(sclk: str) -> float:
    """ET of a synthetic SCLK string "1/<count>:<tick>" (coefficients 0 0 1, TDB)."""
    count, tick = sclk.split("/")[1].split(":")
    return int(count) + int(tick) / SCLK_TICKS_PER_S


def _write_ck(path: Path, epochs_et) -> None:
    """Type-2 CK, DAWN_FC2 (-203120) relative to J2000, constant attitude CAM_TO_J2000,
    one interval [et, et + CK_LENGTH_S] per epoch."""
    handle = spiceypy.ckopn(str(path), "synthetic FC2 CK", 0)
    start = np.array([e * SCLK_TICKS_PER_S for e in epochs_et])
    stop = start + CK_LENGTH_S * SCLK_TICKS_PER_S
    quats = np.tile(spiceypy.m2q(np.ascontiguousarray(CAM_TO_J2000.T)), (len(start), 1))   # C-matrix: J2000 -> camera
    spiceypy.ckw02(handle, float(start[0]), float(stop[-1]), -203120, "J2000", "synthetic",
                   len(start), start, stop, quats, np.zeros((len(start), 3)),
                   np.full(len(start), 1.0 / SCLK_TICKS_PER_S))
    spiceypy.ckcls(handle)


def _write_dsk(path: Path, frame: str = "TEST_VESTA_FIXED", center: int = 2000004,
               second_frame: str | None = None) -> None:
    """Octahedron of radius R_KM, type-2 DSK (only for the shape/pole pairing tests);
    second_frame adds a second, identical segment in that frame."""
    v = R_KM * np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], float)
    p = np.array([[1, 3, 5], [3, 2, 5], [2, 4, 5], [4, 1, 5], [3, 1, 6], [2, 3, 6], [4, 2, 6], [1, 4, 6]])
    spaixd, spaixi = spiceypy.dskmi2(v, p, 5.0, 4, 10000, 1000, 1000, False, 200000)
    handle = spiceypy.dskopn(str(path), "synthetic", 0)
    for fr in [frame] + ([second_frame] if second_frame else []):
        spiceypy.dskw02(handle, center, 1, 2, fr, 1, np.zeros(10), -np.pi, np.pi, -np.pi / 2, np.pi / 2,
                        0.5 * R_KM, R_KM, ET_SPAN[0], ET_SPAN[1], v, p, spaixd, spaixi)
    spiceypy.dskcls(handle, True)


def _metakernel(kdir: Path, names, name: str = "synthetic.tm") -> Path:
    mk = kdir / name
    # one name per line: SPICE text-kernel lines are limited to 132 characters
    mk.write_text("KPL/MK\n\\begindata\nKERNELS_TO_LOAD = (\n" + "".join(f"  '{n}'\n" for n in names) + ")\n\\begintext\n")
    return mk


BASE_KERNELS = ("lsk.tls", "sclk.tsc", "vesta.tpc", "frames.tf", "fc2.ti", "bodies.bsp", "fc2.bc")


def _write_kernels(kdir: Path, camera: str = "ck") -> Path:
    """camera='ck': TEST_FC2 is a CK frame fed by fc2.bc (production layout); 'tk': a fixed
    TK frame (the old dawn_v11.tf layout), which the engine must refuse."""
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
        + ("FRAME_1400120_CLASS = 3\nFRAME_1400120_CLASS_ID = -203120\nFRAME_1400120_CENTER = -203\n"
           "CK_-203120_SCLK = -203\nCK_-203120_SPK = -203\n"
           if camera == "ck" else
           "FRAME_1400120_CLASS = 4\nFRAME_1400120_CLASS_ID = 1400120\nFRAME_1400120_CENTER = -203\n"
           "TKFRAME_1400120_RELATIVE = 'J2000'\nTKFRAME_1400120_SPEC = 'MATRIX'\n"
           # column-major: the frame's X, Y, Z axes expressed in J2000
           f"TKFRAME_1400120_MATRIX = ( {_fmt(CAM_TO_J2000.T)} )\n")
        + "\\begintext\n"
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
    _write_ck(kdir / "fc2.bc", [_sclk_et(SCLK_START) + CK_OFFSET_S])
    return _metakernel(kdir, BASE_KERNELS)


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
    # The synthetic kernels themselves: camera frame (from the CK, at its epoch; nowhere
    # else) and FOV corner order as intended.
    t_ck = _sclk_et(SCLK_START) + CK_OFFSET_S
    assert spiceypy.scs2e(-203, SCLK_START) == _sclk_et(SCLK_START)     # tick arithmetic of _write_ck
    np.testing.assert_allclose(spiceypy.pxform("TEST_FC2", "J2000", t_ck), CAM_TO_J2000, atol=1e-15)
    with pytest.raises(spiceypy.utils.exceptions.SpiceyError):
        spiceypy.pxform("TEST_FC2", "J2000", t_ck - 0.05)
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


def _write_image(img_dir: Path, image_id: str, iof: np.ndarray, exposure: str = "10.000 <millisecond>",
                 sclk: str = SCLK_START) -> Path:
    """FITS + detached PDS3 label. Radiance chosen so calibrate_iof_data returns `iof`."""
    img_dir.mkdir(parents=True, exist_ok=True)
    sun = spiceypy.spkpos("SUN", 0.0, "J2000", "NONE", "VESTA")[0]
    d_au = spiceypy.convrt(float(np.linalg.norm(sun)), "KM", "AU")
    radiance = (iof * F_SOLAR / (np.pi * d_au**2)).astype(np.float32)
    path = img_dir / f"{image_id}.FIT"
    fits.PrimaryHDU(radiance).writeto(path)
    path.with_suffix(".LBL").write_text(
        f'PDS_VERSION_ID = PDS3\nSPACECRAFT_CLOCK_START_COUNT = "{sclk}"\n'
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


# Expected column-0 direction per phase: -X (IK layout) for every phase, from the Dec 2026
# direction test with the grv221108 kernels (CLAUDE.md bug log #4; the Oct 2026 +X for
# HAMO/LAMO came from the misregistered old kernel set). Hard-coded here on purpose (not
# read from SAMPLE_AXIS_BY_PHASE), so a change to that table has to change this test too.
PHASE_COL0_SIGN = {"survey": -1.0, "hamo": -1.0, "lamo": -1.0}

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
    """Label time = SCLK start + 0.193 s (CCD clearing, ISIS DawnFcCamera) + exposure / 2 in
    seconds. Pre-fix: no 0.193 s, and before Oct 2026 the ms number read as seconds."""
    label = pvl.loads(f'SPACECRAFT_CLOCK_START_COUNT = "{SCLK_START}"\nEXPOSURE_DURATION = {exposure}\nEND')
    start = spiceypy.scs2e(-203, SCLK_START)
    et = engine._label_mid_exposure_et(label)
    assert et - start == pytest.approx(0.193 + half_exposure_s, abs=1e-6)


def _label(exposure: str = "10.000 <millisecond>", sclk: str = SCLK_START):
    return pvl.loads(f'SPACECRAFT_CLOCK_START_COUNT = "{sclk}"\nEXPOSURE_DURATION = {exposure}\nEND')


def test_observation_epoch_is_the_fc2_ck_epoch_near_the_isis_time(engine) -> None:
    """Time offset: the image is traced at the CK epoch nearest SCLK start + 0.193 s +
    exposure/2. Here that time is start + 0.198 s and the CK epoch start + 0.200 s: snap
    +2 ms. Old code: start + 0.005 s (no clearing delay, no CK)."""
    start = spiceypy.scs2e(-203, SCLK_START)
    ep = engine.observation_epoch(_label(), "img")
    assert ep["et_label"] - start == pytest.approx(0.198, abs=1e-6)
    assert ep["et"] - start == pytest.approx(CK_OFFSET_S, abs=1e-6)
    assert ep["ck_snap_s"] == pytest.approx(0.002, abs=1e-6)
    assert engine._extract_observation_et(_label()) - start == pytest.approx(CK_OFFSET_S, abs=1e-6)


@pytest.mark.parametrize(("exposure_ms", "allowed"), [
    (50.0, True),     # label start + 0.218 s; CK interval [0.2000, 0.2001] s: snap -0.0179 s
    (60.0, False),    # label start + 0.223 s: snap -0.0229 s, outside 0.02 s
    (70.0, False),    # label start + 0.228 s: snap -0.0279 s (a 0.04 s window would accept it)
])
def test_fc2_ck_snap_window_is_0_02_s(engine, exposure_ms: float, allowed: bool) -> None:
    """The snap to the FC2 CK is limited to 0.02 s (census residuals: -20 ... +22 ms)."""
    label = _label(f"{exposure_ms:.3f} <millisecond>")
    if allowed:
        ep = engine.observation_epoch(label, "img")
        assert abs(ep["ck_snap_s"]) <= ge.FC2_CK_MAX_SNAP_S
        assert ep["ck_snap_s"] == pytest.approx(0.2 + CK_LENGTH_S - (0.193 + exposure_ms / 2000), abs=1e-6)
    else:
        with pytest.raises(ge.FC2PointingUnavailable, match="allowed \\+-0.02 s"):
            engine.observation_epoch(label, "img")


def test_fc2_ck_max_snap_is_0_02_s() -> None:
    assert ge.FC2_CK_MAX_SNAP_S == 0.02 and ge.FC2_CCD_CLEAR_DELAY_S == 0.193


@pytest.mark.parametrize(("exposure", "sclk", "why"), [
    ("100.000 <millisecond>", SCLK_START, "label time 0.243 s: CK epoch -0.043 s away (> 0.02 s)"),
    ("10.000 <millisecond>", "1/0360001000:000", "no CK epoch within 1000 s"),
])
def test_image_without_fc2_ck_epoch_raises_and_writes_nothing(engine, tmp_path: Path, exposure, sclk, why) -> None:
    """Missing CK: no silent fallback to other pointing. The image is refused before any
    geometry is written."""
    with pytest.raises(ge.FC2PointingUnavailable, match="no FC2 pointing"):
        engine.observation_epoch(_label(exposure, sclk), "img")
    truth = _analytic(PHASE_COL0_SIGN["survey"])
    image = _write_image(tmp_path / "images" / "survey", "FC21B0000009_11236000000F1B", _scene_iof(truth),
                         exposure=exposure, sclk=sclk)
    with pytest.raises(ge.FC2PointingUnavailable):
        engine.compute_geometry(str(image))
    assert not list((tmp_path / "data").rglob("*_geometry.parquet")), why


def test_tk_camera_frame_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A fixed (TK) camera frame, as in dawn_v11.tf, would take its pointing from the
    spacecraft CK: the engine refuses it at start."""
    kdir = tmp_path / "kernels"
    mk = _write_kernels(kdir, camera="tk")
    monkeypatch.chdir(kdir)
    spiceypy.kclear()
    try:
        with pytest.raises(ge.KernelSetError, match="not 3 \\(CK\\)"):
            ge.GeometryEngine(data_root=tmp_path / "data", metakernel_path=mk, output_subdir="geometry",
                              body_fixed_frame="TEST_VESTA_FIXED", f_solar=F_SOLAR)
    finally:
        gc.collect()
        spiceypy.kclear()


def test_engine_loads_only_the_given_metakernel(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """No folder scan: a <data_root>/spice_kernels/dawn_dynamic.tm is ignored (the old
    engine preferred it)."""
    kdir = tmp_path / "kernels"
    mk = _write_kernels(kdir)
    monkeypatch.chdir(kdir)
    dyn = tmp_path / "data" / "spice_kernels" / "dawn_dynamic.tm"
    dyn.parent.mkdir(parents=True)
    dyn.write_text("KPL/MK\n\\begindata\nKERNELS_TO_LOAD = ( 'does_not_exist.bsp' )\n\\begintext\n")
    spiceypy.kclear()
    try:
        eng = ge.GeometryEngine(data_root=tmp_path / "data", metakernel_path=mk, output_subdir="geometry",
                                body_fixed_frame="TEST_VESTA_FIXED", f_solar=F_SOLAR)
        assert eng.metakernel_path == mk
        assert eng.kernel_set["kernels"] == list(BASE_KERNELS)
        del eng
    finally:
        gc.collect()
        spiceypy.kclear()


def test_parquet_records_kernels_and_epoch(engine, tmp_path: Path) -> None:
    truth = _analytic(PHASE_COL0_SIGN["survey"])
    image = _write_image(tmp_path / "images" / "survey", "FC21B0000010_11236000000F1B", _scene_iof(truth))
    engine.compute_geometry(str(image))
    out = tmp_path / "data" / "geometry" / "survey" / f"{image.stem}_geometry.parquet"
    meta = json.loads(pq.read_schema(out).metadata[b"vesta_geometry_orientation"])
    assert meta["kernels"] == list(BASE_KERNELS)              # every kernel, in load order
    assert meta["metakernel_sha256"] == ge.sha256_file(engine.metakernel_path)
    assert meta["shape_pole_pair"] is None                    # ELLIPSOID: no DSK
    assert meta["ck_snap_s"] == pytest.approx(0.002, abs=1e-6)
    assert meta["et"] - meta["et_label"] == pytest.approx(0.002, abs=1e-6)
    assert "0.193" in meta["time_rule"]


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


def test_parquet_records_kernel_fingerprint_and_grind_gate(engine, tmp_path: Path, monkeypatch) -> None:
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
    gate = {**rg.gate_verdict([0.5] * 5, [True] * 5), "licenses_grind": True,
            "images": [{"image_id": i, "orientation_status": "PASS"} for i in rg.GATE_IMAGES["survey"]],
            "provenance": {**prov, "surface_method": "DSK/UNPRIORITIZED"}}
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
    geo_root = tmp_path / "data" / "geometry"
    r = rg.check_grind(None, images, data_root=tmp_path / "data", metakernel_path=mk,
                       surface_method="ELLIPSOID", output_root=geo_root)
    assert r["status"] == "exempt"
    assert r["kernel_fingerprint"] == fp["sha256"]      # same metakernel -> same fingerprint
    # check_grind hands the gate the whole scope: the worklist plus the parquet already there
    seen = {}

    def _spy(gate_path, **kw):
        seen.update(kw)
        return {"status": "spy"}

    new = str(image.with_name("FC21B0000008_11236000100F1B.IMG"))
    monkeypatch.setattr(rg, "require_registration_gate", _spy)
    rg.check_grind(None, [new], data_root=tmp_path / "data", metakernel_path=mk,
                   surface_method="ELLIPSOID", output_root=geo_root)
    assert seen["image_ids"] == sorted([image.stem, Path(new).stem]) and seen["n_images"] == 2


# ---------------------------------------------------------------------------
# Shape / pole pairing (bug #1: DSK 110825 with pck00010 was misregistered by ~12 km)
# ---------------------------------------------------------------------------
def _pole(dec: float = 40.0, extra: str = "") -> str:
    return ("KPL/PCK\n\\begindata\nBODY2000004_POLE_RA = ( 300.0 0.0 0.0 )\n"
            f"BODY2000004_POLE_DEC = ( {dec} 0.0 0.0 )\nBODY2000004_PM = ( 10.0 1617.0 0.0 )\n{extra}\\begintext\n")


PAIR_CASES = {
    # name: (kernels after BASE_KERNELS, error match or None)
    "known_pair": (["shape.bds", "pole.tpc"], None),
    "comment_only_mention_after": (["shape.bds", "pole.tpc", "comment.tf"], None),
    "unknown_dsk": (["shape.bds", "pole.tpc"], "not a known shape/pole pair"),
    "other_pole_file": (["shape.bds", "pole2.tpc"], "which is not loaded"),
    "override_after_pole": (["shape.bds", "pole.tpc", "override.tpc"], "assigns"),
    "extra_coefficient_before": (["nut.tpc", "shape.bds", "pole.tpc"], "is not the pole file's"),
    "two_dsks": (["shape.bds", "shape2.bds", "pole.tpc"], "exactly one"),
    "dsk_in_other_frame": (["shape_j2000.bds", "pole.tpc"], "frame"),
    "dsk_other_centre": (["shape_c1.bds", "pole.tpc"], "around 2000001"),
    "dsk_second_segment_other_frame": (["shape_2seg.bds", "pole.tpc"], "segment 2 is in frame 'J2000'"),
}


@pytest.mark.parametrize("case", sorted(PAIR_CASES))
def test_shape_pole_pair_guard(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str) -> None:
    """DSK mode starts only with exactly one DSK and its own pole/PM file, with nothing else
    setting the Vesta orientation. The old engine started with any combination."""
    kdir = tmp_path / "kernels"
    _write_kernels(kdir)
    spiceypy.furnsh(str(kdir / "frames.tf"))       # dskw02 maps the frame name to its ID
    try:
        _write_dsk(kdir / "shape.bds")
        _write_dsk(kdir / "shape2.bds")
        _write_dsk(kdir / "shape_j2000.bds", frame="J2000")
        _write_dsk(kdir / "shape_c1.bds", center=2000001)
        _write_dsk(kdir / "shape_2seg.bds", second_frame="J2000")
    finally:
        spiceypy.kclear()
    (kdir / "pole.tpc").write_text(_pole())
    (kdir / "pole2.tpc").write_text(_pole(dec=41.0))
    (kdir / "override.tpc").write_text("KPL/PCK\n\\begindata\nBODY2000004_POLE_DEC = ( 41.0 0.0 0.0 )\n\\begintext\n")
    (kdir / "nut.tpc").write_text("KPL/PCK\n\\begindata\nBODY2000004_NUT_PREC_RA = ( 0.001 )\n\\begintext\n")
    (kdir / "comment.tf").write_text("KPL/FK\n\\begintext\nBODY2000004_POLE_RA = ( 1.0 ) is set in the PCK\n"
                                     "\\begindata\nFRAME_UNUSED_X = 1\n\\begintext\n")
    extra, match = PAIR_CASES[case]
    mk = _metakernel(kdir, list(BASE_KERNELS) + extra, name=f"{case}.tm")
    if case != "unknown_dsk":
        reg = {ge.sha256_file(kdir / d): {"dsk": d, "pck": "pole.tpc", "pck_sha256": ge.sha256_file(kdir / "pole.tpc")}
               for d in ("shape.bds", "shape2.bds", "shape_j2000.bds", "shape_c1.bds", "shape_2seg.bds")}
        monkeypatch.setattr(ge, "KNOWN_SHAPE_POLE_PAIRS", reg)
    monkeypatch.chdir(kdir)
    spiceypy.kclear()
    try:
        make = lambda: ge.GeometryEngine(  # noqa: E731
            data_root=tmp_path / "data", metakernel_path=mk, surface_intercept_method="DSK/UNPRIORITIZED",
            output_subdir="geometry", body_fixed_frame="TEST_VESTA_FIXED", f_solar=F_SOLAR)
        if match is None:
            eng = make()
            assert eng.shape_pole_pair["dsk"] == "shape.bds" and eng.shape_pole_pair["pck"] == "pole.tpc"
            assert eng.kernel_set["shape_pole_pair"] == eng.shape_pole_pair
            del eng
        else:
            with pytest.raises(ge.KernelSetError, match=match):
                make()
    finally:
        gc.collect()
        spiceypy.kclear()


def _pair_pool(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, extra=()) -> Path:
    """Kernel pool with the base kernels + shape.bds + pole.tpc (registered) + extra; returns kdir."""
    kdir = tmp_path / "kernels"
    _write_kernels(kdir)
    spiceypy.furnsh(str(kdir / "frames.tf"))
    try:
        _write_dsk(kdir / "shape.bds")
    finally:
        spiceypy.kclear()
    (kdir / "pole.tpc").write_text(_pole())
    reg = {ge.sha256_file(kdir / "shape.bds"): {"dsk": "shape.bds", "pck": "pole.tpc",
                                                "pck_sha256": ge.sha256_file(kdir / "pole.tpc")}}
    monkeypatch.setattr(ge, "KNOWN_SHAPE_POLE_PAIRS", reg)
    monkeypatch.chdir(kdir)
    spiceypy.kclear()
    spiceypy.furnsh(str(_metakernel(kdir, list(BASE_KERNELS) + ["shape.bds", "pole.tpc", *extra], "pair.tm")))
    return kdir


def test_pair_guard_compares_pool_values(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A Vesta orientation value changed in the pool without any later text kernel (e.g. by
    pdpool) is caught by the value comparison, not by the 'assigns' check."""
    try:
        _pair_pool(tmp_path, monkeypatch)
        assert ge.check_shape_pole_pair("TEST_VESTA_FIXED")["pck"] == "pole.tpc"
        ra = ge._pool_values("BODY2000004_POLE_RA")
        spiceypy.pdpool("BODY2000004_POLE_RA", [ra[0] + 1e-9] + ra[1:])
        with pytest.raises(ge.KernelSetError, match="is not the pole file's"):
            ge.check_shape_pole_pair("TEST_VESTA_FIXED")
    finally:
        spiceypy.kclear()


def test_pair_guard_refuses_a_binary_pck(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A binary PCK would override the text pole/PM: refused (kdata type 'PCK')."""
    try:
        _pair_pool(tmp_path, monkeypatch)
        real = ge.loaded_kernels
        monkeypatch.setattr(ge, "loaded_kernels", lambda: real() + [{"file": "/x/vesta.bpc", "type": "PCK"}])
        with pytest.raises(ge.KernelSetError, match="binary PCK"):
            ge.check_shape_pole_pair("TEST_VESTA_FIXED")
    finally:
        spiceypy.kclear()


def test_second_camera_ck_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Two CKs for DAWN_FC2 would let the snap pick pointing from either: refused."""
    kdir = tmp_path / "kernels"
    _write_kernels(kdir)
    _write_ck(kdir / "fc2b.bc", [_sclk_et(SCLK_START) + 5.0])
    mk = _metakernel(kdir, list(BASE_KERNELS) + ["fc2b.bc"], "two_ck.tm")
    monkeypatch.chdir(kdir)
    spiceypy.kclear()
    try:
        with pytest.raises(ge.KernelSetError, match="exactly one is allowed"):
            ge.GeometryEngine(data_root=tmp_path / "data", metakernel_path=mk, output_subdir="geometry",
                              body_fixed_frame="TEST_VESTA_FIXED", f_solar=F_SOLAR)
    finally:
        gc.collect()
        spiceypy.kclear()


def test_code_commit_hashes_uncommitted_changes(monkeypatch: pytest.MonkeyPatch) -> None:
    """Dirty trees get '+dirty-<hash of the changes>': two different dirty trees at one
    commit never share a code_commit (a pilot cannot license a grind of other code)."""
    import subprocess

    state = {"status": "", "diff": ""}

    def fake_run(cmd, **kw):
        out = {"rev-parse": "abc1234\n", "status": state["status"], "diff": state["diff"]}
        return subprocess.CompletedProcess(cmd, 0, stdout=next(v for k, v in out.items() if k in cmd), stderr="")

    monkeypatch.delenv("GEOMETRY_CODE_COMMIT", raising=False)
    monkeypatch.setattr(subprocess, "run", fake_run)
    assert ge._code_commit() == "abc1234"
    state.update(status=" M src/photometry_etl/etl/geometry_engine.py", diff="-a\n+b\n")
    one = ge._code_commit()
    state.update(diff="-a\n+c\n")
    two = ge._code_commit()
    assert one.startswith("abc1234+dirty-") and two.startswith("abc1234+dirty-") and one != two
    assert set(ge.CODE_COMMIT_PATHS) == {"src", "scripts/geometry", "kernels"}


GRV_DSK_SHA256 = {      # NAIF pub/naif/DAWN/kernels/dsk/dawn_vesta_grv_icq<Q>_v1.bds
    "0256": "4633618bac42487387a921b37d72a7dc1de491da63a779b0940260178d78e512",
    "0512": "cc48d28208a4b405687b8ee921749d9392d8c93da8d2eb6c19aa2226666c17d6",
    "1024": "d5a8fecbfaacda6c4e036356889f80a391b6074ee730dc240842f97c3e0a342a",
}


def test_known_pairs_registry_is_the_grv221108_set() -> None:
    """The only allowed pairs: SPC shapes icq0256 (production), icq0512 and icq1024 (the
    shape-resolution test), each with the grv221108 pole/PM file. The 110825 DSK (sha256
    b9c3c81a...) is deliberately not registered."""
    assert {h: p["dsk"] for h, p in ge.KNOWN_SHAPE_POLE_PAIRS.items()} == {
        h: f"dawn_vesta_grv_icq{q}_v1.bds" for q, h in GRV_DSK_SHA256.items()}
    for pair in ge.KNOWN_SHAPE_POLE_PAIRS.values():
        assert pair["pck"] == "dawn_vesta_grv221108_v1.tpc"
        assert pair["pck_sha256"] == "bb17489f6d933124b502a3a9a5e3491a0d94ab34bb06a7addfa760bd8c681278"
    assert not any(k.startswith("b9c3c81a") for k in ge.KNOWN_SHAPE_POLE_PAIRS)


@pytest.mark.parametrize("q", ["0512", "1024"])
def test_shape_resolution_metakernels_differ_only_in_the_dsk(q: str) -> None:
    """Same kernels in the same order and the same path symbols as the production metakernel;
    only the DSK entry differs. The production default is still icq0256."""
    kdir = ge.DEFAULT_METAKERNEL.parent
    base = ge.text_kernel_assignments(ge.DEFAULT_METAKERNEL)
    var = ge.text_kernel_assignments(kdir / f"dawn_vesta_grv221108_icq{q}_v1.tm")
    assert set(base) == set(var) == {"PATH_VALUES", "PATH_SYMBOLS", "KERNELS_TO_LOAD"}
    assert base["PATH_VALUES"] == var["PATH_VALUES"] and base["PATH_SYMBOLS"] == var["PATH_SYMBOLS"]
    diff = [(a, b) for a, b in zip(base["KERNELS_TO_LOAD"], var["KERNELS_TO_LOAD"], strict=True) if a != b]
    assert diff == [("$GRV/dawn_vesta_grv_icq0256_v1.bds", f"$GRV/dawn_vesta_grv_icq{q}_v1.bds")]
    assert GRV_DSK_SHA256[q] in (kdir / f"dawn_vesta_grv221108_icq{q}_v1.tm").read_text()


def test_text_kernel_assignments_parses_data_blocks_only(tmp_path: Path) -> None:
    p = tmp_path / "k.tpc"
    p.write_text("KPL/PCK\n\\begintext\nBODY2000004_PM = ( 1 )\n\\begindata\n"
                 "BODY2000004_PM = ( 284.64\n   1617.33  5.2D-12 )\nNAME = 'it''s'\nLIST = ( 1 )\nLIST += ( 2 3 )\n"
                 "\\begintext\nBODY2000004_POLE_RA = ( 9 )\n")
    a = ge.text_kernel_assignments(p)
    assert a == {"BODY2000004_PM": [284.64, 1617.33, 5.2e-12], "NAME": ["it's"], "LIST": [1.0, 2.0, 3.0]}
