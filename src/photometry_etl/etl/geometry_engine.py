from __future__ import annotations

import hashlib
import logging
import math
from collections.abc import Iterable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import spiceypy

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

# FORMALIZED EXCEPTION POLICY CONSTANTS
# These represent physically expected boundary conditions where an infinitely thin pixel ray
# grazing the rugged limb of Vesta misses or is obstructed by local micro-topography.
ALLOWABLE_DSK_SHORT_CODES = {
    "SPICE(DSKXTAIL)",       # Ray traces past the back/tail end of a DSK component or limb facet
    "SPICE(NOFRAMECONNECT)", # Occurs on deep-space background pixel transitions near the limb
    "SPICE(POINTNOTONFACE)"  # Calculated intercept point falls slightly outside the local bounding facet
}


def _load_planetaryimage_module():

    """Load planetaryimage with a NumPy 2 compatibility shim when required."""

    if not hasattr(np, "product"):
        np.product = np.prod  # type: ignore[attr-defined]

    try:
        import planetaryimage
        return planetaryimage
    except ValueError as exc:
        if "fromstring" not in str(exc):
            raise

        old_fromstring = np.fromstring

        def _fromstring_compat(string, dtype=float, count=-1, sep=""):
            if sep == "" and isinstance(string, (bytes, bytearray, memoryview)):
                return np.frombuffer(string, dtype=dtype, count=count)
            return old_fromstring(string, dtype=dtype, count=count, sep=sep)

        np.fromstring = _fromstring_compat  # type: ignore[assignment]
        import planetaryimage

        logging.warning("Applied NumPy compatibility shim for planetaryimage import.")
        return planetaryimage


class _DetachedFitsImage:
    """pds_img-compatible adapter for .FIT images with a detached PDS3 .LBL label.

    Exposes `.label` (dict-like PVL structure) and `.image` (2D pixel array),
    the only two attributes compute_geometry() reads off a PDS3Image.
    """

    def __init__(self, image_path: Path):
        import pvl
        from astropy.io import fits

        label_path = image_path.with_suffix(".LBL")
        if not label_path.exists():
            label_path = image_path.with_suffix(".lbl")
        if not label_path.exists():
            raise FileNotFoundError(f"No detached PDS3 label found for {image_path}")

        self.label = pvl.load(str(label_path))

        with fits.open(str(image_path)) as hdul:
            # Verified single-HDU file: PRIMARY, (1024, 1024), float32.
            # Copy out of the mmap before the file closes.
            self.image = np.array(hdul[0].data)


def _as_str(value: Any) -> str:

    """Convert SPICE return values that may be bytes to plain strings."""

    if isinstance(value, bytes):
        return value.decode("utf-8", errors="ignore").strip()
    return str(value)


def _find_label_value(label: Any, key: str) -> Any:

    """Recursively search for a key in a nested PDS label structure."""

    key_upper = key.upper()

    def _search(obj: Any) -> Any:
        if isinstance(obj, dict):
            for k, v in obj.items():
                if str(k).upper() == key_upper:
                    return v
                nested = _search(v)
                if nested is not None:
                    return nested
        return None

    return _search(label)


def _safe_float(label: Any, keys: Iterable[str], default: float) -> float:

    """Read a float value from label keys with fallback."""

    for key in keys:
        raw = _find_label_value(label, key)
        if raw is None:
            continue
        try:
            return float(raw)
        except (TypeError, ValueError):
            continue
    return default


def _to_spice_utc_string(value: Any) -> str:

    """Normalize label time values to a SPICE-friendly UTC string."""

    text = str(value).strip()
    try:
        dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=UTC)
        dt_utc = dt.astimezone(UTC)
        return dt_utc.strftime("%Y-%m-%dT%H:%M:%S.%f")
    except ValueError:
        return text.replace(" ", "T")


def _log_fatal_geometry_missing(context: str, exc: Exception) -> None:

    """Log a fatal geometry failure and preserve the original exception."""

    logging.critical("FATAL GEOMETRY MISSING: %s: %s", context, exc, exc_info=True)


def calibrate_iof_data(raw_image: np.ndarray, image_id: str, distance_au: float, f_solar: float) -> np.ndarray:

    """Convert radiance to I/F, masking PDS flags, cosmic rays, and dead pixels."""

    # Physical Radiance-to-I/F equation
    iof_data = (np.asarray(raw_image, dtype=np.float32) * np.pi * (distance_au ** 2)) / f_solar 

    # 2. Cosmic Ray & PDS Fill Value Masking
    # Physical I/F for Vesta will not exceed ~1.5 even at opposition. 
    # We set a strict physical ceiling of 2.0. Anything above is a cosmic ray or PDS flag.
    # We set a floor of -0.05 to allow for slight CCD noise floor fluctuations.
    valid_mask = np.isfinite(iof_data) & (iof_data >= -0.05) & (iof_data <= 2.0)
    
    # Set all invalid pixels (space, flags, cosmic rays) to NaN
    iof_data[~valid_mask] = np.nan
    
    # 3. Extract only the physically valid pixels for logging
    valid_iof = iof_data[valid_mask]

    if valid_iof.size == 0:
        raise RuntimeError(f"FATAL GEOMETRY MISSING: I/F array contains no valid physical pixels for {image_id}")

    iof_min = float(np.min(valid_iof))
    max_iof = float(np.max(valid_iof))

    # 4. Gentle Clipping for slight noise floor
    clip_limit = 1.5
    if iof_min < 0.0 or max_iof > clip_limit:
        logging.debug(
            "I/F minor bounds adjustment for %s (min=%.6f, max=%.6f); clipping to [0, %.1f].",
            image_id, iof_min, max_iof, clip_limit
        )
        # Only clip the valid pixels, leave NaNs alone
        iof_data[valid_mask] = np.clip(valid_iof, 0.0, clip_limit)

    return iof_data


# Column direction of the FC2 image array relative to camera +X, per mission phase.
#   "col0_minus_x": column 0 looks toward -X (dawn_fc_v02.ti "Apparent FOV Layout").
#   "col0_plus_x" : column 0 looks toward +X (what the pre-a94b0cb corner interpolation did).
# History: the Oct 2026 DSK pilots on the old kernel set (dawn_dynamic.tm: pck00010 +
# DSK 110825, ET bug) gave col0_minus_x for Survey but col0_plus_x for HAMO FC21B0009251 and
# LAMO FC21B3021977. With the grv221108 kernel set (Dec 2026, direction test jobs
# 27105910-13 / 27110541, both axes traced) every phase is col0_minus_x: HAMO orientation
# check PASS 5/5 (col0_plus_x FAILED 5/5), crater check 3/5 accepted at 0.8-5.6 px (0/5 for
# col0_plus_x); LAMO orientation check PASS 5/5 with corr lead 0.49-1.43 (col0_plus_x
# FAILED 5/5), crater check uninformative in both directions (peaks <= 0.08). Old and new
# FC2 attitude agree to <= 0.012 deg at those epochs, so the old HAMO/LAMO result was not
# an attitude flip; most likely the ~12 km misregistration (hundreds of px at HAMO/LAMO
# scale) made the old pilots compare unrelated terrain. Phases not listed here raise.
# Every image is still checked after geometry (orientation_check), whatever this says.
SAMPLE_AXIS_BY_PHASE: dict[str, str] = {
    "survey": "col0_minus_x",
    "hamo": "col0_minus_x",
    "lamo": "col0_minus_x",
}
SAMPLE_AXES = ("col0_minus_x", "col0_plus_x")


def sample_axis_for_phase(phase: str | None) -> str:
    """Pixel-column orientation for a mission phase; raises for unconfigured phases."""
    if phase not in SAMPLE_AXIS_BY_PHASE:
        raise ValueError(
            f"No FC2 sample-axis orientation configured for phase {phase!r} "
            f"(configured: {sorted(SAMPLE_AXIS_BY_PHASE)}). Run a DSK orientation pilot "
            "for this phase and add it to SAMPLE_AXIS_BY_PHASE before grinding it."
        )
    return SAMPLE_AXIS_BY_PHASE[phase]


def compute_pixel_rays(
    image_shape: tuple[int, int],
    ccd_center: tuple[float, float],
    ifov: tuple[float, float],
    sample_axis: str = "col0_minus_x",
) -> np.ndarray:
    """Build per-pixel camera ray unit vectors from the instrument kernel's pinhole model.

    Array row index == PDS line and column index == PDS sample, exactly as
    PDS3Image.open returns the image:

        x = s * (col - CCD_CENTER[0]) * IFOV[0]   s = +1 for "col0_minus_x", -1 for "col0_plus_x"
        y = (CCD_CENTER[1] - row) * IFOV[1]       row 0 is +Y (both phases)
        ray = normalize((x, y, 1))                boresight along +Z

    The column direction is not uniform across the mission (see SAMPLE_AXIS_BY_PHASE), so
    it is an explicit argument rather than a hidden convention. Optical distortion is not
    modelled.

    Returns an (ny, nx, 3) array of unit vectors in the camera frame.
    """
    if sample_axis not in SAMPLE_AXES:
        raise ValueError(f"sample_axis must be one of {SAMPLE_AXES}, got {sample_axis!r}")
    sign = 1.0 if sample_axis == "col0_minus_x" else -1.0
    ny, nx = image_shape
    cols = np.arange(nx, dtype=np.float64)
    rows = np.arange(ny, dtype=np.float64)
    x = sign * (cols - ccd_center[0]) * ifov[0]
    y = (ccd_center[1] - rows) * ifov[1]
    rays = np.empty((ny, nx, 3), dtype=np.float64)
    rays[:, :, 0] = x[None, :]
    rays[:, :, 1] = y[:, None]
    rays[:, :, 2] = 1.0
    rays /= np.linalg.norm(rays, axis=2, keepdims=True)
    return rays


def check_rays_against_fov_corners(
    rays: np.ndarray, bounds: np.ndarray, tol_rad: float, sample_axis: str = "col0_minus_x"
) -> None:
    """Fail loudly if the ray grid's outer corners disagree with getfov()'s boundary
    vectors (matched by the sign of their X/Y components, never by order) or if the grid's
    column direction is not the one requested."""
    sx = -1 if sample_axis == "col0_minus_x" else 1   # X sign of column 0
    corners = {(sx, 1): rays[0, 0], (-sx, 1): rays[0, -1], (-sx, -1): rays[-1, -1], (sx, -1): rays[-1, 0]}
    for b in np.asarray(bounds, dtype=np.float64).reshape(-1, 3):
        b = b / np.linalg.norm(b)
        key = (int(np.sign(b[0])), int(np.sign(b[1])))
        if key not in corners:
            raise RuntimeError(f"FOV boundary vector {b} has a zero X or Y component")
        sep = float(np.arccos(np.clip(np.dot(corners[key], b), -1.0, 1.0)))
        if sep > tol_rad:
            raise RuntimeError(
                f"Pixel-ray corner {key} is {sep:.3e} rad from getfov boundary {b} "
                f"(tolerance {tol_rad:.3e}); camera axis convention mismatch for {sample_axis}"
            )


def exposure_duration_seconds(exposure_duration: Any) -> float:
    """EXPOSURE_DURATION as seconds. PDS3 FC labels carry it as a pvl Quantity in
    milliseconds (e.g. 10.000 <millisecond>); float() of that Quantity silently returns
    the bare number, so the unit must be read explicitly."""
    units = str(getattr(exposure_duration, "units", "") or "").strip().lower()
    value = float(getattr(exposure_duration, "value", exposure_duration))
    if units in ("ms", "msec", "millisecond", "milliseconds"):
        return value / 1000.0
    if units in ("s", "sec", "second", "seconds"):
        return value
    raise ValueError(f"EXPOSURE_DURATION has missing or unknown units: {exposure_duration!r}")


ORIENTATION_CORR_MARGIN = 0.05   # required lead of the winning orientation in corr(iof, LS)
ORIENTATION_IOU_SLACK = 0.01     # the winner's lit-mask IoU may trail by at most this much


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    union = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / union) if union else float("nan")


def orientation_check(iof: np.ndarray, incidence_deg: np.ndarray, emission_deg: np.ndarray) -> dict:
    """Score how well an image's I/F matches its computed geometry as-is vs x-flipped.

    Inputs are (ny, nx) grids; geometry is NaN where the ray missed the body.
      corr_asis / corr_xflip : corr(iof, LS) with LS = mu0/(mu0+mu), over pixels with
                               iof > 0.01, incidence < 80, emission < 80
      iou_asis / iou_xflip   : IoU of the bright mask (iof > 5% of its 99th percentile)
                               with the predicted lit mask (incidence < 90)
    verdict: "as_is" when as-is wins corr by ORIENTATION_CORR_MARGIN without losing IoU,
    "x_flipped" for the reverse, else "undetermined". status: PASS / FAILED / FLAGGED.
    """
    iof = np.asarray(iof, dtype=np.float64)
    inc = np.asarray(incidence_deg, dtype=np.float64)
    emi = np.asarray(emission_deg, dtype=np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        mu0, mu = np.cos(np.deg2rad(inc)), np.cos(np.deg2rad(emi))
        ls = mu0 / (mu0 + mu)

    def corr(img: np.ndarray) -> float:
        with np.errstate(invalid="ignore"):
            m = np.isfinite(img) & np.isfinite(ls) & (img > 0.01) & (inc < 80) & (emi < 80)
        if m.sum() < 100:
            return float("nan")
        return float(np.corrcoef(img[m], ls[m])[0, 1])

    finite = iof[np.isfinite(iof)]
    p99 = float(np.percentile(finite, 99)) if finite.size else float("nan")
    with np.errstate(invalid="ignore"):
        bright = np.nan_to_num(iof, nan=0.0) > 0.05 * p99
        lit = np.isfinite(inc) & (inc < 90)
    out = {
        "corr_asis": corr(iof),
        "corr_xflip": corr(np.fliplr(iof)),
        "iou_asis": _iou(bright, lit),
        "iou_xflip": _iou(np.fliplr(bright), lit),
    }
    c_a, c_f = np.nan_to_num(out["corr_asis"], nan=-2.0), np.nan_to_num(out["corr_xflip"], nan=-2.0)
    i_a, i_f = np.nan_to_num(out["iou_asis"], nan=0.0), np.nan_to_num(out["iou_xflip"], nan=0.0)
    if c_a - c_f >= ORIENTATION_CORR_MARGIN and i_a >= i_f - ORIENTATION_IOU_SLACK:
        out["verdict"] = "as_is"
    elif c_f - c_a >= ORIENTATION_CORR_MARGIN and i_f >= i_a - ORIENTATION_IOU_SLACK:
        out["verdict"] = "x_flipped"
    else:
        out["verdict"] = "undetermined"
    out["status"] = {"as_is": "PASS", "x_flipped": "FAILED", "undetermined": "FLAGGED"}[out["verdict"]]
    return out


def kernel_fingerprint() -> dict:
    """Identity of the SPICE kernel pool as loaded now: sha256 over (resolved path, size)
    of every loaded kernel in load order, metakernels included. Two runs with the same
    fingerprint loaded the same files in the same order (kernels are never edited in place;
    a changed file changes size or path). Used to tie a grind to the registration-gate
    pilot it was checked with (photometry_etl.etl.registration_gate)."""
    import hashlib
    import os

    lines = []
    for i in range(spiceypy.ktotal("ALL")):
        f = spiceypy.kdata(i, "ALL")[0]
        try:
            size = os.path.getsize(f)
        except OSError:
            size = -1
        lines.append(f"{Path(f).resolve()}\t{size}\n")
    return {"sha256": hashlib.sha256("".join(lines).encode()).hexdigest(), "n_kernels": len(lines)}


# ---------------------------------------------------------------------------------------
# Kernel set, shape/pole pairing and pointing epoch (Dec 2026, branch fix/geometry-grv221108)
# ---------------------------------------------------------------------------------------
# The engine loads exactly the metakernel it is given (no folder scan). The production set
# is the versioned grv221108 metakernel below (CLAUDE.md "Kernel test d/e", variant e).
REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_METAKERNEL = REPO_ROOT / "kernels" / "dawn_vesta_grv221108_v1.tm"

# Observation time (USGS ISIS DawnFcCamera.cpp): exposure start = SCLK start count + 193 ms
# ("a delay of 193 ms while the CCD is discharged or cleared"), image time = start +
# exposure / 2. Checked against the grv221108 FC2 CK epochs (one per image; census job
# 27110542, 17,114 labels): CK epoch - this time = -0.2 ... +11.4 ms Survey, -19.3 ... +13.6 ms
# HAMO, -16.1 ... +22 ms LAMO. The 0.02 s limit lies inside that distribution: 9 LAMO images
# (DOY 12087, +20.1 ... +22 ms) are refused by it (bug log #13). The engine evaluates the image at
# the CK epoch, and only if it is within FC2_CK_MAX_SNAP_S of this time.
FC2_CCD_CLEAR_DELAY_S = 0.193
FC2_CK_MAX_SNAP_S = 0.02
# what code_commit covers (uncommitted changes there make it "+dirty-<hash>")
CODE_COMMIT_PATHS = ("src", "scripts/geometry", "kernels")
VESTA_ID = 2000004
_CK_COVER_CELL = 2_000_000       # SPICE window size (doubles); the default overflows on the FC2 CK

# DSK sha256 -> the pole/PM file (by sha256) the shape was built in. Only these pairs may be
# loaded together in DSK mode. The old 110825 DSK with pck00010 is deliberately absent: that
# combination is misregistered by ~12 km (bug #1).
KNOWN_SHAPE_POLE_PAIRS: dict[str, dict[str, str]] = {
    "4633618bac42487387a921b37d72a7dc1de491da63a779b0940260178d78e512": {
        "dsk": "dawn_vesta_grv_icq0256_v1.bds",
        "pck": "dawn_vesta_grv221108_v1.tpc",
        "pck_sha256": "bb17489f6d933124b502a3a9a5e3491a0d94ab34bb06a7addfa760bd8c681278",
    },
    "cc48d28208a4b405687b8ee921749d9392d8c93da8d2eb6c19aa2226666c17d6": {   # shape-resolution test, Dec 29 2026
        "dsk": "dawn_vesta_grv_icq0512_v1.bds",
        "pck": "dawn_vesta_grv221108_v1.tpc",
        "pck_sha256": "bb17489f6d933124b502a3a9a5e3491a0d94ab34bb06a7addfa760bd8c681278",
    },
    "d5a8fecbfaacda6c4e036356889f80a391b6074ee730dc240842f97c3e0a342a": {   # shape-resolution test, Dec 29 2026
        "dsk": "dawn_vesta_grv_icq1024_v1.bds",
        "pck": "dawn_vesta_grv221108_v1.tpc",
        "pck_sha256": "bb17489f6d933124b502a3a9a5e3491a0d94ab34bb06a7addfa760bd8c681278",
    },
}

# Kernel-pool variables that set the IAU_VESTA orientation (SPICE PCK required reading).
ORIENTATION_SUFFIXES = ("POLE_RA", "POLE_DEC", "PM", "NUT_PREC_RA", "NUT_PREC_DEC",
                        "NUT_PREC_PM", "NUT_PREC_ANGLES", "CONSTANTS_REF_FRAME",
                        "CONSTANTS_JED_EPOCH")


class KernelSetError(RuntimeError):
    """The loaded kernels are not an allowed set (shape/pole pair, camera frame, coverage)."""


class FC2PointingUnavailable(RuntimeError):
    """No FC2 CK epoch close enough to the image time: the image has no pointing."""


def sha256_file(path: str | Path) -> str:
    import hashlib

    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def loaded_kernels() -> list[dict]:
    """Every loaded kernel in load order: file, type (SPK, CK, PCK, DSK, TEXT, META, ...)."""
    out = []
    for i in range(spiceypy.ktotal("ALL")):
        f, typ, source, _handle = spiceypy.kdata(i, "ALL")
        out.append({"file": _as_str(f), "type": _as_str(typ), "source": _as_str(source)})
    return out


def text_kernel_assignments(path: str | Path) -> dict[str, list]:
    """Variables assigned in a text kernel's data blocks (\\begindata ... \\begintext), in
    file order; '+=' appends. Numbers (D or E exponents) become floats, the rest strings.
    Comment blocks are ignored, so a kernel that only names a variable in its comments
    (dawn_v16.tf names the Vesta pole) assigns nothing."""
    import re

    lines, on = [], False
    for line in Path(path).read_text(errors="replace").splitlines():
        s = line.strip()
        if s.startswith("\\begindata"):
            on = True
        elif s.startswith("\\begintext"):
            on = False
        elif on:
            lines.append(line)
    blob = "\n".join(lines)
    value = r"(\((?:'(?:[^']|'')*'|[^)'])*\)|'(?:[^']|'')*'|[^\s()]+)"
    tokens = re.compile(r"'(?:[^']|'')*'|[^\s,()]+")
    out: dict[str, list] = {}
    for m in re.finditer(r"([^\s=+()']+)\s*(\+?=)\s*" + value, blob):
        vals = []
        for t in tokens.findall(m.group(3)):
            if t.startswith("'"):
                vals.append(t[1:-1].replace("''", "'"))
            else:
                try:
                    vals.append(float(t.replace("D", "E").replace("d", "e")))
                except ValueError:
                    vals.append(t)
        if m.group(2) == "+=":
            out.setdefault(m.group(1), []).extend(vals)
        else:
            out[m.group(1)] = vals
    return out


def _pool_values(name: str) -> list | None:
    try:
        res = spiceypy.dtpool(name)          # spiceypy raises NotFoundError when absent
    except spiceypy.utils.exceptions.NotFoundError:
        return None
    if len(res) == 3:                        # older spiceypy: (found, n, type)
        found, n, typ = res
        if not found:
            return None
    else:
        n, typ = res
    if _as_str(typ) == "N":
        return [float(x) for x in spiceypy.gdpool(name, 0, n)]
    return [_as_str(x) for x in spiceypy.gcpool(name, 0, n)]


def check_shape_pole_pair(body_fixed_frame: str, pairs: dict | None = None) -> dict:
    """Raise KernelSetError unless exactly one DSK is loaded, it and the loaded pole/PM file
    are a KNOWN_SHAPE_POLE_PAIRS pair, the DSK is in body_fixed_frame around Vesta, and the
    Vesta orientation in the kernel pool is exactly that file's (no later or earlier kernel
    adds or overrides a coefficient). Returns the pair with both sha256."""
    pairs = KNOWN_SHAPE_POLE_PAIRS if pairs is None else pairs
    kernels = loaded_kernels()
    bpck = [k["file"] for k in kernels if k["type"] == "PCK"]
    if bpck:                       # a binary PCK would override the text pole/PM silently
        raise KernelSetError(f"binary PCK(s) loaded ({[Path(f).name for f in bpck]}): the Vesta "
                             "orientation must come from the registered text pole/PM file only")
    dsks = [k["file"] for k in kernels if k["type"] == "DSK"]
    if len(dsks) != 1:
        raise KernelSetError(f"{len(dsks)} DSKs loaded ({dsks}); exactly one is allowed")
    dsk = dsks[0]
    dsk_sha = sha256_file(dsk)
    pair = pairs.get(dsk_sha)
    if pair is None:
        raise KernelSetError(f"DSK {dsk} (sha256 {dsk_sha}) is not a known shape/pole pair "
                             f"(KNOWN_SHAPE_POLE_PAIRS); refusing to trace with it")
    texts = [k["file"] for k in kernels if k["type"] == "TEXT"]
    shas = [sha256_file(f) for f in texts]
    if pair["pck_sha256"] not in shas:
        raise KernelSetError(f"DSK {Path(dsk).name} needs pole file {pair['pck']} "
                             f"(sha256 {pair['pck_sha256']}), which is not loaded")
    i_pck = len(shas) - 1 - shas[::-1].index(pair["pck_sha256"])
    pck = texts[i_pck]
    keys = {f"BODY{VESTA_ID}_{s}" for s in ORIENTATION_SUFFIXES}
    for f in texts[i_pck + 1:]:
        hit = sorted(keys & set(text_kernel_assignments(f)))
        if hit:
            raise KernelSetError(f"{f}, loaded after the pole file {Path(pck).name}, assigns {hit}")
    ref = text_kernel_assignments(pck)
    for k in sorted(keys):
        pool, want = _pool_values(k), ref.get(k)
        if pool is None and want is None:
            continue
        if pool is None or want is None or len(pool) != len(want) or any(
                (a != b) if isinstance(a, str) or isinstance(b, str) else
                not math.isclose(a, b, rel_tol=1e-15, abs_tol=0.0) for a, b in zip(pool, want)):
            raise KernelSetError(f"kernel pool {k} = {pool} is not the pole file's {want} "
                                 f"({Path(pck).name}): another kernel sets it")
    # the DSK's own frame and centre, every segment
    _typ, _src, handle = spiceypy.kinfo(dsk)[:3]
    dladsc, found, frame, n_seg = spiceypy.dlabfs(handle), True, None, 0
    while found:
        descr = spiceypy.dskgd(handle, dladsc)
        frame = _as_str(spiceypy.frmnam(int(descr.frmcde)))
        n_seg += 1
        if frame != body_fixed_frame or int(descr.center) != VESTA_ID:
            raise KernelSetError(f"DSK {Path(dsk).name} segment {n_seg} is in frame {frame!r} around "
                                 f"{int(descr.center)}; the engine traces in {body_fixed_frame!r} "
                                 f"around {VESTA_ID}")
        try:
            dladsc = spiceypy.dlafns(handle, dladsc)
        except spiceypy.utils.exceptions.NotFoundError:
            found = False
        else:
            found = dladsc is not None
    return {"dsk": Path(dsk).name, "dsk_sha256": dsk_sha, "pck": Path(pck).name,
            "pck_sha256": pair["pck_sha256"], "dsk_frame": frame}


def ck_frame_intervals(frame: str) -> tuple[int, np.ndarray]:
    """For a CK-class frame: its CK id and the merged, sorted coverage intervals (ET, TDB)
    of that id over every loaded CK. Raises KernelSetError for any other frame class (a TK
    camera frame would take its pointing from the spacecraft CK: not allowed)."""
    code = spiceypy.namfrm(frame)
    if code == 0:
        raise KernelSetError(f"camera frame {frame!r} is not defined")
    _cent, frclss, clssid = spiceypy.frinfo(code)[:3]
    if int(frclss) != 3:
        raise KernelSetError(f"camera frame {frame!r} is class {int(frclss)}, not 3 (CK): its "
                             "pointing would not come from the FC2 CK. Load the grv221108 set "
                             f"({DEFAULT_METAKERNEL.name}), whose dawn_v16.tf makes DAWN_FC2 a CK frame")
    ck_id = int(clssid)
    rows = []
    files = [k["file"] for k in loaded_kernels()
             if k["type"] == "CK" and ck_id in [int(x) for x in spiceypy.ckobj(k["file"])]]
    if len(files) > 1:             # a second camera CK would be silent fallback pointing
        raise KernelSetError(f"{len(files)} loaded CKs hold camera frame {frame!r} (CK id {ck_id}): "
                             f"{[Path(f).name for f in files]}; exactly one is allowed")
    for f in files:
        k = {"file": f}
        cell = spiceypy.cell_double(_CK_COVER_CELL)
        spiceypy.ckcov(k["file"], ck_id, False, "INTERVAL", 0.0, "TDB", cover=cell)
        rows += [spiceypy.wnfetd(cell, i) for i in range(spiceypy.wncard(cell))]
    merged: list[list[float]] = []
    for a, b in sorted(rows):              # union over files: overlaps would confuse the snap
        if merged and a <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    iv = np.array(merged, dtype=np.float64).reshape(-1, 2)
    if len(iv) == 0:
        raise KernelSetError(f"no loaded CK covers camera frame {frame!r} (CK id {ck_id})")
    return ck_id, iv


def snap_to_intervals(et: float, intervals: np.ndarray) -> float:
    """The epoch inside the coverage intervals closest to et (et itself if covered)."""
    starts, ends = intervals[:, 0], intervals[:, 1]
    i = int(np.searchsorted(starts, et, side="right")) - 1
    best = None
    for j in (i, i + 1):
        if 0 <= j < len(intervals):
            t = min(max(et, starts[j]), ends[j])
            if best is None or abs(t - et) < abs(best - et):
                best = t
    return float(best)


def write_orientation_manifest(output_root: str | Path) -> Path:
    """Collect every <image_id>_orientation.json sidecar under output_root into
    output_root/orientation_manifest.csv (one row per image). Downstream builds must use
    only status == "PASS" images from this manifest."""
    import json

    output_root = Path(output_root)
    rows = [{k: json.dumps(v) if isinstance(v, (list, dict)) else v
             for k, v in json.loads(p.read_text()).items()}
            for p in sorted(output_root.rglob("*_orientation.json"))]
    path = output_root / "orientation_manifest.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def _code_commit() -> str:
    """Commit of the code doing the grind (env GEOMETRY_CODE_COMMIT wins), for provenance."""
    import os
    import subprocess

    if os.environ.get("GEOMETRY_CODE_COMMIT"):
        return os.environ["GEOMETRY_CODE_COMMIT"]
    here = str(Path(__file__).resolve().parent)
    try:
        commit = subprocess.run(
            ["git", "-C", here, "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, timeout=10, check=True,
        ).stdout.strip()
    except Exception:
        return "unknown"
    paths = [str(REPO_ROOT / p) for p in CODE_COMMIT_PATHS]
    try:
        # uncommitted engine / grind code or kernel files: the commit alone would not say
        # what ran, so the suffix carries a hash of the uncommitted changes (two different
        # dirty trees never share a code_commit, so neither can license the other's grind)
        dirty = subprocess.run(
            ["git", "-C", here, "status", "--porcelain", "--", *paths],
            capture_output=True, text=True, timeout=10, check=True,
        ).stdout.strip()
        if not dirty:
            return commit
        diff = subprocess.run(
            ["git", "-C", here, "diff", "HEAD", "--", *paths],
            capture_output=True, text=True, timeout=30, check=True,
        ).stdout
    except Exception:
        return commit + "+status-unknown"
    h = hashlib.sha256((dirty + "\n" + diff).encode()).hexdigest()[:12]
    return f"{commit}+dirty-{h}"


def compute_pixel_solid_angles(rays: np.ndarray) -> np.ndarray:
    """Per-pixel solid angle (steradians) from a camera ray-direction grid.

    Small-angle parallelogram approximation: at each pixel, the solid angle is the
    magnitude of the cross product of the local one-pixel-step tangent vectors along the
    two image axes (|d_col x d_row|). This depends only on camera geometry (the ray grid
    from compute_pixel_rays), not on the target intercept or epoch, so it is the same for
    every image from a given instrument/detector-window combination.

    The last row and last column have no "next" neighbor to forward-difference against;
    rather than pad with a duplicated ray (which would zero out that edge's difference and
    understate its solid angle), they reuse the adjacent interior pixel's step vector — a
    much closer approximation than an artificial zero, and the FOV interpolation is smooth
    enough that neighboring pixels' angular steps do not differ meaningfully.

    Returns an (ny, nx) array of solid angles in steradians.
    """
    rays = np.asarray(rays, dtype=np.float64)
    ny, nx, _ = rays.shape
    if ny < 2 or nx < 2:
        raise ValueError("Need at least a 2x2 pixel grid to estimate per-pixel solid angle.")

    d_col = np.empty_like(rays)
    d_col[:, :-1, :] = rays[:, 1:, :] - rays[:, :-1, :]
    d_col[:, -1, :] = d_col[:, -2, :]

    d_row = np.empty_like(rays)
    d_row[:-1, :, :] = rays[1:, :, :] - rays[:-1, :, :]
    d_row[-1, :, :] = d_row[-2, :, :]

    cross = np.cross(d_col, d_row)
    return np.linalg.norm(cross, axis=2)


def compute_pixel_area_km2(
    pixel_solid_angle_sr: np.ndarray,
    range_km: np.ndarray,
    emission_deg: np.ndarray,
    max_emission_for_area_deg: float,
) -> np.ndarray:
    """TRUE (unforeshortened) surface area per pixel on the body: solid_angle *
    range^2 / cos(emission) — dividing by cos(emission) undoes the foreshortening that
    solid_angle*range^2 alone gives you (see compute_projected_area_km2), recovering the
    actual physical footprint on Vesta's surface. Useful for mapping/resolution questions
    ("how many km^2 of surface does this pixel sample") — NOT the right weight for
    disk-integrated photometry; see photometry.aggregation.disk_integrate's module
    docstring for why, and use compute_projected_area_km2 for that instead.

    NaN, not clipped, wherever emission_deg > max_emission_for_area_deg or either input
    is non-finite: the projection genuinely diverges as emission -> 90 deg, so silently
    clipping would hand downstream area-weighted aggregation a plausible-looking but
    wrong finite number. Callers must handle NaN areas explicitly.

    All three array arguments must be the same shape; returns that same shape.
    """
    pixel_solid_angle_sr = np.asarray(pixel_solid_angle_sr, dtype=np.float64)
    range_km = np.asarray(range_km, dtype=np.float64)
    emission_deg = np.asarray(emission_deg, dtype=np.float64)

    area = np.full(emission_deg.shape, np.nan, dtype=np.float64)
    computable = (
        np.isfinite(emission_deg)
        & (emission_deg <= max_emission_for_area_deg)
        & np.isfinite(range_km)
        & np.isfinite(pixel_solid_angle_sr)
    )
    cos_emission = np.cos(np.deg2rad(emission_deg[computable]))
    area[computable] = (
        pixel_solid_angle_sr[computable] * range_km[computable] ** 2 / cos_emission
    )
    return area


def compute_projected_area_km2(pixel_solid_angle_sr: np.ndarray, range_km: np.ndarray) -> np.ndarray:
    """Projected (sky-plane) area per pixel: solid_angle * range^2 — the area a flat
    patch perpendicular to the line of sight would need to subtend the same angular size
    at that range. This IS the foreshortened footprint of the pixel as the observer
    actually sees it (no cos(emission) division), and is the correct integration weight
    for disk-integrated photometry: total flux received by a distant observer is
    proportional to sum(reflectance * projected_area), matching the standard definition
    used in Li et al. 2013 and published disk-integrated phase curves. See
    photometry.aggregation.disk_integrate's module docstring for the full reasoning and
    the analytic Lambertian-sphere test that pins this down.

    No singularity as emission -> 90 deg (unlike compute_pixel_area_km2): a limb pixel's
    true surface area diverges, but its projected/foreshortened area shrinks smoothly to
    zero, which is physically correct — a grazing-emission surface element contributes
    ~nothing to observed flux. NaN propagates only from NaN inputs.
    """
    pixel_solid_angle_sr = np.asarray(pixel_solid_angle_sr, dtype=np.float64)
    range_km = np.asarray(range_km, dtype=np.float64)
    return pixel_solid_angle_sr * range_km**2


class GeometryEngine:

    """Core SPICE-based ray-tracing engine supporting parameterized Ellipsoid and DSK structures."""

    def __init__(
        self, 
        data_root: str | Path, 
        metakernel_path: str | Path, 
        surface_intercept_method: str = "ELLIPSOID",
        output_subdir: str = "04_geometry_tables",
        body_fixed_frame: str = "IAU_VESTA",
        aberration_correction: str = "LT+S",
        f_solar: float = 892.0, # 1473.4
        max_emission_for_area_deg: float = 89.0
    ):
        """Initialize SPICE environment. Backward-compatible signature matching for standalone scripts.

        max_emission_for_area_deg: above this emission angle, pixel_area_km2 is emitted as
        NaN rather than a clipped/finite value, since the projected-area formula
        (solid_angle * range^2 / cos(emission)) diverges as emission -> 90 deg. Do not
        change the default without updating the corresponding schema documentation in
        compute_geometry()'s docstring.
        """
        self.data_root = Path(data_root)
        self.spice_dir = self.data_root / "spice_kernels"
        self.output_dir = self.data_root / output_subdir
        self._planetaryimage = _load_planetaryimage_module()

        # Exactly the metakernel given (Dec 2026): no preference for <data_root>/spice_kernels/
        # dawn_dynamic.tm, which listed every kernel in the folder (v11 FK with a TK camera
        # frame, pck00010 + DSK 110825: bug #1). Production: DEFAULT_METAKERNEL.
        self.metakernel_path = Path(metakernel_path)
        if not self.metakernel_path.exists():
            raise FileNotFoundError(f"Metakernel not found: {self.metakernel_path}")
        logging.info("Loading SPICE metakernel (fixed kernel set): %s", self.metakernel_path)

        self._initialize_spice()
        self.kernels = loaded_kernels()

        self.instrument = "DAWN_FC2"
        self.code_commit = _code_commit()
        self.target = "VESTA"
        self.observer = "DAWN"
        
        self.surface_intercept_method = surface_intercept_method
        self.body_fixed_frame = body_fixed_frame
        self.aberration_correction = aberration_correction
        self.f_solar = f_solar
        self.max_emission_for_area_deg = max_emission_for_area_deg

        # Fail fast if DSK mode is requested but no .bds kernels are loaded in the current pool
        method_upper = self.surface_intercept_method.upper()
        if "DSK" in method_upper:
            try:
                num_dsk_kernels = spiceypy.ktotal("DSK")
                if num_dsk_kernels == 0:
                    raise RuntimeError(
                        f"Architecture Mismatch: Tracking mode set to '{self.surface_intercept_method}', "
                        "but zero Digital Shape Kernels (.bds) are loaded in the current SPICE pool. "
                        "Verify your dynamic metakernel configuration."
                    )
                logging.info("DSK pool introspection complete. Located %d active shape kernel(s).", num_dsk_kernels)
            except spiceypy.support_types.SpiceyError as exc:
                _log_fatal_geometry_missing("Failed to query loaded SPICE pool for active DSK counts", exc)
                raise

        logging.info("GeometryEngine operational. Method=%s, Saving to=%s", 
                     self.surface_intercept_method, self.output_dir)

        try:
            self.cam_id = spiceypy.bodn2c(self.instrument)
            _, self.cam_frame, self.boresight, self.num_bounds, self.bounds = spiceypy.getfov(self.cam_id, 4)
            self.cam_frame = _as_str(self.cam_frame)
            self.ccd_center = tuple(spiceypy.gdpool(f"INS{self.cam_id}_CCD_CENTER", 0, 2))
            self.ifov = tuple(spiceypy.gdpool(f"INS{self.cam_id}_IFOV", 0, 2))
            logging.info("Successfully loaded camera model for %s", self.instrument)
        except Exception as e:
            _log_fatal_geometry_missing(f"camera FOV lookup failed for {self.instrument}", e)
            raise

        # Pointing only from the camera's own CK (no TK frame, no spacecraft-CK fallback).
        self.fc2_ck_id, self.fc2_ck_intervals = ck_frame_intervals(self.cam_frame)
        logging.info("Camera frame %s: CK id %d, %d coverage intervals", self.cam_frame,
                     self.fc2_ck_id, len(self.fc2_ck_intervals))
        # Shape and pole must belong together (bug #1: DSK 110825 vs pck00010).
        self.shape_pole_pair = (check_shape_pole_pair(self.body_fixed_frame)
                                if "DSK" in method_upper else None)
        self.kernel_set = {
            "metakernel": str(self.metakernel_path.resolve()),
            "metakernel_sha256": sha256_file(self.metakernel_path),
            "kernels": [Path(k["file"]).name for k in self.kernels if k["type"] != "META"],
            "shape_pole_pair": self.shape_pole_pair,
        }

    def _initialize_spice(self) -> None:
        """Initialize SPICE from the explicitly configured metakernel."""
        try:
            spiceypy.furnsh(str(self.metakernel_path))
        except spiceypy.support_types.SpiceyError as exc:
            _log_fatal_geometry_missing(f"metakernel load failed: {self.metakernel_path}", exc)
            raise

        try:
            spiceypy.utc2et("2000-01-01T12:00:00")
        except spiceypy.support_types.SpiceyError as exc:
            raise RuntimeError(f"SPICE loaded but time conversion failed: {exc}") from exc

    def _extract_observation_et(self, image_label: Any) -> float:
        """The epoch the image is traced at: observation_epoch(label)['et']."""
        return self.observation_epoch(image_label)["et"]

    def observation_epoch(self, image_label: Any, image_id: str = "?") -> dict:
        """Image time from the label (SCLK start + 0.193 s + exposure/2, ISIS
        DawnFcCamera), then the nearest epoch the camera CK covers. Raises
        FC2PointingUnavailable if that is more than FC2_CK_MAX_SNAP_S away: no fallback to
        any other pointing."""
        et_label = self._label_mid_exposure_et(image_label)
        et = snap_to_intervals(et_label, self.fc2_ck_intervals)
        snap = et - et_label
        if abs(snap) > FC2_CK_MAX_SNAP_S:
            raise FC2PointingUnavailable(
                f"{image_id}: nearest FC2 CK epoch is {snap:+.3f} s from SCLK start + "
                f"{FC2_CCD_CLEAR_DELAY_S} s + exposure/2 (allowed +-{FC2_CK_MAX_SNAP_S} s): "
                "no FC2 pointing for this image")
        return {"et": et, "et_label": et_label, "ck_snap_s": snap,
                "time_rule": f"SCLK start + {FC2_CCD_CLEAR_DELAY_S} s + exposure/2, snapped to the "
                             f"{self.cam_frame} CK (|snap| <= {FC2_CK_MAX_SNAP_S} s)"}

    def _label_mid_exposure_et(self, image_label: Any) -> float:
        """Mid-exposure ET: SCLK start count + FC2_CCD_CLEAR_DELAY_S + exposure / 2."""
        sclk_start = _find_label_value(image_label, "SPACECRAFT_CLOCK_START_COUNT")
        if sclk_start is None:
            raise ValueError("Could not resolve SPACECRAFT_CLOCK_START_COUNT from image label.")

        exposure_duration = _find_label_value(image_label, "EXPOSURE_DURATION")
        if exposure_duration is None:
            raise ValueError("Could not resolve EXPOSURE_DURATION from image label.")

        try:
            start_et = float(spiceypy.scs2e(-203, _as_str(sclk_start)))
        except spiceypy.support_types.SpiceyError as exc:
            _log_fatal_geometry_missing("scs2e failed for SPACECRAFT_CLOCK_START_COUNT", exc)
            raise

        try:
            exposure_seconds = exposure_duration_seconds(exposure_duration)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid EXPOSURE_DURATION value: {exposure_duration!r}") from exc

        return start_et + FC2_CCD_CLEAR_DELAY_S + 0.5 * exposure_seconds

    def _pixel_rays(self, image_shape: tuple[int, int], sample_axis: str) -> np.ndarray:
        """Build per-pixel camera rays from the IK pinhole model, checked against getfov()."""
        rays = compute_pixel_rays(image_shape, self.ccd_center, self.ifov, sample_axis)
        # Corner pixel centres sit half a pixel inside the FOV edge; allow two pixels.
        check_rays_against_fov_corners(rays, self.bounds, tol_rad=2.0 * max(self.ifov), sample_axis=sample_axis)
        return rays

    def _log_pointing_diagnostics(self, et: float, image_shape: tuple[int, int], rays: np.ndarray, image_id: str) -> None:
        """Log frame, boresight, and FOV diagnostics for one image/time (Non-fatal)."""
        cy, cx = image_shape[0] // 2, image_shape[1] // 2
        center_ray_cam = np.asarray(rays[cy, cx], dtype=np.float64)
        boresight_cam = np.asarray(self.boresight, dtype=np.float64)

        logging.info("Frame check for %s: instrument=%s cam_frame=%s body_fixed_frame=%s",
                     image_id, self.instrument, self.cam_frame, self.body_fixed_frame)

        try:
            rot = spiceypy.pxform(self.cam_frame, self.body_fixed_frame, et)
            center_ray_target = np.asarray(spiceypy.mxv(rot, center_ray_cam), dtype=np.float64)
            boresight_target = np.asarray(spiceypy.mxv(rot, boresight_cam), dtype=np.float64)
            
            logging.info("Center-pixel ray in %s for %s: x=%.9f y=%.9f z=%.9f",
                         self.body_fixed_frame, image_id, center_ray_target[0], center_ray_target[1], center_ray_target[2])
            logging.info("Boresight vector in %s for %s: x=%.9f y=%.9f z=%.9f",
                         self.body_fixed_frame, image_id, boresight_target[0], boresight_target[1], boresight_target[2])
        except spiceypy.support_types.SpiceyError as exc:
            _log_fatal_geometry_missing(f"pxform failed for {image_id}", exc)
            raise

        # Mode-aware diagnostic routing to isolate log execution issues completely from execution truth
        method_upper = self.surface_intercept_method.upper()
        if "ELLIPSOID" in method_upper:
            subpnt_method = "Intercept: ellipsoid"
        elif "DSK" in method_upper:
            subpnt_method = "Intercept: dsk/unprioritized"
        else:
            logging.warning("Unknown tracking intercept configuration context: %s. Skipping subpnt logging.", self.surface_intercept_method)
            subpnt_method = None

        if subpnt_method:
            try:
                obs_pos, _ = spiceypy.spkpos(self.observer, et, self.body_fixed_frame, self.aberration_correction, self.target)
                center_range_km = float(np.linalg.norm(np.asarray(obs_pos, dtype=np.float64)))

                spoint, _, srfvec = spiceypy.subpnt(subpnt_method, self.target, et, self.body_fixed_frame, self.aberration_correction, self.observer)
                subpnt_range_km = float(np.linalg.norm(np.asarray(srfvec, dtype=np.float64)))
                spoint = np.asarray(spoint, dtype=np.float64)

                logging.info("subpnt diagnostics (%s) for %s: obs_to_center=%.3f km obs_to_subpnt=%.3f km subpnt=(%.3f, %.3f, %.3f) km",
                             subpnt_method, image_id, center_range_km, subpnt_range_km, spoint[0], spoint[1], spoint[2])
            except spiceypy.support_types.SpiceyError as exc:
                logging.warning("Non-fatal mode subpnt diagnostics check skipped for %s: %s", image_id, exc)

        try:
            fov_shape_method = "ELLIPSOID" if "ELLIPSOID" in method_upper else "DSK/UNPRIORITIZED"
            in_fov = bool(spiceypy.fovtrg(self.instrument, self.target, fov_shape_method, self.body_fixed_frame, self.aberration_correction, self.observer, et))
            logging.info("FOV test for %s: target=%s in_%s_FOV=%s", image_id, self.target, self.instrument, in_fov)
        except spiceypy.support_types.SpiceyError as exc:
            logging.warning("Non-fatal fovtrg validation diagnostic skipped for %s: %s", image_id, exc)

    @staticmethod
    def _strict_phase_from_image_path(image_path: Path) -> str | None:
        """Mission phase from the image path, or None -- no silent default (used to pick
        the pixel orientation, where a wrong guess mirrors the geometry)."""
        parts_lower = [part.lower() for part in Path(image_path).parts]
        for phase in ("rc", "survey", "hamo", "lamo", "approach"):
            if phase in parts_lower:
                return phase
        return None

    @staticmethod
    def _phase_subdir_from_image_path(image_path: Path) -> str:
        """Resolve phase output subdir from an image path; defaults to survey.

        "approach" was added here to mirror ingestion.py's
        DataManager._phase_from_file_spec (54bd361) -- without it, images under
        calibrated_raw_images/approach/ silently fall through to the "survey" default
        and their output parquets land in output_dir/survey/, contaminating that
        baseline exactly like the known design gap already documented in CLAUDE.md's
        OPEN ITEMS (16 unrelated images from ad-hoc test runs, same root cause).
        """
        phase_names = ("rc", "survey", "hamo", "lamo", "approach")
        parts_lower = [part.lower() for part in image_path.parts]
        for phase in phase_names:
            if phase in parts_lower:
                return phase
        return "survey"

    def compute_geometry(self, image_file_path: str, sample_axis: str | None = None) -> pd.DataFrame:
        """Compute incidence/emission/phase geometry for one calibrated image.

        sample_axis: None (production) takes the column direction from SAMPLE_AXIS_BY_PHASE
        for the image's phase. A value from SAMPLE_AXES overrides it, for diagnostic traces
        only (e.g. tracing one image in both column directions); the override is recorded
        in the orientation metadata as sample_axis_source="override".

        Output schema adds four area-related columns (float64, ingredients kept
        separately from the derived values so either projection can be re-audited or
        revised without re-running SPICE):
          - range_km: spacecraft-to-surface-intercept distance for that pixel
            (norm of sincpt's srfvec), km.
          - pixel_solid_angle_sr: per-pixel angular footprint as seen from the spacecraft,
            steradians. Depends only on camera geometry (FOV + detector window), not on
            the target intercept, so it is identical across images from the same
            instrument/window.
          - pixel_area_km2: TRUE (unforeshortened) surface area on the body, km^2 —
            pixel_solid_angle_sr * range_km^2 / cos(emission). NaN (not clipped) where
            emission > max_emission_for_area_deg, since this diverges as emission ->
            90 deg. Useful for mapping/resolution questions. Do NOT use this to weight a
            disk integral — see projected_area_km2 and
            photometry.aggregation.disk_integrate's module docstring for why.
          - projected_area_km2: projected (sky-plane) area, km^2 — pixel_solid_angle_sr *
            range_km^2, i.e. the same two ingredients WITHOUT dividing by cos(emission).
            No singularity near emission=90 deg. This is the correct weight for
            disk-integrated photometry (total flux to a distant observer is
            proportional to sum(reflectance * projected_area_km2) — the Li et al. 2013 /
            standard disk-integrated-phase-curve convention).
        """
        image_path = Path(image_file_path)
        image_id = image_path.stem
        phase_subdir = self._phase_subdir_from_image_path(image_path)
        orientation_phase = self._strict_phase_from_image_path(image_path)
        if sample_axis is None:
            sample_axis = sample_axis_for_phase(orientation_phase)  # raises before any SPICE work
            sample_axis_source = "phase_table"
        else:
            if sample_axis not in SAMPLE_AXES:
                raise ValueError(f"sample_axis must be one of {SAMPLE_AXES}, got {sample_axis!r}")
            sample_axis_source = "override"
            logging.warning("Sample axis OVERRIDDEN for %s: %s (phase table: %s)", image_id, sample_axis,
                            SAMPLE_AXIS_BY_PHASE.get(orientation_phase))
        logging.info("Computing geometry for image: %s", image_id)

        # GRANULAR ERROR OBSERVABILITY EXTRACTION STAGES
        # Stage 1: PDS Image File IO
        try:
            if image_path.suffix.lower() == ".fit":
                pds_img = _DetachedFitsImage(image_path)
            else:
                pds_img = self._planetaryimage.PDS3Image.open(str(image_path))
        except Exception as e:
            _log_fatal_geometry_missing(f"Label/Image IO operation read failed for target path: {image_path}", e)
            raise

        # Stage 2: Ephemeris Time SCLK Derivation
        try:
            epoch = self.observation_epoch(pds_img.label, image_id)
            et = epoch["et"]
        except Exception as e:
            _log_fatal_geometry_missing(f"Spacecraft Clock to ET execution lookup failed for image id: {image_id}", e)
            raise

        # Stage 3: Heliocentric Vectors and Distance Conversions
        try:
            sun_pos, _ = spiceypy.spkpos("SUN", et, "J2000", self.aberration_correction, self.target)
            distance_au = spiceypy.convrt(float(spiceypy.vnorm(sun_pos)), "KM", "AU")
        except spiceypy.support_types.SpiceyError as exc:
            _log_fatal_geometry_missing(f"SPK target vector distance computation failed for image {image_id} at ET {et}", exc)
            raise


        print(f"DEBUG: PDS Image data shape: {pds_img.image.shape}")
        print(f"DEBUG: PDS Image data type: {pds_img.image.dtype}")
        print(f"DEBUG: PDS Image data min/max: {np.min(pds_img.image)}, {np.max(pds_img.image)}")

        # Stage 4: Radiometric IOF Scaling Execution
        try:
            iof_data = calibrate_iof_data(pds_img.image, image_id, distance_au, f_solar=self.f_solar)
        except Exception as e:
            _log_fatal_geometry_missing(f"Radiometric I/F scaling engine processing failed for image id: {image_id}", e)
            raise

        image_shape = iof_data.shape
        if iof_data.ndim != 2:
            raise ValueError(f"Expected 2D image array, got shape {image_shape}")

        pixel_rays_grid = self._pixel_rays(image_shape, sample_axis)
        rays_flat = pixel_rays_grid.reshape(-1, 3)
        self._log_pointing_diagnostics(et, image_shape, pixel_rays_grid, image_id)

        # Per-pixel solid angle depends only on camera geometry (the ray grid above), not
        # on the per-pixel SPICE intercept loop below, so compute it once up front.
        pixel_solid_angle_sr = compute_pixel_solid_angles(pixel_rays_grid).reshape(-1)

        n_pix = rays_flat.shape[0]
        spoints = np.full((n_pix, 3), np.nan, dtype=np.float64)

        phase = np.full(n_pix, np.nan, dtype=np.float64)
        incidence = np.full(n_pix, np.nan, dtype=np.float64)
        emission = np.full(n_pix, np.nan, dtype=np.float64)
        latitude = np.full(n_pix, np.nan, dtype=np.float64)
        longitude = np.full(n_pix, np.nan, dtype=np.float64)
        range_km = np.full(n_pix, np.nan, dtype=np.float64)

        logging.info("Tracing %d rays with SPICE sincpt using method=%s...", n_pix, self.surface_intercept_method)
        for idx in range(n_pix):
            try:
                spoint, _, srfvec = spiceypy.sincpt(
                    self.surface_intercept_method, self.target, et, self.body_fixed_frame,
                    self.aberration_correction, self.observer, self.cam_frame, rays_flat[idx]
                )
            except spiceypy.utils.exceptions.NotFoundError:
                continue
            except spiceypy.support_types.SpiceyError as exc:
                # Structured, policy-driven short-code parsing instead of ad-hoc text queries
                if "DSK" in self.surface_intercept_method.upper():
                    if getattr(exc, "short", "") in ALLOWABLE_DSK_SHORT_CODES:
                        continue
                _log_fatal_geometry_missing(f"sincpt failed for image={image_id} pixel={idx}", exc)
                raise

            spoints[idx] = spoint
            # srfvec is the observer->surface-point vector sincpt already computes
            # internally; its norm is the exact per-pixel range, previously discarded.
            range_km[idx] = float(np.linalg.norm(srfvec))

            try:
                _, lon_rad, lat_rad = spiceypy.reclat(spoint)
                longitude[idx] = np.degrees(float(lon_rad))
                latitude[idx] = np.degrees(float(lat_rad))
            except spiceypy.support_types.SpiceyError:
                pass

            try:
                illumf_result = spiceypy.illumf(
                    self.surface_intercept_method, self.target, "SUN", et,
                    self.body_fixed_frame, self.aberration_correction, self.observer, spoint
                )
                phase[idx] = float(illumf_result[2])
                incidence[idx] = float(illumf_result[3])
                emission[idx] = float(illumf_result[4])
            except spiceypy.support_types.SpiceyError as exc:
                # SYMMETRIC SHADOW/LIMB ROBUSTNESS GRACEFUL BYPASS
                if "DSK" in self.surface_intercept_method.upper():
                    if getattr(exc, "short", "") in ALLOWABLE_DSK_SHORT_CODES:
                        spoints[idx] = np.nan
                        continue
                _log_fatal_geometry_missing(f"illumf failed for image={image_id} pixel={idx}", exc)
                raise

        phase = np.rad2deg(phase)
        incidence = np.rad2deg(incidence)
        emission = np.rad2deg(emission)
        orientation = orientation_check(
            iof_data, incidence.reshape(image_shape), emission.reshape(image_shape)
        )
        orientation.update(
            image_id=image_id, phase=orientation_phase, sample_axis=sample_axis,
            sample_axis_source=sample_axis_source,
            expected_verdict="as_is", code_commit=self.code_commit,
            surface_method=self.surface_intercept_method,
            kernel_fingerprint=kernel_fingerprint()["sha256"],
            et=epoch["et"], et_label=epoch["et_label"], ck_snap_s=epoch["ck_snap_s"],
            time_rule=epoch["time_rule"], **self.kernel_set,
        )
        log = logging.info if orientation["status"] == "PASS" else logging.error
        log("Orientation check %s: %s (corr as-is %.3f / x-flip %.3f, IoU %.3f / %.3f, axis %s)",
            image_id, orientation["status"], orientation["corr_asis"], orientation["corr_xflip"],
            orientation["iou_asis"], orientation["iou_xflip"], sample_axis)
        iof_flat = iof_data.reshape(-1)
        yy, xx = np.indices(image_shape)

        pixel_area_km2 = compute_pixel_area_km2(
            pixel_solid_angle_sr, range_km, emission, self.max_emission_for_area_deg
        )
        projected_area_km2 = compute_projected_area_km2(pixel_solid_angle_sr, range_km)

        spoints_finite = np.all(np.isfinite(spoints), axis=1)
        phase_valid = np.isfinite(phase) & (phase >= 0.0) & (phase <= 180.0)
        incidence_valid = np.isfinite(incidence) & (incidence >= 0.0) & (incidence <= 180.0)
        emission_valid = np.isfinite(emission) & (emission >= 0.0) & (emission <= 180.0)
        iof_valid = np.isfinite(iof_flat)

        valid_mask = (spoints_finite & phase_valid & incidence_valid & emission_valid & iof_valid)
        n_valid = int(np.count_nonzero(valid_mask))
        if n_valid == 0:
            raise RuntimeError(f"FATAL GEOMETRY MISSING: zero valid geometry pixels inside bounding intercept for image {image_id}")

        df = pd.DataFrame({
            "image_id": np.full(n_valid, image_id, dtype=object),
            "pixel_x": xx.reshape(-1)[valid_mask].astype(np.int32),
            "pixel_y": yy.reshape(-1)[valid_mask].astype(np.int32),
            "iof": iof_flat[valid_mask].astype(np.float32),
            "incidence": incidence[valid_mask].astype(np.float32),
            "emission": emission[valid_mask].astype(np.float32),
            "phase": phase[valid_mask].astype(np.float32),
            "latitude": latitude[valid_mask].astype(np.float32),
            "longitude": longitude[valid_mask].astype(np.float32),
            # float64, not float32 like the columns above: these exist specifically so
            # the projected area can be recomputed/audited later without re-running
            # SPICE, so precision is kept rather than traded for storage compactness.
            "range_km": range_km[valid_mask].astype(np.float64),
            "pixel_solid_angle_sr": pixel_solid_angle_sr[valid_mask].astype(np.float64),
            "pixel_area_km2": pixel_area_km2[valid_mask].astype(np.float64),
            "projected_area_km2": projected_area_km2[valid_mask].astype(np.float64),
        })

        output_phase_dir = self.output_dir / phase_subdir
        output_phase_dir.mkdir(parents=True, exist_ok=True)
        
        output_path = output_phase_dir / f"{image_id}_geometry.parquet"
        tmp_path = output_path.with_suffix(".tmp")

        # POSIX ATOMIC TRANSFORMATION
        try:
            import json

            import pyarrow as pa
            import pyarrow.parquet as pq

            table = pa.Table.from_pandas(df, preserve_index=False)
            meta = dict(table.schema.metadata or {})
            meta[b"vesta_geometry_orientation"] = json.dumps(orientation).encode()
            pq.write_table(table.replace_schema_metadata(meta), tmp_path)
            tmp_path.replace(output_path)
            (output_phase_dir / f"{image_id}_orientation.json").write_text(json.dumps(orientation))
        except Exception as e:
            if tmp_path.exists():
                tmp_path.unlink()
            logging.critical("POSIX atomic write transaction failed on disk for path: %s. Exception: %s", output_path, e)
            raise

        logging.info("Saved geometry table: %s (%d rows)", output_path, len(df))
        return df

    def __del__(self):
        """Unload SPICE kernels when the object is destroyed."""
        try:
            spiceypy.kclear()
            logging.info("SPICE kernels have been unloaded.")
        except Exception as e:
            logging.error(f"Error unloading SPICE kernels: {e}")