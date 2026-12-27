"""Pole / registration check for Survey geometry (diagnostic only).

Question: is the body-fixed frame we trace in (IAU_VESTA from pck00010: pole RA 305.8,
Dec 41.4) the frame the Aug 2011 Gaskell DSK was built in? Dawn later revised the pole to
RA 309.03, Dec 42.22 (``data/dtm/dawn_vesta_SPG20160901.tpc``), ~2.5 deg away. If the DSK
assumes another pole, every surface feature in our geometry is displaced by up to
~2.5 deg x 260 km ~ 11 km (~45 Survey pixels).

Per image (a fixed-seed sample of orientation-PASS Survey images):

1. Model image: the fixed Hapke model (Case 1, floor, nocut, i,e<80 region of
   ``scripts/extract/config/ratio_map_case1_floor_nocut.json``) evaluated at each pixel's
   own (incidence, emission, phase) from the v2 geometry parquet. Measured image: the raw
   calibrated ``.IMG`` (the parquet keeps only on-body pixels, so the measured limb has to
   come from the raw array), scaled to I/F with the parquet's own I/F (and checked to be
   pixel-for-pixel the same image: corr >= 0.999).
2. Interior shift: both images band-passed (difference of Gaussians, normalised
   convolution inside each mask), then masked normalised cross-correlation (Padfield
   2012) over +/-80 px; sub-pixel peak by a parabola per axis.
3. Limb shift (where the lit limb is in the frame): edge positions along the outward
   normals of the model's lit limb, the same edge locator on both images; the shift is
   the least-squares solution of offset = n . s + b, with a per-image radial term b that
   absorbs the locator's blur / limb-profile bias (iterated against the translated model).
4. A single small rotation omega, constant in J2000, is fitted to all images together,
   with a constant camera-frame offset (2 px parameters) common to all images, so that a
   fixed boresight bias is not reported as a frame error. A pointing error moves limb and
   interior together; a frame (pole) error moves the interior but barely moves the limb of
   a near-spherical body (predicted with the PCK ellipsoid's limb contact points). Fits:
     * "differential": interior - limb (pointing cancels), images with a good limb;
     * "interior": interior shifts alone (random pointing errors act as noise).
   Each is tested at p < ROTATION_P_MAX, so the verdict's false-alarm rate is ~2 %.
   The fitted omega is split into a pole tilt (omega x p) and a spin about the pole
   (omega . p, a prime-meridian / longitude offset), and compared with the full rotation
   between pck00010 and the revised PCK at the Survey epoch (tilt 2.55 deg, plus the W0
   difference).

Conventions
-----------
* Arrays: row = PDS line, column = PDS sample, exactly as ``PDS3Image.open`` returns them
  and as ``pixel_y``/``pixel_x`` index the geometry parquet.
* A shift (dx, dy) is the position of a feature in the MEASURED image minus its position
  in the MODEL image, in pixels; dx along +column, dy along +row. ``*_km`` columns are
  sky-plane km (perpendicular to the line of sight; a distance on the surface is up to
  1/cos(e) larger).
* Camera frame (DAWN_FC2, from ``geometry_engine.compute_pixel_rays``): x = s(col - cx)
  IFOV with s = +1 for Survey (column 0 -> -X), y = (cy - row) IFOV, boresight +Z.
* omega is a rotation vector in J2000 (rad; reported in deg). The DSK body coordinates p
  of a feature map to J2000 as M p in our frame and as (I + [omega]x) M p in the true one,
  so the true minus modelled position of a surface point q (Vesta-centred, J2000) is
  omega x q. omega x p_pole is then the shift of the pole implied by the fit.

Decision rules (fixed before the run, see ``decide``):
* fewer than MIN_GOOD_INTERIOR good interior matches -> "inconclusive";
* otherwise "significant common rotation" if either fit has p < ROTATION_P_MAX AND its
  rotation moves the images by >= ROTATION_MIN_RMS_PX (rms over the fitted images);
* median |interior shift| <= 1 px and no rotation -> "pole fine";
  1 < median <= 3 px and no rotation -> "fine for 1-deg maps, geometry systematic";
  median > 3 px or a rotation -> "STOP".

Run on a compute node only (never the login node), e.g.::

    srun --nodes=1 --ntasks=1 --cpus-per-task=4 --mem=16G --partition=main \\
         --qos=standard --time=01:00:00 bash -c 'source ~/miniforge3/etc/profile.d/conda.sh; \\
         conda activate photomc_env; python -u scripts/diagnostics/check_registration.py'

Outputs (``--output-dir``, default ``outputs/pole_check``; not committed): selection.csv,
catalog.csv, results.csv, fit.json, plots/.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage
from scipy import stats

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts" / "extract"))
sys.path.insert(0, str(REPO_ROOT / "src"))

DATA_ROOT = Path("/scratch/kaushim07/vesta_data")
DEFAULT_GEOMETRY_DIR = DATA_ROOT / "geometry/gaskell_dsk256_110825_v2/survey"
DEFAULT_ORIENTATION_CSV = DATA_ROOT / "geometry/gaskell_dsk256_110825_v2/orientation_recheck_1eda8de.csv"
DEFAULT_RAW_DIR = DATA_ROOT / "calibrated_raw_images/survey"
DEFAULT_REVISED_PCK = DATA_ROOT / "dtm/dawn_vesta_SPG20160901.tpc"
DEFAULT_CONFIG = REPO_ROOT / "scripts/extract/config/ratio_map_case1_floor_nocut.json"
DEFAULT_REGION = "i80_e80"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "outputs/pole_check"

# ---- measurement settings (fixed before the run) ---------------------------------------
SEARCH_PX = 80               # +/- search range, both axes
BP_SIGMA_LO = 2.0            # DoG band-pass: suppress noise and DSK facet edges (~7 px plates)
BP_SIGMA_HI = 15.0           # ... and the large-scale shading / albedo gradient
MIN_IOF = 0.01               # measured pixels below this are shadow or sky
INTERIOR_MAX_ANGLE = 80.0    # model interior: incidence and emission < this (deg)
MODEL_ERODE_PX = 6           # erode the model interior away from limb, terminator, holes
MEAS_ERODE_PX = 3            # erode the measured mask away from shadow and limb edges
BORDER_PX = 5                # ignore pixels this close to the frame edge
PEAK_EXCLUSION_PX = 8        # secondary peak: local maxima farther than this from the main one
LATLON_TOL_DEG = 0.05        # reconstructed vs parquet lat/lon (guard)

# Interior-match acceptance rules (all must hold)
Q_MIN_PEAK = 0.20            # NCC at the peak
Q_MIN_DISTINCT = 1.25        # peak / highest secondary local maximum (if that is > 0)
Q_MIN_OVERLAP = 20000        # pixels contributing at the peak shift
Q_EDGE_MARGIN = 2            # peak must lie this far inside the +/-SEARCH_PX window

# Limb measurement
LIMB_STEP_PX = 4             # use every n-th lit-limb pixel (neighbours are not independent)
LIMB_MAX_INCIDENCE = 80.0    # lit limb only (terminator excluded)
LIMB_MIN_EMISSION = 70.0     # genuine limb (grazing view)
LIMB_PROFILE_HALF = SEARCH_PX + 15
LIMB_PROFILE_STEP = 0.25
LIMB_SMOOTH_PX = 1.0
LIMB_EDGE_FRACTION = 0.5     # edge = outermost crossing of this fraction of the inner level
L_MIN_POINTS = 40
L_MIN_EIG_FRACTION = 0.10    # smallest eigenvalue of sum(n n^T)/N: normals must span >~65 deg
L_MAX_RMS_PX = 3.0

# Decision
MIN_GOOD_INTERIOR = 10
MIN_GOOD_DIFFERENTIAL = 8
ROTATION_P_MAX = 0.01
ROTATION_MIN_RMS_PX = 1.0
BOOTSTRAP_N = 2000

N_SELECT = {("B", True): 7, ("B", False): 7, ("C", True): 3, ("C", False): 3,
            ("D", True): 2, ("D", False): 2, ("F", True): 2, ("F", False): 2}


# =========================================================================================
# Pure helpers (unit-tested in tests/test_check_registration.py)
# =========================================================================================


def bandpass(img: np.ndarray, mask: np.ndarray, lo: float = BP_SIGMA_LO,
             hi: float = BP_SIGMA_HI) -> np.ndarray:
    """Difference-of-Gaussians band-pass by normalised convolution inside ``mask``; zero
    outside. Mask edges do not create features because each smoothing is divided by the
    smoothed mask."""
    m = mask.astype(np.float64)
    f = np.where(mask, img, 0.0).astype(np.float64)

    def smooth(s):
        num = ndimage.gaussian_filter(f, s, mode="constant")
        den = ndimage.gaussian_filter(m, s, mode="constant")
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(den > 1e-3, num / den, 0.0)

    return np.where(mask, smooth(lo) - smooth(hi), 0.0)


def _xcorr(a: np.ndarray, b: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """C(s) = sum_x a(x) b(x + s) for all s, via zero-padded FFT; index s mod shape."""
    fa = np.fft.rfft2(a, shape)
    fb = np.fft.rfft2(b, shape)
    return np.fft.irfft2(np.conj(fa) * fb, shape)


def masked_ncc(fixed: np.ndarray, fmask: np.ndarray, moving: np.ndarray, mmask: np.ndarray,
               max_shift: int = SEARCH_PX) -> tuple[np.ndarray, np.ndarray]:
    """Masked normalised cross-correlation (Padfield 2012).

    ncc[S + dy, S + dx] correlates fixed(r, c) with moving(r + dy, c + dx) over the pixels
    where both masks are set, so the peak is at the shift of moving relative to fixed.
    Returns (ncc, overlap), both (2S+1, 2S+1)."""
    ny, nx = fixed.shape
    S = int(max_shift)
    shape = (ny + S + 1, nx + S + 1)
    f = np.where(fmask, fixed, 0.0).astype(np.float64)
    m = np.where(mmask, moving, 0.0).astype(np.float64)
    fm = fmask.astype(np.float64)
    mm = mmask.astype(np.float64)
    n = _xcorr(fm, mm, shape)
    sf = _xcorr(f, mm, shape)
    sm = _xcorr(fm, m, shape)
    sff = _xcorr(f * f, mm, shape)
    smm = _xcorr(fm, m * m, shape)
    sfm = _xcorr(f, m, shape)
    idx_y = np.arange(-S, S + 1) % shape[0]
    idx_x = np.arange(-S, S + 1) % shape[1]
    sel = np.ix_(idx_y, idx_x)
    n, sf, sm, sff, smm, sfm = (a[sel] for a in (n, sf, sm, sff, smm, sfm))
    n = np.round(n)
    with np.errstate(invalid="ignore", divide="ignore"):
        num = sfm - sf * sm / n
        den = np.sqrt(np.clip(sff - sf ** 2 / n, 0, None) * np.clip(smm - sm ** 2 / n, 0, None))
        ncc = np.where((n > 0) & (den > 0), num / den, np.nan)
    return ncc, n


def peak_subpixel(ncc: np.ndarray, overlap: np.ndarray,
                  exclusion: float = PEAK_EXCLUSION_PX) -> dict:
    """Integer peak, parabolic sub-pixel refinement per axis, and quality numbers."""
    S = (ncc.shape[0] - 1) // 2
    z = np.where(np.isfinite(ncc), ncc, -np.inf)
    iy, ix = np.unravel_index(int(np.argmax(z)), z.shape)
    peak = float(z[iy, ix])

    def refine(c_m, c_0, c_p):
        d = c_m - 2 * c_0 + c_p
        if not (np.isfinite(c_m) and np.isfinite(c_p)) or d >= 0:
            return 0.0
        return float(np.clip(0.5 * (c_m - c_p) / d, -0.5, 0.5))

    oy = refine(z[iy - 1, ix], peak, z[iy + 1, ix]) if 0 < iy < 2 * S else 0.0
    ox = refine(z[iy, ix - 1], peak, z[iy, ix + 1]) if 0 < ix < 2 * S else 0.0
    local_max = (z == ndimage.maximum_filter(z, size=5, mode="nearest")) & np.isfinite(z)
    yy, xx = np.indices(z.shape)
    far = np.hypot(yy - iy, xx - ix) > exclusion
    sec = z[local_max & far]
    second = float(sec.max()) if sec.size else float("nan")
    distinct = peak / second if np.isfinite(second) and second > 0 else float("inf")
    return {
        "dx": ix - S + ox, "dy": iy - S + oy, "peak": peak, "second": second,
        "distinct": distinct, "overlap": int(overlap[iy, ix]),
        "edge_distance": int(min(iy, ix, 2 * S - iy, 2 * S - ix)),
    }


def accept_interior(q: dict) -> tuple[bool, str]:
    """Interior-match acceptance rules (fixed before looking at results)."""
    reasons = []
    if not (q["peak"] >= Q_MIN_PEAK):
        reasons.append(f"peak<{Q_MIN_PEAK}")
    if not (q["distinct"] >= Q_MIN_DISTINCT):
        reasons.append(f"distinct<{Q_MIN_DISTINCT}")
    if not (q["overlap"] >= Q_MIN_OVERLAP):
        reasons.append(f"overlap<{Q_MIN_OVERLAP}")
    if not (q["edge_distance"] >= Q_EDGE_MARGIN):
        reasons.append("peak at search edge")
    return (not reasons), ";".join(reasons)


def measure_interior_shift(model_img, model_mask, meas_img, meas_mask,
                           max_shift: int = SEARCH_PX) -> dict:
    """Shift of the measured image relative to the model image (dx along +col, dy along
    +row), from band-passed masked NCC."""
    f = bandpass(model_img, model_mask)
    m = bandpass(meas_img, meas_mask)
    ncc, n = masked_ncc(f, model_mask, m, meas_mask, max_shift)
    q = peak_subpixel(ncc, n)
    q["good"], q["reject_reason"] = accept_interior(q)
    q["ncc"] = ncc
    q["model_bp"] = f
    return q


def _outward_normals(body: np.ndarray, rows: np.ndarray, cols: np.ndarray, sigma: float = 3.0):
    g = ndimage.gaussian_filter(body.astype(np.float64), sigma)
    gr, gc = np.gradient(g)
    nr, nc = -gr[rows, cols], -gc[rows, cols]
    norm = np.hypot(nr, nc)
    ok = norm > 1e-6
    return nr / np.where(ok, norm, 1), nc / np.where(ok, norm, 1), ok


def limb_points(valid: np.ndarray, incidence: np.ndarray, emission: np.ndarray,
                step: int = LIMB_STEP_PX, border: int = BORDER_PX) -> dict:
    """Lit-limb pixels of the model: on-body pixels (holes filled) with an off-body
    4-neighbour, not at the frame edge, incidence < LIMB_MAX_INCIDENCE and emission >
    LIMB_MIN_EMISSION. Returns rows, cols and unit outward normals (n_row, n_col)."""
    body = ndimage.binary_fill_holes(valid)
    edge = body & ~ndimage.binary_erosion(body, structure=ndimage.generate_binary_structure(2, 1),
                                          border_value=1)
    ny, nx = body.shape
    rr, cc = np.nonzero(edge)
    keep = (rr >= border) & (rr < ny - border) & (cc >= border) & (cc < nx - border)
    rr, cc = rr[keep], cc[keep]
    with np.errstate(invalid="ignore"):
        lit = (incidence[rr, cc] < LIMB_MAX_INCIDENCE) & (emission[rr, cc] > LIMB_MIN_EMISSION)
    rr, cc = rr[lit], cc[lit]
    order = np.lexsort((cc, rr))
    rr, cc = rr[order][::step], cc[order][::step]
    nr, nc, ok = _outward_normals(body, rr, cc)
    return {"row": rr[ok], "col": cc[ok], "n_row": nr[ok], "n_col": nc[ok]}


def edge_position(profile: np.ndarray, t: np.ndarray,
                  fraction: float = LIMB_EDGE_FRACTION) -> float:
    """Outermost position where the profile falls through ``fraction`` of its inner level
    (the 90th percentile of the profile where t < 0, i.e. inside the model limb). NaN if no
    clean body-to-sky transition is found."""
    p = np.asarray(profile, dtype=np.float64)
    if not np.all(np.isfinite(p)):
        return float("nan")
    inner = p[t < 0]
    if inner.size == 0:
        return float("nan")
    level = np.percentile(inner, 90)
    if not level > 0:
        return float("nan")
    thr = fraction * level
    above = p >= thr
    if not above.any() or above[-1]:
        return float("nan")             # never bright, or still bright at the profile end
    k = int(np.nonzero(above)[0][-1])   # last sample above threshold
    tail = p[k + 1:]
    if tail.size < 5 or np.median(tail) > 0.2 * level:
        return float("nan")             # no sky beyond the edge
    t0, t1, p0, p1 = t[k], t[k + 1], p[k], p[k + 1]
    return float(t0 + (p0 - thr) / (p0 - p1) * (t1 - t0))


def _limb_offsets(model, meas, pts: dict, t: np.ndarray):
    """Edge offsets edge(measured) - edge(model) along each limb normal (see
    measure_limb_shift). Returns offsets, normals (x, y) and the indices used."""
    ny, nx = model.shape
    k0 = int(np.argmin(np.abs(t)))
    offs, normals, used = [], [], []
    for k in range(len(pts["row"])):
        r0, c0 = pts["row"][k], pts["col"][k]
        nr, nc = pts["n_row"][k], pts["n_col"][k]
        rr, cc = r0 + t * nr, c0 + t * nc
        inside = (rr >= 0) & (rr <= ny - 1) & (cc >= 0) & (cc <= nx - 1)
        # the in-frame stretch of the profile that contains the model limb (t = 0); an
        # edge beyond the frame is then not found (NaN), never mislocated
        if not inside[k0]:
            continue
        lo = k0 - int(np.argmin(inside[k0::-1])) + 1 if not inside[:k0 + 1].all() else 0
        hi = k0 + int(np.argmin(inside[k0:])) if not inside[k0:].all() else len(t)
        ts, rs, cs = t[lo:hi], rr[lo:hi], cc[lo:hi]
        e_mod = edge_position(ndimage.map_coordinates(model, [rs, cs], order=1), ts)
        e_mea = edge_position(ndimage.map_coordinates(meas, [rs, cs], order=1), ts)
        if np.isfinite(e_mod) and np.isfinite(e_mea):
            offs.append(e_mea - e_mod)
            normals.append((nc, nr))          # (x, y) = (col, row) components
            used.append(k)
    return np.asarray(offs, float), np.asarray(normals, float).reshape(-1, 2), np.asarray(used, int)


def _clipped_lstsq(o: np.ndarray, Nv: np.ndarray):
    keep = np.ones(len(o), bool)
    for _ in range(5):
        s, *_ = np.linalg.lstsq(Nv[keep], o[keep], rcond=None)
        res = o - Nv @ s
        mad = 1.4826 * np.median(np.abs(res[keep] - np.median(res[keep])))
        new = np.abs(res) <= max(3 * mad, 0.5)
        if np.array_equal(new, keep) or new.sum() < 3:
            break
        keep = new
    s, *_ = np.linalg.lstsq(Nv[keep], o[keep], rcond=None)
    return s, keep


def _with_radial(Nv: np.ndarray) -> np.ndarray:
    """Design rows (n_x, n_y, 1): a translation plus a per-image radial offset b. The edge
    locator is biased radially (outward with blur, either way when the measured limb
    profile differs from the model's: 0.2-0.5 px in the review's tests); b absorbs that
    instead of letting it leak into the translation along the mean lit-limb normal."""
    return np.hstack([Nv, np.ones((len(Nv), 1))])


def measure_limb_shift(model_img, meas_img, pts: dict, max_iter: int = 4) -> dict:
    """Limb shift (dx, dy) from edge offsets along the model limb's outward normals.

    Each point: offset = edge(measured profile) - edge(model profile), the same locator on
    both. The model offset_k = n_k . s + b (translation s, radial term b, see _with_radial)
    is fitted in least squares with 3-sigma (MAD) clipping. That is first order in s (a
    curved limb adds ~|s|^2 / 2r), so the measurement is repeated against the model
    translated by the current estimate until the correction is < 0.01 px; the result is
    exact for a pure translation. The arc-straightness rule uses the translation-only
    normal matrix (as fixed before the run); ``eig_fraction_marginal`` is the same after
    marginalising b (it is small for a half-lit limb, where s along the mean normal and b
    are correlated; their joint uncertainty is in sig_dx / sig_dy).
    """
    t = np.arange(-LIMB_PROFILE_HALF, LIMB_PROFILE_HALF + 1e-9, LIMB_PROFILE_STEP)
    model = ndimage.gaussian_filter(np.nan_to_num(model_img, nan=0.0), LIMB_SMOOTH_PX)
    meas = ndimage.gaussian_filter(np.nan_to_num(meas_img, nan=0.0), LIMB_SMOOTH_PX)
    out = {"n_points": 0, "dx": np.nan, "dy": np.nan, "radial": np.nan, "sig_dx": np.nan,
           "sig_dy": np.nan, "rms": np.nan, "eig_fraction": np.nan,
           "eig_fraction_marginal": np.nan, "good": False, "reject_reason": "",
           "used_index": np.array([], dtype=int), "offsets": np.array([]), "iterations": 0}
    total = np.zeros(2)
    for it in range(max_iter):
        model_s = model if it == 0 else ndimage.shift(model, (total[1], total[0]), order=1)
        o, Nv, used = _limb_offsets(model_s, meas, pts, t)
        out.update(n_points=len(o), used_index=used, offsets=o, iterations=it + 1)
        if len(o) < L_MIN_POINTS:
            out["reject_reason"] = f"points<{L_MIN_POINTS}"
            return out
        N3 = _with_radial(Nv)
        ds, keep = _clipped_lstsq(o, N3)
        total = total + ds[:2]
        if np.hypot(*ds[:2]) < 0.01:
            break
    res = o[keep] - N3[keep] @ ds
    nk = int(keep.sum())
    M = Nv[keep].T @ Nv[keep]
    M3 = N3[keep].T @ N3[keep]
    eig = float(np.linalg.eigvalsh(M / max(nk, 1))[0])
    schur = M3[:2, :2] - np.outer(M3[:2, 2], M3[:2, 2]) / M3[2, 2]
    eig_m = float(np.linalg.eigvalsh(schur / max(nk, 1))[0])
    rms = float(np.sqrt(np.sum(res ** 2) / max(nk - 3, 1))) if nk else np.nan
    cov = np.linalg.pinv(M3) * (rms ** 2)
    out.update(dx=float(total[0]), dy=float(total[1]), radial=float(ds[2]),
               sig_dx=float(np.sqrt(cov[0, 0])), sig_dy=float(np.sqrt(cov[1, 1])), rms=rms,
               eig_fraction=eig, eig_fraction_marginal=eig_m, n_points=nk, keep=keep,
               normal_matrix=M3)
    reasons = []
    if nk < L_MIN_POINTS:
        reasons.append(f"points<{L_MIN_POINTS}")
    if not eig >= L_MIN_EIG_FRACTION:
        reasons.append(f"arc too straight (eig {eig:.3f})")
    if not rms <= L_MAX_RMS_PX:
        reasons.append(f"rms>{L_MAX_RMS_PX}")
    out["good"] = not reasons
    out["reject_reason"] = ";".join(reasons)
    return out


def _skew(v: np.ndarray) -> np.ndarray:
    """[v]x for (..., 3) vectors: [v]x w = v x w."""
    z = np.zeros(v.shape[:-1])
    return np.stack([np.stack([z, -v[..., 2], v[..., 1]], -1),
                     np.stack([v[..., 2], z, -v[..., 0]], -1),
                     np.stack([-v[..., 1], v[..., 0], z], -1)], -2)


def projection_jacobian(P_cam: np.ndarray, ifov: tuple[float, float], sign: float) -> np.ndarray:
    """d(col, row)/d(P) for camera-frame points P (N, 3): col = cx + sign X/(Z IFOVx),
    row = cy - Y/(Z IFOVy). Returns (N, 2, 3)."""
    X, Y, Z = P_cam[:, 0], P_cam[:, 1], P_cam[:, 2]
    D = np.zeros((len(P_cam), 2, 3))
    D[:, 0, 0] = sign / (Z * ifov[0])
    D[:, 0, 2] = -sign * X / (Z ** 2 * ifov[0])
    D[:, 1, 1] = -1.0 / (Z * ifov[1])
    D[:, 1, 2] = Y / (Z ** 2 * ifov[1])
    return D


def displacement_jacobian(P_cam: np.ndarray, c_cam: np.ndarray, C_j2000_to_cam: np.ndarray,
                          ifov: tuple[float, float], sign: float) -> np.ndarray:
    """(N, 2, 3) J with (dcol, drow) = J @ omega for a small rotation omega (rad, J2000) of
    the body about its centre. P_cam: surface points relative to the camera (camera frame);
    c_cam: body centre relative to the camera (camera frame)."""
    q = P_cam - c_cam[None, :]
    # delta_cam = C (omega x q_j2000) = (C omega) x q_cam = -[q_cam]x C omega
    dP = -_skew(q) @ C_j2000_to_cam
    return projection_jacobian(P_cam, ifov, sign) @ dP


def silhouette_jacobian(P_cam: np.ndarray, c_cam: np.ndarray, C_j2000_to_cam: np.ndarray,
                        n_col: np.ndarray, n_row: np.ndarray, ifov: tuple[float, float],
                        sign: float, keep: np.ndarray | None = None,
                        radii: tuple[float, float, float] | None = None,
                        R_cam_to_body: np.ndarray | None = None) -> np.ndarray:
    """(2, 3) L with predicted limb shift (dx, dy) = L @ omega.

    For a convex body the silhouette moves along its outward surface normal n3 by
    (omega x p*) . n3, p* the contact point (support-function derivative); for a sphere
    rotating about its centre this is zero. At the limb the surface normal is perpendicular
    to the line of sight and lies in the plane of the line of sight and the image-plane
    normal, so n3 = the camera-frame image normal (sign n_col, -n_row, 0) made perpendicular
    to the ray (its projection is then exactly the image normal).

    The contact point is NOT the limb pixel's own surface point: a pixel centre half a pixel
    inside the limb hits the surface ~sqrt(R px) deeper along the line of sight. So p* is
    the pixel's point moved along the ray to the contact depth of the triaxial ellipsoid
    ``radii`` (body frame, ``R_cam_to_body``), i.e. p* . d = (A^2 n_b / |A n_b|) . d; without
    an ellipsoid the depth is 0 (sphere). The displacement n3 * s is projected with
    projection_jacobian, its component along the image normal is the normal offset, and the
    2-D shift is the least-squares fit of those offsets, as in measure_limb_shift."""
    if keep is None:
        keep = np.ones(len(P_cam), bool)
    P, nc, nr = P_cam[keep], n_col[keep], n_row[keep]
    q = P - c_cam[None, :]
    d = P / np.linalg.norm(P, axis=1, keepdims=True)
    v = np.stack([sign * nc, -nr, np.zeros_like(nc)], -1)
    n3 = v - np.sum(v * d, axis=1, keepdims=True) * d
    n3 /= np.linalg.norm(n3, axis=1, keepdims=True)
    depth = np.zeros(len(P))
    if radii is not None:
        A2 = np.asarray(radii, float) ** 2
        nb = n3 @ np.asarray(R_cam_to_body).T                  # body frame
        pb = nb * A2 / np.sqrt(np.sum(nb ** 2 * A2, axis=1, keepdims=True))
        depth = np.sum((pb @ np.asarray(R_cam_to_body)) * d, axis=1)
    q = q - np.sum(q * d, axis=1, keepdims=True) * d + depth[:, None] * d
    # (omega_cam x q) . n3 = omega_cam . (q x n3) = (q x n3)^T C omega   [km per rad]
    g = np.cross(q, n3) @ C_j2000_to_cam                       # (N, 3)
    Nv = np.stack([nc, nr], -1)                                # image normal, (x, y)
    img_of_n3 = projection_jacobian(P, ifov, sign) @ n3[..., None]   # (N, 2, 1) px per km
    off = np.sum(Nv * img_of_n3[..., 0], axis=1)               # normal offset px per km
    g_px = g * off[:, None]                                    # (N, 3) px per rad
    N3 = _with_radial(Nv)                                      # same model as the measurement
    return (np.linalg.pinv(N3.T @ N3) @ (N3.T @ g_px))[:2]


def _design(A: np.ndarray, offset: bool) -> np.ndarray:
    """Rows of the linear model for stacked (dx, dy): omega (3) and, with ``offset``, a
    constant camera-frame shift (2) common to all images."""
    X = A.reshape(-1, 3)
    if offset:
        X = np.hstack([X, np.tile(np.eye(2), (len(A), 1))])
    return X


def fit_rotation(y: np.ndarray, A: np.ndarray, n_boot: int = BOOTSTRAP_N, seed: int = 0,
                 offset: bool = True) -> dict:
    """Least-squares omega (rad, J2000) from per-image 2-vectors y (n, 2) = A (n, 2, 3) omega
    [+ b]. With ``offset`` (default) a constant camera-frame shift b (px), common to all
    images, is fitted as well: a fixed boresight / camera-alignment bias is constant in the
    camera frame and would otherwise be absorbed by omega and reported as a frame error.
    Errors come from the residual scatter (unknown per-image noise, e.g. random pointing),
    with a bootstrap over images as a check. Significance of omega: F-test of the full model
    against the same model without omega (offset only, or zero)."""
    y = np.asarray(y, float)
    A = np.asarray(A, float)
    n = len(y)
    k = 5 if offset else 3
    out = {"n_images": n, "offset_fitted": offset}
    if 2 * n <= k + 1:
        out["status"] = "too few images"
        return out
    Y = y.reshape(-1)
    X = _design(A, offset)
    beta, *_ = np.linalg.lstsq(X, Y, rcond=None)
    res = Y - X @ beta
    dof = len(Y) - k
    rss1 = float(res @ res)
    s2 = rss1 / dof
    cov_all = s2 * np.linalg.inv(X.T @ X)
    w, cov = beta[:3], cov_all[:3, :3]
    if offset:
        b0, *_ = np.linalg.lstsq(X[:, 3:], Y, rcond=None)
        rss0 = float(np.sum((Y - X[:, 3:] @ b0) ** 2))
    else:
        rss0 = float(Y @ Y)
    F = (rss0 - rss1) / 3 / s2
    pF = float(stats.f.sf(F, 3, dof))
    chi2 = float(w @ np.linalg.solve(cov, w))
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        Xb, Yb = _design(A[idx], offset), y[idx].reshape(-1)
        if np.linalg.matrix_rank(Xb) == k:
            boots.append(np.linalg.lstsq(Xb, Yb, rcond=None)[0][:3])
    boots = np.asarray(boots)
    pred = A @ w
    out.update(
        status="ok", omega_rad=w.tolist(), cov_rad2=cov.tolist(),
        omega_deg=np.rad2deg(w).tolist(), sigma_deg=np.rad2deg(np.sqrt(np.diag(cov))).tolist(),
        boot_sigma_deg=np.rad2deg(boots.std(axis=0)).tolist() if len(boots) else None,
        angle_deg=float(np.rad2deg(np.linalg.norm(w))), chi2=chi2,
        p_value=float(stats.chi2.sf(chi2, 3)), F=F, p_value_F=pF,
        offset_px=beta[3:].tolist() if offset else None,
        offset_sigma_px=np.sqrt(np.diag(cov_all)[3:]).tolist() if offset else None,
        rms_data_px=float(np.sqrt(np.mean(np.sum(y ** 2, 1)))),
        rms_resid_px=float(np.sqrt(rss1 / n)),
        rms_rotation_px=float(np.sqrt(np.mean(np.sum(pred ** 2, 1)))),
        explained_fraction=float(1 - rss1 / (Y @ Y)) if Y @ Y > 0 else float("nan"),
        explained_by_rotation=float(1 - rss1 / rss0) if rss0 > 0 else float("nan"),
        condition_number=float(np.linalg.cond(X)),
        cov_eigen_sigma_deg=np.rad2deg(np.sqrt(np.clip(np.linalg.eigvalsh(cov), 0, None))).tolist(),
    )
    return out


def radec_unit(ra_deg: float, dec_deg: float) -> np.ndarray:
    a, d = np.deg2rad(ra_deg), np.deg2rad(dec_deg)
    return np.array([np.cos(d) * np.cos(a), np.cos(d) * np.sin(a), np.sin(d)])


def pole_comparison(fit: dict, pole_ours: tuple[float, float], pole_revised: tuple[float, float]) -> dict:
    """Pole shift implied by omega (omega x p) in (east = d(RA) cos Dec, north = d(Dec)), deg,
    with 1-sigma errors, against the revised-minus-ours pole; plus the spin component
    omega . p (a prime-meridian / longitude offset)."""
    p = radec_unit(*pole_ours)
    a, d = np.deg2rad(pole_ours[0]), np.deg2rad(pole_ours[1])
    east = np.array([-np.sin(a), np.cos(a), 0.0])
    north = np.array([-np.sin(d) * np.cos(a), -np.sin(d) * np.sin(a), np.cos(d)])
    Mproj = np.stack([east, north]) @ _skew(-p[None, :])[0]   # (omega x p) = -[p]x omega
    w = np.asarray(fit["omega_rad"])
    cov = np.asarray(fit["cov_rad2"])
    dp = Mproj @ w
    dp_cov = Mproj @ cov @ Mproj.T
    expected = np.stack([east, north]) @ (radec_unit(*pole_revised) - p)
    sep = float(np.rad2deg(np.arccos(np.clip(p @ radec_unit(*pole_revised), -1, 1))))
    spin = float(p @ w)
    spin_sig = float(np.sqrt(p @ cov @ p))

    def mahal(v):
        return float(np.sqrt(v @ np.linalg.solve(dp_cov, v)))

    return {
        "pole_ours_radec": list(pole_ours), "pole_revised_radec": list(pole_revised),
        "pole_separation_deg": sep,
        "fit_pole_shift_east_north_deg": np.rad2deg(dp).tolist(),
        "fit_pole_shift_sigma_deg": np.rad2deg(np.sqrt(np.diag(dp_cov))).tolist(),
        "fit_pole_shift_deg": float(np.rad2deg(np.linalg.norm(dp))),
        "expected_pole_shift_east_north_deg": np.rad2deg(expected).tolist(),
        "mahalanobis_from_zero": mahal(dp), "mahalanobis_from_expected": mahal(dp - expected),
        "spin_offset_deg": float(np.rad2deg(spin)), "spin_offset_sigma_deg": float(np.rad2deg(spin_sig)),
    }


def rotation_significant(fit: dict) -> bool:
    return (fit.get("status") == "ok" and fit["p_value_F"] < ROTATION_P_MAX
            and fit["rms_rotation_px"] >= ROTATION_MIN_RMS_PX)


def decide(interior_shifts_px: np.ndarray, fits: dict[str, dict]) -> dict:
    """Verdict from the rules fixed in the module docstring."""
    s = np.asarray(interior_shifts_px, float)
    n = int(np.isfinite(s).sum())
    # the two pre-specified fits only; "differential_with_offset" is a reported sensitivity check
    sig = {k: rotation_significant(fits[k]) for k in ("interior", "differential") if k in fits}
    med = float(np.nanmedian(s)) if n else float("nan")
    if n < MIN_GOOD_INTERIOR:
        verdict = "inconclusive"
        text = f"only {n} good interior matches (< {MIN_GOOD_INTERIOR}); no verdict"
    elif any(sig.values()) or med > 3.0:
        verdict = "STOP"
        text = (f"median |shift| {med:.2f} px; significant rotation in "
                f"{[k for k, v in sig.items() if v] or 'none'}")
    elif med <= 1.0:
        verdict = "pole fine"
        text = f"median |shift| {med:.2f} px <= 1 px, no common rotation"
    else:
        verdict = "fine for 1-deg maps; record as geometry systematic"
        text = f"median |shift| {med:.2f} px in (1, 3], no common rotation"
    return {"verdict": verdict, "text": text, "n_good_interior": n, "median_shift_px": med,
            "rotation_significant": sig}


def select_images(catalog: pd.DataFrame, quota: dict = N_SELECT, seed: int = 20261223) -> pd.DataFrame:
    """Spread the sample over sub-spacecraft longitude, date and phase within each
    (version letter, limb visible) group: greedy max-min distance in (cos lon, sin lon,
    date, phase) scaled to comparable ranges, first image drawn with a fixed seed."""
    rng = np.random.default_rng(seed)
    t = catalog["et"].to_numpy(float)
    ph = catalog["phase_deg"].to_numpy(float)
    lon = np.deg2rad(catalog["subsc_lon_deg"].to_numpy(float))
    feat = np.column_stack([np.cos(lon), np.sin(lon),
                            2 * (t - t.min()) / max(np.ptp(t), 1e-9),
                            2 * (ph - ph.min()) / max(np.ptp(ph), 1e-9)])
    chosen = []
    for (letter, limb), k in quota.items():
        idx = np.nonzero((catalog["version_letter"].to_numpy() == letter)
                         & (catalog["with_limb"].to_numpy() == limb))[0]
        if len(idx) == 0:
            continue
        pick = [int(rng.choice(idx))]
        while len(pick) < min(k, len(idx)):
            d = np.min(np.linalg.norm(feat[idx][:, None, :] - feat[pick][None, :, :], axis=2), axis=1)
            d[np.isin(idx, pick)] = -1
            pick.append(int(idx[int(np.argmax(d))]))
        chosen.extend(pick)
    return catalog.iloc[sorted(chosen)].reset_index(drop=True)


# =========================================================================================
# I/O (real data; compute node only)
# =========================================================================================


@dataclass
class Spice:
    engine: object
    sign: float
    sample_axis: str


def make_spice(data_root: Path, metakernel: Path | None = None) -> Spice:
    """Engine (kernels only; it never writes here). metakernel=None: the engine's production
    set DEFAULT_METAKERNEL (grv221108; since Dec 2026 the engine loads exactly the metakernel
    it is given). The image epochs come from the engine (SCLK start + 0.193 s + exposure/2,
    snapped to the FC2 CK), as in the trace. The v2 products were traced with
    dawn_dynamic.tm, which the engine now refuses (TK camera frame): measure them with an
    engine from before fix/geometry-grv221108."""
    from photometry_etl.etl.geometry_engine import DEFAULT_METAKERNEL, GeometryEngine, sample_axis_for_phase
    if metakernel is None:
        metakernel = DEFAULT_METAKERNEL
    # data_root without spice_kernels/: kept from the time the engine preferred
    # <data_root>/spice_kernels/dawn_dynamic.tm (harmless now, still checked)
    root = Path(metakernel).resolve().parent / "UNUSED_no_dynamic_metakernel"
    if (root / "spice_kernels").exists():
        raise RuntimeError(f"{root}/spice_kernels exists; the engine would ignore {metakernel}")
    eng = GeometryEngine(data_root=root, metakernel_path=metakernel,
                         surface_intercept_method="DSK/UNPRIORITIZED",
                         output_subdir="UNUSED_pole_check_never_written")
    if Path(eng.metakernel_path).resolve() != Path(metakernel).resolve():
        raise RuntimeError(f"engine loaded {eng.metakernel_path}, expected {metakernel}")
    axis = sample_axis_for_phase("survey")
    sign = 1.0 if axis == "col0_minus_x" else -1.0
    if sign != 1.0:   # Survey: column 0 -> -X (CLAUDE.md conventions table)
        raise RuntimeError(f"Survey sample axis is {axis!r}; expected col0_minus_x")
    return Spice(engine=eng, sign=sign, sample_axis=axis)


def read_pck_coefficients(path: Path, body: str = "2000004") -> dict[str, list[float]]:
    """Every numeric BODY<body>_<KEY> assignment in the \\begindata blocks of a text kernel,
    as {KEY: values}. A value list may span several lines (e.g. dawn_vesta_grv221108_v1.tpc);
    '+=' appends; a later assignment replaces an earlier one, as in the kernel pool."""
    import re
    head = re.compile(rf"^BODY{body}_([A-Z0-9_]+)\s*(\+?=)\s*(.*)$", re.IGNORECASE)
    out: dict[str, list[float]] = {}
    in_data, key, op, buf = False, None, "=", ""
    for line in path.read_text(errors="replace").splitlines():
        s = line.strip()
        if key is None:
            if s.startswith("\\begindata"):
                in_data = True
                continue
            if s.startswith("\\begintext"):
                in_data = False
                continue
            if not in_data:
                continue
            m = head.match(s)
            if not m:
                continue
            key, op, buf = m.group(1).upper(), m.group(2), m.group(3)
        else:
            buf += " " + s
        if buf.lstrip().startswith("(") and ")" not in buf:
            continue                                   # value list continues on the next line
        body_txt = buf.split("(", 1)[1].split(")", 1)[0] if "(" in buf else buf
        try:
            nums = [float(x.upper().replace("D", "E")) for x in body_txt.replace(",", " ").split()]
        except ValueError:                             # a string value: not orientation data
            nums = None
        if nums is not None:
            out[key] = out.get(key, []) + nums if op == "+=" else nums
        key, buf = None, ""
    if key is not None:
        raise ValueError(f"{path}: unterminated value list for BODY{body}_{key}")
    return out


def read_pck_orientation(path: Path, body: str = "2000004") -> dict:
    """POLE_RA, POLE_DEC (first values) and PM (W0, rate deg/day) of a text PCK; only
    \\begindata blocks are read."""
    c = read_pck_coefficients(path, body)
    pm = c.get("PM", [])
    return {"ra": c["POLE_RA"][0], "dec": c["POLE_DEC"][0],
            "w0": pm[0] if len(pm) > 0 else np.nan, "wdot": pm[1] if len(pm) > 1 else np.nan}


def pck_is_uniform_rotation(path: Path, body: str = "2000004") -> bool:
    """True if the PCK's orientation is exactly iau_body_to_j2000(ra, dec, w0 + wdot d):
    no pole rates, no quadratic PM term, no nutation/precession terms."""
    c = read_pck_coefficients(path, body)
    if any(k.startswith("NUT_PREC") for k in c):
        return False
    return all(abs(v) == 0.0 for k in ("POLE_RA", "POLE_DEC") for v in c.get(k, [])[1:]) and \
        all(abs(v) == 0.0 for v in c.get("PM", [])[2:])


def read_pck_pole(path: Path, body: str = "2000004") -> tuple[float, float]:
    o = read_pck_orientation(path, body)
    return o["ra"], o["dec"]


def iau_body_to_j2000(ra: float, dec: float, w: float) -> np.ndarray:
    """Body-fixed -> J2000 for the IAU model (pole ra, dec; prime meridian w; deg)."""
    from scipy.spatial.transform import Rotation
    return Rotation.from_euler("ZXZ", [ra + 90.0, 90.0 - dec, w], degrees=True).as_matrix()


def expected_rotation(ours: dict, revised: dict, days_since_j2000: float) -> np.ndarray:
    """Rotation vector (rad, J2000) of E = M_rev M_ours^T at the given epoch: where the
    revised orientation puts a body-fixed point relative to ours, if the DSK's body
    coordinates were defined in the revised frame. Pole tilt plus a spin about the pole
    (the prime-meridian difference); both are near-constant over Survey."""
    from scipy.spatial.transform import Rotation
    m = [iau_body_to_j2000(o["ra"], o["dec"], o["w0"] + o["wdot"] * days_since_j2000)
         for o in (ours, revised)]
    return Rotation.from_matrix(m[1] @ m[0].T).as_rotvec()


def build_catalog(sp: Spice, orientation_csv: Path, raw_dir: Path) -> pd.DataFrame:
    """Every PASS image with its mid-exposure ET, sub-spacecraft longitude and phase angle
    at the body centre (labels only; no pixel data)."""
    import pvl
    import spiceypy
    side = pd.read_csv(orientation_csv)
    side = side[side["status"] == "PASS"].copy()
    rows = []
    for _, r in side.iterrows():
        lbl = pvl.load(str(raw_dir / f"{r.image_id}.LBL"))
        et = sp.engine._extract_observation_et(lbl)
        spoint, _, _ = spiceypy.subpnt("INTERCEPT/ELLIPSOID", "VESTA", et, "IAU_VESTA", "LT+S", "DAWN")
        _, lon, lat = spiceypy.reclat(spoint)
        sun, _ = spiceypy.spkpos("SUN", et, "J2000", "LT+S", "VESTA")
        sc, _ = spiceypy.spkpos("DAWN", et, "J2000", "LT+S", "VESTA")
        rows.append({"image_id": r.image_id, "version_letter": r.version_letter,
                     "with_limb": bool(r.with_limb), "doy": int(r.doy), "et": et,
                     "utc": spiceypy.et2utc(et, "ISOC", 0),
                     "subsc_lon_deg": float(np.rad2deg(lon)) % 360.0,
                     "subsc_lat_deg": float(np.rad2deg(lat)),
                     "phase_deg": float(np.rad2deg(spiceypy.vsep(sun, sc))),
                     "range_center_km": float(np.linalg.norm(sc))})
    return pd.DataFrame(rows)


def load_geometry_grids(path: Path, shape: tuple[int, int]) -> dict:
    import pyarrow.parquet as pq
    cols = ["pixel_x", "pixel_y", "iof", "incidence", "emission", "phase", "latitude",
            "longitude", "range_km", "pixel_solid_angle_sr"]
    t = pq.read_table(path, columns=cols).to_pandas()
    g = {}
    for c in cols[2:]:
        a = np.full(shape, np.nan)
        a[t["pixel_y"].to_numpy(), t["pixel_x"].to_numpy()] = t[c].to_numpy(np.float64)
        g[c] = a
    g["valid"] = np.isfinite(g["incidence"])
    return g


def model_image(grids: dict, model) -> np.ndarray:
    """Hapke I/F at each pixel's own geometry (radians into GeometryBatch); 0 on unlit
    pixels (incidence >= 90), NaN off the body."""
    from photometry.core.types import GeometryBatch
    inc, emi, pha = grids["incidence"], grids["emission"], grids["phase"]
    out = np.full(inc.shape, np.nan)
    with np.errstate(invalid="ignore"):
        ok = grids["valid"] & (inc < 89.9) & (emi < 89.9)
        out[grids["valid"]] = 0.0
    geom = GeometryBatch(incidence=np.deg2rad(inc[ok]), emission=np.deg2rad(emi[ok]),
                         phase=np.deg2rad(pha[ok]))
    out[ok] = np.asarray(model.reflectance(geom), dtype=np.float64)
    return out


def interior_masks(grids: dict, model_img: np.ndarray, meas_iof: np.ndarray):
    ny, nx = model_img.shape
    border = np.zeros((ny, nx), bool)
    border[BORDER_PX:ny - BORDER_PX, BORDER_PX:nx - BORDER_PX] = True
    with np.errstate(invalid="ignore"):
        mm = (grids["valid"] & (grids["incidence"] < INTERIOR_MAX_ANGLE)
              & (grids["emission"] < INTERIOR_MAX_ANGLE) & (model_img > 0))
        me = np.isfinite(meas_iof) & (meas_iof > MIN_IOF)
    mm = ndimage.binary_erosion(mm, iterations=MODEL_ERODE_PX) & border
    me = ndimage.binary_erosion(me, iterations=MEAS_ERODE_PX) & border
    return mm, me


def process_image(row: pd.Series, sp: Spice, geometry_dir: Path, raw_dir: Path, model,
                  plot_dir: Path | None) -> dict:
    import spiceypy
    eng = sp.engine
    t0 = time.time()
    img = eng._planetaryimage.PDS3Image.open(str(raw_dir / f"{row.image_id}.IMG"))
    raw = np.asarray(img.image, dtype=np.float64)
    if raw.ndim != 2:
        raise ValueError(f"{row.image_id}: image is not 2-D: {raw.shape}")
    shape = raw.shape
    g = load_geometry_grids(geometry_dir / f"{row.image_id}_geometry.parquet", shape)

    # measured image = raw array scaled to the parquet's I/F; same image pixel for pixel?
    both = g["valid"] & np.isfinite(g["iof"]) & np.isfinite(raw) & (raw > 0)
    k = float(np.median(g["iof"][both] / raw[both]))
    pairing_corr = float(np.corrcoef(raw[both], g["iof"][both])[0, 1])
    if pairing_corr < 0.999:
        raise RuntimeError(f"{row.image_id}: raw image and parquet I/F disagree (corr {pairing_corr:.4f})")
    meas = raw * k
    meas[~np.isfinite(meas) | (meas < -0.05) | (meas > 2.0)] = np.nan

    mod = model_image(g, model)
    mmask, emask = interior_masks(g, mod, meas)
    q = measure_interior_shift(np.nan_to_num(mod), mmask, np.nan_to_num(meas), emask)

    # SPICE: camera pointing and Vesta centre for the rotation prediction
    et = eng._extract_observation_et(img.label)
    C = np.asarray(spiceypy.pxform("J2000", eng.cam_frame, et))
    c_cam, lt = spiceypy.spkpos("VESTA", et, eng.cam_frame, "LT+S", "DAWN")
    c_cam = np.asarray(c_cam)
    rays = eng._pixel_rays(shape, sp.sample_axis)
    P = rays * g["range_km"][..., None]                       # surface point rel. camera

    # consistency: P - c_cam in IAU_VESTA must give the parquet's lat/lon
    R_cb = np.asarray(spiceypy.pxfrm2(eng.cam_frame, "IAU_VESTA", et, et - lt))
    vv = np.nonzero(g["valid"].ravel())[0][::997]
    qb = (P.reshape(-1, 3)[vv] - c_cam) @ R_cb.T
    lat_c = np.rad2deg(np.arcsin(qb[:, 2] / np.linalg.norm(qb, axis=1)))
    lon_c = np.rad2deg(np.arctan2(qb[:, 1], qb[:, 0]))
    dlon = (lon_c - g["longitude"].ravel()[vv] + 180) % 360 - 180
    latlon_err = float(np.median(np.hypot(lat_c - g["latitude"].ravel()[vv],
                                          dlon * np.cos(np.deg2rad(lat_c)))))
    radius_med = float(np.median(np.linalg.norm(qb, axis=1)))
    radii = tuple(float(x) for x in spiceypy.bodvrd("VESTA", "RADII", 3)[1])
    # Guards (review): the reconstruction must reproduce the parquet's own lat/lon, and C
    # (used by every Jacobian) must be the J2000 -> camera rotation consistent with R_cb.
    if not latlon_err < LATLON_TOL_DEG:
        raise RuntimeError(f"{row.image_id}: reconstructed lat/lon differ from the parquet by "
                           f"{latlon_err:.3f} deg (> {LATLON_TOL_DEG})")
    R_jb = np.asarray(spiceypy.pxform("J2000", "IAU_VESTA", et - lt))
    c_err = float(np.abs(R_jb @ C.T - R_cb).max())
    if not c_err < 1e-9:
        raise RuntimeError(f"{row.image_id}: J2000->camera matrix inconsistent ({c_err:.1e})")

    # interior prediction: band-pass-energy-weighted mean over the overlap at zero shift
    w_mask = mmask & emask
    wv = (q["model_bp"] ** 2)[w_mask]
    J = displacement_jacobian(P[w_mask], c_cam, C, eng.ifov, sp.sign)
    A_int = np.tensordot(wv / wv.sum(), J, axes=(0, 0)) if wv.sum() > 0 else np.full((2, 3), np.nan)
    rng_med = float(np.nanmedian(g["range_km"][w_mask])) if w_mask.any() else float("nan")
    # sky-plane km per px (perpendicular to the line of sight; a surface distance is up to
    # 1/cos(e) larger). Cross-checked against the parquet's own per-pixel solid angle.
    km_per_px = rng_med * 0.5 * (eng.ifov[0] + eng.ifov[1])
    km_alt = float(np.nanmedian(np.sqrt(g["pixel_solid_angle_sr"][w_mask]) * g["range_km"][w_mask]))
    if not abs(km_alt / km_per_px - 1) < 0.02:   # solid angle shrinks ~cos^3 off-axis
        raise RuntimeError(f"{row.image_id}: km/px {km_per_px:.4f} vs solid-angle {km_alt:.4f}")

    # limb
    pts = limb_points(g["valid"], g["incidence"], g["emission"])
    lres = {"n_points": 0, "good": False, "reject_reason": "no lit limb in frame",
            "dx": np.nan, "dy": np.nan, "sig_dx": np.nan, "sig_dy": np.nan,
            "rms": np.nan, "eig_fraction": np.nan}
    A_limb = np.full((2, 3), np.nan)
    if len(pts["row"]) >= L_MIN_POINTS:
        lres = measure_limb_shift(mod, meas, pts)
        if "keep" in lres:
            ui = lres["used_index"][lres["keep"]]
            rr, cc = pts["row"][ui], pts["col"][ui]
            A_limb = silhouette_jacobian(P[rr, cc], c_cam, C, pts["n_col"][ui], pts["n_row"][ui],
                                         eng.ifov, sp.sign, radii=radii, R_cam_to_body=R_cb)

    if plot_dir is not None:
        _plot_image(plot_dir, row.image_id, mod, meas, mmask, emask, q, pts, lres)

    shift = float(np.hypot(q["dx"], q["dy"]))
    return {
        "image_id": row.image_id, "letter": row.version_letter, "utc": row.utc, "doy": row.doy,
        "subsc_lon_deg": row.subsc_lon_deg, "subsc_lat_deg": row.subsc_lat_deg,
        "phase_deg": row.phase_deg, "with_limb_csv": row.with_limb,
        "dx_px": q["dx"], "dy_px": q["dy"], "shift_px": shift,
        "dx_km": q["dx"] * km_per_px, "dy_km": q["dy"] * km_per_px, "shift_km": shift * km_per_px,
        "km_per_px": km_per_px, "peak": q["peak"], "second": q["second"],
        "distinct": q["distinct"], "overlap": q["overlap"], "edge_distance": q["edge_distance"],
        "interior_good": q["good"], "interior_reject": q["reject_reason"],
        "limb_dx_px": lres["dx"], "limb_dy_px": lres["dy"], "limb_radial_px": lres.get("radial", np.nan),
        "limb_sig_dx": lres["sig_dx"],
        "limb_sig_dy": lres["sig_dy"], "limb_n": lres["n_points"], "limb_rms_px": lres["rms"],
        "limb_eig": lres["eig_fraction"], "limb_good": lres["good"],
        "limb_reject": lres["reject_reason"],
        "pairing_corr": pairing_corr, "iof_per_dn": k, "latlon_check_deg": latlon_err,
        "radius_median_km": radius_med,
        "A_int": A_int.tolist(), "A_limb": A_limb.tolist(), "seconds": time.time() - t0,
    }


def _plot_image(plot_dir, image_id, mod, meas, mmask, emask, q, pts, lres):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(15, 5))
    ax[0].imshow(np.where(mmask, mod, np.nan), cmap="gray")
    ax[0].set_title("model (interior mask)")
    ax[1].imshow(meas, cmap="gray", vmin=0, vmax=np.nanpercentile(meas, 99.5))
    if len(pts["row"]):
        ax[1].plot(pts["col"], pts["row"], ",", color="tab:orange")
    ax[1].set_title("measured + model lit limb")
    S = SEARCH_PX
    im = ax[2].imshow(q["ncc"], extent=[-S - .5, S + .5, S + .5, -S - .5], cmap="viridis")
    ax[2].plot(q["dx"], q["dy"], "+", color="w", ms=12)
    if np.isfinite(lres.get("dx", np.nan)):
        ax[2].plot(lres["dx"], lres["dy"], "x", color="tab:orange", ms=10)
    ax[2].set_xlabel("dx (px, +col)")
    ax[2].set_ylabel("dy (px, +row)")
    ax[2].set_title(f"NCC peak {q['peak']:.2f}, interior +, limb x")
    fig.colorbar(im, ax=ax[2], shrink=0.8)
    fig.suptitle(image_id)
    fig.tight_layout()
    fig.savefig(plot_dir / f"{image_id}.png", dpi=80)
    plt.close(fig)


def _git_commit() -> str:
    try:
        c = subprocess.run(["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], capture_output=True,
                           text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "-C", str(REPO_ROOT), "status", "--porcelain", "--",
                                "scripts/diagnostics/check_registration.py",
                                "scripts/diagnostics/pole_retrace.py",
                                "scripts/diagnostics/kernel_probe.py", "scripts/extract", "src"],
                               capture_output=True, text=True).stdout.strip()
        return c + ("+dirty" if dirty else "")
    except Exception:
        return "unknown"


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--geometry-dir", type=Path, default=DEFAULT_GEOMETRY_DIR)
    p.add_argument("--orientation-csv", type=Path, default=DEFAULT_ORIENTATION_CSV)
    p.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    p.add_argument("--revised-pck", type=Path, default=DEFAULT_REVISED_PCK)
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    p.add_argument("--region", default=DEFAULT_REGION)
    p.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    p.add_argument("--seed", type=int, default=20261223)
    p.add_argument("--images", nargs="*", help="explicit image ids (skip the selection)")
    p.add_argument("--no-plots", action="store_true")
    p.add_argument("--refit", action="store_true",
                   help="redo only the fits from <output-dir>/results.csv of an earlier run")
    p.add_argument("--reuse-catalog", action="store_true",
                   help="read <output-dir>/catalog.csv of an earlier run instead of re-reading ~1,100 "
                        "labels and SPICE sub-spacecraft points (692 s on Lustre); it depends only "
                        "on the labels, kernels and orientation CSV")
    p.add_argument("--catalog", type=Path, default=None,
                   help="read this catalog.csv (implies reuse); for runs whose output dir differs")
    p.add_argument("--snap-et-to-fc2-ck", action="store_true",
                   help="evaluate each image at the nearest FC2 CK epoch (as pole_retrace.py trace "
                        "--snap-et-to-fc2-ck); the geometry must have been traced the same way")
    p.add_argument("--metakernel", type=Path, default=None,
                   help="load this metakernel instead of spice_kernels/dawn_dynamic.tm (the geometry "
                        "under --geometry-dir must have been traced with it; lat/lon guard)")
    p.add_argument("--extra-kernel", type=Path, action="append", default=[],
                   help="text kernel loaded after the metakernel (later loads win), e.g. a test PCK; "
                        "the geometry under --geometry-dir must have been traced with the same one, "
                        "or the lat/lon guard stops the run")
    return p.parse_args(argv)


def summarise_fits(df: pd.DataFrame, pole_ours, pole_rev, expected_omega=None) -> dict:
    gi = df[df.interior_good]
    fits = {}
    if len(gi):
        A = np.array([np.array(a) for a in gi.A_int])
        y = gi[["dx_px", "dy_px"]].to_numpy()
        fits["interior"] = fit_rotation(y, A)
    gd = gi[gi.limb_good]
    if len(gd) >= MIN_GOOD_DIFFERENTIAL:
        A = np.array([np.array(a) - np.array(b) for a, b in zip(gd.A_int, gd.A_limb)])
        y = gd[["dx_px", "dy_px"]].to_numpy() - gd[["limb_dx_px", "limb_dy_px"]].to_numpy()
        # A camera-frame pointing bias moves interior and limb alike and cancels here, so no
        # offset term: with it the spin trades against an x offset for these views and leaks
        # ~0.05 deg into the tilt (synthetic test). The offset variant is kept for comparison.
        fits["differential"] = fit_rotation(y, A, offset=False)
        fits["differential_with_offset"] = fit_rotation(y, A)
    else:
        fits["differential"] = {"status": f"only {len(gd)} images with good interior and limb "
                                          f"(< {MIN_GOOD_DIFFERENTIAL})", "n_images": len(gd)}
    for f in fits.values():
        if f.get("status") == "ok":
            f["pole"] = pole_comparison(f, pole_ours, pole_rev)
    # Expected effect of the revised pole, for scale: shifts the pole change would cause
    pole_change = _pole_change_omega(pole_ours, pole_rev)
    for name, f in fits.items():
        if f.get("status") != "ok":
            continue
        sub = gi if name == "interior" else gd
        if name == "differential_with_offset":
            continue
        A = (np.array([np.array(a) for a in sub.A_int]) if name == "interior" else
             np.array([np.array(a) - np.array(b) for a, b in zip(sub.A_int, sub.A_limb)]))
        pred = A @ pole_change
        f["pole_change_tilt_only_rms_px"] = float(np.sqrt(np.mean(np.sum(pred ** 2, 1))))
        if expected_omega is not None:
            pe = A @ expected_omega
            f["expected_full_rotation_rms_px"] = float(np.sqrt(np.mean(np.sum(pe ** 2, 1))))
            f["expected_omega_deg"] = np.rad2deg(expected_omega).tolist()
            f["expected_spin_deg"] = float(np.rad2deg(expected_omega @ radec_unit(*pole_ours)))
    return fits


def _pole_change_omega(pole_ours, pole_rev) -> np.ndarray:
    """Smallest rotation (rad, J2000) taking our pole to the revised one (no spin part)."""
    p, r = radec_unit(*pole_ours), radec_unit(*pole_rev)
    ax = np.cross(p, r)
    return ax / np.linalg.norm(ax) * np.arccos(np.clip(p @ r, -1, 1))


def _parse_matrix(s) -> np.ndarray:
    """A 2x3 matrix stored in results.csv (JSON, or a Python list repr with nan)."""
    if isinstance(s, (list, np.ndarray)):
        return np.asarray(s, float)
    return np.asarray(json.loads(str(s).replace("nan", "NaN")), float)


def _write_results(df: pd.DataFrame, path: Path) -> None:
    csv = df.copy()
    csv["A_int"] = [json.dumps(np.asarray(a).tolist()) for a in df.A_int]
    csv["A_limb"] = [json.dumps(np.asarray(a).tolist()) for a in df.A_limb]
    csv.to_csv(path, index=False)


def load_results(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["A_int"] = [_parse_matrix(s) for s in df.A_int]
    df["A_limb"] = [_parse_matrix(s) for s in df.A_limb]
    for c in ("interior_good", "limb_good"):
        df[c] = df[c].astype(str).str.lower().eq("true")
    return df


def main(argv=None) -> int:
    from binning_cubes import guard_against_login_node
    guard_against_login_node()
    args = parse_args(argv)
    out = args.output_dir.resolve()
    plots = out / "plots"
    out.mkdir(parents=True, exist_ok=True)
    if not args.no_plots:
        plots.mkdir(exist_ok=True)

    import build_ratio_map as brm
    cfg = brm.load_config(args.config)
    region = next(r for r in cfg["regions"] if r.name == args.region)
    model = brm.make_model(cfg, region)
    pole_rev = read_pck_pole(args.revised_pck)

    if args.refit:
        if args.metakernel is not None:
            raise ValueError("--refit reads the pole from a PCK file; with --metakernel run the full check")
        # fits only, from a previous run's per-image results (no SPICE, no image reads)
        df = load_results(out / "results.csv")
        # the orientation the geometry was traced with: the last extra kernel, else pck00010
        pole_ours = read_pck_pole(args.extra_kernel[-1] if args.extra_kernel
                                  else DATA_ROOT / "spice_kernels/pck00010.tpc")
        print(f"refit from {out / 'results.csv'} ({len(df)} images); pole {pole_ours}, "
              f"revised {pole_rev}", flush=True)
    else:
        import spiceypy
        sp = make_spice(DATA_ROOT, args.metakernel)
        if args.metakernel is not None:
            print(f"metakernel: {args.metakernel}", flush=True)
        for k in args.extra_kernel:
            if not k.is_file():
                raise FileNotFoundError(k)
            spiceypy.furnsh(str(k))
            print(f"extra kernel loaded: {k}", flush=True)
        snap_log = None
        if args.snap_et_to_fc2_ck:
            import kernel_probe as kp
            snap_log = kp.snap_engine_et_to_fc2_ck(sp.engine)
            print("ET of every image snapped to the nearest FC2 CK epoch", flush=True)
        pole_ours = (float(spiceypy.bodvrd("VESTA", "POLE_RA", 3)[1][0]),
                     float(spiceypy.bodvrd("VESTA", "POLE_DEC", 3)[1][0]))
        print(f"pole (loaded PCK) {pole_ours}, revised {pole_rev} ({args.revised_pck})", flush=True)

        t0 = time.time()
        cat_path = args.catalog if args.catalog is not None else out / "catalog.csv"
        if args.catalog is not None or (args.reuse_catalog and cat_path.exists()):
            catalog = pd.read_csv(cat_path)        # a missing --catalog file raises here
            print(f"catalog reused from {cat_path}", flush=True)
        else:
            catalog = build_catalog(sp, args.orientation_csv, args.raw_dir)
            catalog.to_csv(out / "catalog.csv", index=False)
        print(f"catalog: {len(catalog)} PASS images in {time.time() - t0:.0f} s", flush=True)
        if args.images:
            sel = catalog[catalog.image_id.isin(args.images)].reset_index(drop=True)
            missing = sorted(set(args.images) - set(sel.image_id))
            if missing:
                raise ValueError(f"--images not in the catalog (not PASS?): {missing}")
        else:
            sel = select_images(catalog, seed=args.seed)
        sel.to_csv(out / "selection.csv", index=False)
        print(f"selected {len(sel)} images (seed {args.seed})", flush=True)

        rows = []
        for _, r in sel.iterrows():
            res = process_image(r, sp, args.geometry_dir, args.raw_dir, model,
                                None if args.no_plots else plots)
            rows.append(res)
            _write_results(pd.DataFrame(rows), out / "results.csv")   # after every image
            print(f"{res['image_id']} {res['letter']} dx={res['dx_px']:+7.2f} dy={res['dy_px']:+7.2f} "
                  f"peak={res['peak']:.2f} dist={res['distinct']:.2f} good={res['interior_good']} "
                  f"limb=({res['limb_dx_px']:+.2f},{res['limb_dy_px']:+.2f}) n={res['limb_n']} "
                  f"good={res['limb_good']} {res['limb_reject']} latlon={res['latlon_check_deg']:.3f} "
                  f"[{res['seconds']:.0f}s]", flush=True)
        df = pd.DataFrame(rows)
        _write_results(df, out / "results.csv")

    days = float((pd.to_datetime(df.utc).median() - pd.Timestamp("2000-01-01T12:00:00"))
                 / pd.Timedelta(days=1))
    # pck00010 -> revised PCK, for scale; meaningless when the geometry used a test PCK
    exp_omega = None if (args.extra_kernel or args.metakernel) else expected_rotation(
        read_pck_orientation(DATA_ROOT / "spice_kernels/pck00010.tpc"),
        read_pck_orientation(args.revised_pck), days)
    fits = summarise_fits(df, pole_ours, pole_rev, exp_omega)
    good_shift = df.loc[df.interior_good, "shift_px"].to_numpy()
    decision = decide(good_shift, fits)
    summary = {
        "git_commit": _git_commit(), "refit_only": bool(args.refit),
        "extra_kernels": [str(k) for k in args.extra_kernel],
        "metakernel": str(args.metakernel) if args.metakernel else None,
        "et_snapped_to_fc2_ck": bool(args.snap_et_to_fc2_ck),
        "et_snap_max_abs_s": (max(abs(v - k) for k, v in snap_log.items()) if snap_log else None)
        if not args.refit else None,
        "pole_ours": list(pole_ours),
        "geometry_dir": str(args.geometry_dir),
        "orientation_csv": str(args.orientation_csv), "config": str(args.config),
        "region": region.name, "model_parameters": model.parameters, "seed": args.seed,
        "n_images": len(df), "n_interior_good": int(df.interior_good.sum()),
        "n_limb_good": int(df.limb_good.sum()),
        "n_both_good": int((df.interior_good & df.limb_good).sum()),
        "median_interior_shift_px": float(np.median(good_shift)) if len(good_shift) else None,
        "median_interior_shift_km": float(df.loc[df.interior_good, "shift_km"].median())
        if len(good_shift) else None,
        "fits": fits, "decision": decision,
        "settings": {k: v for k, v in globals().items() if k.isupper() and isinstance(v, (int, float))},
    }
    (out / "fit.json").write_text(json.dumps(summary, indent=2, default=float))
    print(json.dumps({"decision": decision, "fits": {k: {kk: f.get(kk) for kk in (
        "status", "n_images", "omega_deg", "sigma_deg", "angle_deg", "p_value_F", "offset_px",
        "rms_rotation_px", "explained_by_rotation")} for k, f in fits.items()}}, indent=1, default=float))
    return 0


if __name__ == "__main__":
    sys.exit(main())
