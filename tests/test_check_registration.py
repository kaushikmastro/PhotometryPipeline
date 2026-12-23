"""Controls for scripts/diagnostics/check_registration.py (synthetic data only).

The forward models here are independent of the code under test: shifts are injected with
scipy.ndimage.shift, rotated bodies are rendered by exact ray/sphere intersection with an
exact rotation matrix (scipy Rotation), and image shifts for the rotation fit come from the
exact (non-linear) pinhole projection, whereas the script uses linearised Jacobians.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import ndimage
from scipy.spatial.transform import Rotation

REPO = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    "check_registration", REPO / "scripts/diagnostics/check_registration.py")
cr = importlib.util.module_from_spec(_spec)
sys.modules["check_registration"] = cr
_spec.loader.exec_module(cr)

POLE_OURS = (305.8, 41.4)        # pck00010
POLE_REV = (309.0319, 42.2228)   # dawn_vesta_SPG20160901.tpc


# ----------------------------------------------------------------------------------------
# 1. Known shifts
# ----------------------------------------------------------------------------------------

def _texture(n=400, seed=0, sigma=3.0):
    rng = np.random.default_rng(seed)
    t = ndimage.gaussian_filter(rng.standard_normal((n, n)), sigma)
    return 1.0 + t / t.std() * 0.2


def _disk(n, r, cy, cx):
    yy, xx = np.indices((n, n))
    return np.hypot(yy - cy, xx - cx) <= r


@pytest.mark.parametrize("dx,dy", [(0.0, 0.0), (3.3, -1.7), (45.4, -12.6), (-30.2, 44.8)])
def test_injected_shift_recovered(dx, dy):
    n = 400
    tex = _texture(n)
    meas = ndimage.shift(tex, (dy, dx), order=3, mode="nearest")  # content moves by +(dy, dx)
    mmask = _disk(n, 120, 200, 200)
    emask = _disk(n, 120, 200 + dy, 200 + dx)
    q = cr.measure_interior_shift(tex, mmask, meas, emask)
    assert q["good"], q["reject_reason"]
    # parabolic sub-pixel bias on a DoG-filtered sigma=3 texture: measured <= 0.1 px
    assert q["dx"] == pytest.approx(dx, abs=0.15)
    assert q["dy"] == pytest.approx(dy, abs=0.15)


def test_no_shift_is_zero_with_noise():
    n = 400
    tex = _texture(n, seed=1)
    rng = np.random.default_rng(5)
    meas = tex + 0.02 * rng.standard_normal(tex.shape)
    m = _disk(n, 150, 200, 200)
    q = cr.measure_interior_shift(tex, m, meas, m)
    assert q["good"]
    assert abs(q["dx"]) < 0.05 and abs(q["dy"]) < 0.05


def test_x_and_y_not_swapped_and_sign():
    n = 400
    tex = _texture(n, seed=2)
    meas = np.roll(tex, shift=(0, 7), axis=(0, 1))   # content moves +7 columns
    m = _disk(n, 150, 200, 200)
    q = cr.measure_interior_shift(tex, m, meas, m)
    assert q["dx"] == pytest.approx(7, abs=0.05)
    assert q["dy"] == pytest.approx(0, abs=0.05)


def test_unrelated_images_are_rejected():
    n = 400
    q = cr.measure_interior_shift(_texture(n, seed=3), _disk(n, 150, 200, 200),
                                  _texture(n, seed=4), _disk(n, 150, 200, 200))
    assert not q["good"]


def test_masked_ncc_ignores_masked_out_content():
    """A bright blob outside the measured mask must not pull the peak."""
    n = 400
    tex = _texture(n, seed=6)
    meas = ndimage.shift(tex, (5, -4), order=3, mode="nearest")
    meas[20:60, 20:60] = 50.0
    m = _disk(n, 120, 200, 200)
    q = cr.measure_interior_shift(tex, m, meas, ndimage.shift(m.astype(float), (5, -4)) > 0.5)
    assert q["dx"] == pytest.approx(-4, abs=0.15) and q["dy"] == pytest.approx(5, abs=0.15)


# ----------------------------------------------------------------------------------------
# 2. Limb
# ----------------------------------------------------------------------------------------

def _limb_scene(n=500, r=140, cy=250.0, cx=250.0):
    yy, xx = np.indices((n, n))
    rho = np.hypot(yy - cy, xx - cx) / r
    body = rho <= 1
    emi = np.where(body, np.rad2deg(np.arcsin(np.clip(rho, 0, 1))), np.nan)
    inc = np.where(body, 30.0, np.nan)
    img = np.where(body, 0.2 * (1 + 0.1 * np.cos(xx / 9.0)), 0.0)
    return img, body, inc, emi


def test_limb_shift_recovered():
    img, body, inc, emi = _limb_scene()
    meas = ndimage.shift(img, (-4.0, 2.5), order=1)
    pts = cr.limb_points(body, inc, emi)
    res = cr.measure_limb_shift(img, meas, pts)
    assert res["good"], res["reject_reason"]
    assert res["dx"] == pytest.approx(2.5, abs=0.2)
    assert res["dy"] == pytest.approx(-4.0, abs=0.2)


def test_limb_zero_and_large_shift():
    img, body, inc, emi = _limb_scene()
    pts = cr.limb_points(body, inc, emi)
    r0 = cr.measure_limb_shift(img, img, pts)
    assert abs(r0["dx"]) < 0.05 and abs(r0["dy"]) < 0.05
    meas = ndimage.shift(img, (30.0, -45.0), order=1)
    r1 = cr.measure_limb_shift(img, meas, pts)
    assert r1["good"]
    assert r1["dx"] == pytest.approx(-45, abs=0.3) and r1["dy"] == pytest.approx(30, abs=0.3)


def test_straight_limb_is_rejected():
    n = 400
    yy, xx = np.indices((n, n))
    body = xx < 250
    inc = np.where(body, 30.0, np.nan)
    emi = np.where(body, 80.0, np.nan)
    img = np.where(body, 0.2, 0.0)
    res = cr.measure_limb_shift(img, ndimage.shift(img, (0, 3), order=1),
                                cr.limb_points(body, inc, emi))
    assert not res["good"] and "straight" in res["reject_reason"]


def test_unlit_limb_points_excluded():
    img, body, inc, emi = _limb_scene()
    inc = inc.copy()
    inc[:, :250] = 95.0        # left half dark
    pts = cr.limb_points(body, inc, emi)
    assert len(pts["col"]) > 0 and np.all(pts["col"] >= 250)


# ----------------------------------------------------------------------------------------
# 3. Rendered rotated sphere: sign and size of the rotation prediction, limb vs interior
# ----------------------------------------------------------------------------------------

D_KM, R_KM, N_PX, IFOV = 2700.0, 260.0, 600, 6.0e-4   # disk radius 160 px


def _rays(n, ifov, sign):
    c = (n - 1) / 2
    cols, rows = np.meshgrid(np.arange(n, dtype=float), np.arange(n, dtype=float))
    x = sign * (cols - c) * ifov
    y = (c - rows) * ifov
    r = np.stack([x, y, np.ones_like(x)], -1)
    return r / np.linalg.norm(r, axis=-1, keepdims=True)


def _render(C, E, sign=1.0, cam_rot=None, seed=0):
    """Texture fixed in body coordinates. Body orientation: identity (ours) or E (truth),
    i.e. inertial = E @ body. Camera at the origin, Vesta centre at (0, 0, D) in the
    (unperturbed) camera frame; ``cam_rot`` perturbs the pointing."""
    rays = _rays(N_PX, IFOV, sign)
    c_cam = np.array([0.0, 0.0, D_KM])
    if cam_rot is not None:          # true camera frame rotated: same rays, other directions
        rays = rays @ cam_rot.as_matrix().T
    b = rays @ c_cam
    disc = b ** 2 - (c_cam @ c_cam - R_KM ** 2)
    hit = disc >= 0
    t = np.where(hit, b - np.sqrt(np.where(hit, disc, 0)), np.nan)
    P = rays * t[..., None]
    q_cam = P - c_cam
    q_j = q_cam @ C                      # C: J2000 -> cam, so q_j = C^T q_cam
    p_body = q_j @ E                     # body = E^T inertial
    rng = np.random.default_rng(seed)
    ks = rng.standard_normal((12, 3))
    ks = ks / np.linalg.norm(ks, axis=1, keepdims=True) * (2 * np.pi / 18.0)
    ph = rng.uniform(0, 2 * np.pi, 12)
    tex = 1.0 + 0.05 * np.sum(np.sin(p_body @ ks.T + ph), axis=-1)
    img = np.where(hit, tex, 0.0)
    nrm = q_cam / R_KM
    emi = np.where(hit, np.rad2deg(np.arccos(np.clip(-np.sum(nrm * rays, -1), -1, 1))), np.nan)
    if cam_rot is not None:
        P = None                         # geometry only used from the unperturbed render
    return img, hit, emi, P, c_cam


def _scene(omega_deg_vec, cam_rot=None, sign=1.0):
    C = Rotation.from_euler("zyx", [30, -20, 50], degrees=True).as_matrix()
    E = Rotation.from_rotvec(np.deg2rad(omega_deg_vec)).as_matrix()
    model, hit, emi, P, c_cam = _render(C, np.eye(3), sign)
    meas, _, _, _, _ = _render(C, E, sign, cam_rot)
    inc = np.where(hit, 30.0, np.nan)     # lighting does not enter the texture; all lit
    return C, model, hit, inc, emi, P, c_cam, meas


def _interior(model, hit, inc, emi, meas):
    with np.errstate(invalid="ignore"):
        mm = ndimage.binary_erosion(hit & (emi < 70), iterations=4)
        me = ndimage.binary_erosion(meas > 0, iterations=4)
    return cr.measure_interior_shift(model, mm, meas, me), mm & me


@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_rendered_rotation_matches_prediction_and_limb_stays(sign):
    omega = np.array([1.2, -1.5, 0.4])                # deg, J2000
    C, model, hit, inc, emi, P, c_cam, meas = _scene(omega, sign=sign)
    q, w = _interior(model, hit, inc, emi, meas)
    J = cr.displacement_jacobian(P[w], c_cam, C, (IFOV, IFOV), sign)
    wt = q["model_bp"][w] ** 2
    pred = np.tensordot(wt / wt.sum(), J, axes=(0, 0)) @ np.deg2rad(omega)
    assert np.hypot(*pred) > 3.0                     # a real test: several pixels
    assert q["dx"] == pytest.approx(pred[0], abs=0.1 * abs(pred[0]) + 0.3)
    assert q["dy"] == pytest.approx(pred[1], abs=0.1 * abs(pred[1]) + 0.3)
    # the sphere's limb does not move under a rotation about its centre
    pts = cr.limb_points(hit, inc, emi)
    lres = cr.measure_limb_shift(model, meas, pts)
    assert lres["good"], lres["reject_reason"]
    assert abs(lres["dx"]) < 0.3 and abs(lres["dy"]) < 0.3
    ui = lres["used_index"][lres["keep"]]
    L = cr.silhouette_jacobian(P[pts["row"][ui], pts["col"][ui]], c_cam, C, pts["n_col"][ui],
                               pts["n_row"][ui], (IFOV, IFOV), sign)
    assert np.all(np.abs(L @ np.deg2rad(omega)) < 0.05)


def test_rendered_pointing_error_moves_limb_and_interior_equally():
    cam = Rotation.from_rotvec([3e-3, -2.5e-3, 0.0])   # ~6 px pointing error
    C, model, hit, inc, emi, P, c_cam, meas = _scene(np.zeros(3), cam_rot=cam)
    q, _ = _interior(model, hit, inc, emi, meas)
    lres = cr.measure_limb_shift(model, meas, cr.limb_points(hit, inc, emi))
    assert np.hypot(q["dx"], q["dy"]) > 3
    assert q["dx"] == pytest.approx(lres["dx"], abs=0.3)
    assert q["dy"] == pytest.approx(lres["dy"], abs=0.3)


def test_projection_jacobian_matches_engine_rays():
    """projection_jacobian's pixel convention is the geometry engine's ray grid."""
    from photometry_etl.etl.geometry_engine import compute_pixel_rays
    for axis, sign in (("col0_minus_x", 1.0), ("col0_plus_x", -1.0)):
        rays = compute_pixel_rays((64, 64), (31.5, 31.5), (1e-3, 1e-3), axis)
        r, c = 10, 50
        P = rays[r, c] * 1000.0
        J = cr.projection_jacobian(P[None], (1e-3, 1e-3), sign)[0]
        P2 = rays[r + 1, c + 1] * 1000.0 * (P[2] / (rays[r + 1, c + 1][2] * 1000.0))
        # moving P to the next pixel diagonally changes (col, row) by (+1, +1)
        assert J @ (P2 - P) == pytest.approx([1.0, 1.0], abs=2e-3)


# ----------------------------------------------------------------------------------------
# 4. Rotation fit: pole error recovered, random pointing not reported
# ----------------------------------------------------------------------------------------

def _iau_matrix(ra, dec, w=0.0):
    """Body -> J2000 for IAU pole (ra, dec) and prime meridian w (deg)."""
    return Rotation.from_euler("ZXZ", [ra + 90.0, 90.0 - dec, w], degrees=True).as_matrix()


def _synthetic_images(n_img, E, seed, pointing_px=0.0, lam_spread=60.0):
    """Survey-like views: camera on a polar orbit about the pole of our frame, viewing the
    centre. Returns per-image exact interior shifts, exact silhouette-free limb shifts
    (pointing only), and the linear matrices from the code under test."""
    rng = np.random.default_rng(seed)
    pole = cr.radec_unit(*POLE_OURS)
    sun = np.array([1.0, 0.3, -0.2]); sun /= np.linalg.norm(sun)
    ifov = (9.3e-5, 9.3e-5)
    ys, Ai, ylimb, Al = [], [], [], []
    u = np.cross(pole, sun); u /= np.linalg.norm(u)
    for k in range(n_img):
        lat = np.deg2rad(rng.uniform(-lam_spread, lam_spread))
        az = np.deg2rad(rng.uniform(-40, 40))
        v = np.cos(lat) * (np.cos(az) * sun + np.sin(az) * u) + np.sin(lat) * pole
        v /= np.linalg.norm(v)
        cam_pos = 2700.0 * v                            # rel. Vesta centre, J2000
        zc = -v
        xc = np.cross(pole, zc); xc /= np.linalg.norm(xc)
        yc = np.cross(zc, xc)
        C = np.stack([xc, yc, zc])                      # J2000 -> cam
        c_cam = C @ (-cam_pos)
        # visible surface points of a sphere, rel. centre (J2000)
        pts = rng.standard_normal((4000, 3)); pts /= np.linalg.norm(pts, axis=1, keepdims=True)
        pts = pts[pts @ v > 0.3] * 260.0
        P = (pts - cam_pos) @ C.T                       # rel. camera, cam frame

        def project(Pc):
            return np.stack([Pc[:, 0] / Pc[:, 2] / ifov[0], -Pc[:, 1] / Pc[:, 2] / ifov[1]], -1)

        P_true = (pts @ E.T - cam_pos) @ C.T
        shift = (project(P_true) - project(P)).mean(axis=0)
        point = rng.normal(0, pointing_px, 2)
        ys.append(shift + point)
        ylimb.append(point)                              # sphere: limb moves by pointing only
        J = cr.displacement_jacobian(P, c_cam, C, ifov, 1.0)
        Ai.append(J.mean(axis=0))
        Al.append(np.zeros((2, 3)))
    return np.array(ys), np.array(Ai), np.array(ylimb), np.array(Al)


def test_pole_error_recovered_by_rotation_fit():
    E = _iau_matrix(*POLE_REV) @ _iau_matrix(*POLE_OURS).T      # same W: constant in J2000
    y, A, _, _ = _synthetic_images(24, E, seed=0, pointing_px=1.0)
    assert np.sqrt(np.mean(np.sum(y ** 2, 1))) > 20             # the effect is tens of px
    fit = cr.fit_rotation(y, A, n_boot=200)
    assert cr.rotation_significant(fit)
    pc = cr.pole_comparison(fit, POLE_OURS, POLE_REV)
    exp = np.array(pc["expected_pole_shift_east_north_deg"])
    got = np.array(pc["fit_pole_shift_east_north_deg"])
    assert pc["pole_separation_deg"] == pytest.approx(2.55, abs=0.03)
    assert np.allclose(got, exp, atol=0.1), (got, exp)
    assert np.allclose(fit["omega_rad"], Rotation.from_matrix(E).as_rotvec(), atol=np.deg2rad(0.1))


def test_random_pointing_not_reported_as_pole_error():
    y, A, _, _ = _synthetic_images(24, np.eye(3), seed=1, pointing_px=3.0)
    fit = cr.fit_rotation(y, A, n_boot=100)
    assert not cr.rotation_significant(fit)
    # false-positive rate over many realisations stays at the nominal 1 %
    hits = 0
    for s in range(200):
        y, A, _, _ = _synthetic_images(24, np.eye(3), seed=100 + s, pointing_px=3.0)
        hits += cr.rotation_significant(cr.fit_rotation(y, A, n_boot=0))
    assert hits <= 8


def test_differential_fit_cancels_large_pointing_errors():
    E = _iau_matrix(*POLE_REV) @ _iau_matrix(*POLE_OURS).T
    y, A, yl, Al = _synthetic_images(12, E, seed=2, pointing_px=20.0)
    fit = cr.fit_rotation(y - yl, A - Al, n_boot=100)
    assert np.allclose(fit["omega_rad"], Rotation.from_matrix(E).as_rotvec(), atol=np.deg2rad(0.05))


# ----------------------------------------------------------------------------------------
# 5. Decision rules, selection, PCK parsing
# ----------------------------------------------------------------------------------------

def _fit(sig):
    return {"status": "ok", "p_value_F": 1e-6 if sig else 0.5, "rms_rotation_px": 5.0}


def test_decide_rules():
    assert cr.decide(np.full(5, 0.5), {"i": _fit(False)})["verdict"] == "inconclusive"
    assert cr.decide(np.full(12, 0.5), {"i": _fit(False)})["verdict"] == "pole fine"
    assert cr.decide(np.full(12, 2.0), {"i": _fit(False)})["verdict"].startswith("fine for 1-deg")
    assert cr.decide(np.full(12, 4.0), {"i": _fit(False)})["verdict"] == "STOP"
    assert cr.decide(np.full(12, 0.5), {"i": _fit(False), "d": _fit(True)})["verdict"] == "STOP"
    tiny = {"status": "ok", "p_value_F": 1e-9, "rms_rotation_px": 0.2}
    assert not cr.rotation_significant(tiny)


def test_select_images_quota_and_determinism():
    rng = np.random.default_rng(0)
    n = 400
    cat = pd.DataFrame({
        "image_id": [f"img{i}" for i in range(n)],
        "version_letter": rng.choice(list("BCDF"), n, p=[.6, .2, .1, .1]),
        "with_limb": rng.random(n) < 0.5, "et": rng.uniform(0, 3e6, n),
        "phase_deg": rng.uniform(20, 50, n), "subsc_lon_deg": rng.uniform(0, 360, n)})
    a = cr.select_images(cat, seed=7)
    b = cr.select_images(cat, seed=7)
    assert a.image_id.tolist() == b.image_id.tolist()
    assert len(a) == sum(cr.N_SELECT.values()) and a.image_id.is_unique
    for (letter, limb), k in cr.N_SELECT.items():
        assert ((a.version_letter == letter) & (a.with_limb == limb)).sum() == k
    lon = np.sort(a[a.version_letter == "B"].subsc_lon_deg.to_numpy())
    gaps = np.diff(np.r_[lon, lon[0] + 360])
    assert gaps.max() < 120                       # spread round the body


def test_read_pck_pole(tmp_path):
    p = tmp_path / "x.tpc"
    p.write_text("\\begintext\nBODY2000004_POLE_RA = ( 1. 0. 0.)\n\\begindata\n"
                 "        BODY2000004_POLE_RA    = ( 309.0319    0.0          0.0 )\n"
                 "        BODY2000004_POLE_DEC   = (  42.2228    0.0          0.0 )\n\\begintext\n")
    assert cr.read_pck_pole(p) == (309.0319, 42.2228)


def test_silhouette_jacobian_matches_exact_ellipsoid_support():
    """Triaxial ellipsoid, distant camera: the predicted limb shift equals the least-squares
    shift of the exact support-function change under a finite rotation. The limb points
    given to the code sit 20 km too deep along the line of sight (as a pixel centre inside
    the limb does), which the contact-depth correction must remove."""
    radii = (289.0, 280.0, 229.0)
    A2 = np.array(radii) ** 2
    D, ifov = 1.0e6, 1.0e-6                         # ~orthographic, 1 km per px
    C = Rotation.from_euler("zyx", [10, 35, -60], degrees=True).as_matrix()   # J2000 -> cam
    B = Rotation.from_euler("zyx", [-40, 20, 75], degrees=True).as_matrix()   # J2000 -> body
    R_cb = B @ C.T
    c_cam = np.array([0.0, 0.0, D])
    phi = np.deg2rad(np.arange(0, 200, 2.0))
    n3 = np.stack([np.cos(phi), np.sin(phi), np.zeros_like(phi)], -1)
    n_col, n_row = n3[:, 0], -n3[:, 1]              # sign = +1: x -> +col, y -> -row
    omega = np.deg2rad([0.8, -1.4, 1.1])

    def support(Bm):
        nb = (n3 @ C) @ Bm.T                        # cam -> J2000 -> body
        return np.sqrt(np.sum(nb ** 2 * A2, axis=1))

    Bw = B @ Rotation.from_rotvec(omega).as_matrix().T
    off = (support(Bw) - support(B)) / (D * ifov)  # px, along the image normal
    Nv = np.stack([n_col, n_row], -1)
    exact = np.linalg.lstsq(Nv, off, rcond=None)[0]
    nb = n3 @ R_cb.T
    pstar = (nb * A2 / np.sqrt(np.sum(nb ** 2 * A2, axis=1, keepdims=True))) @ R_cb
    P = c_cam + pstar + np.array([0.0, 0.0, 20.0])
    L = cr.silhouette_jacobian(P, c_cam, C, n_col, n_row, (ifov, ifov), 1.0,
                               radii=radii, R_cam_to_body=R_cb)
    assert np.hypot(*exact) > 0.3                   # the ellipsoid limb really moves
    assert L @ omega == pytest.approx(exact, abs=0.03 * np.hypot(*exact) + 0.01)
    sphere = cr.silhouette_jacobian(P, c_cam, C, n_col, n_row, (ifov, ifov), 1.0)
    assert np.hypot(*(sphere @ omega - exact)) > 0.1   # the depth term matters
