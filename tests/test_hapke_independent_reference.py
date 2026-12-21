"""HapkeModel against an independent Hapke (2012) implementation written inside this test.

Guards the macroscopic-roughness bug (CLAUDE.md, "CRITICAL: Hapke macroscopic-roughness
bug"): before branch fix/hapke-roughness the roughness block deviated from Hapke (2012)
eqs. 12.45-12.55 in five places and *brightened* the surface. The pinned values in
test_hapke_roughness.py came from an independent implementation that is not in the suite;
this file keeps one here, written from the equations (scalar, `math` only, no code shared
with src/photometry), and compares it with the vectorised model at a grid of geometries.

The reference below follows the text of Hapke (2012), "Theory of Reflectance and Emittance
Spectroscopy", 2nd ed., ch. 12 (identical to Hapke 1984, Icarus 59, 41):

  chi    = 1 / sqrt(1 + pi tan^2 tb)                                   12.45a
  E1(x)  = exp(-(2/pi) cot tb cot x)                                   12.45b
  E2(x)  = exp(-(1/pi) cot^2 tb cot^2 x)                               12.45c
  eta(x) = chi [cos x + sin x tan tb E2(x) / (2 - E1(x))]              12.48
  f(psi) = exp(-2 tan(psi/2))                                          12.53
  i <= e:  D   = 2 - E1(e) - (psi/pi) E1(i)
           mu0e = chi [cos i + sin i tan tb (cos psi E2(e) + sin^2(psi/2) E2(i)) / D]   12.46
           mue  = chi [cos e + sin e tan tb (E2(e) - sin^2(psi/2) E2(i)) / D]          12.47
           S    = (mue/eta(e)) (mu0/eta(i)) chi / [1 - f + f chi (mu0/eta(i))]         12.52
  e <= i:  D   = 2 - E1(i) - (psi/pi) E1(e)
           mu0e = chi [cos i + sin i tan tb (E2(i) - sin^2(psi/2) E2(e)) / D]          12.50
           mue  = chi [cos e + sin e tan tb (cos psi E2(i) + sin^2(psi/2) E2(e)) / D]  12.51
           S    = (mue/eta(e)) (mu0/eta(i)) chi / [1 - f + f chi (mu/eta(e))]          12.54
  I/F    = (w/4) mu0e/(mu0e+mue) [(1+B(alpha)) P(alpha) + H(mu0e) H(mue) - 1] S       12.55

with cos psi = (cos alpha - cos i cos e) / (sin i sin e), single-term Henyey-Greenstein P,
SHOE B = B0 / (1 + tan(alpha/2)/h), and H either the Hapke (2002) approximation or the
isotropic (IMSA) form (1+2x)/(1+2 gamma x), gamma = sqrt(1-w).
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from photometry.core.types import GeometryBatch  # noqa: E402
from photometry.models.hapke import HapkeModel  # noqa: E402

B0, H_SHOE = 1.03, 0.04


# ---------------------------------------------------------------------------
# Independent scalar reference (Hapke 2012 eqs. 12.45-12.55)
# ---------------------------------------------------------------------------
def _ref_h(x: float, w: float, isotropic_h: bool) -> float:
    gamma = math.sqrt(1.0 - w)
    if isotropic_h:
        return (1.0 + 2.0 * x) / (1.0 + 2.0 * gamma * x)
    r0 = (1.0 - gamma) / (1.0 + gamma)
    return 1.0 / (1.0 - w * x * (r0 + 0.5 * (1.0 - 2.0 * r0 * x) * math.log((1.0 + x) / x)))


def _ref_iof(i_deg: float, e_deg: float, alpha_deg: float, w: float, g: float,
             theta_bar_deg: float | None, isotropic_h: bool) -> float:
    i, e, alpha = math.radians(i_deg), math.radians(e_deg), math.radians(alpha_deg)
    mu0, mu = math.cos(i), math.cos(e)

    if theta_bar_deg is None:
        mu0e, mue, s = mu0, mu, 1.0
    else:
        tb = math.radians(theta_bar_deg)
        tan_tb = math.tan(tb)
        cot_tb = math.cos(tb) / math.sin(tb)
        chi = 1.0 / math.sqrt(1.0 + math.pi * tan_tb**2)

        def e1(x: float) -> float:
            # cot x -> +inf as x -> 0, so E1 -> 0 at normal incidence/emission
            return 0.0 if x == 0.0 else math.exp(-(2.0 / math.pi) * cot_tb * math.cos(x) / math.sin(x))

        def e2(x: float) -> float:
            return 0.0 if x == 0.0 else math.exp(-(1.0 / math.pi) * (cot_tb * math.cos(x) / math.sin(x)) ** 2)

        def eta(x: float) -> float:
            return chi * (math.cos(x) + math.sin(x) * tan_tb * e2(x) / (2.0 - e1(x)))

        if math.sin(i) * math.sin(e) == 0.0:
            psi = 0.0  # azimuth undefined at i = 0 or e = 0; every term below is then psi-free
        else:
            cos_psi = (math.cos(alpha) - mu0 * mu) / (math.sin(i) * math.sin(e))
            psi = math.acos(max(-1.0, min(1.0, cos_psi)))
        f = math.exp(-2.0 * math.tan(psi / 2.0)) if psi < math.pi else 0.0
        s2 = math.sin(psi / 2.0) ** 2

        if i <= e:
            d = 2.0 - e1(e) - (psi / math.pi) * e1(i)
            mu0e = chi * (mu0 + math.sin(i) * tan_tb * (math.cos(psi) * e2(e) + s2 * e2(i)) / d)
            mue = chi * (mu + math.sin(e) * tan_tb * (e2(e) - s2 * e2(i)) / d)
            s = (mue / eta(e)) * (mu0 / eta(i)) * chi / (1.0 - f + f * chi * mu0 / eta(i))
        else:
            d = 2.0 - e1(i) - (psi / math.pi) * e1(e)
            mu0e = chi * (mu0 + math.sin(i) * tan_tb * (e2(i) - s2 * e2(e)) / d)
            mue = chi * (mu + math.sin(e) * tan_tb * (math.cos(psi) * e2(i) + s2 * e2(e)) / d)
            s = (mue / eta(e)) * (mu0 / eta(i)) * chi / (1.0 - f + f * chi * mu / eta(e))

    p = (1.0 - g * g) / (1.0 + 2.0 * g * math.cos(alpha) + g * g) ** 1.5
    b = B0 / (1.0 + math.tan(alpha / 2.0) / H_SHOE)
    scatter = (1.0 + b) * p + _ref_h(mu0e, w, isotropic_h) * _ref_h(mue, w, isotropic_h) - 1.0
    return (w / 4.0) * mu0e / (mu0e + mue) * scatter * s


# ---------------------------------------------------------------------------
# Model under test
# ---------------------------------------------------------------------------
def _model_iof(i, e, a, w, g, theta_bar, isotropic_h) -> np.ndarray:
    rough = theta_bar is not None
    model = HapkeModel(
        enable_shoe=True, enable_roughness=rough, isotropic_h=isotropic_h,
        fixed_parameters={"B0": B0, "h": H_SHOE},
        parameters={"w": w, "g": g, **({"theta_bar": theta_bar} if rough else {})},
    )
    return np.asarray(model._reflectance_numpy(GeometryBatch(
        incidence=np.deg2rad(i), emission=np.deg2rad(e), phase=np.deg2rad(a))), dtype=np.float64)


def _grid(max_angle: float = 85.0):
    """(i, e, psi, alpha) in degrees: i, e on 0..max step 5, psi on 0..180 step 15; alpha
    from the spherical law of cosines so every triple is physically realisable."""
    i, e, psi = (x.ravel() for x in np.meshgrid(np.arange(0.0, max_angle + 0.1, 5.0),
                                                 np.arange(0.0, max_angle + 0.1, 5.0),
                                                 np.arange(0.0, 180.1, 15.0), indexing="ij"))
    ri, re, rp = np.deg2rad(i), np.deg2rad(e), np.deg2rad(psi)
    alpha = np.rad2deg(np.arccos(np.clip(np.cos(ri) * np.cos(re) + np.sin(ri) * np.sin(re) * np.cos(rp), -1, 1)))
    return i, e, psi, alpha


# Tolerances (from the arithmetic, not tuned to pass):
#  * Generic geometries: both sides evaluate the same closed form in IEEE double. Every
#    term is a sum/product of positive quantities (E2(e) >= E2(i) for i <= e, so no
#    cancellation in mue / mu0e; 0 <= f <= 1 in S), so the error is ~100 ops x 1 ulp
#    (1.1e-16) x O(10) condition ~= 1e-13. rtol = 1e-11 leaves 100x headroom; any of the
#    five audited deviations changes I/F by >= 1e-3 (CLAUDE.md audit).
#  * psi = 0 (principal plane, forward side): psi = arccos(cos psi) is evaluated where
#    arccos has an infinite derivative. A few-ulp difference in cos psi (np.cos vs
#    math.cos, operation order) becomes |dpsi| <= sqrt(2 * 8 ulp) ~= 4.2e-8 rad. I/F
#    depends on psi there through f (df/dpsi = -1 at 0) and (psi/pi) E1 (slope <= 1/pi),
#    so |dI/F| / I/F <= 1.32 * 4.2e-8 ~= 5.6e-8 -> rtol = 1e-7. (At psi = 180 deg, f and
#    sin^2(psi/2) and cos psi are flat, so the generic tolerance holds.)
RTOL_GENERIC = 1e-11
RTOL_PSI0 = 1e-7

CASES = [
    # (w, g, theta_bar, isotropic_h)
    (0.47, -0.34, 5.0, False),
    (0.47, -0.34, 8.2662, False),
    (0.47, -0.34, 20.0, False),
    (0.47, -0.34, 35.0, False),
    (0.47, -0.34, 50.0, False),
    (0.25, -0.10, 15.0, False),
    (0.47, -0.34, 20.0, True),
    (0.80, -0.45, 30.0, True),
    (0.47, -0.34, None, False),   # smooth: checks H, P, SHOE and the base term on their own
    (0.47, -0.34, None, True),
]


@pytest.mark.parametrize(("w", "g", "theta_bar", "isotropic_h"), CASES)
def test_hapke_matches_independent_hapke_2012_implementation(w, g, theta_bar, isotropic_h) -> None:
    i, e, psi, a = _grid()
    got = _model_iof(i, e, a, w, g, theta_bar, isotropic_h)
    ref = np.array([_ref_iof(*t, w, g, theta_bar, isotropic_h) for t in zip(i, e, a, strict=True)])

    assert np.all(np.isfinite(ref)) and np.all(ref > 0)  # every grid point is lit and visible
    psi0 = psi == 0.0
    np.testing.assert_allclose(got[~psi0], ref[~psi0], rtol=RTOL_GENERIC, atol=0)
    np.testing.assert_allclose(got[psi0], ref[psi0], rtol=RTOL_PSI0, atol=0)


def test_reference_reproduces_pinned_roughness_values() -> None:
    """The in-test reference must agree with the pinned values in test_hapke_roughness.py
    (from an earlier, separate implementation) -- two independent references, one answer.
    Pinned to 7 significant figures there, hence rtol 1e-6."""
    pinned = {
        (60, 30, 60): (0.0839726, 0.0790672, 0.0710325),
        (60, 60, 90): (0.0760890, 0.0593529, 0.0415589),
    }
    for (i, e, a), expected in pinned.items():
        got = [_ref_iof(i, e, a, 0.5, -0.3, t, False) for t in (10.0, 20.0, 30.0)]
        np.testing.assert_allclose(got, expected, rtol=1e-6)


@pytest.mark.parametrize("isotropic_h", [False, True])
def test_theta_bar_zero_equals_smooth_model(isotropic_h: bool) -> None:
    """theta_bar = 0 exactly (the lower fit bound) must reproduce enable_roughness=False.

    The model clips theta_bar to 1e-4 deg before taking cot, so the residual difference is
    analytic, not round-off: chi = 1 - (pi/2) tan^2(1e-4 deg) = 1 - 4.8e-12, and
    E1, E2 = exp(-O(1e4)) = 0 for every i, e <= 85 deg, so mu0e = chi mu0, mue = chi mu,
    S = 1 and I/F changes only through H(chi x): relative change <= ~1e-11. rtol = 1e-9.
    """
    i, e, _, a = _grid()
    rough0 = _model_iof(i, e, a, 0.47, -0.34, 0.0, isotropic_h)
    smooth = _model_iof(i, e, a, 0.47, -0.34, None, isotropic_h)
    assert np.all(smooth > 0)
    np.testing.assert_allclose(rough0, smooth, rtol=1e-9, atol=0)
