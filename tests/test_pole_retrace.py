"""Tests for scripts/diagnostics/pole_retrace.py (pure functions; no SPICE, no /scratch)."""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.spatial.transform import Rotation

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts" / "diagnostics"))
_spec = importlib.util.spec_from_file_location("pole_retrace", REPO / "scripts/diagnostics/pole_retrace.py")
pr = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pr)
cr = pr.cr

OURS = {"ra": 305.8, "dec": 41.4, "w0": 292.0, "wdot": 1617.332776}
D0 = 4247.0                                    # ~2011-08-18, days since J2000


@pytest.mark.parametrize("omega_deg", [[-0.889, -1.096, 3.399], [2.0, 0.0, 0.0], [0.0, 0.0, -5.0]])
def test_rotated_orientation_is_the_rotation_at_every_epoch(omega_deg):
    """M_c(t) = R(omega) M_ours(t) exactly, at the reference epoch and away from it (same
    rate, so the rotation stays constant in J2000)."""
    w = np.deg2rad(omega_deg)
    c = pr.rotated_orientation(OURS, w, D0)
    assert c["wdot"] == OURS["wdot"]
    for d in (D0, D0 - 30.0, D0 + 400.0):
        rv = cr.expected_rotation(OURS, c, d)
        # W = w0 + rate*d ~ 6.9e6 deg: its float64 ulp is ~1e-9 deg = 1.6e-11 rad
        assert np.allclose(rv, w, atol=1e-10)


def test_rotated_orientation_pure_tilt_moves_pole_only():
    """omega = the rotation taking our pole to a target pole (axis p x q): the new pole is the
    target pole (spin about the old pole is not involved in where the pole goes)."""
    p, q = cr.radec_unit(305.8, 41.4), cr.radec_unit(309.031, 42.235)
    ax = np.cross(p, q)
    w = ax / np.linalg.norm(ax) * np.arccos(p @ q)
    c = pr.rotated_orientation(OURS, w, D0)
    assert cr.radec_unit(c["ra"], c["dec"]) == pytest.approx(q, abs=1e-12)


def test_pck_text_round_trip(tmp_path):
    o = {"ra": 309.0310000001, "dec": 42.235, "w0": 293.9876543210, "wdot": 1617.3329428}
    p = tmp_path / "t.tpc"
    p.write_text(pr.pck_text(o, "test"))
    back = cr.read_pck_orientation(p)
    assert [back[k] for k in o] == pytest.approx([o[k] for k in o], abs=1e-9)


def test_rate_difference_is_a_spin_difference():
    """a1 and a2 differ only in the W rate: the spin about our pole differs by
    d_rate * days (times cos of the 2.5 deg tilt, i.e. to 1e-3 relative)."""
    a1, a2 = (pr.predicted(OURS, pr.FIXED_VARIANTS[k], D0) for k in ("a1", "a2"))
    d_rate = (pr.RATE_NEW - pr.RATE_OLD) * D0
    assert a2["spin"] - a1["spin"] == pytest.approx(d_rate, rel=2e-3)
    # the projected tilt of a rotation vector carries a tilt x spin cross term: bounded by
    # |d spin| |tilt| / 2 = 0.71 deg x 0.0445 rad / 2 = 0.016 deg
    assert a1["east"] == pytest.approx(a2["east"], abs=0.016)
    assert a1["north"] == pytest.approx(a2["north"], abs=0.016)


def test_predicted_tilt_matches_spherical_trig():
    """Independent: the pole moves by (east, north) = tangent-plane offset of the new pole."""
    a1, d1 = np.radians([305.8, 41.4])
    a2, d2 = np.radians(pr.POLE_A)
    east = np.degrees(np.cos(d2) * np.sin(a2 - a1))
    north = np.degrees(np.sin(d2) * np.cos(d1) - np.cos(d2) * np.sin(d1) * np.cos(a2 - a1))
    p = pr.predicted(OURS, pr.FIXED_VARIANTS["a1"], D0)
    # exact: the rotation carries our pole onto the new one
    rv = np.deg2rad(p["omega_deg"])
    assert Rotation.from_rotvec(rv).apply(cr.radec_unit(305.8, 41.4)) == pytest.approx(
        cr.radec_unit(*pr.POLE_A), abs=1e-12)
    # the projected tilt (omega x p, as for the fitted omega) equals the tangent-plane pole
    # offset up to the tilt x spin cross term: |spin| |tilt| / 2 = 2.2 deg x 0.0445 rad / 2
    # = 0.049 deg (plus O(tilt^2) ~ 1e-3 deg)
    assert p["east"] == pytest.approx(east, abs=0.05) and p["north"] == pytest.approx(north, abs=0.05)


def test_compare_one_matches_on_pixel_and_reports_abs_differences():
    # pixel (1, 6) shares pixel_x with (1, 5) but not pixel_y: a merge on pixel_x alone would
    # pair it with the wrong row
    v2 = pd.DataFrame({"pixel_x": [0, 1, 2, 1], "pixel_y": [5, 5, 5, 6], "incidence": [10.0, 20.0, 30.0, 70.0],
                       "emission": [1.0, 2.0, 3.0, 9.0], "phase": [40.0, 40.0, 40.0, 40.0]})
    var = pd.DataFrame({"pixel_x": [2, 1, 9], "pixel_y": [5, 5, 5], "incidence": [33.0, 19.0, 0.0],
                        "emission": [3.0, 2.0, 0.0], "phase": [40.0, 40.0, 0.0]})
    r = pr.compare_one(v2, var)
    assert r["n_common"] == 2
    assert r["dincidence_median"] == pytest.approx(2.0)          # |33-30|=3, |19-20|=1
    assert r["demission_median"] == 0.0 and r["dphase_p90"] == 0.0
