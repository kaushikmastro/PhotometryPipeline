"""Registration gate (crater check): rule, grind licensing, and the measurement on
synthetic images; plus the permanent real-data gate (--run-slow).

Synthetic forward model (independent of the code under test): a crater-like random relief
perturbs incidence; the "model image" is Lommel-Seeliger mu0/(mu0+mu) of that geometry;
the "raw image" is the same scene moved by a known (dy, dx) with scipy.ndimage.shift and
divided by a DN->I/F factor. The measured shift must be the injected one; a mirrored
geometry (columns reversed) must not be accepted.
"""

from __future__ import annotations

import importlib.util
import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy import ndimage

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from photometry_etl.etl import registration_gate as rg  # noqa: E402

_spec = importlib.util.spec_from_file_location("crater_check", REPO / "scripts/diagnostics/crater_check.py")
cc = importlib.util.module_from_spec(_spec)
sys.modules["crater_check"] = cc
_spec.loader.exec_module(cc)


# ----------------------------------------------------------------------------------------
# 1. The rule
# ----------------------------------------------------------------------------------------

@pytest.mark.parametrize("shifts, accepted, verdict", [
    ([0.5, 1.0, 2.0, 3.0, 9.0], [True] * 5, "PASS"),          # median 2.0
    ([3.0, 3.0, 3.0, 0.0, 0.0], [True] * 5, "PASS"),          # median exactly 3.0: <= passes
    ([3.1, 3.2, 3.3, 0.0, 0.0], [True] * 5, "FAIL"),          # median 3.1
    ([47.0, 48.0, 51.0, 53.0, 54.0], [True] * 5, "FAIL"),     # Survey v2
    ([1.0] * 5, [True, True, True, False, False], "FAIL"),    # 3/5 < 80 %
    ([1.0] * 5, [True, True, True, True, False], "PASS"),     # 4/5
    ([1.0] * 4, [True] * 4, "FAIL"),                          # < 5 images
    ([1.0] * 5, [False] * 5, "FAIL"),                         # nothing accepted (mirrored)
    ([1.0, 1.0, 1.0, 1.0, 80.0], [True, True, True, True, False], "PASS"),  # rejected one ignored
])
def test_gate_verdict(shifts, accepted, verdict):
    assert rg.gate_verdict(shifts, accepted)["verdict"] == verdict


def test_gate_constants_are_the_fixed_rule():
    """The rule fixed on 2026-12-23. Changing it needs a CLAUDE.md decision, not a test edit."""
    assert rg.gate_rule() == {"max_median_shift_px": 3.0, "min_images": 5,
                              "min_accepted_fraction": 0.8, "schema": 1}
    assert len(rg.GATE_IMAGES["survey"]) == 5


# ----------------------------------------------------------------------------------------
# 2. Licensing a grind
# ----------------------------------------------------------------------------------------

PROV = {"phase": "survey", "sample_axis": "col0_minus_x", "sample_axis_source": "phase_table",
        "code_commit": "abc1234", "surface_method": "DSK/UNPRIORITIZED", "kernel_fingerprint": "f" * 64}
GRIND = dict(phases={"survey"}, n_images=1000, surface_method="DSK/UNPRIORITIZED",
             code_commit="abc1234", kernel_fingerprint="f" * 64)


def _gate(tmp_path, verdict_shifts=(0.5,) * 5, images=None, licenses=True, status="PASS", **prov):
    v = rg.gate_verdict(list(verdict_shifts), [True] * len(verdict_shifts))
    ids = rg.GATE_IMAGES["survey"] if images is None else images
    g = {**v, "licenses_grind": licenses and v["verdict"] == "PASS",
         "images": [{"image_id": i, "orientation_status": status} for i in ids],
         "provenance": {**PROV, **prov}}
    p = tmp_path / "gate.json"
    p.write_text(json.dumps(g))
    return p


def test_passing_matching_gate_licenses_grind(tmp_path):
    assert rg.require_registration_gate(_gate(tmp_path), **GRIND)["status"] == "pass"


@pytest.mark.parametrize("kw, match", [
    ({"images": ("FC21B0000001_A", "FC21B0000002_B", "FC21B0000003_C", "FC21B0000004_D",
                 "FC21B0000005_E")}, "fixed GATE_IMAGES"),
    ({"licenses": False}, "licenses_grind"),
    ({"status": "FLAGGED"}, "orientation PASS"),
])
def test_gate_on_other_images_or_unlicensed_is_refused(tmp_path, kw, match):
    """A crater check on hand-picked images (--images), a gate whose provenance check failed
    (licenses_grind false) or gate images without orientation PASS cannot license a grind."""
    with pytest.raises(rg.RegistrationGateError, match=match):
        rg.require_registration_gate(_gate(tmp_path, **kw), **GRIND)


@pytest.mark.parametrize("change, match", [
    ({"kernel_fingerprint": "0" * 64}, "kernel_fingerprint"),
    ({"code_commit": "def5678"}, "code_commit"),
    ({"phase": "hamo"}, "phase"),
    ({"surface_method": "ELLIPSOID"}, "surface_method"),
    ({"sample_axis_source": "override"}, "override"),
])
def test_gate_for_something_else_is_refused(tmp_path, change, match):
    with pytest.raises(rg.RegistrationGateError, match=match):
        rg.require_registration_gate(_gate(tmp_path, **change), **GRIND)


def test_failed_gate_is_refused(tmp_path):
    with pytest.raises(rg.RegistrationGateError, match="verdict 'FAIL'"):
        rg.require_registration_gate(_gate(tmp_path, verdict_shifts=(8.0,) * 5), **GRIND)


def test_loosened_rule_is_refused(tmp_path):
    p = _gate(tmp_path)
    g = json.loads(p.read_text())
    g["rule"]["max_median_shift_px"] = 10.0
    p.write_text(json.dumps(g))
    with pytest.raises(rg.RegistrationGateError, match="rule"):
        rg.require_registration_gate(p, **GRIND)


def test_mixed_phase_grind_is_refused(tmp_path):
    with pytest.raises(rg.RegistrationGateError, match="phases"):
        rg.require_registration_gate(_gate(tmp_path), **{**GRIND, "phases": {"survey", "hamo"}})


def test_no_gate_pilot_vs_grind():
    pilot = {**GRIND, "n_images": rg.PILOT_MAX_IMAGES}
    assert rg.require_registration_gate(None, **pilot)["status"] == "pilot"
    with pytest.raises(rg.RegistrationGateError, match="no --registration-gate"):
        rg.require_registration_gate(None, **{**GRIND, "n_images": rg.PILOT_MAX_IMAGES + 1})


def test_ellipsoid_grind_is_exempt():
    assert rg.require_registration_gate(None, **{**GRIND, "surface_method": "ELLIPSOID"})["status"] == "exempt"


def test_common_provenance_requires_agreement():
    assert rg.common_provenance([PROV, dict(PROV)]) == PROV
    with pytest.raises(rg.RegistrationGateError, match="kernel_fingerprint"):
        rg.common_provenance([PROV, {**PROV, "kernel_fingerprint": "0" * 64}])
    old = {k: v for k, v in PROV.items() if k != "kernel_fingerprint"}   # pre-Dec-2026 parquet
    with pytest.raises(rg.RegistrationGateError, match="kernel_fingerprint"):
        rg.common_provenance([old] * 5)


# ----------------------------------------------------------------------------------------
# 3. The measurement (synthetic)
# ----------------------------------------------------------------------------------------

N = 420
K_DN = 1.0e-3       # I/F per DN


def _scene(seed=1):
    rng = np.random.default_rng(seed)
    yy, xx = np.indices((N, N))
    relief = ndimage.gaussian_filter(rng.standard_normal((N, N)), 4.0)
    relief *= 12.0 / relief.std()                            # +-12 deg crater-scale slopes
    inc = 35.0 + 15.0 * xx / N + relief                      # Sun gradient + topography
    emi = 20.0 + 5.0 * yy / N + 0.3 * relief
    mu0, mu = np.cos(np.deg2rad(inc)), np.cos(np.deg2rad(emi))
    return inc, emi, mu0 / (mu0 + mu) * 0.2


def _grids(inc, emi, iof):
    return {"incidence": inc, "emission": emi, "phase": np.full_like(inc, 30.0),
            "iof": iof, "valid": np.isfinite(inc)}


@pytest.mark.parametrize("dy, dx", [(0.0, 0.0), (2.3, -1.6), (-7.0, 11.4), (40.2, -33.7)])
def test_measure_arrays_recovers_injected_shift(dy, dx):
    inc, emi, model = _scene()
    scene = ndimage.shift(model, (dy, dx), order=3, mode="nearest")
    raw = scene / K_DN
    r = cc.measure_arrays(_grids(inc, emi, scene), raw, model)
    assert r["accepted"], r
    # band-pass + parabolic peak on a smooth (sigma 4 px) texture: sub-pixel peak bias is a
    # few 0.01 px (test_check_registration measures it); 0.25 px leaves room for the
    # cubic-spline shift's own interpolation error at the mask edges
    assert abs(r["dx_px"] - dx) < 0.25 and abs(r["dy_px"] - dy) < 0.25, r
    assert r["pairing_corr"] > 0.999999


def test_mirrored_geometry_is_not_accepted():
    """X-mirror control: geometry with columns reversed against the image never matches."""
    inc, emi, model = _scene()
    mir_inc, mir_emi = np.fliplr(inc), np.fliplr(emi)
    mu0, mu = np.cos(np.deg2rad(mir_inc)), np.cos(np.deg2rad(mir_emi))
    mir_model = mu0 / (mu0 + mu) * 0.2
    r = cc.measure_arrays(_grids(mir_inc, mir_emi, model), model / K_DN, mir_model)
    assert not r["accepted"], r


def test_raw_image_from_another_frame_is_refused():
    inc, emi, model = _scene()
    _, _, other = _scene(seed=7)
    with pytest.raises(RuntimeError, match="not the same image"):
        cc.measure_arrays(_grids(inc, emi, model), other / K_DN, model)


# ----------------------------------------------------------------------------------------
# 4. Permanent real-data gate (Survey, 5 fixed images)
# ----------------------------------------------------------------------------------------

DATA = Path("/scratch/kaushim07/vesta_data")


@pytest.mark.slow
def test_survey_registration_gate_real_images():
    """The crater check on the 5 fixed Survey gate images of the geometry product under
    REGISTRATION_GATE_GEOMETRY_DIR (default: the current Survey v2 product). FAILS until a
    product puts the craters within 3 px (Dec 23 2026: v2 median 47 px; best re-trace a1
    ~8 px). Never loosen the rule to make this pass: fix the geometry."""
    gdir = Path(os.environ.get("REGISTRATION_GATE_GEOMETRY_DIR",
                               DATA / "geometry/gaskell_dsk256_110825_v2/survey"))
    rdir = Path(os.environ.get("REGISTRATION_GATE_RAW_DIR", DATA / "calibrated_raw_images/survey"))
    ids = rg.GATE_IMAGES["survey"]
    missing = [i for i in ids if not (gdir / f"{i}_geometry.parquet").is_file()
               or not (rdir / f"{i}.IMG").is_file()]
    if missing:
        pytest.skip(f"gate inputs missing under {gdir} / {rdir}: {missing}")
    out = cc.run(ids, gdir, rdir)
    summary = [(r["image_id"], round(r["shift_px"], 2), round(r["peak"], 2), r["accepted"])
               for r in out["images"]]
    assert out["verdict"] == "PASS", f"{out['reasons']} {summary}"
