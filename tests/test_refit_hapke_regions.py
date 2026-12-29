"""Comparison rules of scripts/analysis/refit_hapke_regions.py (no fit, no data)."""
import importlib.util
import math
from pathlib import Path

import pytest

_spec = importlib.util.spec_from_file_location(
    "refit_hapke_regions",
    Path(__file__).resolve().parents[1] / "scripts" / "analysis" / "refit_hapke_regions.py")
rr = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rr)


@pytest.mark.parametrize("text, res", [
    ("0.001720", 1e-6), ("24.880132", 1e-6), ("3.229", 1e-3), ("0.00545", 1e-5),
    ("5.275594e+02", 1e-4), ("1021", 1.0), ("1.2e-05", 1e-6)])
def test_print_resolution_is_one_unit_of_the_last_printed_digit(text, res):
    assert rr.print_resolution(text) == pytest.approx(res, rel=1e-12)


def _flags(refit, nb_row):
    return {r["quantity"]: r["flag"] for r in rr.compare(50, "case2", "floor", refit, nb_row, {})}


NB = {"w": "0.532832", "w_err": "0.010926", "chi2_nu": "1.037482", "B0": "2.000000",
      "B0_err": "NaN"}


def test_values_within_rounding_and_tenth_sigma_are_not_flagged():
    f = _flags({"w": 0.532832 + 0.09 * 0.010926, "w_err": 0.0109264, "chi2_nu": 1.0374824,
                "B0": 2.0000004}, NB)
    assert set(f.values()) == {""}


def test_parameter_beyond_a_tenth_sigma_is_flagged():
    assert _flags({"w": 0.532832 + 0.11 * 0.010926}, NB)["w"] == "> 0.1 sigma"


def test_stale_printed_value_is_flagged():
    # Negative control: region 50 cell 26 printed the case2 floor fit made with case1's
    # floor (chi2_nu 0.958876); the refit with case2's own floor gives 1.037482.
    assert _flags({"chi2_nu": 1.037482}, dict(NB, chi2_nu="0.958876"))["chi2_nu"] == \
        "> print resolution"


def test_parameter_without_error_falls_back_to_print_rule():
    assert _flags({"B0": 2.0000004}, NB)["B0"] == ""
    assert _flags({"B0": 1.99}, NB)["B0"] == "> print resolution"


def test_nan_in_one_only_is_flagged_and_nan_in_both_is_not():
    assert _flags({"B0_err": math.nan}, NB)["B0_err"] == ""
    assert _flags({"w_err": math.nan}, NB)["w_err"] == "finite in one only"
