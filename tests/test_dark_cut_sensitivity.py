from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    "dark_cut_sensitivity", PROJECT_ROOT / "scripts" / "diagnostics" / "dark_cut_sensitivity.py")
dcs = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(dcs)


def test_roughness_sanity_darkens_and_matches_hapke_2012_value() -> None:
    # CLAUDE.md audit value (independent Hapke 2012 implementation): 0.840
    assert abs(dcs.roughness_sanity(30.0) - 0.840) < 0.002


def test_residual_budget_pure_geometric_trend_leaves_nothing() -> None:
    rng = np.random.default_rng(0)
    n = 400
    inc, emi, pha = (rng.uniform(0, 50, n) for _ in range(3))
    obs = np.full(n, 0.1)
    trend = 0.01 * ((inc // 10) - 2)            # depends on incidence bin only
    b = dcs.residual_budget(trend, obs, inc, emi, pha, np.full(n, 0.01), np.full(n, 100))
    assert b["cv_leftover_%"] < 1e-9
    assert abs(b["cv_geometry_%"] - b["cv_total_%"]) < 1e-9
    assert b["cv_after_i_%"] < 1e-9


def test_residual_budget_pure_noise_is_mostly_leftover() -> None:
    rng = np.random.default_rng(1)
    n = 5000
    inc, emi, pha = (rng.uniform(0, 50, n) for _ in range(3))
    resid = rng.normal(0, 0.01, n)
    b = dcs.residual_budget(resid, np.full(n, 0.1), inc, emi, pha, np.full(n, 0.01),
                            np.full(n, 100))
    assert b["cv_leftover_%"] > 0.95 * b["cv_total_%"]
    assert abs(b["cv_noise_%"] - 1.0) < 1e-9


def test_verdict_flags_shift_larger_than_one_sigma() -> None:
    df = pd.DataFrame([
        {"region": "i,e<50", "variant": v, "w": 0.5, "w_err": 0.01, "g": -0.3, "g_err": 0.01,
         "theta_bar": tb, "theta_bar_err": 1.0}
        for v, tb in (("A", 10.0), ("B", 10.5), ("D", 12.0))
    ])
    v = dcs.verdict(df).set_index(["variant", "param"])
    assert not v.loc[("B", "theta_bar"), "significant"]
    assert v.loc[("D", "theta_bar"), "significant"]
    assert abs(v.loc[("D", "theta_bar"), "n_sigma"] - 2.0) < 1e-12
