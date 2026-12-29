"""scripts/analysis/li2013_comparison.py: Li et al. (2013) numbers, fixed theta_bar, shared weights."""
import importlib.util
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import minimize

from tests.test_hapke_independent_reference import _ref_iof

_SCRIPTS = Path(__file__).resolve().parents[1] / "scripts" / "analysis"
_spec = importlib.util.spec_from_file_location("li2013_comparison",
                                               _SCRIPTS / "li2013_comparison.py")
li = importlib.util.module_from_spec(_spec)
sys.modules["li2013_comparison"] = li          # worker initializer is pickled by module name
_spec.loader.exec_module(li)
rr = li.rr

# Li et al. (2013) Table 2 (arXiv:1310.4165, p. 62), typed from the paper:
# (SSA, B0, h, g, theta_bar deg, A_geo, A_Bond)
TABLE2 = {"li_case1": (0.511, 1.03, 0.04, -0.294, 17.5, 0.365, 0.190),
          "li_case2": (0.501, 1.03, 0.076, -0.271, 17.8, 0.332, 0.190),
          "li_case3": (0.491, 1.66, 0.076, -0.233, 18.3, 0.369, 0.191)}
KEYS = ("w", "B0", "h", "g", "theta_bar")


def test_li2013_parameters_are_table_2():
    for case, p in li.LI2013.items():
        assert p == dict(zip(KEYS, TABLE2[case][:5]))


def _iof(i, e, alpha, p, isotropic):
    m = rr.HapkeModel(enable_shoe=True, enable_roughness=True, fixed_parameters=p,
                      isotropic_h=isotropic)
    return m._reflectance_numpy(rr.GeometryBatch(incidence=i, emission=e, phase=alpha))


def _geometric_albedo(p):
    """2 int I/F(i = e, alpha = 0) mu dmu over the disk of a sphere (Gauss-Legendre)."""
    x, wx = np.polynomial.legendre.leggauss(64)
    mu, wm = 0.5 * (x + 1), 0.5 * wx
    return 2 * np.sum(wm * mu * _iof(np.arccos(mu), np.arccos(mu), np.zeros(64), p, True))


def _closed_form_bond(p, rough=True):
    """Bond albedo from Hapke's closed-form disk-integrated phase function (Hapke 1984; 2012
    ch. 12) with its approximate roughness factor K(alpha, theta_bar), written from the
    equations; no code of src/. 2 int p Phi(alpha) sin(alpha) dalpha."""
    x, wx = np.polynomial.legendre.leggauss(400)
    a, wa = np.pi / 2 * (x + 1), np.pi / 2 * wx
    gam, t, tb = math.sqrt(1 - p["w"]), np.tan(a / 2), math.radians(p["theta_bar"])
    r0, g = (1 - gam) / (1 + gam), p["g"]
    P = (1 - g * g) / (1 + 2 * g * np.cos(a) + g * g) ** 1.5
    B = p["B0"] / (1 + t / p["h"])
    ls = 1 - np.sin(a / 2) * t * np.log(1 / np.tan(a / 4))
    K = (np.exp(-0.32 * tb * np.sqrt(math.tan(tb) * t) - 0.52 * tb * math.tan(tb) * t)
         if rough else 1.0)
    phi = K * ((p["w"] / 8 * ((1 + B) * P - 1) + r0 / 2 * (1 - r0)) * ls
               + 2 / 3 * r0 ** 2 * (np.sin(a) + (np.pi - a) * np.cos(a)) / np.pi)
    return 2 * np.sum(wa * phi * np.sin(a))


def _rounding_tolerance(fn, p):
    """Half a last digit of the printed albedo plus the effect of half a last digit of every
    printed parameter."""
    half = {"w": 5e-4, "B0": 5e-3, "h": 5e-4, "g": 5e-4, "theta_bar": 0.05}
    return 5e-4 + sum(abs(fn(dict(p, **{k: p[k] + d})) - fn(p)) for k, d in half.items())


@pytest.mark.parametrize("case", list(TABLE2))
def test_li_table_2_albedos_follow_from_the_parameters(case):
    """Li's own albedos, independent of this repository. A_geo from HapkeModel fixes the I/F
    scale, the sign of g and B0/h; A_Bond from the closed form fixes theta_bar in degrees.

    A_Bond is not taken from HapkeModel: its exact sphere integral is 2.8 % below Li's value
    in all three cases (0.1846/0.1848/0.1858, jobs 27155345 and 27155359), while the closed
    form with K gives 0.1902/0.1905/0.1917. Li's Bond albedos are consistent with the closed
    form; the paper does not say how they were computed."""
    p = dict(zip(KEYS, TABLE2[case][:5]))
    for fn, value in ((_geometric_albedo, TABLE2[case][5]), (_closed_form_bond, TABLE2[case][6])):
        tol = _rounding_tolerance(fn, p)
        assert tol < 0.003                              # the test keeps its power
        assert fn(p) == pytest.approx(value, abs=tol)
    # Negative controls: g with the other sign, and no roughness.
    assert abs(_geometric_albedo(dict(p, g=-p["g"])) - TABLE2[case][5]) > 0.05
    assert abs(_closed_form_bond(p, rough=False) - TABLE2[case][6]) > 0.01


def test_predictions_match_the_independent_reference():
    i, e, a = 60.0, 30.0, 60.0
    geom = rr.GeometryBatch(*(np.deg2rad([v]) for v in (i, e, a)))
    p = li.LI2013["li_case1"]                           # the reference has B0 1.03, h 0.04 built in
    for hf, iso in (("isotropic", True), ("hapke2002", False)):
        ref = _ref_iof(i, e, a, p["w"], p["g"], p["theta_bar"], iso)
        assert li.li_predict(geom, "li_case1", hf)[0] == pytest.approx(ref, rel=1e-11)


# ------------------------------------------------------------------ formulas

def test_cv_split_is_the_ten_degree_incidence_mean():
    inc = np.array([1.0, 9.0, 11.0, 19.0])
    obs = np.full(4, 2.0)
    resid = np.array([1.0, 3.0, -1.0, -1.0])            # group means 2, -1
    trend, other = li.cv_split(resid, obs, inc)
    assert trend == pytest.approx(100 * math.sqrt((4 + 4 + 1 + 1) / 4) / 2)
    assert other == pytest.approx(100 * math.sqrt((1 + 1 + 0 + 0) / 4) / 2)


def test_ratio_stats_and_weighted_median():
    s = li.ratio_stats(np.array([1.0, 2.0, 4.0]), np.array([1, 1, 8]))
    assert (s["ratio_mean"], s["ratio_median"]) == (pytest.approx(7 / 3), 2.0)
    assert (s["ratio_mean_pix"], s["ratio_median_pix"]) == (pytest.approx(3.5), 4.0)
    assert s["ratio_std_pix"] == pytest.approx(math.sqrt((6.25 + 2.25 + 8 * 0.25) / 10))


@pytest.mark.parametrize("scale, ok", [(1.049, True), (0.951, True), (1.051, False),
                                       (0.949, False)])
def test_rule_is_five_percent_on_the_scale_factor(scale, ok):
    pred = np.array([0.1, 0.2, 0.3])
    r = li.direct_row(scale * pred, pred, np.ones(3), np.ones(3), np.array([5.0, 15.0, 25.0]))
    assert r["scale"] == pytest.approx(scale, rel=1e-12)
    assert r["cv_rmse_scaled_pct"] == pytest.approx(0.0, abs=1e-10)
    assert r["rule_scale_within_5pct"] is ok


def test_angle_groups_edges_and_no_silent_loss():
    inc, emi = np.array([9.99, 10.0, 65.0]), np.array([29.99, 30.0, 5.0])
    ratio, n = np.array([1.0, 2.0, 3.0]), np.array([1, 1, 1])
    g = {(r["axis"], r["lo_deg"]): r["mean_obs_over_model"]
         for r in li.angle_groups(ratio, n, inc, emi, np.array([20.0, 20.0, 60.0]))}
    assert g[("incidence", 0.0)] == 1.0 and g[("incidence", 10.0)] == 2.0
    assert {k[1]: v for k, v in g.items() if k[0] == "max_ie"} == {0.0: 1.0, 30.0: 2.0, 65.0: 3.0}
    with pytest.raises(ValueError, match="outside"):
        li.angle_groups(ratio, n, np.array([85.0, 10.0, 65.0]), emi, np.full(3, 20.0))


# ------------------------------------------------------------------ whole region, synthetic cube

@pytest.fixture(scope="module")
def region(tmp_path_factory):
    rng = np.random.default_rng(0)
    g = np.array([(i, e, a) for i in (10., 30., 50., 65.) for e in (8., 28., 48., 63.)
                  for a in (15., 35., 60., 85.) if abs(i - e) <= a <= i + e])
    iof = np.array([_ref_iof(*x, 0.54, -0.28, 24.0, False) for x in g])
    iof *= 1 + 0.03 * rng.standard_normal(len(g))
    n = rng.integers(100, 100000, len(g))
    cube = tmp_path_factory.mktemp("li") / "cube.parquet"
    pd.DataFrame({"mean_incidence": g[:, 0], "mean_emission": g[:, 1], "mean_phase": g[:, 2],
                  "mean_iof": iof, "std_iof": 0.1 * iof, "iqr_iof": 0.1 * iof,
                  "n_pixels": n}).to_parquet(cube)
    mp = pytest.MonkeyPatch()
    mp.setattr(rr, "N_STARTS", 4)
    mp.setattr(rr, "CASES", dict(rr.CASES))
    empty = {("case1", w): {} for w in li.WEIGHTINGS}
    with pytest.raises(li.ControlFailed) as exc:       # no notebook values: must stop
        li.run_region(80, str(cube), empty, 2, {})
    nb = {("case1", w): {c["quantity"]: c["refit_value"] for c in exc.value.control
                         if c["weighting"] == w} for w in li.WEIGHTINGS}
    out = li.run_region(80, str(cube), nb, 2, {})
    yield cube, nb, g, iof, out
    mp.undo()


def test_control_stops_on_a_changed_value(region):
    cube, nb, *_ = region
    bad = {k: dict(v) for k, v in nb.items()}
    bad[("case1", "floor")]["cv_trend_pct"] = repr(float(nb[("case1", "floor")]["cv_trend_pct"])
                                                   + 1e-3)
    with pytest.raises(li.ControlFailed) as exc:
        li.run_region(80, str(cube), bad, 2, {})
    assert [(b["weighting"], b["quantity"]) for b in exc.value.bad] == [("floor", "cv_trend_pct")]


def test_theta_stays_fixed_and_weights_are_shared(region):
    t = pd.DataFrame(region[4]["fixed_theta"])
    assert len(t) == 2 * (1 + len(li.THETA_PROFILE))
    for _, s in t.groupby("weighting"):
        assert s.weights_sha256.nunique() == 1 and s.systematic_floor_iof.nunique() == 1
        fixed, free = s[s.theta_mode == "fixed"], s[s.theta_mode == "free"].iloc[0]
        assert tuple(fixed.theta_bar) == li.THETA_PROFILE
        assert set(fixed.k) == {2} and free.k == 3
        assert (fixed.delta_chi2 >= -1e-6 * free.chi2).all()      # nested models
    assert t.weights_sha256.nunique() == 2


@pytest.mark.parametrize("wname", li.WEIGHTINGS)
def test_fixed_fit_is_the_minimum_at_17_5_degrees(region, wname):
    """w, g and chi2 of the 17.5 deg fit against a different minimiser on the scalar reference,
    with sigma written out here (std/sqrt(n), floor in quadrature)."""
    cube, _, g, iof, out = region
    df = pd.read_parquet(cube)
    row = next(r for r in out["fixed_theta"] if r["weighting"] == wname
               and r["theta_mode"] == "fixed" and r["theta_bar"] == 17.5)
    sigma = df.std_iof / np.sqrt(df.n_pixels)
    if wname == "floor":
        sigma = np.sqrt(sigma ** 2 + row["systematic_floor_iof"] ** 2)

    def chi2(x):
        pred = np.array([_ref_iof(*v, x[0], x[1], 17.5, False) for v in g])
        return float(np.sum(((pred - iof) / sigma) ** 2))

    ref = minimize(chi2, (0.5, -0.3), method="Nelder-Mead",
                   options={"xatol": 1e-8, "fatol": 1e-10, "maxiter": 2000})
    assert (row["w"], row["g"]) == (pytest.approx(ref.x[0], abs=1e-4),
                                    pytest.approx(ref.x[1], abs=1e-4))
    # Near the minimum chi2 is flat: a relative 1e-6 allows for the fitter's 1e-8 ftol.
    assert row["chi2"] == pytest.approx(ref.fun, rel=1e-6)


def _ref_all(g, w, gg, tb, iso):
    return np.array([_ref_iof(*v, w, gg, tb, iso) for v in g])


def _expect_groups(out, g, n, ratio, **key):
    """Every group row of one model against means written out here; returns the row count."""
    axes = {"incidence": g[:, 0], "emission": g[:, 1], "phase": g[:, 2],
            "max_ie": g[:, :2].max(axis=1)}
    rows = [r for r in out["residuals"] if all(r[k] == v for k, v in key.items())]
    for r in rows:
        s = (axes[r["axis"]] >= r["lo_deg"]) & (axes[r["axis"]] < r["hi_deg"])
        assert r["n_bins"] == s.sum()
        assert r["mean_obs_over_model"] == pytest.approx(ratio[s].mean(), rel=1e-9)
        assert r["mean_obs_over_model_pix"] == pytest.approx(
            np.average(ratio[s], weights=n[s]), rel=1e-9)
    return len(rows)


@pytest.mark.parametrize("wname", li.WEIGHTINGS)
@pytest.mark.parametrize("theta", [None, 17.5])
def test_fit_rows_recomputed_with_the_reference(region, wname, theta):
    """Metrics, chi2 increase and angle groups of a fit row from its own w, g, theta_bar.
    rel 1e-9: the reference agrees with the model to 1e-11 and residuals are ~3 % of I/F."""
    cube, _, g, iof, out = region
    n = pd.read_parquet(cube).n_pixels.to_numpy()
    rows = {r["theta_mode"] if r["theta_mode"] == "free" else r["theta_bar"]: r
            for r in out["fixed_theta"] if r["weighting"] == wname}
    row = rows["free" if theta is None else theta]
    pred = _ref_all(g, row["w"], row["g"], row["theta_bar"], False)
    resid = iof - pred
    trend = pd.Series(resid).groupby(g[:, 0] // 10).transform("mean").to_numpy()
    for q, v in (("cv_rmse_pct", resid), ("cv_trend_pct", trend), ("cv_other_pct", resid - trend)):
        assert row[q] == pytest.approx(100 * np.sqrt(np.mean(v ** 2)) / iof.mean(), rel=1e-9)
    assert row["frms_pct"] == pytest.approx(100 * np.sqrt(np.mean((resid / iof) ** 2)), rel=1e-9)
    assert row["delta_chi2"] == pytest.approx(row["chi2"] - rows["free"]["chi2"], abs=1e-9)
    assert row["chi2_over_free"] == pytest.approx(row["chi2"] / rows["free"]["chi2"], rel=1e-12)
    model = "case1_free" if theta is None else "case1_theta17.5"
    assert _expect_groups(out, g, n, iof / pred, model=model, weighting=wname) > 10


@pytest.mark.parametrize("case", ["li_case1", "li_case3"])
def test_direct_rows_recomputed_with_the_reference(region, case, monkeypatch):
    cube, _, g, iof, out = region
    df = pd.read_parquet(cube)
    w, b0, h, gg, tb = TABLE2[case][:5]
    monkeypatch.setattr("tests.test_hapke_independent_reference.B0", b0)
    monkeypatch.setattr("tests.test_hapke_independent_reference.H_SHOE", h)
    for hf, iso in (("isotropic", True), ("hapke2002", False)):
        pred = _ref_all(g, w, gg, tb, iso)
        row = next(r for r in out["direct"] if (r["model"], r["h_function"]) == (case, hf))
        n = df.n_pixels.to_numpy()
        for q, wt in (("scale", np.ones(len(g))), ("scale_pix", n), ("scale_stat", n / df.std_iof.to_numpy() ** 2)):
            slope = np.linalg.lstsq((np.sqrt(wt) * pred)[:, None], np.sqrt(wt) * iof, rcond=None)[0][0]
            assert row[q] == pytest.approx(slope, rel=1e-9)
        for q, s in (("cv_rmse_pct", 1.0), ("cv_rmse_scaled_pct", row["scale"])):
            assert row[q] == pytest.approx(
                100 * np.sqrt(np.mean((iof - s * pred) ** 2)) / iof.mean(), rel=1e-9)
        assert row["ratio_mean"] == pytest.approx((iof / pred).mean(), rel=1e-9)
        assert _expect_groups(out, g, n, iof / pred, model=case, h_function=hf) > 10


def test_residual_rows_and_no_overwrite(region, tmp_path):
    out = region[4]
    models = {(r["test"], r["model"], r["weighting"], r["h_function"]) for r in out["residuals"]}
    assert len(models) == 2 * 2 + 2 * 2
    assert len(out["direct"]) == 4
    li.write_new(tmp_path / "a.csv", out["direct"])
    with pytest.raises(FileExistsError):
        li.write_new(tmp_path / "a.csv", out["direct"])


# ------------------------------------------------------------------ committed results

RESULTS = _SCRIPTS.parents[1] / "results"


def test_committed_results_are_consistent():
    """The .md is what report() makes of the committed CSVs; theta_bar, weights, floor and
    Li's parameters in them are what the brief asked for."""
    assert (RESULTS / "li2013_comparison.md").read_text() == li.report(RESULTS)
    t = pd.read_csv(RESULTS / li.OUTPUTS["fixed_theta"])
    assert len(t) == 4 * 2 * 11 and t.at_limit.isna().all()
    for _, s in t.groupby(["region", "weighting"]):
        assert s.weights_sha256.nunique() == 1
        assert s.systematic_floor_iof.nunique() == (s.weighting.iloc[0] == "floor")
        assert tuple(s[s.theta_mode == "fixed"].theta_bar) == li.THETA_PROFILE
    d = pd.read_csv(RESULTS / li.OUTPUTS["direct"])
    for case, s in d.groupby("model"):
        assert (s[list(KEYS)].to_numpy() == np.array(TABLE2[case][:5])).all()
    assert (d.rule_scale_within_5pct == ((d.scale - 1).abs() <= 0.05)).all()
