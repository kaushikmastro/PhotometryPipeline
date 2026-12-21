"""Tests for scripts/analysis/extract_notebook_results.py on a tiny fake notebook."""

from __future__ import annotations

import csv
import hashlib
import importlib.util
from pathlib import Path

import nbformat
import pytest
from nbformat.v4 import new_code_cell, new_notebook, new_output

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = PROJECT_ROOT / "scripts" / "analysis" / "extract_notebook_results.py"

_spec = importlib.util.spec_from_file_location("extract_notebook_results", SCRIPT_PATH)
enr = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(enr)

CUBE = "/data/golden/survey_binned_x_i60_e60_iqr_v2_provisional.parquet"

# results_df(results) for two weightings: wrapped columns, sparse MultiIndex
RESULTS_MULTI = """\
                         cost  red_chi2  nfev  converged         w  \\
case  weighting
case1 statistical  6.398351e+06   12620.02    10       True  0.522969
      uniform      1.616918e-02   0.000032     7       True  0.523954

                      w_err  w_edge         g     g_err  g_edge  theta_bar  \\
case  weighting
case1 statistical  0.001426   False -0.291076  0.001254   False  24.002274
      uniform      0.001725   False -0.287864  0.001473   False  24.193771

                   theta_bar_err  theta_bar_edge
case  weighting
case1 statistical       0.462316           False
      uniform           0.476820           False
"""

# results_df(results).loc["case1"]: the case level is gone from the printed index
RESULTS_LOC = """\
                     cost  red_chi2  nfev  converged         w     w_err  w_edge  \\
weighting
floor        5.243523e+02  1.034225     7       True  0.523913  0.001721   False
statistical  6.398351e+06  12620.02    10       True  0.522969  0.001426   False

                    g     g_err  g_edge  theta_bar  theta_bar_err  theta_bar_edge
weighting
floor       -0.287923  0.001470   False  24.186194       0.476052           False
statistical -0.291076  0.001254   False  24.002274       0.462316           False
"""

METRICS = """\
                   k  cv_rmse_%  frms_%  red_chi2    bias  slope_inc  \\
case  weighting
case1 floor        3     3.4138  3.4202    1.0342  0.0002     0.0006
      statistical  3     3.4522  3.4612   12620.0 -0.0004     0.0006

                   slope_emi  slope_pha  cv_trend_%  cv_other_%           BIC
case  weighting
case1 floor          -0.0009     0.0003      0.6210      3.3569  1.069478e+03
      statistical    -0.0008     0.0004      0.7213      3.3760  1.279672e+07
"""

BUDGET = """\
                                      CV_%
component
total residual (CV-RMSE)             3.414
after removing i trend               3.357
after removing i+e trend             3.118
after removing i+e+p trend           2.900
after i+e+α (backfitted, converged)  2.890
noise of bin means (std/√n)          0.063
"""


def _plain(text: str, kind: str = "display_data"):
    if kind == "execute_result":
        return new_output("execute_result", data={"text/plain": text}, execution_count=1)
    return new_output("display_data", data={"text/plain": text, "text/html": "<table/>"})


def _stream(text: str):
    return new_output("stream", name="stdout", text=text)


def _notebook(path: Path) -> Path:
    nb = new_notebook()
    nb.cells = [
        new_code_cell("print(hk.__file__)",
                      outputs=[_stream("/src/photometry/models/hapke.py\n")]),
        new_code_cell("print(parquet_path_binned_survey)",
                      outputs=[_stream(f"{CUBE}\nTrue\n")]),
        new_code_cell("display(df)", outputs=[_plain("   a  b\n0  1  2\n\n"
                                                     "[1627 rows x 13 columns]")]),
        new_code_cell("display(results_df(results))", outputs=[_plain(RESULTS_MULTI)]),
        new_code_cell("r1", outputs=[_plain(
            "FitResult(model_name='hapke_full', metadata={'weighting': {'scheme': "
            "'statistical', 'floor': None, 'n_obs': 1627}})", "execute_result")]),
        new_code_cell(
            'results[("case1", "floor")] = run_multistart(m, W["floor"], b)\n'
            'display(results_df(results).loc["case1"])',
            outputs=[_stream("floor = 0.00601 I/F  (4.0% of median I/F)\n"
                             "floor weights: min 159.6  max 166.3  ratio 1.04\n"),
                     _plain(RESULTS_LOC)]),
        new_code_cell("display(metrics_df(results))", outputs=[_plain(METRICS)]),
        new_code_cell('budget, r_left = residual_budget("case1", "floor")\ndisplay(budget)',
                      outputs=[_stream("geometry-explained part : 1.82%\n"
                                       "non-geometric leftover  : 2.89%\n"
                                       "leftover / noise        : 46×\n"),
                               _plain(BUDGET)]),
        new_code_cell("plot()", outputs=[]),  # unexecuted / no output
    ]
    nbformat.write(nb, str(path))
    return path


@pytest.fixture
def nb_path(tmp_path: Path) -> Path:
    return _notebook(tmp_path / "hapke_region_60.ipynb")


def _read(path: Path) -> list[dict]:
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def _run(nb: Path, out: Path, cut: str = "cos0.0156", *extra: str) -> list[dict]:
    assert enr.main(["--notebooks", str(nb), "--dark-cut", cut,
                     "--output", str(out), *extra]) == 0
    return _read(out)


def test_parse_frame_sparse_multiindex_and_wrapping():
    names, cols, rows = enr.parse_frame(RESULTS_MULTI)
    assert names == ["case", "weighting"]
    assert cols[:2] == ["cost", "red_chi2"] and cols[-1] == "theta_bar_edge"
    assert [r[0] for r in rows] == [("case1", "statistical"), ("case1", "uniform")]
    assert rows[1][1]["theta_bar_err"] == "0.476820"
    assert enr.parse_frame("not a table") is None


def test_values_are_copied_verbatim(nb_path: Path, tmp_path: Path):
    rows = {r["weighting"]: r for r in _run(nb_path, tmp_path / "res.csv")}
    assert set(rows) == {"floor", "statistical", "uniform"}
    fl, st = rows["floor"], rows["statistical"]

    # notebook-level fields
    assert fl["cube"] == Path(CUBE).name and fl["cube_path"] == CUBE
    assert (fl["region_i_max"], fl["region_e_max"]) == ("60", "60")
    assert fl["n_bins"] == "1627"
    assert fl["hapke_module"] == "/src/photometry/models/hapke.py"
    assert fl["notebook"].endswith("hapke_region_60.ipynb")
    assert fl["notebook_sha256"] == hashlib.sha256(nb_path.read_bytes()).hexdigest()

    # results_df, with the case taken from .loc["case1"] for the floor row
    assert fl["case"] == "case1"
    assert (fl["w"], fl["w_err"], fl["theta_bar"], fl["chi2_nu"]) == (
        "0.523913", "0.001721", "24.186194", "1.034225")
    assert st["chi2_nu"] == "12620.02" and st["nfev"] == "10"
    assert fl["fitted_parameters"] == "w,g,theta_bar"
    assert (fl["B0_fitted"], fl["h_fitted"]) == ("False", "False")

    # metrics_df, floor line and residual budget
    assert (fl["cv_rmse_pct"], fl["frms_pct"], fl["cv_other_pct"]) == (
        "3.4138", "3.4202", "3.3569")
    assert fl["BIC"] == "1.069478e+03"
    assert (fl["systematic_floor_iof"], fl["systematic_floor_pct_median"]) == (
        "0.00601", "4.0")
    assert (fl["budget_geometry_explained_pct"], fl["budget_nongeometric_leftover_pct"],
            fl["budget_leftover_over_noise"]) == ("1.82", "2.89", "46")
    assert (fl["budget_cv_total_pct"], fl["budget_cv_after_i_pct"],
            fl["budget_cv_after_ie_pct"], fl["budget_cv_after_iep_pct"],
            fl["budget_cv_after_backfit_pct"], fl["budget_cv_noise_pct"]) == (
        "3.414", "3.357", "3.118", "2.900", "2.890", "0.063")

    # never invented: not printed -> blank
    for field in ("n_images", "n_px", "chi2", "B0", "h"):
        assert fl[field] == ""
    assert st["systematic_floor_iof"] == "" and st["budget_cv_total_pct"] == ""
    assert rows["uniform"]["cv_rmse_pct"] == ""  # metrics table had no uniform row


def test_append_dedup_and_replace(nb_path: Path, tmp_path: Path):
    out = tmp_path / "res.csv"
    first = _run(nb_path, out)
    assert len(first) == 3
    assert len(_run(nb_path, out)) == 3                 # same key: skipped
    assert len(_run(nb_path, out, "flat0.01")) == 6     # new dark_cut: appended

    with out.open(newline="") as f:  # hand-edit a value, then --replace restores it
        rows = list(csv.DictReader(f))
        cols = list(rows[0])
    rows[0]["w"] = "EDITED"
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    assert _run(nb_path, out)[0]["w"] == "EDITED"
    after = _run(nb_path, out, "cos0.0156", "--replace")
    assert len(after) == 6 and "EDITED" not in {r["w"] for r in after}

    md = out.with_suffix(".md").read_text()
    assert "| hapke_region_60.ipynb | i<60, e<60 | cos0.0156 | case1 | floor |" in md
    assert "0.523913 ± 0.001721" in md


def test_notebook_is_not_modified(nb_path: Path, tmp_path: Path):
    before = nb_path.read_bytes()
    mtime = nb_path.stat().st_mtime_ns
    _run(nb_path, tmp_path / "res.csv")
    assert nb_path.read_bytes() == before and nb_path.stat().st_mtime_ns == mtime


def test_cube_guard_rejects_notebooks_on_other_cubes(nb_path: Path, tmp_path: Path):
    out = tmp_path / "res.csv"
    # fixture cube is ..._iqr_v2_provisional.parquet: not a nocut cube
    assert enr.main(["--notebooks", str(nb_path), "--dark-cut", "nocut", "--output", str(out),
                     "--cube-must-contain", "_nocut"]) == 1
    assert _read(out) == []
    assert enr.main(["--notebooks", str(nb_path), "--dark-cut", "cos0.0156",
                     "--output", str(out), "--cube-must-contain", "_provisional"]) == 0
    assert len(_read(out)) == 3


# results_df(results).loc["case2"] for a Case 2 fit (h free)
RESULTS_CASE2 = """\
                     cost  red_chi2  nfev  converged         w     w_err  w_edge  \\
weighting                                                                          
floor        5.100000e+02  1.010000     9       True  0.520000  0.001800   False   

                    g     g_err  g_edge  theta_bar  theta_bar_err  theta_bar_edge  \\
weighting                                                                           
floor       -0.290000  0.001500   False  23.500000       0.500000           False   

                   h     h_err  h_edge  
weighting                               
floor       0.061000  0.004000   False  
"""


def test_case2_h_column_is_harvested(tmp_path: Path):
    nb = new_notebook()
    nb.cells = [
        new_code_cell("print(p)", outputs=[_stream(f"{CUBE}\n")]),
        new_code_cell('results[("case2", "floor")] = run_multistart(m, W["floor"], b)\n'
                      'display(results_df(results).loc["case2"])',
                      outputs=[_stream("floor = 0.00590 I/F  (3.5% of median I/F)\n"),
                               _plain(RESULTS_CASE2)]),
    ]
    path = tmp_path / "hapke_region_60.ipynb"
    nbformat.write(nb, str(path))
    (row,) = _run(path, tmp_path / "res.csv")
    assert (row["case"], row["weighting"]) == ("case2", "floor")
    assert (row["h"], row["h_err"], row["h_edge"]) == ("0.061000", "0.004000", "False")
    assert (row["h_fitted"], row["B0_fitted"], row["B0"]) == ("True", "False", "")
    assert row["fitted_parameters"] == "w,g,theta_bar,h"
    assert row["systematic_floor_iof"] == "0.00590"
    assert "0.061000 ± 0.004000" in (tmp_path / "res.md").read_text()


# results_df(results) after Case 1 and Case 3: one table, NaN where a case did not fit
RESULTS_MIXED = """\
                         cost  red_chi2  nfev  converged         w     w_err  w_edge  \\
case  weighting                                                                        
case1 floor      5.219966e+02  1.029579     7       True  0.523094  0.001755   False   
case3 floor      5.201449e+02  1.027954    42       True  0.499157  0.033794   False   

                    g     g_err  g_edge  theta_bar  theta_bar_err  theta_bar_edge  \\
case  weighting                                                                     
case1 floor -0.289573  0.001496   False  24.334434       0.480996           False   
case3 floor -0.248710  0.039600   False  25.216879       0.635377           False   

                        h     h_err h_edge        B0    B0_err B0_edge  
case  weighting                                                          
case1 floor           NaN       NaN    NaN       NaN       NaN     NaN  
case3 floor      0.134265  0.095771  False  1.024341  0.304677   False  
"""


def test_nan_parameter_in_multicase_table_is_not_fitted(tmp_path: Path):
    nb = new_notebook()
    nb.cells = [
        new_code_cell("print(p)", outputs=[_stream(f"{CUBE}\n")]),
        new_code_cell("display(results_df(results))", outputs=[_plain(RESULTS_MIXED)]),
    ]
    path = tmp_path / "hapke_region_50.ipynb"
    nbformat.write(nb, str(path))
    rows = {r["case"]: r for r in _run(path, tmp_path / "res.csv")}
    c1, c3 = rows["case1"], rows["case3"]
    assert c1["fitted_parameters"] == "w,g,theta_bar"
    assert (c1["h_fitted"], c1["B0_fitted"]) == ("False", "False")
    assert all(c1[f] == "" for f in ("h", "h_err", "h_edge", "B0", "B0_err", "B0_edge"))
    assert c1["theta_bar"] == "24.334434"
    assert c3["fitted_parameters"] == "w,g,theta_bar,B0,h"
    assert (c3["B0"], c3["B0_err"], c3["h"], c3["h_err"]) == (
        "1.024341", "0.304677", "0.134265", "0.095771")


# phase_trend table (display(trend_tbl.round(4))): only frms is harvested
TREND_TABLE = """\
                     raw_slope  raw_slope_err  corr_slope  corr_slope_err  \\
case  weighting                                                             
case3 floor            -0.0021         0.0001     -0.0001             0.0   

                     raw_rel  corr_rel  corr_rel_err  reduction    frms  \\
case  weighting                                                           
case3 floor          -1.3976   -0.0660        0.0212    95.2786  3.4625   

                       red_chi2  n_masked  
case  weighting                            
case3 floor              1.0269        39  
"""


def test_phase_trend_frms_is_harvested(tmp_path: Path):
    nb = new_notebook()
    nb.cells = [
        new_code_cell("print(p)", outputs=[_stream(f"{CUBE}\n")]),
        new_code_cell("display(results_df(results))", outputs=[_plain(RESULTS_MIXED)]),
        new_code_cell("display(trend_tbl.round(4))", outputs=[_plain(TREND_TABLE)]),
    ]
    path = tmp_path / "hapke_region_50.ipynb"
    nbformat.write(nb, str(path))
    rows = {r["case"]: r for r in _run(path, tmp_path / "res.csv")}
    assert rows["case3"]["frms_pct"] == "3.4625"
    # its rounded red_chi2 must not replace results_df's value
    assert rows["case3"]["chi2_nu"] == "1.027954"
    assert rows["case1"]["frms_pct"] == ""
