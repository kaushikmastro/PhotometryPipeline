# Audit of notebooks/hapke_region_{50,60,70,80}.ipynb (v3 cubes, nocut), 2026-12-29

Read-only audit of the four notebooks as committed at `84df26b` (merge of PR #34; the
notebook files are byte-identical to `5e794c3`). Nothing was executed or edited. Cell
numbers are 0-based positions in the `.ipynb` (markdown cells counted); "exec" is the
saved execution count. Values quoted are the saved outputs.

The fits themselves were checked separately: `results/hapke_case_regions_v3_refit_validation.csv`
(`scripts/analysis/refit_hapke_regions.py`, src `84df26b`, jobs 27154054-56 and 27154068)
refits all 48 from the v3 cubes and agrees with every printed value it can be compared with (largest
parameter difference 0.0006 sigma; every printed error, chi2_nu, cost, CV-RMSE, fRMS and floor
within half a unit of the last printed digit; the same parameters at a limit). The notebooks
print CV-RMSE only for case1 (`metrics_df`) and for the floor fits (budget total); the
refit's other CV-RMSE values have nothing to compare with.

## 1. Code differences between regions beyond the cube path

Cell 3 differs only in the cube name. Otherwise:

| difference | 50 | 60 | 70 | 80 |
|---|---|---|---|---|
| case1 `plot_phase_trend("case1","floor")` | cell 19 | absent | absent | cell 20 |
| case1 `plot_param_correlation("case1","floor")` | cell 21 | absent | absent | cell 22 |
| stray `""" """` line in the case2 floor cell | no (cell 27) | yes (cell 25) | yes (cell 25) | no (cell 28) |
| markdown "## Case 1" | absent | absent | absent | cell 8 |
| case3 heading | cell 37 "Case 3: Fit all parameters (B0, h, w, g, theta_bar)" | cell 35 same | cell 35 same | cell 38 "## Case 3" |
| trailing empty code cells | 50-52 | 48-51 | 48 | 51-52 |

None of these changes a fit or a printed number (the refit uses one procedure for all four
regions and reproduces all of them).

## 2. Execution order, unrun cells, stale outputs, wrong titles and text

**Order.**
- Region 50: cell 0 exec None, but with an output (node c026); cells 1 and 2 both exec 2;
  cells 14 (exec 25), 15 (exec 26) and 23 (exec 24) were re-run after cell 22 (exec 22) and
  before cell 25 (exec 27, case2 loop); exec 23 is missing. They are the case1 heterogeneity
  check, phase-curve plot and residual budget, all on `("case1","floor")`, re-run while
  `W["floor"]` was still case1's floor, so their outputs are for the right fit.
- Region 60: cells 0-34 in order (exec 60-94; 83 missing between cells 23 and 24). **Cells
  36-47 (the whole case3 section) have exec None**, cells 37-47 with saved outputs, cell 36
  (the case3 loop) without. Cell 37 (`results_df` after the case3 loop) already shows the
  final case3 floor fit (cost 8.124064e+02, chi2_nu 0.993769; in the other regions this
  cell shows the stale fit, see 3.). So the case3 outputs come from a run the notebook
  cannot document. They agree with the refit to print precision.
- Region 70: cells 0-47 in order (exec 1-46); cell 48 empty, not run.
- Region 80: cells 0-50 in order (exec 2-49); cells 51-52 empty, not run.

**Wrong titles and text (all four notebooks).**
- Cell 4: plot title "Real Phase Curve of ... Cubes region: incidence < 80°, emission < 80°"
  in every notebook; correct only for region 80 (regions 50/60/70 are < 50/60/70°).
- Heterogeneity check (cell 14 in 50/60/70, cell 15 in 80): the text "(metrics table:
  7.7385%)" is an old constant; the same line prints CV_other = 3.1758 / 3.8648 / 4.1214 /
  4.6674 %.
- "Observed vs Predicted I/F Reflectance Case1" (cell 12; cell 13 in 80) plots `model_case1`,
  which cell 11 set to the **statistical** fit `r1`, not the floor fit the section reports.
- Case2 and case3 "Observed vs Predicted" plots (region 50 cells 28 and 40, 60/70 cells 26
  and 38, 80 cells 29 and 41) plot `model_case2` / `model_case3` after that object was passed
  to `run_multistart`. `LeastSquaresFitter.fit` restores the model's parameters on exit
  (`src/photometry/fitting/least_sq.py:136-137`), so those models hold the **last random
  start guess (start 100), not a fit** (for case3 the guess of the loop's last weighting).
  The case3 plot cell also runs before the case3 floor cell.
- `CASE_LABEL` in `notebooks/hapke_helpers.py` calls case3 "B0 free" and has a "case4 (B0, h
  free)"; the notebooks' case3 fits all five (w, g, theta_bar, h, B0), i.e. Li et al. (2013)
  disk-resolved Case 3 (their Table 2; their Table 3 cases are disk-integrated). `CASE_LABEL` is not used by any helper, so no plot shows it.
- `fitting_cases["case3"] = {"h": 0.054}` in the helpers marks h fixed for case3, but every
  helper calls `m.parameters.update(res.fitted_parameters)` afterwards, which puts the fitted
  h (and B0) back. The diagnostics are therefore for the fitted values (confirmed: the refit's
  CV-RMSE with all five fitted equals the printed budget total). One visible exception:
  `plot_phase_curve` (`notebooks/hapke_helpers.py:389-391`) appends "(fixed: h = 0.054)" to the
  case3 figure text, next to the fitted h (region 50 cell 42, 60 and 70 cell 40, 80 cell 43).

## 3. `W["floor"]` overwritten per case

`W["floor"]` is set in each case's floor cell (case1/2/3: region 50 cells 11/27/41, 60 and 70 cells 11/25/39, 80 cells 12/28/42).
The case2 and case3 loops (`for name, w in W.items()`; region 50 cells 25 and 38, 60/70 cells
23 and 36, 80 cells 26 and 39) iterate `W`, which already holds the previous case's "floor",
so each first fits case2/case3 "floor" with the **previous case's floor**. The floor cell then
refits it with the case's own floor and overwrites `results[(case,"floor")]`.

- Stale fits displayed: the `results_df` cell right after the loop shows them. Region 50
  cell 26 (case2: cost 4.875886e+02, chi2_nu 0.958876, nfev 30) and cell 39 (case3: chi2_nu
  0.990561); region 60 cell 24 (case2: chi2_nu 0.964734); region 70 cell 24 (case2: 0.968687)
  and cell 37 (case3: 0.992829); region 80 cell 27 (case2: 0.984082) and cell 40 (case3:
  1.004559). Region 60 case3 (cell 37) shows the final fit (see 2.).
- Every later output (floor-cell tables, metrics, trend, budget, heterogeneity, correlation,
  corner) reads `results[...]`, which holds the refit, and the helpers do not use `W`
  (`fit_metrics` assigns `wts = W[wname].values` and never uses it). Every
  `residual_budget`/`heterogeneity_test` call ran after its case's floor cell. **No output
  other than those stale `results_df` displays uses a wrong floor.**
- The harvester keeps the last printed value and warns about each disagreement (region 50:
  case2 and case3 floor; 60: case2; 70: case2, case3; 80: case2, case3). The kept values equal
  the refit.

## 4. Bounds: notebook vs model

The notebooks' `bounds_case1/2/3` (w 0.3-0.6, g -0.4 to -0.2, theta_bar 1-30, h 0.01-0.15,
B0 0.1-2.5) are used only by `run_multistart` to draw the 100 start points. The fit is bounded
by `HapkeModel.parameter_bounds()`: w 0-1, g -1 to 1, theta_bar 0-60, B0 0-2.0, h 0.001-1.0;
`LeastSquaresFitter` clips each start into those bounds. So:

- B0 = 2.000000 in region 50 case3 floor and uniform is the **model's** upper bound (edge
  True, error NaN); starts drawn between 2.0 and 2.5 are clipped to 2.0. No other v3 fit has a
  parameter at a limit (case3 B0 elsewhere 1.21-1.85).
- Fitted values outside the notebook's start box (allowed, not at a limit): region 50 case3
  floor/uniform g = -0.155, h = 0.186; region 60 case3 floor/uniform g = -0.194.

## 5. `hapke.py` from `.tmp/hapke_wt`

Cell 1 puts `/home/kaushim07/photometry_mcmc_env/.tmp/hapke_wt/src` first on `sys.path`, so
the whole `photometry` package (not only `hapke.py`) is imported from that worktree
(`.tmp/hapke_wt`, at `13a2955`, clean). Its `src/photometry/models/hapke.py` has the same
sha256 as main's (`2916c89f...`), `diff -rq -x __pycache__` of `src/photometry` against main
shows no difference, and `git diff 13a2955 origin/main -- src/photometry` is empty: identical
to main. The helpers are `%run` from the main checkout's `notebooks/hapke_helpers.py`.

## Other

- `metrics_df` (cell 13; 14 in 80) runs only in the case1 section, so the CSV has
  `cv_rmse_pct`, `cv_trend_pct`, `cv_other_pct`, BIC and slopes for case1 only; case2/3 have
  CV-RMSE as `budget_cv_total_pct` (same formula) and fRMS from the trend tables.
