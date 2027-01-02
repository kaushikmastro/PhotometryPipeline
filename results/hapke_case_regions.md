# Hapke fit results by region

Generated from `hapke_case_regions.csv` by `scripts/analysis/extract_notebook_results.py`;
do not edit by hand. Values are copied verbatim from the notebooks' saved
outputs; a blank cell means the notebook did not print that value. B0/h
"not fitted" means they were held fixed, but their values were not printed.
Uncertainties are 1σ from `LeastSquaresFitter` (covariance scaled by χ²ν).
The CSV also has slopes, bias, BIC, the full CV budget and provenance
(notebook sha256 and commit, Hapke module path, cube path).

Geometry = the product the golden cube was built from (from the cube file name):
`v3_grv221108` is the current Survey geometry; `v2` is superseded (misregistered
by ~12 km, see CLAUDE.md "Survey v3") and kept for comparison only. Shape = the DSK it
was traced with (also from the cube name): icq0256 is the production mesh.

Cases (by the fitted parameters): case1 fits w, g, θ̄ with B0, h fixed; case2 also
fits h; case3 fits all five (w, g, θ̄, B0, h), i.e. Li et al. (2013) disk-resolved Case 3
(their Table 2; the four cases of their Table 3 are disk-integrated fits).

**⚠ at limit**: the fitter reports the parameter on a bound (`*_edge` True); its
error is then not defined (blank or NaN). The bounds applied are
`HapkeModel.parameter_bounds()` (as of 2026-12-29: w 0-1, g -1-1, θ̄ 0-60°,
B0 0-2, h 0.001-1); the notebooks' `bounds_case*` only draw the 100 start points
of `run_multistart`, and starts outside the model bounds are clipped into them.
Rows with a parameter at a limit: 2: v3_grv221108 icq0256 i<50, e<50 case3 floor (B0); v3_grv221108 icq0256 i<50, e<50 case3 uniform (B0).

## Geometry v3_grv221108, shape icq0256: current

### Fit parameters

| notebook | region | dark cut | case | weighting | free parameters | cube | n_bins | w | g | θ̄ (°) | B0 | h | χ²ν | converged | at limit |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| hapke_region_50.ipynb | i<50, e<50 | nocut | case1 | floor | w, g, θ̄ (B0, h fixed) | survey_binned_icq0256_i50_e50_grv221108_v3_nocut.parquet | 1021 | 0.545006 ± 0.001720 | -0.276429 ± 0.001459 | 24.880132 ± 0.427854 | not fitted | not fitted | 1.021446 | True |  |
| hapke_region_50.ipynb | i<50, e<50 | nocut | case1 | robust_binned | w, g, θ̄ (B0, h fixed) | survey_binned_icq0256_i50_e50_grv221108_v3_nocut.parquet | 1021 | 0.551408 ± 0.001413 | -0.271683 ± 0.001303 | 24.812179 ± 0.378823 | not fitted | not fitted | 16561.465005 | True |  |
| hapke_region_50.ipynb | i<50, e<50 | nocut | case1 | statistical | w, g, θ̄ (B0, h fixed) | survey_binned_icq0256_i50_e50_grv221108_v3_nocut.parquet | 1021 | 0.550664 ± 0.001460 | -0.272305 ± 0.001327 | 24.968574 ± 0.386741 | not fitted | not fitted | 27469.904356 | True |  |
| hapke_region_50.ipynb | i<50, e<50 | nocut | case1 | uniform | w, g, θ̄ (B0, h fixed) | survey_binned_icq0256_i50_e50_grv221108_v3_nocut.parquet | 1021 | 0.545006 ± 0.001721 | -0.276420 ± 0.001460 | 24.878304 ± 0.428093 | not fitted | not fitted | 0.000030 | True |  |
| hapke_region_50.ipynb | i<50, e<50 | nocut | case2 | floor | w, g, θ̄, h (B0 fixed) | survey_binned_icq0256_i50_e50_grv221108_v3_nocut.parquet | 1021 | 0.532832 ± 0.010926 | -0.242163 ± 0.013002 | 25.883814 ± 0.403861 | not fitted | 0.097755 ± 0.039551 | 1.037482 | True |  |
| hapke_region_50.ipynb | i<50, e<50 | nocut | case2 | robust_binned | w, g, θ̄, h (B0 fixed) | survey_binned_icq0256_i50_e50_grv221108_v3_nocut.parquet | 1021 | 0.540892 ± 0.013583 | -0.243503 ± 0.020806 | 25.720975 ± 0.458725 | not fitted | 0.086577 ± 0.051742 | 15866.960119 | True |  |
| hapke_region_50.ipynb | i<50, e<50 | nocut | case2 | statistical | w, g, θ̄, h (B0 fixed) | survey_binned_icq0256_i50_e50_grv221108_v3_nocut.parquet | 1021 | 0.539934 ± 0.015172 | -0.243000 ± 0.022646 | 25.927747 ± 0.469779 | not fitted | 0.088533 ± 0.057866 | 26122.433884 | True |  |
| hapke_region_50.ipynb | i<50, e<50 | nocut | case2 | uniform | w, g, θ̄, h (B0 fixed) | survey_binned_icq0256_i50_e50_grv221108_v3_nocut.parquet | 1021 | 0.532804 ± 0.010874 | -0.242111 ± 0.012906 | 25.882900 ± 0.403769 | not fitted | 0.097873 ± 0.039342 | 0.000029 | True |  |
| hapke_region_50.ipynb | i<50, e<50 | nocut | case3 | floor | all five free = Li et al. 2013 disk-resolved Case 3 (Table 2) | survey_binned_icq0256_i50_e50_grv221108_v3_nocut.parquet | 1021 | 0.484403 ± 0.049027 | -0.155392 ± 0.046059 | 27.895739 ± 0.616658 | 2.000000 ± NaN ⚠ at limit | 0.186388 ± 0.069156 | 1.006216 | True | B0 |
| hapke_region_50.ipynb | i<50, e<50 | nocut | case3 | robust_binned | all five free = Li et al. 2013 disk-resolved Case 3 (Table 2) | survey_binned_icq0256_i50_e50_grv221108_v3_nocut.parquet | 1021 | 0.549636 ± 0.007488 | -0.238735 ± 0.013640 | 26.509647 ± 0.412105 | 1.726921 ± 0.602406 | 0.041373 ± 0.030304 | 15383.648491 | True |  |
| hapke_region_50.ipynb | i<50, e<50 | nocut | case3 | statistical | all five free = Li et al. 2013 disk-resolved Case 3 (Table 2) | survey_binned_icq0256_i50_e50_grv221108_v3_nocut.parquet | 1021 | 0.545491 ± 0.009429 | -0.228215 ± 0.016043 | 27.014603 ± 0.424867 | 1.587736 ± 0.289713 | 0.056921 ± 0.033097 | 25104.188555 | True |  |
| hapke_region_50.ipynb | i<50, e<50 | nocut | case3 | uniform | all five free = Li et al. 2013 disk-resolved Case 3 (Table 2) | survey_binned_icq0256_i50_e50_grv221108_v3_nocut.parquet | 1021 | 0.484261 ± 0.049155 | -0.155369 ± 0.046121 | 27.891943 ± 0.617382 | 2.000000 ± NaN ⚠ at limit | 0.186716 ± 0.069282 | 0.000027 | True | B0 |
| hapke_region_60.ipynb | i<60, e<60 | nocut | case1 | floor | w, g, θ̄ (B0, h fixed) | survey_binned_icq0256_i60_e60_grv221108_v3_nocut.parquet | 1640 | 0.542152 ± 0.001333 | -0.276178 ± 0.001185 | 23.483163 ± 0.279384 | not fitted | not fitted | 1.008267 | True |  |
| hapke_region_60.ipynb | i<60, e<60 | nocut | case1 | robust_binned | w, g, θ̄ (B0, h fixed) | survey_binned_icq0256_i60_e60_grv221108_v3_nocut.parquet | 1640 | 0.549827 ± 0.001069 | -0.271875 ± 0.001043 | 24.012090 ± 0.243640 | not fitted | not fitted | 17579.246089 | True |  |
| hapke_region_60.ipynb | i<60, e<60 | nocut | case1 | statistical | w, g, θ̄ (B0, h fixed) | survey_binned_icq0256_i60_e60_grv221108_v3_nocut.parquet | 1640 | 0.549270 ± 0.001107 | -0.272292 ± 0.001056 | 24.229560 ± 0.251033 | not fitted | not fitted | 28556.167202 | True |  |
| hapke_region_60.ipynb | i<60, e<60 | nocut | case1 | uniform | w, g, θ̄ (B0, h fixed) | survey_binned_icq0256_i60_e60_grv221108_v3_nocut.parquet | 1640 | 0.542174 ± 0.001335 | -0.276136 ± 0.001187 | 23.484410 ± 0.279722 | not fitted | not fitted | 0.000037 | True |  |
| hapke_region_60.ipynb | i<60, e<60 | nocut | case2 | floor | w, g, θ̄, h (B0 fixed) | survey_binned_icq0256_i60_e60_grv221108_v3_nocut.parquet | 1640 | 0.530014 ± 0.012584 | -0.245087 ± 0.016887 | 24.204284 ± 0.318883 | not fitted | 0.092390 ± 0.046774 | 1.016031 | True |  |
| hapke_region_60.ipynb | i<60, e<60 | nocut | case2 | robust_binned | w, g, θ̄, h (B0 fixed) | survey_binned_icq0256_i60_e60_grv221108_v3_nocut.parquet | 1640 | 0.539533 ± 0.009169 | -0.246522 ± 0.014654 | 24.647544 ± 0.309133 | not fitted | 0.081964 ± 0.034382 | 17083.219460 | True |  |
| hapke_region_60.ipynb | i<60, e<60 | nocut | case2 | statistical | w, g, θ̄, h (B0 fixed) | survey_binned_icq0256_i60_e60_grv221108_v3_nocut.parquet | 1640 | 0.538413 ± 0.011081 | -0.245302 ± 0.017062 | 24.924107 ± 0.328518 | not fitted | 0.085132 ± 0.041795 | 27552.747453 | True |  |
| hapke_region_60.ipynb | i<60, e<60 | nocut | case2 | uniform | w, g, θ̄, h (B0 fixed) | survey_binned_icq0256_i60_e60_grv221108_v3_nocut.parquet | 1640 | 0.530018 ± 0.012552 | -0.245002 ± 0.016818 | 24.206579 ± 0.318575 | not fitted | 0.092484 ± 0.046651 | 0.000035 | True |  |
| hapke_region_60.ipynb | i<60, e<60 | nocut | case3 | floor | all five free = Li et al. 2013 disk-resolved Case 3 (Table 2) | survey_binned_icq0256_i60_e60_grv221108_v3_nocut.parquet | 1640 | 0.508207 ± 0.024831 | -0.194289 ± 0.029657 | 25.342471 ± 0.426447 | 1.568460 ± 0.281376 | 0.133639 ± 0.050566 | 0.993769 | True |  |
| hapke_region_60.ipynb | i<60, e<60 | nocut | case3 | robust_binned | all five free = Li et al. 2013 disk-resolved Case 3 (Table 2) | survey_binned_icq0256_i60_e60_grv221108_v3_nocut.parquet | 1640 | 0.547606 ± 0.006060 | -0.246513 ± 0.010981 | 25.048173 ± 0.285780 | 1.853156 ± 0.803499 | 0.033936 ± 0.026194 | 16723.392835 | True |  |
| hapke_region_60.ipynb | i<60, e<60 | nocut | case3 | statistical | all five free = Li et al. 2013 disk-resolved Case 3 (Table 2) | survey_binned_icq0256_i60_e60_grv221108_v3_nocut.parquet | 1640 | 0.544098 ± 0.007330 | -0.237520 ± 0.012560 | 25.539120 ± 0.298571 | 1.651363 ± 0.406026 | 0.047161 ± 0.027847 | 26793.382571 | True |  |
| hapke_region_60.ipynb | i<60, e<60 | nocut | case3 | uniform | all five free = Li et al. 2013 disk-resolved Case 3 (Table 2) | survey_binned_icq0256_i60_e60_grv221108_v3_nocut.parquet | 1640 | 0.508375 ± 0.024827 | -0.194602 ± 0.029676 | 25.336416 ± 0.427010 | 1.563107 ± 0.280676 | 0.133581 ± 0.050732 | 0.000034 | True |  |
| hapke_region_70.ipynb | i<70, e<70 | nocut | case1 | floor | w, g, θ̄ (B0, h fixed) | survey_binned_icq0256_i70_e70_grv221108_v3_nocut.parquet | 2365 | 0.540439 ± 0.001036 | -0.276993 ± 0.000925 | 23.181049 ± 0.193370 | not fitted | not fitted | 1.008554 | True |  |
| hapke_region_70.ipynb | i<70, e<70 | nocut | case1 | robust_binned | w, g, θ̄ (B0, h fixed) | survey_binned_icq0256_i70_e70_grv221108_v3_nocut.parquet | 2365 | 0.550272 ± 0.000894 | -0.271164 ± 0.000874 | 24.186064 ± 0.186068 | not fitted | not fitted | 15553.640177 | True |  |
| hapke_region_70.ipynb | i<70, e<70 | nocut | case1 | statistical | w, g, θ̄ (B0, h fixed) | survey_binned_icq0256_i70_e70_grv221108_v3_nocut.parquet | 2365 | 0.549166 ± 0.000917 | -0.272143 ± 0.000878 | 24.284871 ± 0.192401 | not fitted | not fitted | 24931.573923 | True |  |
| hapke_region_70.ipynb | i<70, e<70 | nocut | case1 | uniform | w, g, θ̄ (B0, h fixed) | survey_binned_icq0256_i70_e70_grv221108_v3_nocut.parquet | 2365 | 0.540450 ± 0.001037 | -0.276962 ± 0.000926 | 23.180579 ± 0.193569 | not fitted | not fitted | 0.000035 | True |  |
| hapke_region_70.ipynb | i<70, e<70 | nocut | case2 | floor | w, g, θ̄, h (B0 fixed) | survey_binned_icq0256_i70_e70_grv221108_v3_nocut.parquet | 2365 | 0.527447 ± 0.011505 | -0.247288 ± 0.015616 | 23.721234 ± 0.253637 | not fitted | 0.091482 ± 0.042734 | 1.014693 | True |  |
| hapke_region_70.ipynb | i<70, e<70 | nocut | case2 | robust_binned | w, g, θ̄, h (B0 fixed) | survey_binned_icq0256_i70_e70_grv221108_v3_nocut.parquet | 2365 | 0.539374 ± 0.008539 | -0.245749 ± 0.013350 | 24.740412 ± 0.249623 | not fitted | 0.082972 ± 0.031912 | 15115.257261 | True |  |
| hapke_region_70.ipynb | i<70, e<70 | nocut | case2 | statistical | w, g, θ̄, h (B0 fixed) | survey_binned_icq0256_i70_e70_grv221108_v3_nocut.parquet | 2365 | 0.537741 ± 0.010012 | -0.245412 ± 0.015167 | 24.884193 ± 0.266204 | not fitted | 0.085605 ± 0.037571 | 24084.364129 | True |  |
| hapke_region_70.ipynb | i<70, e<70 | nocut | case2 | uniform | w, g, θ̄, h (B0 fixed) | survey_binned_icq0256_i70_e70_grv221108_v3_nocut.parquet | 2365 | 0.527445 ± 0.011484 | -0.247225 ± 0.015573 | 23.721391 ± 0.253416 | not fitted | 0.091549 ± 0.042660 | 0.000034 | True |  |
| hapke_region_70.ipynb | i<70, e<70 | nocut | case3 | floor | all five free = Li et al. 2013 disk-resolved Case 3 (Table 2) | survey_binned_icq0256_i70_e70_grv221108_v3_nocut.parquet | 2365 | 0.510251 ± 0.018475 | -0.208874 ± 0.022931 | 24.409229 ± 0.318434 | 1.459056 ± 0.177143 | 0.120432 ± 0.041890 | 0.995939 | True |  |
| hapke_region_70.ipynb | i<70, e<70 | nocut | case3 | robust_binned | all five free = Li et al. 2013 disk-resolved Case 3 (Table 2) | survey_binned_icq0256_i70_e70_grv221108_v3_nocut.parquet | 2365 | 0.545667 ± 0.005941 | -0.242963 ± 0.010268 | 25.099326 ± 0.227826 | 1.756860 ± 0.545628 | 0.039313 ± 0.024203 | 14784.554946 | True |  |
| hapke_region_70.ipynb | i<70, e<70 | nocut | case3 | statistical | all five free = Li et al. 2013 disk-resolved Case 3 (Table 2) | survey_binned_icq0256_i70_e70_grv221108_v3_nocut.parquet | 2365 | 0.541546 ± 0.006995 | -0.235775 ± 0.011494 | 25.403751 ± 0.239184 | 1.626875 ± 0.306931 | 0.051042 ± 0.025416 | 23421.795280 | True |  |
| hapke_region_70.ipynb | i<70, e<70 | nocut | case3 | uniform | all five free = Li et al. 2013 disk-resolved Case 3 (Table 2) | survey_binned_icq0256_i70_e70_grv221108_v3_nocut.parquet | 2365 | 0.510372 ± 0.018475 | -0.209116 ± 0.022945 | 24.404090 ± 0.318784 | 1.454691 ± 0.176793 | 0.120416 ± 0.042014 | 0.000033 | True |  |
| hapke_region_80.ipynb | i<80, e<80 | nocut | case1 | floor | w, g, θ̄ (B0, h fixed) | survey_binned_icq0256_i80_e80_grv221108_v3_nocut.parquet | 3171 | 0.535336 ± 0.000874 | -0.281377 ± 0.000785 | 22.591398 ± 0.155067 | not fitted | not fitted | 1.005973 | True |  |
| hapke_region_80.ipynb | i<80, e<80 | nocut | case1 | robust_binned | w, g, θ̄ (B0, h fixed) | survey_binned_icq0256_i80_e80_grv221108_v3_nocut.parquet | 3171 | 0.549735 ± 0.000801 | -0.271799 ± 0.000780 | 24.356614 ± 0.161495 | not fitted | not fitted | 13882.277262 | True |  |
| hapke_region_80.ipynb | i<80, e<80 | nocut | case1 | statistical | w, g, θ̄ (B0, h fixed) | survey_binned_icq0256_i80_e80_grv221108_v3_nocut.parquet | 3171 | 0.548247 ± 0.000807 | -0.273189 ± 0.000772 | 24.346578 ± 0.165063 | not fitted | not fitted | 21624.945756 | True |  |
| hapke_region_80.ipynb | i<80, e<80 | nocut | case1 | uniform | w, g, θ̄ (B0, h fixed) | survey_binned_icq0256_i80_e80_grv221108_v3_nocut.parquet | 3171 | 0.535333 ± 0.000875 | -0.281357 ± 0.000785 | 22.588052 ± 0.155186 | not fitted | not fitted | 0.000038 | True |  |
| hapke_region_80.ipynb | i<80, e<80 | nocut | case2 | floor | w, g, θ̄, h (B0 fixed) | survey_binned_icq0256_i80_e80_grv221108_v3_nocut.parquet | 3171 | 0.522614 ± 0.011512 | -0.254704 ± 0.016279 | 22.982706 ± 0.237909 | not fitted | 0.086285 ± 0.041759 | 1.009917 | True |  |
| hapke_region_80.ipynb | i<80, e<80 | nocut | case2 | robust_binned | w, g, θ̄, h (B0 fixed) | survey_binned_icq0256_i80_e80_grv221108_v3_nocut.parquet | 3171 | 0.538884 ± 0.007317 | -0.247209 ± 0.011505 | 24.850906 ± 0.215922 | not fitted | 0.081686 ± 0.027117 | 13543.847895 | True |  |
| hapke_region_80.ipynb | i<80, e<80 | nocut | case2 | statistical | w, g, θ̄, h (B0 fixed) | survey_binned_icq0256_i80_e80_grv221108_v3_nocut.parquet | 3171 | 0.536888 ± 0.008333 | -0.247464 ± 0.012737 | 24.877095 ± 0.227121 | not fitted | 0.083976 ± 0.030974 | 20998.998793 | True |  |
| hapke_region_80.ipynb | i<80, e<80 | nocut | case2 | uniform | w, g, θ̄, h (B0 fixed) | survey_binned_icq0256_i80_e80_grv221108_v3_nocut.parquet | 3171 | 0.522610 ± 0.011517 | -0.254675 ± 0.016284 | 22.979448 ± 0.238068 | not fitted | 0.086296 ± 0.041778 | 0.000037 | True |  |
| hapke_region_80.ipynb | i<80, e<80 | nocut | case3 | floor | all five free = Li et al. 2013 disk-resolved Case 3 (Table 2) | survey_binned_icq0256_i80_e80_grv221108_v3_nocut.parquet | 3171 | 0.518047 ± 0.011979 | -0.241989 ± 0.016561 | 23.171001 ± 0.239508 | 1.216835 ± 0.046918 | 0.089020 ± 0.036784 | 0.993864 | True |  |
| hapke_region_80.ipynb | i<80, e<80 | nocut | case3 | robust_binned | all five free = Li et al. 2013 disk-resolved Case 3 (Table 2) | survey_binned_icq0256_i80_e80_grv221108_v3_nocut.parquet | 3171 | 0.545466 ± 0.005116 | -0.246155 ± 0.008904 | 25.115443 ± 0.197074 | 1.851418 ± 0.614144 | 0.035287 ± 0.021330 | 13276.512746 | True |  |
| hapke_region_80.ipynb | i<80, e<80 | nocut | case3 | statistical | all five free = Li et al. 2013 disk-resolved Case 3 (Table 2) | survey_binned_icq0256_i80_e80_grv221108_v3_nocut.parquet | 3171 | 0.541703 ± 0.005749 | -0.241815 ± 0.009608 | 25.238016 ± 0.203558 | 1.686172 ± 0.371233 | 0.044566 ± 0.021992 | 20513.964156 | True |  |
| hapke_region_80.ipynb | i<80, e<80 | nocut | case3 | uniform | all five free = Li et al. 2013 disk-resolved Case 3 (Table 2) | survey_binned_icq0256_i80_e80_grv221108_v3_nocut.parquet | 3171 | 0.518109 ± 0.011982 | -0.242152 ± 0.016571 | 23.165079 ± 0.239735 | 1.213644 ± 0.046853 | 0.089029 ± 0.036886 | 0.000037 | True |  |

### Fit quality, systematic floor and residual budget

| notebook | region | dark cut | case | weighting | CV-RMSE % | budget: CV-RMSE % | fRMS % | CV_trend % | CV_other % | floor (I/F) | floor % median | budget: geometry % | budget: leftover % | leftover / noise | noise of bin means % |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| hapke_region_50.ipynb | i<50, e<50 | nocut | case1 | floor | 3.2290 | 3.229 | 3.4485 | 0.5835 | 3.1758 | 0.00545 | 3.2 | 2.25 | 2.31 | 44 | 0.053 |
| hapke_region_50.ipynb | i<50, e<50 | nocut | case1 | robust_binned | 3.3596 |  | 3.4802 | 0.9317 | 3.2278 |  |  |  |  |  |  |
| hapke_region_50.ipynb | i<50, e<50 | nocut | case1 | statistical | 3.3151 |  | 3.4480 | 0.8217 | 3.2117 |  |  |  |  |  |  |
| hapke_region_50.ipynb | i<50, e<50 | nocut | case1 | uniform | 3.2290 |  | 3.4481 | 0.5831 | 3.1759 |  |  |  |  |  |  |
| hapke_region_50.ipynb | i<50, e<50 | nocut | case2 | floor |  | 3.127 | 3.3597 |  |  | 0.00524 | 3.1 | 2.11 | 2.31 | 44 | 0.053 |
| hapke_region_50.ipynb | i<50, e<50 | nocut | case2 | robust_binned |  |  | 3.4106 |  |  |  |  |  |  |  |  |
| hapke_region_50.ipynb | i<50, e<50 | nocut | case2 | statistical |  |  | 3.3825 |  |  |  |  |  |  |  |  |
| hapke_region_50.ipynb | i<50, e<50 | nocut | case2 | uniform |  |  | 3.3594 |  |  |  |  |  |  |  |  |
| hapke_region_50.ipynb | i<50, e<50 | nocut | case3 | floor |  | 3.055 | 3.2961 |  |  | 0.00520 | 3.1 | 1.95 | 2.35 | 45 | 0.053 |
| hapke_region_50.ipynb | i<50, e<50 | nocut | case3 | robust_binned |  |  | 3.4021 |  |  |  |  |  |  |  |  |
| hapke_region_50.ipynb | i<50, e<50 | nocut | case3 | statistical |  |  | 3.3685 |  |  |  |  |  |  |  |  |
| hapke_region_50.ipynb | i<50, e<50 | nocut | case3 | uniform |  |  | 3.2961 |  |  |  |  |  |  |  |  |
| hapke_region_60.ipynb | i<60, e<60 | nocut | case1 | floor | 3.9170 | 3.917 | 4.5091 | 0.6377 | 3.8648 | 0.00604 | 3.9 | 2.70 | 2.84 | 40 | 0.071 |
| hapke_region_60.ipynb | i<60, e<60 | nocut | case1 | robust_binned | 4.0485 |  | 4.5265 | 1.1229 | 3.8897 |  |  |  |  |  |  |
| hapke_region_60.ipynb | i<60, e<60 | nocut | case1 | statistical | 4.0009 |  | 4.5327 | 0.9981 | 3.8744 |  |  |  |  |  |  |
| hapke_region_60.ipynb | i<60, e<60 | nocut | case1 | uniform | 3.9170 |  | 4.5082 | 0.6375 | 3.8648 |  |  |  |  |  |  |
| hapke_region_60.ipynb | i<60, e<60 | nocut | case2 | floor |  | 3.831 | 4.4355 |  |  | 0.00589 | 3.8 | 2.56 | 2.85 | 40 | 0.071 |
| hapke_region_60.ipynb | i<60, e<60 | nocut | case2 | robust_binned |  |  | 4.4869 |  |  |  |  |  |  |  |  |
| hapke_region_60.ipynb | i<60, e<60 | nocut | case2 | statistical |  |  | 4.4988 |  |  |  |  |  |  |  |  |
| hapke_region_60.ipynb | i<60, e<60 | nocut | case2 | uniform |  |  | 4.4346 |  |  |  |  |  |  |  |  |
| hapke_region_60.ipynb | i<60, e<60 | nocut | case3 | floor |  | 3.779 | 4.3609 |  |  | 0.00587 | 3.8 | 2.41 | 2.92 | 41 | 0.071 |
| hapke_region_60.ipynb | i<60, e<60 | nocut | case3 | robust_binned |  |  | 4.4678 |  |  |  |  |  |  |  |  |
| hapke_region_60.ipynb | i<60, e<60 | nocut | case3 | statistical |  |  | 4.4779 |  |  |  |  |  |  |  |  |
| hapke_region_60.ipynb | i<60, e<60 | nocut | case3 | uniform |  |  | 4.3609 |  |  |  |  |  |  |  |  |
| hapke_region_70.ipynb | i<70, e<70 | nocut | case1 | floor | 4.1635 | 4.163 | 4.6646 | 0.5899 | 4.1214 | 0.00589 | 4.3 | 2.71 | 3.16 | 42 | 0.075 |
| hapke_region_70.ipynb | i<70, e<70 | nocut | case1 | robust_binned | 4.3011 |  | 4.6929 | 1.1621 | 4.1411 |  |  |  |  |  |  |
| hapke_region_70.ipynb | i<70, e<70 | nocut | case1 | statistical | 4.2552 |  | 4.7134 | 1.0284 | 4.1291 |  |  |  |  |  |  |
| hapke_region_70.ipynb | i<70, e<70 | nocut | case1 | uniform | 4.1635 |  | 4.6636 | 0.5897 | 4.1215 |  |  |  |  |  |  |
| hapke_region_70.ipynb | i<70, e<70 | nocut | case2 | floor |  | 4.080 | 4.5781 |  |  | 0.00575 | 4.2 | 2.55 | 3.18 | 42 | 0.075 |
| hapke_region_70.ipynb | i<70, e<70 | nocut | case2 | robust_binned |  |  | 4.6518 |  |  |  |  |  |  |  |  |
| hapke_region_70.ipynb | i<70, e<70 | nocut | case2 | statistical |  |  | 4.6768 |  |  |  |  |  |  |  |  |
| hapke_region_70.ipynb | i<70, e<70 | nocut | case2 | uniform |  |  | 4.5771 |  |  |  |  |  |  |  |  |
| hapke_region_70.ipynb | i<70, e<70 | nocut | case3 | floor |  | 4.036 | 4.4842 |  |  | 0.00574 | 4.1 | 2.39 | 3.25 | 43 | 0.075 |
| hapke_region_70.ipynb | i<70, e<70 | nocut | case3 | robust_binned |  |  | 4.6207 |  |  |  |  |  |  |  |  |
| hapke_region_70.ipynb | i<70, e<70 | nocut | case3 | statistical |  |  | 4.6428 |  |  |  |  |  |  |  |  |
| hapke_region_70.ipynb | i<70, e<70 | nocut | case3 | uniform |  |  | 4.4841 |  |  |  |  |  |  |  |  |
| hapke_region_80.ipynb | i<80, e<80 | nocut | case1 | floor | 4.7229 | 4.723 | 5.8685 | 0.7218 | 4.6674 | 0.00611 | 4.8 | 2.67 | 3.90 | 38 | 0.103 |
| hapke_region_80.ipynb | i<80, e<80 | nocut | case1 | robust_binned | 4.9296 |  | 6.0402 | 1.3840 | 4.7313 |  |  |  |  |  |  |
| hapke_region_80.ipynb | i<80, e<80 | nocut | case1 | statistical | 4.8813 |  | 6.0160 | 1.2530 | 4.7177 |  |  |  |  |  |  |
| hapke_region_80.ipynb | i<80, e<80 | nocut | case1 | uniform | 4.7229 |  | 5.8679 | 0.7215 | 4.6675 |  |  |  |  |  |  |
| hapke_region_80.ipynb | i<80, e<80 | nocut | case2 | floor |  | 4.671 | 5.8224 |  |  | 0.00603 | 4.8 | 2.52 | 3.93 | 38 | 0.103 |
| hapke_region_80.ipynb | i<80, e<80 | nocut | case2 | robust_binned |  |  | 6.0251 |  |  |  |  |  |  |  |  |
| hapke_region_80.ipynb | i<80, e<80 | nocut | case2 | statistical |  |  | 6.0024 |  |  |  |  |  |  |  |  |
| hapke_region_80.ipynb | i<80, e<80 | nocut | case2 | uniform |  |  | 5.8218 |  |  |  |  |  |  |  |  |
| hapke_region_80.ipynb | i<80, e<80 | nocut | case3 | floor |  | 4.658 | 5.7883 |  |  | 0.00606 | 4.8 | 2.42 | 3.98 | 38 | 0.103 |
| hapke_region_80.ipynb | i<80, e<80 | nocut | case3 | robust_binned |  |  | 6.0160 |  |  |  |  |  |  |  |  |
| hapke_region_80.ipynb | i<80, e<80 | nocut | case3 | statistical |  |  | 5.9925 |  |  |  |  |  |  |  |  |
| hapke_region_80.ipynb | i<80, e<80 | nocut | case3 | uniform |  |  | 5.7883 |  |  |  |  |  |  |  |  |

## Geometry v2, shape gaskell_dsk256_110825: superseded, do not use

### Fit parameters

| notebook | region | dark cut | case | weighting | free parameters | cube | n_bins | w | g | θ̄ (°) | B0 | h | χ²ν | converged | at limit |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| hapke_region_50.ipynb | i<50, e<50 | cos0.0156 | case1 | floor | w, g, θ̄ (B0, h fixed) | survey_binned_gaskell_dsk256_110825_i50_e50_iqr_v2_provisional.parquet | 1017 | 0.523913 ± 0.001721 | -0.287923 ± 0.001470 | 24.186194 ± 0.476052 | not fitted | not fitted | 1.034225 | True |  |
| hapke_region_50.ipynb | i<50, e<50 | cos0.0156 | case1 | robust_binned | w, g, θ̄ (B0, h fixed) | survey_binned_gaskell_dsk256_110825_i50_e50_iqr_v2_provisional.parquet | 1017 | 0.523295 ± 0.001434 | -0.290726 ± 0.001262 | 23.936317 ± 0.465772 | not fitted | not fitted | 7985.497175 | True |  |
| hapke_region_50.ipynb | i<50, e<50 | cos0.0156 | case1 | statistical | w, g, θ̄ (B0, h fixed) | survey_binned_gaskell_dsk256_110825_i50_e50_iqr_v2_provisional.parquet | 1017 | 0.522969 ± 0.001426 | -0.291076 ± 0.001254 | 24.002274 ± 0.462316 | not fitted | not fitted | 12620.021482 | True |  |
| hapke_region_50.ipynb | i<50, e<50 | cos0.0156 | case1 | uniform | w, g, θ̄ (B0, h fixed) | survey_binned_gaskell_dsk256_110825_i50_e50_iqr_v2_provisional.parquet | 1017 | 0.523954 ± 0.001725 | -0.287864 ± 0.001473 | 24.193771 ± 0.476820 | not fitted | not fitted | 0.000032 | True |  |
| hapke_region_60.ipynb | i<60, e<60 | cos0.0156 | case1 | floor | w, g, θ̄ (B0, h fixed) | survey_binned_gaskell_dsk256_110825_i60_e60_iqr_v2_provisional.parquet | 1627 | 0.518642 ± 0.001269 | -0.291046 ± 0.001154 | 21.568423 ± 0.314547 | not fitted | not fitted | 1.066500 | True |  |
| hapke_region_60.ipynb | i<60, e<60 | cos0.0156 | case1 | robust_binned | w, g, θ̄ (B0, h fixed) | survey_binned_gaskell_dsk256_110825_i60_e60_iqr_v2_provisional.parquet | 1627 | 0.519237 ± 0.001102 | -0.293841 ± 0.001034 | 21.938007 ± 0.330665 | not fitted | not fitted | 10391.147414 | True |  |
| hapke_region_60.ipynb | i<60, e<60 | cos0.0156 | case1 | statistical | w, g, θ̄ (B0, h fixed) | survey_binned_gaskell_dsk256_110825_i60_e60_iqr_v2_provisional.parquet | 1627 | 0.518877 ± 0.001102 | -0.294040 ± 0.001034 | 21.860177 ± 0.334018 | not fitted | not fitted | 16578.598538 | True |  |
| hapke_region_60.ipynb | i<60, e<60 | cos0.0156 | case1 | uniform | w, g, θ̄ (B0, h fixed) | survey_binned_gaskell_dsk256_110825_i60_e60_iqr_v2_provisional.parquet | 1627 | 0.518657 ± 0.001271 | -0.291014 ± 0.001155 | 21.569845 ± 0.314867 | not fitted | not fitted | 0.000039 | True |  |
| hapke_region_70.ipynb | i<70, e<70 | cos0.0156 | case1 | floor | w, g, θ̄ (B0, h fixed) | survey_binned_gaskell_dsk256_110825_i70_e70_iqr_v2_provisional.parquet | 2351 | 0.514865 ± 0.001049 | -0.292857 ± 0.000989 | 19.915959 ± 0.232674 | not fitted | not fitted | 1.213665 | True |  |
| hapke_region_70.ipynb | i<70, e<70 | cos0.0156 | case1 | robust_binned | w, g, θ̄ (B0, h fixed) | survey_binned_gaskell_dsk256_110825_i70_e70_iqr_v2_provisional.parquet | 2351 | 0.518220 ± 0.000934 | -0.294216 ± 0.000899 | 21.192304 ± 0.259226 | not fitted | not fitted | 10444.444199 | True |  |
| hapke_region_70.ipynb | i<70, e<70 | cos0.0156 | case1 | statistical | w, g, θ̄ (B0, h fixed) | survey_binned_gaskell_dsk256_110825_i70_e70_iqr_v2_provisional.parquet | 2351 | 0.517849 ± 0.000939 | -0.294305 ± 0.000905 | 21.026947 ± 0.264770 | not fitted | not fitted | 16910.782627 | True |  |
| hapke_region_70.ipynb | i<70, e<70 | cos0.0156 | case1 | uniform | w, g, θ̄ (B0, h fixed) | survey_binned_gaskell_dsk256_110825_i70_e70_iqr_v2_provisional.parquet | 2351 | 0.514863 ± 0.001050 | -0.292840 ± 0.000990 | 19.912841 ± 0.232804 | not fitted | not fitted | 0.000048 | True |  |
| hapke_region_80.ipynb | i<80, e<80 | cos0.0156 | case1 | floor | w, g, θ̄ (B0, h fixed) | survey_binned_gaskell_dsk256_110825_i80_e80_iqr_v2_provisional.parquet | 3157 | 0.506551 ± 0.001078 | -0.298594 ± 0.001070 | 17.687753 ± 0.224533 | not fitted | not fitted | 1.795859 | True |  |
| hapke_region_80.ipynb | i<80, e<80 | cos0.0156 | case1 | robust_binned | w, g, θ̄ (B0, h fixed) | survey_binned_gaskell_dsk256_110825_i80_e80_iqr_v2_provisional.parquet | 3157 | 0.517756 ± 0.000878 | -0.294548 ± 0.000853 | 20.973710 ± 0.233559 | not fitted | not fitted | 10904.502741 | True |  |
| hapke_region_80.ipynb | i<80, e<80 | cos0.0156 | case1 | statistical | w, g, θ̄ (B0, h fixed) | survey_binned_gaskell_dsk256_110825_i80_e80_iqr_v2_provisional.parquet | 3157 | 0.517236 ± 0.000889 | -0.294666 ± 0.000870 | 20.659357 ± 0.243253 | not fitted | not fitted | 17772.041668 | True |  |
| hapke_region_80.ipynb | i<80, e<80 | cos0.0156 | case1 | uniform | w, g, θ̄ (B0, h fixed) | survey_binned_gaskell_dsk256_110825_i80_e80_iqr_v2_provisional.parquet | 3157 | 0.506384 ± 0.001083 | -0.298647 ± 0.001076 | 17.625921 ± 0.225775 | not fitted | not fitted | 0.000089 | True |  |
| hapke_region_50.ipynb | i<50, e<50 | nocut | case1 | floor | w, g, θ̄ (B0, h fixed) | survey_binned_gaskell_dsk256_110825_i50_e50_v2_nocut.parquet | 1017 | 0.523094 ± 0.001755 | -0.289573 ± 0.001496 | 24.334434 ± 0.480996 | not fitted | not fitted | 1.029579 | True |  |
| hapke_region_50.ipynb | i<50, e<50 | nocut | case1 | robust_binned | w, g, θ̄ (B0, h fixed) | survey_binned_gaskell_dsk256_110825_i50_e50_v2_nocut.parquet | 1017 | 0.522229 ± 0.001469 | -0.292541 ± 0.001298 | 24.059573 ± 0.470872 | not fitted | not fitted | 9582.228962 | True |  |
| hapke_region_50.ipynb | i<50, e<50 | nocut | case1 | statistical | w, g, θ̄ (B0, h fixed) | survey_binned_gaskell_dsk256_110825_i50_e50_v2_nocut.parquet | 1017 | 0.522116 ± 0.001456 | -0.292819 ± 0.001284 | 24.244759 ± 0.462889 | not fitted | not fitted | 14829.719345 | True |  |
| hapke_region_50.ipynb | i<50, e<50 | nocut | case1 | uniform | w, g, θ̄ (B0, h fixed) | survey_binned_gaskell_dsk256_110825_i50_e50_v2_nocut.parquet | 1017 | 0.523135 ± 0.001759 | -0.289514 ± 0.001499 | 24.341844 ± 0.481743 | not fitted | not fitted | 0.000033 | True |  |
| hapke_region_50.ipynb | i<50, e<50 | nocut | case2 | floor | w, g, θ̄, h (B0 fixed) | survey_binned_gaskell_dsk256_110825_i50_e50_v2_nocut.parquet | 1017 | 0.498728 ± 0.006387 | -0.248071 ± 0.003739 | 25.230046 ± 0.461033 | not fitted | 0.135371 ± 0.021405 | 1.026942 | True |  |
| hapke_region_50.ipynb | i<50, e<50 | nocut | case2 | robust_binned | w, g, θ̄, h (B0 fixed) | survey_binned_gaskell_dsk256_110825_i50_e50_v2_nocut.parquet | 1017 | 0.511134 ± 0.017623 | -0.264879 ± 0.024602 | 25.074958 ± 0.539962 | not fitted | 0.086196 ± 0.063176 | 9197.152613 | True |  |
| hapke_region_50.ipynb | i<50, e<50 | nocut | case2 | statistical | w, g, θ̄, h (B0 fixed) | survey_binned_gaskell_dsk256_110825_i50_e50_v2_nocut.parquet | 1017 | 0.510881 ± 0.017698 | -0.264663 ± 0.024329 | 25.271069 ± 0.521757 | not fitted | 0.087124 ± 0.063381 | 14154.759364 | True |  |
| hapke_region_50.ipynb | i<50, e<50 | nocut | case2 | uniform | w, g, θ̄, h (B0 fixed) | survey_binned_gaskell_dsk256_110825_i50_e50_v2_nocut.parquet | 1017 | 0.498540 ± 0.006362 | -0.247879 ± 0.003681 | 25.234140 ± 0.462090 | not fitted | 0.136193 ± 0.021322 | 0.000033 | True |  |
| hapke_region_50.ipynb | i<50, e<50 | nocut | case3 | floor | all five free = Li et al. 2013 disk-resolved Case 3 (Table 2) | survey_binned_gaskell_dsk256_110825_i50_e50_v2_nocut.parquet | 1017 | 0.499169 ± 0.033792 | -0.248734 ± 0.039600 | 25.216210 ± 0.635447 | 1.024037 ± 0.304576 | 0.134250 ± 0.095796 | 0.962250 | True |  |
| hapke_region_50.ipynb | i<50, e<50 | nocut | case3 | robust_binned | all five free = Li et al. 2013 disk-resolved Case 3 (Table 2) | survey_binned_gaskell_dsk256_110825_i50_e50_v2_nocut.parquet | 1017 | 0.514975 ± 0.011734 | -0.251864 ± 0.018320 | 26.121780 ± 0.498028 | 1.443570 ± 0.204194 | 0.062735 ± 0.038235 | 8957.940670 | True |  |
| hapke_region_50.ipynb | i<50, e<50 | nocut | case3 | statistical | all five free = Li et al. 2013 disk-resolved Case 3 (Table 2) | survey_binned_gaskell_dsk256_110825_i50_e50_v2_nocut.parquet | 1017 | 0.511045 ± 0.013976 | -0.243811 ± 0.020577 | 26.509997 ± 0.494839 | 1.441391 ± 0.100859 | 0.074848 ± 0.040763 | 13697.331227 | True |  |
| hapke_region_50.ipynb | i<50, e<50 | nocut | case3 | uniform | all five free = Li et al. 2013 disk-resolved Case 3 (Table 2) | survey_binned_gaskell_dsk256_110825_i50_e50_v2_nocut.parquet | 1017 | 0.499304 ± 0.033815 | -0.249016 ± 0.039644 | 25.210568 ± 0.636562 | 1.019947 ± 0.304017 | 0.134211 ± 0.096247 | 0.000033 | True |  |
| hapke_region_60.ipynb | i<60, e<60 | nocut | case1 | floor | w, g, θ̄ (B0, h fixed) | survey_binned_gaskell_dsk256_110825_i60_e60_v2_nocut.parquet | 1627 | 0.519024 ± 0.001252 | -0.290997 ± 0.001131 | 22.051204 ± 0.300674 | not fitted | not fitted | 1.040812 | True |  |
| hapke_region_60.ipynb | i<60, e<60 | nocut | case1 | robust_binned | w, g, θ̄ (B0, h fixed) | survey_binned_gaskell_dsk256_110825_i60_e60_v2_nocut.parquet | 1627 | 0.519846 ± 0.001078 | -0.293618 ± 0.001004 | 22.539776 ± 0.308488 | not fitted | not fitted | 9496.350713 | True |  |
| hapke_region_60.ipynb | i<60, e<60 | nocut | case1 | statistical | w, g, θ̄ (B0, h fixed) | survey_binned_gaskell_dsk256_110825_i60_e60_v2_nocut.parquet | 1627 | 0.519383 ± 0.001072 | -0.293985 ± 0.000999 | 22.519849 ± 0.311041 | not fitted | not fitted | 14660.838266 | True |  |
| hapke_region_60.ipynb | i<60, e<60 | nocut | case1 | uniform | w, g, θ̄ (B0, h fixed) | survey_binned_gaskell_dsk256_110825_i60_e60_v2_nocut.parquet | 1627 | 0.519039 ± 0.001254 | -0.290963 ± 0.001133 | 22.052626 ± 0.301016 | not fitted | not fitted | 0.000036 | True |  |
| hapke_region_60.ipynb | i<60, e<60 | nocut | case2 | floor | w, g, θ̄, h (B0 fixed) | survey_binned_gaskell_dsk256_110825_i60_e60_v2_nocut.parquet | 1627 | 0.500202 ± 0.006937 | -0.255411 ± 0.006398 | 22.774593 ± 0.293307 | not fitted | 0.111678 ± 0.024655 | 1.043082 | True |  |
| hapke_region_60.ipynb | i<60, e<60 | nocut | case2 | robust_binned | w, g, θ̄, h (B0 fixed) | survey_binned_gaskell_dsk256_110825_i60_e60_v2_nocut.parquet | 1627 | 0.508944 ± 0.012129 | -0.268825 ± 0.017831 | 23.262708 ± 0.386215 | not fitted | 0.081594 ± 0.043008 | 9264.870995 | True |  |
| hapke_region_60.ipynb | i<60, e<60 | nocut | case2 | statistical | w, g, θ̄, h (B0 fixed) | survey_binned_gaskell_dsk256_110825_i60_e60_v2_nocut.parquet | 1627 | 0.508191 ± 0.013133 | -0.268462 ± 0.018914 | 23.282254 ± 0.391515 | not fitted | 0.083076 ± 0.046648 | 14235.353831 | True |  |
| hapke_region_60.ipynb | i<60, e<60 | nocut | case2 | uniform | w, g, θ̄, h (B0 fixed) | survey_binned_gaskell_dsk256_110825_i60_e60_v2_nocut.parquet | 1627 | 0.500002 ± 0.006831 | -0.255170 ± 0.006227 | 22.777277 ± 0.293499 | not fitted | 0.112477 ± 0.024282 | 0.000036 | True |  |
| hapke_region_60.ipynb | i<60, e<60 | nocut | case3 | floor | all five free = Li et al. 2013 disk-resolved Case 3 (Table 2) | survey_binned_gaskell_dsk256_110825_i60_e60_v2_nocut.parquet | 1627 | 0.506803 ± 0.017606 | -0.267495 ± 0.024166 | 22.526141 ± 0.412453 | 0.937895 ± 0.065883 | 0.093193 ± 0.065192 | 0.998306 | True |  |
| hapke_region_60.ipynb | i<60, e<60 | nocut | case3 | robust_binned | all five free = Li et al. 2013 disk-resolved Case 3 (Table 2) | survey_binned_gaskell_dsk256_110825_i60_e60_v2_nocut.parquet | 1627 | 0.515525 ± 0.007870 | -0.268594 ± 0.012907 | 23.663581 ± 0.353037 | 1.476324 ± 0.410595 | 0.045536 ± 0.030683 | 9153.120673 | True |  |
| hapke_region_60.ipynb | i<60, e<60 | nocut | case3 | statistical | all five free = Li et al. 2013 disk-resolved Case 3 (Table 2) | survey_binned_gaskell_dsk256_110825_i60_e60_v2_nocut.parquet | 1627 | 0.512855 ± 0.008808 | -0.262953 ± 0.013961 | 23.849647 ± 0.357473 | 1.446374 ± 0.280302 | 0.053307 ± 0.031452 | 13997.853369 | True |  |
| hapke_region_60.ipynb | i<60, e<60 | nocut | case3 | uniform | all five free = Li et al. 2013 disk-resolved Case 3 (Table 2) | survey_binned_gaskell_dsk256_110825_i60_e60_v2_nocut.parquet | 1627 | 0.506860 ± 0.017626 | -0.267658 ± 0.024194 | 22.521380 ± 0.412979 | 0.935022 ± 0.065843 | 0.093225 ± 0.065448 | 0.000036 | True |  |
| hapke_region_70.ipynb | i<70, e<70 | nocut | case1 | floor | w, g, θ̄ (B0, h fixed) | survey_binned_gaskell_dsk256_110825_i70_e70_v2_nocut.parquet | 2351 | 0.516019 ± 0.001033 | -0.292253 ± 0.000958 | 20.887065 ± 0.219587 | not fitted | not fitted | 1.108533 | True |  |
| hapke_region_70.ipynb | i<70, e<70 | nocut | case1 | robust_binned | w, g, θ̄ (B0, h fixed) | survey_binned_gaskell_dsk256_110825_i70_e70_v2_nocut.parquet | 2351 | 0.519301 ± 0.000891 | -0.293729 ± 0.000845 | 22.155343 ± 0.233578 | not fitted | not fitted | 8715.686585 | True |  |
| hapke_region_70.ipynb | i<70, e<70 | nocut | case1 | statistical | w, g, θ̄ (B0, h fixed) | survey_binned_gaskell_dsk256_110825_i70_e70_v2_nocut.parquet | 2351 | 0.518586 ± 0.000883 | -0.294241 ± 0.000839 | 21.963067 ± 0.238253 | not fitted | not fitted | 13271.030204 | True |  |
| hapke_region_70.ipynb | i<70, e<70 | nocut | case1 | uniform | w, g, θ̄ (B0, h fixed) | survey_binned_gaskell_dsk256_110825_i70_e70_v2_nocut.parquet | 2351 | 0.516016 ± 0.001034 | -0.292237 ± 0.000959 | 20.883960 ± 0.219736 | not fitted | not fitted | 0.000043 | True |  |
| hapke_region_70.ipynb | i<70, e<70 | nocut | case2 | floor | w, g, θ̄, h (B0 fixed) | survey_binned_gaskell_dsk256_110825_i70_e70_v2_nocut.parquet | 2351 | 0.509403 ± 0.004292 | -0.275855 ± 0.007962 | 21.207127 ± 0.246353 | not fitted | 0.064168 ± 0.014560 | 1.113754 | True |  |
| hapke_region_70.ipynb | i<70, e<70 | nocut | case2 | robust_binned | w, g, θ̄, h (B0 fixed) | survey_binned_gaskell_dsk256_110825_i70_e70_v2_nocut.parquet | 2351 | 0.507904 ± 0.011070 | -0.269345 ± 0.016087 | 22.760077 ± 0.313362 | not fitted | 0.081709 ± 0.039054 | 8533.719768 | True |  |
| hapke_region_70.ipynb | i<70, e<70 | nocut | case2 | statistical | w, g, θ̄, h (B0 fixed) | survey_binned_gaskell_dsk256_110825_i70_e70_v2_nocut.parquet | 2351 | 0.506992 ± 0.011723 | -0.269280 ± 0.016802 | 22.612706 ± 0.322323 | not fitted | 0.082836 ± 0.041460 | 12944.909091 | True |  |
| hapke_region_70.ipynb | i<70, e<70 | nocut | case2 | uniform | w, g, θ̄, h (B0 fixed) | survey_binned_gaskell_dsk256_110825_i70_e70_v2_nocut.parquet | 2351 | 0.509685 ± 0.004064 | -0.276405 ± 0.007642 | 21.193893 ± 0.244880 | not fitted | 0.063143 ± 0.013733 | 0.000042 | True |  |
| hapke_region_70.ipynb | i<70, e<70 | nocut | case3 | floor | all five free = Li et al. 2013 disk-resolved Case 3 (Table 2) | survey_binned_gaskell_dsk256_110825_i70_e70_v2_nocut.parquet | 2351 | 0.506349 ± 0.014132 | -0.273183 ± 0.020118 | 21.223976 ± 0.325428 | 0.948225 ± 0.061086 | 0.080439 ± 0.056039 | 1.080030 | True |  |
| hapke_region_70.ipynb | i<70, e<70 | nocut | case3 | robust_binned | all five free = Li et al. 2013 disk-resolved Case 3 (Table 2) | survey_binned_gaskell_dsk256_110825_i70_e70_v2_nocut.parquet | 2351 | 0.513200 ± 0.007719 | -0.268726 ± 0.012220 | 23.040525 ± 0.284615 | 1.426650 ± 0.325993 | 0.048904 ± 0.029469 | 8451.646061 | True |  |
| hapke_region_70.ipynb | i<70, e<70 | nocut | case3 | statistical | all five free = Li et al. 2013 disk-resolved Case 3 (Table 2) | survey_binned_gaskell_dsk256_110825_i70_e70_v2_nocut.parquet | 2351 | 0.510964 ± 0.008137 | -0.264674 ± 0.012670 | 23.024021 ± 0.291328 | 1.436540 ± 0.257294 | 0.053444 ± 0.029087 | 12768.112834 | True |  |
| hapke_region_70.ipynb | i<70, e<70 | nocut | case3 | uniform | all five free = Li et al. 2013 disk-resolved Case 3 (Table 2) | survey_binned_gaskell_dsk256_110825_i70_e70_v2_nocut.parquet | 2351 | 0.506391 ± 0.014139 | -0.273330 ± 0.020130 | 21.217457 ± 0.325699 | 0.945594 ± 0.061120 | 0.080452 ± 0.056211 | 0.000042 | True |  |
| hapke_region_80.ipynb | i<80, e<80 | nocut | case1 | floor | w, g, θ̄ (B0, h fixed) | survey_binned_gaskell_dsk256_110825_i80_e80_v2_nocut.parquet | 3157 | 0.509714 ± 0.001131 | -0.296526 ± 0.001071 | 19.922427 ± 0.221793 | not fitted | not fitted | 1.348928 | True |  |
| hapke_region_80.ipynb | i<80, e<80 | nocut | case1 | robust_binned | w, g, θ̄ (B0, h fixed) | survey_binned_gaskell_dsk256_110825_i80_e80_v2_nocut.parquet | 3157 | 0.519721 ± 0.000828 | -0.293497 ± 0.000783 | 22.485723 ± 0.204220 | not fitted | not fitted | 8352.080123 | True |  |
| hapke_region_80.ipynb | i<80, e<80 | nocut | case1 | statistical | w, g, θ̄ (B0, h fixed) | survey_binned_gaskell_dsk256_110825_i80_e80_v2_nocut.parquet | 3157 | 0.518519 ± 0.000798 | -0.294249 ± 0.000766 | 21.888582 ± 0.208556 | not fitted | not fitted | 12013.562225 | True |  |
| hapke_region_80.ipynb | i<80, e<80 | nocut | case1 | uniform | w, g, θ̄ (B0, h fixed) | survey_binned_gaskell_dsk256_110825_i80_e80_v2_nocut.parquet | 3157 | 0.509574 ± 0.001138 | -0.296573 ± 0.001078 | 19.877409 ± 0.223253 | not fitted | not fitted | 0.000081 | True |  |
| hapke_region_80.ipynb | i<80, e<80 | nocut | case2 | floor | w, g, θ̄, h (B0 fixed) | survey_binned_gaskell_dsk256_110825_i80_e80_v2_nocut.parquet | 3157 | 0.507282 ± 0.002768 | -0.290516 ± 0.005695 | 20.017204 ± 0.233035 | not fitted | 0.048075 ± 0.008150 | 1.358709 | True |  |
| hapke_region_80.ipynb | i<80, e<80 | nocut | case2 | robust_binned | w, g, θ̄, h (B0 fixed) | survey_binned_gaskell_dsk256_110825_i80_e80_v2_nocut.parquet | 3157 | 0.508052 ± 0.010597 | -0.269311 ± 0.015295 | 23.021551 ± 0.281789 | not fitted | 0.081796 ± 0.037261 | 8198.124212 | True |  |
| hapke_region_80.ipynb | i<80, e<80 | nocut | case2 | statistical | w, g, θ̄, h (B0 fixed) | survey_binned_gaskell_dsk256_110825_i80_e80_v2_nocut.parquet | 3157 | 0.506713 ± 0.011033 | -0.269416 ± 0.015729 | 22.497787 ± 0.291196 | not fitted | 0.082953 ± 0.038948 | 11763.346883 | True |  |
| hapke_region_80.ipynb | i<80, e<80 | nocut | case2 | uniform | w, g, θ̄, h (B0 fixed) | survey_binned_gaskell_dsk256_110825_i80_e80_v2_nocut.parquet | 3157 | 0.507227 ± 0.002761 | -0.290766 ± 0.005694 | 19.968989 ± 0.234446 | not fitted | 0.047786 ± 0.008108 | 0.000081 | True |  |
| hapke_region_80.ipynb | i<80, e<80 | nocut | case3 | floor | all five free = Li et al. 2013 disk-resolved Case 3 (Table 2) | survey_binned_gaskell_dsk256_110825_i80_e80_v2_nocut.parquet | 3157 | 0.505672 ± 0.012710 | -0.288356 ± 0.019235 | 20.047803 ± 0.316687 | 0.959675 ± 0.293107 | 0.057084 ± 0.060171 | 1.342809 | True |  |
| hapke_region_80.ipynb | i<80, e<80 | nocut | case3 | robust_binned | all five free = Li et al. 2013 disk-resolved Case 3 (Table 2) | survey_binned_gaskell_dsk256_110825_i80_e80_v2_nocut.parquet | 3157 | 0.512616 ± 0.007538 | -0.267552 ± 0.011763 | 23.273018 ± 0.254756 | 1.441242 ± 0.300645 | 0.049818 ± 0.028089 | 8121.469286 | True |  |
| hapke_region_80.ipynb | i<80, e<80 | nocut | case3 | statistical | all five free = Li et al. 2013 disk-resolved Case 3 (Table 2) | survey_binned_gaskell_dsk256_110825_i80_e80_v2_nocut.parquet | 3157 | 0.510515 ± 0.007699 | -0.265322 ± 0.011891 | 22.850200 ± 0.261696 | 1.428135 ± 0.241134 | 0.053621 ± 0.027564 | 11632.091491 | True |  |
| hapke_region_80.ipynb | i<80, e<80 | nocut | case3 | uniform | all five free = Li et al. 2013 disk-resolved Case 3 (Table 2) | survey_binned_gaskell_dsk256_110825_i80_e80_v2_nocut.parquet | 3157 | 0.505614 ± 0.012758 | -0.288591 ± 0.019323 | 20.000349 ± 0.318662 | 0.958734 ± 0.298737 | 0.056841 ± 0.060610 | 0.000081 | True |  |

### Fit quality, systematic floor and residual budget

| notebook | region | dark cut | case | weighting | CV-RMSE % | budget: CV-RMSE % | fRMS % | CV_trend % | CV_other % | floor (I/F) | floor % median | budget: geometry % | budget: leftover % | leftover / noise | noise of bin means % |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| hapke_region_50.ipynb | i<50, e<50 | cos0.0156 | case1 | floor | 3.4138 | 3.414 | 3.4202 | 0.6210 | 3.3569 | 0.00554 | 3.3 | 1.82 | 2.89 | 46 | 0.063 |
| hapke_region_50.ipynb | i<50, e<50 | cos0.0156 | case1 | robust_binned | 3.4541 |  | 3.4516 | 0.7299 | 3.3761 |  |  |  |  |  |  |
| hapke_region_50.ipynb | i<50, e<50 | cos0.0156 | case1 | statistical | 3.4522 |  | 3.4612 | 0.7213 | 3.3760 |  |  |  |  |  |  |
| hapke_region_50.ipynb | i<50, e<50 | cos0.0156 | case1 | uniform | 3.4138 |  | 3.4200 | 0.6213 | 3.3568 |  |  |  |  |  |  |
| hapke_region_60.ipynb | i<60, e<60 | cos0.0156 | case1 | floor | 4.1132 | 4.113 | 4.6003 | 1.1001 | 3.9634 | 0.00601 | 4.0 | 2.54 | 3.23 | 49 | 0.067 |
| hapke_region_60.ipynb | i<60, e<60 | cos0.0156 | case1 | robust_binned | 4.1624 |  | 4.7004 | 1.2342 | 3.9752 |  |  |  |  |  |  |
| hapke_region_60.ipynb | i<60, e<60 | cos0.0156 | case1 | statistical | 4.1595 |  | 4.6958 | 1.2161 | 3.9778 |  |  |  |  |  |  |
| hapke_region_60.ipynb | i<60, e<60 | cos0.0156 | case1 | uniform | 4.1132 |  | 4.5999 | 1.1001 | 3.9634 |  |  |  |  |  |  |
| hapke_region_70.ipynb | i<70, e<70 | cos0.0156 | case1 | floor | 4.9397 | 4.940 | 6.5189 | 2.0001 | 4.5166 | 0.00626 | 4.6 | 3.40 | 3.58 | 41 | 0.088 |
| hapke_region_70.ipynb | i<70, e<70 | cos0.0156 | case1 | robust_binned | 5.0118 |  | 6.7983 | 2.3033 | 4.4512 |  |  |  |  |  |  |
| hapke_region_70.ipynb | i<70, e<70 | cos0.0156 | case1 | statistical | 5.0017 |  | 6.7562 | 2.2638 | 4.4601 |  |  |  |  |  |  |
| hapke_region_70.ipynb | i<70, e<70 | cos0.0156 | case1 | uniform | 4.9397 |  | 6.5181 | 1.9994 | 4.5169 |  |  |  |  |  |  |
| hapke_region_80.ipynb | i<80, e<80 | cos0.0156 | case1 | floor | 7.2724 | 7.272 | 12.0351 | 4.4181 | 5.7765 | 0.00700 | 5.7 | 5.72 | 4.50 | 22 | 0.202 |
| hapke_region_80.ipynb | i<80, e<80 | cos0.0156 | case1 | robust_binned | 7.4839 |  | 12.6868 | 5.2171 | 5.3657 |  |  |  |  |  |  |
| hapke_region_80.ipynb | i<80, e<80 | cos0.0156 | case1 | statistical | 7.4462 |  | 12.5726 | 5.1305 | 5.3966 |  |  |  |  |  |  |
| hapke_region_80.ipynb | i<80, e<80 | cos0.0156 | case1 | uniform | 7.2723 |  | 12.0246 | 4.4030 | 5.7879 |  |  |  |  |  |  |
| hapke_region_50.ipynb | i<50, e<50 | nocut | case1 | floor | 3.4808 | 3.481 | 3.4533 | 0.5999 | 3.4287 | 0.00566 | 3.4 | 1.90 | 2.92 | 48 | 0.061 |
| hapke_region_50.ipynb | i<50, e<50 | nocut | case1 | robust_binned | 3.5184 |  | 3.4868 | 0.6965 | 3.4488 |  |  |  |  |  |  |
| hapke_region_50.ipynb | i<50, e<50 | nocut | case1 | statistical | 3.5179 |  | 3.5052 | 0.7011 | 3.4474 |  |  |  |  |  |  |
| hapke_region_50.ipynb | i<50, e<50 | nocut | case1 | uniform | 3.4807 |  | 3.4531 | 0.6003 | 3.4286 |  |  |  |  |  |  |
| hapke_region_50.ipynb | i<50, e<50 | nocut | case2 | floor |  | 3.456 | 3.4625 |  |  | 0.00563 | 3.4 | 1.86 | 2.91 | 48 | 0.061 |
| hapke_region_50.ipynb | i<50, e<50 | nocut | case2 | robust_binned |  |  | 3.5033 |  |  |  |  |  |  |  |  |
| hapke_region_50.ipynb | i<50, e<50 | nocut | case2 | statistical |  |  | 3.5231 |  |  |  |  |  |  |  |  |
| hapke_region_50.ipynb | i<50, e<50 | nocut | case2 | uniform |  |  | 3.4627 |  |  |  |  |  |  |  |  |
| hapke_region_50.ipynb | i<50, e<50 | nocut | case3 | floor |  | 3.456 | 3.4621 |  |  | 0.00582 | 3.5 | 1.87 | 2.91 | 48 | 0.061 |
| hapke_region_50.ipynb | i<50, e<50 | nocut | case3 | robust_binned |  |  | 3.5895 |  |  |  |  |  |  |  |  |
| hapke_region_50.ipynb | i<50, e<50 | nocut | case3 | statistical |  |  | 3.6184 |  |  |  |  |  |  |  |  |
| hapke_region_50.ipynb | i<50, e<50 | nocut | case3 | uniform |  |  | 3.4620 |  |  |  |  |  |  |  |  |
| hapke_region_60.ipynb | i<60, e<60 | nocut | case1 | floor | 4.0006 | 4.001 | 4.3911 | 0.9004 | 3.8980 | 0.00591 | 4.0 | 2.38 | 3.22 | 48 | 0.068 |
| hapke_region_60.ipynb | i<60, e<60 | nocut | case1 | robust_binned | 4.0507 |  | 4.5131 | 1.0557 | 3.9107 |  |  |  |  |  |  |
| hapke_region_60.ipynb | i<60, e<60 | nocut | case1 | statistical | 4.0501 |  | 4.5255 | 1.0457 | 3.9127 |  |  |  |  |  |  |
| hapke_region_60.ipynb | i<60, e<60 | nocut | case1 | uniform | 4.0006 |  | 4.3907 | 0.9004 | 3.8980 |  |  |  |  |  |  |
| hapke_region_60.ipynb | i<60, e<60 | nocut | case2 | floor |  | 3.991 | 4.4023 |  |  | 0.00589 | 4.0 | 2.34 | 3.23 | 48 | 0.068 |
| hapke_region_60.ipynb | i<60, e<60 | nocut | case2 | robust_binned |  |  | 4.5457 |  |  |  |  |  |  |  |  |
| hapke_region_60.ipynb | i<60, e<60 | nocut | case2 | statistical |  |  | 4.5609 |  |  |  |  |  |  |  |  |
| hapke_region_60.ipynb | i<60, e<60 | nocut | case2 | uniform |  |  | 4.4025 |  |  |  |  |  |  |  |  |
| hapke_region_60.ipynb | i<60, e<60 | nocut | case3 | floor |  | 3.988 | 4.3961 |  |  | 0.00602 | 4.1 | 2.35 | 3.22 | 48 | 0.068 |
| hapke_region_60.ipynb | i<60, e<60 | nocut | case3 | robust_binned |  |  | 4.5776 |  |  |  |  |  |  |  |  |
| hapke_region_60.ipynb | i<60, e<60 | nocut | case3 | statistical |  |  | 4.6051 |  |  |  |  |  |  |  |  |
| hapke_region_60.ipynb | i<60, e<60 | nocut | case3 | uniform |  |  | 4.3960 |  |  |  |  |  |  |  |  |
| hapke_region_70.ipynb | i<70, e<70 | nocut | case1 | floor | 4.6970 | 4.697 | 5.9961 | 1.4921 | 4.4537 | 0.00619 | 4.6 | 3.00 | 3.62 | 38 | 0.095 |
| hapke_region_70.ipynb | i<70, e<70 | nocut | case1 | robust_binned | 4.7757 |  | 6.3064 | 1.7960 | 4.4251 |  |  |  |  |  |  |
| hapke_region_70.ipynb | i<70, e<70 | nocut | case1 | statistical | 4.7685 |  | 6.2736 | 1.7516 | 4.4351 |  |  |  |  |  |  |
| hapke_region_70.ipynb | i<70, e<70 | nocut | case1 | uniform | 4.6970 |  | 5.9952 | 1.4914 | 4.4539 |  |  |  |  |  |  |
| hapke_region_70.ipynb | i<70, e<70 | nocut | case2 | floor |  | 4.690 | 5.9714 |  |  | 0.00617 | 4.6 | 2.94 | 3.65 | 39 | 0.095 |
| hapke_region_70.ipynb | i<70, e<70 | nocut | case2 | robust_binned |  |  | 6.3409 |  |  |  |  |  |  |  |  |
| hapke_region_70.ipynb | i<70, e<70 | nocut | case2 | statistical |  |  | 6.3126 |  |  |  |  |  |  |  |  |
| hapke_region_70.ipynb | i<70, e<70 | nocut | case2 | uniform |  |  | 5.9708 |  |  |  |  |  |  |  |  |
| hapke_region_70.ipynb | i<70, e<70 | nocut | case3 | floor |  | 4.688 | 5.9861 |  |  | 0.00626 | 4.7 | 2.97 | 3.63 | 38 | 0.095 |
| hapke_region_70.ipynb | i<70, e<70 | nocut | case3 | robust_binned |  |  | 6.3543 |  |  |  |  |  |  |  |  |
| hapke_region_70.ipynb | i<70, e<70 | nocut | case3 | statistical |  |  | 6.3363 |  |  |  |  |  |  |  |  |
| hapke_region_70.ipynb | i<70, e<70 | nocut | case3 | uniform |  |  | 5.9857 |  |  |  |  |  |  |  |  |
| hapke_region_80.ipynb | i<80, e<80 | nocut | case1 | floor | 7.0178 | 7.018 | 10.9785 | 3.3959 | 6.1414 | 0.00767 | 6.4 | 4.93 | 4.99 | 22 | 0.229 |
| hapke_region_80.ipynb | i<80, e<80 | nocut | case1 | robust_binned | 7.1675 |  | 11.4661 | 3.9971 | 5.9495 |  |  |  |  |  |  |
| hapke_region_80.ipynb | i<80, e<80 | nocut | case1 | statistical | 7.1252 |  | 11.2740 | 3.8443 | 5.9992 |  |  |  |  |  |  |
| hapke_region_80.ipynb | i<80, e<80 | nocut | case1 | uniform | 7.0177 |  | 10.9707 | 3.3853 | 6.1472 |  |  |  |  |  |  |
| hapke_region_80.ipynb | i<80, e<80 | nocut | case2 | floor |  | 7.016 | 10.9664 |  |  | 0.00765 | 6.3 | 4.92 | 5.00 | 22 | 0.229 |
| hapke_region_80.ipynb | i<80, e<80 | nocut | case2 | robust_binned |  |  | 11.4979 |  |  |  |  |  |  |  |  |
| hapke_region_80.ipynb | i<80, e<80 | nocut | case2 | statistical |  |  | 11.3166 |  |  |  |  |  |  |  |  |
| hapke_region_80.ipynb | i<80, e<80 | nocut | case2 | uniform |  |  | 10.9590 |  |  |  |  |  |  |  |  |
| hapke_region_80.ipynb | i<80, e<80 | nocut | case3 | floor |  | 7.016 | 10.9700 |  |  | 0.00769 | 6.4 | 4.92 | 5.00 | 22 | 0.229 |
| hapke_region_80.ipynb | i<80, e<80 | nocut | case3 | robust_binned |  |  | 11.5161 |  |  |  |  |  |  |  |  |
| hapke_region_80.ipynb | i<80, e<80 | nocut | case3 | statistical |  |  | 11.3475 |  |  |  |  |  |  |  |  |
| hapke_region_80.ipynb | i<80, e<80 | nocut | case3 | uniform |  |  | 10.9626 |  |  |  |  |  |  |  |  |

## v2 vs v3_grv221108 (icq0256), floor weighting

Rows of the same region, case and dark cut under both geometries. The v2 rows
come from earlier runs of the same notebook files (`notebook_commit`,
`notebook_sha256` in the CSV). Values as printed; Δ = v3 − v2; ⚠ = at a limit.

| region | case | dark cut | n_bins | w | g | θ̄ (°) | h | B0 | χ²ν | CV-RMSE % (budget) | floor (I/F) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| i<50, e<50 | case1 | nocut | 1017 → 1021 (Δ +4) | 0.523094 → 0.545006 (Δ +0.02191) | -0.289573 → -0.276429 (Δ +0.01314) | 24.334434 → 24.880132 (Δ +0.5457) |  |  | 1.029579 → 1.021446 (Δ -0.008133) | 3.481 → 3.229 (Δ -0.252) | 0.00566 → 0.00545 (Δ -0.00021) |
| i<50, e<50 | case2 | nocut | 1017 → 1021 (Δ +4) | 0.498728 → 0.532832 (Δ +0.0341) | -0.248071 → -0.242163 (Δ +0.005908) | 25.230046 → 25.883814 (Δ +0.6538) | 0.135371 → 0.097755 (Δ -0.03762) |  | 1.026942 → 1.037482 (Δ +0.01054) | 3.456 → 3.127 (Δ -0.329) | 0.00563 → 0.00524 (Δ -0.00039) |
| i<50, e<50 | case3 | nocut | 1017 → 1021 (Δ +4) | 0.499169 → 0.484403 (Δ -0.01477) | -0.248734 → -0.155392 (Δ +0.09334) | 25.216210 → 27.895739 (Δ +2.68) | 0.134250 → 0.186388 (Δ +0.05214) | 1.024037 → 2.000000 ⚠ (Δ +0.976) | 0.962250 → 1.006216 (Δ +0.04397) | 3.456 → 3.055 (Δ -0.401) | 0.00582 → 0.00520 (Δ -0.00062) |
| i<60, e<60 | case1 | nocut | 1627 → 1640 (Δ +13) | 0.519024 → 0.542152 (Δ +0.02313) | -0.290997 → -0.276178 (Δ +0.01482) | 22.051204 → 23.483163 (Δ +1.432) |  |  | 1.040812 → 1.008267 (Δ -0.03255) | 4.001 → 3.917 (Δ -0.084) | 0.00591 → 0.00604 (Δ +0.00013) |
| i<60, e<60 | case2 | nocut | 1627 → 1640 (Δ +13) | 0.500202 → 0.530014 (Δ +0.02981) | -0.255411 → -0.245087 (Δ +0.01032) | 22.774593 → 24.204284 (Δ +1.43) | 0.111678 → 0.092390 (Δ -0.01929) |  | 1.043082 → 1.016031 (Δ -0.02705) | 3.991 → 3.831 (Δ -0.16) | 0.00589 → 0.00589 (Δ +0) |
| i<60, e<60 | case3 | nocut | 1627 → 1640 (Δ +13) | 0.506803 → 0.508207 (Δ +0.001404) | -0.267495 → -0.194289 (Δ +0.07321) | 22.526141 → 25.342471 (Δ +2.816) | 0.093193 → 0.133639 (Δ +0.04045) | 0.937895 → 1.568460 (Δ +0.6306) | 0.998306 → 0.993769 (Δ -0.004537) | 3.988 → 3.779 (Δ -0.209) | 0.00602 → 0.00587 (Δ -0.00015) |
| i<70, e<70 | case1 | nocut | 2351 → 2365 (Δ +14) | 0.516019 → 0.540439 (Δ +0.02442) | -0.292253 → -0.276993 (Δ +0.01526) | 20.887065 → 23.181049 (Δ +2.294) |  |  | 1.108533 → 1.008554 (Δ -0.09998) | 4.697 → 4.163 (Δ -0.534) | 0.00619 → 0.00589 (Δ -0.0003) |
| i<70, e<70 | case2 | nocut | 2351 → 2365 (Δ +14) | 0.509403 → 0.527447 (Δ +0.01804) | -0.275855 → -0.247288 (Δ +0.02857) | 21.207127 → 23.721234 (Δ +2.514) | 0.064168 → 0.091482 (Δ +0.02731) |  | 1.113754 → 1.014693 (Δ -0.09906) | 4.690 → 4.080 (Δ -0.61) | 0.00617 → 0.00575 (Δ -0.00042) |
| i<70, e<70 | case3 | nocut | 2351 → 2365 (Δ +14) | 0.506349 → 0.510251 (Δ +0.003902) | -0.273183 → -0.208874 (Δ +0.06431) | 21.223976 → 24.409229 (Δ +3.185) | 0.080439 → 0.120432 (Δ +0.03999) | 0.948225 → 1.459056 (Δ +0.5108) | 1.080030 → 0.995939 (Δ -0.08409) | 4.688 → 4.036 (Δ -0.652) | 0.00626 → 0.00574 (Δ -0.00052) |
| i<80, e<80 | case1 | nocut | 3157 → 3171 (Δ +14) | 0.509714 → 0.535336 (Δ +0.02562) | -0.296526 → -0.281377 (Δ +0.01515) | 19.922427 → 22.591398 (Δ +2.669) |  |  | 1.348928 → 1.005973 (Δ -0.343) | 7.018 → 4.723 (Δ -2.295) | 0.00767 → 0.00611 (Δ -0.00156) |
| i<80, e<80 | case2 | nocut | 3157 → 3171 (Δ +14) | 0.507282 → 0.522614 (Δ +0.01533) | -0.290516 → -0.254704 (Δ +0.03581) | 20.017204 → 22.982706 (Δ +2.966) | 0.048075 → 0.086285 (Δ +0.03821) |  | 1.358709 → 1.009917 (Δ -0.3488) | 7.016 → 4.671 (Δ -2.345) | 0.00765 → 0.00603 (Δ -0.00162) |
| i<80, e<80 | case3 | nocut | 3157 → 3171 (Δ +14) | 0.505672 → 0.518047 (Δ +0.01238) | -0.288356 → -0.241989 (Δ +0.04637) | 20.047803 → 23.171001 (Δ +3.123) | 0.057084 → 0.089020 (Δ +0.03194) | 0.959675 → 1.216835 (Δ +0.2572) | 1.342809 → 0.993864 (Δ -0.3489) | 7.016 → 4.658 (Δ -2.358) | 0.00769 → 0.00606 (Δ -0.00163) |
