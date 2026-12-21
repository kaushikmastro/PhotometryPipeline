# Hapke fit results by region

Generated from `hapke_case_regions.csv` by `scripts/analysis/extract_notebook_results.py`;
do not edit by hand. Values are copied verbatim from the notebooks' saved
outputs; a blank cell means the notebook did not print that value. B0/h
"not fitted" means they were held fixed, but their values were not printed.
Uncertainties are 1σ from `LeastSquaresFitter` (covariance scaled by χ²ν).
The CSV also has slopes, bias, BIC, the full CV budget and provenance
(notebook sha256 and commit, Hapke module path, cube path).

## Fit parameters

| notebook | region | dark cut | case | weighting | cube | n_bins | w | g | θ̄ (°) | B0 | h | χ²ν | converged |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| hapke_region_50.ipynb | i<50, e<50 | cos0.0156 | case1 | floor | survey_binned_gaskell_dsk256_110825_i50_e50_iqr_v2_provisional.parquet | 1017 | 0.523913 ± 0.001721 | -0.287923 ± 0.001470 | 24.186194 ± 0.476052 | not fitted | not fitted | 1.034225 | True |
| hapke_region_50.ipynb | i<50, e<50 | cos0.0156 | case1 | robust_binned | survey_binned_gaskell_dsk256_110825_i50_e50_iqr_v2_provisional.parquet | 1017 | 0.523295 ± 0.001434 | -0.290726 ± 0.001262 | 23.936317 ± 0.465772 | not fitted | not fitted | 7985.497175 | True |
| hapke_region_50.ipynb | i<50, e<50 | cos0.0156 | case1 | statistical | survey_binned_gaskell_dsk256_110825_i50_e50_iqr_v2_provisional.parquet | 1017 | 0.522969 ± 0.001426 | -0.291076 ± 0.001254 | 24.002274 ± 0.462316 | not fitted | not fitted | 12620.021482 | True |
| hapke_region_50.ipynb | i<50, e<50 | cos0.0156 | case1 | uniform | survey_binned_gaskell_dsk256_110825_i50_e50_iqr_v2_provisional.parquet | 1017 | 0.523954 ± 0.001725 | -0.287864 ± 0.001473 | 24.193771 ± 0.476820 | not fitted | not fitted | 0.000032 | True |
| hapke_region_60.ipynb | i<60, e<60 | cos0.0156 | case1 | floor | survey_binned_gaskell_dsk256_110825_i60_e60_iqr_v2_provisional.parquet | 1627 | 0.518642 ± 0.001269 | -0.291046 ± 0.001154 | 21.568423 ± 0.314547 | not fitted | not fitted | 1.066500 | True |
| hapke_region_60.ipynb | i<60, e<60 | cos0.0156 | case1 | robust_binned | survey_binned_gaskell_dsk256_110825_i60_e60_iqr_v2_provisional.parquet | 1627 | 0.519237 ± 0.001102 | -0.293841 ± 0.001034 | 21.938007 ± 0.330665 | not fitted | not fitted | 10391.147414 | True |
| hapke_region_60.ipynb | i<60, e<60 | cos0.0156 | case1 | statistical | survey_binned_gaskell_dsk256_110825_i60_e60_iqr_v2_provisional.parquet | 1627 | 0.518877 ± 0.001102 | -0.294040 ± 0.001034 | 21.860177 ± 0.334018 | not fitted | not fitted | 16578.598538 | True |
| hapke_region_60.ipynb | i<60, e<60 | cos0.0156 | case1 | uniform | survey_binned_gaskell_dsk256_110825_i60_e60_iqr_v2_provisional.parquet | 1627 | 0.518657 ± 0.001271 | -0.291014 ± 0.001155 | 21.569845 ± 0.314867 | not fitted | not fitted | 0.000039 | True |
| hapke_region_70.ipynb | i<70, e<70 | cos0.0156 | case1 | floor | survey_binned_gaskell_dsk256_110825_i70_e70_iqr_v2_provisional.parquet | 2351 | 0.514865 ± 0.001049 | -0.292857 ± 0.000989 | 19.915959 ± 0.232674 | not fitted | not fitted | 1.213665 | True |
| hapke_region_70.ipynb | i<70, e<70 | cos0.0156 | case1 | robust_binned | survey_binned_gaskell_dsk256_110825_i70_e70_iqr_v2_provisional.parquet | 2351 | 0.518220 ± 0.000934 | -0.294216 ± 0.000899 | 21.192304 ± 0.259226 | not fitted | not fitted | 10444.444199 | True |
| hapke_region_70.ipynb | i<70, e<70 | cos0.0156 | case1 | statistical | survey_binned_gaskell_dsk256_110825_i70_e70_iqr_v2_provisional.parquet | 2351 | 0.517849 ± 0.000939 | -0.294305 ± 0.000905 | 21.026947 ± 0.264770 | not fitted | not fitted | 16910.782627 | True |
| hapke_region_70.ipynb | i<70, e<70 | cos0.0156 | case1 | uniform | survey_binned_gaskell_dsk256_110825_i70_e70_iqr_v2_provisional.parquet | 2351 | 0.514863 ± 0.001050 | -0.292840 ± 0.000990 | 19.912841 ± 0.232804 | not fitted | not fitted | 0.000048 | True |
| hapke_region_80.ipynb | i<80, e<80 | cos0.0156 | case1 | floor | survey_binned_gaskell_dsk256_110825_i80_e80_iqr_v2_provisional.parquet | 3157 | 0.506551 ± 0.001078 | -0.298594 ± 0.001070 | 17.687753 ± 0.224533 | not fitted | not fitted | 1.795859 | True |
| hapke_region_80.ipynb | i<80, e<80 | cos0.0156 | case1 | robust_binned | survey_binned_gaskell_dsk256_110825_i80_e80_iqr_v2_provisional.parquet | 3157 | 0.517756 ± 0.000878 | -0.294548 ± 0.000853 | 20.973710 ± 0.233559 | not fitted | not fitted | 10904.502741 | True |
| hapke_region_80.ipynb | i<80, e<80 | cos0.0156 | case1 | statistical | survey_binned_gaskell_dsk256_110825_i80_e80_iqr_v2_provisional.parquet | 3157 | 0.517236 ± 0.000889 | -0.294666 ± 0.000870 | 20.659357 ± 0.243253 | not fitted | not fitted | 17772.041668 | True |
| hapke_region_80.ipynb | i<80, e<80 | cos0.0156 | case1 | uniform | survey_binned_gaskell_dsk256_110825_i80_e80_iqr_v2_provisional.parquet | 3157 | 0.506384 ± 0.001083 | -0.298647 ± 0.001076 | 17.625921 ± 0.225775 | not fitted | not fitted | 0.000089 | True |
| hapke_region_70.ipynb | i<70, e<70 | nocut | case1 | floor | survey_binned_gaskell_dsk256_110825_i70_e70_v2_nocut.parquet | 2351 | 0.516019 ± 0.001033 | -0.292253 ± 0.000958 | 20.887065 ± 0.219587 | not fitted | not fitted | 1.108533 | True |
| hapke_region_70.ipynb | i<70, e<70 | nocut | case1 | robust_binned | survey_binned_gaskell_dsk256_110825_i70_e70_v2_nocut.parquet | 2351 | 0.519301 ± 0.000891 | -0.293729 ± 0.000845 | 22.155343 ± 0.233578 | not fitted | not fitted | 8715.686585 | True |
| hapke_region_70.ipynb | i<70, e<70 | nocut | case1 | statistical | survey_binned_gaskell_dsk256_110825_i70_e70_v2_nocut.parquet | 2351 | 0.518586 ± 0.000883 | -0.294241 ± 0.000839 | 21.963067 ± 0.238253 | not fitted | not fitted | 13271.030204 | True |
| hapke_region_70.ipynb | i<70, e<70 | nocut | case1 | uniform | survey_binned_gaskell_dsk256_110825_i70_e70_v2_nocut.parquet | 2351 | 0.516016 ± 0.001034 | -0.292237 ± 0.000959 | 20.883960 ± 0.219736 | not fitted | not fitted | 0.000043 | True |

## Fit quality, systematic floor and residual budget

| notebook | region | dark cut | case | weighting | CV-RMSE % | fRMS % | CV_trend % | CV_other % | floor (I/F) | floor % median | budget: geometry % | budget: leftover % | leftover / noise | noise of bin means % |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| hapke_region_50.ipynb | i<50, e<50 | cos0.0156 | case1 | floor | 3.4138 | 3.4202 | 0.6210 | 3.3569 | 0.00554 | 3.3 | 1.82 | 2.89 | 46 | 0.063 |
| hapke_region_50.ipynb | i<50, e<50 | cos0.0156 | case1 | robust_binned | 3.4541 | 3.4516 | 0.7299 | 3.3761 |  |  |  |  |  |  |
| hapke_region_50.ipynb | i<50, e<50 | cos0.0156 | case1 | statistical | 3.4522 | 3.4612 | 0.7213 | 3.3760 |  |  |  |  |  |  |
| hapke_region_50.ipynb | i<50, e<50 | cos0.0156 | case1 | uniform | 3.4138 | 3.4200 | 0.6213 | 3.3568 |  |  |  |  |  |  |
| hapke_region_60.ipynb | i<60, e<60 | cos0.0156 | case1 | floor | 4.1132 | 4.6003 | 1.1001 | 3.9634 | 0.00601 | 4.0 | 2.54 | 3.23 | 49 | 0.067 |
| hapke_region_60.ipynb | i<60, e<60 | cos0.0156 | case1 | robust_binned | 4.1624 | 4.7004 | 1.2342 | 3.9752 |  |  |  |  |  |  |
| hapke_region_60.ipynb | i<60, e<60 | cos0.0156 | case1 | statistical | 4.1595 | 4.6958 | 1.2161 | 3.9778 |  |  |  |  |  |  |
| hapke_region_60.ipynb | i<60, e<60 | cos0.0156 | case1 | uniform | 4.1132 | 4.5999 | 1.1001 | 3.9634 |  |  |  |  |  |  |
| hapke_region_70.ipynb | i<70, e<70 | cos0.0156 | case1 | floor | 4.9397 | 6.5189 | 2.0001 | 4.5166 | 0.00626 | 4.6 | 3.40 | 3.58 | 41 | 0.088 |
| hapke_region_70.ipynb | i<70, e<70 | cos0.0156 | case1 | robust_binned | 5.0118 | 6.7983 | 2.3033 | 4.4512 |  |  |  |  |  |  |
| hapke_region_70.ipynb | i<70, e<70 | cos0.0156 | case1 | statistical | 5.0017 | 6.7562 | 2.2638 | 4.4601 |  |  |  |  |  |  |
| hapke_region_70.ipynb | i<70, e<70 | cos0.0156 | case1 | uniform | 4.9397 | 6.5181 | 1.9994 | 4.5169 |  |  |  |  |  |  |
| hapke_region_80.ipynb | i<80, e<80 | cos0.0156 | case1 | floor | 7.2724 | 12.0351 | 4.4181 | 5.7765 | 0.00700 | 5.7 | 5.72 | 4.50 | 22 | 0.202 |
| hapke_region_80.ipynb | i<80, e<80 | cos0.0156 | case1 | robust_binned | 7.4839 | 12.6868 | 5.2171 | 5.3657 |  |  |  |  |  |  |
| hapke_region_80.ipynb | i<80, e<80 | cos0.0156 | case1 | statistical | 7.4462 | 12.5726 | 5.1305 | 5.3966 |  |  |  |  |  |  |
| hapke_region_80.ipynb | i<80, e<80 | cos0.0156 | case1 | uniform | 7.2723 | 12.0246 | 4.4030 | 5.7879 |  |  |  |  |  |  |
| hapke_region_70.ipynb | i<70, e<70 | nocut | case1 | floor | 4.6970 | 5.9961 | 1.4921 | 4.4537 | 0.00619 | 4.6 | 3.00 | 3.62 | 38 | 0.095 |
| hapke_region_70.ipynb | i<70, e<70 | nocut | case1 | robust_binned | 4.7757 | 6.3064 | 1.7960 | 4.4251 |  |  |  |  |  |  |
| hapke_region_70.ipynb | i<70, e<70 | nocut | case1 | statistical | 4.7685 | 6.2736 | 1.7516 | 4.4351 |  |  |  |  |  |  |
| hapke_region_70.ipynb | i<70, e<70 | nocut | case1 | uniform | 4.6970 | 5.9952 | 1.4914 | 4.4539 |  |  |  |  |  |  |
