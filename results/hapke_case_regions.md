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
| hapke_region_50.ipynb | i<50, e<50 | nocut | case1 | floor | survey_binned_gaskell_dsk256_110825_i50_e50_v2_nocut.parquet | 1017 | 0.523094 ± 0.001755 | -0.289573 ± 0.001496 | 24.334434 ± 0.480996 | not fitted | not fitted | 1.029579 | True |
| hapke_region_50.ipynb | i<50, e<50 | nocut | case1 | robust_binned | survey_binned_gaskell_dsk256_110825_i50_e50_v2_nocut.parquet | 1017 | 0.522229 ± 0.001469 | -0.292541 ± 0.001298 | 24.059573 ± 0.470872 | not fitted | not fitted | 9582.228962 | True |
| hapke_region_50.ipynb | i<50, e<50 | nocut | case1 | statistical | survey_binned_gaskell_dsk256_110825_i50_e50_v2_nocut.parquet | 1017 | 0.522116 ± 0.001456 | -0.292819 ± 0.001284 | 24.244759 ± 0.462889 | not fitted | not fitted | 14829.719345 | True |
| hapke_region_50.ipynb | i<50, e<50 | nocut | case1 | uniform | survey_binned_gaskell_dsk256_110825_i50_e50_v2_nocut.parquet | 1017 | 0.523135 ± 0.001759 | -0.289514 ± 0.001499 | 24.341844 ± 0.481743 | not fitted | not fitted | 0.000033 | True |
| hapke_region_50.ipynb | i<50, e<50 | nocut | case2 | floor | survey_binned_gaskell_dsk256_110825_i50_e50_v2_nocut.parquet | 1017 | 0.498728 ± 0.006387 | -0.248071 ± 0.003739 | 25.230046 ± 0.461033 | not fitted | 0.135371 ± 0.021405 | 1.026942 | True |
| hapke_region_50.ipynb | i<50, e<50 | nocut | case2 | robust_binned | survey_binned_gaskell_dsk256_110825_i50_e50_v2_nocut.parquet | 1017 | 0.511134 ± 0.017623 | -0.264879 ± 0.024602 | 25.074958 ± 0.539962 | not fitted | 0.086196 ± 0.063176 | 9197.152613 | True |
| hapke_region_50.ipynb | i<50, e<50 | nocut | case2 | statistical | survey_binned_gaskell_dsk256_110825_i50_e50_v2_nocut.parquet | 1017 | 0.510881 ± 0.017698 | -0.264663 ± 0.024329 | 25.271069 ± 0.521757 | not fitted | 0.087124 ± 0.063381 | 14154.759364 | True |
| hapke_region_50.ipynb | i<50, e<50 | nocut | case2 | uniform | survey_binned_gaskell_dsk256_110825_i50_e50_v2_nocut.parquet | 1017 | 0.498540 ± 0.006362 | -0.247879 ± 0.003681 | 25.234140 ± 0.462090 | not fitted | 0.136193 ± 0.021322 | 0.000033 | True |
| hapke_region_50.ipynb | i<50, e<50 | nocut | case3 | floor | survey_binned_gaskell_dsk256_110825_i50_e50_v2_nocut.parquet | 1017 | 0.499169 ± 0.033792 | -0.248734 ± 0.039600 | 25.216210 ± 0.635447 | 1.024037 ± 0.304576 | 0.134250 ± 0.095796 | 0.962250 | True |
| hapke_region_50.ipynb | i<50, e<50 | nocut | case3 | robust_binned | survey_binned_gaskell_dsk256_110825_i50_e50_v2_nocut.parquet | 1017 | 0.514975 ± 0.011734 | -0.251864 ± 0.018320 | 26.121780 ± 0.498028 | 1.443570 ± 0.204194 | 0.062735 ± 0.038235 | 8957.940670 | True |
| hapke_region_50.ipynb | i<50, e<50 | nocut | case3 | statistical | survey_binned_gaskell_dsk256_110825_i50_e50_v2_nocut.parquet | 1017 | 0.511045 ± 0.013976 | -0.243811 ± 0.020577 | 26.509997 ± 0.494839 | 1.441391 ± 0.100859 | 0.074848 ± 0.040763 | 13697.331227 | True |
| hapke_region_50.ipynb | i<50, e<50 | nocut | case3 | uniform | survey_binned_gaskell_dsk256_110825_i50_e50_v2_nocut.parquet | 1017 | 0.499304 ± 0.033815 | -0.249016 ± 0.039644 | 25.210568 ± 0.636562 | 1.019947 ± 0.304017 | 0.134211 ± 0.096247 | 0.000033 | True |
| hapke_region_60.ipynb | i<60, e<60 | nocut | case1 | floor | survey_binned_gaskell_dsk256_110825_i60_e60_v2_nocut.parquet | 1627 | 0.519024 ± 0.001252 | -0.290997 ± 0.001131 | 22.051204 ± 0.300674 | not fitted | not fitted | 1.040812 | True |
| hapke_region_60.ipynb | i<60, e<60 | nocut | case1 | robust_binned | survey_binned_gaskell_dsk256_110825_i60_e60_v2_nocut.parquet | 1627 | 0.519846 ± 0.001078 | -0.293618 ± 0.001004 | 22.539776 ± 0.308488 | not fitted | not fitted | 9496.350713 | True |
| hapke_region_60.ipynb | i<60, e<60 | nocut | case1 | statistical | survey_binned_gaskell_dsk256_110825_i60_e60_v2_nocut.parquet | 1627 | 0.519383 ± 0.001072 | -0.293985 ± 0.000999 | 22.519849 ± 0.311041 | not fitted | not fitted | 14660.838266 | True |
| hapke_region_60.ipynb | i<60, e<60 | nocut | case1 | uniform | survey_binned_gaskell_dsk256_110825_i60_e60_v2_nocut.parquet | 1627 | 0.519039 ± 0.001254 | -0.290963 ± 0.001133 | 22.052626 ± 0.301016 | not fitted | not fitted | 0.000036 | True |
| hapke_region_60.ipynb | i<60, e<60 | nocut | case2 | floor | survey_binned_gaskell_dsk256_110825_i60_e60_v2_nocut.parquet | 1627 | 0.500202 ± 0.006937 | -0.255411 ± 0.006398 | 22.774593 ± 0.293307 | not fitted | 0.111678 ± 0.024655 | 1.043082 | True |
| hapke_region_60.ipynb | i<60, e<60 | nocut | case2 | robust_binned | survey_binned_gaskell_dsk256_110825_i60_e60_v2_nocut.parquet | 1627 | 0.508944 ± 0.012129 | -0.268825 ± 0.017831 | 23.262708 ± 0.386215 | not fitted | 0.081594 ± 0.043008 | 9264.870995 | True |
| hapke_region_60.ipynb | i<60, e<60 | nocut | case2 | statistical | survey_binned_gaskell_dsk256_110825_i60_e60_v2_nocut.parquet | 1627 | 0.508191 ± 0.013133 | -0.268462 ± 0.018914 | 23.282254 ± 0.391515 | not fitted | 0.083076 ± 0.046648 | 14235.353831 | True |
| hapke_region_60.ipynb | i<60, e<60 | nocut | case2 | uniform | survey_binned_gaskell_dsk256_110825_i60_e60_v2_nocut.parquet | 1627 | 0.500002 ± 0.006831 | -0.255170 ± 0.006227 | 22.777277 ± 0.293499 | not fitted | 0.112477 ± 0.024282 | 0.000036 | True |
| hapke_region_60.ipynb | i<60, e<60 | nocut | case3 | floor | survey_binned_gaskell_dsk256_110825_i60_e60_v2_nocut.parquet | 1627 | 0.506803 ± 0.017606 | -0.267495 ± 0.024166 | 22.526141 ± 0.412453 | 0.937895 ± 0.065883 | 0.093193 ± 0.065192 | 0.998306 | True |
| hapke_region_60.ipynb | i<60, e<60 | nocut | case3 | robust_binned | survey_binned_gaskell_dsk256_110825_i60_e60_v2_nocut.parquet | 1627 | 0.515525 ± 0.007870 | -0.268594 ± 0.012907 | 23.663581 ± 0.353037 | 1.476324 ± 0.410595 | 0.045536 ± 0.030683 | 9153.120673 | True |
| hapke_region_60.ipynb | i<60, e<60 | nocut | case3 | statistical | survey_binned_gaskell_dsk256_110825_i60_e60_v2_nocut.parquet | 1627 | 0.512855 ± 0.008808 | -0.262953 ± 0.013961 | 23.849647 ± 0.357473 | 1.446374 ± 0.280302 | 0.053307 ± 0.031452 | 13997.853369 | True |
| hapke_region_60.ipynb | i<60, e<60 | nocut | case3 | uniform | survey_binned_gaskell_dsk256_110825_i60_e60_v2_nocut.parquet | 1627 | 0.506860 ± 0.017626 | -0.267658 ± 0.024194 | 22.521380 ± 0.412979 | 0.935022 ± 0.065843 | 0.093225 ± 0.065448 | 0.000036 | True |
| hapke_region_70.ipynb | i<70, e<70 | nocut | case1 | floor | survey_binned_gaskell_dsk256_110825_i70_e70_v2_nocut.parquet | 2351 | 0.516019 ± 0.001033 | -0.292253 ± 0.000958 | 20.887065 ± 0.219587 | not fitted | not fitted | 1.108533 | True |
| hapke_region_70.ipynb | i<70, e<70 | nocut | case1 | robust_binned | survey_binned_gaskell_dsk256_110825_i70_e70_v2_nocut.parquet | 2351 | 0.519301 ± 0.000891 | -0.293729 ± 0.000845 | 22.155343 ± 0.233578 | not fitted | not fitted | 8715.686585 | True |
| hapke_region_70.ipynb | i<70, e<70 | nocut | case1 | statistical | survey_binned_gaskell_dsk256_110825_i70_e70_v2_nocut.parquet | 2351 | 0.518586 ± 0.000883 | -0.294241 ± 0.000839 | 21.963067 ± 0.238253 | not fitted | not fitted | 13271.030204 | True |
| hapke_region_70.ipynb | i<70, e<70 | nocut | case1 | uniform | survey_binned_gaskell_dsk256_110825_i70_e70_v2_nocut.parquet | 2351 | 0.516016 ± 0.001034 | -0.292237 ± 0.000959 | 20.883960 ± 0.219736 | not fitted | not fitted | 0.000043 | True |
| hapke_region_70.ipynb | i<70, e<70 | nocut | case2 | floor | survey_binned_gaskell_dsk256_110825_i70_e70_v2_nocut.parquet | 2351 | 0.509403 ± 0.004292 | -0.275855 ± 0.007962 | 21.207127 ± 0.246353 | not fitted | 0.064168 ± 0.014560 | 1.113754 | True |
| hapke_region_70.ipynb | i<70, e<70 | nocut | case2 | robust_binned | survey_binned_gaskell_dsk256_110825_i70_e70_v2_nocut.parquet | 2351 | 0.507904 ± 0.011070 | -0.269345 ± 0.016087 | 22.760077 ± 0.313362 | not fitted | 0.081709 ± 0.039054 | 8533.719768 | True |
| hapke_region_70.ipynb | i<70, e<70 | nocut | case2 | statistical | survey_binned_gaskell_dsk256_110825_i70_e70_v2_nocut.parquet | 2351 | 0.506992 ± 0.011723 | -0.269280 ± 0.016802 | 22.612706 ± 0.322323 | not fitted | 0.082836 ± 0.041460 | 12944.909091 | True |
| hapke_region_70.ipynb | i<70, e<70 | nocut | case2 | uniform | survey_binned_gaskell_dsk256_110825_i70_e70_v2_nocut.parquet | 2351 | 0.509685 ± 0.004064 | -0.276405 ± 0.007642 | 21.193893 ± 0.244880 | not fitted | 0.063143 ± 0.013733 | 0.000042 | True |
| hapke_region_70.ipynb | i<70, e<70 | nocut | case3 | floor | survey_binned_gaskell_dsk256_110825_i70_e70_v2_nocut.parquet | 2351 | 0.506349 ± 0.014132 | -0.273183 ± 0.020118 | 21.223976 ± 0.325428 | 0.948225 ± 0.061086 | 0.080439 ± 0.056039 | 1.080030 | True |
| hapke_region_70.ipynb | i<70, e<70 | nocut | case3 | robust_binned | survey_binned_gaskell_dsk256_110825_i70_e70_v2_nocut.parquet | 2351 | 0.513200 ± 0.007719 | -0.268726 ± 0.012220 | 23.040525 ± 0.284615 | 1.426650 ± 0.325993 | 0.048904 ± 0.029469 | 8451.646061 | True |
| hapke_region_70.ipynb | i<70, e<70 | nocut | case3 | statistical | survey_binned_gaskell_dsk256_110825_i70_e70_v2_nocut.parquet | 2351 | 0.510964 ± 0.008137 | -0.264674 ± 0.012670 | 23.024021 ± 0.291328 | 1.436540 ± 0.257294 | 0.053444 ± 0.029087 | 12768.112834 | True |
| hapke_region_70.ipynb | i<70, e<70 | nocut | case3 | uniform | survey_binned_gaskell_dsk256_110825_i70_e70_v2_nocut.parquet | 2351 | 0.506391 ± 0.014139 | -0.273330 ± 0.020130 | 21.217457 ± 0.325699 | 0.945594 ± 0.061120 | 0.080452 ± 0.056211 | 0.000042 | True |
| hapke_region_80.ipynb | i<80, e<80 | nocut | case1 | floor | survey_binned_gaskell_dsk256_110825_i80_e80_v2_nocut.parquet | 3157 | 0.509714 ± 0.001131 | -0.296526 ± 0.001071 | 19.922427 ± 0.221793 | not fitted | not fitted | 1.348928 | True |
| hapke_region_80.ipynb | i<80, e<80 | nocut | case1 | robust_binned | survey_binned_gaskell_dsk256_110825_i80_e80_v2_nocut.parquet | 3157 | 0.519721 ± 0.000828 | -0.293497 ± 0.000783 | 22.485723 ± 0.204220 | not fitted | not fitted | 8352.080123 | True |
| hapke_region_80.ipynb | i<80, e<80 | nocut | case1 | statistical | survey_binned_gaskell_dsk256_110825_i80_e80_v2_nocut.parquet | 3157 | 0.518519 ± 0.000798 | -0.294249 ± 0.000766 | 21.888582 ± 0.208556 | not fitted | not fitted | 12013.562225 | True |
| hapke_region_80.ipynb | i<80, e<80 | nocut | case1 | uniform | survey_binned_gaskell_dsk256_110825_i80_e80_v2_nocut.parquet | 3157 | 0.509574 ± 0.001138 | -0.296573 ± 0.001078 | 19.877409 ± 0.223253 | not fitted | not fitted | 0.000081 | True |
| hapke_region_80.ipynb | i<80, e<80 | nocut | case2 | floor | survey_binned_gaskell_dsk256_110825_i80_e80_v2_nocut.parquet | 3157 | 0.507282 ± 0.002768 | -0.290516 ± 0.005695 | 20.017204 ± 0.233035 | not fitted | 0.048075 ± 0.008150 | 1.358709 | True |
| hapke_region_80.ipynb | i<80, e<80 | nocut | case2 | robust_binned | survey_binned_gaskell_dsk256_110825_i80_e80_v2_nocut.parquet | 3157 | 0.508052 ± 0.010597 | -0.269311 ± 0.015295 | 23.021551 ± 0.281789 | not fitted | 0.081796 ± 0.037261 | 8198.124212 | True |
| hapke_region_80.ipynb | i<80, e<80 | nocut | case2 | statistical | survey_binned_gaskell_dsk256_110825_i80_e80_v2_nocut.parquet | 3157 | 0.506713 ± 0.011033 | -0.269416 ± 0.015729 | 22.497787 ± 0.291196 | not fitted | 0.082953 ± 0.038948 | 11763.346883 | True |
| hapke_region_80.ipynb | i<80, e<80 | nocut | case2 | uniform | survey_binned_gaskell_dsk256_110825_i80_e80_v2_nocut.parquet | 3157 | 0.507227 ± 0.002761 | -0.290766 ± 0.005694 | 19.968989 ± 0.234446 | not fitted | 0.047786 ± 0.008108 | 0.000081 | True |
| hapke_region_80.ipynb | i<80, e<80 | nocut | case3 | floor | survey_binned_gaskell_dsk256_110825_i80_e80_v2_nocut.parquet | 3157 | 0.505672 ± 0.012710 | -0.288356 ± 0.019235 | 20.047803 ± 0.316687 | 0.959675 ± 0.293107 | 0.057084 ± 0.060171 | 1.342809 | True |
| hapke_region_80.ipynb | i<80, e<80 | nocut | case3 | robust_binned | survey_binned_gaskell_dsk256_110825_i80_e80_v2_nocut.parquet | 3157 | 0.512616 ± 0.007538 | -0.267552 ± 0.011763 | 23.273018 ± 0.254756 | 1.441242 ± 0.300645 | 0.049818 ± 0.028089 | 8121.469286 | True |
| hapke_region_80.ipynb | i<80, e<80 | nocut | case3 | statistical | survey_binned_gaskell_dsk256_110825_i80_e80_v2_nocut.parquet | 3157 | 0.510515 ± 0.007699 | -0.265322 ± 0.011891 | 22.850200 ± 0.261696 | 1.428135 ± 0.241134 | 0.053621 ± 0.027564 | 11632.091491 | True |
| hapke_region_80.ipynb | i<80, e<80 | nocut | case3 | uniform | survey_binned_gaskell_dsk256_110825_i80_e80_v2_nocut.parquet | 3157 | 0.505614 ± 0.012758 | -0.288591 ± 0.019323 | 20.000349 ± 0.318662 | 0.958734 ± 0.298737 | 0.056841 ± 0.060610 | 0.000081 | True |

## Fit quality, systematic floor and residual budget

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
