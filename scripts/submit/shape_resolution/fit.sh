#!/bin/bash
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=16 --mem=16G
#SBATCH --partition=main --qos=standard --time=01:00:00
#SBATCH --output=/home/kaushim07/photometry_mcmc_env/logs/%x_%j.out
# usage: sbatch -J shape_fit<X> scripts/submit/shape_resolution/fit.sh <checkout> <50|60|70|80>
# Case 1 (statistical, floor) on the three 50-image cubes of one region, plus the full v3 cube as
# a control against the notebook values in results/hapke_case_regions.csv.
W=$1; X=$2; . $W/scripts/submit/shape_resolution/common.sh
L=${TMPDIR:-/tmp}/shape_fit_$SLURM_JOB_ID; mkdir -p $L
A="v3_full=$L/survey_binned_icq0256_i${X}_e${X}_grv221108_v3_nocut.parquet"
stage $D/golden/survey_binned_icq0256_i${X}_e${X}_grv221108_v3_nocut.parquet $L/
for q in 0256 0512 1024; do f=survey50_icq${q}_i${X}_e${X}_nocut.parquet; stage $C/$f $L/; A="$A icq$q=$L/$f"; done
python -u scripts/analysis/fit_shape_resolution.py --region $X --cubes $A --notebook-csv results/hapke_case_regions.csv \
  --workers 16 --output $L/fit.csv; RC=$?
# a failed control (exit 5) keeps its fits out of the results
[ $RC = 0 ] || exit $RC
put $L/fit.csv $O/fit_region_$X.csv
