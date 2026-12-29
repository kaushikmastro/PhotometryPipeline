#!/bin/bash
# Independent refit of one region notebook's 12 Hapke fits (validation only; see
# scripts/analysis/refit_hapke_regions.py). Usage: sbatch -J refit<R> scripts/submit/submit_refit_hapke_regions.sh <R>
# then: refit_hapke_regions.py combine --parts <4 parts> --output results/hapke_case_regions_v3_refit_validation.csv
# The cube is copied to node-local disk first (a read from /scratch hung > 5 min on Dec 29,
# job 27154057); the job stops if the copy fails or its sha256 differs from the source.
# As run on Dec 29 (jobs 27154054-56 without staging, 27154068 with it), the script lived in
# .tmp/hres/refit/submit_refit.sh and printed both hashes without comparing them (they matched).
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=16G
#SBATCH --partition=main
#SBATCH --qos=standard
#SBATCH --time=01:00:00
set -euo pipefail
R=$1
hostname
REPO=/home/kaushim07/photometry_mcmc_env
OUT=${OUT:-$REPO/outputs/refit_hapke}
mkdir -p "$OUT"
source ~/miniforge3/etc/profile.d/conda.sh; conda activate photomc_env
cd "$REPO"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
SRC=/scratch/kaushim07/vesta_data/golden/survey_binned_icq0256_i${R}_e${R}_grv221108_v3_nocut.parquet
STAGE=${TMPDIR:-/tmp}/refit_${SLURM_JOB_ID:-local}; mkdir -p "$STAGE"
DST=$STAGE/$(basename "$SRC")
ok=0
for t in 1 2 3 4 5; do
  if timeout 120 cp "$SRC" "$STAGE/"; then ok=1; break; fi
  echo "copy try $t failed"; sleep 20
done
[ "$ok" = 1 ] || { echo "cube copy failed 5 times" >&2; exit 1; }
a=$(timeout 300 sha256sum "$SRC" | cut -d' ' -f1); b=$(sha256sum "$DST" | cut -d' ' -f1)
echo "sha256 source $a staged $b"
[ "$a" = "$b" ] || { echo "staged cube differs from source" >&2; exit 1; }
/usr/bin/time -v python scripts/analysis/refit_hapke_regions.py fit --region "$R" --cube "$DST" \
  --notebook-csv results/hapke_case_regions.csv --output "$OUT/region_${R}.csv" --workers 16
