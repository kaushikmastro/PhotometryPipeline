#!/bin/bash
# Tests A and B against Li et al. (2013) for one region cube (scripts/analysis/li2013_comparison.py).
# Usage, from the checkout to run: sbatch -J li2013_<R> scripts/submit/submit_li2013_comparison.sh <R>
# then, once all four are done: python scripts/analysis/li2013_comparison.py combine
#   --partdir <OUT> --results results
# The cube is staged to node-local disk and its sha256 compared with the source. Nothing is
# overwritten. Exit 3 = the control (free Case 1 fit) did not reproduce the notebook CSV.
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=16G
#SBATCH --partition=main
#SBATCH --qos=standard
#SBATCH --time=01:00:00
set -euo pipefail
R=$1
REPO=${SLURM_SUBMIT_DIR:?submit with sbatch}
OUT=${OUT:-$REPO/outputs/li2013}
hostname
source ~/miniforge3/etc/profile.d/conda.sh; conda activate photomc_env
cd "$REPO"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
SRC=/scratch/kaushim07/vesta_data/golden/survey_binned_icq0256_i${R}_e${R}_grv221108_v3_nocut.parquet
STAGE=${TMPDIR:-/tmp}/li2013_${SLURM_JOB_ID}; mkdir -p "$STAGE"
trap 'rm -rf "$STAGE"' EXIT
ok=0
for t in 1 2 3 4 5; do
  if timeout 120 cp "$SRC" "$STAGE/"; then ok=1; break; fi
  echo "copy try $t failed"; sleep 20
done
[ "$ok" = 1 ] || { echo "cube copy failed 5 times" >&2; exit 1; }
DST=$STAGE/$(basename "$SRC")
a=$(timeout 300 sha256sum "$SRC" | cut -d' ' -f1); b=$(sha256sum "$DST" | cut -d' ' -f1)
echo "sha256 source $a staged $b"
[ "$a" = "$b" ] || { echo "staged cube differs from source" >&2; exit 1; }
time python scripts/analysis/li2013_comparison.py region --region "$R" --cube "$DST" \
  --notebook-csv results/hapke_case_regions.csv --outdir "$OUT" --workers 16
