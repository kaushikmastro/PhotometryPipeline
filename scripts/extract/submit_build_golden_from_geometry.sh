#!/bin/bash
# SLURM wrapper for build_golden_from_geometry.py. All arguments are passed through;
# inputs are staged to node-local disk (Lustre reads on /scratch can hang).
#
#   sbatch scripts/extract/submit_build_golden_from_geometry.sh \
#       --geometry-dir data/geometry/gaskell_dsk256_110825_v2/survey \
#       --orientation-csv data/geometry/gaskell_dsk256_110825_v2/orientation_recheck_1eda8de.csv \
#       --incidence 50 --emission 50 --output data/golden/<name>.parquet
#SBATCH --job-name=golden_geom
#SBATCH --output=logs/golden_geom_%j.out
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --partition=main
#SBATCH --qos=standard
set -euo pipefail
source "$HOME/miniforge3/etc/profile.d/conda.sh"
conda activate photomc_env
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../..}"
STAGE="${SLURM_TMPDIR:-${TMPDIR:-/tmp}}/golden_stage"
python -u scripts/extract/build_golden_from_geometry.py --stage-dir "$STAGE" "$@"
