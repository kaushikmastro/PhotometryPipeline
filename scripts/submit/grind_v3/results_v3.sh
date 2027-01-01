#!/bin/bash
#SBATCH --job-name=results_v3 --nodes=1 --ntasks=1
#SBATCH --comment=shape_grind --no-requeue
# usage: submit_allowed.sh -J results_<shape> scripts/submit/grind_v3/results_v3.sh --shape <q> [--phase <p>] [--checkout <dir>] <output csv (new)>
# Hapke fits of the four cubes of a grind (scripts/analysis/golden_results_table.py). Exit 6, 7, 9: shape_common.sh.
set -u
SHAPE=icq0256; PHASE=survey; W=${GRIND_CHECKOUT:-}
while [[ "${1:-}" == --* ]]; do case "$1" in --shape) SHAPE=$2;; --phase) PHASE=$2;; --checkout) W=$2;; *) echo "unknown option $1"; exit 1;; esac; shift 2; done
[ -n "$W" ] && [ $# = 1 ] || { echo "need the options and <output csv>, got: $*"; exit 1; }
. $W/scripts/submit/shape_common.sh
guard_node
[ -e "$1" ] && { echo "$1 exists (no overwrite)"; exit 1; }
source "$CONDA_SH"; conda activate "$CONDA_ENV"; cd $W; hostname; git rev-parse --short HEAD
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
L=${TMPDIR:-/tmp}/results_$SLURM_JOB_ID; mkdir -p $L; c=()
for X in 50 60 70 80; do n=${PHASE}_binned_${SHAPE}_i${X}_e${X}_grv221108_v3_nocut.parquet
  stage $GOLDEN_ROOT/$n $L && sha $GOLDEN_ROOT/$n && [ "$SHA" = "$(sha256sum $L/$n | cut -c1-64)" ] || { echo "cannot stage $n"; exit 1; }; c+=($L/$n); done
once 14400 python -u scripts/analysis/golden_results_table.py --cubes "${c[@]}" --output "$1" --workers ${SLURM_CPUS_PER_TASK:-8}
