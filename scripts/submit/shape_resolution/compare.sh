#!/bin/bash
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=8 --mem=48G
#SBATCH --partition=main --qos=standard --time=01:30:00
#SBATCH --output=/home/kaushim07/photometry_mcmc_env/logs/%x_%j.out
# usage: sbatch -J shape_cmp_<a>_<b> scripts/submit/shape_resolution/compare.sh <checkout> <a> <b>
# Per-pixel |di|, |de| between two shapes (same image, row, column), compare_geometry_sets.py.
W=$1; a=$2; b=$3; . $W/scripts/submit/shape_resolution/common.sh
L=${TMPDIR:-/tmp}/shape_cmp_$SLURM_JOB_ID; ARGS=""
for q in $a $b; do mkdir -p $L/$q; [ $q = 0256 ] && SRC=$V3 || SRC=$G/icq$q/survey
  for i in $(ids50); do stage $SRC/${i}_geometry.parquet $L/$q/; done; done
for X in 50 60 70 80; do ARGS="$ARGS --cube-old $X=$C/survey50_icq${a}_i${X}_e${X}_nocut.parquet --cube-new $X=$C/survey50_icq${b}_i${X}_e${X}_nocut.parquet"; done
python -u scripts/diagnostics/compare_geometry_sets.py --old-dir $L/$a --new-dir $L/$b --images $O/common_pass.csv \
  $ARGS --min-iof-cos 0 --output $L/compare.json && put $L/compare.json $O/compare_icq${a}_icq${b}.json
