#!/bin/bash
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=8 --mem=64G
#SBATCH --partition=main --qos=standard --time=01:00:00
#SBATCH --output=/home/kaushim07/photometry_mcmc_env/logs/%x_%j.out
# usage: sbatch -J shape_cubes_icq<q> scripts/submit/shape_resolution/cubes.sh <checkout> <0256|0512|1024>
# Four cubes of one shape (i,e < 50/60/70/80), as the v3 nocut cubes; the same common_pass.csv for
# every shape. One stage directory per shape, so no file can come from another shape.
W=$1; q=$2; . $W/scripts/submit/shape_resolution/common.sh
[ $q = 0256 ] && SRC=$V3 || SRC=$G/icq$q/survey
L=${TMPDIR:-/tmp}/shape_cubes_${q}_$SLURM_JOB_ID; mkdir -p $L; RC=0
for X in 50 60 70 80; do
  python -u scripts/extract/build_golden_from_geometry.py --geometry-dir $SRC --orientation-csv $O/common_pass.csv \
    --incidence $X --emission $X --min-iof-cos 0 --threads 8 --memory 50GB --stage-dir $L/stage \
    --output $C/survey50_icq${q}_i${X}_e${X}_nocut.parquet || RC=1
done
exit $RC
