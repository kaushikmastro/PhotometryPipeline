#!/bin/bash
#SBATCH --job-name=cubes_v3 --nodes=1 --ntasks=1 --cpus-per-task=16 --mem=110G
#SBATCH --partition=main --qos=standard --time=08:00:00
#SBATCH --output=/home/kaushim07/photometry_mcmc_env/logs/%x_%j.out
# usage: sbatch -J cubes_<shape> scripts/submit/grind_v3/cubes_v3.sh --shape icq0512|icq1024 [--checkout <dir>] [<image list csv>]
# Golden cubes from a v3 Survey geometry: --min-iof-cos 0, i,e < 50/60/70/80, otherwise the
# builder's defaults (as the v2 nocut cubes). Images: the list of common_pass.py (PASS in all three
# shapes) if given, else the PASS images of the shape's own manifest (how icq0256 was built).
# Built on node-local disk, then copied to $C (tmp name, sha256 check, rename; never overwrite).
set -u
M=/home/kaushim07/photometry_mcmc_env; SHAPE=icq0256; W=$M
while [[ "${1:-}" == --* ]]; do case "$1" in --shape) SHAPE=$2;; --checkout) W=$2;; *) echo "unknown option $1"; exit 1;; esac; shift 2; done
. $W/scripts/submit/shape_common.sh
[ $# -le 1 ] || { echo "at most one image list after the options, got: $*"; exit 1; }
guard_node
cd $W; hostname; git rev-parse --short HEAD; echo "shape $SHAPE"
V=/scratch/kaushim07/vesta_data/geometry/grv221108_${SHAPE}_v3; C=/scratch/kaushim07/vesta_data/golden
IMGS=${1:-$V/orientation_manifest.csv}; echo "images: $IMGS"
[ $SHAPE = icq0256 ] || [ $# = 1 ] || { echo "$SHAPE needs the common image list (common_pass.py)"; exit 1; }
L=${TMPDIR:-/tmp}/cubes_v3_$SLURM_JOB_ID; mkdir -p $L/out
for X in 50 60 70 80; do f=$C/survey_binned_${SHAPE}_i${X}_e${X}_grv221108_v3_nocut.parquet
  [ -e $f ] && { echo "$f exists (no overwrite)"; exit 1; }; done
source ~/miniforge3/etc/profile.d/conda.sh; conda activate photomc_env
[ $SHAPE = icq0256 ] || python scripts/submit/grind_v3/common_pass.py --geometry-root /scratch/kaushim07/vesta_data/geometry \
  --check $IMGS || { echo "$IMGS is not the list of images PASS in all three shapes"; exit 1; }
RC=0
for X in 50 60 70 80; do n=survey_binned_${SHAPE}_i${X}_e${X}_grv221108_v3_nocut.parquet; t=$(date +%s)
  python -u scripts/extract/build_golden_from_geometry.py --geometry-dir $V/survey \
      --orientation-csv $IMGS --incidence $X --emission $X --min-iof-cos 0 \
      --threads 16 --memory 90GB --stage-dir $L/stage --output $L/out/$n || { echo "CUBE FAILED $X"; RC=1; continue; }
  echo "cube $X built in $(( $(date +%s) - t )) s"
  put $L/out/$n $C/$n && echo "copied $C/$n" || { echo "COPY FAILED $n"; RC=4; }
done
echo "CUBES rc=$RC"; exit $RC
