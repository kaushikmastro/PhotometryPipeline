#!/bin/bash
#SBATCH --job-name=pole_retrace
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=4 --mem=16G
#SBATCH --partition=main --qos=standard --time=02:00:00
#SBATCH --output=/home/kaushim07/photometry_mcmc_env/logs/pole_retrace_%x_%j.out
# usage: sbatch -J retrace_<v> [--dependency=afterok:<verify job>] scripts/submit/submit_pole_retrace.sh <variant: a1|a2|c|v2>
# Re-trace 10 Survey images with a test PCK into node-local disk, compare i/e with v2, run the
# registration check, then copy the traced geometry to a NEW scratch dir (never overwrites).
# PCKs first: python scripts/diagnostics/pole_retrace.py verify --pck-dir <R>/pck (compute node).
set -u
V=$1
cd /home/kaushim07/photometry_mcmc_env
hostname; git rev-parse HEAD; git status --porcelain -- scripts/diagnostics
D=/scratch/kaushim07/vesta_data
R=$D/geometry/pole_retrace_20261223
IMGS="FC21B0005087_11230053333F1B FC21B0006517_11238210317F1B FC21B0006525_11238221117F1B FC21B0006713_11241161536F1C FC21B0004223_11224173543F1C FC21B0004073_11224092401F1F FC21B0004033_11224052401F1F FC21B0004516_11226151409F1D FC21B0004674_11227025424F1D FC21B0005047_11230013331F1B"
L=${TMPDIR:-/tmp}/pole_retrace_$SLURM_JOB_ID; mkdir -p $L/raw/survey $L/v2geom $L/out
stage () { for k in 1 2 3; do timeout 240 cp "$1" "$2" && return 0; echo "retry $k $1"; done; echo "FAILED $1"; exit 1; }
for id in $IMGS; do
  stage $D/geometry/gaskell_dsk256_110825_v2/survey/${id}_geometry.parquet $L/v2geom/
  for e in IMG LBL; do stage $D/calibrated_raw_images/survey/$id.$e $L/raw/survey/; done
done
echo "staged: $(ls $L/v2geom | wc -l) parquets, $(ls $L/raw/survey | wc -l) raw files"
source ~/miniforge3/etc/profile.d/conda.sh; conda activate photomc_env
O=outputs/pole_retrace/$V
if [ -e $O/results.csv ]; then echo "$O/results.csv exists; use a new variant name (no overwrite)"; exit 1; fi
mkdir -p $O; RC=0
if [ "$V" = v2 ]; then
  python -u scripts/diagnostics/check_registration.py --catalog outputs/pole_check/catalog.csv \
      --images $IMGS --geometry-dir $L/v2geom --raw-dir $L/raw/survey --output-dir $O || exit 1
  exit 0
fi
stage $R/pck/vesta_pole_test_$V.tpc $L/
P=$L/vesta_pole_test_$V.tpc
python -u scripts/diagnostics/pole_retrace.py trace --variant $V --pck $P --images $IMGS \
    --raw-dir $L/raw/survey --local-root $L/out || exit 1
python -u scripts/diagnostics/pole_retrace.py compare --images $IMGS --v2-dir $L/v2geom \
    --variant-dir $L/out/$V/survey --output $O/delta_ie.csv || exit 1
cp $L/out/$V/retrace_manifest.json $O/
python -u scripts/diagnostics/check_registration.py --catalog outputs/pole_check/catalog.csv \
    --images $IMGS --geometry-dir $L/out/$V/survey --raw-dir $L/raw/survey \
    --extra-kernel $P --output-dir $O || { echo "CHECK FAILED"; RC=1; }
# keep the traced geometry: new directory only
if [ ! -e $R/$V ] && mkdir $R/$V.partial 2>/dev/null; then
  if timeout 900 cp -r $L/out/$V/. $R/$V.partial/ && mv $R/$V.partial $R/$V; then echo "copied to $R/$V"
  else echo "COPY TO SCRATCH FAILED: $R/$V.partial is incomplete; node-local data is purged at job end"; RC=1; fi
else
  echo "$R/$V or $R/$V.partial exists; not copying (no overwrite)"; RC=1
fi
exit $RC
