#!/bin/bash
#SBATCH --job-name=pole_retrace_mk
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=4 --mem=16G
#SBATCH --partition=main --qos=standard --time=03:00:00
#SBATCH --output=/home/kaushim07/photometry_mcmc_env/logs/pole_retrace_%x_%j.out
# usage: sbatch -J retrace_<name> scripts/submit/submit_pole_retrace_mk.sh \
#            <name> <metakernel|none> <orientation-pck|none> <images-file> [<earlier traced dir>]
#   name            outputs/pole_retrace/<name>/ and <R>/<name>/ (both must be new)
#   metakernel none the v2 geometry as it is: registration check only, no trace
#   images-file     image ids in the first CSV column ('#' lines skipped)
#   earlier dir     <R>/<variant>, traced with the same metakernel: its images are checked
#                   together with the new ones into outputs/pole_retrace/<name>_all/
# Re-trace with the metakernel into node-local disk, compare i/e with v2, run the
# registration check with the same metakernel, then copy the traced geometry to a NEW
# scratch dir (never overwrites).
# SNAP=1 in the environment: evaluate each image at the nearest FC2 CK epoch (needed with
# dawn_v16.tf + the grv221108 FC2 CK, which has one instant per image ~0.2 s from our ET).
set -u
N=$1; MK=$2; OP=$3; LIST=$4; ADD=${5:-}
SNAPF=""; [ "${SNAP:-0}" = 1 ] && SNAPF="--snap-et-to-fc2-ck"; echo "snap: ${SNAPF:-no}"
cd /home/kaushim07/photometry_mcmc_env
hostname; git rev-parse HEAD; git status --porcelain -- scripts/diagnostics scripts/submit
D=/scratch/kaushim07/vesta_data
R=$D/geometry/pole_retrace_grv_20261223
IMGS=$(grep -v '^#' $LIST | cut -d, -f1 | tr '\n' ' ')
OLD=""; [ -n "$ADD" ] && OLD=$(ls $ADD/survey/ | sed -n 's/_geometry\.parquet$//p' | tr '\n' ' ')
echo "new: $IMGS"; echo "earlier: $OLD"
# the geometry is copied to $R/$N after the trace: refuse now, not after an hour of tracing
if [ "$MK" != none ]; then
  [ -d $R ] || { echo "$R missing; refusing"; exit 1; }
  if [ -e $R/$N ] || [ -e $R/$N.partial ]; then echo "$R/$N or $R/$N.partial exists; use a new name (no overwrite)"; exit 1; fi
fi
if [ -n "$ADD" ]; then
  [ -n "$OLD" ] || { echo "no traced parquets in $ADD/survey; refusing"; exit 1; }
  # an image in both sets would be linked and then staged over its own new parquet
  BOTH=$(comm -12 <(tr ' ' '\n' <<<"$IMGS" | sed '/^$/d' | sort) <(tr ' ' '\n' <<<"$OLD" | sed '/^$/d' | sort))
  if [ -n "$BOTH" ]; then echo "images both new and in $ADD: $BOTH; refusing"; exit 1; fi
  [ -f $ADD/retrace_manifest.json ] || { echo "$ADD/retrace_manifest.json missing; refusing"; exit 1; }
fi
L=${TMPDIR:-/tmp}/pole_retrace_$SLURM_JOB_ID; mkdir -p $L/raw/survey $L/v2geom $L/out $L/all
stage () { for k in 1 2 3; do timeout 240 cp "$1" "$2" && return 0; echo "retry $k $1"; done; echo "FAILED $1"; exit 1; }
for id in $IMGS $OLD; do
  for e in IMG LBL; do stage $D/calibrated_raw_images/survey/$id.$e $L/raw/survey/; done
done
for id in $IMGS; do stage $D/geometry/gaskell_dsk256_110825_v2/survey/${id}_geometry.parquet $L/v2geom/; done
echo "staged: $(ls $L/v2geom | wc -l) v2 parquets, $(ls $L/raw/survey | wc -l) raw files"
source ~/miniforge3/etc/profile.d/conda.sh; conda activate photomc_env
O=outputs/pole_retrace/$N
for o in $O ${O}_all; do
  if [ -e $o/results.csv ]; then echo "$o/results.csv exists; use a new name (no overwrite)"; exit 1; fi
done
mkdir -p $O; RC=0
CHK="python -u scripts/diagnostics/check_registration.py --catalog outputs/pole_check/catalog.csv --raw-dir $L/raw/survey $SNAPF"
if [ "$MK" = none ]; then
  $CHK --images $IMGS --geometry-dir $L/v2geom --output-dir $O || exit 1
  exit 0
fi
python -u scripts/diagnostics/pole_retrace.py trace --variant $N --metakernel $MK --orientation-pck $OP \
    --images $IMGS --raw-dir $L/raw/survey --local-root $L/out $SNAPF || exit 1
python -u scripts/diagnostics/pole_retrace.py compare --images $IMGS --v2-dir $L/v2geom \
    --variant-dir $L/out/$N/survey --output $O/delta_ie.csv || exit 1
cp $L/out/$N/retrace_manifest.json $O/
# keep the traced geometry first (new directory only): a later stall must not lose it
if [ ! -e $R/$N ] && mkdir $R/$N.partial 2>/dev/null; then
  if timeout 900 cp -r $L/out/$N/. $R/$N.partial/ && mv $R/$N.partial $R/$N; then echo "copied to $R/$N"
  else echo "COPY TO SCRATCH FAILED: $R/$N.partial is incomplete; node-local data is purged at job end"; RC=1; fi
else
  echo "$R/$N or $R/$N.partial exists; not copying (no overwrite)"; RC=1
fi
$CHK --images $IMGS --geometry-dir $L/out/$N/survey --metakernel $MK --output-dir $O || { echo "CHECK FAILED"; RC=1; }
if [ -n "$ADD" ]; then
  # the earlier images count only if they were traced the same way
  if python -I - $ADD/retrace_manifest.json $O/retrace_manifest.json <<'PYEOF'
import json, sys
a, b = (json.load(open(p)) for p in sys.argv[1:3])
keys = ("metakernel", "et_snapped_to_fc2_ck", "orientation_pck", "pck", "method")
bad = [k for k in keys if a.get(k) != b.get(k)]
for k in bad:
    print(f"{k}: earlier {a.get(k)!r} vs new {b.get(k)!r}")
for k in ("git_commit", "engine_commit"):
    if a.get(k) != b.get(k):
        print(f"note {k}: earlier {a.get(k)!r} vs new {b.get(k)!r}")
sys.exit(1 if bad else 0)
PYEOF
  then
    for id in $IMGS; do ln -s $L/out/$N/survey/${id}_geometry.parquet $L/all/; done
    for id in $OLD; do stage $ADD/survey/${id}_geometry.parquet $L/all/; done
    mkdir -p ${O}_all
    $CHK --images $IMGS $OLD --geometry-dir $L/all --metakernel $MK --output-dir ${O}_all || { echo "CHECK (all) FAILED"; RC=1; }
  else
    echo "earlier trace in $ADD differs from this one; no combined check"; RC=1
  fi
fi
exit $RC
