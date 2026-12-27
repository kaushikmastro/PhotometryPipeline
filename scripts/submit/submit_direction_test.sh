#!/bin/bash
#SBATCH --job-name=direction_test
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=4 --mem=16G
#SBATCH --partition=main --qos=standard --time=08:00:00
#SBATCH --output=/home/kaushim07/photometry_mcmc_env/logs/direction_%x_%j.out
# usage: sbatch -J dir_<name> scripts/submit/submit_direction_test.sh \
#            <name> <phase hamo|lamo|survey> <axis col0_minus_x|col0_plus_x> \
#            <metakernel> <orientation PCK> <extra PCK | none> <images file>
# Column-direction test (CLAUDE.md "Registration gate"): trace the images with the chosen
# kernels and an EXPLICIT column direction (compute_geometry(sample_axis=...); the phase
# table SAMPLE_AXIS_BY_PHASE is not changed), then the crater check on the result.
# SNAP=1: evaluate each image at the nearest FC2 CK epoch (variants d, e).
# Outputs: outputs/direction_test/<name>/{crater.json,retrace_manifest.json};
# geometry kept in $R/<name>/ (new directory only, never overwritten).
set -u
N=$1; PH=$2; AX=$3; MK=$4; OP=$5; XP=$6; LIST=$7
SNAPF=""; [ "${SNAP:-0}" = 1 ] && SNAPF="--snap-et-to-fc2-ck"; echo "snap: ${SNAPF:-no}"
PCKF=""; [ "$XP" != none ] && PCKF="--pck $XP"
cd /home/kaushim07/photometry_mcmc_env
hostname; git rev-parse HEAD; git status --porcelain -- src scripts/diagnostics scripts/submit
D=/scratch/kaushim07/vesta_data
R=$D/geometry/direction_test_20261223
O=outputs/direction_test/$N
[ -e $O/crater.json ] && { echo "$O/crater.json exists; use a new name"; exit 1; }
[ -e $R/$N ] && { echo "$R/$N exists; use a new name"; exit 1; }
IMGS=$(grep -v '^#' $LIST | cut -d, -f1 | tr '\n' ' ')
echo "phase $PH axis $AX images: $IMGS"
L=${TMPDIR:-/tmp}/direction_$SLURM_JOB_ID; mkdir -p $L/raw/$PH $L/out
stage () { for k in 1 2 3; do timeout 240 cp "$1" "$2" && return 0; echo "retry $k $1"; done; echo "FAILED $1"; exit 1; }
for id in $IMGS; do for e in IMG LBL; do stage $D/calibrated_raw_images/$PH/$id.$e $L/raw/$PH/; done; done
source ~/miniforge3/etc/profile.d/conda.sh; conda activate photomc_env
mkdir -p $O; RC=0
python -u scripts/diagnostics/pole_retrace.py trace --variant $N --phase $PH --sample-axis $AX \
    --metakernel $MK --orientation-pck $OP $PCKF --images $IMGS --raw-dir $L/raw/$PH \
    --local-root $L/out $SNAPF || exit 1
cp $L/out/$N/retrace_manifest.json $O/
# copy the traced geometry to scratch first, so a stall or timeout later cannot lose it
if mkdir $R/$N.partial 2>/dev/null || { mkdir -p $R && mkdir $R/$N.partial; }; then
  if timeout 900 cp -r $L/out/$N/. $R/$N.partial/ && mv $R/$N.partial $R/$N; then echo "copied to $R/$N"
  else echo "COPY TO SCRATCH FAILED: $R/$N.partial incomplete"; RC=1; fi
else echo "cannot create $R/$N.partial"; RC=1; fi
python -u scripts/diagnostics/crater_check.py --geometry-dir $L/out/$N/$PH --raw-dir $L/raw/$PH \
    --images $IMGS --output $O/crater.json
echo "crater check exit $? (0 PASS, 3 FAIL)"
exit $RC
