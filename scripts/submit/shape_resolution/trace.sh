#!/bin/bash
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=8 --mem=40G
#SBATCH --partition=main --qos=standard --time=06:00:00
#SBATCH --output=/home/kaushim07/photometry_mcmc_env/logs/%x_%j.out
# usage: sbatch -J shape_icq<q>_s<k> scripts/submit/shape_resolution/trace.sh <checkout> <0512|1024> <slice 0-3>
# One quarter (every 4th image) of the 50 images with one DSK, licensed by that DSK's crater gate.
W=$1; q=$2; S=$3; . $W/scripts/submit/shape_resolution/common.sh
L=${TMPDIR:-/tmp}/shape_$SLURM_JOB_ID; RAW=$L/data/calibrated_raw_images/survey; mkdir -p $RAW $O/logs
IDS=$(ids50 | awk -v s=$S '(NR-1)%4==s'); echo "icq$q slice $S: $(echo $IDS | wc -w) images"
for i in $IDS; do [ -e $G/icq$q/survey/${i}_geometry.parquet ] && { echo "$i exists"; exit 1; }
  for e in IMG LBL; do stage $RAWS/$i.$e $RAW/; done; echo $RAW/$i.IMG >> $L/list.txt; done
python -u scripts/geometry/run_geometry.py --data-root $L/data --metakernel $(mk $q) --mode DSK256 \
  --output-subdir geometry/icq$q --image-list $L/list.txt --workers 8 --registration-gate $O/gate_icq$q.json \
  > $L/trace.log 2>&1; RC=$?
put $L/trace.log $O/logs/trace_icq${q}_s${S}_$SLURM_JOB_ID.log
[ $RC = 0 ] || { echo "TRACE exit $RC"; tail -8 $L/trace.log; }
for f in $(cd $L/data/geometry/icq$q/survey && ls *_geometry.parquet *_orientation.json); do
  put $L/data/geometry/icq$q/survey/$f $G/icq$q/survey/$f || RC=4; done
python scripts/diagnostics/shape_resolution.py times $L/trace.log
exit $RC
