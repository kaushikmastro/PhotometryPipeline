#!/bin/bash
#SBATCH --job-name=engine_gate
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=4 --mem=24G
#SBATCH --partition=main --qos=standard --time=06:00:00
#SBATCH --output=/home/kaushim07/photometry_mcmc_env/logs/engine_gate_%x_%j.out
# usage: sbatch -J gate_<name> scripts/submit/submit_engine_gate.sh <name> <phase> <images file> \
#            [<reference geometry dir> ...]
# Registration gate of the geometry engine itself (CLAUDE.md "Registration gate"): trace the
# images with the production entry point run_geometry.py (DSK256, the fixed metakernel
# kernels/dawn_vesta_grv221108_v1.tm, the phase table's column direction, no overrides), in
# pilot batches of <= 10 images; copy the geometry to scratch at once; then
#   survey: check_registration.py (median shift + common rotation, the pass rule),
#           crater_check.py on the 5 fixed gate images (gate JSON that can license a grind),
#           per-pixel i/e change vs each reference geometry dir (e.g. the variant-e traces);
#   hamo/lamo: crater_check.py on all images (orientation verdicts are in the manifest).
# Outputs: outputs/engine_gate/<name>/, copied to $R/<name>_outputs. Geometry: $R/<name>/.
# Nothing existing is overwritten (checked before tracing).
set -u
N=$1; PH=$2; LIST=$3; shift 3; REFS="$*"
cd /home/kaushim07/photometry_mcmc_env
hostname; git rev-parse HEAD; git status --porcelain -- src scripts kernels
D=/scratch/kaushim07/vesta_data
R=$D/geometry/engine_gate_grv221108
MK=$PWD/kernels/dawn_vesta_grv221108_v1.tm
O=outputs/engine_gate/$N
for p in $O $R/$N $R/$N.partial $R/${N}_outputs; do
  [ -e $p ] && { echo "$p exists; use a new name (no overwrite)"; exit 1; }
done
[ -f $MK ] || { echo "$MK missing"; exit 1; }
mkdir -p $R $O
IMGS=$(grep -v '^#' $LIST | cut -d, -f1 | sed '/^$/d' | tr '\n' ' ')
NIMG=$(echo $IMGS | wc -w)
echo "phase $PH, $NIMG images: $IMGS"
L=${TMPDIR:-/tmp}/engine_gate_$SLURM_JOB_ID; RAW=$L/data/calibrated_raw_images/$PH
mkdir -p $RAW $L/lists
stage () { for k in 1 2 3; do timeout 240 cp "$1" "$2" && return 0; echo "retry $k $1"; done; echo "FAILED $1"; exit 1; }
# copy a directory tree to scratch file by file (a single cp -r hung on Lustre, job 27117453)
tocopy () { local s=$1 d=$2 f k ok; mkdir -p "$d" || return 1
  for f in $(cd "$s" && find . -type f | sort); do ok=0
    for k in 1 2 3 4; do mkdir -p "$d/$(dirname $f)" && timeout 300 cp "$s/$f" "$d/$f" \
      && [ $(stat -c %s "$s/$f") = $(stat -c %s "$d/$f") ] && ok=1 && break; echo "copy retry $k $f"; sleep 20; done
    [ $ok = 1 ] || { echo "COPY FAILED $f"; return 1; }
  done; }
for id in $IMGS; do for e in IMG LBL; do stage $D/calibrated_raw_images/$PH/$id.$e $RAW/; done; done
source ~/miniforge3/etc/profile.d/conda.sh; conda activate photomc_env
# pilot batches of <= 10; run_geometry counts the images already in the output dir too, so the
# 20 Survey images pass ungated only because they are the fixed PILOT_IMAGES set
i=0; for id in $IMGS; do echo $RAW/$id.IMG >> $L/lists/batch_$((i / 10)).txt; i=$((i + 1)); done
T0=$(date +%s)
for b in $L/lists/batch_*.txt; do
  t=$(date +%s)
  python -u scripts/geometry/run_geometry.py --data-root $L/data --metakernel $MK --mode DSK256 \
      --output-subdir geometry/gate --image-list $b --workers 4; e=$?
  [ $e = 2 ] && { echo "GATE REFUSED this pilot ($b): more than 10 images outside the phase's PILOT_IMAGES; stopping"; exit 2; }
  [ $e = 0 ] || { echo "TRACE FAILED ($b)"; RC_T=1; }
  echo "batch $(basename $b): $(wc -l < $b) images in $(( $(date +%s) - t )) s (4 workers)"
done
T1=$(date +%s); echo "trace wall time $((T1 - T0)) s for $NIMG images, 4 workers"
G=$L/data/geometry/gate/$PH
cp $L/data/geometry/gate/orientation_manifest.csv $O/ 2>/dev/null
# keep the geometry first (new directory only): a later stall must not lose it
tocopy $L/data/geometry/gate $R/$N.partial && mv $R/$N.partial $R/$N \
  && echo "copied to $R/$N" || echo "COPY TO SCRATCH FAILED: $R/$N.partial incomplete"
echo "$((T1 - T0)) $NIMG 4" > $O/trace_wall_s_nimg_workers.txt
RC=${RC_T:-0}
if [ "$PH" = survey ]; then
  python -u scripts/diagnostics/check_registration.py --catalog outputs/pole_check/catalog.csv \
      --raw-dir $RAW --geometry-dir $G --metakernel $MK --images $IMGS --output-dir $O/check \
      || { echo "CHECK FAILED"; RC=1; }
  python -u scripts/diagnostics/crater_check.py --geometry-dir $G --raw-dir $RAW --phase survey \
      --output $O/survey_gate.json; CG=$?; echo "crater gate exit $CG (0 PASS, 3 FAIL)"; [ $CG = 0 ] || RC=3
  for ref in $REFS; do
    nm=$(basename $(dirname $ref))_$(basename $ref)
    have=""; for id in $IMGS; do [ -f $ref/${id}_geometry.parquet ] && have="$have $id"; done
    [ -n "$have" ] && python -u scripts/diagnostics/pole_retrace.py compare --images $have --v2-dir $ref \
        --variant-dir $G --output $O/delta_ie_vs_$nm.csv
  done
else
  python -u scripts/diagnostics/crater_check.py --geometry-dir $G --raw-dir $RAW --images $IMGS \
      --output $O/crater_${PH}.json; CG=$?; echo "crater check exit $CG (0 PASS, 3 FAIL)"; [ $CG = 0 ] || RC=3
fi
tocopy $O $R/${N}_outputs && echo "outputs copied to $R/${N}_outputs"
exit $RC
