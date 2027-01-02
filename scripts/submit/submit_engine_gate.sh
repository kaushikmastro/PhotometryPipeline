#!/bin/bash
#SBATCH --job-name=engine_gate
#SBATCH --nodes=1 --ntasks=1
#SBATCH --comment=shape_grind --no-requeue
# usage: submit_allowed.sh -J gate_<name> scripts/submit/submit_engine_gate.sh [--shape icq0256|icq0512|icq1024] \
#            [--checkout <dir>] <name> <phase> <images file> [<reference geometry dir> ...]
# --shape: the DSK (default icq0256). --checkout: the worktree whose code and kernels/ are used
# (default: the main checkout); inputs and outputs/ always belong to the main checkout.
# Registration gate of the geometry engine itself (CLAUDE.md "Registration gate"): trace the
# images with the production entry point run_geometry.py (mode DSK256, the shape's fixed
# metakernel, see shape_common.sh; the phase table's column direction, no overrides), in
# pilot batches of <= 10 images; then the checks, then the copy to scratch:
#   survey: check_registration.py (median shift + common rotation, the pass rule),
#           crater_check.py on the 5 fixed gate images (gate JSON that can license a grind),
#           per-pixel i/e change vs each reference geometry dir (e.g. the variant-e traces);
#   hamo/lamo: crater_check.py on all images (orientation verdicts are in the manifest).
# Outputs: outputs/engine_gate/<name>/, copied to $R/<name>_outputs. Geometry: $R/<name>/.
# Nothing existing is overwritten (checked before tracing).
# Exit 3 if the crater gate fails or check_registration's verdict is STOP or inconclusive.
# Exit 7: a /scratch access hung or stalled too often, or a kernel is unreadable: STOP file written, submit nothing;
# 9: the STOP file exists, ended cleanly; 6: out of
# time (shape_common.sh). Submit with submit_allowed.sh (allowed nodes, at most 2 at once).
set -u
SHAPE=icq0256; W=${GRIND_CHECKOUT:-}
while [[ "${1:-}" == --* ]]; do case "$1" in --shape) SHAPE=$2;; --checkout) W=$2;; *) echo "unknown option $1"; exit 1;; esac; shift 2; done
[ -n "$W" ] || { echo "no checkout: submit with submit_allowed.sh or give --checkout <dir>"; exit 1; }
PHASE=${2:-}; . $W/scripts/submit/shape_common.sh
[ $# -ge 3 ] && [ -s "$3" ] || { echo "need <name> <phase> <images file> after the options, got: $*"; exit 1; }
[[ " $*" == *" --"* ]] && { echo "options go before <name>: $*"; exit 1; }
N=$1; PH=$2; LIST=$(realpath "$3"); shift 3; REFS="$*"
guard_node
cd $W
hostname; git rev-parse HEAD; git status --porcelain -- src scripts kernels; echo "shape $SHAPE, $MK"
R=$GEOMETRY_ROOT/engine_gate_grv221108
O=$OUTPUT_ROOT/engine_gate/$N
for p in $O $R/$N $R/$N.partial $R/${N}_outputs; do
  must 60 test -e $p && { echo "$p exists; use a new name (no overwrite)"; exit 1; }
done
must 60 mkdir -p $R $O || { echo "cannot create $R or $O"; exit 1; }
IMGS=$(grep -v '^#' $LIST | cut -d, -f1 | sed '/^$/d' | tr '\n' ' ')
NIMG=$(echo $IMGS | wc -w)
echo "phase $PH, $NIMG images: $IMGS"
L=${TMPDIR:-/tmp}/engine_gate_$SLURM_JOB_ID; RAW=$L/data/calibrated_raw_images/$PH
mkdir -p $RAW $L/lists
# copy a directory tree to scratch file by file (a single cp -r hung on Lustre, job 27117453)
# safe to repeat: a killed mv may already have been done
mv_dir () { { [ -d "$2" ] && [ ! -e "$1" ]; } || mv -nT "$1" "$2"; [ -d "$2" ] && [ ! -e "$1" ]; }   # mv -n returns 0 even if it did nothing
tocopy () { local s=$1 d=$2 f; must 60 mkdir -p "$d" || return 1
  for f in $(cd "$s" && find . -type f | sort); do put "$s/$f" "$d/${f#./}" || return 1; done; }
for id in $IMGS; do for e in IMG LBL; do stage $RAWS/$id.$e $RAW || exit 1; done; done
source "$CONDA_SH"; conda activate "$CONDA_ENV"
preflight $RAWS/${IMGS%% *}.IMG $SPG_PCK   # the latter: read by check_registration.py
# pilot batches of <= 10; run_geometry counts the images already in the output dir too, so the
# 20 Survey images pass ungated only because they are the fixed PILOT_IMAGES set
i=0; for id in $IMGS; do echo $RAW/$id.IMG >> $L/lists/batch_$((i / 10)).txt; i=$((i + 1)); done
T0=$(date +%s)
for b in $L/lists/batch_*.txt; do
  t=$(date +%s)
  once 10800 python -u scripts/geometry/run_geometry.py --data-root $L/data --metakernel $MK --mode DSK256 \
      --output-subdir geometry/gate --image-list $b --workers 4; e=$?
  [ $e = 2 ] && { echo "GATE REFUSED this pilot ($b): more than 10 images outside the phase's PILOT_IMAGES; stopping"; exit 2; }
  [ $e = 0 ] || { echo "TRACE FAILED ($b)"; RC_T=1; }
  echo "batch $(basename $b): $(wc -l < $b) images in $(( $(date +%s) - t )) s (4 workers)"
done
T1=$(date +%s); echo "trace wall time $((T1 - T0)) s for $NIMG images, 4 workers"
G=$L/data/geometry/gate/$PH
cp $L/data/geometry/gate/orientation_manifest.csv $O/ 2>/dev/null
echo "$((T1 - T0)) $NIMG 4" > $O/trace_wall_s_nimg_workers.txt
RC=${RC_T:-0}
if [ "$PH" = survey ]; then
  once 1800 python -u scripts/diagnostics/check_registration.py --catalog $POLE_CATALOG \
      --raw-dir $RAW --geometry-dir $G --metakernel $MK --images $IMGS --output-dir $O/check \
      || { echo "CHECK FAILED"; RC=1; }
  V=$(python -c "import json, sys; print(json.load(open(sys.argv[1]))['decision']['verdict'])" $O/check/fit.json)
  echo "check_registration verdict: $V"
  case "$V" in "pole fine"|"fine for 1-deg maps"*) ;; *) RC=3;; esac
  once 1800 python -u scripts/diagnostics/crater_check.py --geometry-dir $G --raw-dir $RAW --phase survey \
      --output $O/survey_gate.json; CG=$?; echo "crater gate exit $CG (0 PASS, 3 FAIL)"; [ $CG = 0 ] || RC=3
  for ref in $REFS; do
    nm=$(basename $(dirname $ref))_$(basename $ref)
    have=""; for id in $IMGS; do must 60 test -f $ref/${id}_geometry.parquet && have="$have $id"; done
    [ -n "$have" ] && once 1800 python -u scripts/diagnostics/pole_retrace.py compare --images $have --v2-dir $ref \
        --variant-dir $G --output $O/delta_ie_vs_$nm.csv
  done
else
  once 1800 python -u scripts/diagnostics/crater_check.py --geometry-dir $G --raw-dir $RAW --images $IMGS \
      --output $O/crater_${PH}.json; CG=$?; echo "crater check exit $CG (0 PASS, 3 FAIL)"; [ $CG = 0 ] || RC=3
fi
# after the checks, so that a stall here cannot lose their results. If the job did not end with exit 0, a PASS JSON is not a
# finished gate.
tocopy $L/data/geometry/gate $R/$N.partial && must 60 mv_dir $R/$N.partial $R/$N \
  && echo "copied to $R/$N" || { echo "COPY TO SCRATCH FAILED: $R/$N.partial incomplete"; [ $RC = 0 ] && RC=4; }
tocopy $O $R/${N}_outputs && echo "outputs copied to $R/${N}_outputs" || { echo "COPY OF THE OUTPUTS FAILED"; [ $RC = 0 ] && RC=4; }
# only a gate that ended with exit 0 is reused (find_gate in scripts/prefect/grind_plan.py)
[ $RC = 0 ] && printf '{"phase": "%s", "shape": "%s", "commit": "%s", "checkout": "%s", "job": "%s"}\n' \
  "$PH" "$SHAPE" "$(git rev-parse --short HEAD)" "$W" "$SLURM_JOB_ID" > $O/gate_ok.json
exit $RC
