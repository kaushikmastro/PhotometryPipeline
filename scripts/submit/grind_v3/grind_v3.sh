#!/bin/bash
#SBATCH --job-name=grind_v3
#SBATCH --nodes=1 --ntasks=1
#SBATCH --comment=shape_grind --no-requeue
# usage: submit_allowed.sh -J <shape>_s<k>p<p> scripts/submit/grind_v3/grind_v3.sh [--shape icq0256|icq0512|icq1024] \
#            [--phase survey|hamo|lamo] [--checkout <dir>] [--run <run id>] [--part <p>/<n>] <slice file (one image id per line)> <gate.json> <commit>
# Full Survey grind into $F with one DSK of the grv221108 set (default icq0256), licensed by that
# DSK's engine gate. --checkout: worktree to run from, clean and at <commit> (default: the main
# checkout; the gate must come from the same directory: kernel paths are in the fingerprint).
# --run: the product belongs to one run. The first slice creates $V with the file run_id in it (renamed into place, so
# two slices cannot both do it); a product of another run, or without run_id, is refused (exit 1), and so is a new product
# whose cubes exist already.
# --part p/n: only every n-th image of the slice, starting at the p-th (p = 1..n).
# Resumable: an image counts as done when its parquet and orientation sidecar are both in $F
# (copied to <name>.tmp.<job>, sha256-checked, then renamed), so a rerun of the same slice traces
# only what is missing. Batches of 16 images; each batch is copied to scratch before the next
# starts, so a killed job loses <= 1 batch. A local output whose copy failed is kept and tried
# once more at the end. Nothing existing in $F is overwritten. Per-batch logs: $LG/batch_logs/,
# trace failures: $LG/failures_<slice>_<job>[_b<batch>].txt.
# Killed between the two copies of an image: the parquet is there without its sidecar; the rerun
# traces it again and accepts an identical parquet, else exits 4 (compare, then remove by hand).
# A killed copy leaves <name>.tmp.<job>: listed at every start and by finalize_v3.py, never counted as a
# finished file, never deleted here (the user does that).
# Submit with scripts/submit/submit_allowed.sh instead of sbatch (allowed nodes, at most 2 at once).
# Exit: 0 all done, or only images without FC2 pointing missing; 2 gate refused; 4 a copy
# failed; 5 any other image without output; 6 not enough time left for another batch: submit the same
# slice again; 7 a /scratch access hung or stalled too often (rule in shape_common.sh) or an input is
# unreadable: STOP file written, pending jobs of this grind cancelled; resubmit nothing; 9 ended cleanly
# because the STOP file exists (after the user removed it: submit the same slice again); 8 node not allowed (nothing was read).
set -u
SHAPE=icq0256; PHASE=survey; W=${GRIND_CHECKOUT:-}; PART=1/1; RUN=
while [[ "${1:-}" == --* ]]; do case "$1" in --shape) SHAPE=$2;; --phase) PHASE=$2;; --checkout) W=$2;; --part) PART=$2;; --run) RUN=$2;; *) echo "unknown option $1"; exit 1;; esac; shift 2; done
[[ $PART =~ ^[1-9]/[1-9]$ && ${PART%/*} -le ${PART#*/} ]] || { echo "bad --part $PART"; exit 1; }
[ -n "$W" ] || { echo "no checkout: submit with submit_allowed.sh or give --checkout <dir>"; exit 1; }
. $W/scripts/submit/shape_common.sh
[ $# = 3 ] || { echo "need exactly <slice file> <gate.json> <commit> after the options, got: $*"; exit 1; }
SL=$1; GATE=$2; EXPECT=$3
[ -s "$SL" ] && [ -s "$GATE" ] || { echo "slice file $SL or gate $GATE missing (use absolute paths)"; exit 1; }
SL=$(realpath "$SL"); GATE=$(realpath "$GATE")
guard_node
cd $W
hostname; git rev-parse HEAD; echo "shape $SHAPE, $MK"
[ "$(git rev-parse --short HEAD)" = "$EXPECT" ] || { echo "HEAD is not $EXPECT"; exit 1; }
[ -z "$(git status --porcelain -- src scripts kernels)" ] || { echo "dirty tree"; exit 1; }
F=$V/$PHASE; LG=$V/logs; N=${SLURM_CPUS_PER_TASK:-8}        # one worker per core
must 60 test -e $V/finalize && { echo "$V is finalized: a finished product is never added to"; exit 1; }
if [ -n "$RUN" ]; then
  new=$V.new.$SLURM_JOB_ID; line_to () { echo "$1" > "$2"; }; named () { grep -qxF "$1" "$2"; }
  if ! must 60 test -e $V; then
    for X in 50 60 70 80; do c=$GOLDEN_ROOT/${PHASE}_binned_${SHAPE}_i${X}_e${X}_grv221108_v3_nocut.parquet
      must 60 test -e $c && { echo "$c exists (no overwrite): no new product"; exit 1; }; done
    must 60 mkdir -p $new && must 60 line_to "$RUN" $new/run_id && { must 60 mv -T $new $V || must 60 rm -rf $new; }; fi
  must 60 named "$RUN" $V/run_id || { echo "$V does not belong to run $RUN: a product is never mixed"; exit 1; }; fi
must 60 mkdir -p $F $LG/batch_logs || { echo "cannot create $F"; exit 1; }
S=$(basename $SL .txt); [ $PART = 1/1 ] || S=${S}_part${PART/\//of}
J=$SLURM_JOB_ID; L=${TMPDIR:-/tmp}/grind_v3_$J; RAW=$L/data/calibrated_raw_images/$PHASE
SUB=geometry/grind; OUT=$L/data/$SUB/$PHASE
mkdir -p $RAW $OUT $L/lists
FAIL=$L/failures.txt; : > $FAIL
ids=($(grep -v '^#' $SL | sed '/^$/d' | awk -v p=${PART%/*} -v n=${PART#*/} '(NR-1)%n==p-1'))
[ ${#ids[@]} -gt 0 ] || { echo "no images in $SL (part $PART)"; exit 1; }
todo=(); for id in "${ids[@]}"; do
  must 60 test -s $F/${id}_geometry.parquet && must 60 test -s $F/${id}_orientation.json && continue; todo+=($id); done
must 60 ls $F > $L/in_F.txt; grep "\.tmp\." $L/in_F.txt > $L/left.txt \
  && { echo "$(wc -l < $L/left.txt) leftover .tmp file(s) in $F, ignored (never counted as finished; the user deletes them):"; cat $L/left.txt; }
echo "slice $S: ${#ids[@]} images, ${#todo[@]} to trace"
[ ${#todo[@]} = 0 ] && { echo "nothing to do"; exit 0; }
source "$CONDA_SH"; conda activate "$CONDA_ENV"
python -c "import sys, photometry_etl.etl.geometry_engine as g; print('code:', g.__file__); sys.exit(not g.__file__.startswith(sys.argv[1] + '/src/'))" $W || { echo "wrong package"; exit 1; }
# all raw images of this slice (~2 MB each), so every storage target it needs is tried first
pre=(); for id in "${todo[@]}"; do pre+=($RAWS/$id.IMG); done; preflight "${pre[@]}"
T0=$(date +%s); NB=16; RC=0; RETRY=(); TRACE_S=10800; COPY_S=3600
# keep <id>: both outputs of an image to scratch; the local copies go only once both are there
keep () { local p=$OUT/${1}_geometry.parquet j=$OUT/${1}_orientation.json
  put $p $F/${1}_geometry.parquet && put $j $F/${1}_orientation.json && rm -f $p $j; }
add_line () { echo "$1" >> "$2"; }
# a batch took at most 5,170 s with icq0256 (mostly copying; icq1024 traces about 2 x as long); no result after TRACE_S: exit 7
trace () { exec python -u scripts/geometry/run_geometry.py --data-root $L/data --metakernel $MK --mode DSK256 \
      --output-subdir $SUB --image-list $1 --workers $N --registration-gate $GATE > $2 2>&1; }
for ((b = 0; b < ${#todo[@]}; b += NB)); do
  check_stop "before batch $b (submit the same slice again later)"
  # a batch starts only if its worst case (tracer limit + copies + the wait for a hung process) fits, so SLURM never ends the job
  time_left $((TRACE_S + COPY_S)) || { echo "OUT OF TIME before batch $b: submit the same slice again"; RC=6; break; }
  ids=("${todo[@]:b:NB}"); lst=$L/lists/b$b.txt; : > $lst
  for id in "${ids[@]}"; do stage $RAWS/$id.IMG $RAW && stage $RAWS/$id.LBL $RAW \
    && echo $RAW/$id.IMG >> $lst || echo "$id,stage_failed" >> $FAIL; done
  t=$(date +%s)
  if [ -s $lst ]; then once $TRACE_S trace $lst $L/b$b.log; e=$?; else echo "no image of this batch could be staged"; continue; fi
  grep "Registration gate" $L/b$b.log | cut -c1-400; tail -3 $L/b$b.log | cut -c1-400
  put $L/b$b.log $LG/batch_logs/${S}_${J}_b$b.log
  [ $e = 2 ] && { echo "GATE REFUSED the grind"; exit 2; }
  grep "Target item failure summary" $L/b$b.log | sed 's/.*File: //; s/ | Trace context: /,/' >> $FAIL
  for id in "${ids[@]}"; do
    if [ -s $OUT/${id}_geometry.parquet ] && [ -s $OUT/${id}_orientation.json ]; then keep $id || RETRY+=($id)
    elif ! grep -q "$id" $FAIL; then echo "$id,no output and no error in the log (exit $e)" >> $FAIL; fi
    rm -f $RAW/$id.IMG $RAW/$id.LBL
  done
  [ -s $FAIL ] && put $FAIL $LG/failures_${S}_${J}_b$b.txt      # so a killed job keeps its reasons
  must 60 ls $F > $L/in_F.txt; echo "batch $b: ${#ids[@]} images in $(( $(date +%s) - t )) s; done in F: $(grep -c "_orientation.json$" $L/in_F.txt)"
done
for id in ${RETRY[@]+"${RETRY[@]}"}; do
  if keep $id; then echo "late copy ok $id"; else echo "$id,copy_failed" >> $FAIL; RC=4; fi; done
T1=$(date +%s); echo "slice $S trace wall $((T1 - T0)) s for ${#todo[@]} images, $N workers"
must 60 add_line "$S $J ${#todo[@]} $((T1 - T0))" $LG/wall_s.txt
put $FAIL $LG/failures_${S}_$J.txt || RC=4
echo "failures:"; cat $FAIL
{ [ $RC = 0 ] || [ $RC = 6 ]; } && grep -qv "no FC2 pointing for this image" $FAIL && RC=5
echo "GRIND rc=$RC"; exit $RC
