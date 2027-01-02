#!/bin/bash
#SBATCH --job-name=finalize_v3 --nodes=1 --ntasks=1
#SBATCH --comment=shape_grind --no-requeue
# usage: submit_allowed.sh -J finalize_<shape> scripts/submit/grind_v3/finalize_v3.sh --shape icq0256|icq0512|icq1024 \
#            [--phase survey|hamo|lamo] [--checkout <dir>] <commit>
# (The output folder must not exist, so a finished product, like the Survey icq0256 of Dec 28 2026, is refused.)
# Exit 7: a hung /scratch access: STOP, submit nothing; 9: STOP file exists; 6: out of time (shape_common.sh).
# Survey: same 40 crater images as icq0256; status changes against the icq0256 manifest are listed. HAMO, LAMO: 40 PASS
# images picked with the fixed seed. The crater images are written to $O/crater_images_40_seed20261227.txt.
set -u
SHAPE=icq0256; PHASE=survey; W=${GRIND_CHECKOUT:-}
while [[ "${1:-}" == --* ]]; do case "$1" in --shape) SHAPE=$2;; --phase) PHASE=$2;; --checkout) W=$2;; *) echo "unknown option $1"; exit 1;; esac; shift 2; done
[ -n "$W" ] || { echo "no checkout: submit with submit_allowed.sh or give --checkout <dir>"; exit 1; }
. $W/scripts/submit/shape_common.sh
[ $# = 1 ] || { echo "need exactly <commit> after the options, got: $*"; exit 1; }
guard_node
cd $W; hostname; git rev-parse --short HEAD; echo "phase $PHASE, shape $SHAPE"
O=$OUTPUT_ROOT/grind_v3/finalize_$SHAPE; [ $PHASE = survey ] || O=${O}_$PHASE
H=scripts/submit/grind_v3; LIM=9000; REF=(--used-before /dev/null)
[ $PHASE = survey ] && { LIM=3000; REF=(--used-before $H/used_before.txt --crater-list $H/crater_images_40_seed20261227.txt
  --reference-manifest $GEOMETRY_ROOT/grv221108_icq0256_v3/orientation_manifest.csv); }
for p in $O $V/finalize $V/orientation_manifest.csv; do must 60 test -e $p && { echo "$p exists (no overwrite)"; exit 1; }; done
source "$CONDA_SH"; conda activate "$CONDA_ENV"
once $LIM python -u $H/finalize_v3.py --v3 $V --phase $PHASE --shape $SHAPE --expect-commit $1 --all-ids $H/all_${PHASE}_ids.txt \
  --uncovered $FC2_UNCOVERED_CSV "${REF[@]}" --out $O
RC=$?
for f in $O/*; do put $f $V/finalize/$(basename $f) || RC=4; done
echo "FINALIZE rc=$RC"; exit $RC
