#!/bin/bash
#SBATCH --job-name=crater_check
#SBATCH --nodes=1 --ntasks=1
#SBATCH --comment=shape_grind --no-requeue
# usage: submit_allowed.sh -J crater_<name> scripts/submit/submit_crater_check.sh [--checkout <dir>] \
#            <geometry dir> <raw dir> <output gate JSON (new)> <survey | image id ... | @<file with ids>>
# The crater check (registration gate) on node-local copies of the inputs (Lustre stalls).
# Exit 0 PASS, 3 FAIL (crater_check.py), 7 a hung /scratch access: STOP, submit nothing; 9 STOP file exists; 6 out of time
# (shape_common.sh). Gate JSON: --registration-gate for run_geometry.py.
set -u
W=${GRIND_CHECKOUT:-}
[ "$1" = --checkout ] && { W=$2; shift 2; }
[ -n "$W" ] && [ $# -ge 4 ] || { echo "need [--checkout <dir>] <geometry dir> <raw dir> <output JSON> <images>, got: $*"; exit 1; }
G=$1; RAW=$2; OUT=$3; shift 3
SHAPE=icq0256; PHASE=survey; . $W/scripts/submit/shape_common.sh      # stage, PYTHONPATH (the metakernel is not used)
guard_node
cd $W
hostname; git rev-parse HEAD; git status --porcelain -- src scripts/diagnostics
must 60 test -e "$OUT" && { echo "$OUT exists (never overwritten)"; exit 1; }
source "$CONDA_SH"; conda activate "$CONDA_ENV"
if [ "$1" = survey ] || [ "$1" = hamo ] || [ "$1" = lamo ]; then
  PH=$1
  IDS=$(python -c "import sys; sys.path.insert(0,'src'); from photometry_etl.etl.registration_gate import GATE_IMAGES as G; print(' '.join(G['$PH']))")
  SEL="--phase $PH"
else
  IDS="$*"; [[ $1 == @* ]] && { IDS=$(grep -v "^#" "${1#@}" | tr "\n" " "); [ -n "${IDS// /}" ] || { echo "no image in ${1#@}"; exit 1; }; }
  SEL="--images $IDS"
fi
L=${TMPDIR:-/tmp}/crater_$SLURM_JOB_ID; mkdir -p $L/geom $L/raw
for id in $IDS; do
  stage $G/${id}_geometry.parquet $L/geom || exit 1
  for e in IMG LBL; do stage $RAW/$id.$e $L/raw || exit 1; done
done
echo "staged $(ls $L/geom | wc -l) parquets from $G"
once 1800 python -u scripts/diagnostics/crater_check.py --geometry-dir $L/geom --raw-dir $L/raw $SEL --output $OUT
RC=$?
# record the real input directory, not the node-local copy
python - "$OUT" "$G" "$RAW" <<'EOF'
import json, sys
p, g, r = sys.argv[1:]
d = json.load(open(p)); d["geometry_dir_staged_from"] = g; d["raw_dir_staged_from"] = r
json.dump(d, open(p, "w"), indent=1, default=float)
EOF
exit $RC
