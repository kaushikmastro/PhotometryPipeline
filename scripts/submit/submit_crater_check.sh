#!/bin/bash
#SBATCH --job-name=crater_check
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=4 --mem=16G
#SBATCH --partition=main --qos=standard --time=06:00:00
#SBATCH --comment=shape_grind --no-requeue
#SBATCH --output=/home/kaushim07/photometry_mcmc_env/logs/crater_check_%x_%j.out
# usage: submit_allowed.sh -J crater_<name> scripts/submit/submit_crater_check.sh [--checkout <dir>] \
#            <geometry dir> <raw dir> <output gate JSON (new)> <survey | image id ...>
# The crater check (registration gate) on node-local copies of the inputs (Lustre stalls).
# Exit 0 PASS, 3 FAIL (crater_check.py), 7 a hung /scratch access: STOP, submit nothing; 9 STOP file exists; 6 out of time
# (shape_common.sh). Gate JSON: --registration-gate for run_geometry.py.
set -u
W=/home/kaushim07/photometry_mcmc_env
[ "$1" = --checkout ] && { W=$2; shift 2; }
G=$1; RAW=$2; OUT=$3; shift 3
SHAPE=icq0256; . $W/scripts/submit/shape_common.sh      # stage, PYTHONPATH (the metakernel is not used)
guard_node
cd $W
hostname; git rev-parse HEAD; git status --porcelain -- src scripts/diagnostics
must 60 test -e "$OUT" && { echo "$OUT exists (never overwritten)"; exit 1; }
source ~/miniforge3/etc/profile.d/conda.sh; conda activate photomc_env
if [ "$1" = survey ] || [ "$1" = hamo ] || [ "$1" = lamo ]; then
  PH=$1
  IDS=$(python -c "import sys; sys.path.insert(0,'src'); from photometry_etl.etl.registration_gate import GATE_IMAGES as G; print(' '.join(G['$PH']))")
  SEL="--phase $PH"
else
  IDS="$*"; SEL="--images $IDS"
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
