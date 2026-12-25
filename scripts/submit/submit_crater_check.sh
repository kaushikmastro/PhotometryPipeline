#!/bin/bash
#SBATCH --job-name=crater_check
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=4 --mem=16G
#SBATCH --partition=main --qos=standard --time=00:45:00
#SBATCH --output=/home/kaushim07/photometry_mcmc_env/logs/crater_check_%x_%j.out
# usage: sbatch -J crater_<name> scripts/submit/submit_crater_check.sh \
#            <geometry dir> <raw dir> <output gate JSON (new)> <survey | image id ...>
# The crater check (registration gate) on node-local copies of the inputs (Lustre stalls).
# Exit 0 PASS, 3 FAIL (crater_check.py). Gate JSON: --registration-gate for run_geometry.py.
set -u
G=$1; RAW=$2; OUT=$3; shift 3
cd /home/kaushim07/photometry_mcmc_env
hostname; git rev-parse HEAD; git status --porcelain -- src scripts/diagnostics
[ -e "$OUT" ] && { echo "$OUT exists (never overwritten)"; exit 1; }
source ~/miniforge3/etc/profile.d/conda.sh; conda activate photomc_env
if [ "$1" = survey ] || [ "$1" = hamo ] || [ "$1" = lamo ]; then
  PH=$1
  IDS=$(python -c "import sys; sys.path.insert(0,'src'); from photometry_etl.etl.registration_gate import GATE_IMAGES as G; print(' '.join(G['$PH']))")
  SEL="--phase $PH"
else
  IDS="$*"; SEL="--images $IDS"
fi
L=${TMPDIR:-/tmp}/crater_$SLURM_JOB_ID; mkdir -p $L/geom $L/raw
stage () { for k in 1 2 3; do timeout 240 cp "$1" "$2" && return 0; echo "retry $k $1"; done; echo "FAILED $1"; exit 1; }
for id in $IDS; do
  stage $G/${id}_geometry.parquet $L/geom/
  for e in IMG LBL; do stage $RAW/$id.$e $L/raw/; done
done
echo "staged $(ls $L/geom | wc -l) parquets from $G"
python -u scripts/diagnostics/crater_check.py --geometry-dir $L/geom --raw-dir $L/raw $SEL --output $OUT
RC=$?
# record the real input directory, not the node-local copy
python - "$OUT" "$G" "$RAW" <<'EOF'
import json, sys
p, g, r = sys.argv[1:]
d = json.load(open(p)); d["geometry_dir_staged_from"] = g; d["raw_dir_staged_from"] = r
json.dump(d, open(p, "w"), indent=1, default=float)
EOF
exit $RC
