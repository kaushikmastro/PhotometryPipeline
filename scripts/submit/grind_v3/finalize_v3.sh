#!/bin/bash
#SBATCH --job-name=finalize_v3 --nodes=1 --ntasks=1 --cpus-per-task=2 --mem=8G
#SBATCH --partition=main --qos=standard --time=06:00:00
#SBATCH --comment=shape_grind --no-requeue
#SBATCH --output=/home/kaushim07/photometry_mcmc_env/logs/%x_%j.out
# usage: submit_allowed.sh -J finalize_<shape> scripts/submit/grind_v3/finalize_v3.sh --shape icq0512|icq1024 [--checkout <dir>] <commit>
# (icq0256 was finalized on Dec 28 2026; the output folder must not exist, so it is refused.)
# Exit 7: a hung /scratch access: STOP, submit nothing; 9: STOP file exists; 6: out of time (shape_common.sh).
# Same 40 crater images as icq0256; status changes against the icq0256 manifest are listed.
set -u
M=/home/kaushim07/photometry_mcmc_env; SHAPE=icq0256; W=$M
while [[ "${1:-}" == --* ]]; do case "$1" in --shape) SHAPE=$2;; --checkout) W=$2;; *) echo "unknown option $1"; exit 1;; esac; shift 2; done
. $W/scripts/submit/shape_common.sh
[ $# = 1 ] || { echo "need exactly <commit> after the options, got: $*"; exit 1; }
guard_node
cd $W; hostname; git rev-parse --short HEAD
G=/scratch/kaushim07/vesta_data/geometry; V=$G/grv221108_${SHAPE}_v3; O=$M/outputs/grind_v3/finalize_$SHAPE; H=scripts/submit/grind_v3
for p in $O $V/finalize $V/orientation_manifest.csv; do must 60 test -e $p && { echo "$p exists (no overwrite)"; exit 1; }; done
source ~/miniforge3/etc/profile.d/conda.sh; conda activate photomc_env
once 3000 python -u $H/finalize_v3.py --v3 $V --shape $SHAPE --expect-commit $1 --all-ids $H/all_survey_ids.txt \
  --used-before $H/used_before.txt --uncovered $M/outputs/direction_test/fc2_ck_uncovered_engine_rule.csv \
  --crater-list $H/crater_images_40_seed20261227.txt --reference-manifest $G/grv221108_icq0256_v3/orientation_manifest.csv --out $O
RC=$?
for f in $O/*; do put $f $V/finalize/$(basename $f) || RC=4; done
echo "FINALIZE rc=$RC"; exit $RC
