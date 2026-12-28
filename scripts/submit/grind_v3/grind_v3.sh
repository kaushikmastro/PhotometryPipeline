#!/bin/bash
#SBATCH --job-name=grind_v3
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=8 --mem=40G
#SBATCH --partition=main --qos=standard --time=08:00:00
#SBATCH --output=/home/kaushim07/photometry_mcmc_env/logs/grind_v3_%x_%j.out
# usage: sbatch -J grind_v3_s<k> scripts/submit/grind_v3/grind_v3.sh <slice file (one image id per line)> <gate.json> <commit>
# Full Survey grind into $F (grv221108 kernel set, DSK icq0256), licensed by the engine gate.
# Resumable: an image counts as done when its parquet and orientation sidecar are both in $F
# (each is copied to <name>.tmp.<job>, size-checked, then renamed), so a rerun of the same
# slice traces only what is missing. Batches of 16 images; each batch is copied to scratch
# file by file (timeout + retries) before the next starts, so a killed job loses <= 1 batch.
# Nothing existing in $F is overwritten. Trace failures (e.g. FC2PointingUnavailable) are
# appended to $LG/failures_<slice>_<job>.txt.
set -u
SL=$1; GATE=$2; EXPECT=$3
cd /home/kaushim07/photometry_mcmc_env
hostname; git rev-parse HEAD
[ "$(git rev-parse --short HEAD)" = "$EXPECT" ] || { echo "HEAD is not $EXPECT"; exit 1; }
[ -z "$(git status --porcelain -- src scripts/geometry kernels)" ] || { echo "dirty tree"; exit 1; }
D=/scratch/kaushim07/vesta_data
V=$D/geometry/grv221108_icq0256_v3; F=$V/survey; LG=$V/logs
MK=$PWD/kernels/dawn_vesta_grv221108_v1.tm
mkdir -p $F $LG
S=$(basename $SL .txt)
L=${TMPDIR:-/tmp}/grind_v3_$SLURM_JOB_ID; RAW=$L/data/calibrated_raw_images/survey
SUB=geometry/grind; OUT=$L/data/$SUB/survey
mkdir -p $RAW $OUT $L/lists
FAIL=$L/failures.txt; : > $FAIL
stage () { for k in 1 2 3 4; do timeout 240 cp "$1" "$2" && return 0; echo "stage retry $k $1"; sleep 15; done; echo "STAGE FAILED $1"; return 1; }
# copy one file to scratch: tmp name, size check, rename; never overwrite
put () { local s=$1 d=$2 k
  [ -e "$d" ] && { echo "EXISTS, not overwritten: $d"; return 0; }
  for k in 1 2 3 4; do
    timeout 300 cp "$s" "$d.tmp.$SLURM_JOB_ID" && [ $(stat -c %s "$s") = $(stat -c %s "$d.tmp.$SLURM_JOB_ID") ] \
      && mv -n "$d.tmp.$SLURM_JOB_ID" "$d" && return 0
    echo "copy retry $k $s"; rm -f "$d.tmp.$SLURM_JOB_ID"; sleep 20
  done; echo "COPY FAILED $s"; return 1; }
todo=(); for id in $(grep -v '^#' $SL | sed '/^$/d'); do
  [ -s $F/${id}_geometry.parquet ] && [ -s $F/${id}_orientation.json ] && continue; todo+=($id); done
echo "slice $S: $(grep -vc '^#' $SL) images, ${#todo[@]} to trace"
source ~/miniforge3/etc/profile.d/conda.sh; conda activate photomc_env
T0=$(date +%s); NB=16; RC=0
for ((b = 0; b < ${#todo[@]}; b += NB)); do
  ids=("${todo[@]:b:NB}"); lst=$L/lists/b$b.txt; : > $lst
  for id in "${ids[@]}"; do stage $D/calibrated_raw_images/survey/$id.IMG $RAW/ && stage $D/calibrated_raw_images/survey/$id.LBL $RAW/ \
    && echo $RAW/$id.IMG >> $lst || echo "$id,stage_failed" >> $FAIL; done
  t=$(date +%s)
  python -u scripts/geometry/run_geometry.py --data-root $L/data --metakernel $MK --mode DSK256 \
      --output-subdir $SUB --image-list $lst --workers 8 --registration-gate $GATE > $L/b$b.log 2>&1
  e=$?; tail -3 $L/b$b.log
  [ $e = 2 ] && { echo "GATE REFUSED the grind"; cat $L/b$b.log | tail -20; exit 2; }
  grep "Target item failure summary" $L/b$b.log | sed 's/.*File: //; s/ | Trace context: /,/' >> $FAIL
  for id in "${ids[@]}"; do
    p=$OUT/${id}_geometry.parquet; j=$OUT/${id}_orientation.json
    if [ -s $p ] && [ -s $j ]; then put $p $F/${id}_geometry.parquet && put $j $F/${id}_orientation.json || RC=4
    elif ! grep -q "$id" $FAIL; then echo "$id,no output and no error in the log" >> $FAIL; fi
    rm -f $p $j $RAW/$id.IMG $RAW/$id.LBL
  done
  cp $FAIL $LG/failures_${S}_$SLURM_JOB_ID.txt 2>/dev/null
  echo "batch $b: ${#ids[@]} images in $(( $(date +%s) - t )) s; done in F: $(ls $F | grep -c _orientation.json)"
done
T1=$(date +%s); echo "slice $S trace wall $((T1 - T0)) s for ${#todo[@]} images, 8 workers"
echo "$S $SLURM_JOB_ID ${#todo[@]} $((T1 - T0))" >> $LG/wall_s.txt
cp $FAIL $LG/failures_${S}_$SLURM_JOB_ID.txt
echo "failures:"; cat $FAIL
exit $RC
