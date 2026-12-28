#!/bin/bash
#SBATCH --job-name=cubes_v3 --nodes=1 --ntasks=1 --cpus-per-task=16 --mem=110G
#SBATCH --partition=main --qos=standard --time=08:00:00
#SBATCH --output=/home/kaushim07/photometry_mcmc_env/logs/cubes_v3_%j.out
# Golden cubes from the v3 Survey geometry: PASS images of the v3 orientation manifest only,
# --min-iof-cos 0, i,e < 50/60/70/80, otherwise the builder's defaults (as the v2 nocut cubes).
# Built on node-local disk, then copied to $C (tmp name, size check, rename; never overwrite).
set -u
cd /home/kaushim07/photometry_mcmc_env; hostname; git rev-parse --short HEAD
V=/scratch/kaushim07/vesta_data/geometry/grv221108_icq0256_v3; C=/scratch/kaushim07/vesta_data/golden
L=${TMPDIR:-/tmp}/cubes_v3_$SLURM_JOB_ID; mkdir -p $L/out
for X in 50 60 70 80; do f=$C/survey_binned_icq0256_i${X}_e${X}_grv221108_v3_nocut.parquet
  [ -e $f ] && { echo "$f exists (no overwrite)"; exit 1; }; done
source ~/miniforge3/etc/profile.d/conda.sh; conda activate photomc_env
RC=0
for X in 50 60 70 80; do n=survey_binned_icq0256_i${X}_e${X}_grv221108_v3_nocut.parquet; t=$(date +%s)
  python -u scripts/extract/build_golden_from_geometry.py --geometry-dir $V/survey \
      --orientation-csv $V/orientation_manifest.csv --incidence $X --emission $X --min-iof-cos 0 \
      --threads 16 --memory 90GB --stage-dir $L/stage --output $L/out/$n || { echo "CUBE FAILED $X"; RC=1; continue; }
  echo "cube $X built in $(( $(date +%s) - t )) s"
  ok=0; for k in 1 2 3 4; do timeout 300 cp $L/out/$n $C/$n.tmp.$SLURM_JOB_ID \
      && [ $(stat -c %s $L/out/$n) = $(stat -c %s $C/$n.tmp.$SLURM_JOB_ID) ] && mv -n $C/$n.tmp.$SLURM_JOB_ID $C/$n && ok=1 && break
    rm -f $C/$n.tmp.$SLURM_JOB_ID; sleep 20; done
  [ $ok = 1 ] && echo "copied $C/$n" || { echo "COPY FAILED $n"; RC=4; }
done
exit $RC
