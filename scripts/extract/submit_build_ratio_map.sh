#!/bin/bash
# SLURM wrapper for build_ratio_map.py. All arguments are passed through.
#
#   sbatch scripts/extract/submit_build_ratio_map.sh --limit-images 10 \
#       --output-dir /scratch/kaushim07/vesta_data/ratio_maps/pilot10
#   sbatch scripts/extract/submit_build_ratio_map.sh            # all PASS images
#
# Inputs are read in place. To stage them chunk by chunk to node-local disk (Lustre reads
# have hung before), pass --stage-dir "$SLURM_TMPDIR/ratio_stage" or similar.
#SBATCH --job-name=ratio_map
#SBATCH --output=logs/ratio_map_%j.out
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --partition=main
#SBATCH --qos=standard
set -euo pipefail
source "$HOME/miniforge3/etc/profile.d/conda.sh"
conda activate photomc_env
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../..}"
echo "host $(hostname)  job ${SLURM_JOB_ID:-none}  commit $(git rev-parse HEAD)"
/usr/bin/time -v python -u scripts/extract/build_ratio_map.py "$@"
