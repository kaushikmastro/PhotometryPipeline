#!/bin/bash
#SBATCH --job-name=kernel_probe
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=2 --mem=8G
#SBATCH --partition=main --qos=standard --time=00:45:00
#SBATCH --output=/home/kaushim07/photometry_mcmc_env/logs/kernel_probe_%j.out
# usage: sbatch scripts/submit/submit_kernel_probe.sh <images-file>
# Writes the re-trace metakernels d and e (new files only) and runs kernel_probe.py at the
# epochs of the listed images (first CSV column). Diagnostic only; reads kernels, writes JSON.
set -u
LIST=$1
cd /home/kaushim07/photometry_mcmc_env
hostname; git rev-parse HEAD; git status --porcelain -- scripts/diagnostics scripts/submit
R=/scratch/kaushim07/vesta_data/geometry/pole_retrace_grv_20261223
source ~/miniforge3/etc/profile.d/conda.sh; conda activate photomc_env
mkdir -p $R/mk outputs/pole_retrace
for v in d e; do  # same content on a re-run: cmd_metakernel accepts an identical file
  python -u scripts/diagnostics/pole_retrace.py metakernel --variant $v --output $R/mk/retrace_$v.tm || exit 1
done
IMGS=$(grep -v '^#' $LIST | cut -d, -f1 | tr '\n' ' ')
python -u scripts/diagnostics/kernel_probe.py --images $IMGS --mk-d $R/mk/retrace_d.tm \
    --mk-e $R/mk/retrace_e.tm --output outputs/pole_retrace/kernel_probe_${SLURM_JOB_ID}.json
