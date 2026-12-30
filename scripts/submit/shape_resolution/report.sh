#!/bin/bash
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=1 --mem=4G
#SBATCH --partition=main --qos=standard --time=00:15:00
#SBATCH --output=/home/kaushim07/photometry_mcmc_env/logs/%x_%j.out
# usage: sbatch -J shape_report scripts/submit/shape_resolution/report.sh <checkout>
# Tables in results/shape_resolution_50img.{csv,md} from node-local copies of the job outputs
# (reading them on /scratch directly hung, job 27160995).
W=$1; cd $W; hostname; source ~/miniforge3/etc/profile.d/conda.sh; conda activate photomc_env
O=/scratch/kaushim07/vesta_data/shape_resolution_test; L=${TMPDIR:-/tmp}/shape_report_$SLURM_JOB_ID; mkdir -p $L/logs
for f in fit_region_{50,60,70,80}.csv compare_icq{0256_icq0512,0256_icq1024,0512_icq1024}.json gate_icq{0256,0512,1024}.json \
  $(cd $O && timeout 60 ls logs/pilot_icq*.log logs/trace_icq*.log); do ok=0
  for k in 1 2 3 4 5; do timeout 20 cp $O/$f $L/$f && ok=1 && break; echo "retry $k $f"; done
  [ $ok = 1 ] || { echo "COPY FAILED $f"; exit 1; }; done
python scripts/analysis/shape_resolution_report.py --input-dir $L \
  --log-256 /home/kaushim07/photometry_mcmc_env/logs/compare_v2_grv_27120305.out --output results/shape_resolution_50img
