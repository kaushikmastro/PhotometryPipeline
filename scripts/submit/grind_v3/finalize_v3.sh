#!/bin/bash
#SBATCH --job-name=finalize_v3 --nodes=1 --ntasks=1 --cpus-per-task=2 --mem=8G
#SBATCH --partition=main --qos=standard --time=01:00:00
#SBATCH --output=/home/kaushim07/photometry_mcmc_env/logs/finalize_v3_%j.out
set -u
cd /home/kaushim07/photometry_mcmc_env; hostname; git rev-parse --short HEAD
V=/scratch/kaushim07/vesta_data/geometry/grv221108_icq0256_v3; O=outputs/grind_v3/finalize
source ~/miniforge3/etc/profile.d/conda.sh; conda activate photomc_env
timeout 2400 python -u scripts/submit/grind_v3/finalize_v3.py --v3 $V --all-ids scripts/submit/grind_v3/all_survey_ids.txt \
  --used-before scripts/submit/grind_v3/used_before.txt --uncovered outputs/direction_test/fc2_ck_uncovered_engine_rule.csv --out $O
RC=$?
mkdir -p $V/finalize; for f in $O/*; do for k in 1 2 3; do timeout 120 cp $f $V/finalize/ && break; sleep 10; done; done
exit $RC
