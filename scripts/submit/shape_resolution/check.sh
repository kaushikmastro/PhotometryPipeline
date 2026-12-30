#!/bin/bash
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=2 --mem=8G
#SBATCH --partition=main --qos=standard --time=00:30:00
#SBATCH --output=/home/kaushim07/photometry_mcmc_env/logs/%x_%j.out
# usage: sbatch -J shape_check scripts/submit/shape_resolution/check.sh <checkout>
# The 50 images complete, orientation PASS and one provenance per shape (exit 3 otherwise);
# writes the one image list all cubes use.
W=$1; . $W/scripts/submit/shape_resolution/common.sh
python scripts/diagnostics/shape_resolution.py check --list $LIST --output-dir $O \
  --shape 0256=$V3 --shape 0512=$G/icq0512/survey --shape 1024=$G/icq1024/survey
