# Sourced by the shape-resolution jobs (CLAUDE.md "Shape-resolution test"). Needs W (checkout).
set -u
D=/scratch/kaushim07/vesta_data
RAWS=$D/calibrated_raw_images/survey
V3=$D/geometry/grv221108_icq0256_v3/survey          # existing 256 geometry (engine 4db1e81)
G=$D/geometry/shape_resolution_test                 # new geometry: pilot_icq<q>/survey, icq<q>/survey
C=$D/golden/shape_resolution_test                   # cubes
O=$D/shape_resolution_test                          # gates, manifests, comparisons, fits, logs
LIST=$W/scripts/submit/shape_resolution/images50_seed20261225.csv
mk () { [ $1 = 0256 ] && echo $W/kernels/dawn_vesta_grv221108_v1.tm || echo $W/kernels/dawn_vesta_grv221108_icq$1_v1.tm; }
cd $W; hostname; git rev-parse HEAD
[ -z "$(git status --porcelain -- src scripts kernels)" ] || { echo "dirty checkout"; exit 1; }
source ~/miniforge3/etc/profile.d/conda.sh; conda activate photomc_env
export PYTHONPATH=$W/src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python - $W <<'PY' || exit 1
import sys, photometry, photometry_etl.etl.geometry_engine as g
print("code:", g.__file__, photometry.__file__)
sys.exit(not (g.__file__.startswith(sys.argv[1]) and photometry.__file__.startswith(sys.argv[1])))
PY
# put <src> <dst>: copy under a temporary name, compare sha256, rename; never overwrites
put () { local k a b; [ -e "$2" ] && { echo "EXISTS, not overwritten: $2"; return 1; }
  mkdir -p "$(dirname "$2")"; a=$(sha256sum < "$1")
  for k in 1 2 3 4; do
    timeout 300 cp "$1" "$2.tmp.$SLURM_JOB_ID" && b=$(timeout 300 sha256sum < "$2.tmp.$SLURM_JOB_ID") \
      && [ "$a" = "$b" ] && mv -n "$2.tmp.$SLURM_JOB_ID" "$2" && return 0
    echo "copy retry $k $1"; rm -f "$2.tmp.$SLURM_JOB_ID"; sleep 10
  done; echo "COPY FAILED $1"; return 1; }
stage () { local k; for k in 1 2 3 4; do timeout 240 cp "$1" "$2" && return 0; echo "stage retry $k $1"; sleep 5; done; echo "STAGE FAILED $1"; exit 1; }
ids50 () { grep '^FC2' $LIST | cut -d, -f1; }
