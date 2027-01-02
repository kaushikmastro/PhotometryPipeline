#!/bin/bash
#SBATCH --job-name=common_list --nodes=1 --ntasks=1
#SBATCH --comment=shape_grind --no-requeue
# usage: submit_allowed.sh scripts/submit/grind_v3/common_list.sh [--checkout <dir>] <output csv (new)>
# Survey only: the images with orientation PASS in all three shapes (common_pass.py). Exit 3 unless they are exactly
# the PASS images of icq0256 v3 (1,097). Exit 6, 7, 9: shape_common.sh.
set -u
SHAPE=icq0256; PHASE=survey; W=${GRIND_CHECKOUT:-}
while [[ "${1:-}" == --* ]]; do case "$1" in --checkout) W=$2;; *) echo "unknown option $1"; exit 1;; esac; shift 2; done
[ -n "$W" ] && [ $# = 1 ] || { echo "need [--checkout <dir>] <output csv>, got: $*"; exit 1; }
. $W/scripts/submit/shape_common.sh
guard_node
source "$CONDA_SH"; conda activate "$CONDA_ENV"; cd $W; git rev-parse --short HEAD
must 300 python scripts/submit/grind_v3/common_pass.py --geometry-root $GEOMETRY_ROOT --out $1
