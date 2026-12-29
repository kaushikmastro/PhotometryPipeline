#!/bin/bash
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=3 --mem=24G
#SBATCH --partition=main --qos=standard --time=00:20:00
#SBATCH --output=/home/kaushim07/photometry_mcmc_env/logs/%x_%j.out
# usage: sbatch -J facets_icq<NNNN> scripts/submit/shape_resolution/facets.sh <checkout> <output dir> <0256|0512|1024>
# Mesh size of one Vesta DSK (dsk_shape_resolution.py: mean edge length, mean plate area),
# sha256, frame/centre of every segment and the DSK's own comment area.
set -eu
W=$1; O=$2; q=$3; cd $W; hostname; mkdir -p $O
[ -e $O/facets_icq$q.txt ] && { echo "$O/facets_icq$q.txt exists (no overwrite)"; exit 1; }
source ~/miniforge3/etc/profile.d/conda.sh; conda activate photomc_env
export PYTHONPATH=$W/src
f=/scratch/kaushim07/vesta_data/spice_kernels_grv221108/dawn_vesta_grv_icq${q}_v1.bds
{ sha256sum $f; stat -c '%s bytes' $f
  python - $f <<'PY'
import sys, spiceypy as s
f = sys.argv[1]; h = s.dasopr(f); d = s.dlabfs(h); n = 0
while d is not None:
    n += 1; g = s.dskgd(h, d)
    print("segment", n, "frame", s.frmnam(g.frmcde), "centre", g.center, "type", g.dtype)
    try: d = s.dlafns(h, d)
    except s.utils.exceptions.NotFoundError: d = None
done = False
while not done:
    k, lines, done = s.dasec(h, 100, 256)
    print("\n".join(lines[:k]))
PY
  python scripts/diagnostics/dsk_shape_resolution.py --dsk $f; } 2>&1 | tee $O/facets_icq$q.txt
exit ${PIPESTATUS[0]}
