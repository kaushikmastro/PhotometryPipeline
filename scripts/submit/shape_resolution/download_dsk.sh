#!/bin/bash
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=1 --mem=2G
#SBATCH --partition=main --qos=standard --time=00:30:00
#SBATCH --output=/home/kaushim07/photometry_mcmc_env/logs/%x_%j.out
# usage: sbatch -J dl_icq0512 scripts/submit/shape_resolution/download_dsk.sh dawn_vesta_grv_icq0512_v1.bds
# Fetch one Vesta DSK from NAIF into a new directory of its own, check its size against the
# server's Content-Length and its DAS/DSK file id, then move it next to the grv221108 kernels
# (never over an existing file). Prints size and sha256.
set -eu
F=$1; URL=https://naif.jpl.nasa.gov/pub/naif/DAWN/kernels/dsk/$F
K=/scratch/kaushim07/vesta_data/spice_kernels_grv221108
hostname
[ -e $K/$F ] && { echo "$K/$F exists (no overwrite)"; exit 1; }
T=$K/download_$SLURM_JOB_ID; mkdir $T
# resume (-C -) after a dropped transfer (job 27154571 lost 104 MB of icq0512)
ok=0; for k in 1 2 3 4 5 6; do curl -sSf -C - -m 600 -o $T/$F "$URL" && ok=1 && break; echo "retry $k"; sleep 5; done
[ $ok = 1 ] || { echo "DOWNLOAD FAILED; partial file in $T"; exit 1; }
want=$(curl -sSfI -m 60 "$URL" | tr -d '\r' | awk 'tolower($1)=="content-length:"{print $2}')
have=$(stat -c %s $T/$F)
echo "size $have, Content-Length $want, id '$(head -c 8 $T/$F)'"
[ "$have" = "$want" ] && [ "$(head -c 7 $T/$F)" = "DAS/DSK" ] || { echo "BAD DOWNLOAD"; exit 1; }
sha256sum $T/$F
mv -n $T/$F $K/$F; rmdir $T; ls -l $K/$F
