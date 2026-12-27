#!/bin/bash
#SBATCH --job-name=compare_v2_grv
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=8 --mem=48G
#SBATCH --partition=main --qos=standard --time=08:00:00
#SBATCH --output=/home/kaushim07/photometry_mcmc_env/logs/compare_v2_grv_%j.out
# usage: sbatch scripts/submit/submit_compare_v2_grv.sh <name> <images.csv> <gate.json>
# Old (v2) vs new (engine, grv221108) geometry on the same Survey images. No fit.
#  1. trace the images with run_geometry.py (DSK256, kernels/dawn_vesta_grv221108_v1.tm),
#     licensed by <gate.json> (a PASS crater gate of the same commit and kernels);
#  2. copy the geometry to $R/<name>/ at once;
#  3. keep images whose orientation status is PASS in the new manifest AND the v2 recheck
#     CSV (dropped ones are listed): common_pass.csv, used for both cube sets;
#  4. golden cubes old and new, i,e < 50/60/70/80, --min-iof-cos 0, otherwise defaults;
#  5. compare_geometry_sets.py: bins, pixels, median/p90 |di|, |de| per region.
set -u
N=$1; LIST=$2; GATE=$3
cd /home/kaushim07/photometry_mcmc_env
hostname; git rev-parse HEAD; git status --porcelain -- src kernels
D=/scratch/kaushim07/vesta_data
R=$D/geometry/compare_v2_grv; C=$D/golden/compare_v2_grv/$N
V2=$D/geometry/gaskell_dsk256_110825_v2/survey
V2CSV=$D/geometry/gaskell_dsk256_110825_v2/orientation_recheck_1eda8de.csv
MK=$PWD/kernels/dawn_vesta_grv221108_v1.tm
O=outputs/compare_v2_grv/$N
for p in $O $R/$N $R/$N.partial $R/${N}_outputs $C; do [ -e $p ] && { echo "$p exists (no overwrite)"; exit 1; }; done
mkdir -p $O $R $C
IDS=$(grep -v '^#' $LIST | tail -n +2 | cut -d, -f1)
echo "$(echo $IDS | wc -w) images"
L=${TMPDIR:-/tmp}/compare_$SLURM_JOB_ID; RAW=$L/data/calibrated_raw_images/survey; mkdir -p $RAW $L/v2
stage () { for k in 1 2 3; do timeout 240 cp "$1" "$2" && return 0; echo "retry $k $1"; done; echo "FAILED $1"; exit 1; }
# copy a directory tree to scratch file by file (a single cp -r hung on Lustre, job 27117453)
tocopy () { local s=$1 d=$2 f k ok; mkdir -p "$d" || return 1
  for f in $(cd "$s" && find . -type f | sort); do ok=0
    for k in 1 2 3 4; do mkdir -p "$d/$(dirname $f)" && timeout 300 cp "$s/$f" "$d/$f" \
      && [ $(stat -c %s "$s/$f") = $(stat -c %s "$d/$f") ] && ok=1 && break; echo "copy retry $k $f"; sleep 20; done
    [ $ok = 1 ] || { echo "COPY FAILED $f"; return 1; }
  done; }
for id in $IDS; do
  for e in IMG LBL; do stage $D/calibrated_raw_images/survey/$id.$e $RAW/; done
  stage $V2/${id}_geometry.parquet $L/v2/
done
for id in $IDS; do echo $RAW/$id.IMG; done > $L/list.txt
source ~/miniforge3/etc/profile.d/conda.sh; conda activate photomc_env
T0=$(date +%s)
python -u scripts/geometry/run_geometry.py --data-root $L/data --metakernel $MK --mode DSK256 \
    --output-subdir geometry/new --image-list $L/list.txt --workers 8 --registration-gate $GATE
RC=$?; T1=$(date +%s)
echo "trace exit $RC, wall $((T1 - T0)) s, $(echo $IDS | wc -w) images, 8 workers"
echo "$((T1 - T0)) $(echo $IDS | wc -w) 8" > $O/trace_wall_s_nimg_workers.txt
NEW=$L/data/geometry/new/survey
tocopy $L/data/geometry/new $R/$N.partial && mv $R/$N.partial $R/$N \
  && echo "geometry copied to $R/$N" || echo "COPY TO SCRATCH FAILED"
cp $L/data/geometry/new/orientation_manifest.csv $O/orientation_manifest_new.csv
[ $RC = 0 ] || { echo "TRACE FAILED: stop"; tocopy $O $R/${N}_outputs; exit 1; }
python - "$O/orientation_manifest_new.csv" "$V2CSV" "$LIST" "$O" <<'PY'
import sys, pandas as pd
new, old, lst, out = sys.argv[1:]
ids = [l.split(",")[0] for l in open(lst) if l.strip() and not l.startswith(("#", "image_id"))]
n = pd.read_csv(new).set_index("image_id")["status"]; o = pd.read_csv(old).set_index("image_id")["status"]
rows = [{"image_id": i, "status_old": o.get(i, "MISSING"), "status_new": n.get(i, "MISSING")} for i in ids]
df = pd.DataFrame(rows); keep = (df.status_old == "PASS") & (df.status_new == "PASS")
df.to_csv(f"{out}/orientation_old_new.csv", index=False)
pd.DataFrame({"image_id": df.image_id[keep], "status": "PASS"}).to_csv(f"{out}/common_pass.csv", index=False)
print(f"orientation: {keep.sum()} of {len(df)} PASS in both; dropped: {df[~keep].to_dict('records')}")
PY
for X in 50 60 70 80; do
  for S in old new; do
    G=$L/v2; [ $S = new ] && G=$NEW
    python -u scripts/extract/build_golden_from_geometry.py --geometry-dir $G --orientation-csv $O/common_pass.csv \
        --incidence $X --emission $X --min-iof-cos 0 --threads 8 --stage-dir $L/stage_${S}_$X \
        --output $C/survey_${S}_i${X}_e${X}_nocut.parquet || { echo "CUBE FAILED $S $X"; RC=1; }
  done
done
ARGS=""; for X in 50 60 70 80; do ARGS="$ARGS --cube-old $X=$C/survey_old_i${X}_e${X}_nocut.parquet --cube-new $X=$C/survey_new_i${X}_e${X}_nocut.parquet"; done
python -u scripts/diagnostics/compare_geometry_sets.py --old-dir $L/v2 --new-dir $NEW --images $O/common_pass.csv \
    $ARGS --min-iof-cos 0 --output $O/compare.json || RC=1
tocopy $O $R/${N}_outputs && echo "outputs copied to $R/${N}_outputs"
exit $RC
