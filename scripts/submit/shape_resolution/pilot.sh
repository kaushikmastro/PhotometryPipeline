#!/bin/bash
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=16 --mem=64G
#SBATCH --partition=main --qos=standard --time=04:00:00
#SBATCH --output=/home/kaushim07/photometry_mcmc_env/logs/%x_%j.out
# usage: sbatch -J shape_pilot scripts/submit/shape_resolution/pilot.sh <checkout>
# The 5 Survey gate images with DSK icq0256, icq0512 and icq1024, traced at the same time on one
# node (5 workers each), so the times per image are comparable; crater gate per shape; and
# whether the icq0256 trace is identical to the v3 product (every column, every row).
W=$1; . $W/scripts/submit/shape_resolution/common.sh
for q in 0256 0512 1024; do for p in $G/pilot_icq$q $O/gate_icq$q.json; do [ -e $p ] && { echo "$p exists"; exit 1; }; done; done
IDS=$(python -c "from photometry_etl.etl.registration_gate import GATE_IMAGES as g; print(*g['survey'])")
L=${TMPDIR:-/tmp}/shape_pilot_$SLURM_JOB_ID; RAW=$L/data/calibrated_raw_images/survey; mkdir -p $RAW $O/logs
for i in $IDS; do for e in IMG LBL; do stage $RAWS/$i.$e $RAW/; done; echo $RAW/$i.IMG >> $L/list.txt; done
RC=0
one () { local q=$1 P=$L/data/geometry/pilot_icq$1 r f
  python -u scripts/geometry/run_geometry.py --data-root $L/data --metakernel $(mk $q) --mode DSK256 \
    --output-subdir geometry/pilot_icq$q --image-list $L/list.txt --workers 5 > $L/pilot_icq$q.log 2>&1; r=$?
  put $L/pilot_icq$q.log $O/logs/pilot_icq${q}_$SLURM_JOB_ID.log
  [ $r = 0 ] || { echo "TRACE FAILED icq$q"; tail -5 $L/pilot_icq$q.log; return 1; }
  python -u scripts/diagnostics/crater_check.py --geometry-dir $P/survey --raw-dir $RAW --phase survey \
    --output $L/gate_icq$q.json > $L/crater_$q.txt 2>&1; r=$?
  sed "s/^/icq$q /" $L/crater_$q.txt; put $L/gate_icq$q.json $O/gate_icq$q.json || return 1
  for f in $(cd $P && find . -type f ! -name '.ungated*'); do put $P/$f $G/pilot_icq$q/$f || return 1; done
  return $r; }
p=(); for q in 0256 0512 1024; do one $q & p+=($!); done
for x in ${p[@]}; do wait $x || RC=3; done
python - $L/data/geometry/pilot_icq0256/survey $V3 $IDS <<'PY' || RC=4
import sys, pandas as pd
new, old, *ids = sys.argv[1:]; bad = 0
for i in ids:
    a, b = (pd.read_parquet(f"{d}/{i}_geometry.parquet") for d in (new, old))
    same = a.equals(b); bad += not same
    print("icq0256 vs v3", i, len(a), len(b), "identical" if same else "DIFFERENT")
sys.exit(bool(bad))
PY
python scripts/diagnostics/shape_resolution.py times $O/logs/pilot_icq*_$SLURM_JOB_ID.log
echo "pilot exit $RC"; exit $RC
