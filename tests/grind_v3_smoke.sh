#!/bin/bash
# End-to-end test of scripts/submit/grind_v3/grind_v3.sh (resume, exit codes, no overwriting) in a
# copy of the checkout with a stub tracer and fake images. usage: grind_v3_smoke.sh <checkout>.
# Writes only under $TMPDIR, never reads /scratch. Exit 1 if any check fails.
W=$1; T=${TMPDIR:?}/smoke; mkdir -p $T/data/calibrated_raw_images/survey $T/kern; cd $T
mkdir c; cp -r $W/scripts $W/src $W/kernels c/; cp $W/.gitignore c/; cd c; git init -q .
cat > scripts/geometry/run_geometry.py <<'PY'
import argparse, json, os, sys, time
from pathlib import Path
p = argparse.ArgumentParser()
for o in ("data-root", "metakernel", "mode", "output-subdir", "image-list", "workers", "registration-gate"): p.add_argument("--" + o)
a = p.parse_args(); print("Registration gate PASS stub", Path(a.metakernel).name, a.registration_gate)
if a.registration_gate.endswith("/refuse"): sys.exit(2)
out = Path(a.data_root) / a.output_subdir / "survey"; bad = 0
for f in map(Path, open(a.image_list).read().split()):
    i = f.stem
    if i == os.environ.get("HANG_TRACE"): time.sleep(90)
    if i == "I05": print(f"x - ERROR - Target item failure summary -> File: {f} | Trace context: {i}: nearest FC2 CK epoch is +400 s: no FC2 pointing for this image"); bad = 1; continue
    if i == "I07" and Path(a.data_root, "../../fail07").resolve().exists(): bad = 1; continue
    (out / f"{i}_geometry.parquet").write_text("geom " + i); (out / f"{i}_orientation.json").write_text(json.dumps({"id": i}))
sys.exit(bad)
PY
sed -i "s#^D=/scratch/kaushim07/vesta_data#D=$T/data#; s#^M=.*#M=$T/c#" scripts/submit/grind_v3/grind_v3.sh
sed -i "s#/scratch/kaushim07/vesta_data/spice_kernels_grv221108#$T/kern#; s#/scratch/kaushim07/vesta_data/spice_kernels'#$T/kern'#" kernels/*.tm
for k in $(grep -ho "'\$[A-Z]*/[^']*'" kernels/*.tm | tr -d "'" | sed 's#.*/##' | sort -u); do echo $k > $T/kern/$k; done
git add -A; git -c user.name=t -c user.email=t@t commit -qm t; C=$(git rev-parse --short HEAD)
for i in $(seq -w 1 40); do echo I$i; echo x > $T/data/calibrated_raw_images/survey/I$i.IMG; echo x > $T/data/calibrated_raw_images/survey/I$i.LBL; done > $T/slice_9.txt
export SLURM_JOB_ID=1 RETRY_SLEEP=0 GRIND_NODES=$(hostname -s); echo gate > $T/g.json; echo gate > $T/refuse; G="bash scripts/submit/grind_v3/grind_v3.sh"; F=$T/data/geometry/grv221108_icq0512_v3
n=0; bad=0
ck () { n=$((n + 1)); if [ "$2" = "$3" ]; then echo "OK   $1 ($2)"; else bad=$((bad + 1)); echo "FAIL $1: got '$2', want '$3'"; tail -n 4 $(ls -t o[0-9] | head -1); fi; }
$G --shape icq0512 $T/slice_9.txt $T/refuse $C > o0 2>&1; ck "gate refusal exits 2" $? 2
$G --shape icq0512 $T/slice_9.txt $T/g.json deadbee > o0 2>&1; ck "wrong commit refused" $? 1
$G --shape icq0512 --part 3/2 $T/slice_9.txt $T/g.json $C > o0 2>&1; ck "bad part refused" $? 1
$G --shape icq0512 slice_9.txt $T/g.json $C > o0 2>&1; ck "missing (relative) slice file" $? 1
$G $T/slice_9.txt $T/g.json $C --shape icq0512 > o0 2>&1; ck "--shape after the arguments refused" $? 1
GRIND_NODES=c999 $G --shape icq0512 $T/slice_9.txt $T/g.json $C > o0 2>&1; ck "node not allowed" $? 8
ck "nothing written so far by those" "$(ls $F/survey | wc -l)" 0
mkdir -p $T/data/geometry/grv221108_icq0256_v3/finalize; $G $T/slice_9.txt $T/g.json $C > o0 2>&1; ck "finalized icq0256 product refused" $? 1
ck "finalized product untouched" "$(find $T/data/geometry/grv221108_icq0256_v3 | wc -l)" 2
SLURM_JOB_ID=2 $G --shape icq0512 --part 1/2 $T/slice_9.txt $T/g.json $C > o1 2>&1; ck "part 1: only the no-pointing image missing" $? 0
ck "part 1 parquets" $(ls $F/survey/*.parquet | wc -l) 19
mkdir $F/survey/I02_geometry.parquet.d; echo other > $F/survey/I04_geometry.parquet; mkdir -p $T/data/geometry; touch $T/x
SLURM_JOB_ID=3 $G --shape icq0512 --part 2/2 $T/slice_9.txt $T/g.json $C > o2 2>&1; ck "foreign file in F: exit 4" $? 4
ck "foreign file untouched" "$(cat $F/survey/I04_geometry.parquet)" other; ck "reported" "$(grep -c 'I04,copy_failed' $F/logs/failures_slice_9_part2of2_3.txt)" 1
rm -r $F/survey/I02_geometry.parquet.d $F/survey/I04_geometry.parquet $F/survey/I07*
SLURM_JOB_ID=4 $G --shape icq0512 $T/slice_9.txt $T/g.json $C > o3 2>&1; ck "resume" $? 0; ck "resume traced only the missing" "$(grep -o '[0-9]* to trace' o3)" "3 to trace"
ck "all there" "$(ls $F/survey | wc -l)" 78; ck "metakernel of the shape" "$(grep -c 'stub dawn_vesta_grv221108_icq0512_v1.tm' o3)" 2; ck "tmp files" "$(ls $F/survey | grep -c tmp)" 0
rm $F/survey/I07*; touch $T/fail07; grep -n "fail07" scripts/geometry/run_geometry.py >/dev/null; ls -d $T/fail07 >/dev/null
sed -i "s#Path(a.data_root, \"../../fail07\").resolve()#Path('$T/fail07')#" scripts/geometry/run_geometry.py; git -c user.name=t -c user.email=t@t commit -qam t2; C=$(git rev-parse --short HEAD)
SLURM_JOB_ID=5 $G --shape icq0512 $T/slice_9.txt $T/g.json $C > o4 2>&1; ck "silent failure: exit 5" $? 5; ck "logged" "$(grep -c 'I07,no output and no error' $F/logs/failures_slice_9_5.txt)" 1
rm $T/kern/de421.bsp; SLURM_JOB_ID=6 $G --shape icq0512 $T/slice_9.txt $T/g.json $C > o5 2>&1; ck "unreadable kernel: exit 7" $? 7
# --- a copy that hangs (user's rule, Dec 30): one try, exit 7, no further image, other grind jobs cancelled
echo de421.bsp > $T/kern/de421.bsp; rm -f $T/fail07; mkdir $T/bin; F4=$T/data/geometry/grv221108_icq1024_v3/survey
printf '#!/bin/bash\necho "$*" >> %s/cp_calls\ncase "$*" in *$HANG*) exec sleep 60 >/dev/null 2>&1;; esac\nexec /usr/bin/cp "$@"\n' $T > $T/bin/cp
printf '#!/bin/bash\nprintf "21 shape_grind\\n22 shape_grind\\n23 shape_grind\\n24 (null)\\n"\n' > $T/bin/squeue
printf '#!/bin/bash\necho "$*" >> %s/cancelled\n' $T > $T/bin/scancel; chmod +x $T/bin/*
sed -i 's/local t=$1 /local t=8 /' scripts/submit/shape_common.sh; git -c user.name=t -c user.email=t@t commit -qam t3; C=$(git rev-parse --short HEAD)
HANG=I21.IMG PATH=$T/bin:$PATH SLURM_JOB_ID=21 $G --shape icq1024 $T/slice_9.txt $T/g.json $C > o8 2>&1; ck "hanging raw image: exit 7" $? 7
ck "tried once" "$(grep -c 'I21.IMG' $T/cp_calls)" 1; ck "no further image touched" "$(grep -cE 'I(2[2-9]|[34][0-9])' $T/cp_calls)" 0
ck "names the file" "$(grep -c '^STOP.*I21.IMG' o8)" 1; ck "the finished batch is kept" "$(ls $F4/*.parquet | wc -l)" 15
ck "cancels the other grind jobs only" "$(cat $T/cancelled 2>/dev/null)" "22 23"
: > $T/cp_calls; HANG=survey/I18_geometry.parquet PATH=$T/bin:$PATH SLURM_JOB_ID=21 $G --shape icq1024 $T/slice_9.txt $T/g.json $C > o9 2>&1; ck "hanging copy to scratch: exit 7" $? 7
ck "tried once (write)" "$(grep -c 'I18_geometry.parquet' $T/cp_calls)" 1; ck "no further image copied" "$(ls $F4/*.parquet | wc -l)" 16
HANG=none HANG_TRACE=I18 PATH=$T/bin:$PATH SLURM_JOB_ID=21 $G --shape icq1024 $T/slice_9.txt $T/g.json $C > o9 2>&1; ck "hanging tracer: exit 7" $? 7
ck "names the command" "$(grep -c "^STOP.*trace " o9)" 1; ck "nothing more after the tracer hang" "$(ls $F4/*.parquet | wc -l)" 16
echo "# dirty" >> scripts/submit/shape_common.sh
$G --shape icq0512 $T/slice_9.txt $T/g.json $C > o7 2>&1; ck "dirty tree refused" "$? $(tail -1 o7)" "1 dirty tree"
ck "reasons kept per batch" "$(ls $F/logs/failures_slice_9_part1of2_2_b0.txt | wc -l)" 1
echo "$n checks, $bad failed"; [ $bad = 0 ]
