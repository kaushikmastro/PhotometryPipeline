#!/bin/bash
# End-to-end test of scripts/submit/grind_v3/grind_v3.sh (resume, exit codes, no overwriting) in a
# copy of the checkout with a stub tracer and fake images. usage: grind_v3_smoke.sh <checkout>.
# Writes only under $TMPDIR, never reads /scratch. Exit 1 if any check fails.
W=$1; T=${TMPDIR:?}/smoke; mkdir -p $T/data/calibrated_raw_images/survey $T/kern; cd $T
mkdir c; cp -r $W/scripts $W/src $W/kernels c/; cp $W/.gitignore c/; cp -r $W/configs c/; cd c; git init -q .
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
    if i == os.environ.get("STOP_TRACE"): Path(os.environ["STOP_FILE"]).write_text("job 99: test\n")
    if i == "I05": print(f"x - ERROR - Target item failure summary -> File: {f} | Trace context: {i}: nearest FC2 CK epoch is +400 s: no FC2 pointing for this image"); bad = 1; continue
    if i == "I07" and Path(a.data_root, "../../fail07").resolve().exists(): bad = 1; continue
    (out / f"{i}_geometry.parquet").write_text("geom " + i); (out / f"{i}_orientation.json").write_text(json.dumps({"id": i}))
sys.exit(bad)
PY
sed -i "s#^DATA_ROOT=.*#DATA_ROOT=$T/data#; s#^PROJECT_ROOT=.*#PROJECT_ROOT=$T/out#" configs/cluster.env; mkdir -p $T/out/logs
sed -i "s#/scratch/kaushim07/vesta_data/spice_kernels_grv221108#$T/kern#; s#/scratch/kaushim07/vesta_data/spice_kernels'#$T/kern'#" kernels/*.tm
for k in $(grep -ho "'\$[A-Z]*/[^']*'" kernels/*.tm | tr -d "'" | sed 's#.*/##' | sort -u); do echo $k > $T/kern/$k; done
git add -A; git -c user.name=t -c user.email=t@t commit -qm t; C=$(git rev-parse --short HEAD)
for i in $(seq -w 1 40); do echo I$i; echo x > $T/data/calibrated_raw_images/survey/I$i.IMG; echo x > $T/data/calibrated_raw_images/survey/I$i.LBL; done > $T/slice_9.txt
mkdir $T/bin; export PATH=$T/bin:$PATH      # stubs: no real job is ever listed or cancelled, any host counts as c020
printf '#!/bin/bash\n[ "$1" = -s ] && echo c020 || echo smoke\n' > $T/bin/hostname
printf '#!/bin/bash\ncase "$*" in *%%k*) printf "21 RUNNING shape_grind\\n22 PENDING shape_grind\\n23 RUNNING shape_grind\\n24 PENDING (null)\\n26 PENDING shape_grind\\n";; *) echo c020;; esac\n' > $T/bin/squeue
printf '#!/bin/bash\necho "$*" >> %s/cancelled\n' $T > $T/bin/scancel; chmod +x $T/bin/*
unset SLURM_JOB_END_TIME GRIND_NODES GRIND_CONFIG SLURM_CPUS_PER_TASK; export GRIND_CHECKOUT=$T/c GUARD_WAIT=0 SLURM_JOB_ID=1 RETRY_SLEEP=0 KILL_WAIT=2 HANG_WAIT=2 STALL_LOG=$T/stalls STOP_FILE=$T/STOP; echo gate > $T/g.json; echo gate > $T/refuse; G="bash scripts/submit/grind_v3/grind_v3.sh"; F=$T/data/geometry/grv221108_icq0512_v3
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
ck "STOP file written" "$(grep -c "cannot read" $T/STOP)" 1; SLURM_JOB_ID=6 $G --shape icq0512 $T/slice_9.txt $T/g.json $C > o5 2>&1; ck "no job starts while it exists: exit 9" $? 9; rm $T/STOP
# --- /scratch accesses that time out (user's rule, Dec 30, in shape_common.sh). cp hangs on $HANG in every call,
# on $ONCE in the first call per argument list; with $T/unkillable, kill -9 has no effect
echo de421.bsp > $T/kern/de421.bsp; rm -f $T/fail07; F4=$T/data/geometry/grv221108_icq1024_v3/survey; : > $T/cp_calls
cat > $T/bin/cp <<EOS
#!/bin/bash
n=\$(grep -cxF "\$*" $T/cp_calls); echo "\$*" >> $T/cp_calls
[ -n "\$HANG" ] && [[ "\$*" =~ \$HANG ]] && exec sleep ${HANG_S:-60} > /dev/null 2>&1
[ -n "\$ONCE" ] && [ \$n = 0 ] && [[ "\$*" =~ \$ONCE ]] && exec sleep 60 > /dev/null 2>&1
exec /usr/bin/cp "\$@"
EOS
chmod +x $T/bin/cp; export SLURM_JOB_ID=21; G4="$G --shape icq1024 $T/slice_9.txt $T/g.json"
sed -i -e 's/local t=$1 /local t=8 /' -e "s#kill -9 \$pids 2>/dev/null;#{ [ -e $T/unkillable ] || kill -9 \$pids; } 2>/dev/null;#" scripts/submit/shape_common.sh
ck "stub of kill in place" "$(grep -c "$T/unkillable" scripts/submit/shape_common.sh)" 1
git -c user.name=t -c user.email=t@t commit -qam t3; C=$(git rev-parse --short HEAD); touch $T/unkillable
HANG_S=20 HANG=I21.IMG $G4 $C > o8 2>&1; ck "unkillable raw image: exit 7" $? 7
ck "tried once" "$(grep -c 'I21.IMG' $T/cp_calls)" 1; ck "no further image touched" "$(grep -cE 'I(2[2-9]|[34][0-9])' $T/cp_calls)" 0
ck "names the file" "$(grep -c '^STOP.*still alive.*I21.IMG' o8)" 1; ck "the finished batch is kept" "$(ls $F4/*.parquet | wc -l)" 15
ck "held until the process was gone" "$(grep -cE '^HOLDING this job|^the hung process is gone' o8)" 2
ck "cancels the pending grind jobs only" "$(cat $T/cancelled 2>/dev/null)" "--state=PENDING 22 26"
: > $T/cp_calls; rm $T/STOP; HANG_S=20 HANG=survey/I18_geometry.parquet $G4 $C > o9 2>&1; ck "unkillable copy to scratch: exit 7" $? 7
ck "tried once (write)" "$(grep -c 'I18_geometry.parquet' $T/cp_calls)" 1; ck "no further image copied" "$(ls $F4/*.parquet | wc -l)" 16
rm $T/unkillable $T/STOP; HANG_TRACE=I18 $G4 $C > o9 2>&1; ck "hanging tracer: exit 7" $? 7
ck "names the command" "$(grep -c '^STOP.*trace ' o9)" 1; ck "nothing more after the tracer hang" "$(ls $F4/*.parquet | wc -l)" 16
: > $T/cp_calls; rm $T/STOP; ONCE='I2[2-9].(IMG|LBL)' $G4 $C > o9 2>&1; ck "three stalled files in a row: exit 7" $? 7
ck "says so" "$(grep -c '^STOP.*3 stalled files in a row' o9)" 1; ck "nothing after the third" "$(grep -cE 'I(23.LBL|2[4-9]|3[0-9])' $T/cp_calls)" 0
rm $T/STOP; SLURM_JOB_END_TIME=$(($(date +%s) + 9000)) $G4 $C > o9 2>&1; ck "not enough time for a batch: exit 6" $? 6; ck "nothing traced" "$(ls $F4/*.parquet | wc -l)" 16
STOP_TRACE=I19 $G4 $C > o9 2>&1; ck "STOP file of another job: ends cleanly, exit 9" $? 9; ck "nothing copied after it, nothing half done" "$(ls $F4 | grep -c parquet) $(ls $F4 | grep -c tmp)" "16 0"; ck "no hold, nothing cancelled, file kept" "$(grep -cE 'HOLDING|cancelled' o9) $(cat $T/STOP)" "0 job 99: test"; rm $T/STOP
echo half > $F4/I19_geometry.parquet.tmp.99; echo half > $F4/I20_orientation.json.tmp.99; : > $T/stalls; : > $T/cp_calls; export SLURM_JOB_ID=25
ONCE='I(21.IMG|30_geometry.parquet)' $G4 $C > o9 2>&1; ck "killable stalls are retried: exit 0" $? 0
ck "all images there" "$(ls $F4/*.parquet $F4/*.json | wc -l)" 78; ck "stalls logged" "$(grep -c ' first job 25 ' $T/stalls)" 2
ck "leftover .tmp files listed, untouched" "$(grep -c '\.tmp\.99$' o9) $(cat $F4/*.tmp.99 | tr '\n' ' ')" "2 half half "
echo "# dirty" >> scripts/submit/shape_common.sh
$G --shape icq0512 $T/slice_9.txt $T/g.json $C > o7 2>&1; ck "dirty tree refused" "$? $(tail -1 o7)" "1 dirty tree"
ck "reasons kept per batch" "$(ls $F/logs/failures_slice_9_part1of2_2_b0.txt | wc -l)" 1
echo "$n checks, $bad failed"; [ $bad = 0 ]
