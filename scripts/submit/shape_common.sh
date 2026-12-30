# Sourced by submit_engine_gate.sh and grind_v3/*.sh after they set SHAPE and W (checkout).
# Sets MK (the shape's metakernel) and PYTHONPATH=$W/src, and defines must, once, sha, put, stage, preflight.
# SHAPE: icq0256 (default of every script), icq0512 or icq1024.
. $W/scripts/submit/node_guard.sh
case $SHAPE in
  icq0256) MK=$W/kernels/dawn_vesta_grv221108_v1.tm;;
  icq0512|icq1024) MK=$W/kernels/dawn_vesta_grv221108_${SHAPE}_v1.tm;;
  *) echo "unknown shape '$SHAPE' (icq0256, icq0512, icq1024)"; exit 1;;
esac
[ -f "$MK" ] || { echo "$MK missing"; exit 1; }
# the metakernel must load exactly this shape's DSK and no other
_dsk=$(sed -n '/^ *\\begindata/,/^ *\\begintext/p' "$MK" | grep -o "[^/']*\.bds" | tr '\n' ' ')
[ "$_dsk" = "dawn_vesta_grv_${SHAPE}_v1.bds " ] || { echo "$MK loads '$_dsk', not the $SHAPE DSK"; exit 1; }
export PYTHONPATH=$W/src       # the package is installed editable from the main checkout
# --- /scratch access: every one goes through must() (or sha, put, stage, preflight, built on it).
# Rule (user, Dec 30 2026). After a timeout the process is killed; then
#   gone within 60 s:  a harmless stall. Logged, tried again, at most 2 retries of the same access;
#   still alive:       a real hang (unkillable Lustre access; SLURM will probably drain the node);
#   3 stalled files in a row, more than 10 in one hour (all jobs together), or a file that also stalls
#   in both retries:   treated like a hang.
# A hang ends the WHOLE job with exit 7, names the file and cancels the other jobs of this grind. After
# exit 7: submit nothing, tell the user. Exit 6: too little of the job's time is left for the next
# access to be stopped before SLURM does it; nothing is wrong, submit the same slice again.
# Never call these in $(...) or a pipe: the exit would end only that subshell.
STALL_LOG=${STALL_LOG:-/home/kaushim07/photometry_mcmc_env/logs/scratch_stalls.txt}   # one line per stall
KILL_WAIT=${KILL_WAIT:-60}; ROW=0; STALLED=0
_tree () { local c; echo $1; for c in $(pgrep -P $1); do _tree $c; done; }                # a pid and its descendants
_alive () { local f s; for f in /proc/$1/task/[0-9]*/stat; do                    # any thread that is not a zombie
    { read -r s < $f; } 2>/dev/null || continue; s=${s##*) }; [[ ${s%% *} == [ZX] ]] || return 0; done; return 1; }
# run_to <seconds> <command...>: the command's status. If it takes longer: TIMED_OUT=1, the command and
# its children are killed, HUNG_FD = the files it had open, ALIVE = the pids alive after KILL_WAIT s.
run_to () { local t=$1 p e x pids n=0; shift; TIMED_OUT=; HUNG_FD=; ALIVE=; "$@" & p=$!; e=$((SECONDS + t))
  while kill -0 $p 2>/dev/null; do
    if [ $SECONDS -ge $e ]; then
      TIMED_OUT=1; HUNG_FD=$(find /proc/$p/fd -type l -printf '%l ' 2>/dev/null); pids=$(_tree $p)
      disown $p 2>/dev/null; kill -9 $pids 2>/dev/null; e=$((SECONDS + KILL_WAIT))
      while :; do ALIVE=; for x in $pids; do _alive $x && ALIVE="$ALIVE $x"; done
        [ -z "$ALIVE" ] || [ $SECONDS -ge $e ] && return 124; sleep 0.2; done; fi
    n=$((n + 1)); if [ $n -le 20 ]; then sleep 0.02; else sleep 0.2; fi; done
  wait $p; }
# cancel_grind: scancel every other job of these scripts (their --comment is shape_grind), pending
# or running. Does nothing unless this job is one of them, so a test can never cancel a real job.
cancel_grind () { local q ids; q=$(mktemp)
  run_to 60 squeue --me -h -o "%i %k" > "$q" || { echo "SQUEUE FAILED: cancel the other jobs of this grind by hand"; return; }
  grep -qx "${SLURM_JOB_ID:-none} shape_grind" "$q" || { echo "nothing cancelled: not listed as a job of this grind"; return; }
  ids=$(awk -v me="$SLURM_JOB_ID" '$2 == "shape_grind" && $1 != me {print $1}' "$q" | tr '\n' ' ')
  [ -n "$ids" ] || { echo "no other job of this grind to cancel"; return; }
  if run_to 60 scancel $ids; then echo "cancelled the other jobs of this grind: $ids"; else echo "SCANCEL FAILED, cancel by hand: $ids"; fi; }
# stop7 <reason>: to stderr (= the job log), so that `must ... > file` cannot swallow the message
stop7 () { { echo "STOP on $(hostname -s): $1. Submit nothing; tell the user."; cancel_grind; } >&2; exit 7; }
# time_left <seconds>: is there time for a limit of <seconds>, the kill and a minute more?
time_left () { [ -z "${SLURM_JOB_END_TIME:-}" ] || [ $((SLURM_JOB_END_TIME - $(date +%s))) -ge $(($1 + KILL_WAIT + 60)) ]; }
_need_time () { time_left $1 || { echo "OUT OF TIME: less than $1 s + kill time left in this job; submit it again (a gate or finalize job under a new name) (${*:2})" >&2; exit 6; }; }
# new_file: the next access belongs to another file; a file without a stall ends the row of stalled ones.
# put, stage and sha are one file each (IN_FILE); any other must() is a file of its own.
new_file () { [ $STALLED = 1 ] || ROW=0; STALLED=0; }
_stalled () { local w=again n                               # <try> <seconds> <command>
  [ $STALLED = 1 ] || { w=first; STALLED=1; ROW=$((ROW + 1)); }
  echo "$(date '+%s %F %T') $w job ${SLURM_JOB_ID:-none} $(hostname -s) try $1: no result in $2 s, killed: $3" | tee -a "$STALL_LOG" >&2 || stop7 "cannot write $STALL_LOG, so stalls cannot be counted"
  [ $ROW -lt 3 ] || stop7 "3 stalled files in a row, the last: $3"
  n=$(awk -v a=$(($(date +%s) - 3600)) '$1 >= a && $4 == "first"' "$STALL_LOG" | wc -l)
  [ $n -le 10 ] || stop7 "$n stalled files in one hour, the last: $3"
  [ $1 -lt 3 ] || stop7 "the same access stalled 3 times: $3"; }
_no_hang () { [ -z "$ALIVE" ] || stop7 "HANG, pid$ALIVE still alive $KILL_WAIT s after kill -9: $1 (open files: ${HUNG_FD:-none})"; }
# must <seconds> <command...>: the command's own status; the rule above on a timeout. The command must be
# safe to repeat.
must () { local k r; [ "${IN_FILE:-0}" = 1 ] || new_file
  for k in 1 2 3; do
    _need_time "$@"; run_to "$@"; r=$?; [ -n "$TIMED_OUT" ] || return $r
    _no_hang "${*:2}"; _stalled $k $1 "${*:2}"; sleep ${RETRY_SLEEP:-15}; done; }
# once <seconds> <command...>: the same for the tracer and the checks (hours, not repeatable): no retry
once () { local r; _need_time "$@"; run_to "$@"; r=$?; [ -n "$TIMED_OUT" ] || return $r
  _no_hang "${*:2}"; stop7 "no result in $1 s, killed: ${*:2} (open files: ${HUNG_FD:-none})"; }
_sha () { exec sha256sum "$1" > "$2"; }
# sha <file>: sets SHA to its sha256 (empty and non-zero if it cannot be read)
sha () { local o r; [ "${IN_FILE:-0}" = 1 ] || new_file; local IN_FILE=1
  o=$(mktemp); SHA=; must 300 _sha "$1" "$o"; r=$?; [ $r = 0 ] && SHA=$(cut -c1-64 "$o"); rm -f "$o"; return $r; }
# put <src> <dst>: copy under a temporary name, compare sha256, rename. An existing <dst> is
# never overwritten: 0 if it has the same content, 1 if it differs. The temporary name holds the job id,
# so the .tmp file of another job is never touched.
put () { local s=$1 d=$2 k a t="$2.tmp.${SLURM_JOB_ID:-$$}" IN_FILE=1; new_file
  sha "$s"; a=$SHA; [ -n "$a" ] || { echo "CANNOT READ $s"; return 1; }
  must 60 mkdir -p "$(dirname "$d")"
  for k in 1 2 3 4; do          # <dst> is looked at in every round: a killed mv may have been done
    if must 60 test -e "$d"; then sha "$d"; [ "$a" = "$SHA" ] && { must 60 rm -f "$t"; return 0; }
      echo "EXISTS WITH OTHER CONTENT, not overwritten: $d"; return 1; fi
    must 300 cp "$s" "$t" && sha "$t" && [ "$a" = "$SHA" ] && must 60 mv -n "$t" "$d" && ! must 60 test -e "$t" && return 0
    echo "copy retry $k $s"; sleep ${RETRY_SLEEP:-15}
  done; echo "COPY FAILED $s"; return 1; }
_same_size () { local a; a=$(stat -c %s "$1") && [ -s "$2" ] && [ "$a" = "$(stat -c %s "$2")" ]; }
# stage <src> <dst dir>: scratch -> node-local
stage () { local k d IN_FILE=1; d=$2/$(basename "$1"); new_file
  for k in 1 2 3 4; do must 240 cp "$1" "$d" && must 60 _same_size "$1" "$d" && return 0
    echo "stage retry $k $1"; sleep ${RETRY_SLEEP:-15}; done
  echo "STAGE FAILED $1"; return 1; }
# preflight <file...>: read the metakernel's kernels and <files> in full before any work: SPICE reads
# them from scratch, where no limit can be set. A hung or unreadable file: exit 7.
preflight () { local f k; k=$(python - "$MK" <<'PY'
import re, sys
t = "".join(re.findall(r"\\begindata(.*?)(?:\\begintext|\Z)", open(sys.argv[1]).read(), re.S))
def lst(key): return re.findall(r"'([^']*)'", re.search(key + r"\s*=\s*\((.*?)\)", t, re.S).group(1))
sym = dict(zip(lst("PATH_SYMBOLS"), lst("PATH_VALUES")))
for k in lst("KERNELS_TO_LOAD"):
    s, rest = k[1:].split("/", 1); print(f"{sym[s]}/{rest}")
PY
  ) && [ -n "$k" ] || { echo "PREFLIGHT: cannot list the kernels of $MK"; exit 1; }
  for f in $k "$@"; do
    sha "$f" || stop7 "preflight: cannot read $f"; done
  echo "preflight ok: $(echo "$k" | wc -l) kernels and $# files readable"; }
