# Sourced by submit_engine_gate.sh and grind_v3/*.sh after they set SHAPE, PHASE (default survey) and W (checkout).
# Sets the config (configs/cluster.env), MK (the shape's metakernel), V (the product folder), RAWS (raw images) and
# PYTHONPATH=$W/src; defines must, once, sha, put, stage, preflight, check_stop.
# SHAPE: icq0256 (default of every script), icq0512 or icq1024.
. $W/scripts/submit/node_guard.sh
PHASE=${PHASE:-survey}; RAWS=$DATA_ROOT/calibrated_raw_images/$PHASE
case $PHASE in survey) V=$GEOMETRY_ROOT/grv221108_${SHAPE}_v3;; hamo|lamo) V=$GEOMETRY_ROOT/grv221108_${SHAPE}_v3_$PHASE;;
  *) echo "unknown phase '$PHASE' (survey, hamo, lamo)"; exit 1;; esac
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
#   it ends within HANG_WAIT (usually at once): a stall. Logged, tried again, at most 2 retries of the same access;
#   still alive after that:                 a real hang.
# A real hang, 3 stalled files in a row, 10 in one hour (all jobs together), or a third stall of
# the same access STOPS the grind (stop7): write the STOP file ($STOP_FILE, node_guard.sh), cancel the
# PENDING jobs of these scripts, print STOP, hold this job until the hung process is gone or the job's
# time is nearly up (leaving earlier makes SLURM drain the node), then exit 7. A RUNNING job is never
# cancelled: a stuck process there could drain its node. The others see the STOP file before their next
# file, batch or program (check_stop) and end by themselves with exit 9. Only the user removes the file.
# Exit 6: too little of the job's time is left for the next access, its kill, the wait and the stop;
# nothing is wrong, submit the same slice again.
# Never call these in $(...) or a pipe: the exit would end only that subshell.
END_MARGIN=600; HOLD_END=${HOLD_END:-120}        # STALL_LOG (one line per stall), KILL_WAIT, HANG_WAIT: configs/cluster.env
ROW=0; STALLED=0; ALIVE=; WAITED=0
_tree () { local c; echo $1; for c in $(pgrep -P $1); do _tree $c; done; }                # a pid and its descendants
_alive () { local f s; for f in /proc/$1/task/[0-9]*/stat; do                    # any thread that is not a zombie
    { read -r s < $f; } 2>/dev/null || continue; s=${s##*) }; [[ ${s%% *} == [ZX] ]] || return 0; done; return 1; }
# _wait_gone <seconds> [<poll>]: wait until no pid in ALIVE is alive; ALIVE = those that still are
_wait_gone () { local e=$((SECONDS + $1)) x a
  while :; do a=; for x in $ALIVE; do _alive $x && a="$a $x"; done; ALIVE=$a
    [ -n "$a" ] || return 0; [ $SECONDS -lt $e ] || return 1; sleep ${2:-0.2}; done; }
# run_to <seconds> <command...>: the command's status. If it takes longer: TIMED_OUT=1, the command and
# its children are killed, HUNG_FD = the files it had open, ALIVE = the pids alive after KILL_WAIT s.
run_to () { local t=$1 p e pids n=0; shift; TIMED_OUT=; HUNG_FD=; ALIVE=; "$@" & p=$!; e=$((SECONDS + t))
  while kill -0 $p 2>/dev/null; do
    if [ $SECONDS -ge $e ]; then
      TIMED_OUT=1; HUNG_FD=$(find /proc/$p/fd -type l -printf '%l ' 2>/dev/null); pids=$(_tree $p)
      disown $p 2>/dev/null; kill -9 $pids 2>/dev/null; ALIVE=$pids; _wait_gone $KILL_WAIT; return 124; fi
    n=$((n + 1)); if [ $n -le 20 ]; then sleep 0.02; else sleep 0.2; fi; done
  wait $p; }
# cancel_pending: scancel the other jobs of these scripts (their --comment is shape_grind) that have not
# started. --state=PENDING again in scancel, for a job that starts in between; it then finds the STOP file.
# Does nothing unless this job is one of them, so a test can never cancel a real job.
cancel_pending () { local q ids; q=$(mktemp)
  run_to 60 squeue --me -h -o "%i %T %k" > "$q" || { echo "SQUEUE FAILED: cancel the pending jobs of this grind by hand"; return; }
  awk -v me="${SLURM_JOB_ID:-none}" '$1 == me && $3 == "shape_grind" {f = 1} END {exit !f}' "$q" \
    || { echo "nothing cancelled: not listed as a job of this grind"; return; }
  ids=$(awk -v me="$SLURM_JOB_ID" '$2 == "PENDING" && $3 == "shape_grind" && $1 != me {print $1}' "$q" | tr '\n' ' ')
  [ -n "$ids" ] || { echo "no pending job of this grind to cancel"; return; }
  if run_to 60 scancel --state=PENDING $ids; then echo "cancelled the pending jobs of this grind: $ids"; else echo "SCANCEL FAILED, cancel by hand (only if PENDING): $ids"; fi; }
_left () { echo $((${SLURM_JOB_END_TIME:-9999999999} - $(date +%s))); }       # seconds left in this job
# _hold: keep the job until the process is gone or HOLD_END s are left
_hold () { echo "HOLDING this job: pid$ALIVE is still alive, and leaving now could drain $(hostname -s)"
  while ! _wait_gone 0; do
    [ $(_left) -gt $HOLD_END ] || { echo "job time nearly up, pid$ALIVE STILL ALIVE: leaving now, $(hostname -s) may be drained"; return; }; _wait_gone 10 2; done
  echo "the hung process is gone: leaving"; }
# stop7 <reason>: to stderr (= the job log), so that `must ... > file` cannot swallow the message
stop7 () { local a=$ALIVE
  { echo "$(date '+%F %T') job ${SLURM_JOB_ID:-none} $(hostname -s): $1" >> "$STOP_FILE" || echo "CANNOT WRITE $STOP_FILE: running jobs will not stop"
    echo "STOP on $(hostname -s): $1. Submit nothing; tell the user. STOP file: $STOP_FILE"
    cancel_pending; ALIVE=$a; [ -z "$a" ] || _hold; } >&2; exit 7; }
# time_left <seconds>: is there time for a limit of <seconds>, the kill, the wait and the stop?
time_left () { [ $(_left) -ge $(($1 + KILL_WAIT + HANG_WAIT + END_MARGIN)) ]; }
_need_time () { time_left $1 || { echo "OUT OF TIME: less than $1 s + kill and hang time left in this job; submit it again (a gate under a new name; finalize, cubes: see After an early end in the README) (${*:2})" >&2; exit 6; }; }
# new_file: the next access belongs to another file; a file without a stall ends the row of stalled ones.
# put, stage and sha are one file each (IN_FILE); any other must() is a file of its own.
new_file () { check_stop "before the next file"; [ $STALLED = 1 ] || ROW=0; STALLED=0; }
_log () { echo "$(date '+%s %F %T') $1 job ${SLURM_JOB_ID:-none} $(hostname -s) $2" | tee -a "$STALL_LOG" >&2; }
# _ended <command>: after a timeout: returns once the process is gone, stops everything if it is not after HANG_WAIT
_ended () { local t=$SECONDS; WAITED=0; [ -n "$ALIVE" ] || return 0
  _log slow "pid$ALIVE alive $KILL_WAIT s after kill -9, waiting up to $HANG_WAIT s: $1 (open files: ${HUNG_FD:-none})"
  _wait_gone $HANG_WAIT 2 || stop7 "HANG, pid$ALIVE still alive $HANG_WAIT s after kill -9: $1 (open files: ${HUNG_FD:-none})"
  WAITED=$((SECONDS - t + KILL_WAIT)); }
_stalled () { local w=again n                               # <try> <seconds> <command>
  [ $STALLED = 1 ] || { w=first; STALLED=1; ROW=$((ROW + 1)); }
  _log $w "try $1: no result in $2 s, killed, gone after ${WAITED} s: $3" || stop7 "cannot write $STALL_LOG, so stalls cannot be counted"
  [ $ROW -lt 3 ] || stop7 "3 stalled files in a row, the last: $3"
  n=$(awk -v a=$(($(date +%s) - 3600)) '$1 >= a && $4 == "first"' "$STALL_LOG" | wc -l)
  [ $n -lt 10 ] || stop7 "$n stalled files in one hour, the last: $3"
  [ $1 -lt 3 ] || stop7 "the same access stalled 3 times: $3"
  check_stop "before a retry"; }
# must <seconds> <command...>: the command's own status; the rule above on a timeout. The command must be
# safe to repeat.
must () { local k r; [ "${IN_FILE:-0}" = 1 ] || new_file
  for k in 1 2 3; do
    _need_time "$@"; run_to "$@"; r=$?; [ -n "$TIMED_OUT" ] || return $r
    _ended "${*:2}"; _stalled $k $1 "${*:2}"; sleep ${RETRY_SLEEP:-15}; done; }
# once <seconds> <command...>: the same for the tracer and the checks (hours, not repeatable): no retry
once () { local r; check_stop "before the next program"; _need_time "$@"; run_to "$@"; r=$?; [ -n "$TIMED_OUT" ] || return $r
  _ended "${*:2}"; stop7 "no result in $1 s, killed: ${*:2} (open files: ${HUNG_FD:-none})"; }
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
