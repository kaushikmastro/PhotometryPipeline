# Sourced by submit_engine_gate.sh and grind_v3/*.sh after they set SHAPE and W (checkout).
# Sets MK (the shape's metakernel) and PYTHONPATH=$W/src, and defines must, sha, put, stage, preflight.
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
# --- /scratch access. A hung Lustre access cannot be killed, and nothing says it will end.
# Rule (user, Dec 30 2026): no progress = stop, never retry. So every access goes through must() (or
# sha, put, stage, preflight, built on it): on a timeout the WHOLE job ends with exit 7, names the
# file and cancels the other jobs of this grind. Only ordinary errors (cp failed, checksum or size
# differs) are retried. Never call these in $(...) or a pipe: exit 7 would end only that subshell.
# After exit 7: resubmit nothing and tell the user; SLURM will probably drain the node.
# run_to <seconds> <command...>: 124 after <seconds>, even if the command cannot be killed
# (`timeout` would wait for it forever). HUNG_FD: the files it had open.
run_to () { local t=$1 p e n=0; shift; HUNG_FD=; "$@" & p=$!; e=$((SECONDS + t))
  while kill -0 $p 2>/dev/null; do
    [ $SECONDS -ge $e ] && { HUNG_FD=$(find /proc/$p/fd -type l -printf '%l ' 2>/dev/null)
      kill -9 $p 2>/dev/null; disown $p 2>/dev/null; return 124; }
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
stop7 () { { echo "STOP on $(hostname -s): $1. No retry; resubmit nothing."; cancel_grind; } >&2; exit 7; }
# must <seconds> <command...>: the command's own status, or stop7 on a timeout
must () { local r; run_to "$@"; r=$?; [ $r = 124 ] || return $r
  stop7 "no progress in $1 s: ${*:2} (open files: ${HUNG_FD:-none})"; }
_sha () { exec sha256sum "$1" > "$2"; }
# sha <file>: sets SHA to its sha256 (empty and non-zero if it cannot be read)
sha () { local o r; o=$(mktemp); SHA=; must 300 _sha "$1" "$o"; r=$?; [ $r = 0 ] && SHA=$(cut -c1-64 "$o"); rm -f "$o"; return $r; }
# put <src> <dst>: copy under a temporary name, compare sha256, rename. An existing <dst> is
# never overwritten: 0 if it has the same content, 1 if it differs.
put () { local s=$1 d=$2 k a t="$2.tmp.${SLURM_JOB_ID:-$$}"
  sha "$s"; a=$SHA; [ -n "$a" ] || { echo "CANNOT READ $s"; return 1; }
  if must 60 test -e "$d"; then sha "$d"; [ "$a" = "$SHA" ] && return 0
    echo "EXISTS WITH OTHER CONTENT, not overwritten: $d"; return 1; fi
  must 60 mkdir -p "$(dirname "$d")"
  for k in 1 2 3 4; do
    must 300 cp "$s" "$t" && sha "$t" && [ "$a" = "$SHA" ] && must 60 mv -n "$t" "$d" && ! must 60 test -e "$t" && return 0
    echo "copy retry $k $s"; must 60 rm -f "$t"; sleep ${RETRY_SLEEP:-15}
  done; echo "COPY FAILED $s"; return 1; }
_same_size () { local a; a=$(stat -c %s "$1") && [ -s "$2" ] && [ "$a" = "$(stat -c %s "$2")" ]; }
# stage <src> <dst dir>: scratch -> node-local
stage () { local k d; d=$2/$(basename "$1")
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
