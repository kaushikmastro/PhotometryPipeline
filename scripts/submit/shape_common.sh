# Sourced by submit_engine_gate.sh and grind_v3/*.sh after they set SHAPE and W (checkout).
# Sets MK (the shape's metakernel) and PYTHONPATH=$W/src, and defines run_to, sha, put, stage.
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
# run_to <seconds> <command...>: give up after <seconds> even if the command cannot be killed
# (a cp stuck on a dead Lustre mount ignores SIGKILL, and `timeout` then waits for it forever)
run_to () { local t=$1 p e; shift; "$@" & p=$!; e=$((SECONDS + t))
  while kill -0 $p 2>/dev/null; do
    [ $SECONDS -ge $e ] && { kill -9 $p 2>/dev/null; disown $p 2>/dev/null; return 124; }; sleep 0.2; done
  wait $p; }
_sha () { sha256sum "$1" > "$2"; }
# sha <file>: its sha256 (empty and non-zero on failure or after 300 s)
sha () { local o; o=$(mktemp); run_to 300 _sha "$1" "$o" && cut -c1-64 "$o"; local r=$?; rm -f "$o"; return $r; }
# put <src> <dst>: copy under a temporary name, compare sha256, rename. An existing <dst> is
# never overwritten: 0 if it has the same content, 1 if it differs.
put () { local s=$1 d=$2 k a b t="$2.tmp.${SLURM_JOB_ID:-$$}"
  a=$(sha "$s"); [ -n "$a" ] || { echo "CANNOT READ $s"; return 1; }
  if [ -e "$d" ]; then b=$(sha "$d"); [ "$a" = "$b" ] && return 0
    echo "EXISTS WITH OTHER CONTENT, not overwritten: $d"; return 1; fi
  mkdir -p "$(dirname "$d")"
  for k in 1 2 3 4; do
    run_to 300 cp "$s" "$t" && b=$(sha "$t") && [ "$a" = "$b" ] && mv -n "$t" "$d" && [ ! -e "$t" ] && return 0
    echo "copy retry $k $s"; run_to 30 rm -f "$t"; sleep ${RETRY_SLEEP:-15}
  done; echo "COPY FAILED $s"; return 1; }
# stage <src> <dst dir>: scratch -> node-local
stage () { local k d; d=$2/$(basename "$1")
  for k in 1 2 3 4; do run_to 240 cp "$1" "$d" && [ -s "$d" ] && [ $(stat -c %s "$1") = $(stat -c %s "$d") ] && return 0
    echo "stage retry $k $1"; sleep ${RETRY_SLEEP:-15}; done
  echo "STAGE FAILED $1"; return 1; }
# preflight <file...>: read the metakernel's kernels and <files> in full, each within 300 s. SPICE reads them from scratch, so where the Lustre mount hangs the workers would wait
# forever. Exit 7 = a hung or unreadable file: STOP, do not resubmit. The hung read stays behind and
# SLURM will probably drain the node (node_guard.sh).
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
    [ -n "$(sha "$f")" ] || { echo "PREFLIGHT FAILED on $(hostname): cannot read $f"; exit 7; }; done
  echo "preflight ok: $(echo "$k" | wc -l) kernels and $# files readable"; }
