# Sourced first by every job script that reads /scratch. guard_node: run only on an allowed node.
# Dec 30 2026: reads of /scratch files on Lustre OSTs 18-23 hang on the odd-numbered Curta nodes.
# A hung read cannot be killed, so SLURM drains the node of any job that touches such a file
# (26 nodes that day), whatever time limit the script sets.
# Allowed nodes, node limit, STOP file and every path: configs/cluster.env (the only file with cluster settings).
# At most MAX_NODES nodes in use at once, counting all my running jobs. Submit with submit_allowed.sh, which
# checks both. GRIND_NODES="c0xx ..." replaces the list; only with the user's agreement.
GRIND_CHECKOUT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
. "${GRIND_CONFIG:-$GRIND_CHECKOUT_DIR/configs/cluster.env}" || { echo "cannot read the cluster config"; exit 1; }
ALLOWED=${GRIND_NODES:-$ALLOWED_NODES}
# The STOP file: written by a job that met a real hang or too many stalls (stop7 in shape_common.sh). While it
# exists nothing is submitted (submit_allowed.sh), no job starts (guard_node) and running jobs end at their
# next file or batch, exit 9. Only the user removes it.
check_stop () { [ -e "$STOP_FILE" ] || return 0
  { echo "STOP FILE $STOP_FILE exists, ending cleanly $1; only the user removes it. It says:"; cat "$STOP_FILE"; } >&2; exit 9; }
odd_node () { [ "${EVEN_NODES_ONLY:-1}" = 1 ] && [[ $1 =~ [13579]$ ]]; }
refuse8 () { echo "NODE REFUSED: $1 (node_guard.sh); nothing was read"; exit 8; }
# node_names: node lists on stdin -> one node per line
node_names () { local x; while read -r x; do case "$x" in "") ;; *"["*|*,*) scontrol show hostnames "$x";; *) echo "$x";; esac; done | sort -u; }
guard_node () { local h n; check_stop "at the start (nothing was read)"; h=$(hostname -s)
  odd_node $h && refuse8 "$h has an odd number"
  [[ " $ALLOWED " == *" $h "* ]] || refuse8 "$h is not in '$ALLOWED'"
  # over the limit: wait, nothing has been read yet (e.g. the controller job of a run is just ending)
  local e=$((SECONDS + ${GUARD_WAIT:-0}))
  while :; do
    n=$(squeue --me -h -t R,CG -o %N) || refuse8 "squeue failed, cannot count my nodes"
    n=$(node_names <<< "$n" | tr "\n" " ")
    [ $(echo $n | wc -w) -gt $MAX_NODES ] || break
    [ $SECONDS -lt $e ] || refuse8 "my jobs already use more than $MAX_NODES nodes: $n"
    echo "more than $MAX_NODES nodes in use ($n), waiting"; sleep 30; check_stop "while waiting for a node"; done
  echo "node $h allowed; my jobs run on: $n"; }
