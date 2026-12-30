# Sourced first by every job script that reads /scratch. guard_node: run only on an allowed node.
# Dec 30 2026: reads of /scratch files on Lustre OSTs 18-23 hang on the odd-numbered Curta nodes.
# A hung read cannot be killed, so SLURM drains the node of any job that touches such a file
# (26 nodes that day), whatever time limit the script sets.
# Allowed (user, Dec 30): the 11 even nodes that read a file of every storage target in the probe of that
# day; at most 2 nodes in use at once, counting all my running jobs. Never an odd node.
# Submit with submit_allowed.sh, which checks both. GRIND_NODES="c0xx ..." replaces the list; only with
# the user's agreement.
ALLOWED=${GRIND_NODES:-c008 c012 c014 c020 c026 c028 c034 c036 c044 c048 c062}
MAX_NODES=2
# The STOP file: written by a job that met a real hang or too many stalls (stop7 in shape_common.sh). While it
# exists nothing is submitted (submit_allowed.sh), no job starts (guard_node) and running jobs end at their
# next file or batch, exit 9. Only the user removes it.
STOP_FILE=${STOP_FILE:-/home/kaushim07/photometry_mcmc_env/logs/STOP_shape_grind}
check_stop () { [ -e "$STOP_FILE" ] || return 0
  { echo "STOP FILE $STOP_FILE exists, ending cleanly $1; only the user removes it. It says:"; cat "$STOP_FILE"; } >&2; exit 9; }
odd_node () { [[ $1 =~ ^c[0-9]*[13579]$ ]]; }
refuse8 () { echo "NODE REFUSED: $1 (node_guard.sh); nothing was read"; exit 8; }
# node_names: node lists on stdin -> one node per line
node_names () { local x; while read -r x; do case "$x" in "") ;; *"["*|*,*) scontrol show hostnames "$x";; *) echo "$x";; esac; done | sort -u; }
guard_node () { local h n; check_stop "at the start (nothing was read)"; h=$(hostname -s)
  odd_node $h && refuse8 "$h has an odd number"
  [[ " $ALLOWED " == *" $h "* ]] || refuse8 "$h is not in '$ALLOWED'"
  n=$(squeue --me -h -t R,CG -o %N) || refuse8 "squeue failed, cannot count my nodes"
  n=$(node_names <<< "$n" | tr '\n' ' ')
  [ $(echo $n | wc -w) -le $MAX_NODES ] || refuse8 "my jobs already use more than $MAX_NODES nodes: $n"
  echo "node $h allowed; my jobs run on: $n"; }
