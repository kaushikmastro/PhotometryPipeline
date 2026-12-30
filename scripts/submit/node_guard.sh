# Sourced first by every job script that reads /scratch. guard_node: run only on an allowed node.
# Dec 30 2026: reads of /scratch files on Lustre OSTs 18-23 hang on the odd-numbered Curta nodes.
# A hung read cannot be killed, so SLURM drains the node of any job that touches such a file
# (26 nodes that day), whatever time limit the script sets. Submit with `-w <node>`.
# GRIND_NODES="c0xx ..." replaces the list; only with the user's agreement.
guard_node () { local h n; h=$(hostname -s)
  for n in ${GRIND_NODES:-c020 c028}; do [ "$n" = "$h" ] && return 0; done
  echo "NODE REFUSED: $h is not in '${GRIND_NODES:-c020 c028}' (node_guard.sh); nothing was read"; exit 8; }
