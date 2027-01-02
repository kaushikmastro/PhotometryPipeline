#!/bin/bash
# usage: submit_allowed.sh [sbatch options] <job script> [arguments]
# Refuses (exit 9) while the STOP file exists. The only way to submit the gate / grind / check scripts: shows my jobs (squeue), refuses if they
# already use 2 nodes or could (node_guard.sh), then runs sbatch with every node that is not
# allowed excluded, so SLURM takes the allowed node that is free first.
# A job with a dependency (-d) is not counted: it starts after the job it waits for. With -w <node>
# a job may join a node my jobs already run on. guard_node checks again when the job starts.
. "$(dirname "$0")/node_guard.sh"
check_stop "(nothing submitted)"
q=$(squeue --me -h -o "%i|%j|%T|%N|%E") || { echo "REFUSED: squeue failed"; exit 1; }
echo "my jobs now:"; echo "${q:-(none)}"
used=$(echo "$q" | awk -F'|' '$3 != "PENDING" {print $4}' | node_names)
nu=$(echo "$used" | sed '/^$/d' | wc -l); np=$(echo "$q" | awk -F'|' '$3 == "PENDING" && ($5 == "" || $5 == "(null)")' | wc -l)
dep=0; w=; prev=
for a in "$@"; do case "$prev" in -w|--nodelist) w=$a;; esac
  case "$a" in *.sh) break;; -x*|--exclude|--exclude=*) echo "REFUSED: --exclude is set here"; exit 1;; -d|--dependency|--dependency=*) dep=1;; --nodelist=*) w=${a#*=};; esac; prev=$a; done
[ -z "$w" ] || [[ " $ALLOWED " == *" $w "* ]] && ! odd_node "$w" || { echo "REFUSED: $w is not an allowed node ($ALLOWED)"; exit 1; }
# -w on a node in use adds no node, so the others may fill the limit
if [ $dep = 0 ] && [ $((nu + np)) -ge $MAX_NODES ] && ! { [ -n "$w" ] && grep -qx "$w" <<< "$used" && [ $((nu + np)) -le $MAX_NODES ]; }; then
  echo "REFUSED: my jobs use $nu node(s) and $np more job(s) wait; at most $MAX_NODES nodes at once"; exit 1; fi
ex=$(sinfo -N -h -o %N | sort -u | grep -vxF "$(tr ' ' '\n' <<< "$ALLOWED")" | paste -sd,)
[ -n "$ex" ] || { echo "REFUSED: sinfo gave no node list"; exit 1; }
# partition, memory, cores, time limit and log come from the config; the same options in "$@" win (sbatch takes the last)
step=; for a in "$@"; do case "${a##*/}" in submit_engine_gate.sh) step=GATE;; grind_v3.sh) step=SLICE;; finalize_v3.sh) step=FINALIZE;;
  submit_crater_check.sh) step=CRATER;; common_list.sh) step=COMMON;; cubes_v3.sh) step=CUBES;; results_v3.sh) step=RESULTS;; grind_control.sh) step=CONTROL;; *) continue;; esac; break; done
res=(-p "$PARTITION" --qos="$QOS" --output="$LOG_ROOT/%x_%j.out")
[ -z "$step" ] || { m=MEM_$step; c=CPUS_$step; t=TIME_$step; res+=(--mem="${!m}" -c "${!c}" -t "${!t}"); }
export GRIND_CHECKOUT=$GRIND_CHECKOUT_DIR        # always this checkout, not one inherited from another job; the job script runs from a spool copy and finds it by this
exec sbatch --exclude="$ex" "${res[@]}" "$@"
