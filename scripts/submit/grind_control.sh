#!/bin/bash
#SBATCH --job-name=grind_control --nodes=1 --ntasks=1
#SBATCH --comment=grind_control --no-requeue
# One command for a whole grind (scripts/prefect/grind_plan.py; settings: configs/cluster.env):
#   scripts/submit/grind_control.sh start --phase survey|hamo|lamo --shape 256|512|1024 [--nodes N] [--mem 16G] [--cores 8] [--dry-run]
#   scripts/submit/grind_control.sh status [--run <id>]        plain shell, also on the login node and with a STOP file
#   scripts/submit/grind_control.sh resume [--run <id>] [--retry-failed]
#   scripts/submit/grind_control.sh watch  [--run <id>]        only inside a job of yours (e.g. a Jupyter terminal)
#   --no-prefect: the same without Prefect.
# No Python on the login node: there it submits itself as a short job with one core, waits for it and
# prints its log. Inside a job it runs directly. The jobs of the grind need neither this nor Prefect.
set -u
[ "${GRIND_CONTROL:-}" = 1 ] && [ -n "${SLURM_JOB_ID:-}" ] && W=$GRIND_CHECKOUT || W=$(cd "$(dirname "$0")/../.." && pwd)
. $W/scripts/submit/node_guard.sh
ACT=${1:-}; case $ACT in start|status|resume|watch) ;; *) sed -n '4,11p' $W/scripts/submit/grind_control.sh; exit 1;; esac
if [ $ACT = status ]; then
  R=; [ "${2:-}" = --run ] && R=${3:-}
  [ -n "$R" ] && f=$OUTPUT_ROOT/grind_runs/$R/state.json || f=$(ls -t $OUTPUT_ROOT/grind_runs/*/state.json 2>/dev/null | head -1)
  [ -s "$f" ] || { echo "no run ${R:-in $OUTPUT_ROOT/grind_runs}"; exit 1; }
  ids=$(sed -n 's/^ *"job": "\([0-9]*\)".*/\1/p' $f | paste -sd,)
  echo "$f"; [ -n "$ids" ] && sacct -X -j "$ids" -o JobID%10,JobName%45,State%14,ExitCode,Elapsed,NodeList || echo "no job submitted"
  [ -e "$STOP_FILE" ] && { echo "STOP FILE $STOP_FILE:"; cat "$STOP_FILE"; }
  [ -e "$STALL_LOG" ] && echo "stall log: $(wc -l < "$STALL_LOG") line(s), $STALL_LOG"
  exit 0
fi
if [ -z "${SLURM_JOB_ID:-}" ]; then
  [ $ACT = watch ] && { echo "watch runs for days: use it inside a job of yours, or call status"; exit 1; }
  # a node my jobs already use, so that this adds none
  pin=; for n in $(squeue --me -h -t R -o %N | node_names); do [[ " $ALLOWED " == *" $n "* ]] && ! odd_node $n && { pin="-w $n"; break; }; done
  export GRIND_CONTROL=1 GRIND_CHECKOUT=$W
  echo "running as a short job${pin:+ on ${pin#-w }}; its log: $LOG_ROOT/grind_control_<job>.out"
  out=$($W/scripts/submit/submit_allowed.sh --parsable --wait $pin -J grind_control $W/scripts/submit/grind_control.sh "$@"); RC=$?
  id=$(tail -1 <<< "$out"); [[ $id =~ ^[0-9]+$ ]] || { echo "$out"; exit $RC; }
  cat $LOG_ROOT/grind_control_$id.out; exit $RC
fi
[ "${GRIND_CONTROL:-}" = 1 ] && guard_node
source "$CONDA_SH"; conda activate "$CONDA_ENV"; cd $W
# its temporary server took more than the default 20 s to start on a busy node (Jan 1 2027)
export PREFECT_SERVER_EPHEMERAL_STARTUP_TIMEOUT_SECONDS=${PREFECT_SERVER_EPHEMERAL_STARTUP_TIMEOUT_SECONDS:-240}
P=scripts/prefect/prefect_grind_phase_flow.py; a=()
for x in "$@"; do case $x in --no-prefect|--dry-run) P=scripts/prefect/grind_plan.py;; esac; [ $x = --no-prefect ] || a+=("$x"); done
exec python -u $P "${a[@]}"
