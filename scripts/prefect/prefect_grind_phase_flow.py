import re
import subprocess
import sys
import time
from pathlib import Path

from prefect import flow, get_run_logger, task

TERMINAL_STATES = {
    "COMPLETED", "FAILED", "CANCELLED", "TIMEOUT",
    "OUT_OF_MEMORY", "NODE_FAIL", "BOOT_FAIL", "DEADLINE", "PREEMPTED",
}


@task
def submit_and_monitor_slurm_job(script: str, slice_file: str, dependency: str = "", timeout: int = 20 * 3600, poll_interval: int = 60) -> dict:
    logger = get_run_logger()

    sbatch_cmd = ["sbatch"]
    if dependency:
        sbatch_cmd.append(f"--dependency={dependency}")
    sbatch_cmd += [script, slice_file]

    result = subprocess.run(sbatch_cmd, capture_output=True, text=True, check=True)
    match = re.search(r"Submitted batch job (\d+)", result.stdout)
    job_id = match.group(1)
    logger.info("submitted job %s for slice=%s (script=%s)", job_id, slice_file, script)

    waited = 0
    state, exit_code = "", ""
    while True:
        out = subprocess.run(
            ["sacct", "-j", job_id, "-X", "-n", "-P", "--format=State,ExitCode"],
            capture_output=True, text=True, check=True,
        ).stdout.strip()
        state, exit_code = out.split("|")
        state = state.strip()
        if state in TERMINAL_STATES:
            break
        if waited >= timeout:
            raise TimeoutError(f"job {job_id} ({slice_file}) still {state} after {timeout}s")
        time.sleep(poll_interval)
        waited += poll_interval

    record = {"job_id": job_id, "slice_file": slice_file, "state": state, "exit_code": exit_code, "waited_s": waited}
    logger.info("job %s (%s) finished: %s", job_id, slice_file, record)

    if state != "COMPLETED" or not exit_code.startswith("0:"):
        raise RuntimeError(f"job {job_id} ({slice_file}) ended {state}, exit={exit_code}")
    return record


@flow(name="grind-phase")
def grind_phase(phase: str, slice_files: list[str], script: str, dependency: str = "") -> dict:
    logger = get_run_logger()

    futures = [submit_and_monitor_slurm_job.submit(script, sf, dependency) for sf in slice_files]

    results, failures = [], []
    for f in futures:
        try:
            results.append(f.result())
        except Exception as e:
            failures.append(str(e))

    logger.info("phase=%s: %d/%d succeeded", phase, len(results), len(slice_files))

    if failures:
        raise RuntimeError(f"{phase}: {len(failures)} slice job(s) failed: {failures}")
    return {"phase": phase, "n_slices": len(slice_files), "results": results}


# --- the whole grind: gate -> slices -> checks -> cubes -> results table --------------------------
# The plan, the submission and the resume rules are in grind_plan.py (no Prefect there). SLURM dependencies
# hold the order: this flow starts, watches or resumes a run and may die at any time.
sys.path.insert(0, str(Path(__file__).resolve().parent))
import grind_plan  # noqa: E402


@task(name="start-run")
def start_run(options: dict) -> dict:
    return grind_plan.start(grind_plan.load_config(), **options, log=get_run_logger().info)


@task(name="resume-run")
def resume_run(run_id: str | None, retry_failed: bool, drained_ok: bool) -> dict:
    return grind_plan.resume(grind_plan.load_config(), run_id, retry_failed=retry_failed, drained_ok=drained_ok, log=get_run_logger().info)


@task(name="run-status")
def run_status(run_id: str | None) -> dict:
    return grind_plan.status(grind_plan.load_config(), run_id, log=get_run_logger().info)


@task(name="watch-run")
def watch_run(run_id: str | None, poll: int) -> dict:
    return grind_plan.watch(grind_plan.load_config(), run_id, poll=poll, log=get_run_logger().info)


@flow(name="orchestrated-grind")
def orchestrated_grind(action: str = "start", phase: str | None = None, shape: str | None = None, nodes: int | None = None,
                       mem: str | None = None, cores: int | None = None, dry_run: bool = False, run: str | None = None,
                       retry_failed: bool = False, drained_ok: bool = False, poll: int = 300, watch: bool = False) -> str | None:
    """action: start, status, watch or resume. watch=True: keep watching after start or resume (only in a long
    job of your own, never in the short grind_control job). Returns the run id."""
    if action == "start":
        if not phase or not shape:
            raise grind_plan.PlanError("start needs phase and shape")
        run = start_run(dict(phase=phase, shape=shape, nodes=nodes, mem=mem, cores=cores, dry_run=dry_run, drained_ok=drained_ok))["run_id"]
        watch = watch and not dry_run
    elif action == "resume":
        run = resume_run(run, retry_failed, drained_ok)["run_id"]
    elif action == "status":
        run_status(run)
    elif action != "watch":
        raise grind_plan.PlanError(f"unknown action {action!r}")
    if watch or action == "watch":
        watch_run(run, poll)
    return run


if __name__ == "__main__":
    try:
        orchestrated_grind(**vars(grind_plan.parser().parse_args()))
    except grind_plan.PlanError as e:
        sys.exit(f"REFUSED: {e}")
    except RuntimeError as e:                                     # Prefect itself, e.g. its server did not start
        sys.exit(f"PREFECT FAILED: {e}\nJobs already submitted go on: look with `grind_control.sh status`, then `resume`, or `start` if there "
                 "is no new run. The same without Prefect: --no-prefect")
