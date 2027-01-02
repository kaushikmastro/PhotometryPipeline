"""Plan, submit, watch and resume one geometry grind: gate -> slices -> checks -> cubes -> results table.

    python scripts/prefect/grind_plan.py start --phase hamo --shape 1024 --dry-run
    python scripts/prefect/grind_plan.py start --phase survey --shape 1024 [--nodes 2] [--mem 16G] [--cores 8]
    python scripts/prefect/grind_plan.py status|watch|resume [--run <id>]

Normally called through scripts/submit/grind_control.sh (never on a login node) and, with Prefect,
through prefect_grind_phase_flow.py. Needs only the standard library.

SLURM dependencies (afterok) hold the order, so nothing has to stay alive once the jobs are submitted.
The slices form as many chains as nodes may be used (slice k waits for slice k - n), so never more jobs
can start than the node limit allows. Every cluster setting comes from configs/cluster.env; every job goes
through scripts/submit/submit_allowed.sh (STOP file, allowed nodes, node limit).
A run is described by <OUTPUT_ROOT>/grind_runs/<run id>/state.json, written before and after every sbatch.
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import datetime as dt
import fcntl
import json
import math
import os
import re
import subprocess
import sys
import time
from pathlib import Path

CHECKOUT = Path(__file__).resolve().parents[2]
PHASES = ("survey", "hamo", "lamo")
SHAPES = ("icq0256", "icq0512", "icq1024")
SUBMIT = "scripts/submit"
V3 = "scripts/submit/grind_v3"
GATE_IMAGES = {"survey": "gate_images20.txt", "hamo": "gate_images_hamo.txt", "lamo": "gate_images_lamo.txt"}
CRATER_LIST = "crater_images_40_seed20261227.txt"
LIVE = {"PENDING", "RUNNING", "CONFIGURING", "COMPLETING", "SUSPENDED", "REQUEUED", "RESIZING"}
# ended without a result, nothing wrong with the products: resubmitted once without asking
RETRY_EXITS = {6: "out of time", 8: "node refused", 9: "STOP file existed"}
RETRY_STATES = {"CANCELLED", "TIMEOUT", "NODE_FAIL", "BOOT_FAIL", "PREEMPTED"}
EXITS = {1: "error", 2: "gate refused", 3: "check failed", 4: "copy failed", 5: "image without output",
         7: "hung or stalled access, STOP", **RETRY_EXITS}


class PlanError(RuntimeError):
    """The run may not start or go on; nothing was submitted after the message."""


def run_cmd(cmd: list[str], **kw) -> str:
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=180, **kw)
    except subprocess.TimeoutExpired as e:
        raise PlanError(f"{' '.join(map(str, cmd[:4]))} ... gave no answer in 180 s. If it was a submission, resume finds the job by its name") from e
    if r.returncode:
        raise PlanError(f"{' '.join(map(str, cmd[:4]))} ... failed (exit {r.returncode}): {(r.stdout + r.stderr).strip()}")
    return r.stdout


# --- config ---------------------------------------------------------------------------------------
def load_config(path: str | Path | None = None) -> dict[str, str]:
    """The settings of cluster.env as bash sees them (it may use $VAR and ${X:-v})."""
    path = Path(path or os.environ.get("GRIND_CONFIG") or CHECKOUT / "configs" / "cluster.env")
    if not path.is_file():
        raise PlanError(f"no cluster config {path}")
    out = run_cmd(["bash", "-c", 'set -a; . "$1" && env -0', "-", str(path.resolve())])
    env = dict(x.split("=", 1) for x in out.split("\0") if "=" in x)
    keys = re.findall(r"(?:^|\s)([A-Z][A-Za-z0-9_]*)=", "\n".join(
        ln.split(" #")[0] for ln in path.read_text().splitlines() if not ln.lstrip().startswith("#")))
    return {k: env[k] for k in dict.fromkeys(keys)} | {"CONFIG": str(path.resolve())}


def shape_name(shape: str) -> str:
    s = str(shape).lower().removeprefix("icq").zfill(4)
    if f"icq{s}" not in SHAPES:
        raise PlanError(f"unknown shape {shape!r}: one of 256, 512, 1024")
    return f"icq{s}"


def read_ids(path: Path) -> list[str]:
    return [x.split(",")[0].strip() for x in path.read_text().splitlines() if x.strip() and not x.startswith("#")]


def product_dir(cfg: dict, phase: str, shape: str) -> Path:
    """Same rule as V in scripts/submit/shape_common.sh."""
    return Path(cfg["GEOMETRY_ROOT"]) / (f"grv221108_{shape}_v3" + ("" if phase == "survey" else f"_{phase}"))


def finalize_dir(cfg: dict, phase: str, shape: str) -> Path:
    """Same rule as O in finalize_v3.sh."""
    return Path(cfg["OUTPUT_ROOT"]) / "grind_v3" / (f"finalize_{shape}" + ("" if phase == "survey" else f"_{phase}"))


def finalize_dirs(cfg: dict, phase: str, shape: str) -> list[Path]:
    """Folders that say the product is finished. The first icq0256 Survey run called its folder just "finalize"."""
    d = finalize_dir(cfg, phase, shape)
    return [d, d.with_name("finalize")] if (phase, shape) == ("survey", "icq0256") else [d]


def split_slices(ids: list[str], per_slice: int) -> list[list[str]]:
    """Every n-th image, so each slice covers the whole phase (the rule of the Survey slices)."""
    n = math.ceil(len(ids) / per_slice)
    return [[x for i, x in enumerate(ids) if (i + 1) % n == k] for k in range(n)]


# --- gate -----------------------------------------------------------------------------------------
def gate_json(phase: str) -> str:
    return "survey_gate.json" if phase == "survey" else f"crater_{phase}.json"


def find_gate(cfg: dict, phase: str, shape: str, commit: str, checkout: Path) -> Path | None:
    """A finished gate that still licenses this grind: same phase, shape, commit and checkout (the kernel
    paths are in the fingerprint). gate_ok.json is written by submit_engine_gate.sh only on exit 0.
    run_geometry.py checks the gate again, with the kernel fingerprint, before it traces anything."""
    want = {"phase": phase, "shape": shape, "commit": commit, "checkout": str(checkout)}
    for ok in sorted(Path(cfg["OUTPUT_ROOT"]).glob("engine_gate/*/gate_ok.json"), reverse=True):
        try:
            mark, gate = json.loads(ok.read_text()), json.loads((ok.parent / gate_json(phase)).read_text())
        except (OSError, ValueError):
            continue
        prov = gate.get("provenance", {})
        want_ids = set(read_ids(checkout / V3 / GATE_IMAGES[phase]))
        ids = {x.get("image_id") for x in gate.get("images", [])}
        if ({k: mark.get(k) for k in want} == want and gate.get("verdict") == "PASS" and gate.get("licenses_grind") is True
                and prov.get("phase") == phase and prov.get("code_commit") == commit and ids and ids <= want_ids
                and (phase == "survey" or ids == want_ids)):
            return ok.parent / gate_json(phase)
    return None


# --- plan -----------------------------------------------------------------------------------------
def build_plan(cfg: dict, *, phase: str, shape: str, nodes: int, run_id: str, commit: str, mem: str | None = None,
               cores: int | None = None, checkout: Path = CHECKOUT, gate: Path | None = None) -> dict:
    """The whole run as a list of steps {key, script, args, after, opts}. Nothing is written or submitted."""
    if phase not in PHASES:
        raise PlanError(f"unknown phase {phase!r}: one of {', '.join(PHASES)}")
    if nodes < 1:
        raise PlanError("--nodes must be at least 1")
    shape, h = shape_name(shape), checkout / V3
    ids = read_ids(h / f"all_{phase}_ids.txt")
    slices = split_slices(ids, int(cfg["IMAGES_PER_SLICE"]))
    run = Path(cfg["OUTPUT_ROOT"]) / "grind_runs" / run_id
    v, out = product_dir(cfg, phase, shape), Path(cfg["OUTPUT_ROOT"])
    steps, sel = [], ["--shape", shape, "--phase", phase]

    def add(key, script, args, after, **opts):
        steps.append({"key": key, "script": script, "args": [str(a) for a in args], "after": list(after),
                      "opts": {k: str(x) for k, x in opts.items() if x}})

    heads = []
    if gate is None:
        name = f"{phase}_{shape}_{commit}_{run_id.rsplit('_', 1)[-1]}"
        gate = out / "engine_gate" / name / gate_json(phase)
        add("gate", f"{SUBMIT}/submit_engine_gate.sh", ["--shape", shape, name, phase, h / GATE_IMAGES[phase]], [])
        heads = ["gate"]
    keys = [f"s{k:02d}" for k in range(len(slices))]
    for k, key in enumerate(keys):
        add(key, f"{V3}/grind_v3.sh", [*sel, "--run", run_id, run / "slices" / f"slice_{k}.txt", gate, commit],
            [keys[k - nodes]] if k >= nodes else heads, mem=mem, cpus=cores)
    add("finalize", f"{V3}/finalize_v3.sh", [*sel, commit], keys[-nodes:])
    fin = finalize_dir(cfg, phase, shape)
    add("crater", f"{SUBMIT}/submit_crater_check.sh",
        [v / phase, Path(cfg["DATA_ROOT"]) / "calibrated_raw_images" / phase, run / "crater40.json", f"@{fin / CRATER_LIST}"],
        ["finalize"])
    last, imgs = "crater", []
    if phase == "survey" and shape != "icq0256":       # the cubes of the other shapes use the images PASS in all three
        add("common", f"{V3}/common_list.sh", [run / "common_pass.csv"], ["crater"])
        last, imgs = "common", [run / "common_pass.csv"]
    add("cubes", f"{V3}/cubes_v3.sh", [*sel, *imgs], [last])
    add("results", f"{V3}/results_v3.sh", [*sel, run / f"results_{phase}_{shape}.csv"], ["cubes"])
    return {"run_id": run_id, "phase": phase, "shape": shape, "nodes": nodes, "commit": commit, "mem": mem, "cores": cores,
            "checkout": str(checkout), "config": cfg["CONFIG"], "gate": str(gate), "gate_reused": not heads, "product": str(v),
            "run_dir": str(run), "images": len(ids), "slices": slices, "steps": steps}


def sbatch_args(plan: dict, step: dict, dep_ids: list[str], *, name: str, control_job: str | None = None) -> list[str]:
    """The submit_allowed.sh call of one step. dep_ids: job ids of step["after"] that are not finished yet."""
    dep = [f"afterok:{':'.join(dep_ids)}"] if dep_ids else []
    if control_job and not dep_ids:        # the submitting job uses a node too: start after it
        dep.append(f"afterany:{control_job}")
    cmd = [str(Path(plan["checkout"]) / SUBMIT / "submit_allowed.sh"), "--parsable", "-J", name]
    if dep:
        cmd += ["-d", ",".join(dep), "--kill-on-invalid-dep=yes"]
    for opt, flag in (("mem", "--mem"), ("cpus", "-c")):
        if step["opts"].get(opt):
            cmd += [flag, step["opts"][opt]]
    return [*cmd, str(Path(plan["checkout"]) / step["script"]), *step["args"]]


# --- estimates (dry run only) ---------------------------------------------------------------------
def gib(mem: str) -> float:
    n, unit = re.fullmatch(r"(\d+)([KMGT]?)", mem.strip().upper()).groups()
    return int(n) * {"K": 1 / 1024**2, "": 1 / 1024, "M": 1 / 1024, "G": 1, "T": 1024}[unit]


def hours(text: str) -> float:
    d, _, t = text.rpartition("-")
    h, m, s = (int(x) for x in t.split(":"))
    return 24 * int(d or 0) + h + m / 60 + s / 3600


def no_pointing(cfg: dict, phase: str) -> set[str]:
    with open(cfg["FC2_UNCOVERED_CSV"]) as f:
        return {r["image_id"] for r in csv.DictReader(x for x in f if not x.startswith("#")) if r["phase"] == phase}


def estimate(cfg: dict, plan: dict, node_counts=(2, 4, 8)) -> dict:
    phase, shape = plan["phase"], plan["shape"]
    mpix = float(cfg[f"EST_MPIX_{phase}"])
    cores = plan["cores"] or int(cfg["CPUS_SLICE"])
    per_image = float(cfg[f"EST_WORKER_S_PER_MPIX_{shape}"]) * mpix / cores / 3600       # hours of one job
    bad = no_pointing(cfg, phase)
    t = [per_image * len([x for x in s if x not in bad]) for s in plan["slices"]]
    traced = plan["images"] - len(bad & {x for s in plan["slices"] for x in s})
    chain = {n: max(sum(t[k::n]) for k in range(min(n, len(t)))) for n in node_counts}
    return {"traced": traced, "no_pointing": plan["images"] - traced, "slice_h": max(t), "hours": chain,
            "disk_gb": traced * mpix * float(cfg["EST_MB_PER_MPIX"]) / 1000, "gpix": traced * mpix / 1000,
            "cube_gib": traced * mpix / 1000 * float(cfg["EST_CUBE_GIB_PER_GPIX"])}


def warnings(cfg: dict, plan: dict, est: dict) -> list[str]:
    w = []
    node = float(cfg["NODE_MEM_MB"]) / 1024
    if est["cube_gib"] > gib(cfg["MEM_CUBES"]):
        w.append(f"cubes: {est['gpix']:.2f} Gpx need up to about {est['cube_gib']:.0f} GiB with the present builder; the job asks for "
                 f"{cfg['MEM_CUBES']} and an allowed node has {node:.0f} GiB. Test or change the builder before the run.")
    wait = (int(cfg["HANG_WAIT"]) + int(cfg["KILL_WAIT"]) + 600 + 10800 + 3600) / 3600       # grind_v3.sh: no new batch after this
    if est["slice_h"] > hours(cfg["TIME_SLICE"]) - wait:
        w.append(f"a slice takes about {est['slice_h']:.1f} h; batches stop {wait:.1f} h before the end of its {cfg['TIME_SLICE']}: lower IMAGES_PER_SLICE")
    if plan["phase"] != "survey" and not plan["gate_reused"]:
        w.append(f"the {plan['phase'].upper()} gate has never passed (bug log #4: HAMO 3/5, LAMO 0/5 images accepted in December with icq0256). "
                 "If it fails again, exit 3 cancels everything after it.")
    w += common_list_warning(cfg, plan)
    if plan["nodes"] > int(cfg["MAX_NODES"]):
        w.append(f"--nodes {plan['nodes']} is above MAX_NODES={cfg['MAX_NODES']}: a real run is refused")
    return w


def common_list_warning(cfg: dict, plan: dict) -> list[str]:
    """The Survey cubes of icq0512 and icq1024 use the images PASS in all three shapes: every other shape must be finished by then."""
    if not any(s["key"] == "common" for s in plan["steps"]):
        return []
    open_ = [s for s in SHAPES if s != plan["shape"] and not any(d.exists() for d in finalize_dirs(cfg, plan["phase"], s))]
    return [f"{', '.join(open_)} not finished: the common image list needs all three shapes, so this run will end at the step common "
            "(exit 1, geometry and checks done). Finish the other shape from the same commit, then resume --run <this run> --retry-failed"] if open_ else []


def describe(cfg: dict, plan: dict) -> str:
    """The dry run: every submission in order, then the estimates."""
    est = estimate(cfg, plan)
    ids, o = {s["key"]: f"<{s['key']}>" for s in plan["steps"]}, []
    o.append(f"DRY RUN {plan['run_id']}: {plan['phase']} {plan['shape']}, {plan['nodes']} node(s), commit {plan['commit']}; nothing is submitted")
    o.append(f"gate: {'reused' if plan['gate_reused'] else 'new'}, {plan['gate']}")
    o.append(f"product: {plan['product']}\nlogs: {cfg['LOG_ROOT']}; -p {cfg['PARTITION']} --qos={cfg['QOS']}, nodes {cfg['ALLOWED_NODES']}")
    for s in plan["steps"]:
        res = {"submit_engine_gate.sh": "GATE", "grind_v3.sh": "SLICE", "finalize_v3.sh": "FINALIZE", "submit_crater_check.sh": "CRATER",
               "common_list.sh": "COMMON", "cubes_v3.sh": "CUBES", "results_v3.sh": "RESULTS"}[Path(s["script"]).name]
        cmd = sbatch_args(plan, s, [ids[a] for a in s["after"]], name=f"{plan['run_id']}.{s['key']}")
        cmd[0] = Path(cmd[0]).name
        cmd = [c.replace(plan["checkout"] + "/", "").replace(plan["run_dir"], "$RUN") for c in cmd]
        o.append(f"{s['key']:>8}  [{s['opts'].get('mem') or cfg['MEM_' + res]} {s['opts'].get('cpus') or cfg['CPUS_' + res]} cores "
                 f"{cfg['TIME_' + res]}]  {' '.join(cmd)}")
    o.append(f"$RUN = {plan['run_dir']}")
    n = [len(s) for s in plan["slices"]]
    o.append(f"images: {plan['images']}, without FC2 pointing {est['no_pointing']}, to trace {est['traced']}")
    o.append(f"jobs: {len(plan['steps'])} ({len(n)} slices of {min(n)}-{max(n)} images, about {est['slice_h']:.1f} h each)")
    o.append("slices take about " + ", ".join(f"{h:.0f} h on {k} nodes" for k, h in est["hours"].items())
             + " (estimate from Survey; gate, checks, cubes and queue waiting not included)")
    o.append(f"disk: about {est['disk_gb']:.0f} GB of geometry")
    o += [f"WARNING: {x}" for x in warnings(cfg, plan, est)]
    return "\n".join(o)


# --- SLURM ----------------------------------------------------------------------------------------
def my_queue() -> list[dict]:
    out = run_cmd(["squeue", "--me", "-h", "-o", "%i|%j|%T|%N|%E|%k"])
    return [dict(zip(("id", "name", "state", "node", "dep", "comment"), x.split("|"))) for x in out.splitlines() if x.strip()]


def job_states(ids: list[str]) -> dict[str, dict]:
    """State, exit code, elapsed time and node of each job; PENDING if only squeue knows it yet."""
    ids, res = [i for i in ids if i], {}
    if not ids:
        return res
    for x in run_cmd(["sacct", "-X", "-n", "-P", "-j", ",".join(ids), "-o", "JobID,State,ExitCode,Elapsed,NodeList"]).splitlines():
        j, state, code, el, node = x.split("|")
        res[j] = {"state": state.split()[0], "exit": int(code.split(":")[0]), "signal": int(code.split(":")[1]), "elapsed": el, "node": node}
    live = {q["id"]: q["state"] for q in my_queue()} if set(ids) - set(res) else {}
    return res | {i: {"state": live.get(i, "UNKNOWN"), "exit": 0, "signal": 0, "elapsed": "", "node": ""} for i in ids if i not in res}


def expand_nodes(names: set[str]) -> set[str]:
    o = set()
    for n in names:
        o |= set(run_cmd(["scontrol", "show", "hostnames", n]).split()) if "[" in n or "," in n else {n}
    return o - {""}


def drained(cfg: dict) -> list[str]:
    allowed = set(os.environ.get("GRIND_NODES", cfg["ALLOWED_NODES"]).split())
    rows = [x.split("|") for x in run_cmd(["sinfo", "-N", "-h", "-o", "%N|%T"]).splitlines()]
    return sorted({n for n, s in rows if n in allowed and s.startswith("drain")})


def git_commit(checkout: Path) -> str:
    if run_cmd(["git", "-C", str(checkout), "status", "--porcelain", "--", "src", "scripts", "kernels"]).strip():
        raise PlanError(f"{checkout} has uncommitted changes in src, scripts or kernels")
    return run_cmd(["git", "-C", str(checkout), "rev-parse", "--short", "HEAD"]).strip()


def control_job() -> str | None:
    """The id of the SLURM job we run in, if it is a short grind_control job (not a Jupyter session)."""
    return os.environ.get("SLURM_JOB_ID") if os.environ.get("GRIND_CONTROL") == "1" else None


def check_may_submit(cfg: dict, drained_ok: bool = False) -> None:
    if not os.environ.get("SLURM_JOB_ID"):
        raise PlanError("not inside a SLURM job: use scripts/submit/grind_control.sh (nothing runs on the login node)")
    stop = Path(cfg["STOP_FILE"])
    if stop.exists():
        raise PlanError(f"STOP file {stop} exists; only the user removes it. It says:\n{stop.read_text()}")
    bad = drained(cfg)
    if bad and not drained_ok:
        raise PlanError(f"drained allowed node(s): {' '.join(bad)}. If a grind did not cause it, take them off ALLOWED_NODES or give --drained-ok")


def free_nodes(cfg: dict, own: set[str] = frozenset()) -> int:
    """Nodes this run may still take: MAX_NODES minus those my other jobs use or will take."""
    skip = own | {control_job()}
    q = [x for x in my_queue() if x["id"] not in skip]
    used = expand_nodes({x["node"] for x in q if x["state"] != "PENDING"})
    waiting = [x for x in q if x["state"] == "PENDING" and x["dep"] in ("", "(null)")]
    return int(cfg["MAX_NODES"]) - len(used) - len(waiting)


# --- state file -----------------------------------------------------------------------------------
def runs_root(cfg: dict) -> Path:
    return Path(cfg["OUTPUT_ROOT"]) / "grind_runs"


def save(state: dict) -> None:
    p = Path(state["run_dir"]) / "state.json"
    t = p.with_suffix(f".tmp{os.getpid()}")
    with open(t, "w") as f:
        json.dump(state, f, indent=1)
        f.flush()
        os.fsync(f.fileno())
    os.replace(t, p)


def load_state(cfg: dict, run_id: str | None = None) -> dict:
    files = [runs_root(cfg) / run_id / "state.json"] if run_id else sorted(runs_root(cfg).glob("*/state.json"), key=lambda p: p.stat().st_mtime)
    if not files or not files[-1].is_file():
        raise PlanError(f"no run {run_id or ''} in {runs_root(cfg)}")
    return json.loads(files[-1].read_text())


@contextlib.contextmanager
def lock(cfg: dict):
    """One start or resume at a time."""
    runs_root(cfg).mkdir(parents=True, exist_ok=True)
    with open(runs_root(cfg) / ".lock", "w") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as e:
            raise PlanError(f"another start or resume is running ({e})") from e
        yield


def submit(state: dict, keys: list[str], done: set[str], log=print) -> None:
    """Submit the steps <keys> in order. The name is saved before sbatch and the id after it, so a crash in
    between leaves a name that resume finds in sacct."""
    steps = {s["key"]: s for s in state["steps"]}
    for key in keys:
        s = steps[key]
        s["attempt"] = s.get("attempt", 0) + 1
        s["job"], s["name"] = None, f"{state['run_id']}.{key}" + (f".r{s['attempt']}" if s["attempt"] > 1 else "")
        cmd = sbatch_args(state, s, [steps[a]["job"] for a in s["after"] if a not in done], name=s["name"], control_job=control_job())
        save(state)
        # the jobs must not inherit what belongs to this job (SLURM_*, its node-local TMPDIR)
        env = {k: v for k, v in os.environ.items() if not (k.startswith("SLURM_") and k != "SLURM_CONF") and k not in ("TMPDIR", "GRIND_CONTROL")}
        env |= {"GRIND_CHECKOUT": state["checkout"], "GRIND_CONFIG": state["config"]}
        last = (run_cmd(cmd, env=env).strip().splitlines() or [""])[-1]
        if not re.fullmatch(r"\d+(;\S+)?", last):
            raise PlanError(f"no job id from sbatch for {key}: {last!r}")
        s["job"] = last.split(";")[0]
        s.setdefault("jobs", []).append(s["job"])
        save(state)
        log(f"{key:>8}  job {s['job']}" + (f"  after {', '.join(s['after'])}" if s["after"] else ""))


# --- actions --------------------------------------------------------------------------------------
def start(cfg: dict, *, phase: str, shape: str, nodes: int | None = None, mem: str | None = None, cores: int | None = None,
          dry_run: bool = False, drained_ok: bool = False, checkout: Path = CHECKOUT, log=print) -> dict:
    nodes, shape = nodes or int(cfg["MAX_NODES"]), shape_name(shape)
    run_id = f"{phase}_{shape}_{dt.datetime.now():%Y%m%d-%H%M%S}"
    if dry_run:
        commit = run_cmd(["git", "-C", str(checkout), "rev-parse", "--short", "HEAD"]).strip()
        plan = build_plan(cfg, phase=phase, shape=shape, nodes=nodes, run_id=run_id, commit=commit, mem=mem, cores=cores, checkout=checkout,
                          gate=find_gate(cfg, phase, shape, commit, checkout))
        log(describe(cfg, plan))
        return plan
    with lock(cfg):
        check_may_submit(cfg, drained_ok)
        if nodes > int(cfg["MAX_NODES"]):
            raise PlanError(f"--nodes {nodes} is above MAX_NODES={cfg['MAX_NODES']} in {cfg['CONFIG']}")
        commit = git_commit(checkout)
        other = [q for q in my_queue() if q["comment"] == "shape_grind"]
        if other:
            raise PlanError(f"{len(other)} job(s) of another grind are in the queue, e.g. {other[0]['name']} ({other[0]['id']})")
        # nothing here looks at the data file system (an access could hang, without the rules of shape_common.sh): the
        # first slice refuses a product or cubes that exist already (grind_v3.sh --run)
        fin = [d for d in finalize_dirs(cfg, phase, shape) if d.exists()]
        if fin:
            raise PlanError(f"{fin[0]} exists: {phase} {shape} is a finished product, never mixed or overwritten")
        free = free_nodes(cfg)
        if free < 1:
            raise PlanError("my other jobs use or wait for all the nodes I may use")
        if free < nodes:
            log(f"my other jobs use {int(cfg['MAX_NODES']) - free} node(s): {free} chain(s) instead of {nodes}")
        plan = build_plan(cfg, phase=phase, shape=shape, nodes=min(nodes, free), run_id=run_id, commit=commit, mem=mem, cores=cores,
                          checkout=checkout, gate=find_gate(cfg, phase, shape, commit, checkout))
        run = Path(plan["run_dir"])
        (run / "slices").mkdir(parents=True)
        for k, s in enumerate(plan["slices"]):
            (run / "slices" / f"slice_{k}.txt").write_text("\n".join(s) + "\n")
        plan["slices"] = [len(s) for s in plan["slices"]]
        plan["started"] = f"{dt.datetime.now():%Y-%m-%dT%H:%M:%S}"
        save(plan)
        log(f"run {run_id}, gate {'reused: ' + plan['gate'] if plan['gate_reused'] else 'new'}")
        for x in common_list_warning(cfg, plan):
            log(f"WARNING: {x}")
        submit(plan, [s["key"] for s in plan["steps"]], set(), log)
        log(f"submitted {len(plan['steps'])} jobs; state: {run / 'state.json'}")
        return plan


def adopt_lost(state: dict) -> None:
    """Steps whose sbatch was sent but whose id was not saved: find the job by its unique name."""
    for s in state["steps"]:
        if s.get("name") and not s.get("job"):
            out = run_cmd(["sacct", "-X", "-n", "-P", "-S", state["started"], "--name", s["name"], "-o", "JobID"]).split()
            out = out or [q["id"] for q in my_queue() if q["name"] == s["name"]]
            if out:
                s["job"] = out[-1]
                s.setdefault("jobs", []).append(s["job"])


def step_states(state: dict) -> dict[str, dict]:
    """key -> {status: done | live | failed | never, job, ...}"""
    jobs = job_states([s.get("job") for s in state["steps"]])
    res = {}
    for s in state["steps"]:
        j = jobs.get(s.get("job") or "", None)
        if j is None:
            res[s["key"]] = {"status": "never", "state": "NOT SUBMITTED", "job": None, "exit": 0, "elapsed": "", "node": ""}
            continue
        ok = j["state"] == "COMPLETED" and j["exit"] == 0 and j["signal"] == 0
        st = "done" if ok else "live" if j["state"] in LIVE else "unknown" if j["state"] == "UNKNOWN" else "failed"
        res[s["key"]] = {"status": st, "job": s["job"], **j}
    return res


def status(cfg: dict, run_id: str | None = None, log=print) -> dict[str, dict]:
    state = load_state(cfg, run_id)
    adopt_lost(state)
    st = step_states(state)
    log(f"run {state['run_id']} ({state['phase']} {state['shape']}, commit {state['commit']})")
    for k, r in st.items():
        why = f"exit {r['exit']} ({EXITS.get(r['exit'], '?')})" if r["status"] == "failed" and r["exit"] else ""
        log(f"{k:>8}  {r['job'] or '-':>9}  {r['state']:<13} {r['elapsed']:>11}  {r['node']:<6} {why}".rstrip())
    n = {x: sum(r["status"] == x for r in st.values()) for x in ("done", "live", "failed", "never", "unknown")}
    log(", ".join(f"{v} {k}" for k, v in n.items() if v) + f" of {len(st)} steps")
    if Path(cfg["STOP_FILE"]).exists():
        log(f"STOP file {cfg['STOP_FILE']} exists")
    if Path(cfg["STALL_LOG"]).exists():
        log(f"stall log: {len(Path(cfg['STALL_LOG']).read_text().splitlines())} line(s), {cfg['STALL_LOG']}")
    return st


def resume(cfg: dict, run_id: str | None = None, *, retry_failed: bool = False, drained_ok: bool = False, log=print) -> dict:
    """Resubmit what ended early and everything after it. Finished and running jobs are left alone."""
    with lock(cfg):
        state = load_state(cfg, run_id)
        check_may_submit(cfg, drained_ok)
        if git_commit(Path(state["checkout"])) != state["commit"]:
            raise PlanError(f"{state['checkout']} is no longer at {state['commit']}: a product has one code version")
        adopt_lost(state)
        st = step_states(state)
        unknown = [k for k, r in st.items() if r["status"] == "unknown"]
        if unknown:
            raise PlanError(f"SLURM does not know the job(s) of {', '.join(unknown)}; look at them by hand")
        steps, redo = {s["key"]: s for s in state["steps"]}, []
        for s in state["steps"]:
            k, r = s["key"], st[s["key"]]
            behind = any(a in redo for a in s["after"])
            if r["status"] == "done" and not behind:
                continue
            if r["status"] == "live":
                if behind:
                    raise PlanError(f"{k} (job {r['job']}) is still {r['state']} although a step before it ended early; "
                                    "SLURM cancels it soon, then resume again")
                continue
            if r["status"] == "failed" and not (r["state"] == "CANCELLED" and behind):      # a step of its own, not a follower
                easy = r["exit"] in RETRY_EXITS if r["state"] == "FAILED" else r["state"] in RETRY_STATES
                why = f"{k} (job {r['job']}) ended {r['state']}, exit {r['exit']} ({EXITS.get(r['exit'], '?')})"
                if not retry_failed and not easy:
                    raise PlanError(f"{why}. Find the cause first; then resume --retry-failed")
                s["own_retries"] = s.get("own_retries", 0) + 1
                if not retry_failed and s["own_retries"] > 1:
                    raise PlanError(f"{why}, and it was already resubmitted once; to try again: resume --retry-failed")
                log(f"again: {why}")
            redo.append(k)
        if not redo:
            log("nothing to resubmit: every step is done, running or waiting")
            return state
        own = {j for s in state["steps"] for j in s.get("jobs", [])}
        others = [q for q in my_queue() if q["comment"] == "shape_grind" and q["id"] not in own]
        if others:
            raise PlanError(f"jobs of another grind are in the queue, e.g. {others[0]['name']} ({others[0]['id']})")
        # unfinished slice chains: so many jobs of this run can be ready at once, now or later; every other step is alone
        open_chains = len({i % state["nodes"] for i, k in enumerate(x for x in st if re.fullmatch(r"s\d+", x)) if st[k]["status"] != "done"})
        need, free = max(1, open_chains), free_nodes(cfg, own)
        if need > free:
            raise PlanError(f"the run needs {need} node(s), my other jobs leave {free}; try later")
        if "gate" in redo:             # a gate never overwrites an earlier one
            old, new = Path(state["gate"]).parent.name, None
            new = re.sub(r"_r\d+$", "", old) + f"_r{steps['gate']['attempt'] + 1}"
            state["gate"] = state["gate"].replace(f"/{old}/", f"/{new}/")
            for s in state["steps"]:
                s["args"] = [new if a == old else a.replace(f"/{old}/", f"/{new}/") for a in s["args"]]
        submit(state, redo, {k for k, r in st.items() if r["status"] == "done"}, log)
        log(f"resubmitted {len(redo)} jobs of {state['run_id']}")
        return state


def watch(cfg: dict, run_id: str | None = None, *, poll: int = 300, max_hours: float = 240, log=print) -> dict[str, dict]:
    """Report every change until no job of the run is live. Raises if a step did not finish."""
    state, seen, end = load_state(cfg, run_id), {}, time.time() + 3600 * max_hours
    adopt_lost(state)
    while True:
        try:
            st = step_states(state)
        except (PlanError, subprocess.TimeoutExpired) as e:        # SLURM did not answer: the jobs go on
            log(f"SLURM query failed, next try in {poll} s: {e}")
            st = None
        if st:
            for k, r in st.items():
                if seen.get(k) != r["state"]:
                    log(f"{k}: job {r['job']} {r['state']}" + (f", exit {r['exit']}" if r["status"] == "failed" else "") + f" {r['elapsed']}")
                    seen[k] = r["state"]
            if not any(r["status"] == "live" for r in st.values()):
                break
        if time.time() > end:
            log("end of watching; the jobs go on without it")
            return st or {}
        time.sleep(poll)
    bad = {k: r for k, r in st.items() if r["status"] != "done"}
    if bad:
        k, r = next(iter(bad.items()))
        raise PlanError(f"{len(bad)} of {len(st)} steps not done; first {k} (job {r['job']}): {r['state']}, exit {r['exit']} ({EXITS.get(r['exit'], '-')})")
    log(f"run {state['run_id']} complete")
    return st


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("action", choices=("start", "status", "watch", "resume"))
    p.add_argument("--phase", choices=PHASES)
    p.add_argument("--shape", help="256, 512 or 1024")
    p.add_argument("--nodes", type=int, help="nodes at once (default and upper limit: MAX_NODES)")
    p.add_argument("--mem", help="memory of one slice job, e.g. 16G (default MEM_SLICE)")
    p.add_argument("--cores", type=int, help="cores (= workers) of one slice job (default CPUS_SLICE)")
    p.add_argument("--dry-run", action="store_true", help="print every job and the estimates, submit nothing")
    p.add_argument("--run", help="run id (default: the latest)")
    p.add_argument("--retry-failed", action="store_true", help="resume: also steps that failed for a reason you have looked at")
    p.add_argument("--drained-ok", action="store_true", help="go on although an allowed node is drained")
    p.add_argument("--poll", type=int, default=300, help="watch: seconds between two looks")
    return p


def act(a: argparse.Namespace, log=print):
    cfg = load_config()
    if a.action == "start":
        if not a.phase or not a.shape:
            raise PlanError("start needs --phase and --shape")
        return start(cfg, phase=a.phase, shape=a.shape, nodes=a.nodes, mem=a.mem, cores=a.cores, dry_run=a.dry_run, drained_ok=a.drained_ok, log=log)
    if a.dry_run:
        raise PlanError("--dry-run belongs to start")
    if a.action == "resume":
        return resume(cfg, a.run, retry_failed=a.retry_failed, drained_ok=a.drained_ok, log=log)
    return status(cfg, a.run, log=log) if a.action == "status" else watch(cfg, a.run, poll=a.poll, log=log)


def main(argv=None) -> int:
    try:
        act(parser().parse_args(argv))
    except PlanError as e:
        print(f"REFUSED: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
