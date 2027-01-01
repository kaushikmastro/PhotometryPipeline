"""The orchestrated grind (scripts/prefect/grind_plan.py) against a fake SLURM (tests/fake_slurm.py): order, node
limit, STOP file, no overwriting, gate reuse, resume. No SLURM, no /scratch. The fake is called in-process (fast);
tests that call c.real() run the real submit_allowed.sh and the fake as commands."""

from __future__ import annotations

import csv
import inspect
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "prefect"))
sys.path.insert(0, str(ROOT / "tests"))
import fake_slurm  # noqa: E402
import grind_plan as gp  # noqa: E402

RUN_CMD = gp.run_cmd

H = ROOT / "scripts" / "submit" / "grind_v3"
NODES = "n002 n004 n006 n008 n010"
SURVEY_1024 = ["gate", *(f"s0{k}" for k in range(8)), "finalize", "crater", "common", "cubes", "results"]


class Cluster:
    """A small checkout (git repository), its config and a fake queue, all under tmp_path."""

    def __init__(self, tmp: Path, monkeypatch):
        self.tmp, self.mp, self.out = tmp, monkeypatch, []
        self.w, self.db = tmp / "w", tmp / "slurm" / "jobs.json"
        for d in ("scripts/submit", "scripts/prefect", "kernels", "configs"):
            shutil.copytree(ROOT / d, self.w / d, ignore=shutil.ignore_patterns("__pycache__"))
        cfg = (self.w / "configs/cluster.env").read_text()
        for k, v in {"DATA_ROOT": tmp / "data", "PROJECT_ROOT": tmp / "proj", "ALLOWED_NODES": f'"{NODES}"'}.items():
            cfg = re.sub(rf"(?m)^{k}=(\"[^\"]*\"|\S+)", f"{k}={v}", cfg)
        (self.w / "configs/cluster.env").write_text(cfg)
        (tmp / "proj" / "logs").mkdir(parents=True)
        unc = tmp / "proj/outputs/direction_test/fc2_ck_uncovered_engine_rule.csv"
        unc.parent.mkdir(parents=True)
        ids = gp.read_ids(H / "all_survey_ids.txt")
        unc.write_text("# a comment, with commas\nphase,image_id,x\n" + "".join(f"survey,{i},\n" for i in ids[:4]) + "hamo,H,\n")
        self.git("init", "-q", ".")
        self.git("add", "-A")
        self.git("commit", "-qm", "t")
        b = tmp / "bin"
        b.mkdir()
        self.db.parent.mkdir()
        for n in ("sbatch", "squeue", "sacct", "sinfo", "scontrol"):
            (b / n).write_text(f"#!/bin/bash\nexec -a {n} {sys.executable} -I {b}/{n}.d/{n} \"$@\"\n")
            (b / n).chmod(0o755)
            (b / f"{n}.d").mkdir()
            shutil.copy(ROOT / "tests/fake_slurm.py", b / f"{n}.d" / n)
        for k in list(os.environ):
            if k.startswith(("SLURM_", "GRIND_")) or k in ("STOP_FILE", "STALL_LOG", "HANG_WAIT", "KILL_WAIT"):
                monkeypatch.delenv(k)
        for k, v in {"PATH": f"{b}:{os.environ['PATH']}", "FAKE_SLURM": str(self.db.parent), "FAKE_NODES": NODES + " n001 n012",
                     "SLURM_JOB_ID": "7", "GRIND_CONFIG": str(self.w / "configs/cluster.env")}.items():
            monkeypatch.setenv(k, v)
        monkeypatch.setattr(gp, "run_cmd", self.run_cmd)
        self.cfg = gp.load_config()
        self.product = gp.product_dir(self.cfg, "survey", "icq1024")

    def real(self) -> None:
        self.mp.setattr(gp, "run_cmd", RUN_CMD)

    def run_cmd(self, cmd: list[str], env=None, **kw) -> str:
        name = Path(cmd[0]).name
        if name not in ("submit_allowed.sh", "squeue", "sacct", "sinfo", "scontrol"):
            return RUN_CMD(cmd, env=env, **kw)
        try:
            return fake_slurm.call(name.replace("submit_allowed.sh", "sbatch"), cmd[1:], env or os.environ)
        except SystemExit as e:
            raise gp.PlanError(str(e)) from e

    def git(self, *a) -> str:
        return subprocess.run(["git", "-C", str(self.w), "-c", "user.name=t", "-c", "user.email=t@t", *a], check=True,
                              capture_output=True, text=True).stdout.strip()

    @property
    def jobs(self) -> dict:
        return json.loads(self.db.read_text()) if self.db.exists() else {}

    def set(self, jid: str | None = None, name: str | None = None, **kw) -> str:
        j = self.jobs
        jid = jid or next((i for i, x in reversed(j.items()) if x["name"].endswith(name)), None)
        j.setdefault(jid, {"name": "other", "state": "RUNNING", "node": "n002", "dep": "", "comment": "", "exit": 0}).update(kw)
        self.db.write_text(json.dumps(j))
        return jid

    def sent(self) -> list[dict]:
        f = self.db.parent / "sent"
        return [json.loads(x) for x in f.read_text().splitlines()] if f.exists() else []

    def start(self, **kw) -> dict:
        kw = {"phase": "survey", "shape": "1024", **kw}
        return gp.start(self.cfg, checkout=self.w, log=self.out.append, **kw)

    def resume(self, **kw) -> dict:
        return gp.resume(self.cfg, log=self.out.append, **kw)

    def run_until(self, fails: dict[str, tuple[str, int]] | None = None, nodes: int | None = None) -> int:
        """SLURM's part: start what may start, finish it, cancel what can never start. Returns the most jobs at once."""
        most, fails = 0, dict(fails or {})
        while True:
            j, ready = self.jobs, []
            for i, x in j.items():
                if x["state"] != "PENDING":
                    continue
                dep = re.findall(r"\d+", x["dep"].split(",")[0]) if x["dep"].startswith("afterok") else []
                if any(j[d]["state"] not in ("PENDING", "RUNNING", "COMPLETED") for d in dep):
                    self.set(i, state="CANCELLED")
                    break
                if all(j[d]["state"] == "COMPLETED" for d in dep):
                    ready.append(i)
            else:
                if not ready:
                    return most
                most = max(most, len(ready))
                i = ready[0]                                       # one at a time: the worst case for the count
                state, code = fails.pop(j[i]["name"].split(".", 1)[1], ("COMPLETED", 0))
                self.set(i, state=state, exit=code, node="n002")


@pytest.fixture
def c(tmp_path, monkeypatch):
    return Cluster(tmp_path, monkeypatch)


# ---- config ----------------------------------------------------------------------------------------
def test_config_is_read_as_bash_reads_it(c, monkeypatch):
    assert c.cfg["MAX_NODES"] == "2" and c.cfg["EVEN_NODES_ONLY"] == "1" and c.cfg["ALLOWED_NODES"] == NODES
    assert c.cfg["GEOMETRY_ROOT"] == f"{c.tmp}/data/geometry" and c.cfg["CPUS_SLICE"] == "8" and c.cfg["TIME_SLICE"] == "24:00:00"
    monkeypatch.setenv("HANG_WAIT", "9")
    assert gp.load_config()["HANG_WAIT"] == "9"
    with pytest.raises(gp.PlanError, match="no cluster config"):
        gp.load_config(c.tmp / "absent")


def test_no_path_or_node_name_outside_the_config():
    files = [ROOT / "scripts/submit" / f for f in ("node_guard.sh", "submit_allowed.sh", "shape_common.sh", "submit_engine_gate.sh",
                                                   "submit_crater_check.sh", "grind_control.sh")]
    files += [*H.glob("*.sh"), *H.glob("*.py"), ROOT / "scripts/prefect/grind_plan.py", ROOT / "scripts/prefect/prefect_grind_phase_flow.py"]
    assert len(files) > 14
    for f in files:
        code = "\n".join(ln for ln in f.read_text().splitlines() if not ln.lstrip().startswith("#"))
        assert not re.search(r"/scratch/|/home/|\bc\d{3}\b|--partition|--mem=\d", code), f


def test_every_setting_of_every_step_exists(c):
    for step in ("GATE", "SLICE", "FINALIZE", "CRATER", "COMMON", "CUBES", "RESULTS", "CONTROL"):
        assert gp.gib(c.cfg[f"MEM_{step}"]) * 1024 <= int(c.cfg["NODE_MEM_MB"])
        assert int(c.cfg[f"CPUS_{step}"]) >= 1 and gp.hours(c.cfg[f"TIME_{step}"]) > 0


# ---- plan ------------------------------------------------------------------------------------------
def test_slices_are_the_survey_slices_and_cover_every_phase(c):
    s = gp.split_slices(gp.read_ids(H / "all_survey_ids.txt"), 141)
    assert s == [gp.read_ids(H / f"slice_{k}.txt") for k in range(8)]
    for phase, n in (("hamo", 5547), ("lamo", 10443)):
        ids = gp.read_ids(H / f"all_{phase}_ids.txt")
        s = gp.split_slices(ids, 141)
        assert len(ids) == len(set(ids)) == n and sorted(x for y in s for x in y) == sorted(ids) and max(map(len, s)) <= 141


def test_gate_images_can_be_traced():
    for phase, name in gp.GATE_IMAGES.items():
        ids = gp.read_ids(H / name)
        assert len(ids) >= 5 and set(ids) <= set(gp.read_ids(H / f"all_{phase}_ids.txt"))


@pytest.mark.parametrize("nodes", [1, 2, 3, 8, 20])
@pytest.mark.parametrize("phase, shape", [("survey", "512"), ("survey", "256"), ("hamo", "1024"), ("lamo", "1024")])
def test_never_more_jobs_ready_than_nodes_and_every_step_waits_for_all_before_it(c, nodes, phase, shape):
    p = gp.build_plan(c.cfg, phase=phase, shape=shape, nodes=nodes, run_id="r_1", commit="abc", checkout=c.w)
    keys = [s["key"] for s in p["steps"]]
    assert ("common" in keys) is (phase == "survey" and shape == "512") and keys[0] == "gate" and keys[-2:] == ["cubes", "results"]
    done, todo, before = set(), list(p["steps"]), {}
    for s in p["steps"]:
        assert all(a in before for a in s["after"])                # only steps submitted earlier
        before[s["key"]] = set(s["after"]).union(*(before[a] for a in s["after"]))
    slices = {k for k in keys if k[0] == "s" and k[1:].isdigit()}
    assert all("gate" in before[k] for k in slices) and before["finalize"] == slices | {"gate"}
    assert before["results"] == set(keys) - {"results"}
    while todo:
        ready = [s for s in todo if set(s["after"]) <= done]
        assert 1 <= len(ready) <= nodes
        done.add(ready[-1]["key"])                                 # the last one first: chains do not advance evenly
        todo.remove(ready[-1])


def test_unknown_phase_or_shape(c):
    for kw in ({"phase": "rc"}, {"shape": "2048"}, {"nodes": 0}):
        with pytest.raises(gp.PlanError):
            gp.build_plan(c.cfg, **{"phase": "survey", "shape": "256", "nodes": 2, "run_id": "r_1", "commit": "a", "checkout": c.w, **kw})


# ---- start -----------------------------------------------------------------------------------------
def test_start_submits_everything_in_order_after_exit_0(c):
    c.real()
    st = c.start(mem="20G", cores=6)
    sent = c.sent()
    assert [x["args"][x["args"].index("-J") + 1].split(".")[1] for x in sent] == SURVEY_1024
    ids = dict(zip(SURVEY_1024, (x["id"] for x in sent)))
    for key, x in zip(SURVEY_1024, sent):
        a, step = x["args"], next(s for s in st["steps"] if s["key"] == key)
        dep = a[a.index("-d") + 1] if "-d" in a else ""
        assert dep == ("afterok:" + ":".join(ids[k] for k in step["after"]) if step["after"] else "")
        assert ("--kill-on-invalid-dep=yes" in a) is bool(dep) and "--exclude=n001,n012" in a and step["job"] == x["id"]
        mem, cpus = [v for o, v in zip(a, a[1:]) if o == "--mem"], [v for o, v in zip(a, a[1:]) if o == "-c"]
        assert (mem[-1:], cpus[-1:]) == ((["20G"], ["6"]) if key[1:].isdigit() else ([], [c.cfg[{
            "gate": "CPUS_GATE", "finalize": "CPUS_FINALIZE", "crater": "CPUS_CRATER", "common": "CPUS_COMMON",
            "cubes": "CPUS_CUBES", "results": "CPUS_RESULTS"}[key]]]))
        assert x["env"] == {"GRIND_CHECKOUT": str(c.w), "GRIND_CONFIG": c.cfg["CONFIG"], "SLURM_JOB_ID": None, "TMPDIR": None, "GRIND_CONTROL": None}
    assert json.loads((Path(st["run_dir"]) / "state.json").read_text()) == st
    assert gp.read_ids(Path(st["run_dir"]) / "slices/slice_3.txt") == gp.read_ids(H / "slice_3.txt")
    assert c.run_until() <= 2
    assert {r["status"] for r in gp.step_states(st).values()} == {"done"} and gp.watch(c.cfg, log=c.out.append)


def test_every_submitted_script_accepts_its_arguments(c, monkeypatch):
    """Each real job script, called as submitted: with a STOP file it must get as far as the node guard (exit 9)."""
    c.start()
    st = gp.load_state(c.cfg)
    for f, text in ((Path(st["gate"]), "{}"), (Path(c.cfg["OUTPUT_ROOT"]) / "grind_v3/finalize_icq1024" / gp.CRATER_LIST, "I1\n")):
        f.parent.mkdir(parents=True)
        f.write_text(text)
    Path(c.cfg["STOP_FILE"]).write_text("why\n")
    for x in c.sent():
        a = x["args"]
        k = next(i for i, v in enumerate(a) if v.endswith(".sh"))
        r = subprocess.run(["bash", *a[k:]], capture_output=True, text=True, timeout=60, env={**os.environ, "GRIND_CHECKOUT": str(c.w)})
        assert r.returncode == 9 and "nothing was read" in r.stderr, (a[k:], r.stdout, r.stderr)


def test_the_heads_wait_for_the_short_control_job_only(c, monkeypatch):
    monkeypatch.setenv("GRIND_CONTROL", "1")
    c.set("7", name="grind_control", comment="grind_control")
    c.start()
    deps = [x["args"][x["args"].index("-d") + 1] for x in c.sent()]
    assert deps[0] == "afterany:7" and not any("afterany" in d for d in deps[1:])


@pytest.mark.parametrize("make, message", [
    (lambda c: Path(c.cfg["STOP_FILE"]).write_text("job 8: why\n"), "job 8: why"),
    (lambda c: c.mp.delenv("SLURM_JOB_ID"), "login node"),
    (lambda c: c.mp.setenv("FAKE_DRAINED", "n004"), "drained allowed"),
    (lambda c: (c.w / "scripts/submit/x.sh").write_text("x"), "uncommitted"),
    (lambda c: gp.finalize_dir(c.cfg, "survey", "icq1024").mkdir(parents=True), "never mixed or overwritten"),
    (lambda c: c.set("50", comment="shape_grind"), "another grind"),
    (lambda c: (c.set("50"), c.set("51", node="n004")), "all the nodes"),
    (lambda c: (c.set("50", node="n[002,004]")), "all the nodes"),
    (lambda c: (c.set("50"), c.set("51", state="PENDING", node="")), "all the nodes"),
])
def test_start_refuses_and_submits_nothing(c, make, message):
    make(c)
    with pytest.raises(gp.PlanError, match=message):
        c.start()
    assert c.sent() == [] and not list(gp.runs_root(c.cfg).glob("*/state.json"))


def test_more_nodes_than_the_limit_are_refused(c):
    with pytest.raises(gp.PlanError, match="above MAX_NODES=2"):
        c.start(nodes=3)
    assert c.sent() == []


def test_a_node_used_by_other_work_counts(c):
    c.set("50", node="n004")                                      # e.g. Jupyter
    c.start()
    assert "1 chain(s) instead of 2" in "\n".join(c.out) and c.run_until() == 1


def test_start_and_resume_exclude_each_other(c):
    with gp.lock(c.cfg), pytest.raises(gp.PlanError, match="another start or resume"):
        c.start()
    assert c.sent() == []


def test_survey_512_or_1024_says_when_the_other_shapes_are_missing(c):
    c.start()
    assert "WARNING: icq0256, icq0512 not finished" in "\n".join(c.out)
    root = Path(c.cfg["OUTPUT_ROOT"]) / "grind_v3"
    for d in ("finalize", "finalize_icq0512"):                     # "finalize": the first icq0256 run
        (root / d).mkdir(parents=True)
    p = gp.build_plan(c.cfg, phase="survey", shape="1024", nodes=2, run_id="r_1", commit="a", checkout=c.w)
    assert gp.common_list_warning(c.cfg, p) == []
    for phase, shape in (("survey", "256"), ("hamo", "1024")):     # no common list there
        p = gp.build_plan(c.cfg, phase=phase, shape=shape, nodes=2, run_id="r_1", commit="a", checkout=c.w)
        assert gp.common_list_warning(c.cfg, p) == []


def test_the_first_icq0256_product_counts_as_finished(c):
    (Path(c.cfg["OUTPUT_ROOT"]) / "grind_v3/finalize").mkdir(parents=True)
    with pytest.raises(gp.PlanError, match="never mixed or overwritten"):
        c.start(shape="256")
    assert c.sent() == []


def test_every_slice_names_its_run_and_start_reads_nothing_on_the_data_file_system(c):
    c.product.mkdir(parents=True)                                  # the first slice refuses it, not start
    st = c.start()
    for s in st["steps"]:
        assert (s["args"][s["args"].index("--run") + 1:][:1] == [st["run_id"]] if s["key"][1:].isdigit() else "--run" not in s["args"])


@pytest.mark.parametrize("in_job", [False, True])
def test_a_checkout_inherited_from_another_job_is_not_used(c, in_job):
    other = c.tmp / "other"
    other.mkdir()
    script = c.w / "scripts/submit/grind_v3/results_v3.sh"
    e = {**os.environ, "GRIND_CHECKOUT": str(other)}
    r = subprocess.run(["bash", str(c.w / "scripts/submit/submit_allowed.sh"), str(script)], capture_output=True, text=True, timeout=60, env=e)
    assert r.returncode == 0 and c.sent()[-1]["env"]["GRIND_CHECKOUT"] == str(c.w), r.stdout + r.stderr
    if not in_job:
        del e["SLURM_JOB_ID"]
    c.set("1000", state="COMPLETED")
    r = subprocess.run(["bash", str(c.w / "scripts/submit/grind_control.sh"), "status"], capture_output=True, text=True, timeout=60, env=e)
    assert str(other) not in r.stdout + r.stderr and "node_guard.sh" not in r.stderr, r.stderr


# ---- dry run ---------------------------------------------------------------------------------------
@pytest.mark.parametrize("phase, n_slices", [("survey", 8), ("hamo", 40), ("lamo", 75)])
def test_dry_run_prints_every_job_and_changes_nothing(c, phase, n_slices, monkeypatch):
    before = sorted(c.tmp.rglob("*"))
    Path(c.cfg["STOP_FILE"]).write_text("")                       # may be looked at while stopped
    before.append(Path(c.cfg["STOP_FILE"]))
    p = c.start(phase=phase, dry_run=True, nodes=8)
    text = c.out[-1]
    lines = [ln for ln in text.splitlines() if "submit_allowed.sh --parsable" in ln]
    assert len(lines) == len(p["steps"]) == n_slices + 5 + (phase == "survey")
    assert sorted(before) == sorted(x for x in c.tmp.rglob("*") if "__pycache__" not in str(x)) and c.sent() == []
    assert f"images: {p['images']}" in text and "on 2 nodes" in text and "on 8 nodes" in text and "GB of geometry" in text
    assert ("has never passed" in text) is (phase != "survey") and "a real run is refused" in text


def test_estimates(c):
    p = gp.build_plan(c.cfg, phase="survey", shape="1024", nodes=2, run_id="r_1", commit="a", checkout=c.w, cores=4)
    e = gp.estimate(c.cfg, p)
    per = float(c.cfg["EST_WORKER_S_PER_MPIX_icq1024"]) * float(c.cfg["EST_MPIX_survey"]) / 4 / 3600
    assert (e["traced"], e["no_pointing"]) == (1120, 4)
    assert e["hours"][8] == pytest.approx(140 * per) and 1120 * per / 2 <= e["hours"][2] <= 1120 * per / 2 + 3 * per
    assert e["disk_gb"] == pytest.approx(1120 * float(c.cfg["EST_MPIX_survey"]) * float(c.cfg["EST_MB_PER_MPIX"]) / 1000)
    assert gp.gib("16G") == 16 and gp.gib("512M") == 0.5 and gp.gib("1024") == 1 and gp.hours("1-02:30:00") == 26.5
    long = gp.estimate(c.cfg, p | {"cores": 1})
    assert any("lower IMAGES_PER_SLICE" in w for w in gp.warnings(c.cfg, p, long))


# ---- gate reuse ------------------------------------------------------------------------------------
GATE_IDS = gp.read_ids(H / "gate_images20.txt")[:5]


def write_gate(c, mark=None, gate=None, prov=None, name="g", phase="survey", ids=GATE_IDS) -> Path:
    d = Path(c.cfg["OUTPUT_ROOT"]) / "engine_gate" / name
    d.mkdir(parents=True)
    commit = c.git("rev-parse", "--short", "HEAD")
    (d / "gate_ok.json").write_text(json.dumps({"phase": phase, "shape": "icq1024", "commit": commit, "checkout": str(c.w), **(mark or {})}))
    (d / gp.gate_json(phase)).write_text(json.dumps({"verdict": "PASS", "licenses_grind": True, "images": [{"image_id": i} for i in ids],
                                                     "provenance": {"phase": phase, "code_commit": commit, **(prov or {})}, **(gate or {})}))
    return d / gp.gate_json(phase)


def test_a_valid_gate_is_reused(c):
    g = write_gate(c)
    st = c.start()
    assert [s["key"] for s in st["steps"]] == SURVEY_1024[1:] and st["gate"] == str(g)
    first = [x["args"] for x in c.sent()[:3]]
    assert ["-d" in a for a in first] == [False, False, True] and all(str(g) in a for a in first)


@pytest.mark.parametrize("bad", [{"mark": {"shape": "icq0512"}}, {"mark": {"phase": "hamo"}}, {"mark": {"commit": "zzz"}},
                                 {"mark": {"checkout": "/elsewhere"}}, {"gate": {"verdict": "FAIL"}}, {"gate": {"licenses_grind": False}},
                                 {"prov": {"code_commit": "zzz"}}, {"prov": {"phase": "hamo"}}, {"ids": []}, {"ids": [*GATE_IDS[:4], "X"]}])
def test_any_other_gate_is_run_again(c, bad):
    write_gate(c, **bad)
    assert c.start()["steps"][0]["key"] == "gate"


def test_a_hamo_gate_counts_only_with_exactly_its_images(c):
    ids = gp.read_ids(H / "gate_images_hamo.txt")
    write_gate(c, phase="hamo", ids=[f"X{i}" for i in range(5)], name="a")
    write_gate(c, phase="hamo", ids=ids[:4], name="b")
    assert gp.find_gate(c.cfg, "hamo", "icq1024", c.git("rev-parse", "--short", "HEAD"), c.w) is None
    g = write_gate(c, phase="hamo", ids=ids, name="c")
    assert gp.find_gate(c.cfg, "hamo", "icq1024", c.git("rev-parse", "--short", "HEAD"), c.w) == g


def test_a_gate_without_its_exit_0_mark_is_not_reused(c):
    (write_gate(c).parent / "gate_ok.json").unlink()
    assert c.start()["steps"][0]["key"] == "gate"


def test_the_gate_script_writes_the_mark_only_on_exit_0(c):
    text = (ROOT / "scripts/submit/submit_engine_gate.sh").read_text()
    tail = text[text.rindex("# only a gate"):]
    for rc in (0, 3, 4):
        r = subprocess.run(["bash", "-c", f"cd {c.w}; RC={rc}; PH=hamo; SHAPE=icq1024; W=/w; SLURM_JOB_ID=5; O=$(mktemp -d); "
                            f"( {tail} ); echo \"$? $(cat $O/gate_ok.json 2>/dev/null)\""], capture_output=True, text=True)
        code, _, mark = r.stdout.strip().partition(" ")
        assert int(code) == rc and bool(mark) is (rc == 0), r.stderr
        if mark:
            m = json.loads(mark)
            assert (m["phase"], m["shape"], m["checkout"]) == ("hamo", "icq1024", "/w") and len(m["commit"]) >= 7


# ---- resume ----------------------------------------------------------------------------------------
def states(c) -> dict[str, str]:
    return {k: r["status"] for k, r in gp.step_states(gp.load_state(c.cfg)).items()}


def test_resume_repeats_only_the_slice_that_ended_early_and_what_follows(c):
    c.start()
    c.run_until({"s02": ("FAILED", 6)})
    st = states(c)
    assert {k for k, v in st.items() if v == "failed"} == {"s02", "s04", "s06", "finalize", "crater", "common", "cubes", "results"}
    n = len(c.sent())
    c.resume()
    new = [x["args"] for x in c.sent()[n:]]
    names = [a[a.index("-J") + 1].split(".", 1)[1] for a in new]
    assert names == [f"{k}.r2" for k in ("s02", "s04", "s06", "finalize", "crater", "common", "cubes", "results")]
    assert "-d" not in new[0]                                      # the gate is done
    s = gp.load_state(c.cfg)
    ids = {x["key"]: x["job"] for x in s["steps"]}
    assert new[3][new[3].index("-d") + 1] == f"afterok:{ids['s06']}"                  # s07 is done already
    c.run_until()
    assert set(states(c).values()) == {"done"}
    c.resume()
    assert "nothing to resubmit" in c.out[-1]


def test_resume_while_the_other_chain_runs(c):
    c.start()
    for k in ("gate", "s00", "s01"):
        c.set(name=k, state="COMPLETED", node="n002")
    c.set(name=".s02", state="TIMEOUT")
    c.set(name=".s03", state="RUNNING", node="n004")
    for k in ("s04", "s06", "finalize", "crater", "common", "cubes", "results"):
        c.set(name=k, state="CANCELLED")
    n = len(c.sent())
    c.resume()
    new = {a[a.index("-J") + 1].split(".")[1]: a for a in (x["args"] for x in c.sent()[n:])}
    assert list(new) == ["s02", "s04", "s06", "finalize", "crater", "common", "cubes", "results"]
    ids = {x["key"]: x["job"] for x in gp.load_state(c.cfg)["steps"]}
    assert new["finalize"][new["finalize"].index("-d") + 1] == f"afterok:{ids['s06']}:{ids['s07']}"      # s07 still waits
    assert c.jobs[ids["s03"]]["state"] == "RUNNING"


def test_resume_waits_until_slurm_has_cleared_the_followers(c):
    c.start()
    c.set(name="gate", state="FAILED", exit=6)
    n = len(c.sent())
    with pytest.raises(gp.PlanError, match="SLURM cancels it soon"):
        c.resume()
    assert len(c.sent()) == n


def test_the_same_step_is_resubmitted_once_without_asking(c):
    c.start()
    c.run_until({"s02": ("FAILED", 6)})
    c.resume()
    c.run_until({"s02.r2": ("FAILED", 9), "s04.r2": ("FAILED", 9)})
    with pytest.raises(gp.PlanError, match="already resubmitted once"):
        c.resume()
    c.resume(retry_failed=True)
    c.run_until()
    assert set(states(c).values()) == {"done"}


def test_a_follower_may_still_be_resubmitted_once_itself(c):
    """Being cancelled because of an earlier step is not the follower's own failure."""
    c.start()
    c.run_until({"s02": ("FAILED", 6)})
    c.resume()
    c.run_until({"s04.r2": ("FAILED", 6)})
    c.resume()
    c.run_until()
    assert set(states(c).values()) == {"done"}


@pytest.mark.parametrize("step, code, word", [("s01", 7, "STOP"), ("s01", 4, "copy failed"), ("s01", 5, "without output"), ("gate", 3, "check failed"),
                                              ("crater", 3, "check failed"), ("cubes", 1, "error"), ("s01", 2, "gate refused")])
def test_a_real_failure_needs_a_decision(c, step, code, word):
    c.start()
    c.run_until({step: ("FAILED", code)})
    n = len(c.sent())
    with pytest.raises(gp.PlanError, match=f"{step} .*exit {code} .*{word}.*retry-failed"):
        c.resume()
    assert len(c.sent()) == n
    with pytest.raises(gp.PlanError, match=word):
        gp.watch(c.cfg, log=c.out.append)


def test_out_of_memory_needs_a_decision(c):
    c.start()
    c.run_until({"cubes": ("OUT_OF_MEMORY", 0)})
    with pytest.raises(gp.PlanError, match="OUT_OF_MEMORY"):
        c.resume()


def test_a_repeated_gate_gets_a_new_name_everywhere(c):
    first = c.start()["gate"]
    c.run_until({"gate": ("NODE_FAIL", 0)})
    c.resume()
    st = gp.load_state(c.cfg)
    assert st["gate"] == first.replace("/survey_gate.json", "_r2/survey_gate.json")
    a = {s["key"]: s["args"] for s in st["steps"]}
    assert Path(first).parent.name + "_r2" in a["gate"] and st["gate"] in a["s00"] and st["gate"] in a["s07"]
    assert first not in json.dumps(st["steps"])


@pytest.mark.parametrize("make, message", [
    (lambda c: Path(c.cfg["STOP_FILE"]).write_text("why\n"), "STOP file"),
    (lambda c: c.mp.setenv("FAKE_DRAINED", "n002 n004"), "drained"),
    (lambda c: (c.git("commit", "-qm", "x", "--allow-empty")), "one code version"),
    (lambda c: (c.set("50", node="n006"), c.set("51", node="n008")), "needs 1 node.s., my other jobs leave 0; try later"),
    (lambda c: c.set("50", comment="shape_grind"), "another grind"),
])
def test_resume_refuses_and_submits_nothing(c, make, message):
    c.start()
    c.run_until({"s02": ("FAILED", 6)})
    n = len(c.sent())
    make(c)
    with pytest.raises(gp.PlanError, match=message):
        c.resume()
    assert len(c.sent()) == n


def test_resume_counts_the_chains_that_become_ready_later(c):
    """The gate ended early and another job took a node meanwhile: one job could start now, but two after the gate."""
    c.start()
    c.run_until({"gate": ("FAILED", 6)})
    c.set("50", node="n004")
    with pytest.raises(gp.PlanError, match="needs 2 node"):
        c.resume()
    c.set("50", state="COMPLETED")
    c.resume()
    assert c.run_until() == 2 and set(states(c).values()) == {"done"}


def test_resume_of_the_last_steps_needs_one_node(c):
    c.start()
    c.run_until({"crater": ("FAILED", 6)})
    c.set("50", node="n004")
    c.set("51", node="n006")
    with pytest.raises(gp.PlanError, match="needs 1 node"):
        c.resume()
    c.set("51", state="COMPLETED")
    c.resume()
    assert c.run_until() == 1 and set(states(c).values()) == {"done"}


def test_a_submission_without_answer_is_a_clean_message(monkeypatch):
    def no_answer(cmd, **kw):
        raise subprocess.TimeoutExpired(cmd, kw["timeout"])

    monkeypatch.setattr(gp.subprocess, "run", no_answer)
    with pytest.raises(gp.PlanError, match="no answer in 180 s"):
        gp.run_cmd(["sbatch", "x"])


def test_a_crash_between_sbatch_and_the_state_file_loses_no_job(c):
    """sbatch was accepted, the answer never came: resume finds the job by its name and submits only the rest."""
    c.real()
    real = gp.sbatch_args

    def and_mark(plan, step, *a, **kw):
        if step["key"] == "s03":
            (c.db.parent / "fail_at").write_text(kw["name"])
        return real(plan, step, *a, **kw)

    c.mp.setattr(gp, "sbatch_args", and_mark)
    with pytest.raises(gp.PlanError, match="socket timed out"):
        c.start()
    c.mp.setattr(gp, "sbatch_args", real)
    assert len(c.sent()) == 5
    c.resume()
    names = [x["name"].split(".", 1)[1] for x in c.jobs.values()]
    assert names == SURVEY_1024                                    # nothing twice
    c.run_until()
    assert set(states(c).values()) == {"done"}


def test_a_job_slurm_does_not_know_is_never_submitted_again(c):
    c.start()
    c.set(name=".s00", state="GONE", unlisted=True)
    with pytest.raises(gp.PlanError, match="does not know"):
        c.resume()


def test_a_fresh_job_that_only_squeue_lists_is_live(c):
    c.start()
    c.set(name="gate", unlisted=True)
    assert states(c)["gate"] == "live"


def test_watch_reports_changes_and_ends(c, monkeypatch):
    c.start()
    ticks = iter([lambda: c.set(name="gate", state="RUNNING", node="n002"), lambda: 1 / 0, lambda: c.set(name="gate", state="COMPLETED") and c.run_until()])
    real = gp.step_states

    def sleep(s):
        assert s == 5
        try:
            next(ticks)()
        except ZeroDivisionError:                                 # SLURM does not answer once
            monkeypatch.setattr(gp, "step_states", lambda st: (monkeypatch.setattr(gp, "step_states", real), (_ for _ in ()).throw(gp.PlanError("slurm down")))[1])

    monkeypatch.setattr(gp.time, "sleep", sleep)
    gp.watch(c.cfg, poll=5, log=c.out.append)
    text = "\n".join(c.out)
    assert "gate: job 1000 RUNNING" in text and "slurm down" in text and text.endswith("complete")


# ---- wrapper and Prefect -----------------------------------------------------------------------------
def control(c, *a, **env) -> subprocess.CompletedProcess:
    e = {k: v for k, v in os.environ.items() if k != "SLURM_JOB_ID"}
    return subprocess.run(["bash", str(c.w / "scripts/submit/grind_control.sh"), *a], capture_output=True, text=True, timeout=60, env={**e, **env})


def test_the_wrapper_never_runs_python_on_the_login_node(c):
    for n in ("python", "python3", "conda"):
        (c.tmp / "bin" / n).write_text(f"#!/bin/bash\necho {n} >> {c.tmp}/python_called\n")
        (c.tmp / "bin" / n).chmod(0o755)
    c.set("50", node="n004")
    c.set("51", node="n006", state="PENDING")
    (c.tmp / "proj/logs/grind_control_1002.out").write_text("LOG OF THE JOB\n")
    r = control(c, "start", "--phase", "hamo", "--shape", "1024", "--dry-run")
    assert r.returncode == 0 and "LOG OF THE JOB" in r.stdout, r.stdout + r.stderr
    a = c.sent()[0]["args"]
    assert "--wait" in a and a[a.index("-w") + 1] == "n004" and a[-6:] == ["start", "--phase", "hamo", "--shape", "1024", "--dry-run"]
    assert a[a.index("--mem=2G") + 1:][:4] == ["-c", "1", "-t", "00:30:00"] and c.sent()[0]["env"]["GRIND_CONTROL"] == "1"
    assert control(c, "watch").returncode == 1 and control(c, "nonsense").returncode == 1
    assert len(c.sent()) == 1 and not (c.tmp / "python_called").exists()


def test_status_works_on_the_login_node_and_with_a_stop_file(c):
    c.start()
    Path(c.cfg["STOP_FILE"]).write_text("job 8: why\n")
    r = control(c, "status")
    assert r.returncode == 0 and "job 8: why" in r.stdout and all(i in r.stdout for i in c.jobs), r.stdout + r.stderr
    gp.status(c.cfg, log=c.out.append)
    assert "STOP file" in "\n".join(c.out) and "14 live of 14 steps" in "\n".join(c.out)
    assert control(c, "start", "--phase", "hamo", "--shape", "256").returncode == 9 and len(c.sent()) == 14


def test_command_line(c, capsys, monkeypatch):
    c.real()
    monkeypatch.setattr(gp, "CHECKOUT", c.w)
    monkeypatch.setattr(gp.start, "__kwdefaults__", {**gp.start.__kwdefaults__, "checkout": c.w})
    assert gp.main(["start", "--phase", "survey"]) == 1 and "needs --phase and --shape" in capsys.readouterr().err
    assert gp.main(["resume", "--dry-run"]) == 1 and gp.main(["status"]) == 1
    assert gp.main(["start", "--phase", "survey", "--shape", "512", "--nodes", "1"]) == 0
    assert "submitted 14 jobs" in capsys.readouterr().out and gp.main(["status"]) == 0


def test_the_prefect_flow_has_the_same_options_and_calls_the_same_functions(c, monkeypatch):
    pytest.importorskip("prefect")
    import prefect_grind_phase_flow as pf

    dests = {a.dest for a in gp.parser()._actions if a.dest != "help"}
    assert dests <= set(inspect.signature(pf.orchestrated_grind.fn).parameters) and hasattr(pf, "grind_phase")
    called = []
    for n in ("start_run", "resume_run", "run_status", "watch_run"):
        monkeypatch.setattr(pf, n, lambda *a, n=n: called.append((n, a)) or {"run_id": "R"})
    f = pf.orchestrated_grind.fn
    assert f("start", "survey", "1024", watch=True) == "R" and f("start", "survey", "1024", dry_run=True, watch=True) == "R"
    f("resume", run="Q", retry_failed=True)
    f("status")
    f("watch", run="Q", poll=9)
    assert [x[0] for x in called] == ["start_run", "watch_run", "start_run", "resume_run", "run_status", "watch_run"]
    assert called[1][1] == ("R", 300) and called[3][1] == ("Q", True, False) and called[5][1] == ("Q", 9)
    with pytest.raises(gp.PlanError):
        f("start")


# ---- results table -----------------------------------------------------------------------------------
def write_cube(path: Path, shape="icq1024", phase="survey", region=50, **meta) -> Path:
    import numpy as np
    import pandas as pd
    import pyarrow as pa
    import pyarrow.parquet as pq

    from photometry.core.types import GeometryBatch
    from photometry.models.hapke import HapkeModel

    i, e, a = (x.ravel() for x in np.meshgrid(np.arange(5, 50, 10.0), np.arange(5, 50, 10.0), np.arange(20, 70, 10.0), indexing="ij"))
    ok = (a <= i + e) & (a >= abs(i - e))
    i, e, a = i[ok], e[ok], a[ok]
    m = HapkeModel(enable_shoe=True, enable_roughness=True, fixed_parameters={"B0": 1.03, "h": 0.04})
    m.parameters.update({"w": 0.5, "g": -0.25, "theta_bar": 18.0})
    iof = m._reflectance_numpy(GeometryBatch(incidence=np.deg2rad(i), emission=np.deg2rad(e), phase=np.deg2rad(a)))
    iof = iof * (1 + 0.01 * np.sin(np.arange(len(i))))             # a little scatter, so that the floor fit has a floor
    df = pd.DataFrame({"mean_incidence": i, "mean_emission": e, "mean_phase": a,
                       "mean_iof": iof, "std_iof": 0.05 * iof, "iqr_iof": 0.06 * iof, "n_pixels": 1000})
    b = {"input_dir": f"/g/grv221108_{shape}_v3/{phase}", "incidence_max": region, "emission_max": region, "n_images": 3,
         "image_ids_sha256": "x", "git_commit": "c", **meta}
    pq.write_table(pa.Table.from_pandas(df).replace_schema_metadata({"golden_build": json.dumps(b)}), path)
    return path


@pytest.fixture
def grt():
    sys.path.insert(0, str(ROOT / "scripts" / "analysis"))
    import golden_results_table

    return golden_results_table


NAME = "survey_binned_icq1024_i50_e50_grv221108_v3_nocut.parquet"


@pytest.mark.parametrize("name, meta", [
    (NAME, {"input_dir": "/g/grv221108_icq0512_v3/survey"}), (NAME, {"input_dir": "/g/grv221108_icq1024_v3_hamo/hamo"}),
    (NAME, {"incidence_max": 60}), ("x.parquet", {}), (NAME.replace("e50", "e60"), {}),
])
def test_a_cube_that_is_not_what_its_name_says_is_refused(tmp_path, grt, name, meta):
    with pytest.raises(SystemExit):
        grt.describe(write_cube(tmp_path / name, **meta))


def test_results_table(tmp_path, grt, monkeypatch):
    """12 fits with 2 starts each; case 1 finds the parameters the cube was made with."""
    monkeypatch.setattr(grt.socket, "gethostname", lambda: "node")
    monkeypatch.setattr(grt.rr, "N_STARTS", 2, raising=True)
    monkeypatch.setattr(grt.rr, "_git_commit", lambda: "c")
    cube, out = write_cube(tmp_path / NAME), tmp_path / "t.csv"
    args = ["--cubes", str(cube), "--output", str(out), "--workers", "1"]
    assert grt.main(args) == 0
    rows = list(csv.DictReader(open(out)))
    assert len(rows) == 12 and {(r["case"], r["weighting"]) for r in rows} == {(k, w) for k in grt.rr.CASES for w in (*grt.rr.WEIGHTINGS, "floor")}
    r = next(r for r in rows if r["case"] == "case1" and r["weighting"] == "uniform")
    # 1 % scatter over ~70 bins: w, g to about 0.01, theta_bar to about 2 deg
    assert float(r["w"]) == pytest.approx(0.5, abs=0.02) and float(r["g"]) == pytest.approx(-0.25, abs=0.02)
    assert float(r["theta_bar"]) == pytest.approx(18, abs=3) and (r["shape"], r["region"], r["n_images"]) == ("icq1024", "50", "3")
    assert next(r for r in rows if r["weighting"] == "floor")["systematic_floor_iof"]
    before = out.read_bytes()
    with pytest.raises(SystemExit, match="no overwrite"):
        grt.main(args)
    assert out.read_bytes() == before
