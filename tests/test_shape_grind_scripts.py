"""Shell helpers of the Survey grind scripts (scripts/submit/shape_common.sh) and the common
image list of the three shapes (grind_v3/common_pass.py). No SLURM, no /scratch."""

from __future__ import annotations

import importlib.util
import os
import re
import subprocess
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
COMMON = ROOT / "scripts" / "submit" / "shape_common.sh"
MK = {"icq0256": "dawn_vesta_grv221108_v1.tm", "icq0512": "dawn_vesta_grv221108_icq0512_v1.tm",
      "icq1024": "dawn_vesta_grv221108_icq1024_v1.tm"}

_spec = importlib.util.spec_from_file_location(
    "common_pass", ROOT / "scripts" / "submit" / "grind_v3" / "common_pass.py")
cp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cp)


def sh(body: str, shape: str = "icq0256", w: Path = ROOT, **env) -> subprocess.CompletedProcess:
    return subprocess.run(["bash", "-uc", f". {COMMON}\n{body}"], capture_output=True, text=True, timeout=60,
                          env={**os.environ, "SHAPE": shape, "W": str(w), "RETRY_SLEEP": "0", "KILL_WAIT": "1",
                               "STALL_LOG": "/dev/null", "SLURM_JOB_END_TIME": "", "HANG_WAIT": "1",
                               "HOLD_END": "9999999999", "STOP_FILE": "/dev/null/no_stop", **env})


@pytest.mark.parametrize("shape", MK)
def test_shape_selects_its_metakernel_and_dsk(shape):
    r = sh('echo "$MK"; echo "$PYTHONPATH"', shape)
    assert r.returncode == 0, r.stdout
    assert r.stdout.split() == [str(ROOT / "kernels" / MK[shape]), str(ROOT / "src")]


@pytest.mark.parametrize("shape", ["", "0512", "icq2048", "icq0512 "])
def test_unknown_shape_is_refused(shape):
    r = sh("echo REACHED", shape)
    assert r.returncode == 1 and "REACHED" not in r.stdout


def test_metakernel_with_another_dsk_is_refused(tmp_path):
    """The 256 file under the 512 name must not be traced as icq0512."""
    for f in ("scripts/submit/node_guard.sh", "configs/cluster.env"):
        (tmp_path / f).parent.mkdir(parents=True)
        (tmp_path / f).write_text((ROOT / f).read_text())
    (tmp_path / "kernels").mkdir()
    (tmp_path / "kernels" / MK["icq0512"]).write_text((ROOT / "kernels" / MK["icq0256"]).read_text())
    r = sh("echo REACHED", "icq0512", tmp_path)
    assert r.returncode == 1 and "not the icq0512 DSK" in r.stdout and "REACHED" not in r.stdout


@pytest.mark.parametrize("script", ["submit_engine_gate.sh", "grind_v3/grind_v3.sh",
                                    "grind_v3/finalize_v3.sh", "grind_v3/cubes_v3.sh"])
def test_default_shape_is_icq0256(script):
    text = (ROOT / "scripts" / "submit" / script).read_text()
    assert re.search(r"^SHAPE=icq0256; (PHASE=survey; )?W=\$\{GRIND_CHECKOUT:-\}", text, re.M) and ". $W/scripts/submit/shape_common.sh" in text
    assert "dawn_vesta_grv221108_v1.tm" not in text              # the metakernel comes from $SHAPE


def test_put_copies_verifies_and_never_overwrites(tmp_path):
    src, dst = tmp_path / "a", tmp_path / "new" / "b"
    src.write_text("one")
    assert sh(f"put {src} {dst}").returncode == 0 and dst.read_text() == "one"
    assert sh(f"put {src} {dst}").returncode == 0                 # same content: nothing to do
    src.write_text("two")
    r = sh(f"put {src} {dst}")
    assert r.returncode == 1 and "OTHER CONTENT" in r.stdout and dst.read_text() == "one"
    assert sorted(p.name for p in dst.parent.iterdir()) == ["b"]  # no temporary file left
    assert sh(f"put {tmp_path / 'absent'} {tmp_path / 'c'}").returncode == 1
    assert not (tmp_path / "c").exists()


def test_put_rejects_a_corrupted_copy(tmp_path):
    src, dst = tmp_path / "a", tmp_path / "b"
    src.write_text("one")
    r = sh(f'cp () {{ echo xxx > "$2"; }}\nput {src} {dst}')      # same size, other bytes
    assert r.returncode == 1 and "COPY FAILED" in r.stdout and not dst.exists()


def test_run_to_gives_up_and_returns_the_status():
    t = time.monotonic()
    assert sh("run_to 1 sleep 30").returncode == 124
    assert time.monotonic() - t < 10
    assert sh("run_to 5 false").returncode == 1 and sh("run_to 5 true").returncode == 0


JOB_SCRIPTS = ["submit_engine_gate.sh", "submit_crater_check.sh", "grind_v3/grind_v3.sh", "grind_v3/finalize_v3.sh",
               "grind_v3/common_list.sh", "grind_v3/cubes_v3.sh", "grind_v3/results_v3.sh"]
EVEN = "c008 c012 c014 c020 c028 c034 c036 c044 c048 c062"
CFG = dict(x.split("=", 1) for x in subprocess.run(
    ["bash", "-c", f"set -a; . {ROOT}/configs/cluster.env; env"], capture_output=True, text=True, check=True,
    env={"HOME": "/home/x", "PATH": os.environ["PATH"]}).stdout.splitlines() if "=" in x)


@pytest.mark.parametrize("host, running, nodes, ok", [
    ("c048", "c048", None, True),
    ("c048", "c048\nc020\nc020", None, True),                     # two nodes, three jobs
    ("c048", "c048\nc020\nc014", None, False),                    # a third node
    ("c048", "c048\nc[014,020]", None, False),                    # a multi-node job counts fully
    ("c010", "c010", None, False),                                # even, but not in the probe
    ("c019", "c019", None, False),
    ("c019", "c019", "c019", False),                              # odd: refused whatever the list says
    ("c099x", "c099x", "c099x", True),
])
def test_guard_node(host, running, nodes, ok):
    stubs = (f"hostname () {{ echo {host}; }}\nsqueue () {{ echo '{running}'; }}\n"
             "scontrol () { echo c014; echo c020; }\n")
    r = subprocess.run(["bash", "-uc", f"{stubs}. {COMMON}\nguard_node; echo REACHED"], capture_output=True, text=True,
                       timeout=60, env={**os.environ, "SHAPE": "icq0256", "W": str(ROOT), "GRIND_NODES": nodes or "",
                                        "STOP_FILE": "/dev/null/no_stop", "GUARD_WAIT": "0"})
    assert ("REACHED" in r.stdout) is ok and r.returncode == (0 if ok else 8), r.stdout + r.stderr


@pytest.mark.parametrize("frees, ok", [(True, True), (False, False)])
def test_guard_node_waits_for_a_node_and_counts_again(tmp_path, frees, ok):
    """Over the limit at first: goes on only if a later count is within the limit, refuses after GUARD_WAIT."""
    (tmp_path / "q").write_text("c048\nc020\nc014\n")
    body = (f"hostname () {{ echo c048; }}\nsqueue () {{ cat {tmp_path}/q; }}\n"
            f"sleep () {{ command sleep 1; {f'echo c048 > {tmp_path}/q' if frees else ':'}; }}\nguard_node; echo REACHED")
    r = sh(body, GRIND_NODES="", GUARD_WAIT="2")
    assert "waiting" in r.stdout and ("REACHED" in r.stdout) is ok and r.returncode == (0 if ok else 8), r.stdout + r.stderr


def test_guard_node_refuses_if_the_nodes_cannot_be_counted():
    r = sh("hostname () { echo c048; }\nsqueue () { return 1; }\nguard_node; echo REACHED", GRIND_NODES="")
    assert r.returncode == 8 and "REACHED" not in r.stdout


def test_allowed_nodes_are_the_even_nodes_of_the_probe():
    r = sh('echo "$ALLOWED|$MAX_NODES"', GRIND_NODES="")
    assert r.stdout.strip() == f"{EVEN}|2"


@pytest.mark.parametrize("queue, args, ok", [
    ("", "", True),
    ("1|a|RUNNING|c020|(null)", "", True),
    ("1|a|RUNNING|c020|(null)\n2|b|RUNNING|c020|(null)", "", True),
    ("1|a|RUNNING|c020|(null)\n2|b|RUNNING|c014|(null)", "", False),
    ("1|a|RUNNING|c020|(null)\n2|b|RUNNING|c014|(null)", "-w c014", True),    # joins a node already in use
    ("1|a|RUNNING|c020|(null)\n2|b|RUNNING|c014|(null)", "-w c048", False),
    ("1|a|RUNNING|c020|(null)\n2|b|PENDING||(null)", "", False),              # b may start elsewhere
    ("1|a|RUNNING|c020|(null)\n2|b|PENDING||(null)", "-w c020", True),         # adds no node, whatever b takes
    ("1|a|RUNNING|c020|(null)\n2|b|RUNNING|c014|(null)\n3|c|PENDING||(null)", "-w c014", False),   # already over the limit
    ("1|a|PENDING||(null)\n2|b|PENDING||afterok:1", "", True),                # b follows a
    ("1|a|RUNNING|c020|(null)\n2|b|RUNNING|c014|(null)", "-d afterok:1", True),
    ("", "-w c019", False), ("", "-w c010", False), ("", "-x c020", False), ("", "-xc020", False),
    ("1|a|CONFIGURING|c020|(null)\n2|b|COMPLETING|c014|(null)", "", False),
])
def test_submit_allowed_checks_the_queue_and_excludes_all_other_nodes(tmp_path, queue, args, ok):
    (tmp_path / "queue").write_text(queue + "\n" if queue else "")
    for name, body in (("squeue", f"cat {tmp_path}/queue"), ("sbatch", 'echo "SBATCH $*"'),
                       ("sinfo", f"printf '%s\\n' c007 c010 c019 c020 {EVEN}")):
        (tmp_path / name).write_text(f"#!/bin/bash\n{body}\n")
        (tmp_path / name).chmod(0o755)
    r = subprocess.run(["bash", str(ROOT / "scripts/submit/submit_allowed.sh"), *args.split(), "-J", "x", "j.sh", "-d", "k"],
                       capture_output=True, text=True, timeout=60,
                       env={**os.environ, "PATH": f"{tmp_path}:{os.environ['PATH']}", "GRIND_NODES": "",
                            "STOP_FILE": "/dev/null/no_stop"})
    assert r.returncode == (0 if ok else 1), r.stdout + r.stderr
    sent = [ln for ln in r.stdout.splitlines() if ln.startswith("SBATCH")]
    want = " ".join(["SBATCH --exclude=c007,c010,c019 -p main --qos=standard", f"--output={CFG['LOG_ROOT']}/%x_%j.out", *args.split(), "-J x j.sh -d k"])
    assert sent == ([want] if ok else [])


@pytest.mark.parametrize("script", JOB_SCRIPTS)
def test_job_scripts_check_the_node_before_touching_scratch(script):
    code = [ln for ln in (ROOT / "scripts" / "submit" / script).read_text().splitlines()
            if ln.strip() and not ln.lstrip().startswith("#")]
    guard = code.index("guard_node")
    assert not any("/scratch" in ln or "mkdir" in ln or "_ROOT" in ln for ln in code[:guard])


# ---- /scratch accesses that time out (rule in shape_common.sh) ------------------------------------
# Every time limit becomes 3 s (2-3 s: bash counts whole seconds; 1 s failed on a busy node), the 4 h wait 1 s and the hold ends at once unless a test sets HOLD_END; squeue/scancel are stubs, so a test can never cancel a real job.
FAST = 'eval "real_$(declare -f run_to)"; run_to () { shift; real_run_to 3 "$@"; }\n'
UNKILLABLE = 'kill () { [ "$1" = -9 ] || builtin kill "$@"; }\n'      # kill -9 has no effect
QUEUE = ("7 RUNNING shape_grind\n8 PENDING shape_grind\n9 RUNNING (null)\n10 PENDING other\n"
         "11 RUNNING shape_grind\n12 PENDING shape_grind\n")
CANCELLED = "--state=PENDING 8 12"                                    # never 11: it is running
SUBMIT_FILES = [ROOT / "scripts/submit" / f for f in ("shape_common.sh", "node_guard.sh", "submit_allowed.sh", "submit_engine_gate.sh",
                "submit_crater_check.sh", "grind_control.sh")] + [f for x in ("*.sh", "*.py") for f in (ROOT / "scripts/submit/grind_v3").glob(x)]


def hang(tmp_path: Path, body: str, job: str = "7", killable: bool = False,
         **env) -> tuple[subprocess.CompletedProcess, list[str], str]:
    """Run body with stubs of cp, sha256sum, stat and mv: an argument with HANG hangs in every call,
    STALL<n> in the first n calls, DONE does its work in the first call and hangs then.
    Returns the process (stdout + stderr in stdout), the calls that hung, the ids given to scancel."""
    b = tmp_path / "bin"
    b.mkdir()
    for c in ("cp", "sha256sum", "stat", "mv"):
        (b / c).write_text(f"""#!/bin/bash
PATH=/usr/bin:/bin; n=$(grep -cxF "{c} $*" {tmp_path}/calls); k=$(grep -o 'STALL[0-9]' <<< "$*" | head -1)
case "$*" in *HANG*) h=1;; *DONE*) h=; [ $n = 0 ] && {{ {c} "$@"; h=1; }};; *) h=; [ -n "$k" ] && [ $n -lt ${{k#STALL}} ] && h=1;; esac
[ "$h" ] && {{ echo "{c} $*" >> {tmp_path}/calls; exec sleep ${{HANG_S:-20}} > /dev/null 2>&1; }}
exec {c} "$@"
""")
    (tmp_path / "queue").write_text(QUEUE)
    (b / "squeue").write_text(f"#!/bin/bash\ncat {tmp_path}/queue\n")
    (b / "scancel").write_text(f'#!/bin/bash\necho "$@" >> {tmp_path}/cancelled\n')
    for f in b.iterdir():
        f.chmod(0o755)
    (tmp_path / "calls").write_text("")
    r = sh(FAST + ("" if killable else UNKILLABLE) + body,
           **{"PATH": f"{b}:{os.environ['PATH']}", "SLURM_JOB_ID": job, "STALL_LOG": str(tmp_path / "stalls"),
              "STOP_FILE": str(tmp_path / "STOP"), **env})
    r.stdout += r.stderr                                          # STOP goes to stderr (the job log)
    done = tmp_path / "cancelled"
    return r, (tmp_path / "calls").read_text().splitlines(), done.read_text().strip() if done.exists() else ""


def stalls(tmp_path: Path) -> list[str]:
    return [ln.split()[3] for ln in (tmp_path / "stalls").read_text().splitlines()]


@pytest.mark.parametrize("body, command", [
    ("stage {t}/HANG {t}/out", "cp"),
    ("put {t}/HANG {t}/out/x", "sha256sum"),                      # reading the source
    ("put {t}/ok {t}/out/HANG", "cp"),                            # writing the copy
    ("put {t}/ok {t}/out/HANG2", "sha256sum"),                    # reading an existing target
    ("sha {t}/HANG", "sha256sum"),
    ("preflight {t}/HANG {t}/ok", "sha256sum"),
])
def test_an_unkillable_hang_stops_everything_after_one_try(tmp_path, body, command):
    for n in ("ok", "HANG"):
        (tmp_path / n).write_text("x")
    (tmp_path / "out").mkdir()
    (tmp_path / "out" / "HANG2").write_text("x")
    body = 'python () { echo ' + str(tmp_path / "ok") + "; }\n" + body.format(t=tmp_path)
    r, calls, cancelled = hang(tmp_path, f"{body} || true; echo NEXT IMAGE")
    assert r.returncode == 7 and "NEXT IMAGE" not in r.stdout, r.stdout
    assert len(calls) == 1 and calls[0].startswith(command), calls
    stop = [ln for ln in r.stdout.splitlines() if ln.startswith("STOP")]
    assert len(stop) == 1 and "still alive" in stop[0] and "/HANG" in stop[0]   # the file is named
    assert cancelled == CANCELLED                                    # not this job, not other work


@pytest.mark.parametrize("n", [1, 2])
@pytest.mark.parametrize("body, copy", [
    ("_same_size () { :; }\nstage {t}/STALL{n} {t}/out", "out/STALL{n}"),
    ("put {t}/ok {t}/out/STALL{n}", "out/STALL{n}"),              # cp, sha256sum and mv stall
    ("put {t}/STALL{n} {t}/out/x", "out/x"),
])
def test_a_killable_stall_is_retried(tmp_path, body, copy, n):
    for name in ("ok", f"STALL{n}"):
        (tmp_path / name).write_text("content")
    (tmp_path / "out").mkdir()
    r, calls, cancelled = hang(tmp_path, body.replace("{t}", str(tmp_path)).replace("{n}", str(n)) + "; echo NEXT rc=$?", killable=True)
    assert r.returncode == 0 and "NEXT rc=0" in r.stdout and "STOP" not in r.stdout, r.stdout
    assert (tmp_path / copy.format(n=n)).read_text() == "content" and cancelled == ""
    assert not [p for p in (tmp_path / "out").iterdir() if ".tmp." in p.name]
    assert {calls.count(c) for c in calls} == {n}                 # each command stalled n times, then worked
    log = stalls(tmp_path)
    assert log[0] == "first" and set(log[1:]) <= {"again"} and len(log) == len(calls)   # one stalled file


def test_the_third_stall_of_one_access_stops_everything(tmp_path):
    (tmp_path / "STALL3").write_text("x")
    r, calls, cancelled = hang(tmp_path, f"stage {tmp_path}/STALL3 {tmp_path}/bin; echo NEXT", killable=True)
    assert r.returncode == 7 and "NEXT" not in r.stdout and "stalled 3 times" in r.stdout, r.stdout
    assert len(calls) == 3 and cancelled == CANCELLED                # 1 try + 2 retries


def test_a_stall_log_that_cannot_be_written_stops_everything(tmp_path):
    """Without the log the 10-per-hour rule could not count."""
    (tmp_path / "STALL1").write_text("x")
    r, calls, cancelled = hang(tmp_path, f"stage {tmp_path}/STALL1 {tmp_path}/bin; echo NEXT", killable=True,
                               STALL_LOG=str(tmp_path / "missing" / "stalls"))
    assert r.returncode == 7 and "NEXT" not in r.stdout and "cannot write" in r.stdout, r.stdout
    assert len(calls) == 1 and cancelled == CANCELLED


@pytest.mark.parametrize("src, dst, ok", [(True, False, True), (False, True, True),       # moved now / by a killed try
                                          (True, True, False), (False, False, False)])    # mv -n did nothing / nothing there
def test_mv_dir_reports_only_a_done_rename(tmp_path, src, dst, ok):
    line = next(ln for ln in (ROOT / "scripts/submit/submit_engine_gate.sh").read_text().splitlines() if ln.startswith("mv_dir ()"))
    for name, make in (("a", src), ("b", dst)):
        if make:
            (tmp_path / name).mkdir()
            (tmp_path / name / "from").write_text(name)
    r = sh(f"{line}\nmv_dir {tmp_path}/a {tmp_path}/b")
    assert (r.returncode == 0) is ok, r.stderr
    if src and dst:
        assert (tmp_path / "a" / "from").read_text() == "a" and (tmp_path / "b" / "from").read_text() == "b"


@pytest.mark.parametrize("order, rc", [(["a", "b", "c", "d"], 7), (["a", "b", "ok", "c", "d"], 0)])
def test_three_stalled_files_in_a_row_stop_everything(tmp_path, order, rc):
    """A file without a stall in between ends the row."""
    (tmp_path / "out").mkdir()
    for n in order:
        (tmp_path / (n if n == "ok" else f"{n}_STALL1")).write_text("x")
    files = [n if n == "ok" else f"{n}_STALL1" for n in order]
    body = "_same_size () { :; }\n" + "".join(
        f"stage {tmp_path}/{f} {tmp_path}/out\n" for f in files) + "echo END\n"
    r, calls, cancelled = hang(tmp_path, body, killable=True)
    assert r.returncode == rc and ("END" in r.stdout) is (rc == 0), r.stdout
    if rc:
        assert "3 stalled files in a row" in r.stdout and cancelled == CANCELLED
        assert [Path(c.split()[1]).name[0] for c in calls] == ["a", "b", "c"]     # d is not touched
        assert not (tmp_path / "out" / "c_STALL1").exists()
    else:
        assert len(calls) == 4 and cancelled == ""


@pytest.mark.parametrize("recent, old, again, rc", [(9, 0, 0, 7), (8, 20, 20, 0)])
def test_ten_stalled_files_in_an_hour_stop_everything(tmp_path, recent, old, again, rc):
    """Counted over all jobs through the common log; retries of the same file do not count."""
    now = int(time.time())
    (tmp_path / "stalls").write_text("".join(
        f"{s} 2026-12-30 20:00:00 {w} job 5 c020 try 1: x\n" for s, w in
        [(now - 4000, "first")] * old + [(now - 3000, "again")] * again + [(now - 3000, "first")] * recent))
    (tmp_path / "STALL1").write_text("x")
    r, _, cancelled = hang(tmp_path, f"stage {tmp_path}/STALL1 {tmp_path}/bin; echo NEXT", killable=True)
    assert r.returncode == rc and ("NEXT" in r.stdout) is (rc == 0), r.stdout
    assert ("10 stalled files in one hour" in r.stdout) is (rc == 7) and cancelled == (CANCELLED if rc else "")


def test_a_rename_that_was_done_before_it_stalled_is_accepted(tmp_path):
    (tmp_path / "ok").write_text("x")
    body = f"cp () {{ command cat $1 > $2; }}\nput {tmp_path}/ok {tmp_path}/bin/DONE; echo NEXT rc=$?"
    r, calls, _ = hang(tmp_path, body.replace("DONE", "x_DONE"), killable=True)
    assert "NEXT rc=0" in r.stdout and any(c.startswith("mv") for c in calls), r.stdout
    assert (tmp_path / "bin" / "x_DONE").read_text() == "x"


@pytest.mark.parametrize("kill_children, rc", [(True, "gone"), (False, "alive")])
def test_children_of_a_killed_function_count(tmp_path, kill_children, rc):
    """A bash function dies at once, but the stat it started may be the process that hangs."""
    only_parent = "" if kill_children else ONLY_PARENT
    r, _, _ = hang(tmp_path, only_parent + f"f () {{ sleep 25 > /dev/null 2>&1 & echo $! > {tmp_path}/child; wait; }}\n"
                   f"run_to 1 f; c=$(cat {tmp_path}/child); _alive $c && echo child alive || echo child gone\n"
                   '[ "$ALIVE" = " $c" ] && echo reported; [ -z "$ALIVE" ] && echo nothing reported', killable=True)
    assert f"child {rc}" in r.stdout and ("nothing reported" in r.stdout) is kill_children, r.stdout


def test_a_process_that_dies_within_the_wait_is_a_stall(tmp_path):
    """kill -9 may take effect late: the wait decides, not the moment of the kill."""
    late = 'kill () { [ "$1" = -9 ] || { builtin kill "$@"; return; }; (sleep 2; builtin kill -9 $2) > /dev/null 2>&1 & }\n'
    (tmp_path / "STALL1").write_text("x")
    body = f"{late}_same_size () {{ :; }}\nstage {tmp_path}/STALL1 {tmp_path}/bin; echo NEXT rc=$?"
    r, calls, _ = hang(tmp_path, body, killable=True, KILL_WAIT="8")
    assert r.returncode == 0 and "NEXT rc=0" in r.stdout and len(calls) == 1, r.stdout


def test_the_waits_are_60_s_and_4_h():
    r = sh('echo "$KILL_WAIT $HANG_WAIT $END_MARGIN $HOLD_END $STOP_FILE"', KILL_WAIT="", HANG_WAIT="", HOLD_END="", STOP_FILE="")
    assert r.stdout.split() == ["60", "14400", "600", "120", "/home/kaushim07/photometry_mcmc_env/logs/STOP_shape_grind"]


@pytest.mark.parametrize("left, rc", [(15050, 6), (15190, 0)])
def test_an_access_needs_time_for_its_limit_the_kill_the_4_h_wait_and_the_stop(left, rc):
    """The real waits: 60 + 60 + 14400 + 600 = 15120 s for an access with a 60 s limit (70 s margin for a slow start)."""
    r = sh("must 60 true; echo NEXT", KILL_WAIT="60", HANG_WAIT="14400", SLURM_JOB_END_TIME=str(int(time.time()) + left))
    assert r.returncode == rc and ("NEXT" in r.stdout) is (rc == 0), r.stdout + r.stderr


# seconds of worst-case work before the last access, and the limit of that access
WORK = {"submit_engine_gate.sh": ("GATE", 2 * 10800 + 3 * 1800, 300), "submit_crater_check.sh": ("CRATER", 3600, 1800),
        "grind_v3/grind_v3.sh": ("SLICE", 13698 * 2.09, 10800 + 3600),      # slowest slice of Dec 27 x icq1024/icq0256, then a batch
        "grind_v3/finalize_v3.sh": ("FINALIZE", 9000, 300), "grind_v3/common_list.sh": ("COMMON", 300, 300),
        "grind_v3/cubes_v3.sh": ("CUBES", 3600 + 3 * 3600, 3600), "grind_v3/results_v3.sh": ("RESULTS", 1200, 7200)}


@pytest.mark.parametrize("script", WORK)
def test_the_job_times_fit_with_the_4_h_wait(script):
    """Worst-case work, one full 4 h wait on the way, then a last access that needs its limit, the kill, 4 h and 600 s."""
    text = (ROOT / "scripts/submit" / script).read_text()
    step, work, last = WORK[script]
    hang = int(CFG["HANG_WAIT"])
    assert hang == 14400 and int(CFG[f"TIME_{step}"].split(":")[0]) * 3600 >= work + hang + last + 60 + hang + 600
    limits = [int(x) for x in re.findall(r"(?:once |LIM=)(\d+)", text)]
    assert not limits or max(limits) <= max(work, last)


def test_a_grind_batch_starts_only_if_it_can_finish():
    text = (ROOT / "scripts/submit/grind_v3/grind_v3.sh").read_text()
    trace, copy = (int(re.search(rf"{k}=(\d+)", text)[1]) for k in ("TRACE_S", "COPY_S"))
    assert (trace, copy) == (10800, 3600) and trace > 5170 * 1.5  # slowest icq0256 batch, Dec 27
    loop = text[text.index("for ((b = 0;"):]                      # before every batch: STOP file, time, first access
    assert loop.index("check_stop") < loop.index("time_left $((TRACE_S + COPY_S)) ||") < loop.index("stage $RAWS")


# ---- the process survives the kill: wait 4 h, then hold the job ------------------------------------
def test_a_slow_stall_is_waited_for_and_then_retried(tmp_path):
    """kill -9 has no effect, the process ends by itself after 9 s, within HANG_WAIT: a stall, not a hang."""
    (tmp_path / "STALL1").write_text("content")
    (tmp_path / "out").mkdir()
    t = time.monotonic()
    r, calls, cancelled = hang(tmp_path, f"_same_size () {{ :; }}\nstage {tmp_path}/STALL1 {tmp_path}/out; echo NEXT rc=$?",
                               HANG_S="9", HANG_WAIT="40")
    assert r.returncode == 0 and "NEXT rc=0" in r.stdout and "STOP" not in r.stdout, r.stdout
    assert time.monotonic() - t > 8.5 and (tmp_path / "out" / "STALL1").read_text() == "content"
    assert len(calls) == 1 and stalls(tmp_path) == ["slow", "first"]
    assert cancelled == "" and not (tmp_path / "STOP").exists()


def test_a_real_hang_holds_the_job_until_the_process_is_gone(tmp_path):
    t = time.monotonic()
    r, calls, cancelled = hang(tmp_path, f"(sleep 11; ls {tmp_path} > {tmp_path}/at11; cat {tmp_path}/cancelled >> {tmp_path}/at11) > /dev/null 2>&1 &\n"
                               "stage /x/HANG /x; echo NEXT", HANG_S="17", HOLD_END="120")
    assert r.returncode == 7 and "NEXT" not in r.stdout and len(calls) == 1, r.stdout
    assert time.monotonic() - t > 16.5                            # not before the process ended
    out = r.stdout
    assert out.index("STOP on ") < out.index("HOLDING this job") < out.index("the hung process is gone: leaving")
    at11 = (tmp_path / "at11").read_text()                          # STOP file and cancelling come before the hold
    assert "STOP\n" in at11 and CANCELLED in at11 and cancelled == CANCELLED
    stop = (tmp_path / "STOP").read_text()
    assert "job 7" in stop and "/x/HANG" in stop and "still alive" in stop


def test_the_hold_ends_when_the_job_time_is_nearly_up(tmp_path):
    t = time.monotonic()
    r, _, _ = hang(tmp_path, "stage /x/HANG /x; echo NEXT", HANG_S="40", HOLD_END="890",
                   SLURM_JOB_END_TIME=str(int(time.time()) + 905))
    assert r.returncode == 7 and "HOLDING" in r.stdout and "STILL ALIVE: leaving now" in r.stdout, r.stdout
    assert 13 < time.monotonic() - t < 35


def test_a_running_job_is_never_cancelled(tmp_path):
    r, _, cancelled = hang(tmp_path, "squeue () { printf '7 RUNNING shape_grind\\n11 RUNNING shape_grind\\n13 COMPLETING shape_grind\\n'; }\n"
                           "stage /x/HANG /x")
    assert r.returncode == 7 and cancelled == "" and "no pending job" in r.stdout
    used = [ln.strip() for f in SUBMIT_FILES for ln in f.read_text().splitlines()
            if "scancel" in ln and not ln.startswith("#")]
    assert len(used) == 1 and "scancel --state=PENDING $ids" in used[0], used


# ---- the STOP file --------------------------------------------------------------------------------
@pytest.mark.parametrize("second", ["stage {t}/b {t}/out", "put {t}/b {t}/out/b", "sha {t}/b; echo $SHA > {t}/out/b",
                                    "must 60 cp {t}/b {t}/out/b", "once 60 cp {t}/b {t}/out/b"])
def test_the_stop_file_ends_a_running_job_before_the_next_copy(tmp_path, second):
    for n in ("a", "b"):
        (tmp_path / n).write_text(n)
    (tmp_path / "out").mkdir()
    r, calls, cancelled = hang(tmp_path, f"put {tmp_path}/a {tmp_path}/out/a\necho 'job 8: why' > $STOP_FILE\n"
                               + second.replace("{t}", str(tmp_path)) + "\necho NEXT", killable=True)
    assert r.returncode == 9 and "NEXT" not in r.stdout and "job 8: why" in r.stdout, r.stdout
    assert [p.name for p in (tmp_path / "out").iterdir()] == ["a"]                   # a complete, b not begun
    assert cancelled == "" and (tmp_path / "STOP").read_text() == "job 8: why\n"


def test_the_stop_file_is_seen_after_a_stall_instead_of_a_retry(tmp_path):
    (tmp_path / "STALL1").write_text("x")
    r, calls, _ = hang(tmp_path, f"(sleep 3; echo y > $STOP_FILE) &\nstage {tmp_path}/STALL1 {tmp_path}/bin; echo NEXT",
                       HANG_S="9", HANG_WAIT="40")
    assert r.returncode == 9 and "NEXT" not in r.stdout and len(calls) == 1 and stalls(tmp_path) == ["slow", "first"], r.stdout


@pytest.mark.parametrize("script", JOB_SCRIPTS)
def test_no_job_starts_while_the_stop_file_exists(tmp_path, script):
    """The whole job script, with real arguments; hostname and squeue would allow the node."""
    (tmp_path / "STOP").write_text("why\n")
    (tmp_path / "f").write_text("I01\n")
    for name, body in (("hostname", "echo c020"), ("squeue", "echo c020"), ("mkdir", f"echo mkdir >> {tmp_path}/touched")):
        (tmp_path / name).write_text(f"#!/bin/bash\n{body}\n")
        (tmp_path / name).chmod(0o755)
    f = str(tmp_path / "f")
    args = {"submit_engine_gate.sh": ["--checkout", str(ROOT), "n", "survey", f], "grind_v3/grind_v3.sh": ["--checkout", str(ROOT), f, f, "c"],
            "submit_crater_check.sh": ["--checkout", str(ROOT), "/x", "/x", "/x/o", "survey"]}.get(script, ["--checkout", str(ROOT), "c"])
    r = subprocess.run(["bash", str(ROOT / "scripts/submit" / script), *args], capture_output=True, text=True, timeout=60,
                       env={**os.environ, "PATH": f"{tmp_path}:{os.environ['PATH']}", "GRIND_NODES": "", "SLURM_JOB_ID": "7",
                            "STOP_FILE": str(tmp_path / "STOP")})
    assert r.returncode == 9 and "nothing was read" in r.stderr and not (tmp_path / "touched").exists(), r.stdout + r.stderr


def test_nothing_is_submitted_while_the_stop_file_exists(tmp_path):
    (tmp_path / "STOP").write_text("why\n")
    for name in ("sbatch", "squeue"):
        (tmp_path / name).write_text(f"#!/bin/bash\necho {name} >> {tmp_path}/called\n")
        (tmp_path / name).chmod(0o755)
    r = subprocess.run(["bash", str(ROOT / "scripts/submit/submit_allowed.sh"), "j.sh"], capture_output=True, text=True, timeout=60,
                       env={**os.environ, "PATH": f"{tmp_path}:{os.environ['PATH']}", "STOP_FILE": str(tmp_path / "STOP")})
    assert r.returncode == 9 and "why" in r.stderr and not (tmp_path / "called").exists()


def test_no_script_removes_the_stop_file():
    """Only the user does. It is written in one place, by appending."""
    lines = [ln for f in SUBMIT_FILES for ln in f.read_text().splitlines()
             if re.search(r"STOP_FILE|STOP_shape_grind", ln) and not ln.lstrip().startswith("#")]
    assert not [ln for ln in lines if re.search(r"\b(rm|mv|unlink)\b|[^>]> ?\"?\$\{?STOP_FILE", ln)]
    assert len([ln for ln in lines if '>> "$STOP_FILE"' in ln]) == 1


def test_a_stop_file_that_cannot_be_written_is_reported(tmp_path):
    r, _, cancelled = hang(tmp_path, "stage /x/HANG /x", STOP_FILE=str(tmp_path / "missing" / "STOP"))
    assert r.returncode == 7 and "CANNOT WRITE" in r.stdout and cancelled == CANCELLED


def test_the_tracer_and_the_checks_are_not_retried(tmp_path):
    r, calls, cancelled = hang(tmp_path, "once 60 cp /x/HANG /x; echo NEXT", killable=True)
    assert r.returncode == 7 and "NEXT" not in r.stdout and len(calls) == 1 and cancelled == CANCELLED


@pytest.mark.parametrize("left, rc", [(600, 6), (800, 0)])
def test_the_job_stops_itself_before_slurm_does(tmp_path, left, rc):
    """An access starts only if limit + kill time + hang wait + 600 s are left (here 60 + 1 + 1 + 600 s)."""
    r, _, cancelled = hang(tmp_path, f"must 60 touch {tmp_path}/touched; echo NEXT",
                           SLURM_JOB_END_TIME=str(int(time.time()) + left))
    assert r.returncode == rc and (tmp_path / "touched").exists() is (rc == 0) and cancelled == ""


ONLY_PARENT = 'kill () { [ "$1" = -9 ] && set -- -9 $2; builtin kill "$@"; }\n'      # kill -9 spares the children


def test_an_unkillable_stat_stops_the_job(tmp_path):
    """stat runs as a child of _same_size: the function dies, the child hangs on."""
    (tmp_path / "HANG").write_text("x")
    r, calls, _ = hang(tmp_path, f"{ONLY_PARENT}cp () {{ command cat $1 > $2; }}\n"
                       f"stage {tmp_path}/HANG {tmp_path}/bin; echo NEXT", killable=True)
    assert r.returncode == 7 and "NEXT" not in r.stdout and "still alive" in r.stdout, r.stdout
    assert len(calls) == 1 and calls[0].startswith("stat"), calls


def test_a_hanging_file_test_stops_the_job(tmp_path):
    """`[ -e file ]` is a stat inside bash itself: must() runs it in a killable child."""
    r, _, _ = hang(tmp_path, "test () { exec sleep 20 > /dev/null 2>&1; }\nmust 60 test -s /x/IMG; echo NEXT")
    assert r.returncode == 7 and "NEXT" not in r.stdout and "/x/IMG" in r.stdout


def test_stop_message_is_not_swallowed_by_a_redirect(tmp_path):
    r, _, _ = hang(tmp_path, f"must 60 cp /x/HANG /x > {tmp_path}/file; echo NEXT")
    assert r.returncode == 7 and "STOP" in r.stdout and (tmp_path / "file").read_text() == ""


def test_only_a_job_of_this_grind_cancels_others(tmp_path):
    """e.g. the test suite run inside a SLURM job, or a script started by hand."""
    r, _, cancelled = hang(tmp_path, "stage /x/HANG /x; echo NEXT", job="9")
    assert r.returncode == 7 and cancelled == "" and "nothing cancelled" in r.stdout


def test_a_failing_squeue_is_reported(tmp_path):
    r, _, cancelled = hang(tmp_path, "squeue () { return 1; }\nstage /x/HANG /x; echo NEXT")
    assert r.returncode == 7 and cancelled == "" and "SQUEUE FAILED" in r.stdout


def test_ordinary_copy_errors_are_still_retried(tmp_path):
    src, n = tmp_path / "a", tmp_path / "n"
    src.write_text("one")
    bad_twice = f'cp () {{ echo >> {n}; [ $(wc -l < {n}) -gt 2 ] && cat "$1" > "$2" || echo xxxx > "$2"; }}\n'
    r = sh(f"{bad_twice}put {src} {tmp_path / 'b'}")
    assert r.returncode == 0 and r.stdout.count("copy retry") == 2 and (tmp_path / "b").read_text() == "one"
    n.unlink()
    r = sh(f"{bad_twice}mkdir {tmp_path / 'd'}; stage {src} {tmp_path / 'd'}")
    assert r.returncode == 0 and r.stdout.count("stage retry") == 2
    r = sh(f"stage {tmp_path / 'absent'} {tmp_path / 'd'}; echo rc=$?")
    assert "rc=1" in r.stdout and r.stdout.count("stage retry") == 4


@pytest.mark.parametrize("script", JOB_SCRIPTS)
def test_job_scripts_have_the_comment_that_lets_exit_7_cancel_them_and_no_requeue(script):
    assert "\n#SBATCH --comment=shape_grind --no-requeue\n" in (ROOT / "scripts" / "submit" / script).read_text()


@pytest.mark.parametrize("script", JOB_SCRIPTS)
def test_job_scripts_touch_scratch_only_through_the_guarded_helpers(script):
    """No bare file command or [ -e ] on a path variable that points to /scratch, no `timeout`
    (it waits for a process that cannot be killed)."""
    text = (ROOT / "scripts" / "submit" / script).read_text()
    scratch = r'"?\$\{?([A-Z]+_ROOT|R|V|F|LG|C|RAWS|G|RAW|OUT|ref|p|f)\b'
    if script == "submit_engine_gate.sh":
        scratch = r'"?\$\{?(DATA_ROOT|GEOMETRY_ROOT|R|RAWS|ref|p)\b'                         # RAW, G, O are node-local / home there
    elif script == "grind_v3/grind_v3.sh":
        scratch = r'"?\$\{?([A-Z]+_ROOT|V|F|LG|RAWS)\b'
    for ln in text.splitlines():
        if ln.lstrip().startswith("#"):
            continue
        assert "timeout " not in ln, ln
        for cmd in (r"\[ (! )?-[a-z] ", r"(?<!must 60 )\b(mkdir -p|cp|mv|ls|stat|rm -f) ", r">> ?"):
            assert not re.search(cmd + scratch, ln), ln


@pytest.mark.parametrize("script", JOB_SCRIPTS)
def test_every_wait_in_the_job_scripts_ends_in_exit_7(script):
    """run_to only returns 124; must() stops the job. The tracer and the checks have a limit too."""
    code = [ln for ln in (ROOT / "scripts" / "submit" / script).read_text().splitlines()
            if not ln.lstrip().startswith("#")]
    assert not [ln for ln in code if "run_to" in ln]
    bare = [ln for ln in code if "python -u" in ln and "once " not in ln]
    if script == "grind_v3/grind_v3.sh":
        assert len(bare) == 1 and bare[0].startswith("trace () { exec python -u")
        assert [ln for ln in code if "once $TRACE_S trace $lst" in ln]
    elif script == "grind_v3/cubes_v3.sh":                        # reads node-local copies only
        stage = next(i for i, ln in enumerate(code) if "stage $V/$PHASE/${id}_geometry.parquet $L/stage || exit 4" in ln)
        build = next(i for i, ln in enumerate(code) if "build_golden_from_geometry.py" in ln)
        assert not bare and stage < build and "--stage-dir $L/stage" in "".join(code[stage:])
    else:
        assert not bare


def test_run_to_is_used_only_where_a_timeout_may_be_survived():
    """In must() itself and for squeue/scancel, after the decision to stop."""
    used = [ln.strip() for ln in COMMON.read_text().splitlines() if "run_to " in ln and not ln.startswith("#")]
    assert len(used) == 5 and used[0].startswith("run_to () {") and used[4].startswith("once () {")
    assert used[3].startswith("_need_time") and "|| return $r" in used[3]                    # in must()
    assert "run_to 60 squeue" in used[1] and "run_to 60 scancel" in used[2]


def test_put_and_stage_have_no_unlimited_file_access():
    """cp, mv, rm, mkdir and [ -e ] only behind must() (local temporary files excepted)."""
    text = COMMON.read_text()
    body = text[text.index("\nput () {"):text.index("\n# preflight")]
    lines = [ln for ln in body.splitlines() if not ln.startswith(("#", "_same_size"))]
    bare = re.compile(r'(?<!must 60 )(?<!must 240 )(?<!must 300 )\b(cp|mv|rm|mkdir|stat|test) -?|\[ (! )?-[a-z] "\$[dst12]"')
    assert len(lines) > 12 and not [ln for ln in lines if bare.search(re.sub(r'echo "[^"]*"|\s#.*', "", ln))]


@pytest.mark.slow
@pytest.mark.skipif(not (Path.home() / "miniforge3/etc/profile.d/conda.sh").exists(), reason="needs conda")
def test_grind_script_end_to_end_with_a_stub_tracer(tmp_path):
    """Gate refusal, wrong commit, resume, foreign file, silent failure, unreadable kernel, ..."""
    r = subprocess.run(["bash", str(ROOT / "tests" / "grind_v3_smoke.sh"), str(ROOT)], capture_output=True,
                       text=True, timeout=900, env={**os.environ, "TMPDIR": str(tmp_path)})
    assert r.returncode == 0 and " checks, 0 failed" in r.stdout, r.stdout + r.stderr


# ---- finalize_v3.py on a small synthetic product -------------------------------------------------
def _product(root: Path, shape: str, n: int = 6, **override) -> tuple[Path, list[str]]:
    """n images; the last one has no geometry (no FC2 pointing)."""
    import json

    import pyarrow as pa
    import pyarrow.parquet as pq

    from photometry_etl.etl.geometry_engine import KNOWN_SHAPE_POLE_PAIRS

    dsk = f"dawn_vesta_grv_{shape}_v1.bds"
    sha = next(k for k, v in KNOWN_SHAPE_POLE_PAIRS.items() if v["dsk"] == dsk)
    v, ids = root / "v3", [f"FC21B000000{k}_11224000000F1B" for k in range(n)]
    (v / "survey").mkdir(parents=True)
    (v / "logs").mkdir()
    (v / "logs" / "failures_slice_0_1.txt").write_text(f"/x/{ids[-1]}.IMG,{ids[-1]}: no FC2 pointing for this image\n")
    for i in ids[:-1]:
        meta = {"image_id": i, "status": "PASS", "code_commit": "abc1234", "kernel_fingerprint": "f",
                "metakernel_sha256": "m", "kernels": [f"/k/{dsk}"], "surface_method": "DSK/UNPRIORITIZED",
                "shape_pole_pair": {"dsk": dsk, "dsk_sha256": sha}, "sample_axis": "col0_minus_x",
                "sample_axis_source": "phase_table", "phase": "survey", "time_rule": "t", "metakernel": "mk",
                **override}
        t = pa.table({"iof": [0.1]}).replace_schema_metadata({"vesta_geometry_orientation": json.dumps(meta)})
        pq.write_table(t, v / "survey" / f"{i}_geometry.parquet")
        (v / "survey" / f"{i}_orientation.json").write_text(json.dumps(meta))
    return v, ids


def _finalize(tmp_path: Path, v: Path, ids: list[str], shape: str) -> subprocess.CompletedProcess:
    import sys

    (tmp_path / "all.txt").write_text("\n".join(ids) + "\n")
    (tmp_path / "used.txt").write_text("")
    (tmp_path / "crater.txt").write_text("\n".join(ids[:2]) + "\n")
    (tmp_path / "unc.csv").write_text(f"phase,image_id\nsurvey,{ids[-1]}\n")
    (tmp_path / "ref.csv").write_text("image_id,status\n" + "".join(
        f"{i},{'FLAGGED' if i == ids[0] else 'PASS'}\n" for i in ids[:-1]))
    code = ("import socket, runpy, sys; socket.gethostname = lambda: 'test'; "
            "sys.argv = sys.argv[1:]; runpy.run_path(sys.argv[0], run_name='__main__')")
    return subprocess.run(
        [sys.executable, "-c", code, str(ROOT / "scripts/submit/grind_v3/finalize_v3.py"), "--v3", str(v),
         "--shape", shape, "--expect-commit", "abc1234", "--all-ids", str(tmp_path / "all.txt"),
         "--used-before", str(tmp_path / "used.txt"), "--uncovered", str(tmp_path / "unc.csv"),
         "--crater-list", str(tmp_path / "crater.txt"), "--reference-manifest", str(tmp_path / "ref.csv"),
         "--out", str(tmp_path / "out")], capture_output=True, text=True, timeout=120)


def test_finalize_accepts_a_good_product_and_lists_status_changes(tmp_path):
    v, ids = _product(tmp_path, "icq0512")
    r = _finalize(tmp_path, v, ids, "icq0512")
    assert r.returncode == 0 and "PROBLEMS: none" in r.stdout, r.stdout + r.stderr
    assert (tmp_path / "out" / "status_changes_vs_reference.csv").read_text().splitlines()[1:] == [
        f"{ids[0]},FLAGGED,PASS"]
    second = tmp_path / "b"
    second.mkdir()
    before = (v / "orientation_manifest.csv").read_bytes()         # a second run must not rewrite it
    assert _finalize(second, v, ids, "icq0512").returncode == 1
    assert (v / "orientation_manifest.csv").read_bytes() == before


def test_finalize_lists_and_ignores_leftover_tmp_files(tmp_path):
    """A copy of a killed job is never a finished image and not a problem either; it stays where it is."""
    import json

    v, ids = _product(tmp_path, "icq0512")
    left = v / "survey" / f"{ids[-1]}_geometry.parquet.tmp.77"    # of the image without geometry
    left.write_text("half")
    r = _finalize(tmp_path, v, ids, "icq0512")
    assert r.returncode == 0 and "PROBLEMS: none" in r.stdout, r.stdout + r.stderr
    s = json.loads((tmp_path / "out" / "finalize.json").read_text())
    assert s["leftover_tmp_files"] == [left.name] and s["n_parquet"] == 5 and s["n_missing"] == 1
    assert left.read_text() == "half"


@pytest.mark.parametrize("breakage, message", [
    ("wrong shape", "loaded DSKs"), ("renamed DSK", "DSK by sha256"), ("lost image", "without geometry"),
    ("stray file", "stray"), ("other commit", "code_commit"), ("status in one file only", "mismatch"),
])
def test_finalize_reports_a_broken_product(tmp_path, breakage, message):
    from photometry_etl.etl.geometry_engine import KNOWN_SHAPE_POLE_PAIRS

    sha256 = next(k for k, p in KNOWN_SHAPE_POLE_PAIRS.items() if "icq0256" in p["dsk"])
    over = {"renamed DSK": {"shape_pole_pair": {"dsk": "dawn_vesta_grv_icq0512_v1.bds", "dsk_sha256": sha256}},
            "other commit": {"code_commit": "zzz"}}.get(breakage, {})
    v, ids = _product(tmp_path, "icq0256" if breakage == "wrong shape" else "icq0512", **over)
    first = v / "survey" / f"{ids[3]}_orientation.json"
    if breakage == "lost image":
        first.unlink()
        (v / "survey" / f"{ids[3]}_geometry.parquet").unlink()
    elif breakage == "stray file":
        (v / "survey" / "x.txt").write_text("")
    elif breakage == "status in one file only":
        first.write_text(first.read_text().replace('"PASS"', '"FLAGGED"'))
    r = _finalize(tmp_path, v, ids, "icq0512")
    assert r.returncode == 3 and message in r.stdout.split("PROBLEMS:")[1], r.stdout + r.stderr


def _manifest(root: Path, shape: str, status: dict[str, str]) -> None:
    d = root / f"grv221108_{shape}_v3"
    d.mkdir(parents=True)
    (d / "orientation_manifest.csv").write_text(
        "image_id,status\n" + "".join(f"{k},{v}\n" for k, v in status.items()))


def test_common_pass_keeps_the_icq0256_images(tmp_path, capsys):
    _manifest(tmp_path, "icq0256", {"A": "PASS", "B": "PASS", "C": "FLAGGED"})
    _manifest(tmp_path, "icq0512", {"A": "PASS", "B": "PASS", "C": "PASS"})   # one gained: left out
    _manifest(tmp_path, "icq1024", {"A": "PASS", "B": "PASS", "C": "FLAGGED"})
    out = tmp_path / "x" / "common.csv"
    args = ["--geometry-root", str(tmp_path), "--expect-n", "2", "--out", str(out)]
    assert cp.main(args) == 0
    assert out.read_text() == "image_id,status\nA,PASS\nB,PASS\n"
    assert "not in all three: ['C']" in capsys.readouterr().out
    assert cp.main(args) == 1                                      # never overwritten
    check = args[:4] + ["--check"]
    assert cp.main(check + [str(out)]) == 0
    own = tmp_path / "grv221108_icq0512_v3" / "orientation_manifest.csv"   # has C as well
    assert cp.main(check + [str(own)]) == 3
    assert cp.main(["--geometry-root", str(tmp_path), "--out", str(tmp_path / "y")]) == 3   # not 1,097
    assert not (tmp_path / "y").exists()


def test_common_pass_stops_if_a_256_image_is_lost(tmp_path):
    _manifest(tmp_path, "icq0256", {"A": "PASS", "B": "PASS"})
    _manifest(tmp_path, "icq0512", {"A": "PASS", "B": "PASS"})
    _manifest(tmp_path, "icq1024", {"A": "PASS", "B": "FLAGGED"})
    out = tmp_path / "common.csv"
    assert cp.main(["--geometry-root", str(tmp_path), "--out", str(out)]) == 3 and not out.exists()


# ---- a product belongs to one run (grind_v3.sh --run) -------------------------------------------------
GRIND = ROOT / "scripts/submit/grind_v3/grind_v3.sh"


def claim(tmp_path, run: str, job: str = "5") -> subprocess.CompletedProcess:
    text = GRIND.read_text()
    block = text[text.index('if [ -n "$RUN" ]; then'):text.index("must 60 mkdir -p $F ")]
    (tmp_path / "golden").mkdir(exist_ok=True)
    return sh(f"V={tmp_path}/v; GOLDEN_ROOT={tmp_path}/golden; PHASE=survey; RUN={run}\n{block}\necho GO", "icq1024", SLURM_JOB_ID=job)


def test_the_first_slice_makes_the_product_and_only_its_run_may_add_to_it(tmp_path):
    for job in ("5", "6"):
        r = claim(tmp_path, "run_a", job)
        assert r.returncode == 0 and "GO" in r.stdout, r.stdout + r.stderr
    r = claim(tmp_path, "run_b")
    assert r.returncode == 1 and "never mixed" in r.stdout and "GO" not in r.stdout
    assert (tmp_path / "v/run_id").read_text() == "run_a\n" and sorted(p.name for p in tmp_path.iterdir()) == ["golden", "v"]


def test_a_product_without_run_id_or_with_cubes_is_refused(tmp_path):
    (tmp_path / "v").mkdir()
    assert claim(tmp_path, "run_a").returncode == 1 and not list((tmp_path / "v").iterdir())
    (tmp_path / "v").rmdir()
    (tmp_path / "golden").mkdir(exist_ok=True)
    (tmp_path / "golden/survey_binned_icq1024_i70_e70_grv221108_v3_nocut.parquet").write_text("")
    r = claim(tmp_path, "run_a")
    assert r.returncode == 1 and "no overwrite" in r.stdout and not (tmp_path / "v").exists()


def test_two_first_slices_at_once_make_one_product(tmp_path):
    """The other slice creates the product between this one's look and its rename."""
    text = GRIND.read_text()
    block = text[text.index('if [ -n "$RUN" ]; then'):text.index("must 60 mkdir -p $F ")]
    (tmp_path / "golden").mkdir()
    race = f'mkdir () {{ command mkdir "$@"; command mkdir -p {tmp_path}/v; echo run_a > {tmp_path}/v/run_id; }}'
    r = sh(f"V={tmp_path}/v; GOLDEN_ROOT={tmp_path}/golden; PHASE=survey; RUN=run_a\n{race}\n{block}\necho GO", "icq1024", SLURM_JOB_ID="5")
    assert r.returncode == 0 and "GO" in r.stdout, r.stdout + r.stderr
    assert sorted(p.name for p in tmp_path.iterdir()) == ["golden", "v"] and [p.name for p in (tmp_path / "v").iterdir()] == ["run_id"]


# ---- small things a mutation test found unguarded ------------------------------------------------------
def test_one_worker_per_core():
    text = GRIND.read_text()
    assert "N=${SLURM_CPUS_PER_TASK:-8}" in text and "--workers $N " in text and not re.search(r"--workers \d", text)


def test_the_crater_check_reads_its_images_from_a_file(tmp_path):
    line = next(x for x in (ROOT / "scripts/submit/submit_crater_check.sh").read_text().splitlines() if 'IDS="$*"' in x)
    (tmp_path / "ids").write_text("# comment\nA\nB\n")
    (tmp_path / "none").write_text("# comment\n")

    def ids(arg):
        return subprocess.run(["bash", "-uc", f"set -- {arg}\n{line}\necho $IDS"], capture_output=True, text=True)

    assert ids(f"@{tmp_path}/ids").stdout == "A B\n" and ids("C D").stdout == "C D\n"
    assert ids(f"@{tmp_path}/none").returncode == 1


def test_cubes_stop_if_the_common_list_check_fails():
    text = (ROOT / "scripts/submit/grind_v3/cubes_v3.sh").read_text()
    line = re.search(r"^\[ \$PHASE != survey \] .*\\\n.*$", text, re.M)[0]
    for shape, rc, want in (("icq1024", 3, 1), ("icq1024", 0, 0), ("icq0256", 3, 0)):
        r = subprocess.run(["bash", "-uc", f"must () {{ return {rc}; }}; PHASE=survey; SHAPE={shape}; GEOMETRY_ROOT=g; IMGS=i\n{line}\nexit 0"],
                           capture_output=True, text=True)
        assert r.returncode == want, r.stdout + r.stderr
