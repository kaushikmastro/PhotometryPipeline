"""Shell helpers of the Survey grind scripts (scripts/submit/shape_common.sh) and the common
image list of the three shapes (grind_v3/common_pass.py). No SLURM, no /scratch."""

from __future__ import annotations

import importlib.util
import os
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
                          env={**os.environ, "SHAPE": shape, "W": str(w), "RETRY_SLEEP": "0", **env})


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
    (tmp_path / "kernels").mkdir()
    (tmp_path / "kernels" / MK["icq0512"]).write_text((ROOT / "kernels" / MK["icq0256"]).read_text())
    r = sh("echo REACHED", "icq0512", tmp_path)
    assert r.returncode == 1 and "not the icq0512 DSK" in r.stdout and "REACHED" not in r.stdout


@pytest.mark.parametrize("script", ["submit_engine_gate.sh", "grind_v3/grind_v3.sh",
                                    "grind_v3/finalize_v3.sh", "grind_v3/cubes_v3.sh"])
def test_default_shape_is_icq0256(script):
    text = (ROOT / "scripts" / "submit" / script).read_text()
    assert "SHAPE=icq0256; W=$M" in text and ". $W/scripts/submit/shape_common.sh" in text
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


@pytest.mark.parametrize("nodes, ok", [("$(hostname -s)", True), ("c999", False)])
def test_guard_node_refuses_nodes_outside_the_list(nodes, ok):
    r = sh(f'GRIND_NODES="{nodes}"; guard_node; echo REACHED')
    assert ("REACHED" in r.stdout) is ok and r.returncode == (0 if ok else 8)


@pytest.mark.parametrize("script", ["submit_engine_gate.sh", "submit_crater_check.sh", "grind_v3/grind_v3.sh",
                                    "grind_v3/finalize_v3.sh", "grind_v3/cubes_v3.sh"])
def test_job_scripts_check_the_node_before_touching_scratch(script):
    code = [ln for ln in (ROOT / "scripts" / "submit" / script).read_text().splitlines()
            if ln.strip() and not ln.lstrip().startswith("#")]
    guard = code.index("guard_node")
    assert not any("/scratch" in ln or "mkdir" in ln or "$D" in ln for ln in code[:guard])


# ---- a hanging /scratch access stops the whole job (exit 7) after one try ------------------------
# Every time limit becomes 1 s; squeue/scancel are stubs, so a test can never cancel a real job.
FAST = 'eval "real_$(declare -f run_to)"; run_to () { shift; real_run_to 1 "$@"; }\n'
QUEUE = "7 shape_grind\n8 shape_grind\n9 (null)\n10 other\n11 shape_grind\n"


def hang(tmp_path: Path, body: str, job: str = "7") -> tuple[subprocess.CompletedProcess, list[str], str]:
    """Run body with cp, sha256sum, stat and mv that hang on any argument containing HANG.
    Returns the process, the calls that hung and the job ids given to scancel."""
    b = tmp_path / "bin"
    b.mkdir()
    for c in ("cp", "sha256sum", "stat", "mv"):
        (b / c).write_text(f'#!/bin/bash\ncase "$*" in *HANG*) echo "{c} $*" >> {tmp_path}/calls; '
                           f'exec sleep 20 > /dev/null 2>&1;; esac\nPATH=/usr/bin:/bin exec {c} "$@"\n')
    (tmp_path / "queue").write_text(QUEUE)
    (b / "squeue").write_text(f"#!/bin/bash\ncat {tmp_path}/queue\n")
    (b / "scancel").write_text(f'#!/bin/bash\necho "$@" >> {tmp_path}/cancelled\n')
    for f in b.iterdir():
        f.chmod(0o755)
    (tmp_path / "calls").write_text("")
    r = sh(FAST + body, PATH=f"{b}:{os.environ['PATH']}", SLURM_JOB_ID=job)
    r.stdout += r.stderr                                          # STOP goes to stderr (the job log)
    done = tmp_path / "cancelled"
    return r, (tmp_path / "calls").read_text().splitlines(), done.read_text().strip() if done.exists() else ""


@pytest.mark.parametrize("body, command", [
    ("stage {t}/HANG {t}/out", "cp"),
    ("put {t}/HANG {t}/out/x", "sha256sum"),                      # reading the source
    ("put {t}/ok {t}/out/HANG", "cp"),                            # writing the copy
    ("put {t}/ok {t}/out/HANG2", "sha256sum"),                    # reading an existing target
    ("sha {t}/HANG", "sha256sum"),
    ("preflight {t}/HANG {t}/ok", "sha256sum"),
])
def test_a_hang_stops_the_job_after_one_try(tmp_path, body, command):
    for n in ("ok", "HANG"):
        (tmp_path / n).write_text("x")
    (tmp_path / "out").mkdir()
    (tmp_path / "out" / "HANG2").write_text("x")
    body = 'python () { echo ' + str(tmp_path / "ok") + "; }\n" + body.format(t=tmp_path)
    r, calls, cancelled = hang(tmp_path, f"{body} || true; echo NEXT IMAGE")
    assert r.returncode == 7 and "NEXT IMAGE" not in r.stdout, r.stdout + r.stderr
    assert len(calls) == 1 and calls[0].startswith(command), calls
    stop = [ln for ln in r.stdout.splitlines() if ln.startswith("STOP")]
    assert len(stop) == 1 and "HANG" in stop[0] and "retry 1" not in r.stdout   # the file is named
    assert cancelled == "8 11"                                    # not this job, not other work


def test_a_hanging_stat_stops_the_job(tmp_path):
    (tmp_path / "in").mkdir()
    (tmp_path / "in" / "HANG").write_text("x")
    (tmp_path / "out").mkdir()
    r, calls, _ = hang(tmp_path, f"cp () {{ command cat $1 > $2; }}\nstage {tmp_path}/in/HANG {tmp_path}/out; echo NEXT")
    assert r.returncode == 7 and "NEXT" not in r.stdout and len(calls) == 1 and calls[0].startswith("stat")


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


JOB_SCRIPTS = ["submit_engine_gate.sh", "submit_crater_check.sh", "grind_v3/grind_v3.sh",
               "grind_v3/finalize_v3.sh", "grind_v3/cubes_v3.sh"]


@pytest.mark.parametrize("script", JOB_SCRIPTS)
def test_job_scripts_have_the_comment_that_lets_exit_7_cancel_them_and_no_requeue(script):
    assert "\n#SBATCH --comment=shape_grind --no-requeue\n" in (ROOT / "scripts" / "submit" / script).read_text()


@pytest.mark.parametrize("script", JOB_SCRIPTS)
def test_job_scripts_touch_scratch_only_through_the_guarded_helpers(script):
    """No bare file command or [ -e ] on a path variable that points to /scratch, no `timeout`
    (it waits for a process that cannot be killed)."""
    import re

    text = (ROOT / "scripts" / "submit" / script).read_text()
    scratch = r'"?\$\{?(D|R|V|F|LG|C|RAWS|G|RAW|OUT|ref|p|f)\b'
    if script == "submit_engine_gate.sh":
        scratch = r'"?\$\{?(D|R|ref|p)\b'                         # RAW, G, O are node-local / home there
    elif script == "grind_v3/grind_v3.sh":
        scratch = r'"?\$\{?(D|V|F|LG|RAWS)\b'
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
    bare = [ln for ln in code if "python -u" in ln and "must " not in ln]
    if script == "grind_v3/grind_v3.sh":
        assert len(bare) == 1 and bare[0].startswith("trace () { exec python -u")
        assert [ln for ln in code if " trace $lst" in ln and "must 14400 trace $lst" in ln]
    elif script == "grind_v3/cubes_v3.sh":                        # reads node-local copies only
        stage = next(i for i, ln in enumerate(code) if "stage $V/survey/${id}_geometry.parquet $L/stage || exit 4" in ln)
        assert len(bare) == 1 and stage < code.index(bare[0]) and "--stage-dir $L/stage" in "".join(code[stage:])
    else:
        assert not bare


def test_run_to_is_used_only_where_a_timeout_may_be_survived():
    """In must() itself and for squeue/scancel, after the decision to stop."""
    used = [ln.strip() for ln in COMMON.read_text().splitlines() if "run_to " in ln and not ln.startswith("#")]
    assert len(used) == 4 and used[0].startswith("run_to () {") and used[3].startswith("must () {")
    assert "run_to 60 squeue" in used[1] and "run_to 60 scancel" in used[2]


def test_put_and_stage_have_no_unlimited_file_access():
    """cp, mv, rm, mkdir and [ -e ] only behind must() (local temporary files excepted)."""
    import re

    text = COMMON.read_text()
    body = text[text.index("\nput () {"):text.index("\n# preflight")]
    lines = [ln for ln in body.splitlines() if not ln.startswith(("#", "_same_size"))]
    bare = re.compile(r'(?<!must 60 )(?<!must 240 )(?<!must 300 )\b(cp|mv|rm|mkdir|stat|test) -?|\[ (! )?-[a-z] "\$[dst12]"')
    assert len(lines) > 12 and not [ln for ln in lines if bare.search(re.sub(r'echo "[^"]*"', "", ln))]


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
        (v / "survey" / "x.tmp.1").write_text("")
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
