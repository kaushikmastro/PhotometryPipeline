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
