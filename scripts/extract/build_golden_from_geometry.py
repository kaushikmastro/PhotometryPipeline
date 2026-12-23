"""Build a golden (i, e, alpha) cube straight from per-image geometry parquets.

Reproduces the v2 golden cubes (``*_iqr_v2_provisional*.parquet``) that were first built by
the untracked ``~/grind_v2/golden_v2_staged.sh`` + ``build_golden_v2.py`` pair, without the
intermediate silver parquet:

1. Images: every row of the orientation-recheck CSV (``--orientation-csv``) whose
   ``status`` column is ``PASS``; read from ``<geometry-dir>/<image_id>_geometry.parquet``
   in CSV order. A PASS image whose parquet is absent or unreadable is a hard error unless
   ``--allow-missing`` is given (then it is skipped and listed in the metadata).
2. Silver cuts: ``incidence < 80 AND emission < 80``, a finite positive I/F
   (``isfinite(iof) AND iof > 0``, always applied: zero, negative, NaN, infinite and NULL
   I/F never enter a cube), plus the dark-pixel cut ``iof > MIN_IOF_COS * cos(incidence)``
   (``--min-iof-cos``, default 0.0156, the silver layer's value; ``0`` turns the dark cut
   off, leaving ``iof > 0``). ``isfinite`` is needed because DuckDB orders NaN above every
   number, so ``NaN > 0`` is true.
3. Optional Li-style cut (``--li-cut-iof X --li-cut-min-incidence Y``): drop pixels with
   ``iof < X`` only where ``incidence > Y``.
4. Golden cuts: ``incidence < --incidence``, ``emission < --emission``, the spherical
   triangle filter, 5-degree banker's-rounded bins, >= 10 px and a defined std per bin --
   all taken from ``binning_cubes.py`` so the binning definition lives in one place.

The output has the 13 v2 columns, ordered by (alpha_grid, i_grid, e_grid). The build
parameters, input directory, image count, git commit and the SHA-256 of the image list and
orientation CSV are written into the parquet key-value metadata under ``golden_build`` (JSON):

    import json, pyarrow.parquet as pq
    json.loads(pq.read_schema(path).metadata[b"golden_build"])

Lustre: some geometry parquets have hung on read on /scratch. ``--stage-dir`` (e.g.
``$SLURM_TMPDIR/stage``) copies each input to node-local disk first with a per-file
watchdog and retry passes, so a hung file never blocks the build; without it, files are
read in place.

Example (the v2 i<60 cube):

    sbatch scripts/extract/submit_build_golden_from_geometry.sh \\
        --geometry-dir data/geometry/gaskell_dsk256_110825_v2/survey \\
        --orientation-csv data/geometry/gaskell_dsk256_110825_v2/orientation_recheck_1eda8de.csv \\
        --incidence 60 --emission 60 \\
        --output data/golden/survey_binned_gaskell_dsk256_110825_i60_e60_iqr_v2.parquet

Compute node only (refuses to run on the login node).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

import duckdb
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import binning_cubes as bc  # noqa: E402  (sibling script: binning definition lives there)

# Silver-layer cuts (disk_resolved_survey_gaskell_dsk256_110825.py).
SILVER_MAX_INCIDENCE = 80.0
SILVER_MAX_EMISSION = 80.0
DEFAULT_MIN_IOF_COS = 0.0156
# Always applied, whatever the dark cut. isfinite: in DuckDB NaN > x is TRUE for every x.
POSITIVE_IOF_SQL = "isfinite(iof) AND iof > 0"

COLUMNS = [
    "alpha_grid", "i_grid", "e_grid", "mean_incidence", "mean_emission", "mean_phase",
    "mean_iof", "std_iof", "q25_iof", "q75_iof", "iqr_iof", "median_iof", "n_pixels",
]
METADATA_KEY = "golden_build"


# ---------------------------------------------------------------------------
# Pure helpers (unit-tested)
# ---------------------------------------------------------------------------


def select_images(orientation_csv: Path, status: str = "PASS") -> list[str]:
    """Image ids with the given orientation status, in CSV order."""
    side = pd.read_csv(orientation_csv)
    missing_cols = {"image_id", "status"} - set(side.columns)
    if missing_cols:
        raise ValueError(f"{orientation_csv} lacks column(s) {sorted(missing_cols)}")
    return side.loc[side["status"] == status, "image_id"].astype(str).tolist()


def pixel_filter_sql(
    incidence_max: float,
    emission_max: float,
    min_iof_cos: float = DEFAULT_MIN_IOF_COS,
    li_cut_iof: float | None = None,
    li_cut_min_incidence: float | None = None,
) -> str:
    """WHERE clause: silver cuts, finite iof > 0, optional dark/Li cuts, golden domain,
    triangle filter."""
    if min_iof_cos < 0:
        raise ValueError("min_iof_cos must be >= 0 (0 leaves only iof > 0)")
    if (li_cut_iof is None) != (li_cut_min_incidence is None):
        raise ValueError("li_cut_iof and li_cut_min_incidence must be given together")
    clauses = [f"incidence < {SILVER_MAX_INCIDENCE:g} AND emission < {SILVER_MAX_EMISSION:g}",
               POSITIVE_IOF_SQL]
    if min_iof_cos > 0:
        clauses.append(f"iof > {min_iof_cos!r} * COS(RADIANS(incidence))")
    if li_cut_iof is not None:
        clauses.append(f"NOT (incidence > {li_cut_min_incidence!r} AND iof < {li_cut_iof!r})")
    clauses.append(f"incidence < {incidence_max:g} AND emission < {emission_max:g}")
    clauses.append(
        "phase >= ABS(incidence - emission) "
        f"AND phase <= (incidence + emission) + {bc.TRIANGLE_TOL_DEG}"
    )
    return "\n      AND ".join(clauses)


def build_sql(files: list[str], where: str, bin_deg: float = bc.DEFAULT_BIN_DEG,
              min_count: int = bc.DEFAULT_MIN_COUNT) -> str:
    rnd = bc.bankers_round_expr
    return f"""
    SELECT
        {rnd('phase', bin_deg)} AS alpha_grid,
        {rnd('incidence', bin_deg)} AS i_grid,
        {rnd('emission', bin_deg)} AS e_grid,
        AVG(incidence) AS mean_incidence, AVG(emission) AS mean_emission, AVG(phase) AS mean_phase,
        AVG(iof) AS mean_iof, STDDEV_SAMP(iof) AS std_iof,
        QUANTILE_CONT(iof, 0.25) AS q25_iof, QUANTILE_CONT(iof, 0.75) AS q75_iof,
        QUANTILE_CONT(iof, 0.75) - QUANTILE_CONT(iof, 0.25) AS iqr_iof, MEDIAN(iof) AS median_iof,
        COUNT(*) AS n_pixels
    FROM read_parquet({files!r})
    WHERE {where}
    GROUP BY 1, 2, 3
    HAVING COUNT(*) >= {min_count} AND STDDEV_SAMP(iof) IS NOT NULL
    ORDER BY 1, 2, 3
    """


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_ids(ids: list[str]) -> str:
    return hashlib.sha256("\n".join(sorted(ids)).encode()).hexdigest()


def git_state(repo_dir: Path, paths: list[str] | None = None) -> dict:
    """HEAD commit and whether ``paths`` (relative to ``repo_dir``; default: this script and
    binning_cubes.py) have uncommitted changes."""
    def run(*cmd: str) -> str | None:
        try:
            r = subprocess.run(["git", "-C", str(repo_dir), *cmd], capture_output=True,
                               text=True, timeout=30)
            return r.stdout.strip() if r.returncode == 0 else None
        except (OSError, subprocess.TimeoutExpired):
            return None

    commit = run("rev-parse", "HEAD")
    if paths is None:
        paths = [Path(__file__).name, "binning_cubes.py"]
    script_dirty = run("status", "--porcelain", "--", *paths)
    return {"git_commit": commit,
            "git_script_dirty": None if script_dirty is None else bool(script_dirty)}


# ---------------------------------------------------------------------------
# Staging: node-local copies with a watchdog (Lustre reads can hang indefinitely)
# ---------------------------------------------------------------------------


def _stage_one(src: Path, dst: Path, timeout_s: float) -> bool:
    if dst.exists() and dst.stat().st_size > 0:
        return True
    part = dst.with_name(dst.name + ".part")
    proc = subprocess.Popen(["cp", str(src), str(part)], stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL)
    deadline = time.monotonic() + timeout_s
    while proc.poll() is None and time.monotonic() < deadline:
        time.sleep(0.5)
    if proc.poll() is None:
        proc.kill()  # never wait(): a cp stuck in D state would block us too
        part.unlink(missing_ok=True)
        return False
    if proc.returncode != 0:
        part.unlink(missing_ok=True)
        return False
    part.replace(dst)
    return True


def stage_files(srcs: list[Path], stage_dir: Path, timeout_s: float = 60.0,
                passes: int = 3, workers: int = 8, pause_s: float = 60.0) -> dict[Path, Path]:
    """Copy srcs into stage_dir; returns {src: staged path} for the ones that succeeded."""
    stage_dir.mkdir(parents=True, exist_ok=True)
    done: dict[Path, Path] = {}
    todo = list(srcs)
    for p in range(1, passes + 1):
        with ThreadPoolExecutor(max_workers=workers) as ex:
            ok = list(ex.map(lambda s: _stage_one(s, stage_dir / s.name, timeout_s), todo))
        done.update({s: stage_dir / s.name for s, k in zip(todo, ok, strict=True) if k})
        todo = [s for s, k in zip(todo, ok, strict=True) if not k]
        print(f"  staging pass {p}: ok {sum(ok)}, not staged {len(todo)}", flush=True)
        if not todo:
            break
        if p < passes:
            time.sleep(pause_s)
    return done


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description="Build a golden (i, e, alpha) cube from per-image geometry parquets.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--geometry-dir", required=True, type=Path,
                   help="Directory of <image_id>_geometry.parquet files")
    p.add_argument("--orientation-csv", required=True, type=Path,
                   help="Orientation-recheck CSV with image_id and status columns")
    p.add_argument("--status", default="PASS", help="Orientation status to keep")
    p.add_argument("--output", required=True, type=Path, help="Output parquet path")
    p.add_argument("--incidence", type=float, default=50.0, help="Incidence upper bound (deg, exclusive)")
    p.add_argument("--emission", type=float, default=50.0, help="Emission upper bound (deg, exclusive)")
    p.add_argument("--min-iof-cos", type=float, default=DEFAULT_MIN_IOF_COS,
                   help="Dark-pixel cut: keep iof > MIN_IOF_COS*cos(incidence); 0 turns it "
                        "off (finite iof > 0 is always required)")
    p.add_argument("--li-cut-iof", type=float, default=None,
                   help="Li-style cut: drop iof < this value where incidence > --li-cut-min-incidence")
    p.add_argument("--li-cut-min-incidence", type=float, default=None,
                   help="Incidence (deg) above which --li-cut-iof applies")
    p.add_argument("--bin-size", type=float, default=bc.DEFAULT_BIN_DEG)
    p.add_argument("--min-count", type=int, default=bc.DEFAULT_MIN_COUNT)
    p.add_argument("--stage-dir", type=Path, default=None,
                   help="Copy inputs to this node-local dir first (per-file watchdog)")
    p.add_argument("--stage-timeout", type=float, default=60.0, help="Seconds per file copy")
    p.add_argument("--stage-passes", type=int, default=3)
    p.add_argument("--allow-missing", action="store_true",
                   help="Skip PASS images that are absent/unstageable instead of failing")
    p.add_argument("--threads", type=int, default=None)
    p.add_argument("--memory", default=None)
    p.add_argument("--overwrite", action="store_true", help="Replace an existing output")
    p.add_argument("--allow-login-node", action="store_true",
                   help="Bypass the login-node guard (tests only)")
    args = p.parse_args(argv)
    if (args.li_cut_iof is None) != (args.li_cut_min_incidence is None):
        p.error("--li-cut-iof and --li-cut-min-incidence must be given together")
    if args.min_iof_cos < 0:
        p.error("--min-iof-cos must be >= 0")
    return args


def main(argv=None) -> int:
    args = parse_args(argv)
    if not args.allow_login_node:
        bc.guard_against_login_node()

    geometry_dir = args.geometry_dir.resolve()
    csv_path = args.orientation_csv.resolve()
    output = args.output.resolve()
    if output.exists() and not args.overwrite:
        print(f"Output exists, not overwritten (use --overwrite): {output}", file=sys.stderr)
        return 3

    ids = select_images(csv_path, args.status)
    srcs = {i: geometry_dir / f"{i}_geometry.parquet" for i in ids}
    print(f"orientation {args.status}: {len(ids)} images ({csv_path})", flush=True)

    readable: dict[str, Path] = {}
    if args.stage_dir is not None:
        staged = stage_files(list(srcs.values()), args.stage_dir.resolve(),
                             args.stage_timeout, args.stage_passes)
        readable = {i: staged[s] for i, s in srcs.items() if s in staged}
    else:
        readable = {i: s for i, s in srcs.items() if s.exists()}
    missing = [i for i in ids if i not in readable]
    if missing:
        print(f"{len(missing)} {args.status} image(s) missing/unreadable: {missing[:10]}"
              f"{' ...' if len(missing) > 10 else ''}", file=sys.stderr)
        if not args.allow_missing:
            return 2
    used = [i for i in ids if i in readable]
    if not used:
        print("No input images.", file=sys.stderr)
        return 2

    if args.li_cut_min_incidence is not None and args.li_cut_min_incidence >= min(
            args.incidence, SILVER_MAX_INCIDENCE):
        print(f"NOTE: Li cut applies only at incidence > {args.li_cut_min_incidence:g}, but the "
              f"domain is incidence < {min(args.incidence, SILVER_MAX_INCIDENCE):g}: it cannot "
              "remove any pixel.", flush=True)

    where = pixel_filter_sql(args.incidence, args.emission, args.min_iof_cos,
                             args.li_cut_iof, args.li_cut_min_incidence)
    sql = build_sql([str(readable[i]) for i in used], where, args.bin_size, args.min_count)

    meta = {
        "builder": "scripts/extract/build_golden_from_geometry.py",
        **git_state(Path(__file__).resolve().parent),
        "built_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "input_dir": str(geometry_dir),
        "orientation_csv": str(csv_path),
        "orientation_csv_sha256": sha256_file(csv_path),
        "orientation_status": args.status,
        "n_images": len(used),
        "image_ids_sha256": sha256_ids(used),
        "missing_images": missing,
        "incidence_max": args.incidence,
        "emission_max": args.emission,
        "silver_incidence_max": SILVER_MAX_INCIDENCE,
        "silver_emission_max": SILVER_MAX_EMISSION,
        "min_iof_cos": args.min_iof_cos,
        "require_finite_positive_iof": True,
        "li_cut_iof": args.li_cut_iof,
        "li_cut_min_incidence": args.li_cut_min_incidence,
        "bin_deg": args.bin_size,
        "min_count": args.min_count,
        "triangle_tol_deg": bc.TRIANGLE_TOL_DEG,
        "where": " ".join(where.split()),
        "duckdb_version": duckdb.__version__,
    }

    threads, memory = bc.detect_resources(args)
    con = duckdb.connect()
    con.execute(f"SET threads={threads}; SET memory_limit='{memory}'")
    if args.stage_dir is not None:
        tmp = args.stage_dir.resolve() / "duck_tmp"
        tmp.mkdir(exist_ok=True)
        con.execute(f"SET temp_directory='{tmp.as_posix()}'")

    kv = json.dumps(meta).replace("'", "''")
    output.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    # DuckDB locks the file it writes; NFS/Lustre (/home, /scratch) can refuse the lock,
    # so write to local temp first, then copy into place via a .tmp + rename.
    local_dir = (args.stage_dir.resolve() if args.stage_dir is not None
                 else Path(tempfile.mkdtemp(prefix="golden_build_")))
    local_dir.mkdir(parents=True, exist_ok=True)
    local_out = local_dir / output.name
    local_out.unlink(missing_ok=True)
    con.execute(f"COPY ({sql}) TO '{local_out.as_posix()}' "
                f"(FORMAT PARQUET, KV_METADATA {{{METADATA_KEY}: '{kv}'}})")
    s = con.execute(f"""SELECT COUNT(*), SUM(n_pixels), MIN(alpha_grid), MAX(alpha_grid)
                        FROM read_parquet('{local_out.as_posix()}')""").fetchone()
    tmp_out = output.with_name(output.name + ".tmp")
    shutil.copyfile(local_out, tmp_out)
    if output.exists() and args.overwrite:
        output.unlink()
    tmp_out.replace(output)
    local_out.unlink()
    if args.stage_dir is None:
        local_dir.rmdir()

    print(f"wrote {output}\n  images {len(used)}  bins {s[0]}  pixels {s[1]:,}  "
          f"alpha_grid {s[2]:g}-{s[3]:g}  ({time.time() - t0:.0f} s)\n  cuts: {meta['where']}",
          flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
