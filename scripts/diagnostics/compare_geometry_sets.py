"""Old vs new geometry on the same images: cube sizes and per-pixel change of i and e.

For each region i, e < X (X = 50/60/70/80) and the given image list:
  * cubes: bins and summed n_pixels of the old and new golden cubes (built beforehand with
    build_golden_from_geometry.py, identical settings);
  * pixels: the per-pixel golden selection of build_golden_from_geometry.pixel_filter_sql
    (same --min-iof-cos); selected_pixels_old/new count it only over the compared pixels
    (present in both parquets with finite i, e in both), so they can be slightly below the
    cubes' pixel sums, which are the totals per set;
  * change: |i_new - i_old| and |e_new - e_old| over the pixels (same image, row, column)
    that pass the region selection in the old OR the new geometry and have finite i, e in
    both; median and p90 (deg).
No fit. Writes <output>.json and prints a table.

    python scripts/diagnostics/compare_geometry_sets.py --old-dir <v2 dir> --new-dir <new dir> \\
        --images <list.csv> --cube-old 50=<p> ... --cube-new 50=<p> ... --min-iof-cos 0 --output <json>

Compute node only (rule 4 in CLAUDE.md).
"""
from __future__ import annotations

import argparse
import json
import socket
import sys
from pathlib import Path

import duckdb
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "extract"))
import build_golden_from_geometry as bg  # noqa: E402

REGIONS = (50, 60, 70, 80)


def read_ids(path: Path) -> list[str]:
    lines = [ln for ln in path.read_text().splitlines() if ln.strip() and not ln.startswith("#")]
    if lines and lines[0].startswith("image_id"):
        lines = lines[1:]
    return [ln.split(",")[0].strip() for ln in lines]


def pixel_change(con, old: Path, new: Path, where: str) -> tuple[np.ndarray, np.ndarray, int, int]:
    q = f"""
    WITH o AS (SELECT pixel_y, pixel_x, incidence AS i, emission AS e,
                      COALESCE({where}, FALSE) AS sel FROM read_parquet('{old}')),
         n AS (SELECT pixel_y, pixel_x, incidence AS i, emission AS e,
                      COALESCE({where}, FALSE) AS sel FROM read_parquet('{new}'))
    SELECT ABS(n.i - o.i) AS di, ABS(n.e - o.e) AS de, o.sel AS so, n.sel AS sn
    FROM o JOIN n USING (pixel_y, pixel_x)
    WHERE (o.sel OR n.sel) AND isfinite(o.i) AND isfinite(n.i) AND isfinite(o.e) AND isfinite(n.e)
    """
    r = con.execute(q).fetchnumpy()
    return (r["di"].astype(np.float32), r["de"].astype(np.float32),
            int(r["so"].sum()), int(r["sn"].sum()))


def cube_size(con, path: Path) -> dict:
    n, s = con.execute(f"SELECT COUNT(*), SUM(n_pixels) FROM read_parquet('{path}')").fetchone()
    return {"bins": int(n), "pixels": int(s or 0), "path": str(path)}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--old-dir", type=Path, required=True)
    p.add_argument("--new-dir", type=Path, required=True)
    p.add_argument("--images", type=Path, required=True)
    p.add_argument("--cube-old", action="append", default=[], help="X=<cube path>")
    p.add_argument("--cube-new", action="append", default=[], help="X=<cube path>")
    p.add_argument("--min-iof-cos", type=float, default=0.0)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args(argv)
    if socket.gethostname().startswith("login"):
        sys.exit("compute node only (CLAUDE.md rule 4)")
    if a.output.exists():
        sys.exit(f"{a.output} exists (no overwrite)")
    ids = read_ids(a.images)
    cubes = {k: dict(s.split("=", 1) for s in v) for k, v in (("old", a.cube_old), ("new", a.cube_new))}
    con = duckdb.connect()
    out = {"images": len(ids), "image_ids": ids, "min_iof_cos": a.min_iof_cos,
           "old_dir": str(a.old_dir), "new_dir": str(a.new_dir), "regions": {}}
    for x in REGIONS:
        where = bg.pixel_filter_sql(x, x, min_iof_cos=a.min_iof_cos)
        di, de, n_old, n_new = [], [], 0, 0
        for iid in ids:
            d1, d2, so, sn = pixel_change(con, a.old_dir / f"{iid}_geometry.parquet",
                                          a.new_dir / f"{iid}_geometry.parquet", where)
            di.append(d1); de.append(d2); n_old += so; n_new += sn
        di, de = np.concatenate(di), np.concatenate(de)
        reg = {"selected_pixels_old": n_old, "selected_pixels_new": n_new, "compared_pixels": int(len(di)),
               "di_median": float(np.median(di)), "di_p90": float(np.percentile(di, 90)),
               "de_median": float(np.median(de)), "de_p90": float(np.percentile(de, 90))}
        for k in ("old", "new"):
            if str(x) in cubes[k]:
                reg[f"cube_{k}"] = cube_size(con, Path(cubes[k][str(x)]))
        out["regions"][f"i,e<{x}"] = reg
        print(f"i,e<{x}: " + ", ".join(f"{k}={v}" for k, v in reg.items()), flush=True)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(out, indent=1))
    print(f"\n{'region':8s} {'bins old':>8s} {'bins new':>8s} {'px old':>12s} {'px new':>12s} "
          f"{'|di| med':>8s} {'|di| p90':>8s} {'|de| med':>8s} {'|de| p90':>8s}")
    for name, r in out["regions"].items():
        co, cn = r.get("cube_old", {}), r.get("cube_new", {})
        print(f"{name:8s} {co.get('bins', '-'):>8} {cn.get('bins', '-'):>8} {co.get('pixels', '-'):>12} "
              f"{cn.get('pixels', '-'):>12} {r['di_median']:8.2f} {r['di_p90']:8.2f} {r['de_median']:8.2f} {r['de_p90']:8.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
