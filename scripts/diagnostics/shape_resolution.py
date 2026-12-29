"""Helpers of the shape-resolution test (scripts/submit/shape_resolution/, CLAUDE.md).

times  <run_geometry log ...>: seconds per image (engine log: "Computing geometry" ->
       "Saved geometry table"), per log: n, min, median, mean, max.
check  the same image list in every shape directory: parquet + sidecar present, orientation
       PASS, parquet metadata == sidecar, one code commit / kernel fingerprint / metakernel /
       DSK per shape, kernel lists that differ between shapes only in the DSK, same epoch and
       column direction per image. Writes <output-dir>/common_pass.csv, orientation.csv and
       provenance.json (never over existing files). Exit 3 if anything fails.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import statistics
import sys
from datetime import datetime
from pathlib import Path

META_KEY = b"vesta_geometry_orientation"
PER_SHAPE = ("code_commit", "kernel_fingerprint", "metakernel_sha256", "kernels", "shape_pole_pair",
             "surface_method", "sample_axis", "sample_axis_source", "time_rule", "phase")
PER_IMAGE = ("et", "et_label", "ck_snap_s", "sample_axis", "sample_axis_source", "time_rule",
             "surface_method", "phase")          # must agree between shapes, image by image
LINE = re.compile(r"^(\S+ \S+) - INFO - (?:Computing geometry for image: |Saved geometry table: \S*/)"
                  r"(FC21B\w+?F1[A-Z])(?:_geometry\.parquet|\s*$)")


def image_seconds(text: str) -> dict[str, float]:
    t: dict[str, list[datetime]] = {}
    for line in text.splitlines():
        if m := LINE.match(line):
            t.setdefault(m[2], []).append(datetime.strptime(m[1], "%Y-%m-%d %H:%M:%S,%f"))
    return {i: (v[1] - v[0]).total_seconds() for i, v in t.items() if len(v) == 2}


def read_ids(path: Path) -> list[str]:
    rows = [r for r in path.read_text().splitlines() if r.strip() and not r.startswith("#")]
    return [r["image_id"] for r in csv.DictReader(rows)]


def check_shapes(ids: list[str], metas: dict[str, dict[str, dict]]) -> list[str]:
    """Problems (empty = fine). metas: shape -> image id -> orientation metadata."""
    bad = []
    if len(set(ids)) != len(ids):
        bad.append("duplicate image ids in the list")
    prov: dict[str, dict] = {}
    for q, m in metas.items():
        if sorted(m) != sorted(ids):
            bad.append(f"icq{q}: images differ from the list")
        bad += [f"icq{q} {i}: orientation {o.get('status')}" for i, o in m.items() if o.get("status") != "PASS"]
        bad += [f"icq{q} {i}: metadata is of {o.get('image_id')}" for i, o in m.items() if o.get("image_id") != i]
        for k in PER_SHAPE:
            vals = {json.dumps(o.get(k), sort_keys=True) for o in m.values()}
            if len(vals) != 1 or "null" in vals:
                bad.append(f"icq{q}: {len(vals)} values of {k} (or missing)")
        prov[q] = next(iter(m.values()), {})
        want = f"dawn_vesta_grv_icq{q}_v1.bds"
        if (prov[q].get("shape_pole_pair") or {}).get("dsk") != want:
            bad.append(f"icq{q}: DSK is {(prov[q].get('shape_pole_pair') or {}).get('dsk')}, not {want}")
    if len({p.get("kernel_fingerprint") for p in prov.values()}) != len(prov):
        bad.append("two shapes share a kernel fingerprint")
    q0 = next(iter(metas))
    for q in metas:
        rest = [[k for k in (prov[x].get("kernels") or []) if not k.endswith(".bds")] for x in (q0, q)]
        if rest[0] != rest[1] or len(prov[q].get("kernels") or []) != len(rest[1]) + 1:
            bad.append(f"icq{q}: non-DSK kernels differ from icq{q0}")
        if (prov[q].get("shape_pole_pair") or {}).get("pck_sha256") != \
                (prov[q0].get("shape_pole_pair") or {}).get("pck_sha256"):
            bad.append(f"icq{q}: pole file differs from icq{q0}")
        for i in set(metas[q]) & set(metas[q0]):
            d = [k for k in PER_IMAGE if metas[q][i].get(k) != metas[q0][i].get(k)]
            if d:
                bad.append(f"icq{q} {i}: {d} differ from icq{q0}")
    return bad


def cmd_check(a) -> int:
    import pyarrow.parquet as pq

    ids = read_ids(a.list)
    outs = [a.output_dir / n for n in ("common_pass.csv", "orientation.csv", "provenance.json")]
    if any(p.exists() for p in outs):
        print("output exists (no overwrite)", file=sys.stderr)
        return 1
    metas, bad, rows = {}, [], []
    for s in a.shape:
        q, d = s.split("=", 1)
        metas[q] = {}
        for i in ids:
            p, j = Path(d) / f"{i}_geometry.parquet", Path(d) / f"{i}_orientation.json"
            if not (p.is_file() and j.is_file()):
                bad.append(f"icq{q} {i}: missing file")
                continue
            f = pq.ParquetFile(p)
            o = json.loads(f.schema_arrow.metadata[META_KEY])
            if o != json.loads(j.read_text()):
                bad.append(f"icq{q} {i}: parquet metadata != sidecar")
            metas[q][i] = o
            rows.append({"shape": q, "image_id": i, "rows": f.metadata.num_rows,
                         **{k: o.get(k) for k in ("status", "corr_asis", "corr_xflip", "iou_asis", "iou_xflip",
                                                  "code_commit", "kernel_fingerprint", "et")}})
    bad += check_shapes(ids, metas)
    with open(outs[1], "x", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    outs[2].write_text(json.dumps({q: {**{k: next(iter(m.values())).get(k) for k in PER_SHAPE},
                                       "metakernel": next(iter(m.values())).get("metakernel")}
                                   for q, m in metas.items()} | {"problems": bad}, indent=1))
    for q, m in metas.items():
        n = sum(o.get("status") == "PASS" for o in m.values())
        print(f"icq{q}: {n}/{len(ids)} orientation PASS, commit {next(iter(m.values())).get('code_commit')}")
    if bad:
        print("CHECK FAILED:\n  " + "\n  ".join(bad))
        return 3
    outs[0].write_text("image_id,status\n" + "".join(f"{i},PASS\n" for i in ids))
    print(f"CHECK PASS: {len(ids)} images in {len(metas)} shapes; {outs[0]}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("times")
    t.add_argument("logs", nargs="+", type=Path)
    c = sub.add_parser("check")
    c.add_argument("--list", type=Path, required=True)
    c.add_argument("--output-dir", type=Path, required=True)
    c.add_argument("--shape", action="append", required=True, help="<0256|0512|1024>=<geometry dir>")
    a = ap.parse_args(argv)
    if a.cmd == "check":
        return cmd_check(a)
    for p in a.logs:
        s = list(image_seconds(p.read_text()).values())
        if s:
            print(f"{p.name}: {len(s)} images, s/image min {min(s):.0f} median {statistics.median(s):.0f} "
                  f"mean {statistics.mean(s):.0f} max {max(s):.0f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
