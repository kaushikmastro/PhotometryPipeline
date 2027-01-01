"""After a v3 grind of one phase (any DSK of the grv221108 set): orientation manifest, reconciliation (every raw image either has
geometry or a reason), provenance consistency over all parquets and sidecars, and the
fixed-seed pick of 40 PASS images not used in any earlier registration/crater/compare check
(icq0256), or the crater images of an earlier grind (--crater-list). With --shape the loaded DSK
must be that shape's; with --reference-manifest every status change against it is listed.
Exit 3 if something does not add up (see "problems").
Run on a compute node (sbatch). Writes <out>/ (repo outputs/, then copied to scratch)."""
import argparse
import glob
import json
import os
import random
import socket
import sys
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))
from photometry_etl.etl.geometry_engine import KNOWN_SHAPE_POLE_PAIRS, write_orientation_manifest  # noqa: E402

PROV_KEYS = ("code_commit", "kernel_fingerprint", "metakernel_sha256", "kernels", "shape_pole_pair",
             "surface_method", "sample_axis", "sample_axis_source", "phase", "time_rule", "metakernel")

p = argparse.ArgumentParser()
p.add_argument("--v3", type=Path, required=True)
p.add_argument("--phase", default="survey", choices=("survey", "hamo", "lamo"))
p.add_argument("--all-ids", type=Path, required=True)
p.add_argument("--used-before", type=Path, required=True)
p.add_argument("--uncovered", type=Path, required=True, help="CK census list (engine rule)")
p.add_argument("--seed", type=int, default=20261227)
p.add_argument("--n-crater", type=int, default=40)
p.add_argument("--out", type=Path, required=True)
p.add_argument("--shape", default="icq0256", choices=("icq0256", "icq0512", "icq1024"))
p.add_argument("--crater-list", type=Path, help="use these images instead of a new pick")
p.add_argument("--reference-manifest", type=Path, help="orientation manifest to compare with")
p.add_argument("--expect-commit", help="code_commit every image must carry")
a = p.parse_args()
assert "login" not in socket.gethostname(), "compute node only"
a.out.mkdir(parents=True, exist_ok=False)
F = a.v3 / a.phase

if (a.v3 / "orientation_manifest.csv").exists():
    sys.exit(f"{a.v3}/orientation_manifest.csv exists (no overwrite)")
man = write_orientation_manifest(a.v3)
import pandas as pd  # noqa: E402
m = pd.read_csv(man)
all_ids = [l.strip() for l in open(a.all_ids) if l.strip()]
have_pq = {Path(x).name.replace("_geometry.parquet", "") for x in glob.glob(str(F / "*_geometry.parquet"))}
have_js = {Path(x).name.replace("_orientation.json", "") for x in glob.glob(str(F / "*_orientation.json"))}
stray = sorted(set(os.listdir(F)) - {f"{i}_geometry.parquet" for i in have_pq} - {f"{i}_orientation.json" for i in have_js})
left = [f for f in stray if ".tmp." in f]          # copies of killed jobs: listed, ignored, deleted by the user only
stray = [f for f in stray if ".tmp." not in f]

# reasons for images without geometry: the grind's failure logs (last entry per image)
reason = {}
for f in sorted(glob.glob(str(a.v3 / "logs" / "failures_*.txt"))):
    for line in open(f):
        if "," in line:
            path, msg = line.rstrip("\n").split(",", 1)
            reason[Path(path).stem] = msg.strip()
unc = pd.read_csv(a.uncovered, comment="#")
unc_ids = set(unc.loc[unc["phase"] == a.phase, "image_id"])
missing = [i for i in all_ids if i not in have_pq or i not in have_js]
miss_rows = [{"image_id": i, "has_parquet": i in have_pq, "has_sidecar": i in have_js,
              "in_ck_census_uncovered": i in unc_ids, "reason": reason.get(i, "no failure logged")}
             for i in missing]
pd.DataFrame(miss_rows).to_csv(a.out / "images_without_geometry.csv", index=False)

# provenance: every parquet's metadata == its sidecar, and one value set over all images
vals = {k: Counter() for k in PROV_KEYS}
mismatch, nrows = [], {}
for i in sorted(have_pq & have_js):
    md = pq.read_metadata(F / f"{i}_geometry.parquet")
    meta = json.loads(md.metadata[b"vesta_geometry_orientation"])
    side = json.loads((F / f"{i}_orientation.json").read_text())
    nrows[i] = md.num_rows
    if meta.get("image_id") != i or {k: meta.get(k) for k in PROV_KEYS} != {k: side.get(k) for k in PROV_KEYS} \
            or meta.get("status") != side.get("status"):
        mismatch.append(i)
    for k in PROV_KEYS:
        vals[k][json.dumps(meta.get(k), sort_keys=True)] += 1
prov = {k: dict(c) for k, c in vals.items()}

status = m.set_index("image_id")["status"]
pass_ids = sorted(status[status == "PASS"].index)
used = {l.strip() for l in open(a.used_before) if l.strip()}
cand = sorted(set(pass_ids) - used)
if a.crater_list:
    pick = [l.strip() for l in open(a.crater_list) if l.strip()]
else:
    pick = sorted(random.Random(a.seed).sample(cand, a.n_crater))
with open(a.out / (a.crater_list.name if a.crater_list else f"crater_images_{a.n_crater}_seed{a.seed}.txt"), "w") as f:
    f.write("\n".join(pick) + "\n")

problems = []
if stray or mismatch:
    problems.append(f"{len(stray)} stray files, {len(mismatch)} metadata/sidecar mismatches")
if set(m["image_id"]) != have_pq or have_pq != have_js or not have_pq <= set(all_ids):
    problems.append("manifest, parquets, sidecars and raw list do not hold the same images")
problems += [f"{k}: {len(c)} different values" for k, c in prov.items() if len(c) != 1]
dsks = {Path(k["path"] if isinstance(k, dict) else k).name for v in vals["kernels"] for k in json.loads(v)
        if str(k["path"] if isinstance(k, dict) else k).endswith(".bds")}
if dsks != {f"dawn_vesta_grv_{a.shape}_v1.bds"}:
    problems.append(f"loaded DSKs {sorted(dsks)}, expected only {a.shape}")
pair_dsks = {KNOWN_SHAPE_POLE_PAIRS.get((json.loads(v) or {}).get("dsk_sha256"), {}).get("dsk") for v in vals["shape_pole_pair"]}
if pair_dsks != {f"dawn_vesta_grv_{a.shape}_v1.bds"}:      # by content (sha256), not by file name
    problems.append(f"DSK by sha256: {sorted(map(str, pair_dsks))}, expected only {a.shape}")
if set(vals["phase"]) != {json.dumps(a.phase)}:
    problems.append(f"phase {sorted(vals['phase'])}, expected {a.phase}")
if a.expect_commit and set(vals["code_commit"]) != {json.dumps(a.expect_commit)}:
    problems.append(f"code_commit {sorted(vals['code_commit'])}, expected {a.expect_commit}")
if {i for i in missing} != {i for i in all_ids if i in unc_ids}:
    problems.append("the images without geometry are not exactly the ones without an FC2 CK epoch")
if set(pick) - set(pass_ids):
    problems.append(f"crater images without orientation PASS: {sorted(set(pick) - set(pass_ids))}")
changes = []
if a.reference_manifest:
    ref = pd.read_csv(a.reference_manifest).set_index("image_id")["status"]
    changes = [{"image_id": i, "reference": ref.get(i, "absent"), "this": status.get(i, "absent")}
               for i in sorted(set(ref.index) | set(status.index))
               if ref.get(i, "absent") != status.get(i, "absent")]
    pd.DataFrame(changes, columns=["image_id", "reference", "this"]).to_csv(
        a.out / "status_changes_vs_reference.csv", index=False)

summary = {
    "phase": a.phase, "shape": a.shape, "problems": problems, "status_changes_vs_reference": changes,
    "reference_manifest": str(a.reference_manifest), "rows_per_image": nrows,
    "host": socket.gethostname(), "n_raw": len(all_ids), "n_parquet": len(have_pq), "n_sidecar": len(have_js),
    "n_manifest": len(m), "status_counts": m["status"].value_counts().to_dict(),
    "letters_pass": Counter(i[-1] for i in pass_ids), "n_missing": len(missing),
    "missing": miss_rows, "stray_files": stray, "leftover_tmp_files": left, "metadata_sidecar_mismatch": mismatch,
    "provenance_values": prov, "rows_total": int(sum(nrows.values())),
    "crater_pick": {"seed": a.seed, "n_candidates": len(cand), "n_used_before_excluded": len(set(pass_ids) & used),
                    "images": pick},
}
(a.out / "finalize.json").write_text(json.dumps(summary, indent=1, default=str))
print(json.dumps({k: v for k, v in summary.items() if k not in ("missing", "crater_pick", "rows_per_image")}, indent=1, default=str))
print("missing:", json.dumps(miss_rows, indent=1))
print("crater images:", len(pick), "of", len(cand), "candidates" if not a.crater_list else f"(from {a.crater_list})")
print("PROBLEMS:", problems or "none")
sys.exit(3 if problems else 0)
