"""After the v3 Survey grind: orientation manifest, reconciliation (every raw image either has
geometry or a reason), provenance consistency over all parquets and sidecars, and the
fixed-seed pick of 40 PASS images not used in any earlier registration/crater/compare check.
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
from photometry_etl.etl.geometry_engine import write_orientation_manifest  # noqa: E402

PROV_KEYS = ("code_commit", "kernel_fingerprint", "metakernel_sha256", "kernels", "shape_pole_pair",
             "surface_method", "sample_axis", "sample_axis_source", "phase", "time_rule", "metakernel")

p = argparse.ArgumentParser()
p.add_argument("--v3", type=Path, required=True)
p.add_argument("--all-ids", type=Path, required=True)
p.add_argument("--used-before", type=Path, required=True)
p.add_argument("--uncovered", type=Path, required=True, help="CK census list (engine rule)")
p.add_argument("--seed", type=int, default=20261227)
p.add_argument("--n-crater", type=int, default=40)
p.add_argument("--out", type=Path, required=True)
a = p.parse_args()
assert "login" not in socket.gethostname(), "compute node only"
a.out.mkdir(parents=True, exist_ok=False)
F = a.v3 / "survey"

man = write_orientation_manifest(a.v3)
import pandas as pd  # noqa: E402
m = pd.read_csv(man)
all_ids = [l.strip() for l in open(a.all_ids) if l.strip()]
have_pq = {Path(x).name.replace("_geometry.parquet", "") for x in glob.glob(str(F / "*_geometry.parquet"))}
have_js = {Path(x).name.replace("_orientation.json", "") for x in glob.glob(str(F / "*_orientation.json"))}
stray = sorted(set(os.listdir(F)) - {f"{i}_geometry.parquet" for i in have_pq} - {f"{i}_orientation.json" for i in have_js})

# reasons for images without geometry: the grind's failure logs (last entry per image)
reason = {}
for f in sorted(glob.glob(str(a.v3 / "logs" / "failures_*.txt"))):
    for line in open(f):
        if "," in line:
            path, msg = line.rstrip("\n").split(",", 1)
            reason[Path(path).stem] = msg.strip()
unc = pd.read_csv(a.uncovered, comment="#")
unc_ids = set(unc.loc[unc["phase"] == "survey", "image_id"])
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
pick = sorted(random.Random(a.seed).sample(cand, a.n_crater))
with open(a.out / f"crater_images_{a.n_crater}_seed{a.seed}.txt", "w") as f:
    f.write("\n".join(pick) + "\n")

summary = {
    "host": socket.gethostname(), "n_raw": len(all_ids), "n_parquet": len(have_pq), "n_sidecar": len(have_js),
    "n_manifest": len(m), "status_counts": m["status"].value_counts().to_dict(),
    "letters_pass": Counter(i[-1] for i in pass_ids), "n_missing": len(missing),
    "missing": miss_rows, "stray_files": stray, "metadata_sidecar_mismatch": mismatch,
    "provenance_values": prov, "rows_total": int(sum(nrows.values())),
    "crater_pick": {"seed": a.seed, "n_candidates": len(cand), "n_used_before_excluded": len(set(pass_ids) & used),
                    "images": pick},
}
(a.out / "finalize.json").write_text(json.dumps(summary, indent=1, default=str))
print(json.dumps({k: v for k, v in summary.items() if k not in ("missing", "crater_pick")}, indent=1, default=str))
print("missing:", json.dumps(miss_rows, indent=1))
print("crater pick:", len(pick), "of", len(cand))
