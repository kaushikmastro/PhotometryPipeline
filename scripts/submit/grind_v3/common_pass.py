"""The images with orientation PASS in all three shapes (icq0256, icq0512, icq1024).

Writes <out>: image_id,status (PASS only), the image list of the icq0512/icq1024 cubes, so every
shape is binned from the same images. Refuses (exit 3, nothing written) unless that set is exactly
the PASS set of the icq0256 v3 product (1,097 images), the images of the existing icq0256 cubes.
--check <list>: write nothing, only confirm that <list> is that set (used by cubes_v3.sh)."""
import argparse
import sys
from pathlib import Path

import pandas as pd

SHAPES = ("icq0256", "icq0512", "icq1024")


def pass_ids(manifest: Path) -> set[str]:
    m = pd.read_csv(manifest)
    if m["image_id"].duplicated().any():
        raise SystemExit(f"{manifest}: duplicated image ids")
    return set(m.loc[m["status"] == "PASS", "image_id"])


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--geometry-root", type=Path, required=True, help="holds grv221108_<shape>_v3/")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--out", type=Path)
    g.add_argument("--check", type=Path)
    p.add_argument("--expect-n", type=int, default=1097, help="PASS images of the icq0256 v3 product")
    a = p.parse_args(argv)
    ids = {s: pass_ids(a.geometry_root / f"grv221108_{s}_v3" / "orientation_manifest.csv") for s in SHAPES}
    common = set.intersection(*ids.values())
    for s in SHAPES:
        print(f"{s}: {len(ids[s])} PASS; not in all three: {sorted(ids[s] - common) or 'none'}")
    print(f"PASS in all three: {len(common)}")
    lost = ids["icq0256"] - common
    if lost:
        print(f"STOP: {len(lost)} icq0256 PASS images are not PASS in all shapes: {sorted(lost)}")
        return 3
    if len(common) != a.expect_n:
        print(f"STOP: {len(common)} images, expected {a.expect_n}")
        return 3
    if a.check:
        same = pass_ids(a.check) == common and len(pd.read_csv(a.check)) == len(common)
        print(f"{a.check}: {'is' if same else 'IS NOT'} the common PASS list")
        return 0 if same else 3
    if a.out.exists():
        print(f"STOP: {a.out} exists (no overwrite)")
        return 1
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text("image_id,status\n" + "".join(f"{i},PASS\n" for i in sorted(common)))
    print(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
