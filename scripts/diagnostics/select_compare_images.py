"""Pick a fixed, spread-out set of Survey images for an old-vs-new geometry comparison.

Candidates: images with orientation status PASS in the v2 recheck CSV that have a grv221108
FC2 CK epoch the engine accepts (not in the uncovered list) and are not in an --exclude
file (none by default; the Dec 2026 run excluded the 20 registration-gate images). Per version letter a quota is drawn by greedy farthest-point
sampling in (date, phase angle, sub-spacecraft longitude) space, normalised to [0, 1] each
(longitude on the circle), starting from a seeded random image. Deterministic for a seed.

    python scripts/diagnostics/select_compare_images.py --output <list.csv> [--seed 20261225]

Compute node only (rule 4 in CLAUDE.md); reads only small CSVs.
"""
from __future__ import annotations

import argparse
import socket
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
DATA = Path("/scratch/kaushim07/vesta_data")
DEFAULT_QUOTAS = {"B": 29, "C": 9, "D": 6, "F": 6}


def features(df: pd.DataFrame) -> np.ndarray:
    """(n, 4) unit-scaled features: date, phase, cos/sin(lon) / 2 (circle of diameter 1)."""
    def unit(x):
        x = np.asarray(x, float)
        span = x.max() - x.min()
        return (x - x.min()) / span if span > 0 else np.zeros_like(x)
    lon = np.deg2rad(df["subsc_lon_deg"].to_numpy(float))
    return np.column_stack([unit(df["et"]), unit(df["phase_deg"]), 0.5 * np.cos(lon), 0.5 * np.sin(lon)])


def farthest_point(x: np.ndarray, k: int, rng: np.random.Generator) -> list[int]:
    if k >= len(x):
        return list(range(len(x)))
    chosen = [int(rng.integers(len(x)))]
    d = np.linalg.norm(x - x[chosen[0]], axis=1)
    while len(chosen) < k:
        j = int(np.argmax(d))
        chosen.append(j)
        d = np.minimum(d, np.linalg.norm(x - x[j], axis=1))
    return chosen


def select(catalog: pd.DataFrame, quotas: dict, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    parts = []
    for letter in sorted(quotas):
        sub = catalog[catalog.version_letter == letter].sort_values("image_id").reset_index(drop=True)
        idx = farthest_point(features(sub), quotas[letter], rng)
        parts.append(sub.iloc[sorted(idx)])
    return pd.concat(parts).sort_values("et").reset_index(drop=True)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--catalog", type=Path, default=REPO / "outputs/pole_check/catalog.csv")
    p.add_argument("--orientation-csv", type=Path,
                   default=DATA / "geometry/gaskell_dsk256_110825_v2/orientation_recheck_1eda8de.csv")
    p.add_argument("--uncovered", type=Path, default=REPO / "outputs/direction_test/fc2_ck_uncovered_engine_rule.csv")
    p.add_argument("--exclude", type=Path, action="append", default=[],
                   help="file with image ids in its first column (# comments) to leave out")
    p.add_argument("--seed", type=int, default=20261225)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args(argv)
    if socket.gethostname().startswith("login"):
        sys.exit("compute node only (CLAUDE.md rule 4)")
    if a.output.exists():
        sys.exit(f"{a.output} exists (no overwrite)")
    cat = pd.read_csv(a.catalog)
    ori = pd.read_csv(a.orientation_csv)
    passed = set(ori.loc[ori.status == "PASS", "image_id"])
    unc = set(pd.read_csv(a.uncovered, comment="#")["image_id"])
    excl = set()
    for f in a.exclude:
        excl |= {ln.split(",")[0].strip() for ln in f.read_text().splitlines() if ln.strip() and not ln.startswith("#")}
    cand = cat[cat.image_id.isin(passed) & ~cat.image_id.isin(unc) & ~cat.image_id.isin(excl)]
    print(f"catalog {len(cat)}, PASS {len(passed)}, candidates {len(cand)} "
          f"(uncovered {len(unc & set(cat.image_id))}, excluded {len(excl & set(cat.image_id))})")
    sel = select(cand, DEFAULT_QUOTAS, a.seed)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with a.output.open("w") as fh:
        fh.write(f"# {len(sel)} Survey images, select_compare_images.py seed {a.seed}, quotas {DEFAULT_QUOTAS}; "
                 f"candidates = v2 orientation PASS, FC2 CK covered, not in {[str(f) for f in a.exclude]}\n")
        sel[["image_id", "version_letter", "doy", "utc", "phase_deg", "subsc_lon_deg", "subsc_lat_deg",
             "with_limb"]].to_csv(fh, index=False)
    print(sel.groupby("version_letter").size().to_dict())
    print(sel[["doy", "phase_deg", "subsc_lon_deg"]].describe().loc[["min", "50%", "max"]].to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
