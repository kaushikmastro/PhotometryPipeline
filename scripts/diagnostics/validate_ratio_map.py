"""Validate the ratio maps of scripts/extract/build_ratio_map.py against the golden cubes.

For each region in the run's metadata:

1. Golden check. The builder's ``..._bins<deg>deg.parquet`` holds the same pixels as the map,
   re-binned with the golden cube's (alpha, i, e) bins. With the golden cube's minimum count
   applied, its bins must equal the ``*_v2_nocut`` cube's: same bin set, identical n_pixels,
   mean_iof equal to float rounding. Bins below the minimum count are listed separately
   (they are present here and dropped from the cube by design). First, the cube's
   ``golden_build`` metadata must show the same inputs as the run (orientation CSV and image
   list hashes, n_images, input dir, no dark/Li cut, bin width, region bounds); min_count is
   taken from it. Any mismatch is printed and the script exits 1.
2. Map summary: rows, pixels, median of the per-(cell, image) mean_ratio (unweighted and
   pixel-weighted), the global ratio sum(iof) / sum(model), NaN/inf counts, pixels excluded
   by the builder, surface coverage (cells, and area via cos(lat)), images per cell.
3. A quick-look PNG per region: per cell, sum(iof) / sum(model) over all images, and the
   number of images per cell. Not for committing.

Prints a report and writes ``<prefix>_validation.json`` next to the maps.

    srun ... python scripts/diagnostics/validate_ratio_map.py \\
        --run-json /scratch/kaushim07/vesta_data/ratio_maps/ratio_map_survey_gaskell_dsk256_110825_v2_cell1deg_run.json \\
        --golden-dir data/golden --png-dir /scratch/kaushim07/vesta_data/ratio_maps/quicklook

Compute node only.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR.parent / "extract"))
import binning_cubes as bc  # noqa: E402
import build_ratio_map as rm  # noqa: E402

KEYS = ["alpha_grid", "i_grid", "e_grid"]


def golden_check(bins: pd.DataFrame, golden: pd.DataFrame, min_count: int) -> dict:
    kept = bins[(bins["n_pixels"] >= min_count) & (bins["n_pixels"] >= 2)]
    small = bins[~bins.index.isin(kept.index)]
    m = golden.merge(kept, on=KEYS, how="outer", indicator=True, suffixes=("_g", "_o"))
    both = m[m["_merge"] == "both"]
    n = both["n_pixels_o"].astype(float)
    std_o = np.sqrt((both["sum_iof2"] - n * both["mean_iof_o"] ** 2) / (n - 1))

    def maxabs(x) -> float:  # no common bin (wrong cube): NaN, not a crash
        return float(np.max(np.abs(x))) if len(x) else float("nan")

    return {
        "matched_bins": len(both),
        "golden_bins": len(golden), "our_bins_all": len(bins), "our_bins_kept": len(kept),
        "bins_only_golden": int((m["_merge"] == "left_only").sum()),
        "bins_only_ours": int((m["_merge"] == "right_only").sum()),
        "n_pixels_mismatch_bins": int((both["n_pixels_g"] != both["n_pixels_o"]).sum()),
        "golden_pixels": int(golden["n_pixels"].sum()),
        "our_pixels_kept_bins": int(kept["n_pixels"].sum()),
        "our_pixels_all_bins": int(bins["n_pixels"].sum()),
        "below_min_count_bins": len(small),
        "below_min_count_pixels": int(small["n_pixels"].sum()),
        "max_rel_diff_mean_iof": maxabs(both["mean_iof_o"] / both["mean_iof_g"] - 1),
        "max_rel_diff_std_iof": maxabs(std_o / both["std_iof"] - 1),
        "pixel_weighted_mean_model_over_iof": float(both["sum_model"].sum() / both["sum_iof"].sum())
        if len(both) else float("nan"),
    }


def provenance_mismatches(run: dict, region, golden_meta: dict) -> list[str]:
    """Differences between the inputs of the golden cube and of the ratio-map run."""
    checks = {
        "orientation_csv_sha256": (golden_meta.get("orientation_csv_sha256"),
                                   run["orientation_csv_sha256"]),
        "image_ids_sha256": (golden_meta.get("image_ids_sha256"), run["image_ids_sha256"]),
        "n_images": (golden_meta.get("n_images"), run["n_images"]),
        "input_dir": (golden_meta.get("input_dir"), run["input_dir"]),
        "min_iof_cos": (golden_meta.get("min_iof_cos"), run["min_iof_cos"]),
        "li_cut_iof": (golden_meta.get("li_cut_iof"), None),
        "bin_deg": (golden_meta.get("bin_deg"), run["bin_deg"]),
        "incidence_max": (golden_meta.get("incidence_max"), region.incidence_max),
        "emission_max": (golden_meta.get("emission_max"), region.emission_max),
    }
    return [f"{k}: golden {g!r} != run {r!r}" for k, (g, r) in checks.items() if g != r]


def weighted_median(x: np.ndarray, w: np.ndarray) -> float:
    o = np.argsort(x)
    c = np.cumsum(w[o])
    return float(x[o][np.searchsorted(c, 0.5 * c[-1])])


def map_summary(df: pd.DataFrame, cell_deg: float) -> tuple[dict, pd.DataFrame]:
    per_cell = df.groupby(["lat", "lon"]).agg(
        n_images=("image_id", "nunique"), n_rows=("image_id", "size"),
        n_pixels=("n_pixels", "sum"), sum_iof=("sum_iof", "sum"),
        sum_model=("sum_model", "sum")).reset_index()
    per_cell["ratio"] = per_cell["sum_iof"] / per_cell["sum_model"]
    nlat, nlon = rm.grid_shape(cell_deg)
    lat_edges = np.deg2rad(per_cell["lat"].to_numpy()[:, None] + np.array([-0.5, 0.5]) * cell_deg)
    cell_area = np.diff(np.sin(lat_edges), axis=1)[:, 0]  # / (4 pi) * 2 pi * cell
    area_frac = float(cell_area.sum() * np.deg2rad(cell_deg) / (4 * np.pi))
    mr = df["mean_ratio"].to_numpy()
    q = np.percentile(per_cell["n_images"], [0, 10, 50, 90, 100])
    out = {
        "rows": len(df), "pixels": int(df["n_pixels"].sum()),
        "images": int(df["image_id"].nunique()),
        "median_mean_ratio_rows": float(np.nanmedian(mr)),
        "pixel_weighted_median_mean_ratio": weighted_median(mr, df["n_pixels"].to_numpy()),
        "global_ratio_sum_iof_over_sum_model": float(df["sum_iof"].sum() / df["sum_model"].sum()),
        "p05_p95_mean_ratio_rows": [float(v) for v in np.nanpercentile(mr, [5, 95])],
        "nan_mean_ratio": int(np.isnan(mr).sum()), "inf_mean_ratio": int(np.isinf(mr).sum()),
        "nan_std_ratio": int(df["std_ratio"].isna().sum()),
        "rows_single_pixel": int((df["n_pixels"] == 1).sum()),
        "inf_std_ratio": int(np.isinf(df["std_ratio"]).sum()),
        "nonfinite_sum_model": int((~np.isfinite(df["sum_model"])).sum()),
        "cells_covered": len(per_cell), "cells_total": nlat * nlon,
        "cell_fraction": len(per_cell) / (nlat * nlon), "area_fraction": area_frac,
        "lat_range": [float(per_cell["lat"].min()), float(per_cell["lat"].max())],
        "images_per_cell_min_p10_median_p90_max": [float(v) for v in q],
    }
    return out, per_cell


def quicklook(per_cell: pd.DataFrame, cell_deg: float, title: str, png: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    nlat, nlon = rm.grid_shape(cell_deg)
    ilat = np.round((per_cell["lat"] + 90) / cell_deg - 0.5).astype(int)
    ilon = np.round(per_cell["lon"] / cell_deg - 0.5).astype(int)
    ratio = np.full((nlat, nlon), np.nan)
    nimg = np.full((nlat, nlon), np.nan)
    ratio[ilat, ilon] = per_cell["ratio"]
    nimg[ilat, ilon] = per_cell["n_images"]
    # diverging: blue <-> red, neutral gray at ratio = 1; symmetric about 1
    div = LinearSegmentedColormap.from_list(
        "div", ["#0e3d7e", "#338ced", "#efefef", "#ec4647", "#9b1c1d"])
    seq = LinearSegmentedColormap.from_list("seq", ["#cce3fd", "#338ced", "#0e3d7e"])
    half = float(np.nanpercentile(np.abs(ratio - 1), 98))
    fig, axes = plt.subplots(2, 1, figsize=(10, 9.5), constrained_layout=True)
    ext = [0, 360, -90, 90]
    for ax, data, cmap, kw, label in (
            (axes[0], ratio, div, {"vmin": 1 - half, "vmax": 1 + half},
             "sum(I/F) / sum(model) per cell, all images"),
            (axes[1], nimg, seq, {"vmin": 1}, "images per cell")):
        ax.add_patch(plt.Rectangle((0, -90), 360, 180, facecolor="white", edgecolor="#c8c8c8",
                                   hatch="////", linewidth=0, zorder=0))
        im = ax.imshow(data, origin="lower", extent=ext, cmap=cmap, aspect="auto",
                       interpolation="nearest", zorder=1, **kw)
        ax.set_xlabel("east longitude (deg, IAU_VESTA)", color="#444")
        ax.set_ylabel("planetocentric latitude (deg)", color="#444")
        ax.set_xticks(range(0, 361, 60))
        ax.set_yticks(range(-90, 91, 30))
        ax.tick_params(colors="#666", labelsize=9)
        for s in ax.spines.values():
            s.set_color("#bbb")
        ax.set_title(label, fontsize=10, color="#222", loc="left")
        fig.colorbar(im, ax=ax, shrink=0.85)
    fig.suptitle(f"{title}   (hatched: no data)", fontsize=11, color="#222")
    fig.savefig(png, dpi=110)
    plt.close(fig)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Validate build_ratio_map.py outputs")
    p.add_argument("--run-json", required=True, type=Path)
    p.add_argument("--golden-dir", required=True, type=Path)
    p.add_argument("--min-count", type=int, default=None,
                   help="Override the golden cube's min_count (default: from its metadata)")
    p.add_argument("--png-dir", type=Path, default=None, help="Write quick-look PNGs here")
    p.add_argument("--allow-login-node", action="store_true")
    args = p.parse_args(argv)
    if not args.allow_login_node:
        bc.guard_against_login_node()

    run = json.loads(args.run_json.read_text())
    regions = [rm.Region(**r) for r in run["regions"]]
    paths = rm.output_paths(args.run_json.parent, Path(run["input_dir"]), regions,
                            run["cell_deg"], run["bin_deg"])
    report = {"run_json": str(args.run_json), "n_images": run["n_images"],
              "git_commit": run["git_commit"], "regions": {}}
    if args.png_dir:
        args.png_dir.mkdir(parents=True, exist_ok=True)
    n_mismatch = 0
    for r in regions:
        df = pd.read_parquet(paths[("map", r.name)])
        bins = pd.read_parquet(paths[("bins", r.name)])
        golden_path = args.golden_dir / r.golden_cube
        golden = pd.read_parquet(golden_path)
        golden_meta = json.loads(pq.read_schema(golden_path).metadata[b"golden_build"])
        mism = provenance_mismatches(run, r, golden_meta)
        n_mismatch += len(mism)
        min_count = args.min_count if args.min_count is not None else golden_meta["min_count"]
        g = golden_check(bins, golden, min_count)
        s, per_cell = map_summary(df, run["cell_deg"])
        rep = {"golden_cube": str(golden_path), "provenance_mismatches": mism,
               "min_count": min_count, "golden": g, "map": s,
               "builder_totals": run["region_totals"][r.name]}
        report["regions"][r.name] = rep
        print(f"\n== {r.name}  (w={r.w}, g={r.g}, theta_bar={r.theta_bar} deg)")
        print(f"  golden cube {golden_path} (min_count {min_count})")
        for msg in mism:
            print(f"  PROVENANCE MISMATCH {msg}")
        for k, v in {**g, **s, **rep["builder_totals"]}.items():
            if k != "where":
                print(f"  {k:40s} {v}")
        if args.png_dir:
            png = args.png_dir / f"{paths[('map', r.name)].stem}.png"
            quicklook(per_cell, run["cell_deg"],
                      f"{r.name}: measured / Hapke (w={r.w}, g={r.g}, theta_bar={r.theta_bar}), "
                      f"{run['n_images']} images", png)
            print(f"  png {png}")
    out = paths["run_json"].with_name(paths["run_json"].name.replace("_run.json",
                                                                       "_validation.json"))
    out.write_text(json.dumps(report, indent=2))
    print(f"\nwrote {out}")
    if n_mismatch:
        print(f"{n_mismatch} provenance mismatch(es) between run and golden cubes",
              file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
