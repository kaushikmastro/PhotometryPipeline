"""Crater check: are the craters where the geometry says they are? (registration gate)

Per image: the raw calibrated .IMG (scaled to the parquet's I/F, and checked to be the same
image pixel for pixel) against a Hapke model image rendered from the parquet's own
(incidence, emission, phase); both band-passed, masked NCC over +-80 px, sub-pixel peak,
accepted by check_registration.accept_interior. Exactly the interior measurement of
check_registration.py, without SPICE (no rotation fit, no limb): it needs only the
geometry parquets and the raw images, so it works for any phase and any column direction.

Verdict: photometry_etl.etl.registration_gate.gate_verdict (median accepted |shift| <= 3 px,
>= 80 % of >= 5 images accepted). The output JSON is the gate a grind needs
(run_geometry.py --registration-gate); it carries the provenance the pilot parquets
recorded, so a gate cannot be reused for other kernels, code or phase.

    python scripts/diagnostics/crater_check.py --geometry-dir <dir with *_geometry.parquet> \\
        --raw-dir <dir with .IMG/.LBL> [--phase survey | --images ID ...] --output gate.json

Compute node only (1M-pixel Hapke + FFTs per image, ~10-20 s each). Exit 0 PASS, 3 FAIL.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import check_registration as cr  # noqa: E402  (also puts src/ and scripts/extract on sys.path)

from photometry_etl.etl import registration_gate as rg  # noqa: E402

DEFAULT_CONFIG = cr.DEFAULT_CONFIG
DEFAULT_REGION = cr.DEFAULT_REGION


def read_orientation_meta(parquet: Path) -> dict:
    import pyarrow.parquet as pq
    meta = pq.read_schema(parquet).metadata or {}
    raw = meta.get(b"vesta_geometry_orientation")
    return json.loads(raw) if raw else {}


def measure_arrays(grids: dict, raw: np.ndarray, model_img: np.ndarray) -> dict:
    """Interior shift of the raw image relative to the model image (dx along +column, dy
    along +row, px). grids: load_geometry_grids output (iof, incidence, emission, valid,
    optionally range_km / pixel_solid_angle_sr)."""
    raw = np.asarray(raw, dtype=np.float64)
    both = grids["valid"] & np.isfinite(grids["iof"]) & np.isfinite(raw) & (raw > 0)
    if both.sum() < 1000:
        raise RuntimeError(f"only {int(both.sum())} on-body pixels with positive raw value")
    k = float(np.median(grids["iof"][both] / raw[both]))
    pairing = float(np.corrcoef(raw[both], grids["iof"][both])[0, 1])
    if pairing < 0.999:
        raise RuntimeError(f"raw image and parquet I/F disagree (corr {pairing:.4f}): not the same image")
    meas = raw * k
    meas[~np.isfinite(meas) | (meas < -0.05) | (meas > 2.0)] = np.nan
    mmask, emask = cr.interior_masks(grids, model_img, meas)
    q = cr.measure_interior_shift(np.nan_to_num(model_img), mmask, np.nan_to_num(meas), emask)
    km_per_px = float("nan")
    if "range_km" in grids and "pixel_solid_angle_sr" in grids and (mmask & emask).any():
        w = mmask & emask
        km_per_px = float(np.nanmedian(np.sqrt(grids["pixel_solid_angle_sr"][w]) * grids["range_km"][w]))
    shift = float(np.hypot(q["dx"], q["dy"]))
    return {"dx_px": float(q["dx"]), "dy_px": float(q["dy"]), "shift_px": shift,
            "shift_km": shift * km_per_px, "km_per_px": km_per_px, "peak": q["peak"],
            "second": q["second"], "distinct": q["distinct"], "overlap": q["overlap"],
            "edge_distance": q["edge_distance"], "accepted": bool(q["good"]),
            "reject_reason": q["reject_reason"], "pairing_corr": pairing,
            "n_model_mask": int(mmask.sum()), "n_meas_mask": int(emask.sum())}


def measure_image(image_id: str, geometry_dir: Path, raw_dir: Path, model, pds) -> dict:
    t0 = time.time()
    pq_path = geometry_dir / f"{image_id}_geometry.parquet"
    if not pq_path.is_file():
        raise FileNotFoundError(pq_path)
    img = pds.PDS3Image.open(str(raw_dir / f"{image_id}.IMG"))
    raw = np.asarray(img.image, dtype=np.float64)
    if raw.ndim != 2:
        raise ValueError(f"{image_id}: image is not 2-D: {raw.shape}")
    g = cr.load_geometry_grids(pq_path, raw.shape)
    res = measure_arrays(g, raw, cr.model_image(g, model))
    o = read_orientation_meta(pq_path)
    res.update(image_id=image_id, seconds=time.time() - t0,
               orientation_status=o.get("status"), **{f"meta_{k}": o.get(k) for k in rg.PROVENANCE_KEYS})
    return res, o


def run(images, geometry_dir: Path, raw_dir: Path, config: Path = DEFAULT_CONFIG,
        region: str = DEFAULT_REGION) -> dict:
    import build_ratio_map as brm
    from photometry_etl.etl.geometry_engine import _load_planetaryimage_module
    cfg = brm.load_config(config)
    reg = next(r for r in cfg["regions"] if r.name == region)
    model = brm.make_model(cfg, reg)
    pds = _load_planetaryimage_module()
    rows, orients = [], []
    for iid in images:
        r, o = measure_image(iid, geometry_dir, raw_dir, model, pds)
        rows.append(r)
        orients.append(o)
        print(f"{iid} dx={r['dx_px']:+7.2f} dy={r['dy_px']:+7.2f} |s|={r['shift_px']:6.2f} px "
              f"({r['shift_km']:.2f} km) peak={r['peak']:.2f} dist={r['distinct']:.2f} "
              f"accepted={r['accepted']} {r['reject_reason']} axis={o.get('sample_axis')} "
              f"[{r['seconds']:.0f}s]", flush=True)
    v = rg.gate_verdict([r["shift_px"] for r in rows], [r["accepted"] for r in rows])
    # verdict = the crater measurement; whether it can license a grind also needs complete,
    # consistent provenance (require_registration_gate checks it; older products lack it)
    try:
        prov = rg.common_provenance(orients)
    except rg.RegistrationGateError as e:
        prov = {"error": str(e)}
    v["licenses_grind"] = v["verdict"] == "PASS" and "error" not in prov
    return {**v, "provenance": prov, "images": rows, "geometry_dir": str(geometry_dir),
            "raw_dir": str(raw_dir), "config": str(config), "region": region,
            "model_parameters": model.parameters, "checker_commit": cr._git_commit()}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--geometry-dir", type=Path, required=True)
    p.add_argument("--raw-dir", type=Path, required=True)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--phase", choices=sorted(rg.GATE_IMAGES), help="use the phase's fixed gate images")
    g.add_argument("--images", nargs="+")
    p.add_argument("--output", type=Path, required=True, help="gate JSON (must not exist)")
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    p.add_argument("--region", default=DEFAULT_REGION)
    return p.parse_args(argv)


def main(argv=None) -> int:
    from binning_cubes import guard_against_login_node
    guard_against_login_node()
    args = parse_args(argv)
    if args.output.exists():
        raise FileExistsError(f"{args.output} exists; gates are never overwritten")
    images = list(rg.GATE_IMAGES[args.phase]) if args.phase else args.images
    out = run(images, args.geometry_dir, args.raw_dir, args.config, args.region)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps({k: out[k] for k in ("verdict", "reasons", "n_images", "n_accepted",
                                          "median_shift_px", "licenses_grind")}, default=float), flush=True)
    return 0 if out["verdict"] == "PASS" else 3   # licenses_grind is checked by run_geometry.py


if __name__ == "__main__":
    sys.exit(main())
