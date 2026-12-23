#!/usr/bin/env python3
"""Re-trace test for the pole / registration check (diagnostic only).

check_registration.py found Survey v2 interior topography ~47 px (12 km) from where the
geometry puts it, explained by one rotation constant in J2000 whose pole tilt matches the
Dawn revised pole. This script re-traces a few images with alternative Vesta orientations
(text PCKs loaded after the metakernel, so they replace pck00010's BODY2000004 values;
IAU_VESTA, VESTA_FIXED and the DSK, whose segments are in IAU_VESTA, all follow) and
compares the new per-pixel geometry with v2. check_registration.py --extra-kernel then
measures the remaining shift.

Variants (orientation of body 2000004; W = W0 + rate * d, d = days since J2000 TDB):
  a1  pole RA 309.031, Dec 42.235, W0 292.0, rate 1617.332776  (pck00010's W0 and rate)
  a2  pole RA 309.031, Dec 42.235, W0 292.0, rate 1617.3329428 (the SPG20160901 rate)
  c   pck00010 rotated by the fitted omega (outputs/pole_check/fit.json, interior fit):
      M_c(t) = R(omega) M_ours(t). Exactly an IAU-style PCK: R(omega) Rz(ra+90) Rx(90-dec)
      = Rz(ra'+90) Rx(90-dec') Rz(gamma), so the pole moves, W0' = W0 + gamma and the rate
      is pck00010's. omega is constant in J2000 by construction (checked in the tests).

Subcommands (all SPICE / file work on a compute node; never on the login node):
  verify   predicted tilt / spin of each variant against the fit; writes the variant PCKs;
           checks with SPICE that a loaded PCK really replaces pck00010 (pxform IAU_VESTA
           and VESTA_FIXED -> J2000 against the analytic matrix).
  trace    GeometryEngine (same code, metakernel, DSK method as v2) + one variant PCK on a
           list of images; writes into a NEW directory only (refuses an existing one).
  compare  per-pixel |delta incidence|, |delta emission|, |delta phase| (median, p90) of a
           traced variant against the v2 parquets, matched on (pixel_x, pixel_y).

Nothing here writes into an existing geometry product.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_registration as cr  # noqa: E402

DATA_ROOT = cr.DATA_ROOT
SPICE_DIR = DATA_ROOT / "spice_kernels"
METAKERNEL = SPICE_DIR / "dawn_dynamic.tm"
PCK00010 = SPICE_DIR / "pck00010.tpc"
V2_DIR = cr.DEFAULT_GEOMETRY_DIR
DEFAULT_FIT = cr.REPO_ROOT / "outputs/pole_check/fit.json"
DEFAULT_RESULTS = cr.REPO_ROOT / "outputs/pole_check/results.csv"

POLE_A = (309.031, 42.235)                 # as specified for the test (SPG: 309.0319, 42.2228)
RATE_OLD, RATE_NEW = 1617.332776, 1617.3329428
FIXED_VARIANTS = {
    "a1": {"ra": POLE_A[0], "dec": POLE_A[1], "w0": 292.0, "wdot": RATE_OLD},
    "a2": {"ra": POLE_A[0], "dec": POLE_A[1], "w0": 292.0, "wdot": RATE_NEW},
}


def rotated_orientation(ours: dict, omega_rad, days: float) -> dict:
    """IAU parameters of M(t) = R(omega) M_ours(t) (omega constant in J2000)."""
    from scipy.spatial.transform import Rotation
    M = Rotation.from_rotvec(np.asarray(omega_rad, float)).as_matrix() @ cr.iau_body_to_j2000(
        ours["ra"], ours["dec"], ours["w0"] + ours["wdot"] * days)
    a, b, w = Rotation.from_matrix(M).as_euler("ZXZ", degrees=True)
    return {"ra": float((a - 90.0) % 360.0), "dec": float(90.0 - b),
            "w0": float((w - ours["wdot"] * days) % 360.0), "wdot": float(ours["wdot"])}


def pck_text(o: dict, note: str) -> str:
    return ("KPL/PCK\n\n\\begintext\n\n"
            f"Test orientation for Vesta (body 2000004), pole_retrace.py: {note}\n"
            "Load AFTER the metakernel: it replaces pck00010's pole and prime meridian.\n\n"
            "\\begindata\n\n"
            f"BODY2000004_POLE_RA  = ( {o['ra']:.10f} 0.0 0.0 )\n"
            f"BODY2000004_POLE_DEC = ( {o['dec']:.10f} 0.0 0.0 )\n"
            f"BODY2000004_PM       = ( {o['w0']:.10f} {o['wdot']:.10f} 0.0 )\n\n"
            "\\begintext\n")


def predicted(ours: dict, v: dict, days: float) -> dict:
    """Pole tilt (east, north; deg, at our pole) and spin about our pole of M_v M_ours^T,
    in the same convention as check_registration.pole_comparison (true minus modelled)."""
    rv = cr.expected_rotation(ours, v, days)
    pc = cr.pole_comparison({"omega_rad": rv, "cov_rad2": np.eye(3) * 1e-12},
                            (ours["ra"], ours["dec"]), (v["ra"], v["dec"]))
    east, north = pc["fit_pole_shift_east_north_deg"]
    return {"east": east, "north": north, "spin": pc["spin_offset_deg"],
            "omega_deg": np.rad2deg(rv).tolist()}


def variants(ours: dict, fit: dict, days: float) -> dict:
    out = dict(FIXED_VARIANTS)
    out["c"] = rotated_orientation(ours, fit["fits"]["interior"]["omega_rad"], days)
    return out


def _median_days(results_csv: Path) -> float:
    utc = pd.to_datetime(pd.read_csv(results_csv).utc)
    return float((utc.median() - pd.Timestamp("2000-01-01T12:00:00")) / pd.Timedelta(days=1))


def cmd_verify(args) -> int:
    ours = cr.read_pck_orientation(PCK00010)
    fit = json.loads(args.fit.read_text())
    days = _median_days(args.results)
    pole = fit["fits"]["interior"]["pole"]
    fe, fn = pole["fit_pole_shift_east_north_deg"]
    se, sn = pole["fit_pole_shift_sigma_deg"]
    fs, ss = pole["spin_offset_deg"], pole["spin_offset_sigma_deg"]
    print(f"pck00010 {ours}; median epoch d = {days:.2f}")
    print(f"fit: east {fe:+.3f} +- {se:.3f}  north {fn:+.3f} +- {sn:.3f}  spin {fs:+.3f} +- {ss:.3f}")
    vs = variants(ours, fit, days)
    spg = cr.read_pck_orientation(cr.DEFAULT_REVISED_PCK)
    table = {}
    for name, v in {**vs, "spg_full": spg}.items():
        p = predicted(ours, v, days)
        table[name] = {"orientation": v, **p,
                       "z_east": (p["east"] - fe) / se, "z_north": (p["north"] - fn) / sn,
                       "z_spin": (p["spin"] - fs) / ss}
        print(f"{name:9s} ra {v['ra']:.4f} dec {v['dec']:.4f} w0 {v['w0']:.4f} rate {v['wdot']:.7f} | "
              f"east {p['east']:+.3f} ({table[name]['z_east']:+.1f}s) north {p['north']:+.3f} "
              f"({table[name]['z_north']:+.1f}s) spin {p['spin']:+.3f} ({table[name]['z_spin']:+.1f}s)")
    # spread over the Survey dates of the run (the rotation is not exactly constant for a1/a2)
    utc = pd.to_datetime(pd.read_csv(args.results).utc)
    d0, d1 = [float((t - pd.Timestamp("2000-01-01T12:00:00")) / pd.Timedelta(days=1))
              for t in (utc.min(), utc.max())]
    for name, v in vs.items():
        s = [predicted(ours, v, d)["spin"] for d in (d0, d1)]
        print(f"{name}: spin {s[0]:+.3f} .. {s[1]:+.3f} deg over {utc.min().date()} .. {utc.max().date()}")

    args.pck_dir.mkdir(parents=True, exist_ok=True)
    paths = {}
    for name, v in vs.items():
        p = args.pck_dir / f"vesta_pole_test_{name}.tpc"
        txt = pck_text(v, name)
        if p.exists() and p.read_text() != txt:
            raise FileExistsError(f"{p} exists with different content; not overwriting")
        p.write_text(txt)
        paths[name] = str(p)
        back = cr.read_pck_orientation(p)
        if not np.allclose([back[k] for k in ("ra", "dec", "w0", "wdot")],
                           [v[k] for k in ("ra", "dec", "w0", "wdot")], rtol=0, atol=1e-9):
            raise RuntimeError(f"{p}: written PCK reads back as {back}")

    # SPICE: a later-loaded PCK replaces pck00010 for IAU_VESTA and VESTA_FIXED
    import spiceypy
    spiceypy.kclear()
    for k in ("naif0012.tls", "pck00010.tpc", "dawn_vesta_v00.tf"):
        spiceypy.furnsh(str(SPICE_DIR / k))
    et = days * 86400.0
    checks = {}
    for name in [None, *vs]:
        if name is not None:
            spiceypy.furnsh(paths[name])
        o = ours if name is None else vs[name]
        M = cr.iau_body_to_j2000(o["ra"], o["dec"], o["w0"] + o["wdot"] * days)
        err = {fr: float(np.abs(np.asarray(spiceypy.pxform(fr, "J2000", et)) - M).max())
               for fr in ("IAU_VESTA", "VESTA_FIXED")}
        checks[name or "pck00010"] = err
        print(f"SPICE check {name or 'pck00010'}: max |pxform - analytic| = {err}")
        if max(err.values()) > 1e-9:
            raise RuntimeError(f"{name}: loaded PCK does not give the expected orientation ({err})")
        if name is not None:
            spiceypy.unload(paths[name])
    (args.pck_dir / "verify.json").write_text(json.dumps(
        {"days": days, "fit": {"east": fe, "north": fn, "spin": fs, "sig": [se, sn, ss]},
         "variants": table, "pck_files": paths, "spice_checks": checks,
         "git_commit": cr._git_commit()}, indent=1, default=float))
    return 0


def cmd_trace(args) -> int:
    import spiceypy
    from photometry_etl.etl.geometry_engine import GeometryEngine
    out_root = args.local_root
    if (out_root / args.variant).exists():
        raise FileExistsError(f"{out_root / args.variant} exists; use a new directory")
    t0 = time.time()
    # data_root has no spice_kernels/, so the engine uses the metakernel given here (the same
    # dawn_dynamic.tm the v2 grind preferred); output goes to <local_root>/<variant>/survey/
    eng = GeometryEngine(data_root=out_root, metakernel_path=METAKERNEL,
                         surface_intercept_method="DSK/UNPRIORITIZED", output_subdir=args.variant)
    if Path(eng.metakernel_path).resolve() != METAKERNEL.resolve():
        raise RuntimeError(f"engine loaded {eng.metakernel_path}, expected {METAKERNEL}")
    if spiceypy.ktotal("PCK") != 0:
        raise RuntimeError("a binary PCK is loaded; it would take precedence over the text test PCK")
    spiceypy.furnsh(str(args.pck))
    o = cr.read_pck_orientation(args.pck)
    if [float(x) for x in spiceypy.bodvrd("VESTA", "POLE_RA", 3)[1][:1]] != [o["ra"]]:
        raise RuntimeError("test PCK did not replace POLE_RA")
    print(f"engine + {args.pck} loaded in {time.time() - t0:.0f} s", flush=True)
    done = []
    for iid in args.images:
        t1 = time.time()
        img = args.raw_dir / f"{iid}.IMG"
        if "survey" not in [p.lower() for p in img.parts]:
            raise ValueError(f"{img}: path must contain a 'survey' component (phase / sample axis)")
        et = eng._extract_observation_et(eng._planetaryimage.PDS3Image.open(str(img)).label)
        M = cr.iau_body_to_j2000(o["ra"], o["dec"], o["w0"] + o["wdot"] * et / 86400.0)
        err = float(np.abs(np.asarray(spiceypy.pxform("IAU_VESTA", "J2000", et)) - M).max())
        if err > 1e-9:
            raise RuntimeError(f"{iid}: IAU_VESTA is not the test orientation (err {err:.2e})")
        df = eng.compute_geometry(str(img))
        done.append({"image_id": iid, "rows": len(df), "seconds": time.time() - t1, "frame_err": err})
        print(f"traced {iid}: {len(df)} rows in {time.time() - t1:.0f} s", flush=True)
    (out_root / args.variant / "retrace_manifest.json").write_text(json.dumps(
        {"variant": args.variant, "pck": str(args.pck), "orientation": o,
         "metakernel": str(METAKERNEL), "method": "DSK/UNPRIORITIZED", "images": done,
         "git_commit": cr._git_commit(), "engine_commit": eng.code_commit}, indent=1))
    return 0


def compare_one(v2: pd.DataFrame, var: pd.DataFrame) -> dict:
    key = ["pixel_y", "pixel_x"]
    m = v2.merge(var, on=key, suffixes=("_v2", "_var"))
    out = {"n_v2": len(v2), "n_var": len(var), "n_common": len(m)}
    for c in ("incidence", "emission", "phase"):
        d = np.abs(m[f"{c}_var"].to_numpy(float) - m[f"{c}_v2"].to_numpy(float))
        out[f"d{c}_median"], out[f"d{c}_p90"] = (float(np.median(d)), float(np.percentile(d, 90))) if len(d) else (np.nan, np.nan)
    return out


def cmd_compare(args) -> int:
    cols = ["pixel_x", "pixel_y", "incidence", "emission", "phase"]
    rows, pooled = [], {c: [] for c in ("incidence", "emission", "phase")}
    for iid in args.images:
        v2 = pd.read_parquet(args.v2_dir / f"{iid}_geometry.parquet", columns=cols)
        var = pd.read_parquet(args.variant_dir / f"{iid}_geometry.parquet", columns=cols)
        rows.append({"image_id": iid, **compare_one(v2, var)})
        m = v2.merge(var, on=["pixel_y", "pixel_x"], suffixes=("_v2", "_var"))
        for c in pooled:
            pooled[c].append(np.abs(m[f"{c}_var"].to_numpy(float) - m[f"{c}_v2"].to_numpy(float)))
    df = pd.DataFrame(rows)
    allp = {c: np.concatenate(v) for c, v in pooled.items()}
    summary = {f"d{c}_{s}": float(f(v)) for c, v in allp.items()
               for s, f in (("median", np.median), ("p90", lambda a: np.percentile(a, 90)))}
    df.to_csv(args.output, index=False)
    print(df.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print("pooled:", json.dumps(summary))
    args.output.with_name(args.output.stem + "_pooled.json").write_text(json.dumps(summary, indent=1))
    return 0


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    v = sub.add_parser("verify")
    v.add_argument("--fit", type=Path, default=DEFAULT_FIT)
    v.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    v.add_argument("--pck-dir", type=Path, required=True)
    t = sub.add_parser("trace")
    t.add_argument("--variant", required=True)
    t.add_argument("--pck", type=Path, required=True)
    t.add_argument("--images", nargs="+", required=True)
    t.add_argument("--raw-dir", type=Path, required=True, help="contains <id>.IMG/.LBL; path has 'survey'")
    t.add_argument("--local-root", type=Path, required=True, help="new output root (node-local)")
    c = sub.add_parser("compare")
    c.add_argument("--images", nargs="+", required=True)
    c.add_argument("--v2-dir", type=Path, default=V2_DIR)
    c.add_argument("--variant-dir", type=Path, required=True)
    c.add_argument("--output", type=Path, required=True)
    return p.parse_args(argv)


def main(argv=None) -> int:
    from binning_cubes import guard_against_login_node
    guard_against_login_node()
    args = parse_args(argv)
    return {"verify": cmd_verify, "trace": cmd_trace, "compare": cmd_compare}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
