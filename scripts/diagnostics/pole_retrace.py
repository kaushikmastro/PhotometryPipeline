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


GRV_DIR = DATA_ROOT / "spice_kernels_grv221108"
RETRACE_PCK_DIR = DATA_ROOT / "geometry/pole_retrace_20261223/pck"
OLD_FK, OLD_DSK = "$SPICE/dawn_v11.tf", "$SPICE/vesta_gaskell_256_110825.bds"
FC2_CK = "dawn_fc2_110723_120725_grv221108_v1.bc"
# Kernels appended (loaded last, so they win) per metakernel variant; dawn_v11.tf -> dawn_v16.tf
MK_VARIANTS = {
    # old DSK + a1 pole + new FK + FC2 CK (the local copy, byte-identical to NAIF's)
    "d": {"drop": [], "append": [f"$SPICE/{FC2_CK}", "$RT/vesta_pole_test_a1.tpc"]},
    # the full gravity-team set: FK, CK, SPKs (Dawn orbit, Vesta ephemeris), PCK, DSK
    "e": {"drop": [OLD_DSK],
          "append": [f"$GRV/{FC2_CK}", "$GRV/dawn_grv_110723_120725_221108_v1.bsp",
                     "$GRV/sb_vesta_grv_221108.bsp", "$GRV/dawn_vesta_grv221108_v1.tpc",
                     "$GRV/dawn_vesta_grv_icq0256_v1.bds"]},
}


def build_metakernel(src_text: str, variant: str, grv_dir: Path = GRV_DIR,
                     rt_dir: Path = RETRACE_PCK_DIR) -> str:
    """dawn_dynamic.tm with dawn_v11.tf replaced by dawn_v16.tf (FC2 a CK frame) and the
    variant's kernels dropped / appended. Exactly one DSK in the result."""
    import kernel_probe as kp
    paths, symbols, kernels = kp.parse_metakernel(src_text)
    if symbols != ["SPICE"] or len(paths) != 1:
        raise ValueError(f"unexpected PATH_SYMBOLS/PATH_VALUES {symbols} {paths}")
    if kernels.count(OLD_FK) != 1 or kernels.count(OLD_DSK) != 1:
        raise ValueError("source metakernel must list dawn_v11.tf and the 110825 DSK exactly once")
    if [k for k in kernels if k.endswith(".bds")] != [OLD_DSK]:
        raise ValueError("source metakernel lists another DSK")
    if any(FC2_CK in k for k in kernels):
        raise ValueError("source metakernel already lists the FC2 CK")
    v = MK_VARIANTS[variant]
    ks = ["$GRV/dawn_v16.tf" if k == OLD_FK else k for k in kernels if k not in v["drop"]]
    ks += v["append"]
    if len([k for k in ks if k.endswith(".bds")]) != 1:
        raise ValueError(f"variant {variant}: not exactly one DSK")
    vals = [paths[0], str(grv_dir), str(rt_dir)]
    if max(len(x) for x in vals + ks) > 78:
        raise ValueError("a metakernel string is too long for one line")
    q = lambda xs: ",\n".join(f"  '{x}'" for x in xs)
    return (f"KPL/MK\n\n\\begintext\n\nPole re-trace variant {variant} (pole_retrace.py metakernel): "
            "dawn_dynamic.tm with dawn_v11.tf -> dawn_v16.tf,\n"
            f"dropped {v['drop']}, appended (loaded last) {v['append']}.\n\n"
            f"\\begindata\n\nPATH_VALUES = (\n{q(vals)}\n)\nPATH_SYMBOLS = ( 'SPICE', 'GRV', 'RT' )\n"
            f"KERNELS_TO_LOAD = (\n{q(ks)}\n)\n\n\\begintext\n")


def cmd_metakernel(args) -> int:
    txt = build_metakernel(METAKERNEL.read_text(), args.variant)
    _, _, ks = __import__("kernel_probe").parse_metakernel(txt)
    for k in ks:      # every file must exist before a 50-minute job finds out
        f = Path(k.replace("$SPICE", str(SPICE_DIR)).replace("$GRV", str(GRV_DIR))
                 .replace("$RT", str(RETRACE_PCK_DIR)))
        if not f.is_file():
            raise FileNotFoundError(f)
    if args.output.exists() and args.output.read_text() != txt:
        raise FileExistsError(f"{args.output} exists with different content; not overwriting")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(txt)
    print(f"wrote {args.output}: {len(ks)} kernels; DSK {[k for k in ks if k.endswith('.bds')]}")
    return 0


PROVENANCE_TIMEOUT_S = 900    # see cmd_trace


# LONG_AXIS is left out: pck00010 defines it, the test PCKs do not, and SPICE does not use
# it for the body-fixed frame (pck00010's own comments)
ORIENTATION_KEYS = {"POLE_RA", "POLE_DEC", "PM", "CONSTANTS_REF_FRAME", "CONSTANTS_JED_EPOCH"}


def is_orientation_key(key: str) -> bool:
    """BODY2000004_<key> affects the IAU_VESTA frame (radii, GM, LONG_AXIS do not)."""
    return key.upper() in ORIENTATION_KEYS or key.upper().startswith("NUT_PREC")


def pool_body_names(body: str = "2000004") -> list[str]:
    """Names of every BODY<body>_* variable in the kernel pool."""
    import spiceypy
    names, start = [], 0
    while True:
        try:
            got = spiceypy.gnpool(f"BODY{body}_*", start, 100)
        except spiceypy.utils.exceptions.NotFoundError:
            break
        if not got:
            break
        names += list(got)
        if len(got) < 100:
            break
        start += len(got)
    return names


def check_orientation_pool(pck: Path) -> dict:
    """The kernel pool's BODY2000004 POLE_RA / POLE_DEC / PM (and nutation terms) must be
    exactly the values in pck, i.e. pck is the orientation in effect."""
    import spiceypy
    want = cr.read_pck_coefficients(pck)
    # both ways: an orientation key left in the pool by an earlier kernel (e.g. nutation
    # terms that pck does not define) would change the frame without failing the loop below
    pool_keys = {n[len("BODY2000004_"):].upper() for n in pool_body_names()}
    extra = sorted(k for k in pool_keys if is_orientation_key(k) and k not in want)
    if extra:
        raise RuntimeError(f"pool has BODY2000004_{extra} which {pck} does not define")
    got = {}
    rest = [k for k in want if is_orientation_key(k) and k not in ("POLE_RA", "POLE_DEC", "PM")]
    for k in ("POLE_RA", "POLE_DEC", "PM", *rest):
        if k not in want:
            raise RuntimeError(f"{pck}: no BODY2000004_{k}")
        got[k] = [float(x) for x in spiceypy.gdpool(f"BODY2000004_{k}", 0, 100)]
        # SPICE's text-kernel parser is not correctly rounded: -0.2252128522309539 is read as
        # -0.22521285223095389 (1 ulp from Python's float). rtol 1e-13 (~450 ulp) allows that;
        # any real substitution (another pole, W0, rate) differs by >= 1e-7 relative.
        if len(got[k]) != len(want[k]) or not np.allclose(got[k], want[k], rtol=1e-13, atol=0.0):
            raise RuntimeError(f"pool BODY2000004_{k} = {got[k]} is not {pck}'s {want[k]}")
    return got


def cmd_trace(args) -> int:
    import spiceypy
    import kernel_probe as kp
    from photometry_etl.etl.geometry_engine import GeometryEngine
    out_root = args.local_root
    if (out_root / args.variant).exists():
        raise FileExistsError(f"{out_root / args.variant} exists; use a new directory")
    if (out_root / "spice_kernels").exists():
        raise RuntimeError(f"{out_root}/spice_kernels exists; the engine would prefer its dawn_dynamic.tm")
    orient_pck = args.orientation_pck or args.pck
    if orient_pck is None:
        raise ValueError("give --pck or --orientation-pck: the PCK whose orientation must be in effect")
    t0 = time.time()
    # data_root has no spice_kernels/, so the engine uses the metakernel given here
    # (default: the same dawn_dynamic.tm the v2 grind preferred); output goes to
    # <local_root>/<variant>/<phase>/
    eng = GeometryEngine(data_root=out_root, metakernel_path=args.metakernel,
                         surface_intercept_method="DSK/UNPRIORITIZED", output_subdir=args.variant)
    if Path(eng.metakernel_path).resolve() != Path(args.metakernel).resolve():
        raise RuntimeError(f"engine loaded {eng.metakernel_path}, expected {args.metakernel}")
    if spiceypy.ktotal("PCK") != 0:
        raise RuntimeError("a binary PCK is loaded; it would take precedence over the text test PCK")
    if args.pck is not None:
        spiceypy.furnsh(str(args.pck))
    if spiceypy.ktotal("DSK") != 1:
        raise RuntimeError(f"{spiceypy.ktotal('DSK')} DSKs loaded; exactly one expected")
    # Everything that reads kernel coverage or runs git happens before the trace: the FC2 CK
    # snap and the provenance read the coverage of every loaded CK/SPK on /scratch, where
    # Lustre stalls happen (Dec 24: a run hung > 2 h after tracing all images, and lost them).
    # A watchdog prints the stack and exits if it stalls; that costs minutes, not the traced
    # hour. The probe did it for three metakernels in < 6 min. Best effort: a thread stuck
    # in uninterruptible I/O may outlive the exit; the SLURM time limit stays the backstop.
    import faulthandler
    faulthandler.dump_traceback_later(PROVENANCE_TIMEOUT_S, exit=True)
    t1 = time.time()
    try:
        snap_log = kp.snap_engine_et_to_fc2_ck(eng) if args.snap_et_to_fc2_ck else None
        ets_pre = {iid: eng._extract_observation_et(
            eng._planetaryimage.PDS3Image.open(str(args.raw_dir / f"{iid}.IMG")).label)
            for iid in args.images}
        prov = kp.provenance(ets_pre)
        git_commit = cr._git_commit()
    finally:
        faulthandler.cancel_dump_traceback_later()
    print(f"snap + provenance + git in {time.time() - t1:.0f} s", flush=True)
    pool = check_orientation_pool(orient_pck)
    uniform = cr.pck_is_uniform_rotation(orient_pck)
    o = cr.read_pck_orientation(orient_pck)
    print(f"engine ({args.metakernel}) + {args.pck} loaded in {time.time() - t0:.0f} s; "
          f"orientation {orient_pck} (uniform rotation: {uniform})", flush=True)
    done, ets = [], {}
    for iid in args.images:
        t1 = time.time()
        img = args.raw_dir / f"{iid}.IMG"
        if args.phase not in [p.lower() for p in img.parts]:
            raise ValueError(f"{img}: path must contain a '{args.phase}' component (phase / sample axis)")
        et = eng._extract_observation_et(eng._planetaryimage.PDS3Image.open(str(img)).label)
        ets[iid] = et
        err = None
        if uniform:   # with pole rates / nutation the pool check above is the test
            M = cr.iau_body_to_j2000(o["ra"], o["dec"], o["w0"] + o["wdot"] * et / 86400.0)
            err = float(np.abs(np.asarray(spiceypy.pxform("IAU_VESTA", "J2000", et)) - M).max())
            if err > 1e-9:
                raise RuntimeError(f"{iid}: IAU_VESTA is not the test orientation (err {err:.2e})")
        df = eng.compute_geometry(str(img), sample_axis=args.sample_axis)
        done.append({"image_id": iid, "et": et, "rows": len(df), "seconds": time.time() - t1,
                     "frame_err": err, "sample_axis": args.sample_axis or "phase_table"})
        print(f"traced {iid}: {len(df)} rows in {time.time() - t1:.0f} s", flush=True)
    if ets != ets_pre:
        raise RuntimeError("image epochs changed between the provenance pass and the trace")
    (out_root / args.variant / "retrace_manifest.json").write_text(json.dumps(
        {"variant": args.variant, "phase": args.phase, "sample_axis_override": args.sample_axis,
         "pck": str(args.pck) if args.pck else None,
         "orientation_pck": str(orient_pck), "orientation": o, "pole_pool": pool,
         "metakernel": str(args.metakernel), "method": "DSK/UNPRIORITIZED", "images": done,
         "et_snapped_to_fc2_ck": snap_log is not None,
         "et_snap_label_to_ck": {str(k): v for k, v in (snap_log or {}).items()},
         "provenance": prov, "git_commit": git_commit, "engine_commit": eng.code_commit},
        indent=1, default=str))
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
    t.add_argument("--pck", type=Path, default=None, help="text PCK loaded after the metakernel")
    t.add_argument("--metakernel", type=Path, default=METAKERNEL,
                   help="default: dawn_dynamic.tm, as in the v2 grind")
    t.add_argument("--orientation-pck", type=Path, default=None,
                   help="the PCK whose Vesta orientation must be in effect (default: --pck)")
    t.add_argument("--snap-et-to-fc2-ck", action="store_true",
                   help="evaluate each image at the nearest FC2 CK epoch (CK epoch - label ET in [0, 0.3] s, kernel_probe.SNAP_ALLOWED_S); "
                        "needed with dawn_v16.tf + the grv221108 FC2 CK, which has one instant per image")
    t.add_argument("--images", nargs="+", required=True)
    t.add_argument("--raw-dir", type=Path, required=True, help="contains <id>.IMG/.LBL; path has the phase")
    t.add_argument("--phase", default="survey", choices=["survey", "hamo", "lamo"])
    t.add_argument("--sample-axis", default=None, choices=["col0_minus_x", "col0_plus_x"],
                   help="override the phase table's column direction (direction tests only)")
    t.add_argument("--local-root", type=Path, required=True, help="new output root (node-local)")
    m = sub.add_parser("metakernel")
    m.add_argument("--variant", required=True, choices=sorted(MK_VARIANTS))
    m.add_argument("--output", type=Path, required=True)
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
    return {"verify": cmd_verify, "trace": cmd_trace, "compare": cmd_compare,
            "metakernel": cmd_metakernel}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
