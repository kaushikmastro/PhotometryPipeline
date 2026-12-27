#!/usr/bin/env python3
"""Kernel probe for the pole / registration check (diagnostic only; compute node).

What the Survey geometry really loads, and what the Dawn gravity-team (grv221108) kernels
change, at the epochs of given images:

1. every kernel dawn_dynamic.tm loads (kdata), and the class of DAWN_FC2 (-203120):
   4 = fixed offset (TK) from DAWN_SPACECRAFT in dawn_v11.tf, 3 = CK in dawn_v16.tf;
2. whether dawn_fc2_110723_120725_grv221108_v1.bc is used: pxform DAWN_FC2 -> J2000 with
   dawn_dynamic.tm, with dawn_dynamic.tm + the CK, and with the variant metakernels (FC2 a CK
   frame), as the boresight shift in px and the twist about the boresight in px at the frame
   edge (512 px from the centre);
3. segment headers of the grv221108 kernels (CK: instrument, reference frame, coverage;
   SPK: target, centre, frame, coverage; DSK: surface, centre, frame, plates);
4. orbit change: Dawn relative to Vesta (km, and the sky-plane shift in px) between
   dawn_dynamic.tm and the e metakernel, with and without sb_vesta_grv_221108.bsp.

provenance() reports which loaded file supplies Dawn's orbit, Vesta's ephemeris, the FC2 and
spacecraft pointing, Vesta's pole and the shape at given epochs; pole_retrace.py trace stores
it in its manifest.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_registration as cr  # noqa: E402

DATA_ROOT = cr.DATA_ROOT
SPICE_DIR = DATA_ROOT / "spice_kernels"
METAKERNEL = SPICE_DIR / "dawn_dynamic.tm"
GRV_DIR = DATA_ROOT / "spice_kernels_grv221108"
FC2_CK_NAME = "dawn_fc2_110723_120725_grv221108_v1.bc"
FC2_CK_LOCAL = SPICE_DIR / FC2_CK_NAME
EDGE_PX = 512.0           # centre-to-edge distance of the 1024 x 1024 FC2 frame
COVER_CELL = 2_000_000    # coverage window size (doubles); the default overflows on the FC2 CK
FC2, SC, VESTA, DAWN = -203120, -203000, 2000004, -203


# ---------------------------------------------------------------- pure helpers (tested)
def rotation_offset_px(R_a: np.ndarray, R_b: np.ndarray, ifov: float) -> dict:
    """How far a fixed inertial direction moves on the detector between two camera -> J2000
    matrices. D = R_a^T R_b takes camera-b vectors into camera a; its rotation vector r (camera
    a axes) moves a direction v to v - r x v to first order, so the boresight moves by
    (-r_y, +r_x)/ifov px in camera (x, y) and a twist r_z moves the frame edge by |r_z| * 512 px."""
    from scipy.spatial.transform import Rotation
    r = Rotation.from_matrix(R_a.T @ R_b).as_rotvec()
    bx, by = -r[1] / ifov, r[0] / ifov
    return {"angle_deg": float(np.rad2deg(np.linalg.norm(r))),
            "boresight_dx_px": float(bx), "boresight_dy_px": float(by),
            "boresight_px": float(np.hypot(bx, by)),
            "twist_deg": float(np.rad2deg(r[2])), "twist_edge_px": float(abs(r[2]) * EDGE_PX)}


def parse_metakernel(text: str) -> tuple[list[str], list[str], list[str]]:
    """(PATH_VALUES, PATH_SYMBOLS, KERNELS_TO_LOAD) of a metakernel's \\begindata blocks."""
    import re
    data, on = [], False
    for line in text.splitlines():
        s = line.strip()
        if s.startswith("\\begindata"):
            on = True
            continue
        if s.startswith("\\begintext"):
            on = False
            continue
        if on:
            data.append(line)
    blob = "\n".join(data)
    out = {}
    for key in ("PATH_VALUES", "PATH_SYMBOLS", "KERNELS_TO_LOAD"):
        m = re.search(rf"{key}\s*=\s*\((.*?)\)", blob, re.S)
        out[key] = re.findall(r"'([^']*)'", m.group(1)) if m else []
    return out["PATH_VALUES"], out["PATH_SYMBOLS"], out["KERNELS_TO_LOAD"]


def last_covering(files_in_load_order: list[str], windows: dict, et: float) -> str | None:
    """The file SPICE takes data from at et: the last loaded one whose coverage contains et
    (later loads have priority for CK and SPK)."""
    hit = None
    for f in files_in_load_order:
        for a, b in windows.get(f, []):
            if a <= et <= b:
                hit = f
                break
    return hit


# ---------------------------------------------------------------- SPICE helpers
def loaded_kernels(kind: str = "ALL") -> list[dict]:
    import spiceypy
    out = []
    for i in range(spiceypy.ktotal(kind)):
        f, t, src, h = spiceypy.kdata(i, kind)[:4]
        out.append({"file": f, "type": t, "source": src, "handle": int(h)})
    return out


def frame_info(name: str) -> dict:
    import spiceypy
    code = spiceypy.namfrm(name)
    if code == 0:
        return {"name": name, "code": 0, "defined": False}
    cent, cls, clsid = spiceypy.frinfo(code)[:3]
    return {"name": name, "code": int(code), "defined": True, "center": int(cent),
            "class": int(cls), "class_id": int(clsid),
            "class_name": {1: "inertial", 2: "PCK", 3: "CK", 4: "fixed (TK)", 5: "dynamic",
                           6: "switch"}.get(int(cls), "?")}


def daf_segments(path: Path, nd: int = 2, ni: int = 6) -> list[tuple[list[float], list[int]]]:
    """Summaries of every segment of a DAF (SPK, CK): (doubles, integers)."""
    import spiceypy
    h = spiceypy.dafopr(str(path))
    out = []
    try:
        spiceypy.dafbfs(h)
        while spiceypy.daffna():
            dc, ic = spiceypy.dafus(spiceypy.dafgs(nd + (ni + 1) // 2), nd, ni)
            out.append(([float(x) for x in dc], [int(x) for x in ic]))
    finally:
        spiceypy.dafcls(h)
    return out


def ck_header(path: Path) -> list[dict]:
    """Needs the SCLK kernel and the frames loaded (for sct2e / frmnam)."""
    import spiceypy
    rows = []
    for dc, ic in daf_segments(path, 2, 6):
        inst, ref, typ = ic[0], ic[1], ic[2]
        rows.append({"instrument": inst, "ref_frame": spiceypy.frmnam(ref) or str(ref),
                     "type": typ, "has_av": bool(ic[3]),
                     "start_utc": spiceypy.et2utc(spiceypy.sct2e(DAWN, dc[0]), "ISOC", 0),
                     "stop_utc": spiceypy.et2utc(spiceypy.sct2e(DAWN, dc[1]), "ISOC", 0)})
    return _group(rows, ("instrument", "ref_frame", "type"))


def spk_header(path: Path) -> list[dict]:
    import spiceypy
    rows = [{"target": ic[0], "center": ic[1], "frame": spiceypy.frmnam(ic[2]) or str(ic[2]),
             "type": ic[3], "start_utc": spiceypy.et2utc(dc[0], "ISOC", 0),
             "stop_utc": spiceypy.et2utc(dc[1], "ISOC", 0)} for dc, ic in daf_segments(path, 2, 6)]
    return _group(rows, ("target", "center", "frame", "type"))


def _group(rows: list[dict], keys: tuple) -> list[dict]:
    if not rows:
        return []
    df = pd.DataFrame(rows)
    g = df.groupby(list(keys), as_index=False).agg(n_segments=("start_utc", "size"),
                                                   start_utc=("start_utc", "min"),
                                                   stop_utc=("stop_utc", "max"))
    return g.to_dict("records")


def dsk_header(path: Path) -> list[dict]:
    import spiceypy
    from spiceypy.utils.exceptions import NotFoundError
    h = spiceypy.dasopr(str(path))
    out = []
    try:
        try:
            d = spiceypy.dlabfs(h)
        except NotFoundError:
            d = None
        while d is not None:
            g = spiceypy.dskgd(h, d)
            nv, npl = spiceypy.dskz02(h, d)
            out.append({"surface": int(g.surfce), "center": int(g.center),
                        "frame": spiceypy.frmnam(int(g.frmcde)) or str(g.frmcde),
                        "frame_code": int(g.frmcde), "data_type": int(g.dtype),
                        "n_vertices": int(nv), "n_plates": int(npl)})
            try:
                d = spiceypy.dlafns(h, d)
            except NotFoundError:
                d = None
    finally:
        spiceypy.dascls(h)
    return out


def _coverage(kind: str, files: list[str], body: int) -> dict:
    import spiceypy
    win = {}
    for f in files:
        ids = (spiceypy.ckobj(f) if kind == "CK" else spiceypy.spkobj(f))
        if body not in [int(x) for x in ids]:
            continue
        cell = spiceypy.cell_double(COVER_CELL)
        cov = (spiceypy.ckcov(f, body, False, "INTERVAL", 0.0, "TDB", cover=cell) if kind == "CK"
               else spiceypy.spkcov(f, body, cover=cell))
        n = spiceypy.wncard(cov)
        win[f] = [tuple(spiceypy.wnfetd(cov, i)) for i in range(n)]
    return win


def provenance(ets: dict[str, float]) -> dict:
    """Which loaded file supplies each quantity at each epoch (current kernel pool)."""
    import spiceypy
    allk = loaded_kernels("ALL")
    ck = [k["file"] for k in allk if k["type"] == "CK"]
    spk = [k["file"] for k in allk if k["type"] == "SPK"]
    text = [k["file"] for k in allk if k["type"] == "TEXT"]
    dsk = [k["file"] for k in allk if k["type"] == "DSK"]
    win = {"fc2": _coverage("CK", ck, FC2), "sc": _coverage("CK", ck, SC),
           "dawn": _coverage("SPK", spk, DAWN), "vesta": _coverage("SPK", spk, VESTA)}
    # parsed, not a substring search: a kernel that names the variable in its comments only
    # (dawn_v16.tf does) does not set the pole
    pole_files = [f for f in text if "POLE_RA" in cr.read_pck_coefficients(Path(f))]
    per = {}
    for iid, et in ets.items():
        h, descr, _ = spiceypy.spksfs(DAWN, et, 41)
        dc, ic = spiceypy.dafus(descr, 2, 6)
        hv, dv, _ = spiceypy.spksfs(VESTA, et, 41)
        _, icv = spiceypy.dafus(dv, 2, 6)
        by_handle = {k["handle"]: k["file"] for k in allk if k["type"] == "SPK"}
        per[iid] = {"dawn_orbit": by_handle.get(int(h)), "dawn_orbit_center": int(ic[1]),
                    "vesta_ephemeris": by_handle.get(int(hv)), "vesta_center": int(icv[1]),
                    "fc2_pointing": last_covering(ck, win["fc2"], et),
                    "spacecraft_pointing": last_covering(ck, win["sc"], et)}
    fc2 = frame_info("DAWN_FC2")
    return {"metakernels": [k["file"] for k in allk if k["type"] == "META"],
            "dsk_files": dsk, "n_dsk": len(dsk),
            "pole_source_last_loaded": pole_files[-1] if pole_files else None,
            "pole_files_in_load_order": pole_files,
            "pole_pool": {k: [float(x) for x in spiceypy.gdpool(f"BODY2000004_{k}", 0, 40)]
                          for k in ("POLE_RA", "POLE_DEC", "PM")},
            "fc2_frame": fc2,
            "fc2_ck_files": list(win["fc2"]),
            "fc2_pointing_note": ("DAWN_FC2 is a fixed (TK) frame: no CK is used for it; pointing = "
                                  "spacecraft CK x FK alignment") if fc2.get("class") == 4 else "",
            "per_image": per}


def pool_pointing(ets: dict[str, float]) -> dict[str, np.ndarray | None]:
    """DAWN_FC2 -> J2000 per epoch; None where the pool cannot give it (e.g. a CK gap)."""
    import spiceypy
    out = {}
    for i, et in ets.items():
        try:
            out[i] = np.asarray(spiceypy.pxform("DAWN_FC2", "J2000", et))
        except spiceypy.utils.exceptions.SpiceyError as exc:
            out[i] = None
            print(f"pxform DAWN_FC2 at {i}: {getattr(exc, 'short', exc)}", flush=True)
    return out


def _offset_or_gap(Ra, Rb, ifov):
    if Ra is None or Rb is None:
        return {"gap": True}
    return {"gap": False, **rotation_offset_px(Ra, Rb, ifov)}


def snap_epoch(et: float, intervals: np.ndarray, max_dt: float) -> float:
    """et itself if a coverage interval contains it, else the nearest interval end (the
    grv221108 FC2 CK has one near-instant interval per image, ~0.2 s from our mid-exposure
    ET). Raises if that is more than max_dt seconds away."""
    iv = np.asarray(intervals, float).reshape(-1, 2)
    if not len(iv):
        raise ValueError("no coverage intervals")
    if ((iv[:, 0] <= et) & (et <= iv[:, 1])).any():
        return float(et)
    ends = iv.ravel()
    t = float(ends[np.argmin(np.abs(ends - et))])
    if abs(t - et) > max_dt:
        raise ValueError(f"nearest coverage is {t - et:+.3f} s from et {et:.3f} (> {max_dt} s)")
    return t


def fc2_ck_intervals() -> np.ndarray:
    """Coverage of DAWN_FC2 (-203120) in all loaded CKs (TDB, merged)."""
    import spiceypy
    cell = spiceypy.cell_double(COVER_CELL)
    for k in loaded_kernels("CK"):
        if FC2 in [int(x) for x in spiceypy.ckobj(k["file"])]:
            spiceypy.ckcov(k["file"], FC2, False, "INTERVAL", 0.0, "TDB", cover=cell)
    return np.array([spiceypy.wnfetd(cell, i) for i in range(spiceypy.wncard(cell))]).reshape(-1, 2)


SNAP_ALLOWED_S = (0.0, 0.3)   # CK epoch - label mid-exposure ET; measured +0.193 ... +0.204 s


def snap_engine_et_to_fc2_ck(eng, allowed: tuple[float, float] = SNAP_ALLOWED_S) -> dict:
    """Make eng._extract_observation_et return the FC2 CK epoch nearest the label's
    mid-exposure ET (diagnostic re-traces only: the engine code is not changed, the instance
    method is shadowed). Returns the log {label ET: CK epoch}, filled as images are read.

    The grv221108 FC2 CK has one instant per image 0.193-0.204 s after our ET. The snap must
    land in `allowed` (CK epoch - ET, s): an epoch before ET, or more than 0.3 s after it,
    would be another image's instant or a different timing convention, so it raises."""
    iv = fc2_ck_intervals()
    if not len(iv):
        raise RuntimeError("no DAWN_FC2 CK coverage in the pool; nothing to snap to")
    lo, hi = allowed
    orig = eng._extract_observation_et
    log: dict[float, float] = {}

    def snapped(label):
        et = orig(label)
        t = snap_epoch(et, iv, max(abs(lo), abs(hi)))
        if not lo <= t - et <= hi:
            raise ValueError(f"FC2 CK epoch is {t - et:+.3f} s from et {et:.3f}; allowed {allowed}")
        log[float(et)] = t
        return t

    eng._extract_observation_et = snapped
    return log


def ck_coverage(path: Path, inst: int, ets: dict[str, float], window: tuple[float, float]) -> dict:
    """Coverage intervals of one CK for one instrument (TDB; SCLK and LSK loaded), whether
    each epoch is covered and how far the nearest covered time is."""
    import spiceypy
    cov = spiceypy.ckcov(str(path), inst, False, "INTERVAL", 0.0, "TDB",
                         cover=spiceypy.cell_double(COVER_CELL))
    iv = np.array([spiceypy.wnfetd(cov, k) for k in range(spiceypy.wncard(cov))]).reshape(-1, 2)
    def dist(et):
        if not len(iv):
            return float("inf")
        inside = (iv[:, 0] <= et) & (et <= iv[:, 1])
        return 0.0 if inside.any() else float(np.min(np.minimum(abs(iv[:, 0] - et), abs(iv[:, 1] - et))))
    a, b = window
    sel = iv[(iv[:, 1] >= a) & (iv[:, 0] <= b)] if len(iv) else iv
    utc = lambda t: spiceypy.et2utc(float(t), "ISOC", 0)
    return {"n_intervals": int(len(iv)),
            "first_utc": utc(iv[0, 0]) if len(iv) else None, "last_utc": utc(iv[-1, 1]) if len(iv) else None,
            "covered_hours": float((iv[:, 1] - iv[:, 0]).sum() / 3600.0) if len(iv) else 0.0,
            "n_intervals_in_window": int(len(sel)),
            "covered_hours_in_window": float((np.minimum(sel[:, 1], b) - np.maximum(sel[:, 0], a)).sum() / 3600.0)
            if len(sel) else 0.0,
            "window_utc": [utc(a), utc(b)],
            "intervals_in_window_utc": [[utc(x), utc(y)] for x, y in sel[:50]],
            "per_image_gap_s": {i: dist(et) for i, et in ets.items()},
            "interval_midpoints_et": [float(x) for x in (iv.mean(axis=1) if len(iv) else [])]}


def pool_orbit(ets: dict[str, float]) -> dict[str, np.ndarray | None]:
    import spiceypy
    out = {}
    for i, et in ets.items():
        try:
            out[i] = np.asarray(spiceypy.spkpos("DAWN", et, "J2000", "NONE", "VESTA")[0])
        except spiceypy.utils.exceptions.SpiceyError as exc:
            out[i] = None
            print(f"spkpos DAWN at {i}: {getattr(exc, 'short', exc)}", flush=True)
    return out


def orbit_offset_px(p_a: np.ndarray | None, p_b: np.ndarray | None, ifov: float) -> dict:
    """Dawn position change (Vesta-centred, J2000): its component across the line of sight
    moves Vesta on the detector by |d_perp| / range / ifov px."""
    if p_a is None or p_b is None:
        return {"gap": True}
    d = p_b - p_a
    u = p_a / np.linalg.norm(p_a)
    perp = d - np.dot(d, u) * u
    return {"d_km": float(np.linalg.norm(d)), "d_perp_km": float(np.linalg.norm(perp)),
            "d_along_km": float(np.dot(d, u)),
            "shift_px": float(np.linalg.norm(perp) / np.linalg.norm(p_a) / ifov)}


# ---------------------------------------------------------------- the probe
def run(args) -> dict:
    import spiceypy
    cat = pd.read_csv(args.catalog).set_index("image_id")
    missing = sorted(set(args.images) - set(cat.index))
    if missing:
        raise ValueError(f"images not in {args.catalog}: {missing}")
    ets = {i: float(cat.loc[i, "et"]) for i in args.images}
    rep: dict = {"git_commit": cr._git_commit(), "images": list(ets)}

    # headers of the grv221108 kernels (needs LSK, SCLK, frames)
    spiceypy.kclear()
    for k in (SPICE_DIR / "naif0012.tls", SPICE_DIR / "DAWN_203_SCLKSCET.00091.tsc",
              SPICE_DIR / "pck00010.tpc", GRV_DIR / "dawn_v16.tf", SPICE_DIR / "dawn_vesta_v00.tf"):
        spiceypy.furnsh(str(k))
    rep["headers"] = {
        "fc2_ck_local": ck_header(FC2_CK_LOCAL), "fc2_ck_grv": ck_header(GRV_DIR / FC2_CK_NAME),
        "spk_dawn_grv": spk_header(GRV_DIR / "dawn_grv_110723_120725_221108_v1.bsp"),
        "spk_vesta_grv": spk_header(GRV_DIR / "sb_vesta_grv_221108.bsp"),
        "dsk_grv": dsk_header(GRV_DIR / "dawn_vesta_grv_icq0256_v1.bds"),
        "dsk_110825": dsk_header(SPICE_DIR / "vesta_gaskell_256_110825.bds")}
    rep["fc2_ck_identical_to_naif"] = (FC2_CK_LOCAL.read_bytes() == (GRV_DIR / FC2_CK_NAME).read_bytes())

    # 1. dawn_dynamic.tm as the v2 grind loaded it
    spiceypy.kclear()
    spiceypy.furnsh(str(METAKERNEL))
    ks = loaded_kernels()
    ifov = float(spiceypy.gdpool("INS-203120_IFOV", 0, 2)[0])
    rep["dawn_dynamic"] = {
        "counts": pd.Series([k["type"] for k in ks]).value_counts().to_dict(),
        "non_ck_spk": [k["file"] for k in ks if k["type"] not in ("CK", "SPK")],
        "spk": [k["file"] for k in ks if k["type"] == "SPK"],
        "fc2_ck_loaded": any(Path(k["file"]).name == FC2_CK_NAME for k in ks),
        "frames": {n: frame_info(n) for n in ("DAWN_FC2", "DAWN_SPACECRAFT", "IAU_VESTA", "VESTA_FIXED")},
        "fc2_to_spacecraft": np.asarray(spiceypy.pxform("DAWN_FC2", "DAWN_SPACECRAFT", 0.0)).tolist(),
        "ifov_rad": ifov,
        "provenance": provenance(ets)}
    R0 = pool_pointing(ets)
    P0 = pool_orbit(ets)

    # 2a. same pool + the FC2 CK: is it used? The CK has data only at one instant per image
    # (~0.2 s after our ET), so compare at the label ETs and at those CK epochs.
    spiceypy.furnsh(str(FC2_CK_LOCAL))
    iv = fc2_ck_intervals()
    ets_ck = {i: snap_epoch(et, iv, max(SNAP_ALLOWED_S)) for i, et in ets.items()}
    bad = {i: ets_ck[i] - ets[i] for i in ets
           if not SNAP_ALLOWED_S[0] <= ets_ck[i] - ets[i] <= SNAP_ALLOWED_S[1]}
    if bad:
        raise ValueError(f"FC2 CK epochs outside {SNAP_ALLOWED_S} s of the label ET: {bad}")
    R0ck, R0ck_ck = pool_pointing(ets), pool_pointing(ets_ck)
    spiceypy.unload(str(FC2_CK_LOCAL))
    R0_ck, P0_ck = pool_pointing(ets_ck), pool_orbit(ets_ck)      # dawn_dynamic alone
    rep["ck_epoch_minus_label_et_s"] = {i: ets_ck[i] - ets[i] for i in ets}
    rep["et_shift_effect_dawn_dynamic"] = {
        "pointing": {i: _offset_or_gap(R0[i], R0_ck[i], ifov) for i in ets},
        "orbit": {i: orbit_offset_px(P0[i], P0_ck[i], ifov) for i in ets}}

    def _change(a, b):
        return {"per_image": {i: _offset_or_gap(a[i], b[i], ifov) for i in ets},
                "max_abs_matrix_change": float(max(
                    (np.abs(b[i] - a[i]).max() for i in ets if a[i] is not None and b[i] is not None),
                    default=float("nan")))}
    rep["with_fc2_ck_added_to_dawn_dynamic"] = {
        "at_label_et": _change(R0, R0ck), "at_ck_epoch": _change(R0_ck, R0ck_ck)}
    rep["max_abs_matrix_change_ck_added"] = max(
        v["max_abs_matrix_change"] for v in rep["with_fc2_ck_added_to_dawn_dynamic"].values())
    A_tk = np.asarray(rep["dawn_dynamic"]["fc2_to_spacecraft"])   # dawn_v11.tf, fixed
    survey = (float(cat.et.min()), float(cat.et.max()))
    all_ets = {i: float(t) for i, t in cat.et.items()}

    # 2b. the variant metakernels (dawn_v16.tf: FC2 is a CK frame) vs dawn_dynamic.tm
    for name, mk in (("d", args.mk_d), ("e", args.mk_e)):
        spiceypy.kclear()
        spiceypy.furnsh(str(mk))
        Rv, Pv = pool_pointing(ets), pool_orbit(ets)
        Rck, Pck = pool_pointing(ets_ck), pool_orbit(ets_ck)
        ckf = [k["file"] for k in loaded_kernels("CK") if Path(k["file"]).name == FC2_CK_NAME]
        cov = ck_coverage(Path(ckf[-1]), FC2, ets, survey) if ckf else None
        if cov is not None:
            # every PASS Survey image of the catalog: is its epoch covered by the FC2 CK?
            allcov = ck_coverage(Path(ckf[-1]), FC2, all_ets, survey)["per_image_gap_s"]
            cov["n_catalog_images"] = len(allcov)
            cov["n_catalog_images_covered"] = int(sum(v == 0.0 for v in allcov.values()))
            cov["catalog_images_covered"] = sorted(i for i, v in allcov.items() if v == 0.0)
            # the FC2 -> spacecraft alignment this CK carries, against dawn_v11.tf's fixed one,
            # at up to 40 interval midpoints spread over its whole coverage
            mids = cov.pop("interval_midpoints_et")
            pick = mids[:: max(1, len(mids) // 40)]
            al = []
            for t in pick:
                try:   # needs the s/c CK too if the FC2 segments are relative to J2000
                    A = np.asarray(spiceypy.pxform("DAWN_FC2", "DAWN_SPACECRAFT", t))
                except spiceypy.utils.exceptions.SpiceyError:
                    continue
                al.append({"utc": spiceypy.et2utc(t, "ISOC", 0), "et": float(t), **rotation_offset_px(A_tk, A, ifov)})
            cov["alignment_vs_v11_tk"] = al
        res = {"metakernel": str(mk), "frames": {n: frame_info(n) for n in ("DAWN_FC2", "IAU_VESTA")},
               "fc2_ck_coverage": cov,
               "pointing_vs_dawn_dynamic": {i: _offset_or_gap(R0[i], Rv[i], ifov) for i in ets},
               "pointing_at_ck_epoch_vs_dawn_dynamic": {i: _offset_or_gap(R0_ck[i], Rck[i], ifov) for i in ets},
               "orbit_at_ck_epoch_vs_dawn_dynamic": {i: orbit_offset_px(P0_ck[i], Pck[i], ifov) for i in ets},
               "orbit_vs_dawn_dynamic": {i: orbit_offset_px(P0[i], Pv[i], ifov) for i in ets},
               "provenance": provenance(ets)}
        if name == "d":
            # without the CK the v16 FC2 frame has no data at all: proves the CK is what is used
            spiceypy.unload(str(FC2_CK_LOCAL))
            try:
                t_cov = (cov["alignment_vs_v11_tk"][0]["et"] if cov and cov["alignment_vs_v11_tk"]
                         else next(iter(ets_ck.values())))   # an epoch the CK does cover (label ETs are not)
                spiceypy.pxform("DAWN_FC2", "J2000", t_cov)
                res["pxform_without_ck"] = "succeeded (CK NOT required?)"
            except spiceypy.utils.exceptions.SpiceyError as exc:
                res["pxform_without_ck"] = f"fails: {getattr(exc, 'short', '')}"
        if name == "e":
            vsp = GRV_DIR / "sb_vesta_grv_221108.bsp"
            spiceypy.unload(str(vsp))
            Pnv = pool_orbit(ets)
            res["orbit_e_without_sb_vesta_grv"] = {i: orbit_offset_px(Pv[i], Pnv[i], ifov) for i in ets}
            spiceypy.furnsh(str(vsp))
        rep[f"variant_{name}"] = res
    spiceypy.kclear()
    return rep


def _summ(d: dict, key: str) -> dict:
    v = np.array([x[key] for x in d.values() if not x.get("gap")], float)
    n_gap = sum(bool(x.get("gap")) for x in d.values())
    if not len(v):
        return {"n": 0, "n_gap": n_gap}
    return {"n": int(len(v)), "n_gap": n_gap, "median": float(np.median(v)), "max": float(v.max()),
            "min": float(v.min())}


def main(argv=None) -> int:
    from binning_cubes import guard_against_login_node
    guard_against_login_node()
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--catalog", type=Path, default=cr.REPO_ROOT / "outputs/pole_check/catalog.csv")
    p.add_argument("--images", nargs="+", required=True)
    p.add_argument("--mk-d", type=Path, required=True)
    p.add_argument("--mk-e", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args(argv)
    if args.output.exists():
        raise FileExistsError(f"{args.output} exists; use a new name (no overwrite)")
    rep = run(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(rep, indent=1, default=str))
    dd = rep["dawn_dynamic"]
    print("dawn_dynamic.tm kernel counts:", dd["counts"])
    print("non-CK/SPK kernels:\n  " + "\n  ".join(dd["non_ck_spk"]))
    print("FC2 CK listed in dawn_dynamic.tm:", dd["fc2_ck_loaded"])
    for n, f in dd["frames"].items():
        print(f"frame {n}: {f}")
    print("FC2 CK identical to NAIF copy:", rep["fc2_ck_identical_to_naif"])
    for k, v in rep["headers"].items():
        print(f"header {k}:")
        for r in v:
            print("   ", r)
    dt = np.array(list(rep["ck_epoch_minus_label_et_s"].values()))
    print(f"CK epoch minus label mid-exposure ET: {dt.min():+.3f} .. {dt.max():+.3f} s")
    es = rep["et_shift_effect_dawn_dynamic"]
    print(f"effect of that shift alone (dawn_dynamic): pointing px {_summ(es['pointing'], 'boresight_px')}, "
          f"orbit px {_summ(es['orbit'], 'shift_px')}")
    for where, v in rep["with_fc2_ck_added_to_dawn_dynamic"].items():
        print(f"CK added to dawn_dynamic.tm, {where}: max |matrix change| = {v['max_abs_matrix_change']}"
              f" | boresight px {_summ(v['per_image'], 'boresight_px')}")
    for name in ("d", "e"):
        r = rep[f"variant_{name}"]
        print(f"variant {name}: FC2 frame {r['frames']['DAWN_FC2']}")
        print(f"  pointing vs dawn_dynamic: boresight px {_summ(r['pointing_vs_dawn_dynamic'], 'boresight_px')}"
              f" twist edge px {_summ(r['pointing_vs_dawn_dynamic'], 'twist_edge_px')}")
        cv = r["fc2_ck_coverage"]
        if cv:
            print(f"  FC2 CK coverage: {cv['n_intervals']} intervals {cv['first_utc']} .. {cv['last_utc']}, "
                  f"{cv['covered_hours']:.1f} h; in Survey window {cv['window_utc']}: {cv['n_intervals_in_window']} "
                  f"intervals, {cv['covered_hours_in_window']:.2f} h; catalog images covered "
                  f"{cv['n_catalog_images_covered']}/{cv['n_catalog_images']}")
            print("  per-image gap to nearest FC2 CK data (s):",
                  {k[:12]: round(v) for k, v in cv["per_image_gap_s"].items()})
            al = cv["alignment_vs_v11_tk"]
            if al:
                print(f"  CK FC2->spacecraft alignment vs dawn_v11.tf TK, {len(al)} epochs: boresight px "
                      f"{_summ({a['utc']: a for a in al}, 'boresight_px')}, twist edge px "
                      f"{_summ({a['utc']: a for a in al}, 'twist_edge_px')}")
                for a in al[:: max(1, len(al) // 8)]:
                    print(f"    {a['utc']}: dx {a['boresight_dx_px']:+.2f} dy {a['boresight_dy_px']:+.2f} "
                          f"twist {a['twist_deg']:+.4f} deg")
        for i, x in r["pointing_vs_dawn_dynamic"].items():
            if x.get("gap"):
                print(f"    {i}: no FC2 pointing (CK gap)")
                continue
            print(f"    {i}: dx {x['boresight_dx_px']:+.2f} dy {x['boresight_dy_px']:+.2f} "
                  f"twist {x['twist_deg']:+.4f} deg ({x['twist_edge_px']:.2f} px at edge)")
        pc = r["pointing_at_ck_epoch_vs_dawn_dynamic"]
        print(f"  AT THE CK EPOCH, FC2 pointing vs dawn_dynamic (s/c CK x v11 TK): boresight px "
              f"{_summ(pc, 'boresight_px')}, twist edge px {_summ(pc, 'twist_edge_px')}")
        for i, x in pc.items():
            if not x.get("gap"):
                print(f"    {i}: dx {x['boresight_dx_px']:+.2f} dy {x['boresight_dy_px']:+.2f} "
                      f"twist {x['twist_deg']:+.4f} deg ({x['twist_edge_px']:.2f} px at edge)")
        print(f"  AT THE CK EPOCH, orbit: shift px {_summ(r['orbit_at_ck_epoch_vs_dawn_dynamic'], 'shift_px')}")
        print(f"  orbit vs dawn_dynamic: shift px {_summ(r['orbit_vs_dawn_dynamic'], 'shift_px')} "
              f"d km {_summ(r['orbit_vs_dawn_dynamic'], 'd_km')}")
        if "pxform_without_ck" in r:
            print("  pxform DAWN_FC2 without the CK:", r["pxform_without_ck"])
        if "orbit_e_without_sb_vesta_grv" in r:
            print("  e minus sb_vesta_grv: shift px", _summ(r["orbit_e_without_sb_vesta_grv"], "shift_px"))
        pv = r["provenance"]
        print(f"  DSK {pv['dsk_files']}; pole from {pv['pole_source_last_loaded']}")
        for i, x in list(pv["per_image"].items())[:3]:
            print(f"    {i}: {json.dumps({k: (Path(v).name if isinstance(v, str) else v) for k, v in x.items()})}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
