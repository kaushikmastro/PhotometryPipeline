"""Registration gate ("crater check"): no DSK grind without a passing pilot.

Why: the Survey v2 geometry put interior topography ~12 km (median 47 px) from where the
raw images show it (CLAUDE.md, "Pole / registration check", Dec 2026). Neither the
orientation check (corr with Lommel-Seeliger, lit-mask IoU) nor any unit test can see a
shift of that kind: it needs the measured craters compared with the model's. This module
decides whether a grind may start; the measurement itself is
``scripts/diagnostics/crater_check.py`` (band-passed masked NCC between the raw image and
a Hapke model image rendered from the geometry, from check_registration.py).

Workflow (CLAUDE.md, "Registration gate"):
  1. pilot: run_geometry.py on <= PILOT_MAX_IMAGES images of one phase (the phase's gate
     images, GATE_IMAGES) into a pilot output directory;
  2. crater_check.py on the pilot geometry writes a gate JSON with the verdict and the
     provenance the pilot parquets carry (kernel fingerprint, code commit, surface method,
     phase, sample axis);
  3. the grind: run_geometry.py --registration-gate <gate JSON>. It refuses to start unless
     the verdict is PASS and the gate was made with the same kernels, code commit, surface
     method and phase as the grind it is about to run.

Rule (fixed Dec 23 2026, before any variant passed): at least GATE_MIN_IMAGES images; at
least GATE_MIN_ACCEPTED_FRACTION of them give an accepted interior match
(check_registration.accept_interior); the median |shift| of the accepted ones is <=
GATE_MAX_MEDIAN_SHIFT_PX. Do not loosen these to let a grind through.
"""

from __future__ import annotations

import json
import logging
import math
from pathlib import Path

GATE_MAX_MEDIAN_SHIFT_PX = 3.0
GATE_MIN_IMAGES = 5
GATE_MIN_ACCEPTED_FRACTION = 0.8
PILOT_MAX_IMAGES = 10
# Ledger of the images ungated pilot calls have reserved in an output directory (check_grind).
PILOT_LEDGER = ".ungated_pilot_images"
GATE_SCHEMA = 1

# Fixed gate images per phase. Survey: B/C/D/F version letters, DOY 2011-224..241, all with
# strong interior structure (a1 re-trace peaks 0.78-0.88). HAMO/LAMO: none yet; give
# --images to crater_check.py until a set is fixed here.
GATE_IMAGES: dict[str, tuple[str, ...]] = {
    "survey": (
        "FC21B0004033_11224052401F1F",
        "FC21B0004516_11226151409F1D",
        "FC21B0005087_11230053333F1B",
        "FC21B0006525_11238221117F1B",
        "FC21B0006713_11241161536F1C",
    ),
}

# Fixed ungated pilot sets per phase: the images the engine gate traces
# (scripts/submit/submit_engine_gate.sh). Survey: the 20 images of the re-trace test (10 of the
# Dec 23 re-trace, incl. the 5 GATE_IMAGES, + 10 with a limb), needed for the rotation test of
# check_registration.py. An ungated DSK run may hold more than PILOT_MAX_IMAGES images only if
# all of them are in this set.
PILOT_IMAGES: dict[str, tuple[str, ...]] = {
    "survey": tuple(sorted((
        "FC21B0005087_11230053333F1B", "FC21B0006517_11238210317F1B", "FC21B0006525_11238221117F1B",
        "FC21B0006713_11241161536F1C", "FC21B0004223_11224173543F1C", "FC21B0004073_11224092401F1F",
        "FC21B0004033_11224052401F1F", "FC21B0004516_11226151409F1D", "FC21B0004674_11227025424F1D",
        "FC21B0005047_11230013331F1B", "FC21B0004995_11229200826F1B", "FC21B0006297_11236132529F1B",
        "FC21B0006544_11239010617F1B", "FC21B0004350_11224194019F1C", "FC21B0004767_11227155132F1C",
        "FC21B0004523_11226160129F1D", "FC21B0004657_11227012924F1D", "FC21B0004670_11227023424F1D",
        "FC21B0003937_11223185253F1F", "FC21B0003947_11223200213F1F",
    ))),
}

# Orientation-metadata keys a pilot's parquets must agree on, and that a grind must match.
PROVENANCE_KEYS = ("phase", "sample_axis", "sample_axis_source", "code_commit",
                   "surface_method", "kernel_fingerprint")


class RegistrationGateError(RuntimeError):
    """The grind may not start: no gate, a failed gate, or a gate for something else."""


def gate_verdict(shifts_px, accepted) -> dict:
    """PASS / FAIL of the gate rule for per-image interior shifts (px) and acceptance flags."""
    shifts = [float(s) for s in shifts_px]
    acc = [bool(a) for a in accepted]
    if len(shifts) != len(acc):
        raise ValueError("shifts and accepted differ in length")
    n = len(shifts)
    good = [s for s, a in zip(shifts, acc) if a and math.isfinite(s)]
    good_sorted = sorted(good)
    k = len(good_sorted)
    median = (float("nan") if k == 0 else
              good_sorted[k // 2] if k % 2 else 0.5 * (good_sorted[k // 2 - 1] + good_sorted[k // 2]))
    reasons = []
    if n < GATE_MIN_IMAGES:
        reasons.append(f"{n} images < {GATE_MIN_IMAGES}")
    if k < math.ceil(GATE_MIN_ACCEPTED_FRACTION * n) or k == 0:
        reasons.append(f"{k}/{n} accepted interior matches < {GATE_MIN_ACCEPTED_FRACTION:.0%}")
    if not (median <= GATE_MAX_MEDIAN_SHIFT_PX):
        reasons.append(f"median shift {median:.2f} px > {GATE_MAX_MEDIAN_SHIFT_PX} px")
    return {"verdict": "FAIL" if reasons else "PASS", "reasons": reasons, "n_images": n,
            "n_accepted": k, "median_shift_px": median, "rule": gate_rule()}


def gate_rule() -> dict:
    return {"max_median_shift_px": GATE_MAX_MEDIAN_SHIFT_PX, "min_images": GATE_MIN_IMAGES,
            "min_accepted_fraction": GATE_MIN_ACCEPTED_FRACTION, "schema": GATE_SCHEMA}


def common_provenance(orientations: list[dict]) -> dict:
    """The provenance shared by every pilot parquet; raises if they disagree or lack a key
    (geometry made before the kernel fingerprint existed cannot license a grind)."""
    if not orientations:
        raise RegistrationGateError("no pilot geometry")
    out = {}
    for k in PROVENANCE_KEYS:
        vals = {o.get(k) for o in orientations}
        if len(vals) != 1 or None in vals:
            raise RegistrationGateError(f"pilot parquets disagree on or lack {k!r}: {sorted(map(str, vals))}")
        out[k] = vals.pop()
    return out


def require_registration_gate(gate_path: str | Path | None, *, phases: set[str | None],
                              n_images: int, surface_method: str, code_commit: str,
                              kernel_fingerprint: str, image_ids=None) -> dict:
    """Raise RegistrationGateError unless this grind may start. Returns what was decided.

    n_images / image_ids: the unique images in scope, i.e. this call's worklist plus every
    geometry parquet already in its output directory (check_grind), so a grind split into
    calls of <= PILOT_MAX_IMAGES is still counted as one grind.

    * ELLIPSOID grinds are exempt (no topography to register).
    * Without a gate: a pilot, allowed and logged, if n_images <= PILOT_MAX_IMAGES or if
      every image in scope is in the phase's fixed PILOT_IMAGES set (one phase only).
    * Otherwise gate_path must be a PASS gate made with the same phase, surface method,
      code commit and kernel fingerprint, from pilot geometry traced with the phase table's
      column direction (not a diagnostic override)."""
    if "DSK" not in surface_method.upper():
        logging.info("Registration gate: %s grind, exempt (no topography)", surface_method)
        return {"status": "exempt", "reason": surface_method}
    if gate_path is None:
        if n_images <= PILOT_MAX_IMAGES:
            logging.warning("Registration gate: PILOT run (%d images <= %d), not gated. Run "
                            "scripts/diagnostics/crater_check.py on its output before any grind.",
                            n_images, PILOT_MAX_IMAGES)
            return {"status": "pilot", "n_images": n_images}
        fixed = PILOT_IMAGES.get(next(iter(phases)), ()) if len(phases) == 1 else ()
        if image_ids is not None and fixed and len(set(image_ids)) == n_images \
                and set(image_ids) <= set(fixed):
            logging.warning("Registration gate: PILOT run on %d of the phase's fixed PILOT_IMAGES, "
                            "not gated.", n_images)
            return {"status": "pilot", "n_images": n_images, "pilot_set": "PILOT_IMAGES"}
        raise RegistrationGateError(
            f"{n_images} images in scope (this call's worklist + the geometry already in its "
            f"output directory) and no --registration-gate. Run a pilot of <= "
            f"{PILOT_MAX_IMAGES} images (the phase's gate images) or of the phase's PILOT_IMAGES "
            "into a new directory, then "
            "scripts/diagnostics/crater_check.py on it, and pass its gate JSON. "
            "See CLAUDE.md, 'Registration gate'.")
    gate = json.loads(Path(gate_path).read_text())
    problems = []
    if gate.get("verdict") != "PASS":
        problems.append(f"verdict {gate.get('verdict')!r} ({'; '.join(gate.get('reasons', []))})")
    if gate.get("rule") != gate_rule():
        problems.append(f"gate rule {gate.get('rule')} is not the current rule {gate_rule()}")
    if gate.get("licenses_grind") is not True:
        problems.append("gate JSON does not say licenses_grind: true (crater_check.py output only)")
    prov = gate.get("provenance", {})
    rows = gate.get("images") or []
    ids = {r.get("image_id") for r in rows}
    fixed = set(GATE_IMAGES.get(prov.get("phase"), ()))
    if fixed and ids != fixed:
        problems.append(f"gate images {sorted(map(str, ids))} are not the phase's fixed "
                        f"GATE_IMAGES {sorted(fixed)}")
    not_pass = sorted(str(r.get("image_id")) for r in rows if r.get("orientation_status") != "PASS")
    if not rows or not_pass:
        problems.append(f"gate images without orientation PASS: {not_pass or 'no image list'}")
    if prov.get("sample_axis_source") != "phase_table":
        problems.append("pilot traced with a sample-axis override, not the phase table")
    if len(phases) != 1 or prov.get("phase") not in phases:
        problems.append(f"grind phases {sorted(map(str, phases))} vs gate phase {prov.get('phase')!r}")
    for key, mine in (("surface_method", surface_method), ("code_commit", code_commit),
                      ("kernel_fingerprint", kernel_fingerprint)):
        if prov.get(key) != mine:
            problems.append(f"{key}: gate {prov.get(key)!r} vs this grind {mine!r}")
    if problems:
        raise RegistrationGateError(f"registration gate {gate_path} does not allow this grind: "
                                    + " | ".join(problems))
    logging.info("Registration gate PASS (%s): median shift %.2f px, %d/%d accepted",
                 gate_path, gate["median_shift_px"], gate["n_accepted"], gate["n_images"])
    return {"status": "pass", "gate": str(gate_path)}


def check_grind(gate_path: str | Path | None, image_paths, *, data_root: str | Path,
                metakernel_path: str | Path, surface_method: str,
                output_root: str | Path) -> dict:
    """require_registration_gate for a grind about to run on image_paths: loads the kernels
    the grind will load (same engine, same metakernel preference), takes their fingerprint
    and the code commit, then unloads them again (the worker pool loads its own). Clears
    the kernel pool first: call it before anything else loads kernels.

    output_root: the run's output directory. The images in scope are the worklist plus every
    geometry parquet already under it (images_in_scope) plus, for an ungated DSK run, the
    images earlier or concurrent ungated calls reserved in its ledger (_ungated_pilot), so a
    grind cannot be split into ungated calls of <= PILOT_MAX_IMAGES into the same directory,
    in sequence or in parallel."""
    import spiceypy

    from photometry_etl.etl.geometry_engine import GeometryEngine, kernel_fingerprint

    image_paths = list(image_paths)
    phases = {GeometryEngine._strict_phase_from_image_path(Path(p)) for p in image_paths}
    spiceypy.kclear()          # fingerprint exactly the pool a fresh worker loads
    eng = GeometryEngine(data_root=data_root, metakernel_path=metakernel_path,
                         surface_intercept_method=surface_method,
                         output_subdir="UNUSED_registration_gate_never_written")
    try:
        fp = kernel_fingerprint()["sha256"]
        commit = eng.code_commit
    finally:
        spiceypy.kclear()
    kw = dict(phases=phases, surface_method=surface_method, code_commit=commit,
              kernel_fingerprint=fp)
    if gate_path is not None or "DSK" not in surface_method.upper():
        scope = images_in_scope(image_paths, output_root)
        out = require_registration_gate(gate_path, n_images=len(scope), image_ids=scope, **kw)
    else:
        out = _ungated_pilot(image_paths, output_root, kw)
    return {**out, "kernel_fingerprint": fp, "code_commit": commit}


def _ungated_pilot(image_paths, output_root, kw) -> dict:
    """An ungated DSK run: decide under an exclusive lock on the output directory's ledger
    (PILOT_LEDGER), counting the images already reserved there by earlier or concurrent
    ungated calls together with the parquets on disk and this call's worklist; if allowed,
    reserve this call's images before releasing the lock. So parallel pilots into one
    directory cannot each see an empty directory and together exceed the limit."""
    import fcntl
    import os

    root = Path(output_root)
    root.mkdir(parents=True, exist_ok=True)
    with open(root / PILOT_LEDGER, "a+") as fh:
        try:
            fcntl.flock(fh, fcntl.LOCK_EX)
        except OSError as exc:
            raise RegistrationGateError(
                f"cannot lock {root / PILOT_LEDGER} ({exc}); an ungated pilot needs it. "
                "Pass a --registration-gate, or run the pilot on a node-local directory.") from exc
        fh.seek(0)
        reserved = {line.strip() for line in fh if line.strip()}
        scope = sorted(set(images_in_scope(image_paths, root)) | reserved)
        out = require_registration_gate(None, n_images=len(scope), image_ids=scope, **kw)
        new = sorted({Path(p).stem for p in image_paths} - reserved)
        fh.write("".join(f"{i}\n" for i in new))
        fh.flush()
        os.fsync(fh.fileno())
    return out


def images_in_scope(image_paths, output_root: str | Path) -> list[str]:
    """Unique image ids a run covers: the stems of image_paths plus every
    <image_id>_geometry.parquet already anywhere under output_root (the gate counts these
    together, so splitting a grind into small calls into one directory does not help)."""
    ids = {Path(p).stem for p in image_paths}
    root = Path(output_root)
    if root.exists():
        ids |= {p.name[: -len("_geometry.parquet")] for p in root.rglob("*_geometry.parquet")}
    return sorted(ids)
