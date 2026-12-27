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
                              kernel_fingerprint: str) -> dict:
    """Raise RegistrationGateError unless this grind may start. Returns what was decided.

    * ELLIPSOID grinds are exempt (no topography to register).
    * A run of <= PILOT_MAX_IMAGES images without a gate is a pilot: allowed, logged.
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
        raise RegistrationGateError(
            f"{n_images} images to grind and no --registration-gate. Run a pilot of <= "
            f"{PILOT_MAX_IMAGES} images (the phase's gate images), then "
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
                metakernel_path: str | Path, surface_method: str) -> dict:
    """require_registration_gate for a grind about to run on image_paths: loads the kernels
    the grind will load (same engine, same metakernel preference), takes their fingerprint
    and the code commit, then unloads them again (the worker pool loads its own). Clears
    the kernel pool first: call it before anything else loads kernels."""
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
    out = require_registration_gate(gate_path, phases=phases, n_images=len(image_paths),
                                    surface_method=surface_method, code_commit=commit,
                                    kernel_fingerprint=fp)
    return {**out, "kernel_fingerprint": fp, "code_commit": commit}
