"""Shape-resolution test helpers: provenance check, timing, residual budget (no data, no fit)."""
import copy
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]


def _load(rel):
    spec = importlib.util.spec_from_file_location(Path(rel).stem, REPO / rel)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[Path(rel).stem] = mod
    spec.loader.exec_module(mod)
    return mod


sr = _load("scripts/diagnostics/shape_resolution.py")
fs = _load("scripts/analysis/fit_shape_resolution.py")
IDS = ["FC21B0000001_11230000000F1B", "FC21B0000002_11230000001F1C"]


def _metas():
    return {q: {i: {"image_id": i, "status": "PASS", "code_commit": "abc", "kernel_fingerprint": f"fp{q}",
                    "metakernel_sha256": f"mk{q}", "kernels": ["a.tls", "p.tpc", f"dawn_vesta_grv_icq{q}_v1.bds"],
                    "shape_pole_pair": {"dsk": f"dawn_vesta_grv_icq{q}_v1.bds", "pck_sha256": "p"},
                    "surface_method": "DSK/UNPRIORITIZED", "sample_axis": "col0_minus_x",
                    "sample_axis_source": "phase_table", "time_rule": "t", "phase": "survey",
                    "et": n, "et_label": n, "ck_snap_s": 0.0} for n, i in enumerate(IDS)}
            for q in ("0256", "0512")}


def test_check_accepts_sets_that_differ_only_in_the_dsk():
    assert sr.check_shapes(IDS, _metas()) == []


@pytest.mark.parametrize("change, match", [
    (lambda m: m["0512"].pop(IDS[1]), "images differ"),
    (lambda m: m["0512"][IDS[0]].update(status="FLAGGED"), "orientation FLAGGED"),
    (lambda m: m["0512"].update({IDS[0]: copy.deepcopy(m["0256"][IDS[0]])}), "values of kernel_fingerprint"),
    (lambda m: m["0512"][IDS[0]].update(image_id=IDS[1]), "metadata is of"),
    (lambda m: m["0512"][IDS[0]].update(et=9.0), "'et'"),
    (lambda m: [o.update(kernels=["b.tls", *o["kernels"][1:]]) for o in m["0512"].values()], "non-DSK kernels"),
    (lambda m: [o["shape_pole_pair"].update(pck_sha256="z") for o in m["0512"].values()], "pole file"),
    (lambda m: m.update({"0512": copy.deepcopy(m["0256"])}), "DSK is"),
])
def test_check_catches_mixed_or_different_inputs(change, match):
    m = _metas()
    change(m)
    assert any(match in b for b in sr.check_shapes(IDS, m)), sr.check_shapes(IDS, m)


def test_image_seconds_pairs_start_and_save():
    i = IDS[0]
    log = (f"2026-12-29 10:00:00,500 - INFO - Computing geometry for image: {i}\nnoise\n"
           f"2026-12-29 10:05:01,000 - INFO - Saved geometry table: /x/{i}_geometry.parquet (3 rows)\n"
           f"2026-12-29 10:05:02,000 - INFO - Computing geometry for image: {IDS[1]}\n")
    assert sr.image_seconds(log) == {i: 300.5}


def test_residual_budget_separates_additive_trends_from_the_rest():
    rng = np.random.default_rng(0)
    i, e, p = (rng.uniform(0, 50, 4000) for _ in range(3))
    obs = np.full(4000, 0.1)
    trend = 0.004 * (i // 10) - 0.003 * (e // 10) + 0.002 * (p // 10)
    rad = [np.deg2rad(x) for x in (i, e, p)]
    std, n = np.full(4000, 0.01), np.full(4000, 100)
    b = fs.residual_budget(trend, obs, *rad, std, n)
    assert b["leftover_pct"] < 1e-6                         # 10 cycles converge for independent axes
    assert b["noise_pct"] == pytest.approx(1.0)             # 100 * (0.01 / 10) / 0.1
    white = rng.normal(0, 0.005, 4000)
    b = fs.residual_budget(trend + white, obs, *rad, std, n)
    assert b["leftover_pct"] == pytest.approx(5.0, rel=0.05)    # rms 0.005 / 0.1; sampling ~1 %
    cv = 100 * np.sqrt(np.mean((trend + white) ** 2)) / 0.1
    assert np.hypot(b["leftover_pct"], b["geometry_part_pct"]) == pytest.approx(cv)


def test_settings_differences_ignores_only_the_input_dir_and_time():
    a = {"input_dir": "/a", "built_utc": "1", "min_iof_cos": 0.0, "image_ids_sha256": "x"}
    assert fs.settings_differences({"a": a, "b": {**a, "input_dir": "/b", "built_utc": "2"}}) == []
    assert fs.settings_differences({"a": a, "b": {**a, "image_ids_sha256": "y"}})
    assert fs.settings_differences({"a": a, "b": {**a, "min_iof_cos": 0.0156}})
