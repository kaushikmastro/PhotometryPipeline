"""Tests for kernel_probe.py, the metakernel variants of pole_retrace.py and the multi-line
PCK reader of check_registration.py (pure functions and an in-memory kernel pool only; no
/scratch, no real kernels)."""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts" / "diagnostics"))


def _load(name):
    spec = importlib.util.spec_from_file_location(name, REPO / f"scripts/diagnostics/{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


kp = _load("kernel_probe")
pr = _load("pole_retrace")
cr = kp.cr

# Same layout as dawn_vesta_grv221108_v1.tpc (values over several lines, D exponents)
GRV_LIKE = """KPL/PCK
\\begintext
   BODY2000004_POLE_RA = ( 1.0 )   (comment block: must be ignored)
      \\begindata

         BODY2000004_POLE_RA          = (   309.06109533038847
                                             -0.2252128522309539
                                              0.0002980197183368481        )
         BODY2000004_POLE_DEC         = (    42.23238610238792
                                             -0.0521838177833105
                                              0.0001118346176992791        )
         BODY2000004_PM               = (   284.643097580454
                                           1617.333129223909
                                              5.2334553D-12                )
         BODY2000004_NUT_PREC_ANGLES  = (    26.566509485 19838.878002637
                                           168.026198470   9919.202187455 )
         BODY2000004_NUT_PREC_RA      = (    0.000658148       0.000377107 )
         BODY2000004_NAME_NOTE        = 'not numeric'

      \\begintext
"""
UNIFORM = ("\\begindata\nBODY2000004_POLE_RA  = ( 309.031 0.0 0.0 )\n"
           "BODY2000004_POLE_DEC = ( 42.235 0.0 0.0 )\n"
           "BODY2000004_PM       = ( 292.0 1617.332776 0.0 )\n\\begintext\n")


def test_read_pck_coefficients_multiline_values(tmp_path):
    p = tmp_path / "grv.tpc"
    p.write_text(GRV_LIKE)
    c = cr.read_pck_coefficients(p)
    assert c["POLE_RA"] == [309.06109533038847, -0.2252128522309539, 0.0002980197183368481]
    assert c["PM"] == [284.643097580454, 1617.333129223909, 5.2334553e-12]
    assert c["NUT_PREC_ANGLES"] == [26.566509485, 19838.878002637, 168.026198470, 9919.202187455]
    assert "NAME_NOTE" not in c                       # string values are not orientation data
    # the old single-line reader returned only the first line: w0 and no rate
    assert cr.read_pck_orientation(p) == {"ra": 309.06109533038847, "dec": 42.23238610238792,
                                          "w0": 284.643097580454, "wdot": 1617.333129223909}


def test_read_pck_coefficients_append_and_unterminated(tmp_path):
    p = tmp_path / "x.tpc"
    p.write_text("\\begindata\nBODY2000004_PM = ( 1.0 2.0 )\nBODY2000004_PM += ( 3.0 )\n"
                 "BODY2000004_POLE_RA = 5.0\n\\begintext\n")
    c = cr.read_pck_coefficients(p)
    assert c["PM"] == [1.0, 2.0, 3.0] and c["POLE_RA"] == [5.0]
    p.write_text("\\begindata\nBODY2000004_PM = ( 1.0\n 2.0\n")
    with pytest.raises(ValueError, match="unterminated"):
        cr.read_pck_coefficients(p)


def test_pck_is_uniform_rotation(tmp_path):
    a, g = tmp_path / "a1.tpc", tmp_path / "grv.tpc"
    a.write_text(UNIFORM)
    g.write_text(GRV_LIKE)
    assert cr.pck_is_uniform_rotation(a)
    assert not cr.pck_is_uniform_rotation(g)          # pole rates and nutation terms
    r = tmp_path / "rate.tpc"
    r.write_text(UNIFORM.replace("( 42.235 0.0 0.0 )", "( 42.235 -0.05 0.0 )"))
    assert not cr.pck_is_uniform_rotation(r)


IFOV = 93.7e-6


@pytest.mark.parametrize("rotvec", [[1e-4, 0, 0], [0, -2e-4, 0], [0, 0, 3e-4], [5e-5, 7e-5, -4e-5]])
def test_rotation_offset_px_matches_explicit_projection(rotvec):
    """A direction on camera a's boresight, expressed in camera b: its pinhole position in
    px must be the reported boresight offset. First order in |r| (<= 3e-4 rad): the
    neglected second-order terms are |r|^2/ifov ~ 1e-3 px."""
    Ra = Rotation.from_euler("ZXZ", [10, 20, 30], degrees=True).as_matrix()
    D = Rotation.from_rotvec(rotvec).as_matrix()     # camera b in camera a axes
    Rb = Ra @ D
    o = kp.rotation_offset_px(Ra, Rb, IFOV)
    v_b = Rb.T @ Ra @ np.array([0.0, 0.0, 1.0])
    assert o["boresight_dx_px"] == pytest.approx(v_b[0] / v_b[2] / IFOV, abs=2e-3)
    assert o["boresight_dy_px"] == pytest.approx(v_b[1] / v_b[2] / IFOV, abs=2e-3)
    assert o["twist_edge_px"] == pytest.approx(abs(rotvec[2]) * 512, rel=1e-9)
    assert o["angle_deg"] == pytest.approx(np.rad2deg(np.linalg.norm(rotvec)), rel=1e-9)
    assert kp.rotation_offset_px(Ra, Ra, IFOV)["boresight_px"] == 0.0


def test_orbit_offset_px():
    p = np.array([3000.0, 0.0, 0.0])
    o = kp.orbit_offset_px(p, p + [5.0, 0.3, 0.4], IFOV)
    assert o["d_perp_km"] == pytest.approx(0.5, rel=1e-12)
    assert o["d_along_km"] == pytest.approx(5.0, rel=1e-12)
    assert o["shift_px"] == pytest.approx(0.5 / 3000.0 / IFOV, rel=1e-12)


def test_last_covering_prefers_later_loads():
    w = {"a": [(0.0, 10.0)], "b": [(5.0, 6.0)], "c": [(20.0, 30.0)]}
    assert kp.last_covering(["a", "b", "c"], w, 5.5) == "b"
    assert kp.last_covering(["a", "b", "c"], w, 7.0) == "a"
    assert kp.last_covering(["b", "a"], w, 5.5) == "a"
    assert kp.last_covering(["a", "b"], w, 15.0) is None


SRC_MK = """KPL/MK
\\begindata
PATH_VALUES = ( '/x/spice_kernels' )
PATH_SYMBOLS = ( 'SPICE' )
KERNELS_TO_LOAD = (
  '$SPICE/naif0012.tls',
  '$SPICE/pck00010.tpc',
  '$SPICE/dawn_v11.tf',
  '$SPICE/dawn_vesta_v00.tf',
  '$SPICE/ck/dawn_sc_110815_110821.bc',
  '$SPICE/vesta_gaskell_256_110825.bds'
)
\\begintext
"""


def test_parse_metakernel():
    paths, syms, ks = kp.parse_metakernel(SRC_MK)
    assert paths == ["/x/spice_kernels"] and syms == ["SPICE"]
    assert ks[0] == "$SPICE/naif0012.tls" and ks[-1].endswith(".bds") and len(ks) == 6


def test_build_metakernel_variants():
    d = kp.parse_metakernel(pr.build_metakernel(SRC_MK, "d", Path("/g"), Path("/r")))
    e = kp.parse_metakernel(pr.build_metakernel(SRC_MK, "e", Path("/g"), Path("/r")))
    for paths, syms, ks in (d, e):
        assert syms == ["SPICE", "GRV", "RT"] and paths == ["/x/spice_kernels", "/g", "/r"]
        assert "$SPICE/dawn_v11.tf" not in ks and ks[2] == "$GRV/dawn_v16.tf"   # same position
        assert len([k for k in ks if k.endswith(".bds")]) == 1
    dk, ek = d[2], e[2]
    assert dk[-2:] == ["$SPICE/dawn_fc2_110723_120725_grv221108_v1.bc", "$RT/vesta_pole_test_a1.tpc"]
    assert "$SPICE/vesta_gaskell_256_110825.bds" in dk
    assert "$SPICE/vesta_gaskell_256_110825.bds" not in ek
    assert ek[-5:] == ["$GRV/dawn_fc2_110723_120725_grv221108_v1.bc",
                       "$GRV/dawn_grv_110723_120725_221108_v1.bsp", "$GRV/sb_vesta_grv_221108.bsp",
                       "$GRV/dawn_vesta_grv221108_v1.tpc", "$GRV/dawn_vesta_grv_icq0256_v1.bds"]
    # everything else of the source is kept, in order
    assert [k for k in ek if k.startswith("$SPICE")] == ["$SPICE/naif0012.tls", "$SPICE/pck00010.tpc",
                                                         "$SPICE/dawn_vesta_v00.tf",
                                                         "$SPICE/ck/dawn_sc_110815_110821.bc"]


def test_build_metakernel_refuses_unexpected_sources():
    two_dsk = SRC_MK.replace("'$SPICE/naif0012.tls',", "'$SPICE/naif0012.tls',\n  '$SPICE/other.bds',")
    with pytest.raises(ValueError):
        pr.build_metakernel(two_dsk, "e", Path("/g"), Path("/r"))
    with pytest.raises(ValueError):
        pr.build_metakernel(SRC_MK.replace("dawn_v11.tf", "dawn_v12.tf"), "d", Path("/g"), Path("/r"))
    has_ck = SRC_MK.replace("'$SPICE/naif0012.tls',",
                            "'$SPICE/naif0012.tls',\n  '$SPICE/dawn_fc2_110723_120725_grv221108_v1.bc',")
    with pytest.raises(ValueError):
        pr.build_metakernel(has_ck, "d", Path("/g"), Path("/r"))


def test_check_orientation_pool(tmp_path):
    """The pool must hold exactly the PCK's values: passes after loading it, fails once a
    later kernel changes one coefficient (later loads win)."""
    spiceypy = pytest.importorskip("spiceypy")
    g = tmp_path / "grv.tpc"
    g.write_text(GRV_LIKE)
    spiceypy.kclear()
    try:
        spiceypy.furnsh(str(g))
        got = pr.check_orientation_pool(g)
        assert got["PM"][2] == 5.2334553e-12 and len(got["NUT_PREC_ANGLES"]) == 4
        x = tmp_path / "override.tpc"
        x.write_text("\\begindata\nBODY2000004_POLE_DEC = ( 42.2228 0.0 0.0 )\n\\begintext\n")
        spiceypy.furnsh(str(x))
        with pytest.raises(RuntimeError, match="POLE_DEC"):
            pr.check_orientation_pool(g)
    finally:
        spiceypy.kclear()


def test_snap_epoch():
    iv = np.array([[100.0, 100.0], [200.0, 200.004], [300.0, 310.0]])
    assert kp.snap_epoch(305.0, iv, 1.0) == 305.0            # inside an interval: unchanged
    assert kp.snap_epoch(200.002, iv, 1.0) == 200.002
    assert kp.snap_epoch(99.8, iv, 1.0) == 100.0             # nearest instant
    assert kp.snap_epoch(200.2, iv, 1.0) == 200.004
    assert kp.snap_epoch(299.5, iv, 1.0) == 300.0
    with pytest.raises(ValueError, match="nearest coverage"):
        kp.snap_epoch(150.0, iv, 1.0)
    with pytest.raises(ValueError):
        kp.snap_epoch(1.0, np.empty((0, 2)), 1.0)


def test_snap_engine_et_to_fc2_ck_shadows_only_the_instance(monkeypatch):
    class Eng:
        def _extract_observation_et(self, label):
            return float(label)
    monkeypatch.setattr(kp, "fc2_ck_intervals", lambda: np.array([[10.2, 10.2], [50.0, 50.0]]))
    e, other = Eng(), Eng()
    log = kp.snap_engine_et_to_fc2_ck(e)
    assert e._extract_observation_et("10.004") == 10.2      # +0.196 s, as measured
    assert log == {10.004: 10.2}
    assert other._extract_observation_et("10.004") == 10.004  # the class is untouched
    with pytest.raises(ValueError):
        e._extract_observation_et("30.0")                     # nothing near
    with pytest.raises(ValueError, match="allowed"):
        e._extract_observation_et("10.3")                     # CK epoch before ET
    with pytest.raises(ValueError, match="nearest coverage"):
        e._extract_observation_et("49.65")                    # +0.35 s: too far after ET
    assert log == {10.004: 10.2}                              # refused snaps are not logged


def test_snap_engine_refuses_without_coverage(monkeypatch):
    class Eng:
        def _extract_observation_et(self, label):
            return float(label)
    monkeypatch.setattr(kp, "fc2_ck_intervals", lambda: np.empty((0, 2)))
    with pytest.raises(RuntimeError, match="no DAWN_FC2 CK coverage"):
        kp.snap_engine_et_to_fc2_ck(Eng())


# ---- review mutants (Dec 24): each test below fails on the named mutation of the code

def test_read_pck_coefficients_ignores_comment_blocks(tmp_path):
    """Mutant M3 (comment blocks read): an assignment that occurs only in a \\begintext
    block, before or after the data, is not kernel data."""
    p = tmp_path / "c.tpc"
    p.write_text("KPL/PCK\n\\begintext\nBODY2000004_NUT_PREC_RA = ( 9.0 )\n"
                 "\\begindata\nBODY2000004_POLE_RA = ( 1.0 0.0 0.0 )\n"
                 "\\begintext\nBODY2000004_PM = ( 2.0 3.0 0.0 )\n")
    assert cr.read_pck_coefficients(p) == {"POLE_RA": [1.0, 0.0, 0.0]}


def test_pck_is_uniform_rotation_needs_zero_pm_quadratic(tmp_path):
    """Mutant M5: a non-zero PM quadratic term is not a uniform rotation."""
    q = tmp_path / "q.tpc"
    q.write_text(UNIFORM.replace("( 292.0 1617.332776 0.0 )", "( 292.0 1617.332776 5.2D-12 )"))
    assert not cr.pck_is_uniform_rotation(q)


def test_parse_metakernel_ignores_comment_blocks():
    """Mutant M6: a KERNELS_TO_LOAD in a leading \\begintext block is a comment."""
    mk = SRC_MK.replace("KPL/MK\n", "KPL/MK\n\\begintext\nKERNELS_TO_LOAD = ( '$X/wrong.bsp' )\n")
    _, _, ks = kp.parse_metakernel(mk)
    assert "$X/wrong.bsp" not in ks and len(ks) == 6


def _pool_case(tmp_path, spiceypy, later: str):
    g = tmp_path / "grv.tpc"
    g.write_text(GRV_LIKE)
    x = tmp_path / "later.tpc"
    x.write_text("\\begindata\n" + later + "\n\\begintext\n")
    spiceypy.kclear()
    spiceypy.furnsh(str(g))
    spiceypy.furnsh(str(x))
    return g


@pytest.mark.parametrize("later, match", [
    # M7 (rtol 1e-3): a 1e-7 relative change of the rate is a different orientation
    ("BODY2000004_PM = ( 284.643097580454 1617.333291 5.2334553D-12 )", "PM"),
    # M18 (length not compared): one more coefficient than the file has
    ("BODY2000004_NUT_PREC_RA += ( 0.1 )", "NUT_PREC_RA"),
])
def test_check_orientation_pool_catches_small_and_length_changes(tmp_path, later, match):
    spiceypy = pytest.importorskip("spiceypy")
    try:
        g = _pool_case(tmp_path, spiceypy, later)
        with pytest.raises(RuntimeError, match=match):
            pr.check_orientation_pool(g)
    finally:
        spiceypy.kclear()


def test_check_orientation_pool_catches_extra_pool_keys(tmp_path):
    """Review fix 6: an orientation key in the pool that the PCK does not define (left by
    an earlier kernel) fails; radii, GM and LONG_AXIS do not affect the frame."""
    spiceypy = pytest.importorskip("spiceypy")
    try:
        g = _pool_case(tmp_path, spiceypy, "BODY2000004_RADII = ( 1.0 2.0 3.0 )\n"
                                            "BODY2000004_LONG_AXIS = ( 0.0 )")
        pr.check_orientation_pool(g)                       # passes
        x = tmp_path / "nut.tpc"
        x.write_text("\\begindata\nBODY2000004_NUT_PREC_PM = ( 0.5 )\n\\begintext\n")
        spiceypy.furnsh(str(x))
        with pytest.raises(RuntimeError, match="NUT_PREC_PM"):
            pr.check_orientation_pool(g)
    finally:
        spiceypy.kclear()


def test_make_spice_refuses_a_root_with_spice_kernels(tmp_path):
    """With --metakernel the engine must not find <root>/spice_kernels/dawn_dynamic.tm."""
    pytest.importorskip("spiceypy")
    pytest.importorskip("photometry_etl.etl.geometry_engine")
    mk = tmp_path / "v.tm"
    mk.write_text("KPL/MK\n")
    (tmp_path / "UNUSED_no_dynamic_metakernel" / "spice_kernels").mkdir(parents=True)
    with pytest.raises(RuntimeError, match="spice_kernels exists"):
        cr.make_spice(tmp_path, metakernel=mk)


def test_cmd_trace_refuses_spice_kernels_and_existing_variant(tmp_path):
    pytest.importorskip("spiceypy")
    pytest.importorskip("photometry_etl.etl.geometry_engine")
    import argparse
    a = argparse.Namespace(local_root=tmp_path, variant="v", pck=None, orientation_pck=None)
    (tmp_path / "v").mkdir()
    with pytest.raises(FileExistsError):
        pr.cmd_trace(a)
    (tmp_path / "v").rmdir()
    (tmp_path / "spice_kernels").mkdir()
    with pytest.raises(RuntimeError, match="spice_kernels exists"):
        pr.cmd_trace(a)
    (tmp_path / "spice_kernels").rmdir()
    with pytest.raises(ValueError, match="orientation-pck"):
        pr.cmd_trace(a)


def test_provenance_pole_source_ignores_comment_only_mentions(tmp_path):
    """A text kernel loaded after the pole PCK that names BODY2000004_POLE_RA only in a
    comment block (dawn_v16.tf does) must not be reported as the pole source."""
    spiceypy = pytest.importorskip("spiceypy")
    p = tmp_path / "pole.tpc"
    p.write_text(UNIFORM)
    fk = tmp_path / "fk_like.tf"
    fk.write_text("KPL/FK\n\\begintext\n   BODY2000004_POLE_RA is set in the PCK, not here\n"
                  "\\begindata\nFRAME_TEST_X = 1\n\\begintext\n")
    spiceypy.kclear()
    try:
        spiceypy.furnsh(str(p))
        spiceypy.furnsh(str(fk))
        got = kp.provenance({})
        assert got["pole_files_in_load_order"] == [str(p)]
        assert got["pole_source_last_loaded"] == str(p)
        assert got["pole_pool"]["PM"] == [292.0, 1617.332776, 0.0]
    finally:
        spiceypy.kclear()
