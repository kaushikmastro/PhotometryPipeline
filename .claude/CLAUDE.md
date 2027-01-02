# Photometry MCMC — Project Context for Claude

## Bug log (newest first; details in the sections below)

Status: **OPEN** = cause or fix unknown; **SUSPECTED** = seen, not confirmed;
**FIXED** = code fixed (products may still need regenerating; see that column).

| # | bug | effect | how found | fix | products affected | guarding test | status |
|---|---|---|---|---|---|---|---|
| 1 | Survey v2 geometry misregistered (frame/pole of the 110825 DSK vs pck00010) | interior topography ~12 km (median 47 px) from where the geometry puts it; per-pixel i, e off by median ~7 deg (p90 ~20) | crater check (`check_registration.py`, job 27098060, Dec 23 2026) | `7238ebf` (branch `fix/geometry-grv221108`): the engine loads only the fixed metakernel `kernels/dawn_vesta_grv221108_v1.tm` (the gravity-team grv221108 set: FK dawn_v16, FC2 CK, Dawn + Vesta SPKs, PCK, DSK icq0256), refuses an unregistered DSK/pole pair and traces at the FC2 CK epoch. **Engine gate PASS** (job 27117453, the engine itself, 20 Survey images): median 0.12 px, 20/20 accepted, common rotation 0.016 deg (F-test p 0.022, 0.15 px rms: not significant), crater gate 5/5 (`outputs/engine_gate/survey20_7238ebf/`); identical to variant e (\|di\|, \|de\| = 0.0). **Not an independent check:** icq0256 is an SPC shape built from these FC images with the same grv orbit and pointing, so 0.12 px shows the set is self-consistent; no Survey image is truly held out from the shape (Dec 30: the DSK's own comments say Survey images were not used for the final topography, HAMO/LAMO were; orbit and pointing are shared. See "Shape-resolution test".) | Survey v2 (all letters) and everything from it: golden cubes `*_v2*`, nocut fits, ratio maps; HAMO/LAMO too (same DSK + PCK) | `test_geometry_synthetic_spice.py::test_shape_pole_pair_guard`, `test_engine_loads_only_the_given_metakernel`, `test_known_pairs_registry_is_the_grv221108_set`; slow `test_registration_gate.py::test_survey_registration_gate_real_images` (still fails on v2); grind gate in `run_geometry.py` | **FIXED; Survey regenerated (v3, Dec 28)**: `geometry/grv221108_icq0256_v3/survey` (1,120 images, 1,097 PASS; crater check 40/40, median 0.12 px), cubes `*_grv221108_v3_nocut`; v2 superseded ("Survey v3"). HAMO/LAMO not regenerated (old vs new on 50 images: `outputs/compare_v2_grv/c50_5d2859c/`) |
| 2 | ~8 px left after the a1 pole | limb and interior agree to 1-4 px in a1 | re-trace test (jobs 27098294-7) | d (FK v16 + FC2 CK, old DSK, a1 pole) still 7.9 px; **e (whole grv221108 set) 0.12 px**: the old DSK/PCK/SPK combination, not the CK alone, carries the error | same as #1 | same as #1 | **explained by #1's fix candidate**; which kernel of the set matters is untested |
| 3 | X-mirror: column direction differs between phases | Survey (pre-fix) geometry mirrored; corr(iof, LS) +0.45 vs -0.26 | DSK pilot FC21B0006203, Oct 2026 | `a94b0cb` (PR #16, wrong for HAMO/LAMO) → `554815b` (PR #17, per-phase axis + per-image `orientation_check`), `1eda8de` | every pre-fix Survey product (regenerated as v2) | `test_geometry_synthetic_spice.py` (analytic sphere per phase, pre-fix replay), `orientation_check` PASS-only rule | **FIXED** by table; since `7238ebf` all three phases are col0_minus_x (row 4); the old HAMO/LAMO col0_plus_x came from misregistered v1 products (likely); RC/approach unconfigured (raise) |
| 13 | grv221108 FC2 CK has no epoch for some images | the engine cannot trace them: no FC2 CK epoch within 0.02 s of SCLK start + 0.193 s + exposure/2. Uncovered: Survey 4/1,124, HAMO 279/5,547 (incl. all 199 HAMO-1 F1B of DOY 246-264), LAMO 1,594/10,443 (incl. all 192 F1B of DOY 312-345; 9 of them have an epoch 20-22 ms off) | CK pre-check for the direction test, Dec 24 2026 | engine raises `FC2PointingUnavailable` and writes nothing (no fallback pointing). List `outputs/direction_test/fc2_ck_uncovered_engine_rule.csv` (from census job 27110542, `fc2_ck_coverage_grv221108_r2.csv`; the first attempt, job 27105940, left an empty file); both copied to `/scratch/kaushim07/vesta_data/direction_test/` | any grv221108 rebuild | `test_image_without_fc2_ck_epoch_raises_and_writes_nothing`, `test_tk_camera_frame_is_refused` | **OPEN** (those images have no geometry; the Survey v3 grind refused exactly the 4 predicted: FC21B0004430, 5448, 6121, 6628) |
| 4 | HAMO/LAMO column direction never verified with craters | if the table is wrong for some images, their geometry is mirrored | `xmirror_classification.csv` MIRRORED labels outside Survey (unchecked) | direction test under variant e, both axes, 5 HAMO + 5 LAMO (`submit_direction_test.sh`, jobs 27105910/11/13, 27110541). **HAMO:** col0_minus_x orientation PASS 5/5, crater 3/5 accepted (0.8, 2.0, 5.6 px; gate FAIL on the 80 % rule); col0_plus_x orientation FAILED 5/5, crater 0/5. **LAMO:** col0_minus_x orientation PASS 5/5 (corr lead 0.49-1.43), col0_plus_x FAILED 5/5; crater 0/5 accepted in both directions (peaks 0.03-0.08: the check cannot see LAMO-scale topography in this shape model). `7238ebf` sets HAMO and LAMO to col0_minus_x (like Survey). Old (dawn_dynamic.tm) and grv FC2 attitudes agree to 0.001-0.012 deg on 13 images, so the old +X evidence (v1 products) was not an attitude flip; likely the ~12 km misregistration plus the ET bug confused the v1 orientation checks (hypothesis, untested) | HAMO/LAMO (not regenerated yet) | `test_sample_axis_for_configured_phases`, synthetic sphere per phase | **FIXED by table, evidence: HAMO orientation + crater, LAMO orientation only** |
| 5 | EXPOSURE_DURATION read as seconds (pvl Quantity in ms) | mid-exposure ET 4-10 s late: Survey 0.9-3.6 px, HAMO 6.6-7.4 px, LAMO 34-49 px | job 26689818 | `a94b0cb` (`exposure_duration_seconds`) | all phases; Survey regenerated (v2); **HAMO/LAMO, QGIS corrections, approach golden not regenerated** | `test_mid_exposure_et_converts_milliseconds` | **FIXED**, products partly stale |
| 14 | 193 ms CCD-clearing delay missing from the image time | ET 0.193 s early (exposure starts 193 ms after the SCLK start count; ISIS `DawnFcCamera.cpp`); ~0.05 px in Survey | grv FC2 CK epochs sit 0.193-0.204 s after our old mid-exposure ET (kernel probe, Dec 24); residual CK - (start + 0.193 + exp/2): Survey 0 to +12 ms, HAMO -20 to +14, LAMO -18 to +22 (census) | `7238ebf`: ET = SCLK start + 0.193 s + exposure/2, then the nearest FC2 CK epoch within 0.02 s | every product before `7238ebf` | `test_mid_exposure_et_converts_milliseconds`, `test_observation_epoch_is_the_fc2_ck_epoch_near_the_isis_time` | **FIXED** in the engine, products not regenerated |
| 6 | Hapke roughness not Hapke (2012) ch. 12 (5 deviations) | roughness brightened instead of darkening; up to x8000 at grazing; reciprocity broken | audit 2026-10-25 | `13a2955` (PR #18) | every theta_bar fit before it (Case 1, Config B, Case 2/3) | `test_hapke_independent_reference.py`, `test_hapke_roughness.py`, `test_reflectance_invariants.py` | **FIXED** |
| 7 | Approach golden aperture locked onto a star (blind whole-frame search) | wrong target 69 px away; trends looked valid | real-frame inspection | `e9f07f9` (SPICE-seeded search) | approach golden from `29c3b00` (discard) | `test_build_approach_disk_integrated_golden.py` | **FIXED**; absolute I/F scale unverified (free scale factor) |
| 8 | `_phase_subdir_from_image_path` defaults to "survey" | 16 unrelated images landed in the Survey baseline | Jul 2026 HAMO grind audit | workaround: `--output-subdir` required; `106a08a` (approach) | Survey baseline of that time (cleaned) | `test_phase_subdir_routing.py` ("KNOWN DESIGN GAP" test) | **OPEN** (function-level fix deferred) |
| 9 | f_solar = 1473.4 | I/F x1.65 too low | controlled comparison, Jun 2026 | f_solar = 892 | `04_geometry_tables_dsk256_WRONG_FSOLAR_1473` (deleted) | none | **FIXED** |
| 10 | Pre-Dawn PRELIM DSK (`vesta_gaskell_256_PRELIM_preDawn.bds`) loaded | ~16 % smaller body | SHA-256 vs NAIF archive | replaced by 110825 | early products (gone) | none | **FIXED** |
| 11 | Lommel-Seeliger `w` rails at 1.0 below ~45 deg phase | LS fits unusable at low phase | fits, `dddafa6` | — | LS baseline fits | none | **SUSPECTED** (parked) |
| 12 | Scripts import `run_baseline_fit` from its pre-Aug-6 path | ImportError | Aug 2026 | `residual_decomposition.py` only | those scripts | none | **OPEN** |
| — | Retracted numbers: r = 0.81, "5x resampling 22 %", CV_RMSE 9.22 % | wrong / untraceable claims | provenance audits | retracted | CLAUDE.md history | — | retracted |

## CLUSTER COMPUTE RULES — MANDATORY

This project runs on Curta HPC at FU Berlin.
The login node (login.curta.zedat.fu-berlin.de) is SHARED.
Running heavy compute on the login node is a cluster
policy violation and affects all users.

RULE 1: Any DuckDB query on >100M pixels MUST run via srun:
  srun --nodes=1 --ntasks=1 --cpus-per-task=4 --mem=16G \
       --partition=main --qos=standard --time=00:30:00 \
       --pty python3 << 'PYEOF'
  [query here]
  PYEOF

RULE 2: Any geometry processing MUST use sbatch scripts.
  Never run geometry_engine directly on login node.

RULE 3: MCMC sampling MUST use sbatch scripts.
  Never run emcee/PyMC3 directly on login node.

RULE 4: Before running ANY python script, check:
  hostname  # must NOT show login.curta.zedat.fu-berlin.de

RULE 5: Simple file checks (ls, wc -l, grep, head) are
  acceptable on the login node.
  DuckDB on parquet files > 1GB: always srun.

VIOLATION of these rules causes login node saturation
for all cluster users. This has happened multiple times
in this project. It must not happen again.

## Project
Hapke photometric model fitting on Dawn/FC Vesta Survey F1B disk-resolved data.
Shape model: preliminary Gaskell DSK256 (f_solar=892, `04_geometry_tables_fast/`).
HPC: Curta, conda env `photomc_env`.

**Three names coexist deliberately — do not "fix" this later.** GitHub repo:
`PhotometryPipeline` (renamed from `Hapke_mcmc`; GitHub keeps the old URL redirecting).
Local working-directory name on Curta: `photometry_mcmc_env` (NOT renamed — 70 of 148
files under `scripts/` hardcode this absolute path, plus a live Prefect deployment
registered against it; renaming the directory for zero functional benefit would be a
fourth stale-path incident this month, not a second). Installed Python package
(`setup.cfg`): `vesta_photometry_pipeline`. All three refer to the same codebase.

## CRITICAL: pixel-geometry bugs (Oct 2026)

Two independent bugs in `src/photometry_etl/etl/geometry_engine.py`. Pre-fix state is
tagged `pre-mirror-fix` (`295b834`). **The first fix (`a94b0cb`, PR #16) assumed the mirror
was universal and was WRONG for HAMO/LAMO; branch `fix/orientation-per-phase` replaces it
with an explicit per-phase orientation plus a per-image check.**

**1. X-mirror — phase-dependent, root cause OPEN.** The pre-fix `compute_pixel_rays`
interpolated the four `getfov()` corners assuming c0 = (row 0, col 0); for DAWN_FC2 getfov
returns c0=(+X,+Y), c1=(−X,+Y), c2=(−X,−Y), c3=(+X,−Y), so column 0 looked toward +X
(`dawn_fc_v02.ti` puts sample 0 at −X). Whether that is wrong depends on the image:
- **Survey: mirrored by the old code.** DSK pilot on FC21B0006203…F1B regenerated with
  column 0 → −X: corr(iof, LS) **+0.451** as-is vs −0.263 for the old product; all 7
  Survey images in the ellipsoid raw-vs-SPICE test agree (limb frames decisively, lit-mask
  IoU 0.88–0.97 vs ≤ 0.62).
- **HAMO / LAMO: the old code was right.** DSK pilots: HAMO FC21B0009251 old +0.368 vs
  new +0.068; LAMO FC21B3021977 old +0.507 vs new −0.401. Ellipsoid test: HAMO 3/3 and
  LAMO 4/5 favour the old column direction (ellipsoid is weak for close-ups; the DSK
  pilots are the evidence). Rows are correct everywhere (y-flip IoU ≤ 0.02).
- **Why the phases differ is unknown.** PDS labels (CALLIOPE 3.01,
  `SAMPLE_DISPLAY_DIRECTION="RIGHT"`, `LINE_DISPLAY_DIRECTION="UP"`), file layout, reader
  path (`.IMG` via `PDS3Image.open` everywhere) and code (no array flips anywhere) are
  identical; a mirror cannot come from attitude. Where the switch happens (date, phase,
  product) is being mapped with more DSK pilots.
- `CORRECT` labels in `outputs/diagnostics/xmirror_classification.csv` for HAMO/LAMO were
  **right**, not classifier misses; its `MIRRORED` labels outside Survey need re-checking.

**2. Exposure time (`_extract_observation_et`) — universal, fixed.** pvl parses
`EXPOSURE_DURATION = 10.000 <millisecond>` as `Quantity(value=10.0, units='millisecond')`;
`float()` gave `10.0`, used as seconds, so mid-exposure ET was 0.5 × exposure_ms seconds
late (4.0–10.0 s on the 15 test images). Measured shift of a fixed surface point
(job 26689818): **Survey 0.9–3.6 px, HAMO 6.6–7.4 px, LAMO 34–49 px**.
`exposure_duration_seconds()` reads the unit and rejects unitless values.

**Fix (branch `fix/orientation-per-phase`).** `SAMPLE_AXIS_BY_PHASE` in `geometry_engine.py`:
Survey `col0_minus_x`, HAMO and LAMO `col0_plus_x` (**changed Dec 2026, `7238ebf`: all three
`col0_minus_x`**, bug log #4); any other phase (RC, approach, cruise,
unknown path) raises before any SPICE work. Rays come from the IK pinhole model with that
axis; the grid is checked against `getfov` corners by sign. After geometry, every image
gets `orientation_check()` (corr(iof, LS) and lit-mask IoU, as-is vs x-flipped); the
scores and verdict go into the parquet metadata (`vesta_geometry_orientation`), a
`<image_id>_orientation.json` sidecar, and `orientation_manifest.csv` at the end of
`run_geometry.py`. Status PASS / FAILED (x-flipped wins) / FLAGGED (undetermined);
**downstream builds use PASS images only.**

| quantity | convention |
|---|---|
| array row / column | PDS line / sample, exactly as `PDS3Image.open` returns the image |
| camera x | `s · (col − CCD_CENTER[0]) · IFOV[0]`, s = +1 (col 0 → −X) for Survey, HAMO, LAMO since `7238ebf` (before: −1 for HAMO/LAMO) |
| camera y | `(CCD_CENTER[1] − row) · IFOV[1]` — row 0 is +Y, all phases |
| boresight | +Z; ray = normalize(x, y, 1); distortion not modelled |
| `getfov` corners | (+X,+Y), (−X,+Y), (−X,−Y), (+X,−Y) — matched by sign, never by order |
| ET | since `7238ebf`: label time SCLK start + 0.193 s (CCD clearing, ISIS `DawnFcCamera.cpp`) + 0.5 × EXPOSURE_DURATION in seconds, then the nearest DAWN_FC2 CK epoch, at most 0.02 s away, else `FC2PointingUnavailable` (bug log #13, #14). Recorded per image: `et`, `et_label`, `ck_snap_s`, `time_rule` |
| kernels | since `7238ebf`: exactly the given metakernel (default `kernels/dawn_vesta_grv221108_v1.tm`); DAWN_FC2 must be a CK frame; DSK mode needs one DSK + its registered pole/PM file (`KNOWN_SHAPE_POLE_PAIRS`, sha256) and nothing else setting the Vesta orientation; kernel names, metakernel sha256 and the pair go into the parquet metadata |

**INVALIDATED (regenerate before any use):**
- Mirror: every **Survey** geometry product (`geometry/gaskell_dsk256_110825/survey`,
  `geometry/gaskell_256/survey`, `geometry/dsk256/survey`, `geometry/ellipsoid/survey`,
  `04_geometry_tables_fast/survey`) and everything built from them — Survey silver
  (`silver/dsk256/*`, `DR_survey_*`), Survey golden cubes, the committed Case 1 / Config B
  fits, all CV_trend/CV_other decompositions, albedo heterogeneity and spatial maps.
- ET (all phases, smaller): every geometry product of every phase is ET-shifted; HAMO is
  a few pixels, LAMO tens of pixels — HAMO/LAMO products, the QGIS photometric
  corrections and the approach golden layer need regenerating for ET, not for the mirror.
- RC and approach orientation is unknown until piloted; the approach golden builder now
  raises instead of guessing.

**RETRACTED claims** (wrong independently of the geometry bug):
- *r = 0.81 between CV_other and within-bin I/F spread* — from
  `diag_albedo_heterogeneity.py` Step 3, job 25757092 (2026-06-01). It is
  corr(std/mean, (max−min)/mean) of observed I/F over 990 bins: no model and no CV_other
  are involved, and both axes share the 1/mean factor (absolute corr(std, max−min) =
  +0.33). The corrected per-bin |r_other| vs IQR is ≈ 0 absolute and +0.13…+0.23
  relative. See `scripts/diagnostics/residual_decomposition.py`.
- *"5× resampling: only 22% of the expected noise reduction"* — from
  `diag_sampling_noise.py` "Test A", job 25752165 (2026-05-31). It compared the 47,271-pixel
  `survey_7x7_geometry.parquet` with the 33.5M-pixel 5% sample (386×, not 5×), with different
  data and fitted parameters on each side, and assumed CV_other is pure bin-mean sampling
  noise (measured std/√n: 3.5% and 0.35%).
- *CV_RMSE 9.22% = CV_trend 5.1% ⊕ CV_other 7.7%* — appears in no job output, notebook or
  history; first seen in this file at commit `9d113ac` (2026-08-03). Untraceable.

**Regeneration plan.** Survey first: grind `gaskell_dsk256_110825_v2/survey/` on /scratch
with the per-phase code (tagged with the commit), keep only PASS images, rebuild silver
`DR_survey_gaskell_dsk256_110825_v2.parquet` and the i,e<50 golden cube, then refit Case 1.
HAMO/LAMO only after their ET-shifted products are judged worth regrinding. Never overwrite
the old products; keep the `pre-mirror-fix` tag for comparison.
**Survey done (Dec 28, v3):** regenerated with the grv221108 engine into
`geometry/grv221108_icq0256_v3/survey/` with golden cubes `*_grv221108_v3_nocut` (no silver
layer, no fit); see "Survey v3" below. v2 is superseded. Refit: the user's notebooks.

**Validation rule for any new or regenerated geometry:** use only images whose
`orientation_check` status is PASS (corr(iof, LS) as-is beats x-flipped by ≥ 0.05 without
losing lit-mask IoU). `pytest --run-slow tests/test_geometry_engine.py -k orientation_controls`
pins the three controls (Survey on the v2 product, HAMO/LAMO on the v1 products; roots
overridable with `GEOMETRY_V2_ROOT` / `GEOMETRY_V1_ROOT`).

**Pole / registration check (Dec 2026): STOP.** Survey v2 interior topography sits ~12 km
(median 47 px) from where the geometry puts it; a common rotation matches the Dawn revised
pole tilt. A re-trace with that pole cuts it to ~8 px but does not pass the test (Dec 23).
Dec 24: the Dawn gravity-team kernel set grv221108 (FK v16, FC2 CK, orbit, PCK, DSK icq0256)
registers to 0.12 px (variant e; self-consistent, not independent: the DSK is SPC from the
same images); the FC2 CK alone does not (variant d, 7.9 px). Dec 25: e is in the engine
(`7238ebf`) and the engine itself passes the gate (20 images, 0.12 px, no rotation; job
27117453). **Dec 28: resolved for Survey.** The full Survey grind with the engine (v3, main
`4db1e81`, gate job 27131774) passes the crater check on 40 random PASS images used in no earlier check
(40/40, median 0.12 px; still self-consistency, not independence: icq0256 is built from these images); see "Survey v3" below. HAMO/LAMO are still on the misregistered kernels.
Details of the check under "Survey v2: frame, version letters, ratio maps, pole check" below.

## CRITICAL: Hapke macroscopic-roughness bug (Oct 2026)

**`HapkeModel` with `enable_roughness=True` did not implement Hapke (2012) ch. 12
(eqs. 12.45-12.55, identical to Hapke 1984) before branch `fix/hapke-roughness`.**
Roughness *brightened* the surface instead of darkening it. Five deviations in
`src/photometry/models/hapke.py::_reflectance_numpy`:

1. The effective cosines omitted their shared denominators `2 - E1(e) - (psi/pi)E1(i)`
   (i <= e) and `2 - E1(i) - (psi/pi)E1(e)` (e < i).
2. They omitted `cos(psi)` on `E2(e)` in mu0e (i <= e) and on `E2(i)` in mue (e < i).
3. Two E2 arguments were swapped: mue (i <= e) used `E2(i) - s2*E2(i)` instead of
   `E2(e) - s2*E2(i)`; mu0e (e < i) used `E2(e) - s2*E2(e)` instead of `E2(i) - s2*E2(e)`.
4. The shadowing function was `(mue/mu)(mu0/mu0e)*chi/[1 - f*E1 - (1-f)*E1]` instead of
   `S = (mue/eta(e))(mu0/eta(i))*chi/[1 - f + f*chi*mu0/eta(i)]` (`mu/eta(e)` for e < i),
   with eta from eq. 12.48 never computed. This was the dominant error.
5. mu0e, mue were never used: `mu0/(mu0+mu)` and `H(mu0)H(mu)` must be evaluated at the
   effective cosines (eq. 12.55).
Correct throughout: theta_bar and psi in radians, `cos psi = (cos alpha - cos i cos e)/
(sin i sin e)`, E1/E2 cot forms (written as 1/tan), `f(psi) = exp(-2 tan(psi/2))`, branch
`i <= e`, S multiplying the result.

**Evidence** (audit 2026-10-25; w=0.5, g=-0.3, B0=1.03, h=0.04). I/F relative to
theta_bar=0 at theta_bar = 10/20/30 deg: (i,e,alpha) = (60,30,60) old 1.067/1.327/1.568,
correct 0.993/0.935/0.840; (60,60,90) old 1.076/0.983/0.834, correct 0.984/0.767/0.537.
Over 4212 (i, e, psi) geometries the old code brightened 54-63% of them, was off by up to
x8000 at grazing geometry, and broke reciprocity (I/F/mu0 symmetric under i <-> e) by up
to x25. The corrected code agrees with two independent implementations of the equations
(a scalar reference and a vectorised one) to < 1e-7 and is reciprocal to 1e-15.
History: a May 2026 session "fixed" this block *towards* the simplified form (removing
cos psi and the denominators, replacing S), and `tests/test_hapke_physics.py`'s reference
encoded the same form, so the error was invisible to the suite.

**INVALIDATED (in addition to the geometry list above):** every fit with free or fixed
theta_bar before the fix -- the committed Case 1 (w=0.46993, g=-0.33688, theta_bar=8.2662,
fRMS 10.902%), Config B, the superseded 1% fit, Case 2/3, every theta_bar quoted anywhere,
and the w, g fitted alongside them (roughness was degenerate with w/g in the wrong
direction). Smooth Hapke (enable_roughness=False) and the baseline models are unaffected.
**Geometry products are unaffected** (this bug is in the photometric model, not the ETL).

**Lesson.** Physics tests must be independent of the code they test: a reference written by
transcribing the implementation proves nothing. Every reflectance model now also has
implementation-independent invariant tests (`tests/test_reflectance_invariants.py`:
reciprocity, theta_bar -> 0 smooth limit) and the roughness has pinned values from an
independent Hapke 2012 implementation plus darkening/branch-continuity checks
(`tests/test_hapke_roughness.py`). Note Hapke's own S can exceed 1 (up to ~1.07 at large e,
alpha) and rough I/F can exceed smooth near alpha = 0 at grazing i = e -- neither is a bug.

## CI and regression tests (Dec 2026)

**CI** (`.github/workflows/python-ci.yml`): `pytest tests/` on Python **3.11 and 3.12**
(matrix, `fail-fast: false`, pip cache), on every push and on PRs to `main`. About 15 s of
tests per job on one core. No /scratch, no network: every SPICE kernel the suite uses is
built in `tmp_path`. Tests marked `@pytest.mark.slow` (real-data products) are skipped
unless `--run-slow` is given (`tests/conftest.py`). **3.10 is not supported:** `setup.cfg`
has `python_requires >= 3.11` and `geometry_engine.py` uses `datetime.UTC`; widen the
matrix only together with `python_requires`.

**What guards which bug** (each was checked to fail on the pre-fix code: the Hapke tests
on `13a2955~1`, the geometry tests on tag `pre-mirror-fix`):

| test | guards | tolerance (derivation in the file) |
|---|---|---|
| `test_hapke_independent_reference.py::test_hapke_matches_independent_hapke_2012_implementation` | roughness bug: scalar Hapke 2012 eqs. 12.45-12.55 written in the test, 4212 (i, e, psi) geometries x 8 rough + 2 smooth cases | rtol 1e-11 (psi = 0: 1e-7, arccos conditioning); measured <= 1.3e-15. Pre-fix code: off by up to x1509 |
| `..._independent_reference.py::test_theta_bar_zero_equals_smooth_model` | theta_bar = 0 (the fit's lower bound) equals `enable_roughness=False` | rtol 1e-9; measured 1.3e-12 |
| `test_hapke_roughness.py` (Oct 2026) | pinned Hapke 2012 values, reciprocity, rough <= smooth for alpha >= 5, darkening at alpha >= 60, branch continuity | see file |
| `test_reflectance_invariants.py` (Oct 2026) | reciprocity of every model (rtol 1e-9), theta_bar -> 0 smooth limit | see file |
| `test_hapke_fit_recovery.py` | round trip: noise-free I/F from known (w, g, theta_bar) recovered by `LeastSquaresFitter` | abs 1e-4 |
| `test_geometry_synthetic_spice.py::test_engine_geometry_matches_analytic_sphere[survey/hamo/lamo]` | X-mirror: `compute_geometry()` i, e, alpha, range, iof per (row, col) vs analytic ray/sphere geometry; column 0 -> -X in every phase since `7238ebf` (hard-coded, not read from `SAMPLE_AXIS_BY_PHASE`) | angles 1e-5 deg (float32 storage); range 1e-12 rel + 2.4e-7 km / cos e (LT+S rounding through the SSB); pre-fix Survey: incidence off by up to 101 deg |
| `..._synthetic_spice.py::test_pre_fix_ray_order_is_caught_on_survey` | replays the pre-fix `compute_pixel_rays` (corner interpolation, col 0 = c0 = +X): the getfov corner check must raise; with it bypassed, the geometry is off by > 30 deg and `orientation_check` says FAILED | — |
| `..._synthetic_spice.py::test_mid_exposure_et_converts_milliseconds` | exposure-time bug: label ET = SCLK start + 0.193 s + 0.5 x exposure in seconds (pre-fix: 5 s late for 10 ms; before `7238ebf` without the 0.193 s) | 1e-6 s |
| `..._synthetic_spice.py::test_unconfigured_phase_raises_before_spice` | RC/approach/unknown phases raise before any geometry is written | — |
| `test_geometry_engine.py` (Oct 2026) | ray-grid sign conventions, getfov corner matching, `exposure_duration_seconds` units, `orientation_check` on a synthetic disk; slow: real-data orientation controls | see file |
| `test_registration_gate.py` (Dec 2026) | registration (bug #1): gate rule, grind licensing (fingerprint/commit/phase/override/loosened rule refused), crater measurement on synthetic shifts and a mirrored control; **slow: the 5 fixed Survey images, median <= 3 px** (fails on v2 and on every re-trace so far) | shift 0.25 px (comment in file) |
| `..._synthetic_spice.py::test_observation_epoch_is_the_fc2_ck_epoch_near_the_isis_time`, `test_image_without_fc2_ck_epoch_raises_and_writes_nothing`, `test_tk_camera_frame_is_refused` (Dec 2026) | time (bug #13, #14): traced at the FC2 CK epoch within 0.02 s of the ISIS time, else raise and write nothing; a TK camera frame is refused | 1e-6 s |
| `..._synthetic_spice.py::test_engine_loads_only_the_given_metakernel`, `test_parquet_records_kernels_and_epoch`, `test_shape_pole_pair_guard[10 cases], `test_pair_guard_compares_pool_values`, `test_pair_guard_refuses_a_binary_pck`, `test_second_camera_ck_is_refused`, `test_code_commit_hashes_uncommitted_changes`, `test_fc2_ck_snap_window_is_0_02_s`]`, `test_known_pairs_registry_is_the_grv221108_set`, `test_text_kernel_assignments_parses_data_blocks_only` (Dec 2026) | kernel set (bug #1): no dawn_dynamic.tm preference, kernels recorded, unknown DSK/pole pair, extra or overriding orientation keys, two DSKs, DSK (any segment) in another frame or around another body, a changed pool value, a binary PCK, a second FC2 CK all raise; snap window 0.02 s; dirty-tree hash. Mutation-checked Dec 27 (job 27131442): every guard has a test that fails when it is removed | — |
| `..._synthetic_spice.py::test_sample_axis_override_*`, `test_parquet_records_kernel_fingerprint_and_grind_gate` | direction override traces the other column direction and is recorded; parquet fingerprint == the grind's fingerprint for the same metakernel; check_grind passes the whole scope (worklist + parquets already in the output) to the gate | angles 1e-5 deg |
| `test_registration_gate.py::test_split_grind_counts_geometry_already_in_the_output[9/10]`, `test_parallel_ungated_pilots_into_one_directory_share_a_ledger`, `test_fixed_pilot_set_may_exceed_ten_images_and_nothing_else` (Dec 28) | ungated-pilot gap: a grind split into calls of <= 10 into one directory (in sequence: parquets on disk; in parallel: the ledger) is refused at 11 images in scope; a repeated call is not counted twice; more than 10 ungated only for the phase's `PILOT_IMAGES` (one outsider, another phase, two phases or no ids: refused). On `4db1e81` they fail only because the functions are missing (jobs 27134258, 27138793); mutation-checked by the Dec 28 review (existing parquets ignored, only the worklist counted, set membership unchecked, two phases allowed, glob instead of rglob: each caught; "only the worklist counted" only by the spy in `test_parquet_records_kernel_fingerprint_and_grind_gate`) | — |
| `..._synthetic_spice.py::test_known_pairs_registry_is_the_grv221108_set` (three pairs since Dec 29), `test_shape_resolution_metakernels_differ_only_in_the_dsk[0512/1024]`, `test_shape_resolution.py` | shape-resolution test: metakernels equal but for the DSK entry; mixed shapes, a missing image, another epoch, pole file or kernel list refused; cube settings must match; residual budget on synthetic trends | see file |

The synthetic SPICE setup (`_write_kernels`): LSK, type-1 SCLK for -203, spherical Vesta
(R = 250 km) with a fixed TK body frame, stationary Sun/Vesta/Dawn in a type-8 SPK, a
CK camera frame (class 3 as in dawn_v16.tf, one type-2 CK interval per image at SCLK start
+ 0.200 s; `camera="tk"` builds the old class-4 frame), an IK for DAWN_FC2 (64 x 64 pinhole,
CORNERS in the real FC2 getfov order) and, for the pair guard, an octahedron DSK + PCK. All bodies are stationary, so LT+S changes the geometry only by rounding.

**Run locally** (never on the login node: rule 4 above):
```
srun --nodes=1 --ntasks=1 --cpus-per-task=4 --mem=8G --partition=main --qos=standard \
     --time=00:10:00 bash -c 'source ~/miniforge3/etc/profile.d/conda.sh; \
     conda activate photomc_env; python -m pytest tests/ -q'
```
Add `--run-slow` for the real-data tests (they need the /scratch products; roots via
`GEOMETRY_V2_ROOT` / `GEOMETRY_V1_ROOT`).

**Adding a test.**
- Physics references must be independent of the code they test: write them from the
  paper's equations, never by transcribing `src/`.
- Derive each tolerance from the arithmetic (float32 storage, conditioning, ulp of the
  largest intermediate) and state it in a comment. Never loosen one to make a test pass.
  If a new test fails on current code, stop and investigate; it may be a real bug.
- Check that a regression test fails on the pre-fix commit (scratch `git worktree` +
  `PYTHONPATH=<worktree>/src`), or replay the old code as a negative control in the test.
- Anything needing real data or longer than a few seconds gets `@pytest.mark.slow`.
- Geometry tests extend `_write_kernels` / `_analytic` in `test_geometry_synthetic_spice.py`
  instead of reading files from `data/`.

## PR review (Dec 2026)

`.github/workflows/claude-review.yml` runs `anthropics/claude-code-action@v1` (v1.0.298
when added) as a **review-only** reviewer: inline comments for real problems plus one
"Claude review:" summary comment, never commits.

- **Triggers:** a PR is opened or marked ready for review (drafts are skipped; pushing new
  commits does *not* re-run it), or a re-review on demand: comment **`@claude review`** on an
  open PR. Only OWNER/MEMBER/COLLABORATOR comments count, and the action itself also requires
  write access. PRs from forks are skipped (`allow_fork_prs` default false).
- **Secret:** `CLAUDE_CODE_OAUTH_TOKEN`, a GitHub Actions repository secret (repo Settings →
  Secrets and variables → Actions). Generate it with `claude setup-token`. The Claude GitHub
  App is **not** needed.
- **Why it cannot push:** the action gets `github_token: ${{ github.token }}`, the workflow
  token, limited to the job's `contents: read`. Do not remove that input. Without it the
  action uses a Claude App token, which always has `contents: write` whatever the
  `permissions:` block says (action source `src/github/token.ts`). The tool lists in
  `claude_args` (`--permission-mode default`, read and `gh pr diff/view/comment` only, git
  writes and Edit/Write denied) are a second layer. Comments are posted as
  `github-actions[bot]`.
- **Changing the focus list:** edit step 3 of the `prompt:` block in the workflow. The
  reviewer reads this file first, so a new CLAUDE.md rule is applied without touching the
  workflow. Model, tools and turns go in `claude_args` (e.g. `--model ...`). Input names change
  between action releases: check the action's `docs/usage.md` before editing, don't guess.
- If an interactive `@claude` workflow (tag mode) is ever added, keep it from also firing on
  `@claude review`, or both run.

## Committed Case 1 Result (preliminary DSK, illuminated regime — FULL DATA) — PRE-FIX, INVALIDATED

**Computed on x-mirrored, ET-shifted geometry AND with the incorrect Hapke roughness (see
both CRITICAL sections above). Kept for comparison only; do not quote until refit on
regenerated geometry with the corrected model.**

| parameter | value | source |
|---|---|---|
| w | 0.46993 | `prelim_physfilter_25799987.out`, Config A |
| g | −0.33688 | |
| theta_bar | 8.2662° | |
| fRMS | **10.902%** | illuminated regime only (see filter below) |
| reduced_chi² | 0.200 | |
| n_bins | 950 | |
| H-function | Hapke-2002 (default, `isotropic_h=False`) | `run_prelim_physfilter.py` |
| B0, h | 1.03, 0.04 | fixed |

~~**These are the paper numbers. Do not change without explicit re-fitting.**~~
Pre-fix values; they will be replaced by the refit on regenerated geometry.

### Superseded 1% Sample Result (archived, do not use downstream)

| parameter | value | source |
|---|---|---|
| w | 0.4626 | `hapke_fit_25749445.out` |
| g | −0.3323 | |
| theta_bar | 5.496° | |
| fRMS | 10.135% | |

**Reason superseded**: theta_bar was sampling-sensitive. 1% sample used corrected DSK256 parquet (~4,500 px/bin at i=45°); full data uses raw geometry tables (~306,000 px/bin). At high incidence (i=45°), 1% sample systematically underestimates I/F by ~0.9%, reducing the apparent roughness signal. Full-data fit is deterministic (100-start spread: θ̄ std=0.00006°). w and g are stable across both fits.

## Systematic Uncertainty Budget (no formal budget exists yet — this is the first documented item)

**theta_bar is shape-model-dependent, not just data-dependent.** The committed θ̄=8.2662°
(`geometry/gaskell_256/survey/`, Q=256 Gaskell SPC, confirmed via
`scripts/diagnostics/dsk_shape_resolution.py`: 786,432 plates, mean edge 1.686 km, mean
radius 262.12 km — see "VALIDATED PIPELINE STATE" below) is macroscopic roughness measured
*against a mesh with ~1.7 km mean plate size*. By construction it necessarily absorbs all
unresolved sub-plate topography as apparent roughness — a smoother-but-coarser mesh reads
more "roughness" into θ̄ than the same true surface would on a finer mesh, since real
topography below ~1.7 km scale has nowhere else to go in the model. A different shape
model, or a higher-Q Gaskell reconstruction of the *same* surface, would give a different
θ̄ for that reason alone, independent of any change in the photometric data. This is the
concrete instance of the "no systematic budget" gap in this pipeline (statistical/fit
uncertainties are tracked via `parameter_errors`/multi-start spread; mesh-resolution
sensitivity is not) and the right answer if anyone asks how sensitive θ̄ is to the shape
model: qualitatively real and expected, not yet quantified.

**Parked, not started**: Gaskell's **Q=512** SPC reconstruction of Vesta exists (this
project's kernel, `vesta_gaskell_256_110825.bds`, is the Q=256 *downsample* of it — see
"Why 'preliminary Gaskell DSK256'" below). Refitting Case 1 against the Q=512 mesh would
give a direct empirical measure of θ̄'s shape-model sensitivity (same surface, ~4x finer
plates, isolates the mesh-resolution effect from any data change). Obvious first item for
a systematic budget when one is built — do not act on this without being asked.

**Dec 30 2026: a first measurement exists** (other DSK family: the grv221108 icq0256/0512/1024, 50
Survey images, see "Shape-resolution test"), and it depends on the weighting. From 1.66 km to
0.42 km facets theta_bar changes by +0.02 to +0.09 deg with floor weighting (largest step between two
meshes 0.12 deg) and by -0.20 to -0.62 deg with statistical weighting; fit errors 0.2-1.2 deg.

## Validated Shadow Filter: iof > 0.01

The `iof > 0.01` pre-filter (Config A of `scripts/utils/run_prelim_physfilter.py`; originally the 1% sampler `extract_resolved_sample_hapke_dsk256.py`, deleted Dec 2026 (`chore/retire-old-scripts`); recover from git history) is a **validated shadow exclusion filter**, not a brightness selection bias. Evidence:

- **Physical floor**: darkest known Vesta terrain (albedo ~7%) at i=50° gives iof_min ≈ 0.045, which is 4.5× above the 0.01 cut. No illuminated Vesta surface in the i<50° domain can have iof < 0.01.
- **Distribution gap**: within i<50°, e<50°, 18.62% of pixels have iof<0.01; of those, 14.2% are deep shadow (iof<0.001), 4.4% cast/partial shadow. No continuous population exists between iof=0.01 and the physical minimum.
- **Mean iof of dark pixels**: 0.00076 — consistent with shadow, not dark albedo.
- **Incidence distribution of dark pixels**: mean 55.5° but mean of dark pixels IN the fit domain (i<50°,e<50°) = 37.3° — these are topographic cast shadows inside moderate-incidence bins, not high-incidence penumbra.

**Correct framing** (pre-fix numbers — see CRITICAL section): "Case 1 achieves 10.902% fRMS on the illuminated Survey F1B regime (iof>0.01, i<50°, e<50°, 950 bins). Including shadow-contaminated bins inflates fRMS to ~25% without changing fitted parameters' physical validity."

Without the shadow filter (full data): fRMS=24.975%, theta_bar=3.592°, w=0.3806 (from `prelim_physfilter_25799987.out`, Config B, 949 bins).

**Results log:** fit results harvested from executed notebooks live in `results/hapke_case_regions.csv` (column `geometry`: **`v3_grv221108` = current, `v2` = superseded**, see "Survey v3" and "Fits on v3") (column `shape` = the DSK, icq0256 / icq0512 / icq1024 or gaskell_dsk256_110825 for v2: filter on it, three meshes share the label `v3_grv221108`) (one row per notebook × case × weighting × dark_cut × geometry × shape; `.md` beside it is regenerated, don't edit), values copied verbatim from saved outputs, blank = not printed.
Append a new run (read-only on the notebook, on a compute node): `python scripts/analysis/extract_notebook_results.py --notebooks <nb.ipynb ...> --dark-cut <label> --cube-must-contain <cube-name-part, e.g. _nocut> --output results/hapke_case_regions.csv` (existing keys are skipped; `--replace` overwrites; notebooks whose printed cube doesn't match are refused, so a stale run can't be logged under the wrong dark_cut).

## Data Sources

| parquet | rows | iof filter | notes |
|---|---|---|---|
| `binned_prelim_iof001.parquet` | 950 bins | >0.01 | **headline fit input**; full 682M pixels, iof>0.01 (Config A) |
| `binned_prelim_physfilter.parquet` | 949 bins | none | Config B (no iof cut), reference only, 24.975% |
| `combined_rc_survey_sample_corrected_dsk256.parquet` | 6.7M (Survey) | >0.01 | 1% sample — archived, superseded by full-data fit; builder and its readers deleted Dec 2026 (`chore/retire-old-scripts`); recover from git history |
| `survey_5pct.parquet` | 33.5M | >0.01 | residual decomposition input |
| `binned_prelim_1pct.parquet` | 934 bins | none | 1% sample, no iof cut, 26.442% — archived |
| `binned_survey_110825.parquet` | 944 bins | none | 110825 DSK full data, 30.979% |

## Residual Decomposition

The diagnostic scripts use the **full-data committed parameters and Hapke-2002 H-function**:
- ~~`diag_decomp_testB.py`~~ — orthogonal CV decomposition (CV_trend, CV_other); deleted Dec 2026 (`chore/retire-old-scripts`); recover from git history. Its method lives on in `scripts/diagnostics/residual_decomposition.py` and `Weighting.derive_systematic_floor`.
- `diag_albedo_heterogeneity.py` — N/S albedo signal (survey_5pct.parquet)
- `diag_albedo_geometry.py` — surface-locked vs geometry artifact test
- ~~`diag_resolution_diskfn.py`~~ — 18m vs 7x7 disk-function comparison; deleted Dec 2026 (`chore/retire-old-scripts`); recover from git history

**Last confirmed run** (job 25799983, theta_bar=5.496 — STALE, superseded):  
CV_trend=5.13%, CV_other=8.31%, ~~albedo r=0.810~~ (r=0.81 RETRACTED — see CRITICAL
section; all decomposition numbers are pre-fix).

**Pending re-run** with full-data params (job 25801546, theta_bar=8.2662):  
`submit_decomp_fulldata.sh` submitted. Will update values once complete.

## Completed Results

- Job 25799987: full-data Case 1 fit — headline result (PRE-FIX, invalidated by the pixel-geometry bugs). Config A fRMS=10.902%, theta_bar=8.2662°. Config B fRMS=24.975%.
- Job 25799983: decomposition at theta_bar=5.496 — **superseded** by job 25801546.

## Key Scripts

| script | purpose |
|---|---|
| `scripts/utils/run_baseline_fit.py` | original Case 1/2/3 fitter (`run_case`, `build_survey_loie`); reads the archived 1% combined parquet. Several scripts still import it from its pre-Aug-6 path `scripts/run_baseline_fit.py`, which no longer exists; `residual_decomposition.py` uses the right path |
| `scripts/utils/run_prelim_physfilter.py` | full-data both-filter fit; outputs binned_prelim_iof001.parquet |
| `scripts/submit/submit_prelim_physfilter.sh` | SLURM for above |
| `scripts/submit/submit_decomp_fulldata.sh` | SLURM for decomposition at full-data params (job 25801546; now runs only the two albedo diagnostics) |
| `scripts/utils/run_controlled_comparison.py` | 1% controlled prelim vs 110825 comparison |

## H-function Note

`isotropic_h=True` = Li et al. 2013 IMSA form H(x)=(1+2x)/(1+2γx).  
`isotropic_h=False` (default) = Hapke 2002 approximation.  
The committed Case 1 and all production fits use `isotropic_h=False`.  
The decomposition diagnostics previously used `isotropic_h=True` with stale parameters — this has been corrected.

## Disk-Integrated Photometry

**Definition (this codebase, authoritative):** "disk-integrated" means the area-weighted
SUM of reflectance over one image's illuminated+visible disk at a single epoch — the
quantity proportional to total flux received by a distant observer. Implemented in
`src/photometry/aggregation/disk_integrate.py` (`integrate_observed`/`integrate_modeled`),
built on top of the existing disk-resolved `BasePhotometricModel.reflectance()` machinery
with no new physics or separate equation — pure aggregation.

This is **not** what `ARCHITECTURE_DECISIONS.md` calls "disk-integrated" elsewhere (its
phase-angle-binned aggregation of many pixels from many different images/geometries into
one phase bin — that's a different, legitimate operation, just a naming collision). That
document is stale/unreliable on this specific point; this file is authoritative.

**Which area column to use — a physics decision, not an implementation detail.** Weight
by `projected_area_km2` (= `pixel_solid_angle_sr * range_km^2`, the sky-plane/foreshortened
footprint), **not** `pixel_area_km2` (the true, unforeshortened surface area on the body,
`.../cos(emission)`). Disk-integrated brightness is defined as total flux to a distant
observer, which integrates over projected area — this is the convention in Li et al. 2013
and every published disk-integrated phase curve. `pixel_area_km2` is the right quantity
for mapping/resolution questions ("how many km² of surface does this pixel sample"), but
using it to weight a disk integral is wrong.

Verified concretely, not asserted: for a Lambertian sphere (I/F = albedo·μ₀/π), weighting
by projected area (∝μ₀·μ, i.e. incidence×emission cosines both present) reproduces the
classical Lambert phase function `Φ_L(α) = (1/π)[sin α + (π−α)cos α]` — specifically,
`Σ(I/F·projected_area) = albedo·R²·(2/3)·Φ_L(α)` — to numerical precision (cross-checked
against independent grid quadrature). Weighting by true surface area (∝μ₀ only) does
**not** reproduce it — e.g. at α=90° the two integrals differ by ~57%. See
`tests/test_disk_integrate.py::test_lambertian_sphere_matches_phase_function_closed_form`
(the load-bearing correctness test for this module) and its companion
`test_true_surface_area_weighting_does_not_match_phase_function`, which pins the negative
result in the suite so a future refactor can't silently swap the weight back.

**Geometry ETL schema (as of this decision):** `geometry_engine.compute_geometry()` now
writes four area-related columns per pixel: `range_km`, `pixel_solid_angle_sr` (both raw
ingredients, so either derived quantity can be recomputed/audited without re-running
SPICE), `pixel_area_km2` (true surface area, NaN above `max_emission_for_area_deg`,
default 89°, not clipped), and `projected_area_km2` (no singularity, use this one for
disk integration). **All existing raw geometry parquets predate this schema change and
lack all four columns** (`geometry/gaskell_256/`, `geometry/gaskell_256_legacy/`,
`geometry/ellipsoid/`, `geometry/gaskell_dsk256_110825/` — on the order of 42,000 raw
per-image files across RC/Survey/HAMO/LAMO, plus every silver/golden product derived from
them). Using `disk_integrate.py` on real data requires re-running the geometry grind for
the relevant images; nothing has been regenerated yet — this is a known, reported gap, not
an oversight.

### Approach-phase golden layer — commit 29c3b00's output is INVALID, do not use

`scripts/golden/build_approach_disk_integrated_golden.py` produces a disk-integrated
golden layer for approach-phase (barely-resolved) F1B images via aperture photometry
instead of per-pixel geometry (Vesta occupies too few on-body pixels at approach range
to justify the full sincpt ray-tracing loop). **The version committed at `29c3b00`
("tiered aperture photometry") is invalid.** A whole-frame blind background-threshold
search does not reliably find Vesta: on faint point-source frames the true signal sits
at the noise floor while the background has fat non-Gaussian tails, so the
flux-weighted centroid locks onto whichever unrelated bright feature dominates instead
— concretely confirmed as a background star with a CCD-blooming streak, 69px from
Vesta's true position, on a real frame. A "perfect" Spearman phase-trend and tight
repeat-frame agreement both survived on that wrong target, because the star's
brightness happened to also vary coherently with time — **trend-based validation
without provenance is not validation.**

Fixed at `e9f07f9` (SPICE-seeded search: predict target pixel + angular size from
ephemeris first, restrict detection/centroiding and aperture radius to that predicted
neighborhood — see the module's own docstring for the full mechanism and the failure
modes it replaces). Any parquet or analysis produced by an earlier commit of this
script should be treated as unvalidated and discarded, not reused. Validate a rebuild
against provenance (`centroid_offset_px` small and stable; `n_pix_aperture` scaling
with `estimated_target_diameter_px` across campaigns; aperture-vs-per-pixel agreement
on a control frame) before trusting any phase-curve trend built from it.

**Provenance re-validated after the fix** (job 26421691, real approach frames):
`n_pix_aperture` vs. predicted target area correlation = 0.9996 across campaigns
(20–80px predicted diameter) — confirms the aperture now genuinely scales with target
size instead of the old bug's near-constant radius. `centroid_offset_px` is sub-4px for
those same brighter/larger campaigns, but a real, bounded residual of 11–19px remains
on the faintest point-source frames (2011123/2011159, 4.6–16px predicted diameter) —
signal that close to the noise floor still has real centroiding scatter even inside a
correctly-restricted window. Not a bug to chase further; folded into the reported
uncertainty at `b4201e5` (`centroid_position_uncertainty_term`).

**Absolute radiometric scale: UNVERIFIED. Aperture-derived I/F is relative-only —
fit with a free scale factor, do not treat it as absolute.** Two independent controls
were attempted and both failed to validate an absolute conversion, for two different,
well-understood reasons — not the same bug recurring:
- **Survey control** (job 26421691, target ~1874px, fills 44–99% of the frame): aperture
  read **8.6x too high**. Root cause: a single whole-frame background statistic is
  contaminated by real on-body signal once the target dominates the frame — the same
  class of failure the original bug had, just in the background estimate instead of the
  centroid. Does not apply to the aperture method's actual operating range (it never
  runs above `MAX_ADAPTIVE_TARGET_DIAMETER_PX`=200px in production).
- **Whole-disk approach cross-check** (job 26432708, 6 frames from the newly-ground
  `2011198_OPNAV_017`/`2011199_OPNAV_018`, 397–527px, 200px cap manually overridden as a
  diagnostic only): aperture read **1.4–2.4x too high** (mean 1.81x). Root cause: at
  these ranges Vesta is a partially-illuminated **crescent**, not a uniform disk — the
  true flux-weighted centroid sits genuinely off the SPICE geometric center (68–85px
  offset, physical, not an error, confirmed by opposite-sign offsets between the two
  campaigns), and a circular aperture sized from the geometric radius necessarily
  integrates over dark on-body surface and off-body space beyond the illuminated
  crescent's true extent. More clean background than Survey (ratio much closer to 1
  than Survey's 8.6x), but the crescent-shape mismatch is a different, uncontrolled
  confound that this test couldn't isolate from a pure calibration check.

Both controls sit outside the point-source tier's actual regime (near-full-phase,
23–42°, where crescent effects are much smaller) and neither answers the calibration
question cleanly for it. Decision: stop pursuing absolute validation for this method;
any fit against the aperture golden layer must include a free scale factor (per
exposure-duration tier, given the 60x long/short-exposure discrepancy also found
earlier), not a fixed absolute I/F conversion.

## Data Provenance

=== DATA PROVENANCE (as of June 21, 2026) ===

GEOMETRY TABLES — 04_geometry_tables_fast/

| Phase   | Parquets | Pixels        | mean_iof | f_solar | Status          |
|---------|----------|---------------|----------|---------|-----------------|
| RC      | 423      | 140,883,994   | 0.125    | 892.0   | VERIFIED        |
| Survey  | 1153     | 982,431,748   | 0.103    | 892.0   | VERIFIED        |
| HAMO    | 1089     | 1,141,899,264 | 0.106    | 892.0   | VERIFIED Jun 15 |
| LAMO    | 4,349    | 4,560,257,024 | 0.082    | 892.0   | VERIFIED Jun 19 |

SUPERSEDED: 04_geometry_tables/ (older pipeline, not used)

DELETED: 04_geometry_tables_dsk256_WRONG_FSOLAR_1473/ — removed Jun 21 2026.
  Built with f_solar=1473.4 (wrong). Controlled comparison result (1.6518×
  scaling factor) committed to CLAUDE.md. No longer needed.

NOTE: LAMO mean_iof=0.082 is lower than Survey/HAMO (0.103/0.106) due to
  mean_inc=61.2° (late-LAMO solar geometry + OpNav images at extreme geometry).
  max_inc=123.6° indicates shadow pixels in raw tables — removed by iof>0.01
  silver layer filter. triangle_violations=0.00203% (shadow pixel geometry
  edge cases, below 0.01% threshold). px/image=1,048,576 = full 1024×1024 FC2
  chip (body fills FOV at 210km altitude, same as HAMO at 680km).

GEOMETRY TABLES — geometry/dsk256/ (MISSION-SCIENCE DSK)

| Phase  | Parquets | Pixels          | mean_iof | f_solar | Status          |
|--------|----------|-----------------|----------|---------|-----------------|
| Survey | 845      | (no sentinel)   | —        | 892.0   | from prior run  |
| HAMO   | 1,089    | 1,141,899,264   | 0.106    | 892.0   | VERIFIED Jun 20 |
| LAMO   | 4,349    | 4,560,257,024   | 0.082    | 892.0   | VERIFIED Jun 21 |

GEOMETRY TABLES — geometry/ellipsoid/ (TRIAXIAL ELLIPSOID)

| Phase  | Parquets | Pixels      | mean_iof_daylight | f_solar | Status          |
|--------|----------|-------------|-------------------|---------|-----------------|
| Survey | 816      | 679,710,522 | 0.137             | 892.0   | VERIFIED Jun 21 |

NOTE: Ellipsoid Survey: mean_iof_all=0.100, mean_iof_daylight=0.137 (iof>0.01, inc<80°).
  816 images = 845 F1B total - 29 approach images (DOY 11123).
  679M px < 816M expected (full-frame) because body doesn't fill all corners of
  FOV for every Survey-phase pointing at 2700 km altitude.

=== CALIBRATED IMAGES — CORRECTED INVENTORY ===

data/calibrated_raw_images/hamo/
  DOY 2011-246 to ~2012-196 (HAMO-1 epoch)
  Contains: HAMO-1 imagery + overlap with LAMO epoch

data/calibrated_raw_images/lamo/
  DOY 2011-312 to 2012-121 (Nov 2011 – May 2012)
  Contains: REAL VESTA LAMO DATA — COMPLETE (4,349 F1B images)
  NOT mislabelled — this IS the LAMO-phase data

  Breakdown:
    192 F1B  DOY 11312–11345  Transfer-to-LAMO (OpNav observations)
    4,157 F1B DOY 12077–12118  LAMO CYCLE15–CYCLE20 (late LAMO)
    0 F1B    CYCLE1–CYCLE14    Dawn did NOT do F1B imaging early LAMO

  PDS verification (Jun 2026): PDS INDEX.TAB has exactly 4,349 F1B
  LAMO+Transfer-to-LAMO entries; all match on-disk filenames.
  Early LAMO cycles (CYCLE1–CYCLE14) exist in PDS DATA directory
  but contain only non-F1B filter images — no F1B data to download.
  On-disk set is COMPLETE — no additional download needed.

LAMO F1B coverage per PDS: DOY 11312–12118
PDS volume: sbnarchive.psi.edu/pds3/dawn/fc/DWNVFC2_1B/

HAMO geometry tables were built from both hamo/ + lamo/ correctly
(lamo/ holds real LAMO-epoch images, not a mislabelling).

=== SPICE CK COVERAGE ===

Present (in data/spice_kernels/ and ck/ subdirectory):
  - dawn_fc2_110723_120725_grv221108_v1.bc: Jul 2011 – Jul 2012
  - 283 quicklook/weekly CK segments: Sep 2007 – Jan 6 2013

CK FULLY COVERS VESTA LAMO (DOY 11346–12167):
  Precision FC2 CK (Jul 2011 – Jul 2012) covers entire LAMO epoch.
  Quicklook CKs through Jan 6 2013 also span this range.
  No additional CK download needed for LAMO geometry grind.

NOTE: 36 dawn_sc_13*.bc files (cruise-to-Ceres, Jan–Sep 2013)
  were downloaded in error Jun 2026 and remain in scratch/ck/.
  They have been removed from dawn_dynamic.tm (backup .bak.20260616*).
  Irrelevant for Vesta pipeline — no further action needed.

KNOWN GAP (Jul 19 2026): 49 HAMO F1D images excluded — unrecoverable CK gap.
  DOY 2012-181 (Jun 29), ~07:00-15:00 TDB region contains a genuine
  spacecraft attitude-telemetry gap. Confirmed via direct SPICE
  ckgp/pxform probing, not just ckcov file-boundary metadata — ckcov
  reports the segment as "covered" but per-epoch pointing lookups fail
  throughout the window, consistent with a real CK Type 3 internal gap
  (segment-level boundary != gap-free interior coverage). Not a metakernel
  loading omission: dawn_sc_120625_120701.bc IS loaded (confirmed present
  in the active kernel pool) and its file-level date range nominally
  covers this window, but the actual telemetry is missing at this specific
  epoch. Checked all 324 CK files on disk (both loaded and unloaded) for
  -203000 (DAWN_SPACECRAFT) coverage of this window: none exist anywhere.
  Unrecoverable with data currently on disk. Excluded from geometry
  tables; HAMO all-letter final: 5,498/5,547 (99.1%).

KNOWN GAP (Aug 7 2026): data/dtm/DTM_VESTA_93M.TIF is 0 bytes (broken/empty
  file), discovered during the 03_dtm -> dtm rename audit. The other 5 files
  in data/dtm/ (dawn_vesta_SPG20160901.lbl/.tpc, the 3 VE_HAMO_G_*_DTM.IMG
  rasters) are intact and load-bearing per run_ingestion.py's DTM-foundation
  check. Not re-downloaded yet — flagged only, not chased tonight.

=== OPEN ITEMS ===

[x] LAMO geometry grind — COMPLETE (Jun 19 2026, job 25886790)
    4,349 parquets, 4,560,257,024 pixels, mean_iof=0.082, f_solar=892 VERIFIED
    Validation job 25892508: all PASS/FAIL checks passed.
    [ ] Build LAMO silver layer (next step):
        Mirror Survey silver build; filter F1B, i<80, e<80, iof>0.01
        Source: 04_geometry_tables_fast/lamo/
        Output: 06_silver_layer_lamo/lamo_dsk256.parquet

[x] RC mean_iof formal verification — CLOSED (0.125 confirmed)

[ ] HAMO silver layer build — READY TO START
    Mirror Survey silver build:
    - Filter: F1B only, i<80, e<80, iof>0.01
    - Source: 04_geometry_tables_fast/hamo/
    - Output: 06_silver_layer_hamo/hamo_dsk256.parquet
    - Note: include both hamo/ and lamo/ geometry parquets
      (lamo/ holds real LAMO-epoch data, both already ground)

=== 110825 DSK + ELLIPSOID GEOMETRY GRINDS — COMPLETE ===

[x] Job 1: HAMO 110825 DSK (F1B only) — COMPLETE (Jun 20 2026, job 25893871)
    1,089 parquets, 1,141,899,264 px, mean_iof=0.106, f_solar=892
    Sentinel: logs/hamo_110825_geometry_complete.sentinel VERIFIED

[x] HAMO all-letter (F1B-F1G) geometry grind — COMPLETE (Jul 19 2026)
    5,498/5,547 parquets (99.1%) in geometry/dsk256/hamo/
    49 F1D images excluded — unrecoverable CK gap, see SPICE CK COVERAGE
    above ("KNOWN GAP" entry). Full verification performed: sacct exit
    codes for all submission jobs, parquet-count reconciliation against
    raw *F1[A-Z].IMG inventory (5,547 on disk), zero duplicates, zero
    misfiled images from other phases, content spot-checks (row count,
    mean_iof, incidence range) across multiple slices/letters.
    Fixed during this grind: run_geometry.py previously hardcoded its
    output directory from --mode, silently diverging from the real
    committed baseline location — now a required --output-subdir CLI
    arg with no default. Also fixed: _phase_subdir_from_image_path()'s
    silent default-to-"survey" fallback had contaminated the committed
    survey/ baseline with 16 unrelated images earlier in this session
    (from ad-hoc .FIT-adapter test runs whose paths didn't contain
    rc/survey/hamo/lamo); root-caused but not yet fully fixed at the
    function level (deferred in favor of the required --output-subdir
    workaround) — see tests/test_phase_subdir_routing.py's documented
    "KNOWN DESIGN GAP" test for the still-open follow-up.

[x] Survey/LAMO all-letter (F1C-F1I) geometry grind — COMPLETE (Jul 29 2026)
    Mirrors the completed HAMO all-letter grind above: F1B baselines for
    Survey (845 images) and LAMO (4,349 images) are already complete, so
    this grinds the remaining non-F1B version letters (F1C through F1I;
    the letter is the product version, not a filter -- see "Survey v2" below)
    into the SAME committed directories
    (geometry/dsk256/survey/ and .../lamo/), same pattern
    as HAMO's F1B + F1B-F1G coexisting in geometry/dsk256/hamo/.
    Downstream silver-layer builds must keep filtering F1B only (unaffected).

    Pilot batch COMPLETE (Jul 20 2026, jobs 26116492-26116499):
    8 jobs (4 Survey slices + 4 LAMO slices, 50 images/slice, 400 total).
    All COMPLETED, exit 0:0, 0 ERROR/Traceback, 0 terminal task errors.
    Parquet counts: survey 845→1045 (+200), lamo 4349→4549 (+200), both
    matching expected upper bound exactly. Slice-to-parquet cross-reference:
    400/400 present, 0 missing. Content spot-checks (3 Survey + 2 LAMO,
    row count/mean_iof/incidence+emission range): all physically plausible.
    NOTE: pilot job logs/names say "hamo_pilot" — leftover script/template
    name (scripts/submit_hamo_pilot.sh reused for the pilot slices), not a
    phase-routing bug; verified via each log's own slice= header line.

    Throughput finding: cross-phase concurrency (4 Survey + 4 LAMO jobs
    running simultaneously) measured at 491.1 img/hr (400 images / 48:52
    slowest-job elapsed), vs the HAMO same-phase 8-job baseline of
    1,086.8 img/hr — only 45.2% of same-phase throughput. Likely cause:
    concurrent jobs loading different SPICE metakernel time windows
    (Survey vs LAMO epochs) increases kernel-pool/I/O contention vs HAMO's
    8 same-phase jobs sharing one metakernel window.

    Decision: full remaining batch runs as SEQUENTIAL same-phase batches
    (Survey full batch, then LAMO full batch via SLURM --dependency=afterok
    chain), not mixed concurrent, to avoid the cross-phase throughput
    penalty. See scripts/submit_survey_allletter.sh and
    scripts/submit_lamo_allletter.sh.

    Full batch COMPLETE (Jul 29 2026), submitted via a Prefect grind_phase
    flow (scripts/prefect_grind_phase_flow.py) for dashboard visibility,
    running against a persistent worker (work pool "geometry-grind",
    deployment grind-phase/grind-phase) — not tied to any single SSH
    session. Survey: 8 jobs (26161512-26161519), 108 images, 8:02-32:37
    min each, all COMPLETED exit 0:0. LAMO: 8 jobs (26161523-26161530),
    5,894 images, 4:06-5:39 hr each (within the 12:00:00 budget), all
    COMPLETED exit 0:0, each submitted with
    --dependency=afterok:<all 8 Survey job IDs> so LAMO only started
    once Survey fully succeeded (SLURM-side trigger; Prefect layered on
    top for monitoring only, per the cross-phase throughput penalty
    found in the pilot).

    Final reconciliation, both phases:
    - Survey: raw=1,153, committed=1,153, remaining=0, contamination-clean.
      845 (F1B) + 200 (pilot) + 108 (this batch) = 1,153 exact.
    - LAMO: raw=10,443, committed=10,443, remaining=0, contamination-clean.
      4,349 (F1B) + 200 (pilot) + 5,894 (this batch) = 10,443 exact.
    - Slice-to-parquet cross-reference: 108/108 Survey, 5,894/5,894 LAMO,
      0 missing on either phase.
    - All 16 job logs: 0 ERROR/Traceback, 0 terminal task errors, and
      each job's "Successful files" count matches its slice size exactly.
    - Content spot-checks (5 Survey: 2xF1C/3xF1D — F1F already exhausted
      by the pilot; 5 LAMO: F1C/E/F/H/I): all physically plausible, row
      count/mean_iof/incidence+emission range. One LAMO F1E frame showed
      incidence 93-97° (sun below horizon for the whole image, mean_iof
      ~1.5e-5) — an extreme-geometry raw frame, not a defect; consistent
      with the documented iof>0.01 silver-layer shadow filter not yet
      applied at this raw-table stage.

    Unlike HAMO, zero images excluded — no CK gap or equivalent found on
    either phase; both reconcile exactly to zero missing/duplicate/misfiled.

[x] Job 2: LAMO 110825 DSK — COMPLETE (Jun 21 2026, job 25893955)
    4,349 parquets, 4,560,257,024 px, mean_iof=0.082, mean_inc=61.2°, f_solar=892
    non_f1b=0; n_images=4349 PASS; mean_iof in [0.06,0.20] PASS
    Sentinel: logs/lamo_110825_geometry_complete.sentinel VERIFIED

[x] Job 3: Survey ELLIPSOID — COMPLETE (Jun 20 2026, job 25898149)
    816 parquets, 679,710,522 px, mean_iof_daylight=0.137, f_solar=892
    non_f1b=0; n_images=816 PASS; mean_iof_daylight in [0.08,0.25] PASS
    Sentinel: logs/survey_ellipsoid_geometry_complete.sentinel VERIFIED
    NOTE: 1 stray approach-image parquet (FC21B0001898, DOY 11123) removed
    before validation — created by early smoke test via --image flag.

[ ] MCMC submission — pending geometry completion

[ ] DPS abstract — deadline July 1

[x] ACM payment — DONE June 19

=== VALIDATED PIPELINE STATE ===

Production fit source: 04_geometry_tables_fast/survey/
  F1B only, 845 contributing images, f_solar=892
  Committed parameters: w=0.4656, g=-0.3325, θ̄=8.38°
  ~~CV-RMSE=9.223% = √(5.125²+7.669²) exactly~~ RETRACTED — untraceable (CRITICAL section)
  Reduced chi-square=1.31 (floor-weighted, floor=CV_other·mean_iof)

  **`04_geometry_tables_fast/` no longer exists under that name (confirmed via `find`,
  Sep 18 2026) -- undocumented rename, not a deletion. The committed Case 1 fit
  (`logs/prelim_physfilter_25799987.out`) reads `data/04_geometry_tables_fast/survey/
  *F1B*.parquet`; the current `run_prelim_physfilter.py` reads
  `data/geometry/gaskell_256/survey/*F1B*.parquet` instead -- same 845 F1B parquets,
  same `committed_params.py` provenance note ("04_geometry_tables_fast"), same file
  layout/mtimes (May 23-24 2026). Treat `geometry/gaskell_256/survey/` as the current
  name of this directory for any future provenance check against the committed fit.
  No rename record exists anywhere in this repo (scripts, commits, or CLAUDE.md) --
  same untraceable-state failure class as the 7.669% figure below.**

  **29-frame contamination check (Sep 18 2026): Case 1 is uncontaminated.** The 29
  DOY-11123 frames misfiled under Survey (relocated to `calibrated_raw_images/
  approach/` earlier this project) are physically present in `geometry/gaskell_256/
  survey/` (part of the 845 F1B count above) but contribute **zero** pixels to the
  fit: 468 raw pixels total across all 29 files (Vesta unresolved at ~1.22M km range,
  phase=42.73°), max iof=0.0001 -- two orders of magnitude below the iof>0.01 shadow
  cut -- and `COUNT(*) FILTER (WHERE iof>0.01 AND incidence<50 AND emission<50) = 0`.
  None reach the 950 fit bins. w=0.46993/g=-0.33688/θ̄=8.2662° are unaffected; no
  re-fit needed. (A separate, unrelated set of 29 same-DOY stale parquets existed
  under `geometry/gaskell_dsk256_110825/survey/` -- this session's own relocation
  leftovers, not the ones checked here -- deleted Sep 18 2026, along with ~1.1GB of
  disposable scratch geometry dirs.)

  **CV-RMSE=9.223%/CV_other=7.669% above: NOT REPRODUCIBLE from the current repo.**
  Note also this parameter set (w=0.4656, g=-0.3325, θ̄=8.38°) is not the committed
  Case 1 fit (w=0.46993, g=-0.33688, θ̄=8.2662° -- see "Committed Case 1 Result" up
  top), which may be part of the gap. A direct re-implementation of
  `diag_decomp_testB.py`'s own method (script since deleted, Dec 2026; fixed 10°-wide incidence bins, r=pred-obs),
  run on the same Survey lt50 dataset (906 bins, phase<80, `survey_7x7_geometry.
  parquet`) but WITH the committed Case 1 parameters, gives **CV_other=8.44%**, not
  7.669%. Which script/run/parameter-set actually produced 7.669% is unknown --
  several decomposition-script variants exist (see the parked item below) and
  none of them stamp their output with enough provenance to trace a committed
  number back to the run that made it. Don't trust 7.669% as a target to
  reproduce; use the numbers below instead, which ARE reproducible (job
  26491388, `.tmp/validate_systematic_floor.py`, same dataset, committed Case 1
  params):

  | method | floor (I/F) | CV_other-equivalent |
  |---|---|---|
  | `Weighting.derive_systematic_floor(residuals, group_by=incidence, n_bins=10)` | 0.013017 | 8.36% |
  | same, n_bins=6 | 0.013073 | 8.39% |
  | direct re-implementation of `diag_decomp_testB.py`'s own method (fixed 10°-wide bins) | 0.013149 | 8.44% |
  | Hapke.ipynb's `0.083 * mean_iof` magic number (the constant this replaces) | 0.012930 | 8.30% |

  All four agree within 1.7% of each other -- real validation that the
  quantile-binned generalization in `Weighting.derive_systematic_floor` is a
  faithful stand-in for the original fixed-bin method, not a different
  quantity. **`Weighting.derive_systematic_floor(residuals, group_by=incidence)`
  (`src/photometry/fitting/weighting.py`) is now the canonical way to get this
  number -- the `0.083 * mean_iof` hardcoded constant in Hapke.ipynb is
  superseded, don't add new copies of it.**

DSK kernel: vesta_gaskell_256_110825.bds
  SHA-256: b9c3c81a... (48,022,528 bytes)
  Source: NAIF DAWN SPICE archive, mission-science Gaskell SPC

f_solar: 892.0 W/m²
  Derivation: Albedo Anchor from Li et al. 2013 Table 2
  Physical check: 892/1361 = 65.5% of solar constant ✓
  Primary source: Sierks et al. 2011 (F_solar not directly
  tabulated for F1 broadband; derived via spectral integration)

## Survey v3: the grv221108 regrind (Dec 27-28 2026) -- the current Survey product

**What it is.** Every raw Survey image (1,124, all version letters) traced by the engine at
main `4db1e81` (PR #32 merged) with the fixed kernel set `kernels/dawn_vesta_grv221108_v1.tm`
(DSK icq0256 + `dawn_vesta_grv221108_v1.tpc`, FC2 CK pointing, ISIS time; frame as in "Frame
from `7238ebf` on" below), DSK/UNPRIORITIZED, column direction from the phase table
(col0_minus_x). No fit was run here; the user's notebook fits on v3 are below ("Fits on v3").

- **Gate** (job 27131774, `submit_engine_gate.sh` on the 20 engine-gate images, commit
  `4db1e81`): crater gate 5/5, median 0.12 px, max 0.34 px; check_registration 20 images,
  median 0.12 px, common rotation 0.016 deg (p 0.022, 0.15 px rms: not significant).
  `outputs/engine_gate/survey20_main4db1e81/survey_gate.json` (fingerprint `f5cca1739d3d...`),
  copy `<v3>/gate_survey20_main4db1e81.json`; geometry
  `geometry/engine_gate_grv221108/survey20_main4db1e81/`.
- **Grind** (jobs 27134240-27134247, `scripts/submit/grind_v3/`, 8 slices x 8 workers,
  `--registration-gate` that JSON, batches of 16, each file copied to scratch with retries;
  resumable). Output `/scratch/kaushim07/vesta_data/geometry/grv221108_icq0256_v3/survey/`
  (`<v3>` below): **1,120 parquets + sidecars, 973,467,525 pixel rows**. Without geometry: the
  4 images without an FC2 CK epoch, exactly those of the census (bug log #13):
  FC21B0004430_11224210250F1C (+442.9 s), FC21B0005448_11230153319F1B (+441.7 s),
  FC21B0006121_11235060728F1B (+405.0 s), FC21B0006628_11239091544F1B (-299.9 s)
  (`<v3>/finalize/images_without_geometry.csv`). No other failure, no copy failure.
  Run time: 20:35 to 00:24 (3 h 48 min wall); slices 5,596-13,698 s for 140-141 images; 74,378
  slice-s x 8 workers = 531 worker-s per image (batches 537-5,170 s per 16 images: node load
  varies a lot), about 165 worker-hours.
- **Provenance** (finalize job 27134248, every parquet's metadata vs its sidecar): one value
  each over all 1,120 files: code_commit `4db1e81`, kernel fingerprint
  `f5cca1739d3d624a0bd0834584fb882ac4bf1534159fe10ac86e9204418ea98c`, metakernel sha256
  `4b7b3217...`, the 10 kernels, pair icq0256 / grv221108 tpc, DSK/UNPRIORITIZED,
  col0_minus_x from the phase table, time rule; no metadata/sidecar mismatch, no stray file.
- **Orientation** (`<v3>/orientation_manifest.csv`): **1,097 PASS** (794 F1B, 163 F1C, 72 F1D,
  68 F1F), 18 FLAGGED, 5 FAILED. All 23 non-PASS had the same status in v2 (FAILED: 4081, 4082,
  4083, 4091 F1F and 5079 F1B; FLAGGED: 5954, 6468-6481, 6498-6500). Against v2 (1,094 PASS):
  4 lost (no FC2 pointing), 7 gained (5078 FAILED -> PASS; 6482, 6495, 6496, 6497, 6501, 6706
  FLAGGED -> PASS).
- **Crater check** (job 27138610, `crater_check.py` on 40 PASS images drawn with seed 20261227
  from the 1,011 PASS images not used in any earlier registration/crater/compare check; list
  `<v3>/finalize/crater_images_40_seed20261227.txt`: 28 F1B, 9 C, 3 D): **PASS, 40/40
  accepted, median 0.115 px, max 0.43 px** (FC21B0006526), peaks 0.68-0.93
  (`outputs/grind_v3/crater40_seed20261227.json`, copy in `<v3>/finalize/`). Caveat as for
  the gate: icq0256 is SPC from these images, so this shows self-consistency. (Dec 30: the DSK's own comments say Survey images were not used for the final topography, HAMO/LAMO were; orbit and pointing are shared. See "Shape-resolution test".) Its JSON says
  `licenses_grind: true` (crater_check.py writes that for every PASS), but it cannot license a
  grind: its images are not the fixed `GATE_IMAGES`.
- **Golden cubes** (job 27138622, `build_golden_from_geometry.py`, PASS images of the v3
  manifest only, `--min-iof-cos 0`, otherwise the defaults of the v2 nocut cubes):
  `/scratch/kaushim07/vesta_data/golden/survey_binned_icq0256_i<X>_e<X>_grv221108_v3_nocut.parquet`.

  | region | file | bins v3 (v2 nocut) | pixels v3 (v2 nocut) | images v3 (v2) |
  |---|---|---|---|---|
  | i,e<50 | `survey_binned_icq0256_i50_e50_grv221108_v3_nocut.parquet` | 1,021 (1,017) | 373,625,842 (377,215,647) | 1,097 (1,094) |
  | i,e<60 | `..._i60_e60_grv221108_v3_nocut.parquet` | 1,640 (1,627) | 565,277,933 (568,267,299) | 1,097 (1,094) |
  | i,e<70 | `..._i70_e70_grv221108_v3_nocut.parquet` | 2,365 (2,351) | 727,917,980 (729,426,246) | 1,097 (1,094) |
  | i,e<80 | `..._i80_e80_grv221108_v3_nocut.parquet` | 3,171 (3,157) | 841,571,218 (838,741,604) | 1,097 (1,094) |

  Build metadata (`golden_build`, all four): git_commit `4db1e81`, script clean, input dir
  `<v3>/survey`, orientation CSV `<v3>/orientation_manifest.csv` (sha256 `1f65ce00...`), status
  PASS, 1,097 images, no missing images, bin 5 deg, min_count 10, triangle tol 0.1, silver
  i,e < 80, finite positive I/F, no dark or Li cut; identical settings to the v2 nocut cubes.
  Build 3 min 22 s (job 27138622). Summary `outputs/grind_v3/cube_summary.json` (copy in
  `<v3>/finalize/`).
- **Independent review** (Dec 28, fresh subagent, jobs 27138764/27138728/27138730; files in
  `.tmp/review_v3/`, not tracked): re-derived from the products the counts (1,124 raw = slices;
  1,120 paired files, nothing stray), identical provenance in all 1,120 files and the gate JSON,
  no v2 file (1,120 own inodes, no size or byte match with v2), manifest = sidecars, the 40
  crater images (all PASS, none in the rebuilt 86-image used list), the cube metadata
  (image-id hash = the manifest's PASS ids), and rebuilt the i,e<50 cube with its own DuckDB
  query from the 1,097 parquets: same 1,021 bins, same counts, mean I/F difference 0.0.
  Findings on the code and docs (ungated-pilot gap only narrowed, engine-gate script on exit 2,
  run-time figure, as-run script weaknesses) are fixed, or listed under "Registration gate" and
  in `scripts/submit/grind_v3/README.md`.

**Fits on v3 (Dec 29, the user's notebooks; harvested, audited and independently refit).**
`notebooks/hapke_region_{50,60,70,80}.ipynb` at `5e794c3`/`84df26b`, cubes `..._grv221108_v3_nocut`,
3 cases x 4 weightings (statistical, robust_binned, uniform, floor) = 48 rows, `geometry =
v3_grv221108` in `results/hapke_case_regions.csv` (112 rows: 48 v3 + the 64 v2, now labelled
`v2`, values unchanged). case1 fits w, g, theta_bar (B0 1.03, h 0.04 fixed); case2 also h;
**case3 fits all five = Li et al. (2013) disk-resolved Case 3 (their Table 2; the four cases of
their Table 3 are their disk-integrated fits)** (the helpers' `CASE_LABEL`/`fitting_cases`
call it "B0 free"; unused/overridden, see audit). Floor weighting, as printed:

| region | case | n_bins | w | g | theta_bar (deg) | h | B0 | chi2_nu | CV-RMSE % | floor (I/F) |
|---|---|---|---|---|---|---|---|---|---|---|
| i,e<50 | 1 | 1021 | 0.545006 ± 0.001720 | -0.276429 ± 0.001459 | 24.880 ± 0.428 | (0.04) | (1.03) | 1.021 | 3.229 | 0.00545 |
| i,e<50 | 2 | 1021 | 0.532832 ± 0.010926 | -0.242163 ± 0.013002 | 25.884 ± 0.404 | 0.0978 ± 0.0396 | (1.03) | 1.037 | 3.127 | 0.00524 |
| i,e<50 | 3 | 1021 | 0.484403 ± 0.049027 | -0.155392 ± 0.046059 | 27.896 ± 0.617 | 0.1864 ± 0.0692 | **2.000 (at limit)** | 1.006 | 3.055 | 0.00520 |
| i,e<60 | 1 | 1640 | 0.542152 ± 0.001333 | -0.276178 ± 0.001185 | 23.483 ± 0.279 | (0.04) | (1.03) | 1.008 | 3.917 | 0.00604 |
| i,e<60 | 2 | 1640 | 0.530014 ± 0.012584 | -0.245087 ± 0.016887 | 24.204 ± 0.319 | 0.0924 ± 0.0468 | (1.03) | 1.016 | 3.831 | 0.00589 |
| i,e<60 | 3 | 1640 | 0.508207 ± 0.024831 | -0.194289 ± 0.029657 | 25.342 ± 0.426 | 0.1336 ± 0.0506 | 1.568 ± 0.281 | 0.994 | 3.779 | 0.00587 |
| i,e<70 | 1 | 2365 | 0.540439 ± 0.001036 | -0.276993 ± 0.000925 | 23.181 ± 0.193 | (0.04) | (1.03) | 1.009 | 4.163 | 0.00589 |
| i,e<70 | 2 | 2365 | 0.527447 ± 0.011505 | -0.247288 ± 0.015616 | 23.721 ± 0.254 | 0.0915 ± 0.0427 | (1.03) | 1.015 | 4.080 | 0.00575 |
| i,e<70 | 3 | 2365 | 0.510251 ± 0.018475 | -0.208874 ± 0.022931 | 24.409 ± 0.318 | 0.1204 ± 0.0419 | 1.459 ± 0.177 | 0.996 | 4.036 | 0.00574 |
| i,e<80 | 1 | 3171 | 0.535336 ± 0.000874 | -0.281377 ± 0.000785 | 22.591 ± 0.155 | (0.04) | (1.03) | 1.006 | 4.723 | 0.00611 |
| i,e<80 | 2 | 3171 | 0.522614 ± 0.011512 | -0.254704 ± 0.016279 | 22.983 ± 0.238 | 0.0863 ± 0.0418 | (1.03) | 1.010 | 4.671 | 0.00603 |
| i,e<80 | 3 | 3171 | 0.518047 ± 0.011979 | -0.241989 ± 0.016561 | 23.171 ± 0.240 | 0.0890 ± 0.0368 | 1.217 ± 0.047 | 0.994 | 4.658 | 0.00606 |

(CV-RMSE = `budget_cv_total_pct`. Full precision, all weightings, the v2 rows and a v2 vs v3
table: `results/hapke_case_regions.md`.)
- **At a limit:** only region 50 case3, floor and uniform: B0 = 2.000000, the upper bound of
  `HapkeModel.parameter_bounds()` (B0 0-2; w 0-1, g -1..1, theta_bar 0-60, h 0.001-1). The
  notebooks' `bounds_case*` (B0 0.1-2.5 etc.) only draw the 100 start points; the fitter clips
  starts into the model bounds. Fitted g and h may lie outside the start box (region 50
  case3 g -0.155, h 0.186; region 60 case3 g -0.194), not at a limit.
- **Independent refit** (`scripts/analysis/refit_hapke_regions.py`, main's `src/` only, no
  helpers; jobs 27154054-56, 27154068; `results/hapke_case_regions_v3_refit_validation.csv`,
  876 rows, never overwrites notebook values; run with `scripts/submit/submit_refit_hapke_regions.sh`):
  all 48 fits reproduce. Largest parameter difference 0.0006 sigma (none > 0.1 sigma); every
  printed error, chi2_nu, cost, CV-RMSE, fRMS and floor within half a unit of the last printed
  digit (the largest at 0.498 of a unit: rounding); same limit flags. Notebook CV-RMSE exists only
  for case1 and the floor fits, so the others are not compared. Region 80's first job (27154057)
  hung > 5 min reading the cube on /scratch (Lustre); the rerun (27154068) staged the cube to
  node-local disk (both sha256 printed and equal; the tracked submit script now compares them).
- **Audit** (`results/hapke_case_regions_v3_audit.md`, cell numbers there). No printed fit
  value is wrong. Known defects in the notebooks' text/plots: cell 4 plot title says "< 80°" in
  all four; the "(metrics table: 7.7385%)" text is an old constant; the case1 "Observed vs
  Predicted" plot shows the statistical fit, the case2/case3 ones the last random start (the
  fitter restores the model's parameters); the case3 phase-curve figure prints "(fixed: h =
  0.054)" from the helpers' `fitting_cases` next to the fitted h; the case2/case3 loops first fit "floor" with the
  previous case's floor (stale `results_df` displays right after each loop; the floor cell
  refits, and nothing later uses the stale fit); region 60's case3 section has no execution
  counts (outputs consistent with the refit). Regions 60/70 lack the case1 phase-trend and
  param-correlation cells. `hapke.py` comes from `.tmp/hapke_wt` (13a2955): the whole
  `src/photometry` there is identical to main.
- Harvester: `geometry` column (from the cube name: `_grv221108_v3_` -> `v3_grv221108`, `_v2_`/
  `_v2.parquet` -> `v2`) is part of the row key; a cube with neither is refused; old rows are
  labelled from their own cube name. The `.md` lists v3 first, v2 as superseded, flags every
  parameter at a limit, and ends with a v2 vs v3 floor table (facts only).

**SUPERSEDED by v3 (keep, do not use for new work; nothing was deleted or overwritten):**
- Survey v2 geometry `geometry/gaskell_dsk256_110825_v2/survey/` (misregistered ~12 km, bug #1)
  and its orientation recheck CSV. Two v2 orientation lists exist: `orientation_recheck_1eda8de.csv`
  (1,124 rows, the one the v2 cubes used: 1,094 PASS / 24 FLAGGED / 6 FAILED) and a partial
  `orientation_manifest.csv` (214 rows); only the first is the v2 image set.
- Every v2 golden cube `golden/survey_binned_gaskell_dsk256_110825_*_v2*.parquet` (nocut,
  cutA-D, cut0, licut, iqr provisional), and the compare cubes in `golden/compare_v2_grv/`
  (a 50-image test, not a product).
- Every fit on those cubes: the 64 rows of `results/hapke_case_regions.csv` with `geometry = v2` (on
  `_v2_nocut` or `_iqr_v2_provisional` cubes; the 48 `v3_grv221108` rows of Dec 29 replace them), and the fixed parameters taken from them in
  `scripts/extract/config/ratio_map_case1_floor_nocut.json`.
- The ratio maps `ratio_maps/ratio_map_survey_gaskell_dsk256_110825_v2_*` (v2 geometry and v2
  fits).
- Longitudes are in the grv221108 IAU_VESTA frame now; v2 longitudes differ (other prime
  meridian), so v2 and v3 maps cannot be compared cell by cell without conversion.

## Shape-resolution test: icq0256 / icq0512 / icq1024 on 50 Survey images (Dec 29-30 2026)

**What it is.** The same 50 Survey images (`scripts/submit/shape_resolution/images50_seed20261225.csv`,
the Dec 25 compare list) traced with three meshes of the same gravity-team shape, binned and
fitted (Case 1) identically. Branch `analysis/shape-resolution-test`, engine commit `e7961e6`. A test,
not a product: **icq0256 stays the production DSK** (`DEFAULT_METAKERNEL` unchanged). Full tables:
`results/shape_resolution_50img.md` (`.csv`: every fit, full precision).

| DSK | plates | mean edge (km) | sqrt(mean plate area) (km) | bytes | sha256 |
|---|---|---|---|---|---|
| `dawn_vesta_grv_icq0256_v1.bds` | 786,432 | 1.661 | 1.070 | 30,333,952 | `4633618b...` |
| `dawn_vesta_grv_icq0512_v1.bds` | 3,145,728 | 0.831 | 0.536 | 112,483,328 | `cc48d28208a4b405687b8ee921749d9392d8c93da8d2eb6c19aa2226666c17d6` |
| `dawn_vesta_grv_icq1024_v1.bds` | 12,582,912 | 0.416 | 0.268 | 420,804,608 | `d5a8fecbfaacda6c4e036356889f80a391b6074ee730dc240842f97c3e0a342a` |

- **Kernels:** new DSKs from NAIF `pub/naif/DAWN/kernels/dsk/`, in `spice_kernels_grv221108/`;
  metakernels `kernels/dawn_vesta_grv221108_icq{0512,1024}_v1.tm` = the production one with only the DSK
  entry changed; both registered in `KNOWN_SHAPE_POLE_PAIRS` with `dawn_vesta_grv221108_v1.tpc`. The
  comments of all three DSKs recommend that PCK (and de440.bsp; the set uses de421.bsp), but their MKDSK
  setup loaded `dawn_vesta26j.tpc`, so "built with that PCK" (metakernel comments, elsewhere here) is not
  literally what they say. The same for all three meshes.
- **DSK comment area:** the final topography used HAMO/LAMO/HAMO2 images; Approach and Survey
  images only gave the a priori shape and "were not used to compute the final global topography
  model". So the Survey crater check is less circular than the caveats elsewhere in this file say
  (they call icq0256 "SPC from these images"); orbit and pointing still come from the same solution.
- **256 geometry reused** from v3 (`4db1e81`; `geometry_engine.py` differs from `e7961e6` only by the
  two registry entries). Checked: the 5 gate images retraced at `e7961e6` are identical to v3 in
  every row and column.
- **Checks:** crater gate PASS 5/5 for each DSK, median 0.12 / 0.06 / 0.07 px, max 0.34 / 0.29 / 0.27 px
  (256 / 512 / 1024; job 27154656); orientation 50/50 PASS in all three, provenance differs only in
  the DSK (and its metakernel and fingerprint) and, for 256, the commit (job 27154665, `provenance.json`).
- **Fit control:** the same script on the four full v3 cubes reproduces the notebooks'
  printed Case 1 w, g, theta_bar, their errors and chi2_nu (both weightings) and CV-RMSE, leftover and
  geometry part (floor).

Case 1, floor weighting (statistical weighting: results file):

| region | DSK | w | g | theta_bar (deg) | CV-RMSE % | fRMS % | leftover % | bins | pixels |
|---|---|---|---|---|---|---|---|---|---|
| i,e<50 | 256 | 0.5198 ± 0.0027 | -0.2955 ± 0.0022 | 20.29 ± 1.14 | 5.534 | 6.110 | 4.538 | 991 | 17,923,239 |
| i,e<50 | 512 | 0.5211 ± 0.0027 | -0.2946 ± 0.0022 | 20.26 ± 1.14 | 5.562 | 6.112 | 4.510 | 997 | 17,915,680 |
| i,e<50 | 1024 | 0.5224 ± 0.0026 | -0.2934 ± 0.0022 | 20.38 ± 1.11 | 5.496 | 6.082 | 4.415 | 998 | 17,905,317 |
| i,e<60 | 256 | 0.5238 ± 0.0018 | -0.2890 ± 0.0016 | 20.54 ± 0.48 | 5.900 | 6.437 | 4.816 | 1584 | 26,265,515 |
| i,e<60 | 512 | 0.5248 ± 0.0018 | -0.2883 ± 0.0016 | 20.48 ± 0.48 | 5.910 | 6.447 | 4.774 | 1592 | 26,247,900 |
| i,e<60 | 1024 | 0.5264 ± 0.0018 | -0.2869 ± 0.0016 | 20.60 ± 0.47 | 5.820 | 6.376 | 4.659 | 1595 | 26,205,506 |
| i,e<70 | 256 | 0.5253 ± 0.0014 | -0.2859 ± 0.0013 | 20.61 ± 0.29 | 6.123 | 6.704 | 5.140 | 2277 | 33,704,818 |
| i,e<70 | 512 | 0.5267 ± 0.0014 | -0.2849 ± 0.0013 | 20.63 ± 0.29 | 6.065 | 6.630 | 5.056 | 2285 | 33,678,182 |
| i,e<70 | 1024 | 0.5278 ± 0.0013 | -0.2837 ± 0.0012 | 20.65 ± 0.28 | 6.010 | 6.645 | 4.986 | 2292 | 33,620,252 |
| i,e<80 | 256 | 0.5233 ± 0.0011 | -0.2870 ± 0.0011 | 20.12 ± 0.22 | 6.731 | 11.084 | 5.991 | 3008 | 39,169,239 |
| i,e<80 | 512 | 0.5244 ± 0.0011 | -0.2862 ± 0.0011 | 20.17 ± 0.22 | 6.687 | 10.953 | 5.924 | 3027 | 39,151,603 |
| i,e<80 | 1024 | 0.5252 ± 0.0011 | -0.2853 ± 0.0010 | 20.14 ± 0.21 | 6.663 | 11.143 | 5.879 | 3037 | 39,106,103 |

- Largest change 256 -> 1024, floor weighting: w +0.0026, g +0.0022, theta_bar +0.09 deg; statistical
  weighting: w +0.0025, g +0.0023, theta_bar -0.62 / -0.27 / -0.23 / -0.20 deg (i,e<50/60/70/80; errors 1.2 /
  0.5 / 0.3 / 0.3). Not monotonic: with floor weighting 512 -> 1024 is +0.12 deg for i,e<50 and < 60. Leftover
  falls by 0.11-0.16 percentage points (floor). fRMS at i,e<80 is set by few bins (10 of 3,037 hold 40 % of
  the sum for 1024). These 50-image values are not comparable with the full v3 fits
  (theta_bar 22.6-24.9 there): other images, fewer pixels per bin.
- **Per-pixel change** (median / p90, i,e<80; the other regions agree within 0.2 deg): 256 vs 512
  |di| 1.71 / 5.21, |de| 1.70 / 5.18 deg; 256 vs 1024 2.08 / 6.59, 2.06 / 6.52; 512 vs 1024 1.34 / 4.17,
  1.34 / 4.17.
- **Time per image** (one worker): pilot, all three on one node at once: 362 / 464 / 759 s; the 50
  images: 370 (Dec 25 run) / 461 / 716 s. Ratio to 256: 1.25-1.28 (512), 1.94-2.09 (1024). Limits: in the
  pilot the 1024 images finished on a less loaded node (ratio may be low); the 50 images ran on other nodes
  and, for 256, another day.
- **Full Survey grind estimate** (v3's 531 worker-s per image x ratio x 1,120 images): 165 worker-h
  (256, measured), 206-212 (512), 320-346 (1024), which scales v3's start-up, copy and idle time with the DSK
  too; trace time alone 115 / 143 / 223 worker-h. With 64 workers 2.6 / 3.2-3.3 / 5.0-5.4 h if evenly loaded
  (v3 took 3.8 h wall). Copy stalls come on top (one 13-image slice traced for 27 min and ran 2 h 07 min).
- **Files:** geometry `geometry/shape_resolution_test/{icq0512,icq1024,pilot_icq<q>}/survey/`, cubes
  `golden/shape_resolution_test/survey50_icq<q>_i<X>_e<X>_nocut.parquet`, gates, provenance, comparisons,
  fits and logs `shape_resolution_test/` (all under `/scratch/kaushim07/vesta_data/`). Jobs 27154571-76
  (download, facets), 27154656-75 (pilot to fits), 27161226 (tables). Scripts
  `scripts/submit/shape_resolution/`, `scripts/diagnostics/shape_resolution.py`,
  `scripts/analysis/{fit_shape_resolution,shape_resolution_report}.py`; tests `tests/test_shape_resolution.py`.
- A full grind with 512 or 1024 needs its own engine pilot and gate at its commit
  ("Registration gate"). These gates license only `e7961e6` run from `.tmp/wt_shape`: the kernel fingerprint
  hashes resolved paths, the metakernel's included, so the same commit in another checkout is refused.
- **Independent review** (Dec 30, fresh subagent, own code, `.tmp/review_shape/REPORT.md`, not tracked): no
  error in the products. In all 150 files the metadata differs only in the DSK entries, commit and
  orientation scores; I/F identical in 46.4 M common pixels per pair; i, e recomputed from each DSK at 300
  random pixels in 9 images per mesh match only the file's own mesh; all 12 cubes rebuilt with the same bins,
  counts and mean I/F; all 24 fits reproduced (<= 1e-6 relative in w, g, theta_bar; HapkeModel itself
  shared); medians and p90 of |di|, |de| confirmed. Not checked: a re-trace, raw .IMG values, the crater
  check itself. Its findings on the text and script checks are fixed: `fit_shape_resolution.py` now refuses a
  cube whose geometry directory is not its label's DSK and a control with a missing notebook value (added
  after the run; the review checked the run's inputs directly).

## Orchestrated grind (Jan 2027, branch `feat/orchestrated-grind`)

`scripts/submit/grind_control.sh start --phase <survey|hamo|lamo> --shape <256|512|1024> [--nodes --mem --cores] [--dry-run]`
submits a whole grind: gate (reused if valid) -> slices -> finalize -> crater check -> common image list (Survey, not
icq0256) -> cubes -> results table; then `status`, `resume`, `watch`. Full description:
`scripts/submit/grind_v3/README.md`.

- **Cluster settings only in `configs/cluster.env`** (partition, allowed nodes, `MAX_NODES=2`, even nodes only, memory / cores /
  time per step, paths). Never put a path or node name into the grind scripts or the planner
  (`test_no_path_or_node_name_outside_the_config`). Exception: kernel paths in `kernels/*.tm` (part of the fingerprint).
- Order and node limit are SLURM dependencies, so a run survives the end of Prefect or a session. Plan, submission and resume
  rules: `scripts/prefect/grind_plan.py` (standard library only); `prefect_grind_phase_flow.py` wraps it as the flow
  `orchestrated-grind` (the old `grind-phase` flow is unchanged).
- **Where Prefect runs: never on the login node.** `grind_control.sh` called there submits itself as a short 1-core job (usually about 1 min; Prefect's server may need up to 4);
  in a job of your own (Jupyter terminal) it runs directly, and only there `watch` makes sense.
- The stall, STOP-file, allowed-node and no-overwrite rules are those of the shell scripts; `resume` repeats an early end once,
  a real failure only with `--retry-failed`. A product belongs to one run (`<product>/run_id`, checked by every slice); a
  Survey 512 or 1024 run gets its cubes only once the other shapes are finished (warning at start).
- HAMO/LAMO: gate images `grind_v3/gate_images_{hamo,lamo}.txt` (5 each, the direction-test images); their gates have never
  passed (bug log #4). The cube builder has never run on their size (about 5.5 and 9.3 Gpx; Survey 0.97).
- `golden_results_table.py` writes the 12 fits per cube with the fit code of `refit_hapke_regions.py` (`fit_cases`, shared).
- Tests: `tests/test_grind_plan.py` (fake SLURM `tests/fake_slurm.py`, the real `submit_allowed.sh`).

## Survey v2: frame, version letters, ratio maps, pole check (Dec 2026) -- v2 SUPERSEDED by v3 (above)

**Frame from `7238ebf` on (engine, branch `fix/geometry-grv221108`).** `IAU_VESTA` from
`dawn_vesta_grv221108_v1.tpc` (the gravity team's pole/PM with rates and nutation; pole at
the run's ET ~ RA 309.06, Dec 42.23, i.e. the Dawn revised pole), shape `dawn_vesta_grv_icq0256_v1.bds`
(SPC, 786,432 plates, labelled IAU_VESTA, built with that PCK), orbit
`dawn_grv_110723_120725_221108_v1.bsp`, Vesta `sb_vesta_grv_221108.bsp`, FK `dawn_v16.tf`
(DAWN_FC2 is a CK frame) with pointing `dawn_fc2_110723_120725_grv221108_v1.bc`; no
pck00010, no spacecraft CKs. All fixed in `kernels/dawn_vesta_grv221108_v1.tm` (sha256 in
its comments). latitude/longitude as below, but in this frame: the prime meridian differs
from pck00010's, so v2 and new longitudes are not comparable without conversion.
Everything below until "Version letters" describes the v2 products (before `7238ebf`).

**Frame (v2 products).** All geometry is in `IAU_VESTA` from `pck00010.tpc` (pole RA 305.8, Dec 41.4,
W = 292 + 1617.332776 d; the only Vesta PCK in `dawn_dynamic.tm`); the DSK
`vesta_gaskell_256_110825.bds` segments are labelled `IAU_VESTA` too. `latitude`/`longitude`
come from `spiceypy.reclat` of the sincpt point: planetocentric latitude, east-positive
longitude, stored in (-180, 180]; the ratio maps wrap it to [0, 360). This is not the Dawn
"Claudia" system: approx. Claudia lon = our lon - 150 deg (derived, good to a few deg; the
poles differ too). The Dawn-revised pole is in `data/dtm/dawn_vesta_SPG20160901.tpc`
(RA 309.0319, Dec 42.2228, W = 285.39 + 1617.3329428 d), 2.55 deg from ours; it is not loaded.

**Version letters.** In `FC21B<num>_<yyDDDhhmmss>F1<L>`, F1 = filter 1 (clear,
`FILTER_NUMBER = "1"`); the last letter is the product version (`PRODUCT_VERSION_ID`,
FC SIS 5.5.3), not a filter. Survey v2 uses every letter whose image PASSes the orientation
check: 1,094 images = 791 F1B, 163 F1C, 72 F1D, 68 F1F (the `*_v2*` golden cubes, the
nocut fits and the ratio maps all use this set). No image number or timestamp occurs under
two letters (checked over the 1,094 PASS and all 1,124 raw Survey images).
The older "F1B only" rule in the Survey/LAMO all-letter grind notes below predates the
mirror bug (Jul 2026); it protected the committed F1B input set. Left as is.

**Ratio maps (v2, SUPERSEDED by v3: v2 geometry and v2 fits)** (`scripts/extract/build_ratio_map.py`, PR #29, run at `1a18c29`, job
27097191). Per-pixel I/F / Hapke(i, e, alpha) with the fixed Case 1 floor nocut parameters
of `scripts/extract/config/ratio_map_case1_floor_nocut.json` (one set per region
i,e < 50/60/70/80), golden-cube pixel selection (`pixel_filter_sql`, I/F > 0, no dark cut),
aggregated per (1-deg lat cell, 1-deg lon cell, image). Output
`/scratch/kaushim07/vesta_data/ratio_maps/ratio_map_survey_gaskell_dsk256_110825_v2_<region>_cell1deg.parquet`,
columns lat, lon, image_id, n_pixels, sum_iof, sum_model, mean_ratio, std_ratio,
mean_incidence, mean_emission, mean_phase (+ `_bins5deg` validation files, `_images.csv`,
`_run.json`). Validation (`scripts/diagnostics/validate_ratio_map.py`): re-binned to 5-deg
(alpha, i, e) the pixels reproduce the `_v2_nocut` golden cubes exactly in all four regions
(same bins, same n_pixels, mean I/F to 2e-16). Sum(I/F)/Sum(model) = 1.006 / 1.009 / 1.012 /
1.021 for i,e < 50 / 60 / 70 / 80.

**Pole / registration check** (`scripts/diagnostics/check_registration.py`, run at `ea1bf0c`,
job 27098060; tests `tests/test_check_registration.py`). Verdict by the rules fixed in advance:
**STOP: Survey v2 interior topography is misregistered by ~12 km.**
- Method: 28 PASS images (fixed seed, spread over letter, limb, sub-s/c lon, date, phase). Per
  image: model image from the parquet's i, e, alpha and the i,e<80 nocut Case 1 parameters vs
  the raw image (same pixels, corr >= 0.999); band-pass, masked NCC over +-80 px, sub-pixel
  peak; accepted if peak >= 0.20 and distinct >= 1.25. Limb: edge offsets along lit-limb
  normals (translation + radial term). One rotation omega, constant in J2000, fitted to all
  images (+ a common camera-frame offset); significant = F-test p < 0.01 and >= 1 px rms.
- Numbers: 12/28 interior matches accepted; median |shift| **47.3 px = 12.2 km** (27-54 px),
  mostly towards -row; strongest FC21B0006525/6517/5087 (peak 0.60-0.73), visible by eye in
  the plots. Rotation |omega| = 3.68 deg, p = 5e-11, explains 93 % of the shift variance,
  offset (1.2, 2.7) px. Its pole tilt: east 2.31 +- 0.27, north 1.36 +- 0.28 deg (2.68 deg); the
  Dawn revised pole (`dawn_vesta_SPG20160901.tpc`) predicts 2.39, 0.87 deg (2.55 deg): 2.0 sigma
  from the prediction, 8.7 sigma from zero. Spin about the pole +2.52 +- 0.20 deg (the SPG
  PCK's prime meridian would give -3.75 deg: the DSK's longitude zero matches neither PCK).
- Limitations: only 1 image has an accepted limb, so the interior-minus-limb (pointing-free)
  fit was impossible (needs >= 8); pointing vs frame rests on the inertial-rotation fit with
  the offset term and on the limb lying on the model limb in the plots. Interior-only data
  separate a boresight bias from a rotation only through the spread of view orientations
  (offset sigma ~1 px). km are sky-plane (range x IFOV). Limb locator bias <= 0.15 px for a
  realistic profile mismatch, ~0.6 px for a 50 % mismatch on a half arc.
- **Re-trace test** (`scripts/diagnostics/pole_retrace.py`, jobs 27098294-7, 2026-12-23). 10 images
  (the 5 strongest fit images + 5 never in the fit: F1F 4033/4073, F1D 4516/4674, F1B 5047)
  re-traced with a text PCK loaded after the metakernel (it replaces pck00010's BODY2000004
  values; IAU_VESTA, VESTA_FIXED and the DSK follow, checked with pxform to 1e-12). Same engine
  code, metakernel and DSK method as v2. Geometry in
  `/scratch/kaushim07/vesta_data/geometry/pole_retrace_20261223/{a1,a2,c}/` (+ `pck/`).
  Variants: a1 pole 309.031/42.235, W0 292, rate 1617.332776; a2 same with rate 1617.3329428;
  c pck00010 rotated by the fitted omega (pole 308.8995/42.7714, W0 292.4467). Predicted vs fit
  (tilt E, N, spin): a1 +2.41, +0.84, +2.15; a2 +2.41, +0.82, +2.86 (both within 2 sigma);
  full SPG PCK spin -3.75 (31 sigma off).

  | | median shift, 10 img | median peak (v2: 0.31) | held-out peak (v2: 0.195) | accepted | remaining omega |
  |---|---|---|---|---|---|
  | v2 | 47.4 px | 0.31 | 0.195 | 5/10 | — |
  | a1 | 8.2 px | 0.79 | 0.83 | 10/10 | 0.44 deg, p 3e-5; tilt -0.31, +0.28; spin -0.15 +- 0.08 |
  | a2 | 14.7 px | 0.73 | 0.79 | 10/10 | 0.94 deg, p 6e-9; spin -0.84 |
  | c | 7.8 px | 0.76 | 0.79 | 10/10 | 0.63 deg, p 8e-7; spin -0.50 |
  | d (Dec 24) | 7.9 px | 0.79 | 0.83 | 10/10 | 0.47 deg, p 7e-6; tilt -0.33, +0.30; spin -0.16 +- 0.08 |
  | **e (Dec 24)** | **0.12 px** | 0.83 | 0.81 | 10/10 | **0.007 deg, p 0.90**; tilt +0.007, +0.002; spin -0.002 +- 0.005; offset (-0.01, 0.01) +- 0.09 px |
  | v2, 10 new img | 45.7 px (accepted only) | 0.20 | — | 5/10 | no verdict (< 10 accepted) |
  | **e, 10 new img** | **0.16 px** (max 0.26) | 0.89 | — | 10/10 | 0.024 deg, p 0.006 but 0.20 px rms (< 1 px: not significant by the rule); offset (-0.01, 0.20) px |
  | **e, all 20** | **0.12 px** (max 0.34) | 0.85 | — | 20/20 | 0.016 deg, p 0.02, 0.15 px rms; spin -0.004 +- 0.003 |

  New images (job 27110539, `.tmp/pole_check/images_new10.txt`): 10 Survey images with a limb,
  none among the 28 of the check (FC21B0004995/6297/6544 F1B, 4350/4767 F1C, 4523/4657/4670
  F1D, 3937/3947 F1F); outputs `outputs/pole_retrace/{v2_new10,e_new10,e_new10_all}/`, geometry
  `geometry/pole_retrace_grv_20261223/e_new10/`. In e, 7 of the 20 have an accepted limb fit,
  all within 0.9 px except FC21B0006544 (1.8 px). The rotation that remains is detectable but
  ~0.02 deg (0.15-0.20 px), far below the rule's 1 px floor.

  (d, e: kernel-set variants, see "Kernel test d/e" below.) a1, a2, c and d also leave a common
  camera-frame offset of about (-0.5, -3.3) px. **Only e passes** (median <= 3 px and no
  significant rotation); the others raise the peaks a lot and recover all 5 held-out images
  but stay at 8-15 px. Among the PCK variants a1 is best: in its 3 images with an accepted limb,
  limb and interior agree to 1-4 px, so its remaining shift looks like pointing, which a PCK
  cannot fix; in a2 and c they still differ by 6-10 px. Per-pixel change vs v2 (pooled, 10 images): |di|
  median 6.3-6.6 deg, p90 17-18 deg; |de| the same; phase unchanged. So the ~12 km shift
  changes per-pixel i, e a lot (1.7 km facets). The effect on binned fits is not measured.
- **Kernel test d/e** (Dec 24; `scripts/diagnostics/kernel_probe.py`, job 27098808, rerun
  27105915; re-traces 27098809/10; tests `tests/test_kernel_probe.py`).
  - What `dawn_dynamic.tm` loads (every Survey v2 trace): naif0012.tls, de421.bsp,
    sb_vesta_nav_120628.bsp, DAWN_203_SCLKSCET.00091.tsc, pck00010.tpc, dawn_ceres_v00.tf,
    **dawn_v11.tf**, dawn_vesta_v00.tf (VESTA_FIXED only), dawn_fc_v02.ti + 3 other IKs, the
    spk/dawn_rec_*.bsp, ~280 ck/dawn_sc_*.bc and one DSK (110825). **Not** the FC2 CK
    `dawn_fc2_110723_120725_grv221108_v1.bc`, although it sits in `spice_kernels/`.
  - DAWN_FC2 (-203120) is **class 4** (fixed TK offset from DAWN_SPACECRAFT) in dawn_v11.tf
    and **class 3** (CK) in dawn_v16.tf. So under dawn_dynamic.tm the FC2 CK cannot be used:
    adding it changes pxform DAWN_FC2 -> J2000 by exactly 0.0, both at our ETs and at the
    CK's own epochs. With v16 and no FC2 CK, pxform fails (NOFRAMECONNECT).
  - The FC2 CK (type 2, relative to J2000, 2011-07-23 to 2012-07-24) holds one near-instant
    per image, **+0.193 to +0.204 s after our mid-exposure ET** (about the SCLK stop count). It
    covers none of the 1,094 catalog ETs exactly, so d/e evaluate each image at that CK epoch
    (`--snap-et-to-fc2-ck`; `kernel_probe.snap_engine_et_to_fc2_ck` shadows the engine
    instance's `_extract_observation_et`, raises unless CK epoch - ET is in
    `SNAP_ALLOWED_S` = [0, 0.3] s). The shift alone moves pointing and orbit by ~0.05 px.
  - At the CK epochs the grv FC2 pointing differs from ours (s/c CK x v11 TK) by median
    **1.3 px** (0.4-2.5 px over the 20 images, mostly about (-1.1, -0.5) camera px; twist
    <= 0.13 px at the edge);
    its FC2-to-s/c alignment differs from v11's by median 0.9 px (max 2.8) over its whole
    coverage. The grv Dawn orbit (Vesta-centred) differs from ours by median 0.50 km = 1.7 px;
    sb_vesta_grv_221108.bsp changes nothing (0 px).
  - Variants (own metakernel each, `geometry/pole_retrace_grv_20261223/mk/retrace_{d,e}.tm`,
    built by `pole_retrace.py metakernel` from dawn_dynamic.tm: dawn_v11.tf replaced by
    dawn_v16.tf in place, exactly one DSK). Kernels from naif.jpl.nasa.gov
    `pub/naif/DAWN/kernels/` in `/scratch/kaushim07/vesta_data/spice_kernels_grv221108/`
    (fk/dawn_v16.tf, pck/dawn_vesta_grv221108_v1.tpc, spk/dawn_grv_110723_120725_221108_v1.bsp,
    dsk/dawn_vesta_grv_icq0256_v1.bds, + spk/sb_vesta_grv_221108.bsp; the FC2 CK there is
    byte-identical to the local one). Sources checked per image (`provenance` in each
    `retrace_manifest.json`):
    d = old DSK 110825 + a1 pole + dawn_v16.tf + FC2 CK: orbit dawn_rec_110802-110831_110922_v1.bsp,
    Vesta sb_vesta_nav_120628.bsp, pole vesta_pole_test_a1.tpc, FC2 pointing the grv CK.
    e = the whole grv221108 set: orbit dawn_grv_110723_120725_221108_v1.bsp, Vesta
    sb_vesta_grv_221108.bsp, pole/PM dawn_vesta_grv221108_v1.tpc (pole rates + nutation; the
    pool check compares every orientation coefficient both ways), DSK icq0256 (labelled
    IAU_VESTA, 786,432 plates, built with that PCK), FC2 pointing the grv CK.
  - Result (table above): **d = a1 within 0.3 px** (7.9 px, rotation 0.47 deg, p 7e-6): the grv
    FC2 pointing (1.3 px different) does not carry the 8 px. **e = 0.12 px, all 10 accepted,
    no rotation (0.007 deg, p 0.90), offset 0**; its 2 accepted limb fits are off by 0.5 and 0.4 px. |di|, |de| vs v2
    median 6.9 / 7.1 deg, p90 19 deg. The 8 px therefore sit in the old DSK/PCK/orbit
    combination; which kernel of the set matters is untested (a variant with only the grv
    PCK + DSK would tell). On 10 new images e also passes (0.16 px; all 20 together 0.12 px,
    20/20 accepted; |di|, |de| vs v2 median 6.9 / 6.8 deg).
  - **Caveat: not an independent check.** (Dec 30: the DSK's own comments say Survey images were not used for the final topography, HAMO/LAMO were; orbit and pointing are shared. See "Shape-resolution test".)
    As written on Dec 24: icq0256 is an SPC shape solved from these FC images
    with the same grv orbit and pointing, so e's 0.12 px shows that the set is self-consistent;
    no Survey image is truly held out from the shape.
  - Run: `sbatch scripts/submit/submit_kernel_probe.sh <images>` (writes the d/e metakernels,
    `outputs/pole_retrace/kernel_probe_<job>.json`); `SNAP=1 sbatch -J retrace_<n>
    scripts/submit/submit_pole_retrace_mk.sh <n> <metakernel> <orientation pck> <images>
    [<earlier traced dir>]` (trace, i/e compare, geometry copied to scratch first, then the check;
    with an earlier dir also the combined check into `outputs/pole_retrace/<n>_all/`, refused
    if the image sets overlap or the earlier manifest differs). Provenance runs before the
    trace under a 900 s watchdog: on Dec 24 a run hung > 2 h after tracing (Lustre) and lost
    its geometry.
- The 110825 DSK is built in a frame with about the Dawn revised pole and a prime meridian
  ~2.2 deg from pck00010's (a1). The remaining 8 px of a1 are not FC2 pointing (variant d) and
  vanish with the full grv221108 set (e). Dec 25: ET snapping and the kernel set are in the
  engine (`7238ebf`) and its own registration pilot passes (see "Registration gate"); images
  without an FC2 CK epoch (bug log #13) cannot be traced. No rebuild has been run yet.
- HAMO/LAMO: every grind loads `dawn_dynamic.tm`, whose only Vesta PCK is pck00010 (also in the
  2026-06-16 backup; the June HAMO/LAMO logs show this metakernel). They use the same DSK and
  PCK, so the same frame error is expected there. Untested. `dawn_2007_v01.tm` names a mission
  PCK `dawn_vesta_v05.tpc` that is not on disk.
- Running it: stage the inputs to node-local disk first (Lustre stalls; see
  `.tmp/pole_check/run_staged.sh`, not tracked), then `python
  scripts/diagnostics/check_registration.py --reuse-catalog --geometry-dir <staged>
  --raw-dir <staged>` via sbatch. Outputs in `outputs/pole_check/` (not committed).
  Re-trace: `pole_retrace.py verify --pck-dir <dir>` (writes the test PCKs), then
  `sbatch -J retrace_<v> scripts/submit/submit_pole_retrace.sh <a1|a2|c|v2>` (stages, traces,
  compares, runs the check with `--extra-kernel`; outputs `outputs/pole_retrace/<v>/`).

## Registration gate ("crater check", Dec 2026): no DSK grind without a passing pilot

Bug #1 (bug log) was invisible to every test and to `orientation_check`: only comparing the
raw image's craters with a model image rendered from the geometry shows it. That comparison
is now a gate.

- **Measurement:** `scripts/diagnostics/crater_check.py` = the interior part of
  `check_registration.py` without SPICE (raw .IMG scaled to the parquet's I/F, pairing corr
  >= 0.999; Hapke model image from the parquet's i, e, alpha with the i,e<80 nocut Case 1
  parameters; band-pass; masked NCC +-80 px; `accept_interior`). Works for any phase and
  column direction. Reproduces check_registration's shifts to 0.01 px (v2 and a1).
- **Rule** (`src/photometry_etl/etl/registration_gate.py`, fixed 2026-12-23, never loosen):
  >= 5 images, >= 80 % accepted, median accepted |shift| <= 3 px.
- **Fixed Survey gate images** (`GATE_IMAGES["survey"]`): FC21B0004033 (F1F), 4516 (F1D), 5087
  (F1B), 6525 (F1B), 6713 (F1C); DOY 224-241. HAMO/LAMO: none fixed yet (`--images`).
  Results: v2 FAIL (3/5 accepted, median 49.5 px); a1 FAIL (5/5, median 8.4 px); **e PASS (5/5,
  median 0.12 px, all <= 0.34 px; job 27105883, `outputs/crater_check/survey_e_gate.json`)** --
  a measurement only: e's parquets predate the fingerprint and e needs ET snapping, so it
  cannot license a grind until both are in the engine.
  **Engine gate (Dec 25, `7238ebf`/`5d2859c`, job 27117453):** the engine itself
  (`scripts/submit/submit_engine_gate.sh`: `run_geometry.py`, DSK256, the fixed metakernel,
  phase-table direction, pilot batches of 10) on the 20 Survey images of the re-trace test:
  check_registration median 0.12 px, 20/20 accepted, rotation 0.016 deg (p 0.022, 0.15 px rms:
  not significant); crater gate 5/5, median 0.12 px, `licenses_grind: true`
  (`outputs/engine_gate/survey20_7238ebf/survey_gate.json`, copy in
  `/scratch/kaushim07/vesta_data/geometry/engine_gate_grv221108/survey20_7238ebf_outputs/`);
  i, e, phase identical to variant e (0.0). The geometry copy to scratch hung on Lustre
  (only `survey20_7238ebf.partial/`, 5 files, exists): the submit scripts now copy file by
  file with timeouts and retries. This gate licenses only commit `5d2859c` (fingerprint
  `f5cca1739d3d...`); the review fixes after it change the commit, so a grind needs a new
  engine pilot (`submit_engine_gate.sh`) at its own commit. The fixes add guards only; the
  traced geometry is unchanged.
  **Old (v2) vs new on 50 Survey images** (job 27120305, licensed by that gate; list
  `outputs/compare_v2_grv/images50_seed20261225.csv`, `select_compare_images.py` seed
  20261225, 29 F1B / 9 F1C / 6 F1D / 6 F1F, none of the 20 gate images; 50/50 orientation PASS
  in both): cubes with `build_golden_from_geometry.py --min-iof-cos 0` in
  `/scratch/kaushim07/vesta_data/golden/compare_v2_grv/c50_5d2859c/survey_{old,new}_i<X>_e<X>_nocut.parquet`;
  new geometry `/scratch/kaushim07/vesta_data/geometry/compare_v2_grv/c50_5d2859c/`; summary
  `outputs/compare_v2_grv/c50_5d2859c/compare.json`. No fit.

  | region | bins old / new | pixels old / new | \|di\| median / p90 | \|de\| median / p90 |
  |---|---|---|---|---|
  | i,e<50 | 987 / 991 | 18,198,964 / 17,923,239 | 7.94 / 21.1 deg | 7.47 / 19.7 deg |
  | i,e<60 | 1,568 / 1,584 | 26,589,624 / 26,265,515 | 7.77 / 20.9 | 7.30 / 19.4 |
  | i,e<70 | 2,241 / 2,277 | 33,954,080 / 33,704,818 | 7.56 / 20.5 | 7.11 / 19.0 |
  | i,e<80 | 2,936 / 3,008 | 39,133,296 / 39,169,239 | 7.43 / 20.2 | 7.01 / 18.8 |

  (|di|, |de| over pixels selected in the old or the new geometry, same image/row/column.)
  Trace cost: 435-449 s of one worker per image (20 images in 2,175 s with 4 workers; 50 in
  2,807 s with 8).
- **Permanent test:** `pytest --run-slow tests/test_registration_gate.py -k real_images`
  (product root `REGISTRATION_GATE_GEOMETRY_DIR`, default the Survey v2 product; raw
  `REGISTRATION_GATE_RAW_DIR`). It FAILS on every product that exists today; that is correct.
- **Grind gate:** `run_geometry.py` (and `run_geometry_hamo.py`, env `REGISTRATION_GATE`)
  refuses a DSK grind of more than 10 images (exit 2) unless `--registration-gate <gate.json>`
  is a PASS gate whose provenance matches the grind: same phase, surface method, engine code
  commit and **kernel fingerprint** (sha256 of every loaded kernel's path + size, in load
  order; `geometry_engine.kernel_fingerprint()`, written into each parquet's
  `vesta_geometry_orientation` metadata from Dec 2026 on), traced with the phase table's
  column direction (not an override). Since the Dec 27 review also: `licenses_grind: true`,
  the gate's images are exactly the phase's `GATE_IMAGES` (when the phase has them) and all
  had orientation PASS. `code_commit` covers `src/`, `scripts/geometry/` and `kernels/`; a
  dirty tree gives `<commit>+dirty-<hash of the changes>`, so a dirty pilot licenses only the
  identical dirty tree (`GEOMETRY_CODE_COMMIT` still overrides it, unchecked).
  **Ungated pilot** (narrowed Dec 28, branch `analysis/survey-grind-v3`; before, the count was per
  call). `check_grind` counts the images in scope = this call's worklist + every
  `*_geometry.parquet` already under its output directory (`registration_gate.images_in_scope`)
  + the images earlier or concurrent ungated calls reserved in that directory's ledger
  `.ungated_pilot_images` (taken under an exclusive `flock`; a filesystem without flock makes
  an ungated pilot refuse, so run pilots on node-local disk). Ungated is allowed only for <= 10
  images in scope, or when every image in scope is in the phase's fixed `PILOT_IMAGES` set
  (Survey: the 20 engine-gate images, which `submit_engine_gate.sh` traces in two batches of
  10; the script now stops on exit 2, so for HAMO/LAMO, which have no `PILOT_IMAGES` yet, an
  engine gate of more than 10 images stops after the first batch). Closed: a grind split into
  calls of <= 10 into one directory, in sequence or in parallel. **Still open:** (a) one new
  output directory per call (each is its own <= 10-image product); (c) entry points that build
  a `GeometryEngine` without `check_grind`: `run_geometry_lamo.py`, `run_geometry_fast.py`,
  `run_geometry_110825*.py`, `run_geometry_hamo_allF1.py`, `run_geometry_hamo_110825.py`,
  `pole_retrace.py`, `adhoc/process_user_roi_hamo.sh` (pre-existing; in DSK mode the engine's pair guard
  still limits them to the registered grv221108 kernel set, but not to a gate). Fix for both:
  move the gate into `GeometryEngine` itself. ELLIPSOID is exempt.
  Older parquets have no fingerprint, so they can be measured but cannot license a grind.
- **Workflow:** (1) pilot: `run_geometry.py --image-list <the phase's gate images>
  --output-subdir <pilot dir>`; (2) `sbatch -J crater_<name> scripts/submit/submit_crater_check.sh
  <pilot geometry dir> <raw dir> <gate.json> <phase | ids...>` (stages to node-local, exit 0 PASS /
  3 FAIL); (3) the grind with `--registration-gate <gate.json>`, same metakernel, same commit.
  Since `7238ebf` the engine itself snaps to the FC2 CK (|snap| <= 0.02 s), so a pilot traced
  by the engine can license a grind; `scripts/submit/submit_engine_gate.sh` runs steps 1-2.
- **Direction tests:** `compute_geometry(path, sample_axis=...)` overrides
  `SAMPLE_AXIS_BY_PHASE` for one call (recorded as `sample_axis_source="override"`);
  `pole_retrace.py trace --phase --sample-axis`; `submit_direction_test.sh` traces + crater
  check. Image lists in `outputs/direction_test/{hamo,lamo}_images.csv`.

## Salvaged from ARCHITECTURE_DECISIONS.md / SPICE_FIX_SUMMARY.md (both deleted)

Both files were stale/Copilot-written engineering diaries with a lot of superseded or
already-corrected content (the file self-documents having once used a physically
impossible f_solar=1473.4 before landing on the 892.0 value already recorded above; its
"disk-integrated" terminology is a naming collision with this file's own definition,
already flagged in that section). Everything below is the subset that is both still
true (checked against current code, not assumed) and wasn't recorded anywhere else.

**Why "preliminary Gaskell DSK256"**: `vesta_gaskell_256_110825.bds` (the kernel recorded
under "VALIDATED PIPELINE STATE" above) is a Q=256 downsample of Gaskell's original Q=512
SPC reconstruction — "DSK256" names that downsampling, not a placeholder/draft status.
There was also a genuinely pre-Dawn preliminary shape model in earlier use
(`vesta_gaskell_256_PRELIM_preDawn.bds`, SHA-256 `6106b2a7...`, built from Hubble/
ground-based photometry, ~16% smaller and dated 5 months before Vesta orbit insertion) --
identified as such by hash comparison against the NAIF archive and replaced by the
current 110825 mission-science kernel. If a file by that PRELIM name still exists in
`spice_kernels/`, that's why, and it should not be loaded.

**GeometryEngine's dynamic-metakernel preference -- REMOVED in `7238ebf` (Dec 2026).** The
engine now loads exactly the metakernel it is given (a fixed, versioned kernel set; bug log
#1); `dawn_dynamic.tm` is no longer picked up. History: the engine (`geometry_engine.py::__init__`)
preferred `<spice_dir>/dawn_dynamic.tm` when it exists, logging "Preferring dynamic SPICE
metakernel"; otherwise falls back to whichever `metakernel_path` was explicitly passed
in. `dawn_dynamic.tm` is regenerated to list every kernel currently present in
`spice_kernels/`, so new kernel downloads take effect without a code change --
`scripts/utils/update_spice_kernels.py` is the tool for that regeneration.

**SPK filename compatibility symlink** (still present, `spice_kernels/`):
`dawn_sc_110802-110831_110922_v1.bsp -> dawn_rec_110802-110831_110922_v1.bsp`. Some
validation logic expects the `dawn_sc_*` naming convention for this trajectory segment;
NAIF only hosts it as `dawn_rec_*`. This symlink bridges that gap without duplicating
the ~GB-scale kernel data -- don't "clean it up" as a dangling/duplicate-looking link.

**RC uses a wider emission cutoff than other phases**: `emission_cut=75°` for RC in
`scripts/utils/aggregate_mission_data.py` (vs. the
i<50°/e<50° domain used for the Survey Case 1 fit). Rationale: RC's empirical emission
histogram showed strong pixel occupancy through the mid-to-high emission regime with a
steep falloff only past 75°, so 75° retains far more scientifically usable pixels
(~25M in the 45-75° range) than a stricter cut, while still excluding the grazing-angle
tail where Hapke's flat-surface assumption breaks down.

**Disk-function model-choice findings** (from the Lambertian/Lommel-Seeliger baseline
work): fitting Lambertian independently per mission phase showed severe albedo drift
(~0.50 in RC vs. ~0.30 in LAMO) and a 70% RC-vs-Survey discrepancy in the <15° opposition
regime; applying a Lommel-Seeliger disk correction brought that discrepancy down to 2%.
Conclusion carried forward: Lambertian geometric handling introduces fatal biases for a
dark, airless body like Vesta, and Lommel-Seeliger (or better) is the physically
appropriate minimum disk function -- Lambertian is retained only as a diagnostic/contrast
baseline, not a candidate for a final result. Because RC alone captures the true
opposition surge down to ~5° phase, it's designated the primary constraint for Hapke's
opposition-effect parameters (B0, h); Survey (8-14°) is the next-best opposition coverage
when RC's accompanying extreme-incidence geometry excludes a bin.

**`LunarLambertModel`** (Schröder et al. 2013, Eq. 6; verified current in
`baselines.py`): blends Lommel-Seeliger and Lambertian terms via a blending parameter
`c_L`. Defaults to the published phase-dependent relation
`c_L(phi) = 0.830 - 0.00722 * phi_deg` (metadata flag `phase_dependent_c_L=True`); set it
False to expose `c_L` as a free scalar parameter instead. The flag exists specifically so
the fitter never explores a "dead" parameter axis that has no effect on the model when
the phase-dependent relation is in use (which produced ill-conditioned fits before this
was fixed).

**`LeastSquaresFitter`** (verified current in `fitting/least_sq.py`): `scipy.optimize.
least_squares` with `method="trf"` (Trust Region Reflective) for its native box-constraint
support against physical parameter bounds. Accepts optional per-bin weights; when given a
dict with `n_pixels`/`iof_iqr` keys, computes `weights = sqrt(n_pixels) / iof_iqr` and
records `weighted`/`weight_source` in `FitResult.metadata` so downstream code can tell
whether/how weighting was applied. (ARCHITECTURE_DECISIONS.md also claimed a `soft_l1`
robust loss for outlier resistance -- checked against current code and that's `linear`
now, not `soft_l1`; not salvaged since it's no longer true.)

**Convention**: all fit statistics (`parameter_errors`, `parameter_covariance`,
`reduced_chi_square`, `boundary_hits`) belong in `FitResult.metadata`, computed once by
`LeastSquaresFitter`. Notebooks should read these off `FitResult`, not recompute their
own uncertainties -- keeps `FitResult` a complete, trustworthy summary regardless of
which notebook produced it.

## Parked / revisit later

Items noted but not acted on. Do not act on either without being asked.

1. **Graphify** (https://github.com/Graphify-Labs/graphify) — turns a codebase into a
   queryable knowledge graph (tree-sitter AST, local-first, integrates with Claude Code).
   Not worth integrating while src/photometry is small and well-known to us. Revisit when
   the pipeline grows into a community-facing product with outside contributors, or when
   repo-recon queries ("what calls what", "is X dead code") become frequent enough to
   justify it.

2. **Lommel-Seeliger `w` railing at 1.0** — LS fits rail at the `w` upper bound for all
   phase bins below ~45°, with `parameter_errors` correctly reporting NaN + "railed at a
   bound" (see `fitting/least_sq.py`'s degenerate-case handling). Root cause not yet
   investigated. Three candidate explanations to check when we get to it:
   (a) the `/4` convention in `LommelSeeligerModel` vs. the unbounded empirical `A` fit
       before,
   (b) I/F normalization in the golden layer,
   (c) LS genuinely cannot represent Vesta's low-phase brightness.
   Previously noted in `dddafa6`.

3. **Decomposition-script proliferation has no provenance trail** — found while chasing
   the CV_other=7.669% figure above: `diag_decomp_testB.py` (deleted Dec 2026), `diag_aliasing.py`,
   `diag_sampling_noise.py`, and `diag_rc_consistency.py` all compute some variant of the
   CV_trend/CV_other decomposition, none stamp their output with enough information
   (script name, git commit, dataset path, parameter set) to trace a number quoted
   elsewhere (like CLAUDE.md's own 7.669%) back to the run that produced it. Either
   consolidate these into one script with the domain/dataset as a parameter, or have each
   one write its provenance alongside its numbers (e.g. a small JSON sidecar per run).
   Same failure class as the stale `develop` branch and the dead Prefect entrypoint this
   month: something that looks authoritative but nobody can verify or reproduce.

4. **Refit Case 1 against Q=512 Gaskell** — see "Systematic Uncertainty Budget" above.
   Gaskell's Q=512 SPC reconstruction exists; the committed kernel
   (`vesta_gaskell_256_110825.bds`) is the Q=256 downsample of it. Refitting against
   Q=512 would give a direct empirical measure of θ̄'s shape-model/mesh-resolution
   sensitivity — the obvious first item once a systematic budget is actually built.

5. **Hapke model term options: phase function (HG1/HG2) and opposition (SHOE/SHOE+CBOE)**
   — both belong as swappable terms inside `HapkeModel`, same pattern as the existing
   H-function variant switch (`isotropic_h`: Hapke-2002 vs Li-2013 IMSA).
   - **Double Henyey-Greenstein (HG2)**: Shepard & Helfenstein (2007) form, params
     `b, c`, swappable with the current single-term HG (`g`). Needed for direct
     comparability with Schröder et al. (Ceres) and Nguyen et al. 2026, who both use
     HG2. Keep HG1 (`g`) as default for Li et al. 2013 comparability. **Sign
     convention, pin explicitly when implemented**: Schröder uses `c < 0` =
     backscattering. `g` and `{b, c}` are not interconvertible — don't try to derive
     one from the other.
   - **Coherent backscatter opposition effect (CBOE)**: switchable alongside the
     existing SHOE (`B0`, `h`). Schröder omits it because his phase angles are far
     from zero; ours start at ~10° (Survey) and ~23° (approach), so it's likely
     weakly constrained for Vesta too — but it should exist as an option in the
     architecture rather than be absent.
