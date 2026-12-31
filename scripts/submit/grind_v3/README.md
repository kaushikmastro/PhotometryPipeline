# Survey v3 grind: icq0256 (Dec 27-28 2026) and icq0512 / icq1024

**Now:** the scripts take the DSK as `--shape icq0256|icq0512|icq1024` (default icq0256) and the
worktree to run from as `--checkout` (gate and grind must use the same one). Shared helpers:
`../shape_common.sh`. The three weaknesses listed at the end are fixed: per-batch logs are kept in
`<v3>/logs/batch_logs/`, a local output is deleted only after its copy is verified (sha256), and an
image without output for any reason but missing FC2 pointing gives exit 5.

1. gate: `../submit_allowed.sh ../submit_engine_gate.sh --shape <q> --checkout <dir> <name> survey gate_images20.txt`
2. grind: `../submit_allowed.sh grind_v3.sh --shape <q> --checkout <dir> [--part p/n] slice_<k>.txt <gate.json> <commit>`
3. `../submit_allowed.sh finalize_v3.sh --shape <q> --checkout <dir> <commit>`, then `../submit_crater_check.sh`
   on `crater_images_40_seed20261227.txt` (the 40 images of icq0256)
4. `common_pass.py`: images with orientation PASS in all three shapes; stops unless they are the
   icq0256 PASS images. `cubes_v3.sh --shape <q> --checkout <dir> <that list>`

Absolute paths for the slice, image list and gate files; options before the other arguments.

Submit with `../submit_allowed.sh` in place of `sbatch`. It lists my jobs, refuses if they use (or could
use) more than 2 nodes, and lets SLURM take whichever of the 11 allowed even nodes (`../node_guard.sh`) is
free first; the job checks both again when it starts (exit 8). Reason: on Dec 30 2026 the odd-numbered nodes
hung on Lustre OSTs 18-23, and SLURM drains the node of a job with a hung access.

An access to `/scratch` that exceeds its limit is killed. The job then waits up to 2 h for the process to end
(leaving earlier makes SLURM drain the node). Ended: a stall, logged in `logs/scratch_stalls.txt` and tried again, at
most twice. A real hang (still alive after 2 h), 3 stalled files in a row, 10 in an hour over all jobs, or a
third stall of the same access stops the grind: the job writes the STOP file `logs/STOP_shape_grind` (main checkout),
cancels the PENDING jobs of these scripts (`--comment=shape_grind`), prints STOP with the file name, holds until the
hung process is gone or its time is nearly up, and exits 7. Running jobs are never cancelled: they see the STOP file
before their next file, batch or program and end by themselves (exit 9; NFS may show it up to about a minute late).
While the STOP file exists nothing can be submitted and no job starts. Only the user removes it.
The tracer (3 h per batch) and the checks (0.5-1 h) are not retried: exit 7, with STOP file.
Exit 6: not enough of the job's time is left for the next step, a 2 h wait and the stop before SLURM ends it; submit the same slice
again. `--no-requeue`: SLURM never restarts a job by itself. `.tmp` files of killed copies are listed and
ignored, never counted as finished and never deleted by the scripts.

After an early end (exit 6, 7 or 9; for 7 and 9 first the user removes the STOP file): grind and crater check: submit the
same command again. Gate: again under a new name; a PASS JSON counts only if its job ended with exit 0. `finalize_v3.sh`
and `cubes_v3.sh` refuse to start while their own output exists, and nothing deletes it: the user first moves away
`outputs/grind_v3/finalize_<shape>`, `<v3>/finalize` and `<v3>/orientation_manifest.csv`, or the cubes of that shape
already in `golden/`.

Test of the grind script with a stub tracer: `tests/grind_v3_smoke.sh` (`pytest --run-slow`).

## The icq0256 grind as run (Dec 27-28 2026)

The scripts below as they ran are in git (`d6aaa0b`) and in `<v3>/logs/`.

Full Survey geometry with the grv221108 kernel set (`kernels/dawn_vesta_grv221108_v1.tm`,
DSK icq0256) at main `4db1e81`, licensed by the engine gate of job 27131774
(`outputs/engine_gate/survey20_main4db1e81/survey_gate.json`; copy in the v3 folder).
Output `/scratch/kaushim07/vesta_data/geometry/grv221108_icq0256_v3/survey/`; logs, slice
lists, failure lists and the exact as-run copies of these scripts in `.../grv221108_icq0256_v3/logs/`.
Results and numbers: CLAUDE.md, "Survey v3".

| file | what | jobs |
|---|---|---|
| `grind_v3.sh` | one slice: stage, trace in batches of 16 (8 workers, `--registration-gate`), copy each file to scratch (tmp name, size check, rename, never overwrite); resumable | 27134240-27134247 |
| `slice_<k>.txt`, `all_survey_ids.txt` | the 1,124 raw Survey image ids, round-robin into 8 slices | |
| `finalize_v3.py`, `finalize_v3.sh` | orientation manifest, images without geometry + reason, provenance consistency over every parquet and sidecar, the fixed-seed pick of 40 crater images | 27134248 |
| `used_before.txt` | the 86 Survey images used in earlier registration/crater/compare checks (excluded from the 40) | |
| `gate_images20.txt` | the 20 engine-gate images (= `registration_gate.PILOT_IMAGES["survey"]`) | 27131774 |
| `cubes_v3.sh` | the four `*_grv221108_v3_nocut` golden cubes (PASS images, `--min-iof-cos 0`) | 27138622 |

Changes from the as-run copies: they ran from `.tmp/v3/` (not tracked), so here
`finalize_v3.py` finds `src/` via `parents[3]` instead of `parents[2]`, and `finalize_v3.sh`
reads its inputs from this folder instead of `.tmp/v3/`; the usage line of `grind_v3.sh`
names its new path. Nothing else differs.
Crater check: `scripts/submit/submit_crater_check.sh <v3 survey dir> <raw survey dir>
outputs/grind_v3/crater40_seed20261227.json <the 40 ids>` (job 27138610).

Known weaknesses of the Dec 27 `grind_v3.sh`, fixed since (Dec 28 review; the v3 products were checked independently
and are complete): the job log keeps only the last 3 lines of each batch log (the per-image
"Saved" lines and the gate line are lost; that each batch passed the gate shows only as the
absence of exit 2); local outputs of a batch are deleted even when their copy to scratch
failed (RC=4; a rerun of the slice traces them again); copies are checked by size, not by
hash (11 files needed a copy retry; all 1,120 parquets read cleanly afterwards and the
i,e<50 cube was reproduced exactly from them).
