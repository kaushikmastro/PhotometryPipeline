# Geometry grind with a grv221108 shape (Survey, HAMO, LAMO; icq0256, icq0512, icq1024)

## One command

    scripts/submit/grind_control.sh start --phase survey --shape 1024 --dry-run      # prints every job, submits nothing
    scripts/submit/grind_control.sh start --phase survey --shape 1024 [--nodes 2] [--mem 16G] [--cores 8]
    scripts/submit/grind_control.sh status [--run <id>]
    scripts/submit/grind_control.sh resume [--run <id>] [--retry-failed]
    scripts/submit/grind_control.sh watch  [--run <id>]      # in a job of your own, e.g. a Jupyter terminal

It submits gate (reused if a finished one has the same phase, shape, commit and checkout) -> slices -> finalize ->
crater check -> (Survey, not icq0256: images PASS in all three shapes) -> four cubes -> results table (12 Hapke fits per
cube). `--mem` and `--cores` are those of one slice job; one worker per core.

- **Settings: `configs/cluster.env`, the only file to edit** on another cluster or account (partition, allowed nodes, node
  limit, memory, cores and time per step, all paths). Exception: the kernel paths inside `kernels/*.tm`.
- **SLURM holds the order** (`afterok`); nothing has to stay alive after `start`. The slices form as many chains as nodes
  may be used (slice k waits for slice k - n), so never more jobs can start than `MAX_NODES` allows, other jobs of yours
  (Jupyter) included.
- **Where it runs.** On the login node the command submits itself as a short job (1 core, usually about 1 min, `--dry-run` too, on a node already in use
  if there is one), waits and prints its log; `status` is plain shell. Inside a job it runs directly. `start`, `resume` and
  `watch` are a Prefect flow (`orchestrated-grind` in `scripts/prefect/prefect_grind_phase_flow.py`); `--no-prefect` does the
  same without Prefect, e.g. when its server does not answer.
- **State:** `outputs/grind_runs/<run>/` (`state.json`, slice lists, crater JSON, common image list, `results_*.csv`).
- **start refuses** if: STOP file, a drained allowed node (`--drained-ok`), uncommitted `src`, `scripts` or `kernels`, another
  grind in the queue, no free node, or the product is finished (`outputs/grind_v3/finalize_*`). It reads nothing on `/scratch`:
  the first slice refuses a product folder of another run (or one without `run_id`) and a new product whose cubes exist
  (`grind_v3.sh --run <run id>`; a product belongs to one run). Survey 512 and 1024 need each other for the common image list:
  the first of the two ends at the step `common` (start and dry run say so); `resume --run <id> --retry-failed` once the other is done.
- **resume** leaves finished and running jobs alone and resubmits what ended early and everything after it: once without asking
  for exit 6, 8, 9, TIMEOUT, NODE_FAIL or CANCELLED. Any other failure (exit 1-5, 7, out of memory) needs `--retry-failed`
  after you have looked at it. Same commit and checkout only, and only if as many nodes are free
  as chains are unfinished. A repeated gate gets a new name (`_r2`).
  Finalize, cubes: see "After an early end".

- **Use a worktree nobody commits in** until the run is over: a run lasts days, slices and `resume` need the checkout at the commit of
  the start, and the two Survey runs (512, 1024) should use the same commit.
- **Good to know.** Nothing resumes by itself: `watch` reports and ends. `resume` of a run with two chains is refused while another
  job of yours (Jupyter) uses one of two nodes: end that job first. A job that starts while your jobs use too many nodes waits up to
  `GUARD_WAIT` (15 min) for one to end, then exits 8. `MEM_CUBES` (80 GB) is untested for Survey size until the first cubes are built.

Code: `scripts/prefect/grind_plan.py` (no Prefect in it); tests `tests/test_grind_plan.py` with a fake SLURM.

## The steps by hand

The scripts take the DSK as `--shape icq0256|icq0512|icq1024` (default icq0256), the phase as `--phase` (default survey)
and the worktree as `--checkout` (default: the one `submit_allowed.sh` belongs to; gate and grind must use the same one).
Shared helpers: `../shape_common.sh`.

1. gate: `../submit_allowed.sh ../submit_engine_gate.sh --shape <q> --checkout <dir> <name> survey gate_images20.txt`
2. grind: `../submit_allowed.sh grind_v3.sh --shape <q> --checkout <dir> [--part p/n] slice_<k>.txt <gate.json> <commit>`
3. `../submit_allowed.sh finalize_v3.sh --shape <q> --checkout <dir> <commit>`, then `../submit_crater_check.sh`
   on `crater_images_40_seed20261227.txt` (the 40 images of icq0256)
4. `common_list.sh <new csv>` (Survey): images with orientation PASS in all three shapes; stops unless they are the
   icq0256 PASS images. `cubes_v3.sh --shape <q> --checkout <dir> <that list>`; `results_v3.sh --shape <q> <new csv>`

Absolute paths for the slice, image list and gate files; options before the other arguments.

Submit with `../submit_allowed.sh` in place of `sbatch`. It lists my jobs, refuses if they use (or could
use) more than `MAX_NODES` nodes, and lets SLURM take whichever of the allowed nodes (`configs/cluster.env`) is
free first; the job checks both again when it starts (exit 8). Reason: on Dec 30 2026 the odd-numbered nodes
hung on Lustre OSTs 18-23, and SLURM drains the node of a job with a hung access.

An access to `/scratch` that exceeds its limit is killed. The job then waits up to `HANG_WAIT` (4 h) for the process to end
(leaving earlier makes SLURM drain the node). Ended: a stall, logged in `logs/scratch_stalls.txt` and tried again, at
most twice. A real hang (still alive after that), 3 stalled files in a row, 10 in an hour over all jobs, or a
third stall of the same access stops the grind: the job writes the STOP file `logs/STOP_shape_grind`,
cancels the PENDING jobs of these scripts (`--comment=shape_grind`), prints STOP with the file name, holds until the
hung process is gone or its time is nearly up, and exits 7. Running jobs are never cancelled: they see the STOP file
before their next file, batch or program and end by themselves (exit 9; NFS may show it up to about a minute late).
While the STOP file exists nothing can be submitted and no job starts. Only the user removes it.
The tracer (3 h per batch) and the checks (0.5-1 h) are not retried: exit 7, with STOP file.
Exit 6: not enough of the job's time is left for the next step, the wait for a hung process and the stop before SLURM ends it; submit the same slice
again. `--no-requeue`: SLURM never restarts a job by itself. `.tmp` files of killed copies are listed and
ignored, never counted as finished and never deleted by the scripts.

After an early end (exit 6, 7 or 9; for 7 and 9 first the user removes the STOP file): grind and crater check: submit the
same command again. Gate: again under a new name; a PASS JSON counts only if its job ended with exit 0. `finalize_v3.sh`
and `cubes_v3.sh` refuse to start while their own output exists, and nothing deletes it: the user first moves away
`outputs/grind_v3/finalize_<shape>[_<phase>]`, `<v3>/finalize` and `<v3>/orientation_manifest.csv`, or the cubes of that shape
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
