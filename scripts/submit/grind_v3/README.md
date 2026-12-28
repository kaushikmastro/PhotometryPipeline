# Survey v3 grind (Dec 27-28 2026), as run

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

Known weaknesses of `grind_v3.sh` (Dec 28 review; the v3 products were checked independently
and are complete): the job log keeps only the last 3 lines of each batch log (the per-image
"Saved" lines and the gate line are lost; that each batch passed the gate shows only as the
absence of exit 2); local outputs of a batch are deleted even when their copy to scratch
failed (RC=4; a rerun of the slice traces them again); copies are checked by size, not by
hash (11 files needed a copy retry; all 1,120 parquets read cleanly afterwards and the
i,e<50 cube was reproduced exactly from them). Fix these before reusing the script.
