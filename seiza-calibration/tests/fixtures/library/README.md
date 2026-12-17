# PSF Guard reference snapshots

Reference source: theatrus/psf-guard at
`79f5e31d53b8371e8fcd0b22a9b69692412cd8b4` (Apache-2.0).

`capture.rs` calls the actual PSF Guard library against temporary in-memory
SQLite catalogs. It never opens a user catalog. Compile it as a temporary
example of that pinned PSF Guard checkout, retaining the relative
`../flat-groups/request.json` fixture include, or link it against that checkout's
built `psf_guard`, `serde_json` and `rusqlite` rlibs. Its stdout is
`psf-guard.json`. Do not regenerate it using the extracted Seiza implementation.

The first twelve cases reproduce PSF Guard's cohort, validity, mode, age and
external-master regressions. The last four install the previously captured
flat-group response/comparison records into a synthetic catalog and call the
actual selector before/during/after a change, plus a mismatched-gain light.
They capture candidate UUIDs, coherent counts, full gates and flat basis/family.

`grading.json` adapts the native measurements and expected grades/eligibility
captured for seiza-mac#92, at the same PSF Guard revision. Only schema casing,
synthetic identifiers and timestamps are adapted; measurement numbers, grades
and selected source names are unchanged. When Seiza raised
`FRAME_QUALITY_ALGORITHM_VERSION` to 2 and began comparing a dark's level with
its peers' median, the stored versions were raised to 2 so the measurements
are still graded, and the stray-light reason was updated to the new wording. The capture source is in
`theatrus/seiza-mac` branch `codex/stack-calibration-plan`,
`Tests/Fixtures/CalibrationParity/capture.rs`.

`recipes.json` contains synthetic regression requests for Seiza's recipe
resolution layer: shared raw candidates with distinct adopted external masters
in A→B→A order, raw fallback past an unused external master, and external
adoption past an unused raw candidate. Expected recipes are specified directly
from the chosen sources, independently of planner output. These cases supplement
the pinned PSF Guard captures above; they are not regenerated reference captures.
