# seiza-stretch

`seiza-stretch` provides format-independent, parameterized display stretching
for astrophotography pipelines. It analyzes mono or interleaved RGB `f32`
samples, resolves image-dependent requests into deterministic transfer plans,
and applies those plans to either `f32` or `u8` output.

`StretchStack` is the reusable ordered-pipeline API. It guarantees at least one
stage, resolves each `StretchConfig` against the preceding stage's output,
keeps every intermediate in `f32`, and retains each resolved `StretchPlan` for
provenance. Its progress callback reports resolving, applying, and completion
for every stage, allowing UI hosts to expose the entire pipeline instead of a
single indeterminate render spinner. The C ABI's JSON array form delegates to
this same implementation.

The crate consolidates Seiza's existing behavior:

- identity and explicit linear range mapping;
- percentile range selection with an asinh transfer;
- explicit midtones transfer functions as N.I.N.A. applies them (`Mtf`), where
  the clipping points shift the samples and do not rescale them;
- the same as PixInsight's HistogramTransformation applies it (`Ht`), which
  clips and rescales the samples first, and reads the curve from a 24-bit table;
- manual Generalized Hyperbolic Stretch with symmetry and protection controls,
  and two settings for an HDR picture: `headroom_start`, the input where the
  curve leaves its SDR shape for the headroom, and `headroom_strength`, the
  share of the headroom the brightest sample reaches. `HdrTail::resolve`
  reads them in place of the knee and headroom a host passes; a `StretchPlan`
  is the same with or without them;
- the existing median/MAD Auto-MTF model;
- a median anchor stretch that places the background median exactly on a target
  with one closed-form curve, from a black point a number of robust sigmas
  below the median, with optional curves boost, soft-knee highlight
  compression and normalization;
- a masked stretch: many small midtones passes,
  each held back by the sample's own brightness, so the background reaches a
  target while bright structure and star cores stay under white. It is one
  curve of the sample's value, read from a table on large images;
- a layered stretch that applies the median anchor curve to luminance and
  treats large and fine structure apart: optional contrast recovery on bright
  structure, star-core compression, and a saturation lift. It needs the
  image's width and height, so it runs through the `*_image` methods with an
  `ImageShape`; the shape-less methods refuse it;
- the existing exact-histogram `u16` Auto-MTF fast path.

Analysis and application are intentionally separate. A caller can analyze an
image once, resolve several parameter choices against the same statistics, and
apply a selected `StretchPlan` to a downsampled interactive preview or the
full-resolution image. A plan also applies to other images: to compare stacks,
put them on one brightness scale, resolve on a reference, and apply that plan to
all. It can be written with serde and read back. Deterministic models also
resolve directly without an analysis pass. Future informed automatic modes can select one of these models
without embedding policy in the transfer implementation.

`SampleDomain` keeps numeric scale separate from those transfer curves. A
caller can leave already unit-linear samples untouched, robustly map physical
camera or calibrated values through one linked percentile range, or provide an
explicit physical range. The resolved mapping is serializable for provenance,
preserves non-finite coverage masks, and is only applied when requested.

Stretching never happens implicitly. Linear stacking, calibration, and FITS
writing remain linear unless a caller explicitly resolves and applies a model.
