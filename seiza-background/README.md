# seiza-background

`seiza-background` fits smooth, deterministic background models to linear
astronomical images. It is format-independent: callers provide interleaved
`f32` samples and receive a compact fitted model that can correct an image in
place or render the estimated background on demand.

The crate provides robust weighted polynomial surfaces and smoothed thin-plate
radial-basis surfaces. Automatic mode scores constant through a configured
polynomial degree on held-out background samples. It only accepts a more
flexible model when the normalized validation error improves by a set margin.
Callers can add the radial-basis candidate, but must do so explicitly because
held-out samples can share the same real extended emission.

Channels of one color image fitted one at a time can each select a different
surface, and the mismatch shows as a color cast toward the edges.
`select_shared_model` averages each candidate's held-out error over those fits
and returns one model to refit every channel with.

Candidate windows are spread across the frame, moved toward nearby quiet
locations, and filtered with local-dispersion and iterative residual rejection.
Mono and RGB images share sample positions while fitting each channel
independently. An exclusion mask can protect pixel-level structures. Normalized
ellipse and polygon regions can protect solver-projected catalog bounds without
allocating a full image mask; projected OpenNGC contours can be passed as one
polygon per connected outline.

Both additive subtraction and multiplicative division preserve the robust
background reference level. Correction strength can range from zero to one.
Invalid input pixels remain invalid. A fit stores compact samples and
coefficients or a grid. Correction can run in place or by tile. A full-size
model image is allocated only when requested.

The multiscale model measures the image in cells instead of sample windows
and builds the background from the whole frame down to a chosen scale, each
scale taking the median of what the scales above left. Stars are clipped out
of each cell, and an object up to the size of a cell is passed under, so the
model follows a gradient no low polynomial does without following every
sample as a radial-basis surface would. `fit_background_against_reference`
fits that model to what an image has and a registered reference image of the
same sky has not; an object both show is in neither's difference, so the
scale can be much smaller.

## Reference-guided wavelets

For a calibrated, linear field with extensive nebulosity, supply a linear
reference of the same sky and passband, registered to the target grid.
The wavelet fit measures the relative brightness of shared structure per
channel and models signed spatial scales of the paired differences. It
returns an error if the match or coverage is inadequate. Inspect
`fit.diagnostics.matching` and the rendered model before committing a
correction.

```rust
use seiza_background::{
    BackgroundConfig, CorrectionMode, ModelConfig, fit_background_against_reference,
};

fn correct(
    target: &mut [f32], reference: &[f32], width: usize, height: usize,
) -> seiza_background::Result<()> {
    let config = BackgroundConfig {
        model: ModelConfig::Wavelet {
            scale: 0.125,
            smoothness: 0.5,
            reference_scale: None,
        },
        ..Default::default()
    };
    let fit = fit_background_against_reference(
        target, reference, width, height, 1, None, &config,
    )?;
    fit.correct_in_place(target, CorrectionMode::Subtract)
}
```

For a known conversion, `reference_scale` takes one positive multiplier
per channel and bypasses the structure check. For residual vignetting,
use `ModelConfig::Illumination` with `CorrectionMode::Divide`, then
refit the additive gradient on the result. Use master flats first.

For overlapping panels use `combine_background_references` after
registration. Supply NaN outside each footprint. Panels must share a
passband, gain and units. Only constant offsets are fitted to their
overlaps, preserving genuine sky slopes. See the
[reference guide](../docs/design/reference-gradients.md) for selecting
surveys, exclusions, checks and limits.

## Catalog protection

With the optional `catalog` feature, project local catalog shapes onto
the target's solved pixel grid. Reuse an open `seiza::objects::ObjectCatalog`
for a sequence of frames. The mask is independent of the reference.

```rust,ignore
use seiza_background::catalog::{CatalogMaskOptions, background_catalog_mask};

let options = CatalogMaskOptions { names: vec!["IC 5070".into()], padding: 12 };
let excluded = background_catalog_mask(&objects, &wcs, width, height, &options)?;
let fit = seiza_background::fit_background_against_reference(
    target, reference, width, height, 1, Some(&excluded.mask), &config,
)?;
```

`fit_background_masked` accepts the same mask. True pixels are excluded
from measurements and still receive the correction. Use
`CatalogMaskOptions::default()` for [automatic selection](../docs/design/reference-gradients.md#protecting-catalog-objects).
Inspect `excluded.info` for pixel count, projected outlines, fallback
extents and oversized objects omitted from automatic selection.

## On-demand survey images

Enable the optional `surveys` feature for acquisition from a Tokio
runtime. The numerical estimators work independently of networking.
Use a plate solution from `seiza-core` or `seiza` and the actual mono
image dimensions.

```rust,ignore
use seiza_background::survey::{Survey, SurveyOptions, survey_references};

let options = SurveyOptions {
    cache_dir: Some("refs".into()),
    ..SurveyOptions::default()
};
let fields = survey_references(Survey::Mdw, &wcs, width, height, &options).await?;
```

MDW supplies calibrated Hα panels. `Survey::Shassa` selects broad southern
Hα (48 arcsec pixels, scientific and educational use with attribution,
commercial permission required). `NsnsHalpha`, `NsnsOiii` and `NsnsSii`
request a matching NSNS DR0.2 cutout via CDS (CC BY-NC-SA 4.0).
Read each `field.path` with `seiza-image-io` and align it to the target
before fitting. Set `plan_only` to skip images, `offline` to prevent all
network access or `mdw_index` for an existing CSV. The default acquisition
limit is 16 fields. See [cache behavior and survey terms](../docs/design/reference-gradients.md#local-field-selection-and-cache).
