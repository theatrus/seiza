# Registered mosaic backgrounds

`BatchStackOptions::mosaic_panels` assigns a panel ID to every registered
input. Repeated IDs group observations of the same panel. Both registered
integration functions use it; C accepts `mosaicPanels`, Python accepts
`mosaic_panels`. Leaving it out preserves existing output.

Inputs must already be calibrated, registered on the same pixel grid, and
matched in photometric gain. Missing samples are NaN, including holes within
a panel. Zero and negative finite samples are data. At most 256 distinct
panels are accepted.

## Expanded canvases

`LiveStacker::reintegrate` and the other replays of a stack on an expanded
canvas match panel backgrounds when `StackOptions::match_mosaic_backgrounds`
is enabled (C: `matchMosaicBackgrounds`, Python: `match_mosaic_backgrounds`,
CLI: `--match-mosaic-backgrounds`). It defaults to false independently of
normalization. The `mosaic_panels` option itself is still refused on replay,
since the stack knows its own panels. Each
admitted frame belongs to the panel planning made that its footprint shares
the most pixels with. The matcher reads each frame as the replay normalizes
it, after its recorded gain and level and any background refit, so it sees
the samples the rejection passes see. Banded replays read every kept frame
once more, a row of background cells at a time; whole-frame replays prepare
every frame once more before their three passes.

Nothing is matched where a stack keeps its inputs' intensities
(`NormalizationMode::None`), where its frames all lie on one panel, or where
planning made more than 256 panels. A reintegration of some frames alone fits
the planes from those frames, so two subsets' stacks can differ by a smooth
plane as well as by their frames. The live pass is unchanged: it cannot
revisit a panel once later panels have joined.

On two synthetic panels of six frames, whose nights' skies sloped opposite
ways by a third of the sky level, the reintegrated stack stepped by 4.1 ADU
where the second panel's coverage begins. With panel matching it steps by 0.1
there and 0.5 where the first panel ends, measured against the same panels
under level skies, whose noise is 0.7 ADU a pixel. Where skies agree already
the matcher fits their noise: on two panels of two frames each, noise 3 to 6
ADU a sample, it moved the stack by at most 0.6 ADU.

Matching is opt-in because uncorrected vignetting and unequal photometric
gains can be mistaken for additive backgrounds. Earlier experiments with an
automatic shared-bowl model improved some mosaics but worsened others,
including colour gradients. Those measurements do not validate this model.
Calibrate and match photometric gains before enabling it; compare the result
with matching disabled.

## Matching and blending

Each input contributes a bounded lattice of weighted samples to its panel.
Samples retain their pixel positions and independent channel support until
panels are compared. Partial edge cells contribute wherever the panels have
matching finite samples. Adjacent pixel pairs sample both parities of
alternating channel masks. In cells at least 32 pixels wide, each probe
averages nine pixels of the same parity in a 5 × 5 aperture. If a contributing
exposure lacks any of those pixels, every panel uses the centre pixel for
that probe and channel. A cell's difference between two panels is the
median of its paired differences, so shared stars and emission cancel first
and what is left of them cannot pull it. Panels whose gains differ by a few
percent leave that share of every shared star in their differences, all of
one sign; a mean clipped about the median averaged those wings in, and in a
dense field tilted the planes of skies that agreed.

Bright cells are excluded from the plane fit. When bright emission leaves
separate background groups, paired residuals match those groups by a robust
constant. They do not add gradient constraints or contradict planes already
connected through dim overlaps. All usable dim overlaps constrain the panels'
additive planes in one solve; residual clipping rejects outlying cells. A
penalty on correction energy over each footprint fixes the common-plane
ambiguity and bounds extrapolation from narrow overlaps. It weighs how far a
correction varies over its footprint thirty times more than the correction's
mean: an overlap a tenth of a panel wide measures a slope across itself over
a tenth of the panel, and a slope read there must not be carried over the
whole panel. A slope measured along an overlap as long as the panel keeps all
but a thirtieth of itself. Narrow overlaps with too few cells for a plane can
still constrain a relative constant.

Vignetting is not inferred from overlap differences. The difference between
two quadratic bowls about different centres is a plane, for any number of
panels. An unpenalized common bowl therefore absorbs real sky gradients too.
Only additive planes are fitted; disconnected overlap components do not share
parameters. Flat-fielding belongs to calibration.

At each matching sample position, corrected panel values form a common
background weighted by distance from each channel's footprint edge and the
recorded frame weights. Each cell takes the median of its panel's differences
from that common background. This limits the influence of sampled transient
hits and stars whose intensities differ between panels. A cell with 1 to 31
paired probes inherits a neighbouring correction. A covered cell without any
paired probes anchors the residual at zero.

The scatter of the paired differences gives each cell median a standard
error. A repeated weak offset can be measurable even when each cell alone
falls below three standard errors. A 3 × 3 neighbourhood with at least four
measured, noisy cells estimates their common level. Its uncertainty uses the
larger of their typical measurement error and the scatter between their
medians. Each cell retains significant detail about that level. This keeps
isolated fluctuations in a few short exposures from becoming cell-wide
blotches.

Corrections respect the input samples' per-channel support. Full-resolution
samples still undergo Seiza's usual weighted rejection; changing their
backgrounds can change rejection decisions and output holes.
This is background matching, not an absolute sky estimate: a gradient shared
by all panels cannot be measured from their overlaps. Overlaps smaller than
the sampling spacing may have no usable matching samples; disconnected
panels without sampled shared coverage cannot constrain each other's sky.

A dithered panel can retain finite pixels past the edge of its deepest
exposures. If those exposures came from a different night, their background
can step inside the overlap. For each panel and channel the matcher sums
exposure weights at the retained probes. A cell reaching 90% of the panel's
90th-percentile nonempty cell weight counts as fully exposed. Where a partner
retains full depth, a four-cell smoothstep tapers the shallower panel toward
its rim. Each cell is scaled so its strongest contributor keeps unit taper.
The same taper sets the shared background target and blends the samples
that survive rejection. Bilinear interpolation gives each sample its weight
on the native canvas. Coverage counts accepted exposures. The mean, variance and weight sum
use the same effective weights, so partial stacks can pool their moments.

Mega Merge Mosaic's Feather implementation builds distance weights from fully
covered cells to keep a panel's partial rim from imposing a sharp edge. Seiza
uses the accumulated exposure depth to find this boundary in individual lights
and blends after monolithic rejection. This works with the CPU and GPU band
paths and the whole-frame fallback. [Mega Merge Mosaic source at the revision
reviewed](https://github.com/theatrus/mega-merge-mosaic/blob/9beb27a710aef1e53b93a0a737764b0d93649d2f/crates/mmm-core/src/blend.rs#L795-L906)

## Drizzle

`integrate_and_drizzle_registered_frames_banded` takes `mosaic_panels` as
the integration does (C: `mosaicPanels`, Python: `mosaic_panels`). Each
source pixel follows the registered sample its centre falls on: the
drizzle leaves it out if the integration rejected that sample, and
otherwise adds that sample's panel correction and scales its weight by
that sample's blend factor. The drizzle therefore keeps the matched skies
and tapered seams; at a finer scale the smooth corrections are read at the
registered pixel each drop came from. The live stack's drizzle still
refuses an expanded canvas.

## Cost

Cells are at least 16 pixels wide, increased to keep the longest grid side
at most 128 cells. Each cell retains 64 probe positions per frame.
The grid spacing also increases with panel and channel count to keep the
aggregate weighted sample arrays within 128 MiB. Each retained position uses
24 bytes per panel and channel for its weight and two weighted sums. The
fit also holds the cell means, distances, residual medians and errors, and
the resulting correction maps.

The plane solve has three unknowns per panel and one dense matrix per channel.
It holds about 40 bytes per usable cell in each pairwise overlap while clipping
the fit. Level-only matching uses another matrix with one unknown per
disconnected background group. Overlap collection scales with the number of
panel pairs and retained sample positions.

The banded path gathers summaries while loading each input into scratch;
full-resolution correction runs as bands are read for integration.
The GPU keeps its per-panel taper grids
resident across bands. The whole-frame fallback makes an additional input read to fit backgrounds and
checks that every later read matches those original samples.

## Regression checks

The output-version cases include a sampled Gaussian star under a steep sky,
a partial-cell overlap, independent RGB missing samples, a sampled transient
hit, four overlapping panels with different skies and shared diffuse emission,
and an expanded canvas of two panels whose nights' skies sloped opposite ways,
reintegrated. Core tests reject false vignetting inference on four planar panels
and check that adding a disconnected pair leaves existing corrections unchanged.
They also measure recovery of the known scene
up to the unobservable common plane, preserve a bright star and missing
pixels, and compare whole-frame and banded output bit for bit. C and Python
tests exercise the same panel-ID option and reject mismatched ID counts.

[Heart and Soul before/after comparisons and measured residuals](../images/mosaic/README.md).

[Real-data validation of the opt-in matcher](mosaic-background-validation.md)
records both improvements and regressions on the author's five datasets.

## Heart mosaic on one canvas

The four-panel Heart mosaic on the Astrobin mount had 180 accepted OIII lights
and 240 each in R, G and B. Each filter was reintegrated at native resolution
using the saved job's per-exposure registration, normalization, calibration and
weights. Both runs used the same registered lights and rejection settings.
A separate run through expanding-canvas planning, admission and reintegration
accepted 36 of 36 OIII lights at 4× binning.

For each panel, locate the boundary at half its fully exposed weight on an
8 × 8 binned grid. Measure the step between two points across that boundary
and subtract the sky gradient over the same points in the other panels with
at least 80% coverage on both sides. Take the median signed step along each
256-native-pixel segment with at least 16 measurements. The table summarizes
the absolute segment steps in linear ADU before and after the change. Each
filter links to a preview with the original matcher on the left and the
revised matcher on the right. Both halves use the original stack's stretch.

| Filter | 32 px median | 32 px 90th percentile | 128 px median | 128 px 90th percentile |
| --- | ---: | ---: | ---: | ---: |
| [OIII](../images/mosaic/heart-canvas-oiii.jpg) | 0.154 → 0.029 | 0.512 → 0.087 | 0.123 → 0.052 | 0.431 → 0.129 |
| [R](../images/mosaic/heart-canvas-r.jpg) | 0.169 → 0.020 | 0.347 → 0.063 | 0.130 → 0.055 | 0.352 → 0.133 |
| [G](../images/mosaic/heart-canvas-g.jpg) | 0.147 → 0.021 | 0.392 → 0.055 | 0.150 → 0.044 | 0.385 → 0.110 |
| [B](../images/mosaic/heart-canvas-b.jpg) | 0.122 → 0.018 | 0.350 → 0.061 | 0.104 → 0.038 | 0.381 → 0.090 |

### Right-hand horizontal join

On the right side, the upper panel loses roughly half its exposures while
the lower panel still covers both sides of the join. The first revision
reduced offsets elsewhere but left a dark horizontal band here. The table
compares that revision (14349e37) with the depth taper. Values are median
absolute segment steps in linear ADU, measured separately where the upper
panel ends and the lower panel enters, from two-thirds to 98.5% of the canvas
width. Across 512 pixels the upper OIII rim measured 0.261 → 0.250 ADU.
The wider OIII background variation remains measurable. On the upper red rim,
the 128-pixel step stayed near 0.05 ADU.

| Filter | Upper rim, 32 px | Upper rim, 128 px | Lower rim, 32 px | Lower rim, 128 px |
| --- | ---: | ---: | ---: | ---: |
| OIII | 0.337 → 0.021 | 0.426 → 0.051 | 0.065 → 0.033 | 0.076 → 0.019 |
| R | 0.116 → 0.020 | 0.050 → 0.053 | 0.115 → 0.009 | 0.136 → 0.038 |
| G | 0.073 → 0.019 | 0.071 → 0.028 | 0.109 → 0.017 | 0.130 → 0.049 |
| B | 0.055 → 0.017 | 0.091 → 0.024 | 0.143 → 0.021 | 0.258 → 0.047 |

[Right-hand crops in OIII, R, G and B](../images/mosaic/heart-canvas-right-rim.jpg)

The native finite-pixel masks matched in all four filters. Exposure depth still
changes across the overlap. In dim OIII sky, single-panel noise measured
2.31 ADU with either version. In sky fully covered by two panels, it rose
from 1.69 to 1.74 ADU with the taper. The saved job used a dark for OIII, no
masters for R, and flats only on panel 2 for G and B.

### Gradient removal on the RGB stacks

Seiza's `background` command ran on each native linear stack with its default
automatic model and full-strength additive subtraction. It selected a quadratic
for all three filters. R retained 93 of 95 sample windows and G and B retained
all 95. All three corrected images kept their finite-pixel masks.

The table measures the spread in faint sky across fixed 512 × 512 pixel tiles.
For each tile with at least 98% finite 8 × 8 block means, we used the blocks
between its original 10th and 20th percentiles and measured those same blocks
after correction. Values are the 90th minus the 10th percentile of tile
medians, in linear ADU. The right-hand region includes 30 tiles per filter.

| Filter | Whole canvas | Right-hand join |
| --- | ---: | ---: |
| R | 2.37 → 0.89 | 1.47 → 0.75 |
| G | 2.08 → 1.16 | 2.05 → 0.94 |
| B | 1.83 → 1.20 | 1.92 → 1.16 |

The upper and lower right edges measured at most 0.021 ADU across 32 pixels
after extraction. Broad shading remains in the fixed-stretch comparison,
especially in blue. Diffuse emission also contributes to the measured spread.

[RGB stacks before and after gradient removal](../images/mosaic/heart-canvas-rgb-gradients.jpg)
