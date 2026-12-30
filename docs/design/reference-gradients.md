# Removing a gradient with a sky reference

Use a reference when real emission fills the field or a background fit
starts to remove a galaxy's outskirts. A reference supplies evidence for
which structures belong to the sky. **A gradient in the reference can
appear in the corrected target.** A feature missing from the reference
can disappear from the target. Inspect both inputs and the fitted model
before accepting the result.

## A first fit

For a plate-solved mono Hα stack, [fetch and assemble the matching fields](#local-field-selection-and-cache)
as part of the fit with `seiza background stack.fits --survey mdw -o corrected.fits`.
For a custom reference, follow the steps below.

Start with a flat-fielded, linear stack and a linear reference of the
same field, with the same passband and channel order. Debayer raw frames
first. A short, wider exposure taken through the same filter under dark
skies is an excellent first choice. Retain its diffuse signal and
calibration. A stretched display image, a color composite of unrelated
filters or a reference already stripped of its diffuse sky can bias the fit.

```sh
seiza background stack.fits --model wavelet \
  --reference wide.fits --reproject-reference \
  --reference-output aligned.fits --model-output gradient.fits \
  --diagnostics fit.json -o corrected.fits
```

**Protect anything real that only the target shows.** Use a
[catalog exclusion](#protecting-catalog-objects) or add `--mask mask.fits`
with a mono mask on the target grid. Set suspected emission to one and
usable pixels to zero. The fit ignores nonzero and invalid mask pixels
but still corrects the image under them. In a
[controlled test](../benchmarks/reference-gradients/README.md#what-if-a-feature-is-missing-from-the-reference)
the mask raised retained contrast from 5.3% to 97.8% for a 256 px source
absent from the reference.

- `--reproject-reference` uses TAN or TAN-SIP astrometry. Add
  `--solve-with CATALOG_DIR` to solve missing solutions locally. Omit
  both options for an already registered reference with the target's
  exact pixel grid. The estimator itself operates entirely offline.
- Inspect `aligned.fits` against the target at both the centre and the
  corners. Check for a bad solution, mosaic seams, blank regions, bright
  star halos and a difference in sky structure. Use NaN for missing data.
  Zero is a measurement.
- Stretch `gradient.fits` for inspection. Look for light pollution, edge
  glows and residual sky gradients. If a dust lane or filament appears,
  check the passband and brightness match, try a coarser `--scale 0.25`
  or protect the affected area. Use `--strength 0.5`
  for a half correction. Keep the original stack.
- The default `--scale 0.125` is a fraction of the longest image side.
  Decreasing it follows more localized gradients and increases sensitivity
  to survey defects and PSF mismatch. The supported range is 1/64 to 1/2.
  The working grid also limits the finest detail. Increasing
  `--smoothness` toward 1 suppresses noisy details. Its default is 0.5.
  `--protection` controls the older `multiscale` mesh only.

The CLI writes linear float pixels. Full subtraction removes the fitted
surface's variation around its robust level, channel by channel. It
preserves the arbitrary pedestal and leaves non-finite target samples
alone. Absolute sky brightness and color calibration are separate tasks.

### Protecting catalog objects

When the reference misses a known nebula, galaxy or dust cloud, exclude
its footprint from the brightness match and background estimate. This
works with or without a reference. The correction still passes through
the object. Inspect the model there because the surrounding sky has to
constrain the gradient beneath it.

```sh
seiza download-data prebuilt --output data --file objects.bin
seiza background pelican.fits --survey mdw --protect-catalog data \
  --protect-object "IC 5070" --protect-padding 12 --mask-output excluded.fits \
  --model-output gradient.fits --diagnostics fit.json -o corrected.fits
```

The object catalog stays local. Pass its file or directory, or use
`--protect-object` alone to search the usual catalog locations. A
plate solution on the target is required. For an unsolved frame, add
`--solve-with` and a star catalog. The object catalog supplies shapes
and the star catalog supplies the astrometry. A custom reference already
on the target grid can still omit its own WCS.

- Repeat `--protect-object` to select only those designations, aliases or
  stable IDs. An ambiguous, missing, sizeless or off-frame selection
  stops the fit. Check names with `seiza catalog object --data data "IC 5070"`.
- With `--protect-catalog` alone Seiza queries extended objects in the
  field, including those whose catalog sizes overlap an edge. It uses
  the union of closed outlines when available. Otherwise it projects
  the catalog ellipse, or an enclosing circle if the angle is unknown.
  A catalog without outlines can still supply these size estimates.
- Large complexes can consume the whole field. Automatic selection skips
  an object's outlines if they cover more than a quarter of the frame
  before padding. It skips an estimated diameter larger than a quarter of the
  shorter image side. Named objects bypass both limits. Many smaller
  exclusions together can also leave too little sky to fit. Prefer
  selecting the affected objects in a crowded field.
- `--protect-padding` expands the exclusions along both pixel axes by
  the given margin. The default is zero. Check thin filaments and
  uncertain edges in `excluded.fits`. Combine with `--mask` to include
  your own exclusions. A one in the output excludes the pixel.

In `fit.json`, `catalog.outlines` and `catalog.extents` name contributing
objects. `oversized` lists automatic omissions. `pixels` counts catalog
pixels after padding and `excluded` counts the union with the manual
mask. Check for an empty mask or an important omission. Catalog outlines
may trace only the brighter parts of a nebula, and a size estimate can
include unrelated sky. A matching survey may already preserve the object
and give a better gradient estimate without an exclusion. The
[IC 5070 experiment](../benchmarks/reference-gradients/README.md#catalog-protection-on-ic-5070)
shows how a larger margin can preserve a broad source at the cost of
higher gradient error.

### Residual vignetting

A flat corrects the camera's sensitivity to *all* incoming light. An
additive model can flatten the sky while leaving star fluxes attenuated
at the edge. If a smooth sensitivity error remains after master flats,
use a star-bearing reference and check for a position-dependent trend
in matched stellar fluxes. Try the two fits separately.

```sh
seiza background stack.fits --model illumination \
  --reference wide.fits --reproject-reference --reference-output aligned.fits \
  --model-output response.fits --diagnostics response.json -o divided.fits
seiza background divided.fits --model wavelet \
  --reference aligned.fits --model-output gradient.fits -o corrected.fits
```

The first step divides by a smooth relative gain and preserves its median
normalization. The second fits the additive residual in those new units.
Check the response against flat frames or independent stellar photometry.
Variations in the PSF, color response, scattered light or a continuum-
subtracted reference can make the inferred gain unreliable. If two
measurement scales disagree, Seiza refuses the division. Revisit the
flats and reference before retrying.

### Combining several fields

Repeat `--reference` for **compatible** calibrated panels or repeated
measurements. Use the same filter, linear units and gain across all
panels. The target may have a different gain. The CLI checks conflicting
`FILTER` and `BUNIT` cards when present and distinguishes CDS HiPS
products by survey ID. Check missing metadata and actual filter curves
yourself.

```sh
seiza background stack.fits --model wavelet --reproject-reference \
  --reference west.fits --reference middle.fits --reference east.fits \
  --reference-output mosaic.fits --model-output gradient.fits -o corrected.fits
```

Seiza aligns each panel directly to the target. For every pair with at
least 16 common finite pixels it measures a median difference per
channel. A simultaneous, overlap-weighted fit solves for one additive
constant per panel and channel, with zero sum. This preserves sky slopes.
Panels can be connected through a neighbour. A disconnected group has an
unknown zero point and is rejected. Use substantial overlaps wherever
possible. Seiza feathers the overlaps by distance from missing data and
retains NaN in holes.

The aligned output records `BGNREF`, `BGREPROJ` and, for a mosaic,
offsets such as `BGO0021` (added to panel 2, channel 1). Keep the source
files, order, attribution and checksums with your processing notes.
The CLI keeps all aligned panels in memory while combining them. Each one
costs four bytes per target pixel per channel, about 244 MB per 61 MP
mono panel, in addition to input, working and output buffers. Crop large
surveys to the field of interest before combining them.

For **different surveys**, fit each independently. Compare the two rendered
gradients after removing their constant difference. A discrepancy that
follows the target nebula is a warning about the passband, continuum
treatment or photometric scale. In particular, an MDW Hα image in Jy and
a continuum-subtracted NSNS Hα image in Rayleighs have different physical
content. Averaging them directly would change the sky. See the
[IC 5070 comparison](../benchmarks/reference-gradients/README.md#two-surveys-of-the-same-sky).

## Finding reference data

| Target | Source and use |
| --- | --- |
| Any band, especially RGB, luminance and reflection nebulae | Prefer your own linear, well-flat-fielded wider stack under darker skies. Match the optical passband, stellar color response and continuum treatment. Fit separate filters before composing color. |
| Northern Hα with stars | The [MDW DR1 calibrated mean stacks](https://mdw.astro.columbia.edu/dr1_images.html) have astrometry, a 3 nm filter and calibrated Jy values. Choose the calibrated product. Star removal alters the pixels needed for stellar matching. See the [DR1 description](https://mdw.astro.columbia.edu/dr1_overview.html). |
| Hα, [O III] or [S II] line emission | The [Northern Sky Narrowband Survey](https://www.simg.de/nebulae3/) extends to declination −16°. Use a linear [DR0.2](https://www.simg.de/nebulae3/dr0_2/) HiPS FITS cutout in Rayleighs. Residual continuum and halos can differ from your own filter. Check diffuse agreement. |
| Southern Hα | [SHASSA](https://amundsen.swarthmore.edu/SHASSA/) provides much coarser maps on 48 arcsec pixels. Use only for broad structure and check the projection and continuum product. [Its terms](https://amundsen.swarthmore.edu/ack.html) require acknowledgment for scientific or educational use and permission for commercial use. |
| Southern Galactic plane and bulge | [VPHAS+](https://www.vphasplus.org/data.shtml) offers reduced Hα and u, g, r, i exposures. An option for building a regional reference after checking each detector's gain and background. |
| Northern Galactic plane | [IGAPS](https://www.star.ucl.ac.uk/IGAPS/images/) provides images with sky light still present. Its [Shajn 147 Hα mosaic](https://www.star.ucl.ac.uk/IGAPS/data.shtml) already has background correction. Check the [mosaicking method](https://arxiv.org/abs/2107.12897) before using it as a reference. |
| All-sky Hα context | [Finkbeiner's 6 arcmin composite](https://lambda.gsfc.nasa.gov/product/foreground/fg_halpha_info.html) is useful for a large-scale check. Convert the map projection to a registered grid separately. Seiza's reference path does not read HEALPix directly. |
| Broadband cross-checks | The [IAC Stripe 82 sky-rectified images](https://research.iac.es/proyecto/stripe82/pages/advanced-data-products/sky-rectified-images.php) target faint structures on a limited footprint. Far-infrared dust maps can guide exclusion masks for cirrus. Their intensities do not directly predict an optical band. |

### Whole-sky optical maps

Use these maps to spot structures to protect in a broadband image. A
WCS and a similar-looking field do not establish linear flux agreement.

- [SkyView's Mellinger mosaic](https://dc.g-vo.org/rr/q/lp/custom/nasa.heasarc/skyview/mellinger)
  provides RGB coverage at up to 36 arcsec per pixel. SkyView received
  8-bit color planes. The original observations had much greater dynamic
  range. Consult the author about access to the original data.
- [Lighthouse EasyGradientRemoval](https://lighthousesuite.org/) uses the
  Digitized Sky Survey for plate-solved targets. [STScI explains](https://archive.stsci.edu/missions-and-data/dss--gsc/dss-information)
  that DSS pixel values measure photographic density, which varies
  nonlinearly with incident light. A single gain cannot undo a plate's
  response. [MAST's DSS policy](https://archive.stsci.edu/publishing/data-use)
  specifies CC BY-NC-SA 4.0 for images and derived products.

For a broadband fit, capture overlapping wider fields in the same filters
as the target. Keep short linear integrations for bright cores. Flat-field
and register the panels, normalize their gains against unsaturated stars,
then let Seiza match the remaining constant offsets. If possible, compare
corrected images taken at different times or orientations. Look for faint
structure that stays fixed on the sky as the foreground gradient changes.

### Local field selection and cache

For a linear mono Hα stack with a TAN or TAN-SIP plate solution, run

```sh
seiza background stack.fits --survey mdw --survey-cache refs \
  --reference-output aligned.fits --model-output gradient.fits \
  --diagnostics fit.json -o corrected.fits
```

This selects the wavelet model, aligns each panel, joins the overlaps and
fits the result. Add `--solve-with CATALOG_DIR` if the target needs a plate
solution. To use a continuum-subtracted emission map, choose
`--survey nsns-halpha`, `--survey nsns-oiii` or `--survey nsns-sii` for the
matching emission line. For wide southern Hα fields, use `--survey shassa`.
**NSNS is for noncommercial use under its stated
license.** Check the [terms](#distribution-and-attribution) before use.
Selection is explicit so a missing field never silently changes the
passband, survey or reuse terms. For RGB and broadband targets, use
`--reference` with a suitable custom image.

To preview requests or prepare an offline run, use the same cache for
both commands. This example plans two targets, caches their fields, then
fits one without contacting a server.

```sh
seiza download-data survey a.fits b.xisf --survey mdw --survey-cache refs --plan
seiza download-data survey a.fits b.xisf --survey mdw --survey-cache refs
seiza background a.fits --survey mdw --survey-cache refs --offline -o corrected.fits
```

The first two commands print one JSON object per successful target on
standard output. An unreadable or unsolved image, missing coverage,
per-target field limit or offline cache miss is reported on standard
error. Seiza continues with later images and exits with a failure if
any were skipped. Network, index and integrity errors stop the batch.
Each field has a URL, path, identifier and cache status. A plan
reports nominal MDW or SHASSA coverage and skips the images. It may still fetch
the [MDW index](https://mdw.astro.columbia.edu/js/MDW_DR1_web_v2.1.csv)
or [SHASSA table](https://amundsen.swarthmore.edu/SHASSA/table_by_field.html).
Use `--offline` with the plan to disable even that request. Use
`--mdw-index path.csv` to substitute a local copy. For Python see
[`survey_references`](../../seiza-py/README.md) and the
[batch example](../../seiza-py/examples/narrowband_reference.py).

- **MDW** uses 33 × 33 positions across the distorted footprint, including
  the edges and corners. At each position it chooses the panel farthest
  from its nominal edge among the 3.6° fields that cover the sample.
  The calibrated FITS solutions determine actual coverage. The IC 5070
  regression image selects [four fields](https://mdw.astro.columbia.edu/dr1_images.html?fields=1518,1436,1519,1435#field-downloads).
  Each takes about 64 MB on disk. Budget another four bytes per target
  pixel for each aligned mono panel in memory. More than 16 fields per
  target stops a fetch before the images. Preview first, then set
  `--max-fields N` up to 256 if needed.
- **SHASSA** uses the J2000 centres of 542 fields and a nominal 6.5°
  radius within each rotated field. It retrieves continuum-corrected
  `.fl.fits.gz` files, checks the gzip stream, caches the original
  decompressed FITS in decirayleighs and respects the blank borders.
  These are coarse 48 arcsec pixels. Use them for diffuse structure
  spanning many survey pixels. Check bright cores and stellar residuals
  particularly carefully. See the [Orion trial](../benchmarks/reference-gradients/README.md#southern-h-alpha-and-a-bright-core).
- **NSNS** uses a north-up [CDS HiPS2FITS](https://alasky.cds.unistra.fr/hips-image-services/hips2fits)
  cutout around the rotated footprint, at about 6.4 arcsec per pixel
  or coarser for fields wider than 4096 survey pixels. The URL specifies
  the line, coordinates, projection, extent and sampling. Each distinct
  request has its own cache name. Gaps and the southern boundary still
  need inspection in the aligned image.

Only field requests go to Columbia or Swarthmore, or sky position, extent and
sampling go to CDS. The target image stays local. Seiza fetches one
file at a time. It validates dimensions, WCS, product identity, decoded
pixels and calibration units or NSNS sampling before publishing
each file. A failed run can reuse earlier files. Omitting
`--survey-cache` uses `surveys` under the platform's Seiza cache.

Keep original filenames, field indexes and `.sha256` files together when
copying a cache between your machines. Each checksum records the bytes
seen on first use. It can detect later changes but cannot certify a
provider's calibration or authenticate a pre-existing local copy.
`--offline` reads the cache without modifying it. To refresh an index
or investigate corruption, use a new directory and compare the results.
Output headers include `BGSURVEY`, `BGCREDIT`, `BGTERMS` and each panel's identifier, original
URL and checksum in `BGID001`, `BGURL001`, `BGSHA001` and subsequent
numbered cards.

On systems where Columbia's server sends an incomplete certificate chain,
Seiza supplies the missing SSL.com issuing certificate to the operating
system verifier as an untrusted intermediate. The platform still checks
the server identity and trust chain. The full public certificate is
distributed under [SSL.com CP/CPS §9.5](https://legal.ssl.com/documents/SSLcom-CP-CPS-v1.28.pdf#page=179).

### Distribution and attribution

Seiza hosts no survey pixels. Keep the survey's own terms separate from
the software license.

- **MDW.** The [DR1 Zenodo record](https://zenodo.org/records/20674229)
  labels the **catalog** CC BY 4.0 and also reserves commercial rights.
  We found no explicit redistribution grant for the separate
  [calibrated image files](https://mdw.astro.columbia.edu/dr1_images.html).
  Obtain written clarification before hosting originals or derived tiles.
  Follow [MDW's citation and acknowledgment instructions](https://mdw.astro.columbia.edu/index.html#acknowledgements)
  and cite [Aftab et al. (2026)](https://doi.org/10.3847/1538-3881/ae17b4).
  Credit the Michele and David Mittelman Family Foundation for funding,
  David R. Mittelman, Dennis di Cicco and Sean Walker for acquisition and
  reduction, and Columbia University's Astronomy Department for the final
  reductions, calibration and distribution.
- **NSNS.** The downloaded FITS `CPYRIGHT` specifies
  [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).
  The [GAVO record](https://dc.g-vo.org/nsns/q/oiii/info) also describes
  noncommercial sharing but links to a different license. Follow the
  restrictive terms unless clarified. Attribute Stefan Ziegenbalg, the
  survey, the CDS service and the underlying WHAM work per the record.
  Obtain permission for commercial use.
- **SHASSA.** [Las Cumbres Observatory's terms](https://amundsen.swarthmore.edu/ack.html)
  permit scientific and educational use with acknowledgment. Commercial
  use requires express permission. Credit the Southern H-Alpha Sky Survey
  Atlas (SHASSA), supported by the National Science Foundation, and cite
  [Gaustad et al. (2001)](https://doi.org/10.1086/323969). Seiza retrieves
  requested fields from Swarthmore. Public redistribution is unresolved.
- **ESO.** The [Science Archive policy](https://www.eso.org/cms/eso-data-access-policy.html)
  expressly allows third-party distribution of raw and processed files
  under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
  Preserve the original file headers and ESO provenance, identify
  changes, retain the relevant archive identifiers and pass along
  the acknowledgment instructions. Limit concurrent downloads to five.
  This makes [VPHAS+](https://doi.eso.org/10.18727/archive/65) a candidate
  for a regional mirror. Keep originals separate from any derived tiles.
  The [DR4 release notes](https://www.eso.org/rm/api/v1/public/releaseDescriptions/145#page=4)
  describe smooth background removal for source detection. Use reduced
  image pixels and confidence maps for validation. The point-source
  catalog cannot supply missing diffuse light. Check for spatial filtering,
  detector offsets and scattered light against independent wider exposures
  before using such a mosaic. The field finder currently covers MDW, SHASSA and NSNS.

A draft for the [MDW team](https://mdw.astro.columbia.edu/contact_us.html)
at `mdw-survey@columbia.edu` follows.

> We develop Seiza, an open-source astronomical image processing library.
> May we mirror the DR1 calibrated Hα FITS images and field index and
> distribute derived, reprojected or downsampled tiles for background
> correction? Would the permission cover free and commercial applications,
> downstream redistribution and local caching? Could you confirm the
> applicable license for the images separately from the catalog, the
> required credits, and your preferred method and frequency for syncing
> releases, corrections and withdrawals?

## Reading the fit

The [Rust entry points](../../seiza-background/README.md#reference-guided-wavelets),
[C ABI](../../seiza-cabi/README.md) and
[Python API](../../seiza-py/README.md#background-extraction) share the
estimator. Rust and Python accept an exclusion mask and normalized
protected ellipses or polygons. Exclusions affect estimation. The model
can still be evaluated there and applied a tile at a time.

| Diagnostic | Interpretation |
| --- | --- |
| `reference_scale` | Per-channel multiplier from reference to target. A constant offset is immaterial. |
| `matching.coverage` | Fraction of grid cells with usable pairs, including the effect of the default 3% border and exclusions. This differs from the area of the reference footprint. |
| `matching.matches` and `matching.correlation` | Per-channel retained contrast counts and bounded correlation before rejecting discrepant pairs. Nearby measurements overlap. Treat this as a consistency check, never a count of independent stars or a probability of correctness. |
| `matching.diffuse` | A true entry indicates measurement from diffuse structure after rejecting bright outliers in both images. False indicates integrated flux or a supplied gain. |
| `matching.levels` and `matching.mode` | Number of wavelet scales analysed and the correction operation. Illumination uses zero wavelet levels and division. |

When an independent calibration already gives the brightness conversion,
`--reference-scale 1.7` or `--reference-scale 1.2,1.4,1.6` supplies it to
the wavelet fit. **This bypasses the structure check.** The counts are
then zero and correlation is absent. The coverage requirement remains.
For failed matches, first verify registration, masks, passband and
signal. Without a trustworthy reference try a protected low-order fit
or the [multiscale mesh](background-extraction.md) on the target alone.

### How the estimator works

1. Pair finite target and reference pixels across all channels on a
   grid with at most 128 cells on its long side and at least 12 pixels
   per cell along each axis. Require at least four cells per axis, 16
   usable cells, a quarter of the grid, coverage in all quadrants and
   samples reaching within a quarter of each edge.
2. Measure the relative gain per channel. Remove a separate quadratic
   trend from each set of aperture means using the sampled coordinates.
   Compare fourth differences of the fluxes, smoothing over wider
   apertures where possible to reduce sensitivity to sampling and PSF.
   At each position use the direction of strongest significant contrast
   in the reference so a perpendicular glow in the target has less effect.
   Reject weak reference contrasts and cap the influence of bright
   ones. Require a correlation of at least 0.65, at least 12 retained
   ratios and at least half of the candidates. Where cells are large
   enough, prefer a diffuse measurement with at least 32 matches and
   correlation of at least 0.93.
3. For additive light, form robust cell averages of `target − gain × reference`
   from paired pixel differences. Downweight isolated high-scatter
   cells and outliers in the finest signed details. A saturated core can
   contaminate its neighbours too. A 2 × 2 patch with extreme reference
   brightness and unusually high within-cell scatter in the differences
   starts a connected exclusion. Follow the wings in the reference or
   extreme values in the target. Recheck spatial support after rejection.
   This can miss a smooth feature visible only in the target.
   Fit the large quadratic trend and decompose the residual with an undecimated
   [à trous spline transform](https://www.cosmostat.org/wp-content/uploads/2014/12/chapter3d.pdf#page=14).
   At each scale the separable kernel `[1, 4, 6, 4, 1] / 16` filters
   local polynomial moments, doubling the spacing between taps. The
   resulting regularized local quadratics follow curvature up to an edge.
4. Reconstruct from coarse to fine, attenuating poorly supported
   predictions and shrinking noisy details of either sign. Across a
   large hole the prediction tends to the coarser model. The final grid
   uses Catmull–Rom interpolation. No full-resolution wavelet pyramid is
   held in memory.
5. The separate illumination fit uses a quadratic of the measured flux
   ratios. It requires 32 retained measurements with at least three in
   each quadrant. A normalized response difference above 3% RMS between
   measurement scales rejects the fit. This model cannot replace a
   master flat or reconstruct dust shadows.

## How this relates to other methods

- [PixInsight 1.9.6](https://pixinsight.net/dev/index.php?articles%2Fpixinsight-1-9-6-build-1723-released.35%2F=)
  can plate solve and flux-calibrate a normalization reference, apply
  MGC and propagate the correction through local normalization. Seiza
  exposes a separate linear-image operation. It measures relative gain
  directly from a supplied reference and leaves stacking unchanged.
- [Siril's development documentation](https://siril.readthedocs.io/en/latest/processing/background.html)
  describes asymmetric clipping with multiscale inpainting alongside
  sample-based surfaces. [GraXpert](https://github.com/Steffenhir/GraXpert)
  offers RBF, spline and kriging interpolation and a learned extractor.
  These are useful approaches when the image itself supplies enough
  information. A smooth residual alone cannot establish whether real
  emission survived.
- [Liu et al.](https://arxiv.org/abs/2306.07922) exploit external dust
  information and consistency across exposures to protect faint cirrus.
  [Watkins et al.](https://arxiv.org/abs/2401.12297) investigate sky bias
  from faint objects and extended PSF wings. Deep masks, independent
  references and injection tests address different failure modes.
  No single correlation statistic catches them all.

The [benchmark](../benchmarks/reference-gradients/README.md) compares
gradient recovery and sky retention against MGC with a custom reference
and Seiza's earlier mesh. It also measures disagreement between two real
surveys.
