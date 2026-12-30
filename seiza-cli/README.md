# seiza-cli

The `seiza` command-line tool: star detection, hinted and blind plate solving,
image calibration and stacking, color processing, and star/object dataset
management for astrophotography. The library lives in the
[seiza](https://crates.io/crates/seiza) crate.

## Analyze a project without stacking

```sh
seiza analyze ./lights
seiza analyze ./panel-1.txt --metrics-only
seiza analyze ./frames.txt --filter Ha --samples 262144 \
  --json ha-analysis.json --html ha-analysis.html
```

Writes versioned JSON and a self-contained HTML dashboard (default:
`project-analysis.json` and `project-analysis.html`). Destinations must not
already exist. Input images are never modified. Files, nonrecursive directories,
and UTF-8 text lists are accepted; relative list entries resolve beside the list.
`--max-frames N` limits sorted, deduplicated paths before header filtering.

Mono, raw Bayer, and RGB FITS/XISF are supported. Each filter/component gets its own
reference, registration, photometric normalization, common sampling footprint,
and noise curve in full mode. `--metrics-only` skips all depth processing.
Use separate input lists or invocations per panel or pointing. Measurement and depth
outcomes are separate processing outcomes, not quality verdicts. Quality medians
include every measured frame, regardless of depth participation. Errors remain
visible per frame; if no frame can be measured,
the reports are still written and the command exits unsuccessfully.

The dashboard includes HFR/FWHM, eccentricity, star counts, capture-time health
plots, warnings, and conditional depth trends. Split noise is measured only at
even depths and requires at least 32 patches common to every depth-included frame.
Shared systematic errors cancel in the difference: this is not a prediction of
production stacking or a guarantee that more exposure will help. See
[the analysis method and report contract](../seiza-analysis/README.md).

## Install

### Windows

Download the x86-64 MSI from the
[latest GitHub release](https://github.com/theatrus/seiza/releases/latest).
The installer supports all-users and current-user installs, adds `seiza` to
`PATH` by default, and can launch the guided catalog setup when installation
finishes. All-users installs place catalogs in the shared
`%ProgramData%\Seiza\catalogs` directory; current-user installs use the
user's local application-data directory.

A portable x86-64 ZIP is available on the same release page. See the
[Windows installer documentation](https://github.com/theatrus/seiza/blob/main/packaging/windows/README.md)
for feature selection, unattended installation, and catalog-directory details.

### Cargo

```
cargo install seiza-cli
```

## Solving

```
# Hinted: approximate center plus pixel scale. A FITS or XISF file's own
# headers supply either when the flags are missing: RA/DEC or
# OBJCTRA/OBJCTDEC, and a scale from its WCS, PIXSCALE, or XPIXSZ over
# FOCALLEN. --data takes a catalog file or a directory of catalogs; after
# `seiza setup` it can be omitted entirely.
seiza solve image.jpg --data data --ra 324.8 --dec 57.5 --scale 2.8
seiza solve light.fits --scale 1.45
seiza solve light.fits

# Blind: no position, just a plausible scale range. A directory supplies
# the deepest catalog and the blind index automatically. A FITS or XISF
# file's own WCS (FITS cards or a PixInsight solution) is checked first,
# then its position and scale searched around; if nothing solves, its own
# WCS is used unchecked, with a warning.
seiza solve-blind image.jpg --data data --min-scale 0.5 --max-scale 15

# Give up after 30 seconds of solving (detection not counted)
seiza solve-blind image.jpg --data data --time-limit 30

# JPEG: inspect EXIF and solve a wide field without a pointing hint.
seiza image-info phone.jpg
seiza solve-blind phone.jpg --data data --sip-order 2 \
  --annotate solved.png --wcs solved.wcs

# A labeled chart: constellation figures, named stars, and deep-sky objects,
# with marks on the ground below the horizon left out
seiza solve-blind phone.jpg --data data --sip-order 2 --sky-map sky-map.png \
  --sky-map-foreground

# Annotate detections or list objects in a solved field
seiza detect image.jpg --annotate out.png
seiza solve image.jpg --data data ... --objects data

# Predict tracks for one exposure from a cached current OMM set, or from an
# offline/historical OMM JSON or TLE file. FITS supplies time and OBSGEO when
# present; explicit metadata is also accepted.
seiza solve light.fits --scale 1.45 --satellites-celestrak --annotate tracks.png
seiza solve light.fits --scale 1.45 --satellites elements.json \
  --time 2026-07-18T08:30:00Z --exposure-seconds 30 \
  --observer-lat 37.3 --observer-lon -122.0 --observer-alt-m 50

# Query objects when sky bounds are already known; no image or solve needed
seiza catalog objects --data data --ra 10.6848 --dec 41.2691 --radius 3
seiza catalog objects --data data \
  --corner 8.91,42.14 --corner 12.47,42.02 \
  --corner 12.31,40.35 --corner 9.02,40.46 \
  --sort prominence --format json

# Resolve exact IDs/names or complete names; no image, solve, or network needed
seiza catalog object --data data "M 31"
seiza catalog object --data data "openngc:NGC224"
seiza catalog object --data data "andro" --prefix --limit 10
seiza catalog star --data data "TYC 5949-2777-1" --format json
seiza catalog star --data data "HIP 32349"
seiza catalog star --data data "RR Lyr"
seiza catalog star --data data "STF 2382 AB"
seiza catalog star --data data "RR L" --prefix --limit 10

# Distance to an object, from the optional object-distances.bin
seiza catalog distance --data data "M 42"
seiza catalog distance --data data "Horsehead Nebula" --format json
```

Explicit file paths still work everywhere a directory is shown, for
custom-built catalogs or unusual layouts.

### Solve rotation and WCS coordinates

`detect`, `solve`, and `solve-blind` check annotation, sky-map and WCS
destinations before decoding image pixels or solving. Outputs must be
distinct from the source image, the named catalog/index inputs and each
other, including existing symlink and hard-link aliases. A WCS export is
a separate header file; it cannot replace the source image in place.

`solve` reports the linear CD-matrix rotation, using the same convention as
Rust's `Wcs::from_center_scale_rotation` and Python's `Wcs.rotation_deg`.
It is `atan2(CD1_2, -CD2_2)` in degrees: the positive image-y axis measured
from south toward east on the tangent plane. At zero, image-y points south;
image-x points west for normal parity and east for mirrored parity.

Earlier solve summaries reported the angle of sky north in the image. For
orthogonal, equally scaled normal-parity images that angle has the opposite
sign; callers that compensated for it must remove that compensation. The
solved CD matrix, sky coordinates and footprint are unchanged. The worker's
`rotationDeg` uses the same corrected convention, normalized modulo 360.
The CLI prints two decimal places. Rotation and scalar scale cannot reproduce
shear, unequal axis scales or SIP distortion; use the complete WCS for those.

### JPEG metadata and pixel coordinates

Raster inputs are decoded and EXIF Orientation is applied once, including
mirrors and the four transforms that swap width and height. Every command
that reads a JPEG, PNG or TIFF does this, including the ASTAP and
`solve-field` drop-ins and the JSON-RPC worker, and so do the C API and the
desktop apps built on it: detection, solving, annotations, previews and
exported WCS all use the same upright pixels.
WCS pixel coordinates in the library are zero-based; the FITS WCS export
uses FITS' one-based CRPIX convention. Apply the source Orientation before
overlaying an exported WCS on the original JPEG. Annotated PNGs contain
already-oriented pixels and must not be rotated a second time.

`image-info` emits JSON containing original/oriented dimensions, the applied
transform and optional EXIF fields: camera, acquisition timestamp,
subseconds, timezone offset, GPS position/altitude, heading and focal length.
It recognizes the file type from its content, not its name, and declines
FITS and XISF, whose headers carry this instead. Subseconds retain leading
zeros. The UTC acquisition time comes from DateTimeOriginal with
OffsetTimeOriginal, or from the GPS date and time stamps, which are UTC
by definition (`capture_time_source` identifies which source was used); the
machine's timezone is never assumed. An explicit `solve --time`
overrides the EXIF acquisition hint used for minor bodies. Missing/malformed
EXIF fields remain optional and do not prevent a stellar solve.

When `solve-blind` scale bounds are omitted and a valid 35mm-equivalent focal
length is present, the CLI estimates central angular scale from the decoded
image diagonal and first searches between half and twice that estimate. The
estimate assumes the image is the camera's whole frame, so a crop or a phone
held to an eyepiece can fall outside it; when that first search finds
nothing, `solve-blind` searches again from 0.1"/px up to the estimate's
coarse end. Each explicit `--min-scale` / `--max-scale` holds in both
searches, and a hint bound that conflicts with an explicit one is dropped.
Without this metadata the previous 0.1–20 arcsec/px defaults apply. SIP
remains opt-in; compare residuals with and without it.

An iPhone main-camera frame (24 mm equivalent, from
[#210](https://github.com/theatrus/seiza/pull/210)) solved blind at
71″/px, with detections in green and Gaia stars in red:

![Phone photo solved blind](../docs/images/phone/phone-solve.jpg)

The same frame cropped to its central 1344×1008 pixels makes the
focal-length estimate three times too coarse; the first search misses and
the wide retry solves it at 72″/px:

```
pixel-scale search: 110.669–442.677"/px (EXIF equivalent focal length; explicit bounds override)
600 stars detected in 1344x1008 image
no solution in the EXIF focal-length range; retrying 0.100–442.677"/px
Blind-solved in 2.02s:
  center     : 03h 19m 42.05s +70° 56′ 13.5″  (49.92521°, 70.93708°)
  pixel scale: 72.0169"/px
  quality    : 106 stars matched, RMS 116.265"
  by chance  : 4.8e-90 (false-match probability)
```

`by chance` is the chance that a wrong field would match as well, counting
every candidate the search tried. A true field scores far below one in a
billion; `solve-blind` refuses a field above that, and `solve` one above one
in a thousand.

![Cropped phone photo solved after the wide retry](../docs/images/phone/phone-crop-solve.jpg)

`--annotate` on `solve` and `solve-blind` circles detected stars (green) and
catalog stars (red). Fields wider than 10° across the diagonal, such as phone
and camera-lens frames, get small markers and up to 600 catalog stars;
narrower telescope fields get larger markers and 300 stars. Annotated images, like sky maps, are intended for viewing: FITS and XISF inputs
are drawn from an automatic display stretch, in color when the file has color,
regardless of which `--detection-backend` the solve used.

### Sky map

`--sky-map <out.png>` on `solve` and `solve-blind` writes a chart of the
solved image (EXIF-oriented, as loaded) for sharing. FITS and XISF images
use an automatic display stretch, in color when the file has color:

- constellation stick figures (light blue) and constellation names;
- stars with IAU proper names down to magnitude 4.5 (gold), plus figure
  stars of magnitude 3 or brighter without one, by Bayer designation
  ("Gamma Cas", "Eta Cen"); the brightest 28 get labels;
- the 14 most prominent deep-sky objects (cyan), with common names,
  catalog ellipses for large ones, and "(edge)" when only the extent
  reaches the frame;
- a title bar, and a footer with matched stars, SIP order, pixel scale, RMS,
  field center, and the line-data credit.

Labels are placed where they do not overlap earlier labels, brightest stars
first, and are dropped when no space fits. `--sky-map-width` sets the width,
from 640 to 12000 pixels (default 2100).

`--sky-map-foreground` is for a photo with a horizon, trees, or buildings in
it: marks below the lowest detected stars confirmed by a catalog star are
omitted, and figure lines fade there. It applies only to fields wider than 10°
across, and only where stars stop well short of the bottom of the frame
across several neighboring columns, so a frame with stars everywhere loses
nothing. A named star visible in the image is kept even below that line. The
footer notes when marks were omitted.

Star names come from the star-identifier sidecar and objects from
`objects.bin`, found next to `--data` or in the standard places (`solve
--objects` picks the object file); without them the map still has the
figures. Catalog marks show where things are, not that they were detected.

![Sky map of the phone frame](../docs/images/phone/phone-sky-map.jpg)

The figures are the Constellation Lines dataset by Marc van der Sluys
(2005-2023), hemel.waarnemen.com. DOI: 10.5281/zenodo.10397192. Licensed under
CC BY 4.0. Labels use the Inter typeface (SIL Open Font License 1.1, see
[`fonts/`](fonts/README.md)).

EXIF Orientation is distinct from camera pointing. GPSImgDirection and its
magnetic/true-north reference are reported but do not seed the solver; the
stellar WCS determines pointing and rotation. HEIF and RAW/DNG decoding and
multi-frame timing are not supported by this JPEG metadata path.

JPEG DateTimeOriginal and ExposureTime **do not establish a continuous
exposure**. In particular, phone Night Sight/Night mode can combine many
frames. Satellite overlays therefore still require explicit `--time` and
`--exposure-seconds` describing one actual exposure; never pass a stack's
total integration. JPEG GPS latitude/longitude can supply the observer
position when both explicit coordinates are absent. Explicit coordinates
take priority as a pair. EXIF GPS altitude is reported with its original
reference and is not treated as ellipsoid height: supply
`--observer-alt-m` when that height is known (otherwise the existing zero
height default applies).

Star detection defaults to `--detection-backend auto`: decoded 8-bit images
(including color JPEGs) and MTF-compressed FITS use the compact u8 pipeline,
while other higher-precision images use f32. Pass `--detection-backend f32` to
retain fractional luma during an 8-bit solve or to detect directly from linear,
native-precision FITS samples; pass `--detection-backend u8` to explicitly
quantize any input. The option is global and applies to `detect`, `solve`,
`solve-blind`, and local `worker` solves.

Auto solves default to `--detection-fallback f32`. After an Auto/u8 solve miss,
converted 8-bit color is redetected as f32 and FITS is reopened so detection can
use its linear high-precision samples. `--detection-fallback none` disables the
retry. Explicitly selected detection backends never fall back.

`catalog objects` accepts a cone or a convex polygon whose vertices are in
boundary order. It can filter by object kind, magnitude, angular size, and
common-name availability; results can be emitted as a table, JSON, or CSV.
JSON and CSV include primary and alternate stable IDs, primary and contributing
source provenance, aliases, and parent IDs when the catalog provides them. The
prominence score is a catalog-based prediction, not proof that the object is
visible in the image pixels.

`catalog object` resolves primary/common names, aliases, and stable or
alternate IDs. Both object viewport queries and name completion use indices
embedded in the memory-mapped `objects.bin`; normal open does not decode every
record or touch every index page. Add `--all-sources` to audit every normalized
upstream row, preferred facet selection, and source-qualified geometry.

`catalog distance` reads `object-distances.bin`, an optional download that
provides distances in parsecs for about 180,000 catalog objects: clusters,
nebulae, supernova remnants, dark clouds, and galaxies. Each entry includes its
range where the source provides one, the method, the source and its license,
and the publication. An object with no direct measurement may borrow a distance
from the galaxy it lies in (for example, a cluster in the Large Magellanic
Cloud), from an enclosing nebula or remnant (such as the Veil's filaments), or,
for a dark cloud, from the nearest molecular-cloud sightline. The output
identifies which basis was used. With no entry at all, the command reports a
typical distance for the object's kind, marked `kind-default`. The file records
the fingerprint of the `objects.bin` it was built from, and the command refuses
any other: object IDs change between catalog builds, so a mismatched pair would
return results for the wrong objects. The file is released under the ODbL 1.0
because it is built from SIMBAD.
Applications find the object at a pixel of a solved image, with its distance,
through `ObjectDistances::object_at_pixel` in the `seiza` crate.

## Background extraction

Fit and remove a smooth background from a calibrated linear FITS or XISF image:

```
seiza background stack.fits --output corrected.fits \
  --model-output background.fits --diagnostics background.json
```

The default selects a polynomial up to degree two using held-out samples.
Use `--model polynomial --degree 1` for a plane, `--mode divide` for a
multiplicative field, and `--border-fraction` to exclude registration edges.
The sample-based fits also accept `--sample-radius`, `--samples-per-axis`,
rejection sigmas and a refit count.

For a linear mono Hα image, ask Seiza to fetch and assemble the matching
MDW fields, align them by WCS and fit a wavelet gradient in one command.

```sh
seiza background ha.fits --survey mdw --survey-cache refs \
  --reference-output aligned.fits --model-output gradient.fits -o corrected.fits
```

Use `--solve-with CATALOG` for an unsolved image. For a continuum-subtracted
reference choose `nsns-halpha`, `nsns-oiii` or `nsns-sii` for the matching
line. NSNS is CC BY-NC-SA 4.0. For broad southern Hα, use `--survey shassa`
(48 arcsec pixels, credited science and education, commercial permission
required). Target pixels stay local. Columbia or Swarthmore sees the
field IDs, or CDS sees the position and extent. To preview requests or
prepare an offline cache for a batch, run

```sh
seiza download-data survey a.fits b.xisf --survey mdw --survey-cache refs --plan
seiza download-data survey a.fits b.xisf --survey mdw --survey-cache refs
seiza background a.fits --survey mdw --survey-cache refs --offline -o corrected.fits
```

The plan can retrieve the field index. `--offline` forbids all downloads.
The batch writes one JSON line per successful target. It reports individual
bad inputs or missing coverage on standard error, continues with the next
target and exits with a failure if any were skipped. Network and cache
integrity errors stop the batch.
See [cache behavior and survey terms](../docs/design/reference-gradients.md#local-field-selection-and-cache).

If the survey misses real emission, protect a catalogued object on the
solved target. This also works for background fits without a reference.

```sh
seiza download-data prebuilt --file objects.bin --output data
seiza background ha.fits --survey mdw --protect-catalog data \
  --protect-object "IC 5070" --protect-padding 12 --mask-output excluded.fits \
  --diagnostics fit.json -o corrected.fits
```

Repeat `--protect-object` to select more objects. Omit the names to
select outlines and compact extents automatically. Inspect `fit.json`
for [oversized objects left out](../docs/design/reference-gradients.md#protecting-catalog-objects).
`--mask-output` saves the union with any `--mask` on the input grid.
A one excludes a pixel from estimation. It still receives the correction.

For a custom field, supply a linear reference of the same sky in
the same passband. The wavelet model matches the brightness and fits
the large-scale differences. Review the aligned reference, fitted
gradient and match diagnostics before stretching.

```sh
seiza background stack.fits --model wavelet --scale 0.125 \
  --reference west.fits --reference east.fits --reproject-reference \
  --reference-output aligned.fits --model-output gradient.fits \
  --diagnostics fit.json -o corrected.fits
```

Use one `--reference` per overlapping panel at a common gain and in
common units. Omit `--reproject-reference` for already registered images.
Add `--solve-with CATALOG` for missing plate solutions. Use
`--mask mask.fits` to exclude the nonzero or invalid pixels of a mono
mask on the input grid from estimation. For residual
vignetting, `--model illumination` measures relative gain and defaults
to division. Refit the additive model after that step. See the
[reference guide](../docs/design/reference-gradients.md) for finding
survey fields, testing a fit and supplying a known brightness scale.

Corrected and model outputs are linear 32-bit floating-point FITS or
XISF and preserve a valid input WCS. The JSON diagnostics include the
fitted surface, reference levels, sample positions, weights and rejection
reasons. Give each input and output a distinct path. Debayer or stack
raw mosaics first.

<a id="photometric-colour-calibration"></a>
## Photometric color calibration

Calibrate a linear RGB stack's color against Gaia DR3 star colors:

```
seiza color-calibrate stack.fits --output stack-cc.fits --report color.json
```

The image needs an astrometric solution: FITS WCS cards, which `seiza stack`
keeps from the reference frame, or the `AstrometricSolution` properties
PixInsight writes into XISF files. A PixInsight solution's distortion layers
have no TAN-SIP equivalent and are omitted, which shifts stars near the corners
of a distorted field by a few pixels; photometry still finds them. Seiza reads
Gaia DR3 photometry from an offline catalog when one is installed
(`stars-gaia-photometry.bin` in a catalog directory, or `--gaia-catalog`).
Otherwise it fetches the field from ESA's Gaia archive (or from GAVO's mirror
if ESA's fails) and caches it (`--gaia-cache`); a supplied CSV also works
(`--gaia-csv`). Seiza measures every isolated, unsaturated Gaia star in R, G,
and B, fits each instrumental color against Gaia BP−RP, and sets the gains that
render a star of the white reference's color neutral: the Sun's (BP−RP 0.82)
unless `--white-bp-rp` sets another value. No filter or sensor curves are
needed; the stars measure the camera's own response. Background neutralization
then aligns the sky level across all channels (`--no-background-neutralization`
disables it).

On the 126-frame M45 stack (ASI2600MC, 173 mm), about 1,670 isolated Gaia
stars brighter than G 13 calibrated it, with 0.044 and 0.032 mag of scatter
about the red and blue color fits. PixInsight's SPCC, given the same image and
a G2V white reference, chose a red gain 4.8% lower and a blue gain 3.2% higher.
The color model is not the cause: on the stars both tools measured, SPCC's
filter-curve method and Seiza's BP−RP fit agree within 0.7% when given the same
fluxes. The fluxes differ instead. For 60 isolated stars SPCC's PSF photometry
reports R/G 0.712, while apertures from 4 to 36 px all give 0.667–0.697.

Given the channels' filter and sensor curves, the calibration is
spectrophotometric: each star's colors are predicted through the curves, and
the stars fix only each channel's scale. Specify the curves Seiza ships:

```
seiza color-calibrate stack.fits --output stack-cc.fits --sensor sony-imx571 \
  --filters chroma-27041-red,chroma-27042-green,chroma-27043-blue
```

For a narrowband image, `--lines` specifies each channel's emission line in
nanometers; the gains then scale lines of equal flux equally instead of
balancing a white reference star:

```
seiza color-calibrate sho.fits --output sho-cc.fits --sensor sony-imx571 \
  --filters chroma-27009-sii-3nm,chroma-27001-ha-3nm,chroma-27006-oiii-3nm \
  --lines 671.6,656.28,500.7
```

To see the result, add a display image. The calibrated colors are
stretched with a linked Auto-MTF unless `--stretch` specifies another stretch, as
JSON or a JSON file (one stage, or an array of stages applied in order):

```
seiza color-calibrate stack.fits --output stack-cc.fits --display stack-cc.png
seiza color-calibrate stack.fits --output stack-cc.fits --display stack-cc.png \
  --stretch '{"model": {"type": "auto-mtf", "target_median": 0.25, "shadows_clip": -2.8}, "color_strategy": "linked", "max_analysis_samples": 200000}'
```

With `--display`, a calibration that cannot run (too few stars, for example)
does not fail the command: it prints the reason and writes both images
uncalibrated. See the [color calibration design](../docs/design/color-calibration.md).

The offline catalog is built from Gaia DR3 itself (CC BY-SA 3.0 IGO), not from
PixInsight's databases. Seiza hosts a prebuilt copy (about 460 MB, downloaded zstd-compressed) that is
not part of the standard bundle; install it with setup or by name:

```
seiza setup --preset solver-lite --gaia-photometry
seiza download-data prebuilt --output data --file stars-gaia-photometry.bin
```

To build it yourself, `scripts/build-gaia-photometry.sh` downloads G, BP, RP
and RUWE for every source to G 15 in 768 resumable chunks and builds the
catalog, about 470 MB; it takes a few hours and can run unattended. Copy the
result into Seiza's catalog directory (`$SEIZA_CATALOG_DIR`, or
`~/.local/share/seiza/catalogs` on Linux) or pass it with `--gaia-catalog`:

```
ARCHIVE=gavo nohup scripts/build-gaia-photometry.sh ~/gaia-photometry > gaia.log 2>&1 &
cp ~/gaia-photometry/stars-gaia-photometry.bin ~/.local/share/seiza/catalogs/
```

The two steps are also available on their own: `seiza download-data
gaia-photometry --output chunks [--archive esa|gavo]` and `seiza build-data
gaia-photometry --input chunks --output stars-gaia-photometry.bin`.

A spectral calibration (`--filters` and `--sensor`) also predicts stars to
G 13 from their own Gaia XP spectra when the optional spectra catalog is
installed or passed with `--gaia-spectra`; the report then lists how many
stars used them. Seiza hosts a prebuilt copy (716 MB, from Gaia DR3 under
the same license):

```
seiza setup --preset solver-lite --gaia-spectra
seiza download-data prebuilt --output data --file stars-gaia-spectra.bin
```

To build it yourself: `seiza download-data gaia-spectra --output raw/gaia-xp`
(about 4 GB from GAVO, resumable) and `seiza build-data gaia-spectra --input
raw/gaia-xp --output stars-gaia-spectra.bin`.

## Learned models (experimental)

`seiza model denoise` reduces noise in a calibrated, stacked linear mono or RGB
FITS/XISF image from any stacker using a trained model. It needs only the input
image:

```text
seiza model denoise stack.fits -o clean.fits --high-amount 0.7 --low-amount 0.9
```

The first run fetches the model. When no noise model is installed and `--model`
is omitted, `seiza model denoise` downloads the latest published model from
downloads.seiza.fyi (showing progress), installs it, and runs. If the download
site cannot be reached, the command stops and instructs you to run
`seiza model install`. Once a model is installed, later runs use it offline.
Newer published models are never downloaded automatically over an installed
model: run `seiza model install` to fetch the latest version, and use `--model`
to choose when more than one noise model is installed. `--model NAME|DIR`
always takes precedence and never triggers a download.

`seiza model install` downloads the latest published noise model, and
`seiza model install NAME` installs a specific model by name, using the same
SHA-256 verification flow as `download-data prebuilt`. The model is installed
once its card matches the published manifest and its graphs match its card. The
download is about 520 MB. If a requested name is not in the manifest, the
command fails and lists the available names. Run `seiza setup --noise-model`
(or accept the prompt during interactive setup) to install the latest noise
model alongside the catalogs.

`--high-amount` and `--low-amount` control how much pixel-scale grain and wider
mottle are removed; values below 1 retain part of each. A model runs on the
best available backend on the machine, or on the backend specified by
`--backend`. `--tile` changes only runtime speed and memory use.

`seiza model sharpen` narrows stars and non-star structure in a linear stack to
a target fraction of their original width using a trained sharpening model. It
also needs only the input image: the PSF and its variation across the field,
the point sources, and the noise are measured from the image itself.

```text
seiza model sharpen stack.fits -o sharp.fits --stars 0.46 --rest 0.5
```

`--stars` and `--rest` set those target width fractions: 1 leaves widths
unchanged, and smaller values sharpen more strongly. No star is sharpened below
the model's floor in pixels. When omitted, each uses the model's default.
`--rolloff 1` suppresses the finest sharpening detail where it falls below the
image's noise floor. An image with too few stars to measure a PSF is refused.
Each channel of a color image is measured and sharpened independently. No
sharpening model is published yet, so none is fetched automatically: pass a
bundle directory to `--model`, or install one with `seiza model install DIR`.

When a model's card includes a scaled pass (shown by `seiza model list`), an
image whose stars are much wider than the model's training range is also
sharpened in a binned pass toward the card's target width, and the two runs are
combined by scale: the binned run supplies the finest detail and the full-size
run supplies the rest. Stars keep the full-size run's adjustment so they stay
round. `--binned-rest` sets the target width fraction for non-star detail on
the binned pass (defaulting to the card's value), and `--full-size-only`
disables the binned pass.

`seiza model starless` takes an image's stars out with a trained star-removal
model, and gives them back as layers that add up to the image: the starless
image, the stars (their cores and wings, and the share of their halos that
leaves with them), their diffraction spikes, and the galaxies moved out of the
starless image.

```text
seiza model starless stack.fits -o starless.fits --stars-output stars.fits \
    --spikes-output spikes.fits --halos-kept 0.25
```

The model reads the image, its noise, its stars' places and a fit of them made
from the image alone. The stars start from the star catalogue over the
astrometric solution in the image's headers (plate solve it first), or from
`--star-list`, CSV rows of x, y and magnitude in pixels from 0; the run measures
the image's PSF, takes out the catalogue stars a first fit shows and the stars
its detector finds that the catalogue lacks, and leaves the sources of the
object catalogue's galaxies (`--objects`) that are their own. With no solution
and no list, the detector's stars alone are taken out. It prints how many stars
each channel listed, refined, carried past their stamps by a wing and took a
halo from. `--halos-kept` and `--galaxies-kept` are the shares of the halos and
galaxies kept in the starless image, 0 to 1; the rest of the halos goes with the
stars and the rest of the galaxies to `--galaxies-output`. Left out, each is the
model's own. The published star-removal model is `starless-v1-x74`; it is not
fetched automatically: install it once with
`seiza model install starless-v1-x74`, and later runs use it offline.

Moving the galaxies out is optional: with all of them kept they are left alone.
The model sees about 100 pixels about each one, so a galaxy larger than that is
moved by its outline in the object catalogue instead, as one piece: everything
that stands over the sky about it. It stays in the starless image whole when it
fills the image, so that no sky shows, or when no outline is known.

A comet stack made by `seiza stack --comet` holds the comet still and trails
its stars, so it gives no PSF to measure. The run reads the stack's `CMTNUCX`,
`CMTNUCY` and `CMTPTH` cards (or `--nucleus` and `--comet-path`), marks each
catalogue star along the line it drew, including stars off the image whose
lines cross it, and fits nothing. It needs the catalogue, from the stack's
solution or `--star-list`, since the detector cannot list trailed stars.

```text
seiza model backends        # list available backends and why others are unavailable
seiza model list | verify
seiza model install [NAME]  # download a published model (default: latest noise model)
seiza model install DIR     # install a local bundle directory after verifying hashes
seiza model remove NAME
```

Models run through ONNX Runtime, which is loaded dynamically rather than linked
at build time. The deb, rpm, Windows ZIP, and MSI packages include it (along
with the Visual C++ runtime on Windows); a local source build requires ONNX
Runtime to be installed separately. Seiza searches for the library beside the
binary, in `../lib/seiza`, in the shared data directory, in the system library
paths, or at the path given by `SEIZA_ONNXRUNTIME` or `--onnxruntime`. Seiza
always disables telemetry on Microsoft ONNX Runtime builds.

## Light deconvolution (experimental)

`seiza deconvolve` applies a conservative damped Richardson-Lucy pass to a
calibrated or stacked linear mono/RGB FITS/XISF image. Measure the FWHM of several
unsaturated stars in pixels and use their median as the explicit Gaussian PSF:

```text
seiza deconvolve stack-bg.fits --output stack-light-dc.fits \
  --psf-fwhm 3.1 --iterations 4 --amount 0.35 --noise-fraction 0.001
```

Run this after calibration, stacking, and background correction and before a
display stretch. Start with 3-5 iterations and a 0.25-0.4 blend. Compare input
and output with the same stretch, paying particular attention to bright-star
rings, background noise, and image borders. Raw Bayer mosaics are rejected;
debayer or stack them first. Missing registration borders marked with `NaN`
stay masked in the output.

This prototype uses one circular Gaussian PSF across the whole field. It does
not infer detail, estimate a spatially varying PSF, or replace a model-based
restoration workflow. See the
[deconvolution design note](../docs/design/deconvolution.md) for the algorithm,
guardrails, and next experiments. Four
[real-corpus comparisons](../docs/benchmarks/2026-07-deconvolution-corpus.md)
record the first measured trial, and the
[model-based restoration plan](../docs/design/ml-restoration-training.md)
defines a safer path from synthetic degradations and expert before/after pairs
to a provenance-bearing learned operation.

## Parallax fly-through videos

Fly toward a point of a stretched image, with its stars at their distances:

```
seiza parallax-video m45.tif --starless m45-starless.tif --stars m45-stars.tif \
  --output m45.mp4
```

The starless and stars images are the stretched image split by
StarXTerminator, with "unscreen" so the stars screen back over the starless
image. Given only the stretched image, Seiza runs StarXTerminator's `rc-astro`
CLI itself when it is installed and licensed. Inputs can be PNG, JPEG, TIFF,
FITS or XISF, but 16-bit or float images give the best video: at 8 bits a bright star's core
flattens, which can misplace it so it loses its distance, and smooth nebula
bands as the camera nears it. Seiza warns when an image has only 8 bits a
channel.

The image is plate-solved and its stars matched to Gaia DR3 for their
Bailer-Jones distances; Hipparcos supplies the brightest stars Gaia has no
parallax for. Both come from the optional star distance dataset (`seiza setup
--star-distances`, every Gaia star to G 16), or are queried online in small
cones and cached when it is not installed. To build that dataset, `seiza
download-data star-distances` fetches the sky in small HEALPix tiles and
`seiza build-data star-distances` packs them. The starless image is placed at the distance of the cataloged object at
`--distance-focus x,y` (defaulting to `--focus`, the first tour stop, or an
automatic tour's best target) from the optional object distance dataset
(`seiza setup --object-distances`), or at `--distance` parsecs. Stars too faint
to match sit at the star field's median distance. Only the distance focus sets
the scene's depth, so moving the camera's destination never moves the nebula.

The camera flies `--dolly` of the way to the target (default 0.4) toward
`--focus x,y` (default: the image center). It does not rotate during a basic
dolly: every change of view comes from translation, so near stars slide across
far ones naturally. `--start focus` (the default) opens on the widest view
centered on the focus point and flies straight at it; `--start whole` opens on
the whole image and moves sideways as it flies in until the focus point is
ahead. `--pan F` pans for that fraction of the travel instead, sweeping the far
star field with the nebula. `--truck` swings the camera sideways and back
(`--truck-angle` sets the direction), scaled back if far stars would leave the
image, and `--zoom-end` lengthens the lens over the shot. `--rotate` and
`--rotate-end` rotate the frame about its center in degrees counterclockwise
from the first frame to the last; every depth rotates together, and the first
frame zooms in enough to stay inside the image. A tour visits several places
instead: pass two or more `--stop "X,Y dolly=D zoom=Z rotate=DEG pan=P travel=S hold=S"`
options (or `whole` for the image center), and the camera glides through them
in turn, easing where it holds and rotating and panning as each stop specifies.
The first stop sets the opening view, and the stops' times determine the video
length; if a rotation or pan would expose the image edge, every view zooms in
together as needed. The camera never fully stops: it drifts through a hold at
one-fifth of its travel speed (`--tour-glide`; set to 0 to come to rest). A
stop's `spin=DEG` rotates the frame during the hold, and `push=P` flies forward
by that fraction of the remaining distance, spiraling near stars past far ones
when combined with a spin. The last stop's hold slows gently to rest. `--loop`
ends the tour where it began by adding a return stop to the opening view unless
the tour already ends there. A stop on a depth plane centers its location on
that plane and aims along the line of sight through it; `depth=PARSECS`
specifies the plane's distance (defaulting to the plane shown at that
location). Behind a lifted plane, the background holds only a smooth fill that
can look smeared where the photograph had texture: when more than 15% of a
frame would expose that fill, the stop flies less far forward and zooms in to
preserve the target's size, and a note explains the adjustment. A warning
identifies any stop whose depth is not visible at that location (for example,
in a tour planned before planes changed): drop its depth or replan the tour. A
stop's `title="TEXT"` sets its title, and `--tour-titles` displays each title
near the bottom of the frame while the camera drifts through the stop, fading
in and out. `--auto-tour[=N]` plans a tour automatically from the cataloged
objects in the field: prominent objects (from major catalogs and large, bright,
or named regions), up to twelve or the top N, visited in a short round trip
from the whole image and back to a final drift three times as long, each framed
to its size with alternating turns and subtle pan; long moves between targets
pull back along the way. `--tour-hold` sets the seconds at each target and
`--tour-motion` scales turning and panning (0 for none, 2 for twice the
default). To edit a planned tour before rendering, `--plan-tour FILE` writes
the plan (one `--stop` per line, titled with each target's name, plus a
`focus X,Y` line for the distance focus) and exits; edit lines as needed, then
render with `--tour-file FILE`. `--seconds`, `--fps`, and `--size` set the
video geometry (`--size` accepts `720p`, `1080p` [default], `1440p`, `4k`, any
of them with `-portrait` for vertical video or `-image` to match the image
aspect ratio—so `4k-image` renders a 4:3 image at 3840×2880—or `WIDTHxHEIGHT`).
When the image and output frame differ in aspect ratio, the widest view fills
the frame and crops the longer side; `--framing fit` shows the entire image
with black bars instead. Because the far stars barely grow as the camera flies
in, those bars stay nearly fixed. `--crop X,Y,WIDTH,HEIGHT` renders a subregion
of the image; all other image coordinates (`--focus`, stops, and planned tours)
are measured in the cropped image. `--quality high` renders each frame at 2×
resolution and downsamples it, preventing fine detail from shimmering or
stepping as the camera moves at roughly four times the rendering time. Deep
images contain so many faint stars that moving every one individually crowds
the view: `--max-stars N` animates only the N brightest stars, and
`--small-stars` either drops the rest (`drop`, the default) or keeps them on
the distant star field (`field`). Frames are encoded with `ffmpeg` (H.264 via
`libx264` or `libopenh264`, or HEVC via `libx265` with `--codec hevc`, roughly
a fifth smaller at equal quality but slower to encode) in MP4, MOV, or Matroska
based on the `-o` extension, written as PNGs with `--encoder png`, or encoded
with a built-in encoder when built with the `openh264` feature. Cataloged
galaxies left in the starless image by a star remover are lifted onto the far
field, where they stay nearly fixed while the nebula grows past them, and the
nebula behind them is filled from its surroundings. `--keep-galaxies` leaves
them in place. Dust hides stars behind it, so star counts estimate its
transmission, and a patch of the starless image darker than its surroundings
with few stars marks an opaque globule; objects behind the nebula dim when the
camera moves them behind thicker dust. `--dust-opacity` (default 3) adjusts
dust darkness, and `--no-dust` disables this effect.

`--dust-map FILE` gives the dust as an image to use in place of the counted
map: white (1) where the dust is opaque, black (0) where the sky is clear,
grays between, at any size with the image's shape, as PNG, JPEG, TIFF, FITS
or XISF by the file's extension. A given map is taken at its word: where it
lets through 5% of the light or less, about 96% white, nothing behind shows,
so a star seen there flies in front of the nebula, among the field's
foreground stars. The counted map never moves a star; its finest cells see
small dark patches that are not dust.

`--export-dust-map FILE` writes the dust the video uses, the size of the
image and in the same convention, to paint over in an image editor and give
back with `--dust-map`: a 16-bit grayscale PNG or TIFF (`.png`, `.tif`) or a
32-bit float FITS or XISF (`.fits`, `.xisf`). Read back unchanged, it dims
the same; as a given map, its opaque places also bring stars forward, so
paint out any specks the counted map has in clear sky. Without `-o`, the
command prepares the scene, writes the map and stops:

```
seiza parallax-video m45.tif --starless m45-starless.tif --stars m45-stars.tif \
  --export-dust-map m45-dust.xisf
seiza parallax-video m45.tif --starless m45-starless.tif --stars m45-stars.tif \
  --dust-map m45-dust-painted.xisf --output m45.mp4
```

`--plane MASK=PARSECS` puts a region of the image at a distance of its own.
The mask is an image of the image's shape, at any size, white where the
image belongs to the region and black elsewhere, with grays for a soft edge
(PNG, JPEG, TIFF, FITS or XISF). The region's light is lifted off the
starless image onto a plane at that distance, and what lay behind it is
filled in from the light around it, so the first frame is still the
photograph. As the camera moves, a cloud in front of the nebula grows and
slides past it, and a cloud behind it barely moves. Where the region is brighter than what fills in behind it, the plane takes the
light above that; where it is darker, and the plane lies in front of the
nebula, a dark cloud blocks the light behind, and the plane keeps the
transmission fraction for each color. Everything behind the cloud then dims or
brightens as the cloud slides across it, and a star seen where the cloud is
opaque flies in front of it. A plane behind the nebula cannot darken it, and
leaves the darkness where it is. Within a twentieth of the fill either way,
the light belongs to the background. Repeat the option for more planes; where
one lies inside another, the smaller keeps its own light and the larger takes
the rest. A star within 2% of a plane's distance, inside the plane, joins it,
and a label on a plane moves with it. A plane fades as the camera flies through
it, and where the image's edge cuts a plane off, the camera keeps that edge out
of view, as it does for the far star field. Each plane adds one draw pass over
the portion of the frame it covers:

```
seiza parallax-video field.tif --starless field-starless.tif --stars field-stars.tif \
  --plane near-cloud.png=900 --plane far-shell.png=2400 --output field.mp4
```

`--auto-planes` finds planes in the object catalog: nebulae in the field whose
distance was measured, or borrowed from an enclosing object, that lie at least
15% nearer or farther than the nebula. A typical distance for an object's kind
never qualifies, nor does one whose uncertainty range overlaps the nebula's
distance, since it cannot distinguish which lies nearer. Each plane uses the
object's outermost cataloged outline, or else its ellipse, grown until the
image's light levels off. It captures the nebula's light alone: surrounding
darkness is dust, which stays with its cloud. A nebula covering more than a
third of the image acts as the scene's backdrop and stays with the nebula
unless you specify its distance; so does one that spans most of the image or
encloses the nebula. A nebula inside one of these that the catalog places at
the same distance stays with it, and the notes list them.

A dark nebula is the thickest part of a dust cloud, so it moves with that cloud
rather than on its own. Star counts split the dust into clouds, including faint
dust, each at one distance. A cloud that encloses the nebula stays with it
along with its dark nebulae; the notes identify which clouds stay and where
Gaia stars place that dust. A cloud lying at least 15% in front of the nebula
moves as one plane, dark and glowing parts together, at the distance of its
largest dark nebula (measured, borrowed from an enclosing object, or from the
nearest measured cloud). For a cloud with no catalog distance, Seiza estimates
where Gaia stars seen through its thickest part drop off: in front of a cloud
there are as many stars at each distance as over clear sky, and fewer behind
it, which is how published dark-cloud distances are measured. This requires a
few stars in front and a clear drop behind. A cloud covering more than a third
of the image stays with the nebula unless you specify a distance for a dark
nebula inside it. A dark nebula in clear sky gets a plane of its own. The dust
mapped from star counts clears where a dark cloud's plane blocks light itself.
The notes list each plane, its distance, and how that distance was determined.
`--object-distance NAME=PARSECS` overrides an object's catalog distance for the
nebula and for automatic planes; repeat it for additional objects. An automatic
tour frames each target at its own plane's depth: a nearer plane grows sooner,
so the camera flies less far, and the camera cannot fly past the nebula to a
plane behind it, so the lens zooms to make up the rest.

`--export-planes DIR` writes the planes the video uses, automatic ones
included, as masks the size of the image (16-bit PNG), with `planes.txt`
listing each as `MASK=PARSECS`. Paint over a mask, change a distance or drop
a line, then give the list back with `--plane-file DIR/planes.txt` in place
of `--auto-planes`. Without `-o`, the command writes them and stops. With
planes, `--plan-tour` prepares the scene first, so the tour it writes frames
each target at its plane's depth:

```
seiza parallax-video bigq.tif --starless bigq-starless.tif --stars bigq-stars.tif \
  --auto-planes --export-planes bigq-planes --plan-tour bigq-tour.txt
seiza parallax-video bigq.tif --starless bigq-starless.tif --stars bigq-stars.tif \
  --plane-file bigq-planes/planes.txt --tour-file bigq-tour.txt --tour-titles \
  --output bigq.mp4
```

`--debug-layers DIR` writes the background, the leftover star light, every
cut-out star tinted by distance, each depth plane, a dark cloud's dust as
`plane-N-dust.png`, and the dust (white where opaque), for checking a
result.

`--overlay` labels cataloged objects in the field the way Seiza's image
overlays do, with the same colors, names, outlines, and ranking. Each label
sits at the depth of the layer that shows its object—the nebula's plane, a
named star's own distance, or the far field for a lifted galaxy—so it moves
with what it marks. Labels fade in and out rather than popping as they near the
frame's edge, as a star passes the camera, and as smaller objects enter or
leave their share of the view. `--overlay-density` (default 0.6) sets that
threshold. Once the camera is inside an object, its name moves to a "Field
within" line in the corner. `--label 'X,Y:TEXT'` adds a custom label at image
pixel X,Y on the nebula's plane, and `--label 'X,Y,R:TEXT'` draws a circle of
radius R pixels around it as well; repeat for more labels and set their color
with `--label-color '#RRGGBB'`. `--watermark` writes "Rendered with seiza.fyi"
in the bottom-right corner, or `--watermark='TEXT'` for a custom line. Labels,
titles, and the watermark are drawn in Inter, which supports Latin and Greek
letters; unsupported characters are left blank with a warning.

Images can also be overlaid on the video as PNG or TIFF files with transparency
preserved. `--watermark-image FILE` draws an image (such as a logo) in the
watermark corner of every frame, sized to 6% of the frame's shorter side
(`--watermark-size`) and at most a third of its width; when combined with
`--watermark`, it sits just inside the text. `--watermark-corner` moves both to
`top-left`, `top-right`, `bottom-left`, or `bottom-right`, and
`--watermark-opacity` (0.8) sets their opacity. A title card is a custom image,
in any typeface, overlaid on the frame, fitted inside and centered—match the
video frame size (1920×1080, or 1080×1920 for `-portrait`) for sharp lettering.
`--intro-card FILE` displays a card from the first frame and fades it out, and
`--outro-card FILE` fades one in at the end, each for `--card-seconds` (3);
with `--loop`, they cross-fade across the seam so the video still loops. A tour
stop's `card=FILE` displays a card in place of the stop's title while the
camera drifts through that stop, with or without `--tour-titles`; in a tour
file, relative paths resolve from the tour file's folder. A card without
transparency or with a different aspect ratio than the frame is drawn with a
warning, and an unreadable file stops rendering before it begins.

## Image stacking

`seiza stack` calibrates, registers, and incrementally integrates FITS or XISF light
frames onto the reference frame's fixed output grid:

```
seiza stack light-001.fits light-002.fits light-003.fits \
  --output stack.fits --preview stack.png --report stack-report.json

seiza stack lights/*.fits --output stack.fits \
  --bias master-bias.fits --dark master-dark.fits --flat master-flat.fits \
  --reintegrate --max-registration-drift 256 \
  --max-registration-drift-fraction 0.15 --min-overlap 0.60
```

### Defaults and quality options

The defaults aim for the best result from a night of frames; each step can be
changed:

| Option | Default | What it does |
|---|---|---|
| `--reference auto\|first\|expand` | `auto` | `auto` scores every frame on a half-resolution view (star signal over sky noise, which seeing, trailing, haze and twilight all lower) and, among the frames that hold the batch's stars and score near the best, takes the flattest sky. `first` keeps the first frame given. `expand` auto-selects an anchor and grows the canvas to include connected overlapping panels (see below). |
| `--flat PATH --sky-flat-pedestal-adu ADU` | off | Subtract a calibrated same-filter donor flat’s smooth sky imprint from each monochrome light before registration. Supply the remaining electronic pedestal in ADU, or zero after bias/dark subtraction. Works on ordinary and expanded stacks. |
| `--calibration-sessions PATH` | none | Assign different recipes to lights in an ordinary or expanded stack. [Manifest format and examples](../docs/calibration-sessions.md#correcting-detector-illumination-in-a-monochrome-mosaic). |
| `--reference-image PATH` | none | Use a common FITS/XISF reference for separate channel stacks, including `--reintegrate` and `--drizzle`. Sets only the alignment grid and WCS. `--reference auto\|first` selects a light within this channel for normalization and noise weighting. No external-reference pixels are integrated unless its path is also listed as a light. |
| `--max-canvas-megasamples` | `256` | Largest canvas `expand` may grow, in millions of samples (pixels times color channels). A run peaks at about 40 bytes per sample, so the default allows about 10 GB. |
| `--min-overlap` | `0.60`, or `0.05` with `expand` | Expansion requires this fraction of the smaller finite footprint to overlap the growing template. Fixed canvases measure coverage of the reference grid. |
| `--max-rotation DEGREES` | `10` | Largest rotation, from 0 to 180 degrees, a frame may lie from the reference or its meridian flip. `180` admits lights from a camera turned to any angle between sessions onto the reference grid, keeping its WCS and allowing `--drizzle`; matching, residual and scale checks still guard against a false placement. `expand` always admits any rotation and refuses this flag. |
| `--min-normalization-gain`, `--max-normalization-gain` | `0.25`, `4.0` | The normalization gain, anywhere in a frame's map, a frame must stay within. A sub with twice the reference's exposure needs a gain near 0.5 before any filter or sky difference, so projects mixing sub lengths or filter generations may need a wider range, such as `0.05` to `20`; inverse-noise weighting still down-weights noisier frames. |
| `--registration-model similarity\|affine\|quadratic` | `quadratic` | After the similarity match, fit a polynomial to up to 2 000 stars to follow lens distortion. A frame with too few stars keeps its similarity. Under `expand`, each panel's first frame is placed through the lens the panels' overlaps measure (see below). |
| `--normalization none\|global\|local\|local-background` | `local-background`; `global` with `--reference expand` | `local-background` keeps one gain per channel, measured from star photometry, and matches each tile's background to the reference's, so frames whose sky gradients differ leave no seams where coverage changes. `local` also fits a gain per tile. An expanded canvas defaults to `global`; see [Expanding beyond the reference frame](#expanding-beyond-the-reference-frame). |
| `--local-tile-size` | `256` | Tile size for `local` and `local-background`. |
| `--weighting equal\|inverse-noise` | `inverse-noise` | Weight each frame by the inverse of its noise variance relative to the reference, so hazy frames count for less. |
| `--interpolation bilinear\|lanczos3` | `lanczos3` | Lanczos-3 resampling, with PixInsight-style clamping against ringing; sharper, at about twice the resampling cost. |
| `--demosaic vng\|mhc\|bilinear` | `vng` | Bayer frames: VNG preserves each star's color across its profile; MHC gives slightly sharper stars but rings around small ones; bilinear is fastest and softest. All three balance the mosaic's channels first. |
| `--bayer-drizzle` | off | Integrate each Bayer frame's photosites without demosaicing, on the reference grid; pays off on well-dithered data. Not the same as `--drizzle`. |
| `--defects auto\|on\|off` | `auto` | Learn the sensor's hot and dead pixels from up to 16 lights, and repair each in every light before demosaicing and registration: a steady hot pixel has its learned excess subtracted, as a dark would, so a star dithered onto it keeps its core; a dead or flickering pixel takes the median of its same-color neighbors. Because a defect stays fixed while dithering or drift moves the sky, a pixel qualifies only when it stands out in most lights and never when its neighbors rise like a star. `auto` runs only without `--dark`; `on` also runs with a master dark to catch remaining defects. Without repair, hot pixels in uncalibrated lights reach the stack through the first frames (which online rejection cannot reject), and demosaicing turns them into colored dots that registration can mistake for stars. The report records `defect_pixels` and `defect_frames`. |
| `--reintegrate` | off | After stacking, integrate every admitted frame again in three passes with leave-one-out rejection. This removes trails in the first frames, which online rejection cannot revisit, and refits each frame's background against an integration of the best twenty. |
| `--scratch-directory <PATH>` | output's directory | Where `--reintegrate` stores each admitted frame's registered image. Stacking writes it while the frame is in memory, so reintegration reads it back rather than calibrating, demosaicing, and resampling again. It needs 4 bytes per pixel per channel for every admitted frame (about 29 GB for 92 ASI2600MC frames) and deletes the files on completion; frames that do not fit are prepared again on each pass. Ctrl-C or SIGTERM stops at the next frame and deletes scratch files (a second interrupt quits immediately while still cleaning up), exiting with status 130; files left by a hard kill are cleaned up by the next run in the same directory. |
| `--drizzle 1\|2\|3\|4` | off | Drizzle the stack onto a grid this many times finer than the reference, as WBPP's DrizzleIntegration does. Enables `--reintegrate`, whose rejection determines which pixels each frame drops. The output is the drizzled image with the reference WCS scaled to match. Bayer frames drop each photosite into its own color channel without demosaicing. `2` recovers detail in undersampled, well-dithered data. |
| `--drizzle-drop-shrink` | `0.9` mono, `1.0` Bayer | Each drop's side as a fraction of a source pixel. Smaller drops keep more detail and need more dithered frames to fill the grid. |
| `--workers`, `--pipeline-memory-mib` | derived, `4096` | Frames read and prepared at once, and the memory for them; the memory also bounds the bands of rows of every frame `--reintegrate` reads back at once. |
| `--no-gpu`, `--cpu-pass` | off, none | Keep every pass on the CPU and never open the GPU, or keep only the passes named (`defects`, `debayer`, `detection`, `resampling`, `accumulator`, `integration`, comma-separated); otherwise stacking's heavy passes run on the GPU when there is one. `seiza color` accepts the same GPU flags. |
| `--gpu-concurrency`, `--gpu-trace` | `3`, off | Frame calls the GPU takes at once, and printing each GPU call's timings to stderr. |
| `--gpu-memory-mib` | the device's | Device memory to plan the GPU's work in. The live accumulator stays on the CPU when it, the frames on the GPU for it and the frame calls' buffers would need more than three quarters of it. |

On 126 one-shot-color frames of M45 (ASI2600MC, 173 mm, no calibration) the
defaults stacked in 1 min 17 s at 2.7px FWHM with a 0.10px red-blue offset;
the settings before these options gave 3.1px and 0.42px. Adding
`--reintegrate` took 2 min 2 s, and `--drizzle 1` 2 min 39 s at 2.69px FWHM
and an SNR of 356. After WBPP had registered the same frames, PixInsight's
ImageIntegration and DrizzleIntegration took 6 min 54 s and 2 min 41 s for
2.67px and 357. On 62 undersampled H-alpha frames (ASI2600MM, 300 mm),
`--drizzle 2` took 43 s in all and gave 1.78px FWHM in reference pixels;
WBPP's whole run with 2x drizzle took 7 min 5 s for 1.77px. Seiza's times are
from an i5-1340P laptop (4 performance and 8 efficiency cores, 16 threads,
32 GB) in October 2026.

### Stacking on a comet

`--comet` stacks on a comet. Seiza solves the reference frame, works out the
comet's path across it from its orbit, and moves each registered frame by the
comet's motion since the reference frame:

```sh
seiza stack lights/*.fits --output comet.fits --reintegrate \
  --comet "C/2025 A6" --minor-bodies minor-bodies.bin
```

The comet is found by any part of its name in the minor-body catalog
(`minor-bodies.bin` in the catalog directory, or the file `--minor-bodies`
gives).
`--comet-catalogs` gives the star catalog directory for the solve. The frames'
`SITELAT` and `SITELONG` cards give the observing site; `--comet-geocentric`
ignores them. Every frame needs `DATE-OBS` or `DATE-AVG`.

Without an orbit, mark the comet: `--comet-position X,Y` gives the nucleus in
the reference frame, and `--comet-rate X,Y` its motion in pixels an hour.

Each accepted frame's line gives its shift and how far its nucleus then lay
from the reference's, and a `comet fit` line sums them up:

```text
comet fit  39 of 39 nuclei measured: median 0.08px from the reference's, largest 0.22px; steady part -0.06, +0.01px, 90% within 0.12px of it; per 100px moved, +0.02px along the track and +0.02px across
```

A track that runs fast, slow or to one side shows as drift per 100 pixels
moved. A steady part is the coma lying elsewhere in this filter than in the
reference image's. For the filters of one session, stack each with the same
`--reference-image`, so the comet lands on the same pixels in all of them, and
compose them with `seiza color rgb --no-register --normalization none`: the
channels are already aligned, and the percentile scaling would clip the
comet's head. `--expand` cannot be combined with `--comet`.

A comet stack written as FITS records where the comet is: `CMTNUCX` and
`CMTNUCY` give the nucleus, and `CMTPTHX1`, `CMTPTHY1`, `CMTPTHX2` and
`CMTPTHY2` the ends of the line it drew among the stars while the frames were
taken, all in pixels counted from 0. `seiza color rgb --no-register` carries
them into its picture, with a path through all three channels'. A reference
frame that came with no plate solution leaves the stack the one that placed
the comet, so the picture can go on to `seiza color-calibrate`.

### A comet over its star field

A stack on the comet has no stars worth keeping, and a stack on the stars has
a smeared comet. `seiza color comet` joins the good half of each, from linear
stacks of the same frames on the same grid:

```sh
seiza color comet --comet comet.fits --stars stars.fits --output picture.fits
```

StarXTerminator (`rc-astro` on `PATH`, or the path in `SEIZA_RC_ASTRO`)
removes residual stars from the comet stack and extracts the stars from
the star stack. The result is the starless comet plus those stars, still
linear, ready for `seiza color-calibrate` (which measures the stars against
Gaia to set the color of comet and stars alike) and `seiza stretch`. Both the
stars and the comet sit at their reference-frame positions, showing the sky at
that frame's time.

Two regions receive special handling. Within `--head-radius` pixels of the
nucleus, the comet stack's original pixels are kept because star removal can
mistake parts of a coma for stars. Within `--path-radius` of the comet's path
across the star stack, extracted stars are omitted because star removal can
pick up pieces of the smeared comet. They default to 4% and 3% of the longer
side. The nucleus and path come from the comet stack's header cards; `--nucleus`
and `--path` supply them when headers are missing, and `--path-from` adds paths
from other comet stacks.

`--save-comet-starless` and `--save-star-layer` save the two images
StarXTerminator created, and `--comet-starless` and `--star-layer` reuse them
(or outputs from another tool), so a second run needs no license. The star
layer is the star stack minus its starless image.

### Expanding beyond the reference frame

Use `--reference expand` for overlapping mosaic panels or a dithered stack whose
outer edges should be retained:

```sh
seiza stack Ha-panel1/*.fits Ha-panel2/*.fits Ha-panel3/*.fits --reference expand --output Ha-mosaic.fits --reintegrate
```

A planning pass anchors on the clearest frame and connects the others through
shared stars, building a canvas that holds their transformed footprints. Panels can
connect through other panels: the third panel need not overlap the first. Each
frame registers against the footprints of the panels already placed rather than
the whole canvas, so a narrow overlap still finds its stars, and a frame that
starts a new panel is refit against every star it covers so that its far edge
meets its other neighbors. A match must pair more stars than the best of the
transforms searched would pair by chance, which keeps a frame that shares no sky
from joining through a coincidence in a crowded field. Frames are then integrated
on that grid, once each; the planning template contributes no exposure. The
anchor's pixel scale and orientation stay fixed, and its WCS reference pixel moves
when the canvas extends left or upward. Uncovered pixels remain undefined.

A similarity places every frame. With the default `--registration-model
quadratic`, a frame lying mostly within one panel is then warped onto it, which
follows lens distortion across a meridian flip. A panel's first frame cannot be
warped that way, since a quadratic fitted through a narrow overlap would
extrapolate across the rest of the frame; it is taken from the anchor's side of
the pier whenever such a frame connects, and placed through the lens (see
below). Expansion does not feather or blend mosaic seams, or drizzle
(`--drizzle` and `--bayer-drizzle` are refused). Sessions
may differ in rotation, as when the camera comes off between nights, so
expansion admits a frame at any rotation; matching, residual, and scale checks
guard against a false placement, as does requiring a match to pair a share of
the stars it claims to overlap, so the hot pixels that uncalibrated lights of
another target share with the mosaic cannot place them. A frame that cannot join
the connected mosaic, such as one of another target or cloud, is rejected with
the reason, and the
mosaic is built from the rest; expansion fails when nothing joins the
anchor, an input changes or cannot be read, or the canvas would exceed
`--max-canvas-megasamples`. One set of
calibration masters applies to every frame, so lights whose sessions need
different flats are better stacked per session first and their stacks
expanded. The default overlap threshold is 5%; change it with
`--min-overlap`. Panels planned for 10% overlap land short of 10%: on a 2x2
IC 1318 mosaic (6248x4176, 450 mm) planned that way, they overlapped by 0.088
to 0.094, so a 10% threshold kept only the anchor's panel, while 5% joined all
four at a median 0.1 px RMS. The threshold does not guard against chance
matches; the star-pairing, scale and residual checks above do. When lights do not join, a note on stderr and in the report's
`configuration.expansion_planning_notes` reports how many failed to join and
how close matched frames came to the overlap threshold. Expansion bounds each search by
the panels it matches; `--max-registration-drift` and `--max-registration-drift-fraction` are
intended for ordinary fixed-reference stacks.

On a three-panel Rosette mosaic from an ASI6200MM (9576x6388), three
uncalibrated 900 s lights per panel and filter, panels shot months apart with
about 15% overlap, each of H-alpha, O-III and S-II connected all 9 frames into a
canvas of 165 to 167 megapixels in 31 to 44 s on a 16-core desktop, peaking at
6.0 to 6.7 GB. Frames registered to their own panel at 0.05 to 0.09 px RMS,
including those from the other side of the pier, where a similarity alone left
1.2 px, and the panels' first frames met through the lens at 0.08 to 0.15 px.

Lens distortion bends the shared edges of two panels opposite ways, and a
similarity placing a panel's first frame through their overlap fits its middle
and misses its ends: by up to 17 px on that mosaic, so stars there appeared
twice, or, under live rejection, as rings whose cores the first panel's frames
had rejected from the second's. So once every frame has joined, one radial
distortion, two coefficients about an axis that may lie off the sensor's
center, is fitted where the panels' first frames overlap. This shared lens
model assumes one optical train and sensor geometry; combining different
rigs or focal reducers needs separate distortion models. Before fitting, joined
frames are checked for conflicting camera identity, dimensions, binning, pixel
size and focal length. Pixel size and focal length allow 1% rounding tolerance.
A known conflict skips the shared lens fit and keeps the first registration
plan. Missing metadata allows fitting but reports that optical compatibility
could not be verified. Filters and dates do not cause conflicts. Notes appear
on stderr and in `configuration.expansion_planning_notes` in the JSON report.
Matching metadata is a compatibility check, not proof of identical optics.
Where the anchor's
`FOCALLEN` and `XPIXSZ` give the focal length, each panel is placed on the
anchor's tangent plane by a rotation of the camera rather than a similarity,
which a wide mosaic's panels, several degrees apart, need. When the lens
explains what the similarities leave, the canvas is planned again on
undistorted grids: only the anchor and each panel's first frame are read again,
the other frames register by the stars planning kept, and every frame's warp
leads through the lens onto its own pixels. The JSON report's
`configuration.expanded_lens` records the measured axis, coefficients, largest
shift, and the overlaps' residual with and without it; the stack is planned on
similarities alone when no lens is found, as for a single panel. Lens correction
changes the pixel grid, so the original WCS (including SIP distortion) is
omitted; plate-solve the output mosaic to obtain valid astrometry. Without a
lens correction, the anchor WCS is retained with its reference pixel shifted. On the
Rosette mosaic's 215 S-II lights, the lens moved stars up to 63 px about an axis
127 px off center, and the panels' first frames met at 0.12 px RMS through it,
against 11.8 px fitted without it. A night that had sat 2 to 3 px off its
neighbors along both seams then matched the full stack to 0.07 px (95th
percentile, 0.13 px at most), and the rings were gone. A panel's brightness
is measured only on stars that pair star with star across the overlap;
measured where a similarity put them, the O-III panels came out 1.8 and 3.5
times too bright, where pairing star with star shows they differ by under 25%.
When too few stars pair up, a panel keeps its own scale and only its
background is matched, since noise from skies on different nights says nothing
of transparency. On synthetic 3x3 mosaics with 12% overlaps, every corner
landed within 0.11 px of its true position.

`--normalization none` preserves the input intensities; it does not disable
registration or canvas expansion. An expanded canvas defaults to `global`,
which takes each frame's gain from the spread of its sky against the canvas's.
`local-background` takes it from star photometry instead, which scales the
hazier, brighter-sky frames up and their sky gradients with them, while each
frame's background follows the canvas under it, whose panels keep their first
frames' skies. On a 362-frame Seestar S50 mosaic, `local-background` left a
smooth gradient two to three times larger and a background a quarter to a half
more lumpy, for 0.7% less noise; seams were level. Pass
`--normalization local-background` for mosaics whose panels come from nights
of different transparency, where only stars measure it. `local-background`
matches panel brightness through their overlaps from stars: panels differing
only in gain and offset match exactly. A gradient within one panel cannot be told apart from the sky
during the live pass, though, and the canvas does not feather. Uncalibrated lights also carry their
vignetting into every overlap. In a synthetic test, a gradient spanning a third of the sky level across one panel
left steps of about a tenth of it, and shifted the panel beyond by about half of
it.

`--reintegrate --match-mosaic-backgrounds` matches those steps under either
normalization. Matching is off by default; enable it for calibrated panels
with matching photometric gains. Uncorrected vignetting can be mistaken for
background gradients. It fits one
additive plane per panel through every overlap at once and tapers what the
planes leave across each overlap, so panels from nights with different sky
gradients meet level; see
[registered mosaic backgrounds](../docs/design/mosaic-backgrounds.md). In
a synthetic test of two panels whose skies sloped opposite ways, the step
fell from 4.1 ADU to 0.1 to 0.5, under noise of 0.7 ADU a pixel. A gradient every panel shares is not removed, and
neither is curvature within a panel, such as vignetting left by a missing
flat: for those, stack each panel on its own, flatten each panel stack with
`seiza background` (see [Background extraction](#background-extraction)),
and expand the flattened panel stacks into the mosaic. `--normalization none`
turns panel matching off with the rest.

`--reintegrate` uses the same expanded canvas and recorded transforms.
Planning reads every frame before the integration pass. Each frame being
registered and the reintegration scratch, four bytes per sample per frame, both
span the full canvas. A saved stack context keeps the panels, with the stars planning
matched each by (its first frame's), and the lens planning measured, so a
frame added after reopening registers exactly as it would have before saving.

For S/H/O, plan the canvas with a filter covering the desired field, save it,
and reuse it for the other filters:

```sh
seiza stack ha/*.fits --reference expand --save-canvas common.seiza-stack --output ha.fits
seiza stack oiii/*.fits --reference-canvas common.seiza-stack --output oiii.fits
seiza stack sii/*.fits --reference-canvas common.seiza-stack --output sii.fits
```

Supply each filter's own calibration masters on its command. The saved canvas
keeps the panel geometry, dimensions and WCS (when available), while each run
builds its normalization reference from its own calibrated lights. No pixels
from the saved stack contribute to another filter. `--save-canvas` writes a
stack context after the lights have been accepted; it can also be reopened by
the Python and C APIs.

The reused canvas does not grow: samples outside it are cropped and uncovered
areas remain empty. Choose a planning set covering the full desired footprint;
for a union spanning different filters, use `--joint-canvas` as described below. All runs must use the same bin factor.
Independent `--reference expand` runs still choose their own grids.
`--reference-image` remains the separate fixed-image alignment option.

Raw calibration sequences can be integrated into reusable masters first:

```
seiza master bias bias/*.fits --output master-bias.fits --report master-bias.json
seiza master dark dark/*.fits --bias master-bias.fits \
  --output master-dark.fits --report master-dark.json
seiza master dark flat-darks/*.fits --output master-dark-flat.fits
seiza master flat flats/*.fits --bias master-bias.fits \
  --dark-flat master-dark-flat.fits --output master-flat.fits \
  --report master-flat.json
```

Standalone flat integration also offers opt-in master defect suppression:

```sh
seiza master flat flats/*.fits --star-mask --defect-suppression \
  --defect-mask master-flat-defects.fits --output master-flat.fits \
  --report master-flat.json
```

`--defect-suppression` uses the same conservative core defaults as the
calibration-library flat recipes (16 sigma below/above the same-plane local
median). It runs after integration, independently of temporal rejection and
star masking. Without this flag, master pixels retain the existing behavior.
Both flags are flat-only; `--defect-mask` requires `--defect-suppression` and a
FITS output filename. FITS and XISF inputs are supported. Omit calibration
arguments to deliberately evaluate uncalibrated normalized flats.

Console output and JSON `defect_pixels_replaced` report corrected samples,
including zero when disabled or when nothing qualifies. JSON
`configuration.defect_suppression` is `null` when disabled, otherwise it records
`low_sigma` and `high_sigma`. These corrections are separate from
`rejected_samples`, `masked_samples`, and `fallback_pixels`. A corrected master
sample is not proof of a defective sensor pixel: spatial filtering can also
remove genuine response variation or residual artifacts.

The optional single-channel mask uses 0 for unchanged coordinates and 1 where
any channel changed. For mono/CFA flats its sum equals `defect_pixels_replaced`;
for RGB, that statistic counts channel samples while the mask counts coordinates.
It shares the master's dimensions and row order. The mask is derived from actual
writes by the existing filter, without repeating detection. Only mask requests
allocate a pre-correction snapshot, reused as the mask buffer; normal builds incur no
additional image passes or allocations. Each FITS output is published atomically
after successful integration; master, mask and report publication is not a
multi-file transaction. JSON `defect_mask` records its path and SHA-256 identity.

Per-frame spatial replacement is available as a separate experimental option:

```sh
seiza master flat flats/*.fits --experimental-spatial-replacement \
  --spatial-sigma 6 --star-mask --defect-suppression \
  --output master-flat.fits --report master-flat.json
```

This flat-only option is off by default. It applies the evaluated positive-only
5×5 median/MAD filter **after calibration, before star masking and normalization**.
The conservative default is 10 sigma; specify `--spatial-sigma 6` for the more
aggressive evaluated variant. `--spatial-minimum-relative-excess` defaults to
0.01 (one percent) and `--spatial-noise-floor-adu` defaults to 1 calibrated ADU.
Threshold overrides require `--experimental-spatial-replacement`. Neighborhoods
stay within each channel/CFA phase; negative impulses are left unchanged.
Raw saturation footprints are captured before calibration/replacement so a
modified saturated core cannot hide a broad footprint from star masking.

Console output and JSON `experimental_flat_samples_replaced` count replacements
across input channel samples, separately from `defect_pixels_replaced` on the
finished master and temporal rejection. JSON
`configuration.experimental_flat_preprocessing` is `null` when disabled and
otherwise records effective `sigma`, `minimum_relative_excess` and
`noise_floor_adu`. Existing `--defect-mask` still describes only corrections to
the finished master. Inputs are processed in memory; originals are never changed.

The measured gains were very small, and genuine sensor response can be removed.
The default integration pipeline is unchanged. The standalone harness in
`examples/flat_defect_evaluation.rs` shares the core filter for reproducible
experiments. See [the evaluation report](../docs/flat-defect-evaluation.md) for
the measurements and limits.

Bias construction uses a two-pass, leave-one-out sigma-clipped mean. Dark
construction uses temporal median/MAD rejection for three or more accepted
frames, preserving steady hot pixels and glow while rejecting minority pixel
states. Prepared frames stay in RAM when the set fits safely; otherwise it
reads bounded source tiles without a full-set scratch file. A dark
pixel with no retained samples falls back to its temporal median; the report
counts these fallback pixels. Two-input dark sets are averaged without rejection.
Flat construction calibrates and normalizes each input once, then uses a
scratch-backed temporal median/MAD sigma-clipped mean. This improves rejection
of moving stars that overlap a sensor pixel in multiple sky flats without aligning the
stars or smoothing the sensor response. Two-frame sets are averaged without
rejection, regardless of master kind. More frames and enough star motion are
needed to distinguish stars from persistent flat response. Faint halos can
remain in small or noisy sets even with a clean majority; saturated or other
contamination present in most inputs can be retained more strongly.

Flat scratch storage uses OS temp and needs about four bytes per input sample;
tile memory is bounded at 64 MiB in addition to the image and master buffers.
The temporary file is removed after completion, cancellation, or failure.
Dimensions, channels, CFA layout, and available camera,
binning, gain, offset, temperature, filter, and dark-exposure metadata are
checked before incompatible frames can be mixed. The completion message and
JSON `configuration` report the actual integration and rejection method. The
`rereads_inputs` field describes source pixel reads during integration (not
the separate SHA-256 provenance pass): false for flats, true for bias/dark.
An all-rejected flat pixel falls back to its temporal median; bias/dark pixels
use the unclipped mean. Both the report and warning identify that fallback.
The report's `inputs` contains only the combined frames with their own sample
counts; `skipped_inputs` retains the identity and reason for every excluded
frame, so a metadata mismatch cannot shift another frame's statistics.

Calibration, registration, normalization, online delta-sigma rejection, and
integration all operate on linear `f32` samples. `--preview` is an optional
display-only stretch and never feeds pixels back into the stack. Incoming
frames are admitted atomically: incompatible images, weak registrations,
excess transform drift, low overlap, or implausible normalization leave the
existing additive stack unchanged. The optional `--report` JSON records
file identities (SHA-256 in rich mode), the complete
configuration, and the ordered accepted/rejected disposition ledger. Without
`--reference-image`, the reference light is integrated, so it counts toward `accepted_frames` but has
no entry in the per-frame `frames` ledger; that ledger lists only the frames
pushed after it, with each one's weight when frames are weighted. FITS and report outputs are
published atomically after they are complete.

To align separate filter channels to the same image, use the same reference
for each run:

```sh
seiza stack red/*.fits --reference-image common.fits --output red.fits
seiza stack green/*.fits --reference-image common.fits --output green.fits --reintegrate
seiza stack blue/*.fits --reference-image common.fits --output blue.fits --reintegrate
```

The common reference is demosaiced if needed, but the lights' bias, dark, and
flat are not applied to it; supply a calibrated reference when needed. Its
prepared channel count must match the lights (mono for separate mono filters,
RGB for RGB or Bayer lights), so mono filter lights cannot align to an RGB
image, nor one-shot-color lights to a mono luminance master. Its pixel scale
must match the lights' to within 4%, so 2x2-binned lights cannot align to an
unbinned image. Normalization and noise weighting use a
calibrated light from the current channel, selected by `--reference auto`
(the default) or `--reference first`. With `--reference auto`, if the chosen
light does not align to the shared image, the next-best lights are tried in
turn, up to five in all. With `--reference first`, a first light that does
not align stops the run; list another light first to use it instead. The shared image supplies geometry only,
so default normalization remains enabled without matching different filters
to one brightness scale. Only listed lights count toward the stack.
With this option, the report's `reference_integrated` is false
and `frames` contains every listed light, even when the reference is one of
them. The alignment image retains its file identity in `reference` (SHA-256 in rich mode), and
`normalization_reference` identifies the selected channel light.

Mono inputs produce a one-plane linear FITS stack. Three-plane FITS/XISF inputs
remain RGB, while raw one-shot-color frames with `BAYERPAT` are calibrated in
their native CFA sampling before demosaicing. Star detection uses a temporary
luminance view, but registration is applied to all three channels and
normalization is estimated per channel. The output is an unstretched
three-plane `float32` RGB FITS; `--preview` writes an RGB display stretch.

The registration search is explicitly bounded at the center of the reference
frame. Its effective default is whichever is larger: 256 pixels or 15% of the
reference frame's larger dimension. Configure those components with
`--max-registration-drift` and `--max-registration-drift-fraction`. Increase
either for a sequence with larger dithers or crop-origin offsets; lower values
make the expected motion constraint tighter. Set the fractional component to
zero when a strict pixel-only limit is desired. Light frames may have different
dimensions: valid samples are mapped onto the reference frame's fixed grid, pixels
outside a source crop remain masked, and `--min-overlap` controls how much
usable overlap is required for admission.

Meridian-flipped frames are handled automatically. The default 10-degree
rotation gate measures deviation from the nearer of the reference orientation
and its 180-degree counterpart, so a measured transform of 179.3 degrees has a
0.7-degree admission deviation. The complete measured transform—not a header
flag—is then used to rotate and resample the incoming pixels onto the reference
grid before normalization and integration. Accepted-frame diagnostics and the
JSON report retain the full measured rotation.

`--flat` accepts an integrated master flat in the light frame's raw sampling.
For legacy masters, `--bias` removes the flat's pedestal before normalization.
Masters built by `seiza master` carry FITS calibration-state headers, so a
bias-subtracted dark or calibrated flat is not subtracted twice. They also
record `IMAGETYP` as `MASTER BIAS`, `MASTER DARK` or `MASTER FLAT`, so software
that sorts frames by `IMAGETYP`, such as PixInsight and PSF Guard, files them
as calibration masters. A master from flat-darks is a `MASTER DARK`. Each light is
checked against what the masters' headers record: gain, offset, binning, the
dark's sensor temperature (`CCD-TEMP` or `SET-TEMP`) and the flat's filter and
optics. A master dark that records no temperature is used with a warning.
Use `--flat master-flat.fits --allow-flat-gain-offset-mismatch` to allow a
flat shot at a different gain or offset, provided it was calibrated with
matching flat-darks and records `DARKSUB=T`. The default still rejects these
mismatches. The flag does not relax bias/dark matching or any other flat checks.

Telescope names (`TELESCOP`) are free text from the capture software's
equipment profile. They match ignoring case, with each run of spaces,
underscores, `?` and non-ASCII characters read as one space, so a flat
recording `William?Optics Pleiades?111` (the profile name's non-ASCII spaces
as the FITS header wrote them) matches lights recording `William Optics
Pleiades 111`. When the profile was renamed between the lights and the flats,
`--allow-flat-telescope-mismatch` accepts a flat with another telescope name;
use it only when the flat was shot through the same optics. Focal length,
filter and rotator checks still apply, and the report records it under
`calibration.allow_flat_telescope_mismatch`. In Python, set
`MatchTolerances(allow_flat_telescope_mismatch=True)`.

`seiza stack` refuses a master flat whose rotator angle differs from a
light's by more than 2 degrees. When the flats or the lights recorded a
placeholder instead of a rotator reading, such as the 0 N.I.N.A. records when
it has none, the refusal is wrong. Two options handle it:

- `--light-rotation unknown` skips the angle check, so a flat at any angle is
  accepted, including one taken at a genuinely different angle. Use it only
  when an angle is a placeholder.
- `--light-rotation DEGREES` compares every light at that one angle, such as a
  plate-solved position angle, instead of the angle each light recorded.

Other flat checks still apply. Both options also apply to the flats of
`--joint-canvas` groups, and the stack report records the option under
`calibration.light_rotation`. In Python, set
`MatchTolerances(light_rotation="unknown")`.

Planar RGB flats are normalized independently per channel. CFA flats remain
one-channel and are applied before debayering. See the
[stacking design](https://github.com/theatrus/seiza/blob/main/docs/design/image-stacking.md)
for the live API, rejection semantics, and PSF Guard integration boundary.

### Display narrowband balance and RGB stars

Prepare aligned display samples in [0, 1] before these operations. For
balance, store the physical planes as H-alpha/OIII/SII, independent of the
final palette. For HOO, duplicate OIII into the third plane and pass `--hoo`.

```sh
seiza color balance --input physical-display.fits --output balanced.fits \
  --report balance.json --shadow-protection 1 --oiii-boost 1 --sii-boost 1
seiza color screen-stars --nebula starless-nebula.fits \
  --original-rgb rgb-display.fits --starless-rgb rgb-starless-display.fits \
  --output combined.fits
```

Balance protects each background and uses H-alpha as its reference. A flat,
noise-dominated, or insufficiently sampled channel remains unchanged, with a
reason in the JSON report. This is an aesthetic display operation, unsuitable
for photometry or continuum fitting. These commands write `SEIZATRF='DISPLAY'`.

`screen-stars` does not run a star-removal tool. Supply aligned original and
starless RGB with the same linked display transfer already applied. It derives
a screen-compatible RGB stars layer and screens it onto the nebula. Negative
extraction noise is suppressed for display; missing coverage masks the whole
output pixel. Source paths and output paths must be distinct.

### Subtract continuum from linear narrowband images

Register the mono narrowband and broadband references onto the same grid.
Keep stars in each input. Correct backgrounds consistently, then fit and
subtract **before** stretching, display balance, star removal or LRGB blending.
This command does not register or normalize inputs.

```sh
seiza color continuum --narrowband ha-linear.fits --reference red-linear.fits \
  --saturation 65535 --assume-linear --output ha-emission.fits \
  --report continuum.json --save-plan continuum-plan.json
seiza color continuum --narrowband ha-linear.fits --reference red-linear.fits \
  --saturation 65535 --assume-linear --plan continuum-plan.json \
  --output ha-emission-reused.fits
```

Declare physical saturation in each image's sample units: use `1` for unit-scaled
samples, or the known sensor saturation on an ADU scale. `--reference-saturation`
accepts one comma-separated value per reference when their scales differ.
The observed maximum is not a saturation estimate. `SEIZATRF=LINEAR` inputs
need no `--assume-linear`; that flag permits only untagged inputs. DISPLAY or
unknown transfer tags are always refused. FITS and XISF are supported through
the shared image reader/writer.

Supply one to three repeated `--reference` paths (or one path list). Their
order defines coefficient order. Automatic fitting detects common isolated
stars, rejects saturation, low SNR, PSF and registration mismatches, and checks
held-out residuals. A skipped fit writes `--report` with `status=skipped` and a
reason, exits unsuccessfully, and writes no new image or plan. It never silently
returns the original image. Existing files remain untouched on a skipped fit.
Inspect the JSON diagnostics before accepting a subtraction.

For a manual model, pass `--coefficients 0.35` or a comma-separated list instead
of `--plan`. The values must be nonnegative and match reference order. For
premeasured stars, `--stars stars.json` accepts the core's `ContinuumStar` array.
`--positions positions.json` supplies `[x,y]` locations instead of detection.
`--fit-options options.json` and `--photometry-options apertures.json` override
the core defaults. Omit `--output` and supply `--report` or `--save-plan` for
fit-only use. Plans record content fingerprints and declared saturation;
changed files, scales, reference order or processing versions are refused.

Output preserves signed linear samples and missing coverage, carries
`SEIZATRF=LINEAR` and `SEIZACON=EMISSION-RESIDUAL`, and is replaced atomically.
It is not pure line flux: broadband filters can transmit emission themselves.
No clipping, pedestal, filter-throughput correction or LRGB blending is applied.
See [the fit contract and defaults](../seiza-stacking/README.md#continuum-fitting-and-signed-residuals).

### Channel stacks from a color camera's stack

`seiza color bands` turns a linear one-shot-color stack into mono channel
stacks, which `seiza color rgb` and `seiza color narrowband` then compose:

```
seiza color bands --input osc.fits --output r.fits g.fits b.fits

seiza color bands --input osc.fits --lines ha,oiii \
  --output ha.fits oiii.fits --report lines.json

seiza color bands --input osc.fits --lines ha,oiii \
  --response 1,0.11,0.07 --response 0.045,1,0.63 --output ha.fits oiii.fits
```

Without `--lines` the three planes become red, green and blue. With it, the
lines a dual-band filter passes (`ha`, `oiii`, `sii`) are separated by the
sensor's response to each, weighted by each plane's noise. The responses are
those of a Sony IMX571 color sensor unless `--response red,green,blue` is
given once per line. `--noise` and `--sky` take the planes' noise and sky
levels, which are otherwise measured from the stack. Each output keeps the
stack's WCS and observation headers, with `FILTER` set to its channel, and
drops the Bayer headers. See
[the design](../docs/design/dual-band-extraction.md).

### Color composition

`seiza color` consumes mono `float32` FITS stacks. It can emit an RGB
FITS, a quick-look PNG, or both:

```
seiza color rgb --red r.fits --green g.fits --blue b.fits \
  --output rgb.fits --preview rgb.png

seiza color lrgb --luminance l.fits --red r.fits --green g.fits --blue b.fits \
  --luminance-weight 1.0 --output lrgb.fits --preview lrgb.png

seiza color lrgb --luminance l.fits --red r.fits --green g.fits --blue b.fits \
  --luminance-mode super --output super-lrgb.fits --preview super-lrgb.png

seiza color narrowband --ha ha.fits --oiii oiii.fits --sii sii.fits \
  --palette sho --output sho.fits --preview sho.png

seiza color narrowband --ha ha.fits --oiii oiii.fits \
  --palette foraxx-hoo --preview foraxx-hoo.png
```

Direct palettes are `sho`, `soh`, `hso`, `hos`, `osh`, `ohs`, and `hoo`.
Dynamic palettes are `foraxx-sho` and `foraxx-hoo`. The default independent
0.1%/99.5% percentile scaling is intended for fast visual matching; use
`--normalization none` for masters whose backgrounds and scales are already
matched. Foraxx additionally requires those unnormalized samples to lie in
`[0, 1]`; keep the default percentile mode for sensor-unit masters. Foraxx
working channels use a median/MAD midtones transfer; tune it with
`--foraxx-target-median` and `--foraxx-shadows-clip`. Foraxx computes its
blend factors from single pixels, so OIII noise shows as speckle in the mixed
channels. `--foraxx-mask-smoothing <pixels>` blurs the factors with a Gaussian
of that standard deviation, up to 64, before they mix the channels. The
default, 0, applies no blur.

LRGB defaults to linear luminance replacement. `--luminance-mode super`
instead sets the target luminance to `L + R + G + B` after normalization while
preserving RGB chromaticity. Its linear output may exceed one.
`--luminance-weight` applies only to replacement mode. `color rgb` accepts the
same flag: `--luminance-mode super` scales the triplet to a synthetic
`R + G + B` luminance with no luminance stack, marked `SEIZACLR='SUPER-RGB'`.

Linear RGB/LRGB, super-LRGB, super-RGB, and direct-palette FITS files carry
`SEIZATRF='LINEAR'`.
Foraxx follows its published stretched-channel formula and carries
`SEIZATRF='DISPLAY'`; previews therefore do not pretend it is a linear stack.
Input dimensions and path roles are validated, and WCS comes from the command's
reference channel. See the [color-composition
design](https://github.com/theatrus/seiza/blob/main/docs/design/color-composition.md).

By default, non-reference filter stacks are star-registered and resampled onto
L for LRGB, R for RGB, or H-alpha for narrowband. The command reports matched
stars, RMS, drift, and rotation, rejects RMS above 2 pixels, and uses the normal
256-pixel-or-15% drift bound. Configure those gates with
`--max-registration-rms`, `--max-registration-drift`, and
`--max-registration-drift-fraction`; use `--no-register` for masters already
registered to the same reference.

Star detection and resampling run on the GPU when there is one. `seiza color`
accepts the same GPU flags as `seiza stack`: `--no-gpu` keeps every pass on
the CPU and never opens the GPU, and `--cpu-pass detection,resampling`,
`--gpu-concurrency`, `--gpu-memory-mib` and `--gpu-trace` work as they do for
stacking.

### Distributed stacking

`seiza pipeline run` stacks a channel as partial stacks, one per session,
into a store, then combines them. Every session aligns to one reference
image and is normalized and weighted against one reference light,
calibrated by its own masters, so the partial stacks combine into what one
stack of every light gives, apart from rejection, which runs within each
session. See [distributed stacking](../docs/design/distributed-stacking.md).

```sh
seiza pipeline run ngc7000-ha.json --store ~/stacks/store --output ngc7000-ha.fits
```

The plan specifies the reference, the sessions, and the stacking options; each
`calibration` accepts the session fields of the calibration-session planner
(`bias`, `dark`, `flat`, `dark_exposure_seconds`, `pedestal`,
`normalized_full_scale`, `tolerances`), and `stack` accepts the stacking
options. `reintegration` reruns each session with leave-one-out rejection:

```json
{"reference": {"image": "night1/L_001.fits", "light": "night1/L_001.fits",
               "calibration": {"bias": "night1/bias.fits", "flat": "night1/flat.fits"}},
 "sessions": [
   {"lights": ["night1/L_001.fits", "night1/L_002.fits"],
    "calibration": {"bias": "night1/bias.fits", "flat": "night1/flat.fits"}},
   {"lights": ["night2/L_001.fits", "night2/L_002.fits"],
    "calibration": {"bias": "night2/bias.fits", "flat": "night2/flat.fits"}}],
 "options": {"reintegration": {}, "contributor": "me"}}
```

Each step's output is stored under a key computed from the files it reads,
by their contents, and its options, so running the plan again does only what
is missing: a night added to the plan is the only one stacked, and the
channel is combined again from the stored partial stacks. With
`"keep_context": true` in `options`, each session's live-stack context is
stored too, and a session that gains lights, such as tonight's while it is
still being shot, is extended from it rather than stacked again. Every stack file
opens in any viewer as an ordinary stack, with `WEIGHT`, `COVER`, `REJECT`
and `VARIANCE` images after it. `seiza pipeline show FILE` prints its identity
cards, and `seiza pipeline combine A.fits B.fits --output tile.fits` combines
stack files made elsewhere on the same grid.

## Persistent worker

Applications performing repeated solves can keep a catalog and blind index
open behind a newline-delimited JSON-RPC 2.0 process:

```
seiza worker --data data --index data
```

The same protocol can adapt local image paths to a queued `seiza-server`
(self-hosted, or the hosted instance at [seiza.fyi](https://seiza.fyi)):

```
seiza worker --server http://solver-host:8080
```

Remote mode defaults to a compact grayscale PNG upload. Use
`--server-upload fits` to stream the original FITS file and preserve headers,
or `--server-timeout SECONDS` to change the default five-minute deadline.
Bearer authentication uses `--server-token` or `SEIZA_SERVER_TOKEN`. See the
[versioned wire contract](https://github.com/theatrus/seiza/blob/main/docs/design/worker-protocol.md)
for request and response details.

## Threads

`seiza` uses every core. To leave some for other work, cap it with
`RAYON_NUM_THREADS`:

```
RAYON_NUM_THREADS=4 seiza stack lights/*.fits --output stack.fits --reintegrate
```

The cap sizes the pool that does the parallel part of detection, solving,
stacking, reintegration and master building. Stacking and reintegration
also prepare a few frames at once on threads of their own, whose serial
steps run beside that pool. Unless `--workers` says otherwise, stacking uses
half as many of them as the cap, and at most six.

## Use with N.I.N.A.

seiza speaks ASTAP's CLI contract: set N.I.N.A.'s plate solver to ASTAP
and point the ASTAP path at the seiza binary (a copy named `astap.exe`
also works). On Windows, use the **Seiza Catalog Setup** Start-menu shortcut
installed by the MSI; on every platform, `seiza setup` installs a usable
selection into a directory ASTAP mode discovers automatically. For a manual
layout, run `seiza download-data prebuilt --output <directory>` and point
`SEIZA_CATALOG_DIR` at that directory. Advanced `SEIZA_STAR_DATA` and
`SEIZA_BLIND_INDEX` file-or-directory overrides remain available. Hinted and
blind-slot solving both work; see the
[ASTAP-compatible mode design](https://github.com/theatrus/seiza/blob/main/docs/design/astap-mode.md).

## Use with Siril

seiza also speaks astrometry.net's `solve-field` CLI contract, and answers
Siril's Windows `bin/bash` launch wrapper itself (no cygwin needed). Run
`seiza install-solve-field --dir <dir>`, point Siril's astrometry.net
directory preference at that directory, and Siril's normal astrometry.net
solving works unchanged, including SIP distortion orders. Catalogs resolve
the same way as ASTAP mode. Siril reports PSF amplitudes rather than photometric
flux, so seiza automatically re-measures star flux from the source image
next to the star table when present — see the
[solve-field mode design](https://github.com/theatrus/seiza/blob/main/docs/design/solve-field-mode.md)
for details.

## Datasets

The quickest route is the prebuilt, SHA-256-verified set hosted at
downloads.seiza.fyi (Tycho-2 and Gaia solver tiles, the blind index, the
unified object catalog, minor bodies, the
Tycho/Bright Star/GCVS/WDS/IAU identifier sidecar, and a nightly-refreshed
transient list):

```
# Running this by itself prints the recommended prebuilt and setup routes:
seiza download-data

seiza download-data prebuilt --output data
seiza download-data prebuilt --output data --file objects.bin --file transients.bin
# The optional ~9 GB Gaia G≤20 catalog is explicit; pair it with the blind index
# for deep blind solving.
seiza download-data prebuilt --output data \
  --file stars-deep-gaia20.bin --file blind-gaia16.idx
# The optional Gaia photometry catalog for color calibration is explicit too.
seiza download-data prebuilt --output data --file stars-gaia-photometry.bin
# So is the Gaia XP spectra catalog for spectral color calibration.
seiza download-data prebuilt --output data --file stars-gaia-spectra.bin
# So are distances to deep-sky objects (or: seiza setup --object-distances).
seiza download-data prebuilt --output data --file object-distances.bin
```

The other `download-data` subcommands acquire upstream source material for
custom catalog builds; they are not required for normal Seiza use.

Historical satellite elements use the same resolver as applications: a nearby
entry in the durable cache first, then the rolling Seiza mirror, with IAU
SatChecker as the on-demand fallback. Operators can prewarm one or more epochs
without teaching an application which provider to call:

```
seiza download-data satellite-history \
  --epoch 2025-10-17T12:00:00Z 2025-10-18T12:00:00Z \
  --cache /var/lib/seiza/satellite-mirror/cache
```

`seiza build-data satellite-manifest` converts that cache into a validated,
content-addressed publication tree. The complete cron, S3 publication order,
backfill, retention, and public verification procedure is in the
[satellite mirror runbook](https://github.com/theatrus/seiza/blob/main/docs/SATELLITE_MIRROR.md).
The mirror publisher uses `--origin` so its scheduled bucket is fetched from
IAU SatChecker rather than resolved from the mirror it is updating.

For an interactive selection, run `seiza setup`. This is also the command
offered by the Windows installer. It presents lightweight, Gaia, deep-blind,
optional G≤20, and every-catalog presets, then delegates to the same verified
prebuilt downloader. Every preset includes object search, Solar System objects,
and active transients. It then offers the learned noise model that
`seiza model denoise` runs, which it installs only when asked (`--noise-model`
when unattended).

The downloader reads one standard bundle from `/data/v4/manifest.json` and
caches its immutable, content-addressed files by SHA-256 before copying the
requested selection into the same flat local output directory. The shared
platform cache can be overridden with `SEIZA_CACHE_DIR`. The optional G≤20
catalog is hosted alongside the bundle but is never included in a bare
`download-data prebuilt`; name it with `--file` or choose the relevant setup
preset. It never combines catalogs from different hosted bundle versions.
Previously released `/data/` and `/data/v2/` paths remain frozen for classic
v1 and v0.4.1/v0.5 readers. The historical `/data/v3/` probe used by v0.4.0
remains reserved and may be absent; those readers retain their existing
fallback behavior.

Library integrations can use `seiza-download` directly for async, automatic
cache management. The raw catalog commands below are implemented by the
separate `seiza-sources` crate so applications do not inherit Gaia/VizieR/MPC
source-acquisition behavior.

Building from primary sources stays supported for custom depths, epochs,
or tile granularity — note the Gaia TAP download alone can take many
hours:

```
seiza download-data tycho2 --output raw/tycho2
seiza download-data star-identifiers --output raw/star-identifiers
seiza build-data tycho2 --input raw/tycho2 --output stars-lite.bin \
  --identifier-index stars-lite.ids.bin \
  --identifier-sources raw/star-identifiers

seiza download-data gaia --output raw/gaia        # Gaia DR3 via TAP, resumable
seiza build-data gaia --input raw/gaia --output stars-gaia.bin

seiza download-data objects --output raw/objects
seiza download-data curation --output raw/curation --commit <git-sha>
seiza build-data objects --input raw/objects --output objects.bin \
  --curation-dir raw/curation \
  --source-manifest objects.sources.json
seiza download-data transients --output raw/transients
seiza build-data transients --input raw/transients --output transients.bin
seiza download-data mpc --output raw/minor-bodies
seiza build-data minor-bodies --input raw/minor-bodies --output minor-bodies.bin
seiza download-data object-distances --output raw/distances   # resumable
seiza build-data object-distances --input raw/distances \
  --objects objects.bin --output object-distances.bin
```

`build-data object-distances` keys distances to the stable IDs in the
`objects.bin` it is given, so rebuild it whenever the object catalog changes.
When several sources measure an object, the first in this order wins: Hunt &
Reffert 2024 (clusters, Gaia DR3), Cosmicflows-4 (galaxies), Chornay & Walton
2021 and Gonzalez-Santamaria et al. 2021 (planetary nebulae), Foster & Brunt
2015 (HII regions), Ranasinghe & Leahy 2023 (supernova remnants), Zucker et
al. 2020 (named molecular clouds), the parallax of the star lighting a van den
Bergh nebula, Harris 1997 (globular clusters), SIMBAD's distance
measurements, Stanghellini & Haywood 2010 (planetary nebulae), Hilton & Lahulla 1995 (Lynds clouds), the WISE HII region catalog (kinematic),
and last the redshift of a galaxy (H0 = 75 km/s/Mpc, as Cosmicflows-4 uses).

The optional curation directory is a pinned local checkout; the builder never
fetches it. Its `curation.json` records repository, commit, and schema version.
Each `objects/<id>.toml` file owns the corrections, relations, selections,
exceptional outline remappings, notes, and structured evidence for one
canonical target. Normally named OpenNGC outlines are associated directly
during upstream ingestion and do not require curation documents. The optional
source manifest records the output hash and size, metadata coverage counts,
source URLs, curation revision, and hashes of every raw catalog and curation
file used.
The optional identifier sidecar provides memory-mapped exact TYC/HIP/HR/HD/
SAO/FK5 lookup plus exact and prefix search over IAU proper names,
Bayer/Flamsteed names, GCVS variables, and WDS double-star designations. It
does not change the solver's compact star tile file.

To publish new transient and Solar-system data without rebuilding the object or
star catalogs, put only the replacement `transients.bin` and
`minor-bodies.bin` in a directory and roll forward each complete manifest:

```shell
seiza build-data manifest --dir next-dynamic \
  --base-manifest current-v2.json \
  --version catalog-bundle-v2-YYYY-MM-DD --output next-v2.json
seiza build-data manifest --dir next-dynamic \
  --base-manifest current-v4.json \
  --version catalog-bundle-v4-YYYY-MM-DD --output next-v4.json \
  --artifact-dir next-v4-artifacts
```

The v2 output retains flat keys for released v3-object readers. The v4 output
uses content-addressed artifact keys and stages both uncompressed and
maximum-compression zstd artifacts in one upload-ready tree. The manifest
retains the uncompressed artifact for old v4 readers; new readers
stream-decompress into the normal uncompressed mmap cache. Both commands
require the resulting bundle to contain every required catalog.

Normal catalog opens do not perform exhaustive validation. Validate any seiza
star tile, identifier sidecar, blind index, object catalog, or minor-body
catalog explicitly when required; the file format is auto-detected:

```
seiza catalog validate --data stars-lite.ids.bin
seiza catalog validate --data stars-lite.bin
seiza catalog validate --data objects.bin
```

FITS and XISF files are read natively through
[seiza-fits](https://crates.io/crates/seiza-fits) and
[`seiza-xisf`](../seiza-xisf/README.md). Both provide typed linear pixels, an
automatic MTF stretch for u8 detection and previews, a linear normalized
representation for f32 detection, and RA/DEC hints from FITS-compatible
metadata. PNG, JPEG, and TIFF continue to use the Rust `image` decoders.
Commands that save linear images write FITS by default and monolithic
`Float32` XISF when the output path ends in `.xisf`.

### Parameterized display stretching

`seiza stretch` applies an explicit reusable `seiza-stretch` model to a linear
mono or RGB FITS/XISF image and writes a display-referred PNG, JPEG, or TIFF:

```text
seiza stretch stack.fits --output preview.png percentile-asinh \
  --black-percentile 0.01 --white-percentile 0.995 --strength 10

seiza stretch stack.fits --output preview.png auto-mtf \
  --target-median 0.2 --shadows-clip -2.8

seiza stretch stack.fits --output preview.png median-anchor \
  --target-median 0.25 --black-point-sigma 2.7 --hdr-amount 0.3

seiza stretch stack.fits --output preview.png masked \
  --target-background 0.125 --iterations 100

seiza stretch color.fits --output preview.png layered \
  --target-background 0.15 --contrast-recovery 0.6 \
  --dynamic-range-compression 0.5 --saturation-amount 0.4

seiza stretch color.fits --output preview.png \
  --color-strategy luminance-preserving asinh \
  --black 0 --white 1 --strength 8

seiza stretch stack.fits --output preview.png ht \
  --shadows 0.02 --midtone 0.1 --highlights 0.8

seiza stretch stack.fits --output preview.png ghs \
  --stretch-factor 4 --local-intensity -1 --symmetry-point 0.35 \
  --protect-shadows 0.1 --protect-highlights 0.8
```

`median-anchor` places the background median exactly on `--target-median`,
with the black point `--black-point-sigma` robust sigmas below the median
(`--no-black-clip` uses the image minimum), then optional `--curves-boost`,
`--hdr-amount`/`--hdr-knee` highlight compression, and `--normalize`.
`masked` brightens in `--iterations` small midtones passes (1 to 1,000,
default 100), each held back by the sample's own brightness: the
background reaches `--target-background` (default 0.125) while bright structure and star cores stay under white. It runs more
passes than asked when the background is so dark that the curve would
otherwise fall where it should rise. The black
point clips `--clipping-fraction` of the samples (default 0.0005), counted
past those at or below zero,
and the background is the median of the samples between `--background-low`
and `--background-high` (defaults 0 and 0.05) once the black point is taken
off. `layered` stretches luminance with the same curve, the background on
`--target-background` (default 0.15) and the black point set by
`--aggressiveness` (0 to 1, default 0.5). `--scale-separation` (8 to 1024
pixels, default 256) splits large structure from detail;
`--contrast-recovery` (0 to 1) keeps detail on bright structure,
`--dynamic-range-compression` (0 to 1) shrinks star cores, and
`--saturation-amount` and `--saturation-boost` (both 0 to 1) boost color,
scaled by each pixel's value unless `--no-lightness-mask` is given. Because it
carries color through luminance, it accepts `linked` or
`luminance-preserving`. Other
model subcommands are `identity`, `linear`, explicit `mtf`, and `ht`. `mtf`
shifts samples by its clipping points as N.I.N.A. does, so `--shadows 0.2
--highlights 0.8` gives the same output as 0 and 1; `ht` clips to them and
rescales, as PixInsight's HistogramTransformation does, and
reads the curve from a 24-bit table. The `ghs`
subcommand exposes the deterministic GHS parameters; informed automatic
selection can be layered over it later. Its `--headroom-start` and
`--headroom-strength` are the stretch's HDR settings, which shape the curve
above SDR white where a host draws it into an HDR picture; this command
writes an SDR image, which is the same with or without them. RGB may use `linked`, `unlinked`, or
`luminance-preserving` analysis/application.
Stretching is never applied to linear stack output unless this command or a
library caller explicitly requests it. See the
[stretching design](../docs/design/stretching.md).

### Clipping masks and emission blending

Producer clipping maps can replace an unknown physical ceiling:

```sh
seiza color continuum --narrowband ha-linear.fits --reference red-linear.fits \
  --clipping-mask ha-clipped.fits red-clipped.fits --report fit.json \
  --save-plan plan.json --output ha-residual.fits
```

Maps contain mono fractions on the exact input grid. Any positive or nonfinite
sample excludes the star from fitting. Map file identities are part of the
source revisions. Manual `--coefficients` subtraction needs no guessed ceiling.
The usable-star budget is applied after eligibility checks and validated
against the broader eligible pool; inspect skip reasons before blending.

Use the same core projection and display mixing from files:

```sh
seiza color blend emission --broadband rgb-linear.fits \
  --residual ha-residual.fits --settings blend.json --output combined.fits
seiza color blend contribution --base calibrated-rgb.fits \
  --contribution normalized-emission.fits --gains 1.2,1,0.9 --output combined.fits
seiza color blend structure --narrowband sho-starless.fits \
  --broadband rgb-starless.fits --amount 0.25 --output structure.fits
```

Emission settings use the C ABI JSON shape `{"lines":[...],"options":{...}}`.
Each line has an exact continuum plan, `referenceChannels` in RGB index order,
`amount` and optional `backgroundOffset`. Multi-reference plans include
`referenceFluxRatios`. For a manual continuum plan, pass
`--reference-flux-ratios 1,2` alongside `--coefficients` to record explicit
stellar ratios in reference order. Linear commands require `SEIZATRF=LINEAR`; structure
inputs require `SEIZATRF=DISPLAY`. Structure mixing does not extract stars.

### Match continuum PSFs and export calibrated line flux

Pass `--photometry-options options.json` to `seiza color continuum` with:

```json
{"psfMatching":{"targetFwhm":5.0},"maxPixelResidual":0.15}
```

Use an empty `psfMatching` object for an automatic target, or omit it to leave
matching off. Matching broadens copies before fitting/subtraction, retains
coverage gaps and records kernels. It requires original saturation evidence.
The target must be at least every measured width, at most 32 pixels. Held-out
pixel validation still checks core/halo cancellation. A reused saved plan
replays the exact preparation.

Add `"target":"starless"` when the saved plan will be subtracted from starless
images: the pixel check is then reported and does not refuse the fit. Such a
plan cannot be written with `--output`, which subtracts it from the inputs
given, and those still have their stars; save it with `--save-plan` instead.

`seiza color balance --star-mask-radius 8` excludes detected stars from display
balance statistics. `seiza color reduce-green --input mapped.fits --output
reduced.fits --amount 0.5` reduces green excess on DISPLAY RGB before RGB stars
are restored.

For scientific export, `seiza color blend flux --residual ha-residual.fits
--settings response.json --output ha-flux.fits --report flux-report.json`
accepts a settings object with `plans` and `calibration`. Supply exact source
identities, calibrated NB/reference response arrays, line order, revision and
common unit. Use one output per residual. The solver accounts for broadband
line leakage and coupled responses, retaining signed flux and declared BUNIT.
The report includes complete provenance and optional propagated residual
covariance. Unknown covariance is not a zero-error claim. Response and fit uncertainty and
unmodeled lines remain outside that covariance.

Matching also requires `target_fwhm <= aperture_radius` and
`annulus_inner >= 1.5 * target_fwhm`. The default 8/12/20 photometry therefore
permits targets up to **8 pixels**. Larger targets require larger photometry
radii in the options JSON (with a hard target limit of 32 pixels and outer
sky-annulus radius at most 128 pixels). This keeps the target profile inside
the measurement aperture and away from its sky annulus.

Calibrated export also requires explicit `residualZeroLevels` (Python alias
`residual_zero_levels`), one additive zero level per residual in its exact
sample units. Zero is an explicit calibration declaration. The solver uses
`M F = E − residualZeroLevels`; it never guesses these values from a sky median
or the display baseline. Background preparation may retain an additive reference
level, so response calibration alone cannot establish a physical zero point.
Zero-level uncertainty is outside the propagated residual covariance unless
the producer includes it there.

For RGB star minimization, add `--reduction 0.4` to `seiza color screen-stars`.
The input original/starless RGB images must use the same display transfer.
Zero preserves normal screen recombination; higher amounts shrink/fade the
restored layer with one linked RGB gain and can remove faint stars. The
starless nebula stays unchanged; this does not alter scientific linear data.

Calibrated export requires `continuumCoefficients` (Python alias
`continuum_coefficients`): exact per-plan coefficient snapshots in reference
order. Residual zero-level calibration depends on these weights. A changed
fit/manual weight is rejected even when the raw source revisions are unchanged;
update the explicit zero levels and snapshots after recalibration. Reports and
cache identities retain the snapshots.

### Stretch linear RGB stars and restore them

Run SXT on linear RGB after optional BXT and color calibration. Then extract
and independently stretch the stars before restoring them over the stretched
nebula:

```bash
seiza color star-stretch --original-rgb rgb-linear.fits \
  --starless-rgb rgb-starless-linear.fits --amount 3 --output stars-display.fits
seiza color screen-star-layer --nebula nebula-display.fits \
  --stars stars-display.fits --reduction 0.4 --output restored.fits
```

The SetiAstro-style rational tone accepts amount 0–8 (default 5); lower amounts
subdue stars. Zero keeps the normalized linear residual without a nonlinear
lift. The starless nebula is stretched separately. The first command rejects
inputs marked DISPLAY; the second requires DISPLAY on both inputs. These
commands do not run SXT/BXT or PixInsight's optional color processes.

### Joint or reference canvas

`--joint-canvas other-filters.json` extends the grid using other filters.
The file lists **additional** groups; this command's lights and calibration
flags supply the first group and the only integrated filter. JSON paths are
relative to the working directory, like CLI paths:

```json
[{"paths": ["oiii-middle.fits", "oiii-right.fits"], "flat": "oiii-flat.fits"}]
```

```sh
seiza stack ha-left.fits ha-middle.fits --flat ha-flat.fits --joint-canvas other-filters.json --save-canvas union.seiza-stack -o ha.fits
seiza stack oiii-middle.fits oiii-right.fits --flat oiii-flat.fits --reference-canvas union.seiza-stack -o oiii.fits
```

Groups also accept `bias`, `dark`, `darkExposureSeconds`. Lights must be unique
across groups. Joint planning adds a geometry pass over all filters; calibration
and normalization remain per filter. Missing coverage stays NaN. Panels need
stellar overlap; normalization needs overlap within each individual filter.

For faster reference-only planning, retain `--reference expand --save-canvas`
and then `--reference-canvas`; that fixes the field to the reference filter's
coverage. `--joint-canvas` and `--reference-canvas` are mutually exclusive.

## Completed-stack report

Reporting has three levels:

| Level | Work added |
| --- | --- |
| `none` | No report context, maps, provenance, checksums, analysis or report files. Default with no report destination. |
| `cheap` | Summarizes retained stack maps and admission/final-sample records; reads file metadata only. Includes diagnostic charts. No extra pixel reads, SHA-256, star detection or analysis. Default with a report destination. |
| `rich` | Everything in cheap, plus SHA-256 identities and a separate source-analysis pass for HFR, FWHM, eccentricity, star counts, native background/noise, stellar peak SNR and sampled depth curves. Can be substantially slower. |

```sh
seiza stack lights/*.fits --output stack.fits --report-level none
seiza stack lights/*.fits --output stack.fits --report-level cheap --report-html stack.html
seiza stack lights/*.fits --output stack.fits --report-level rich --report stack.json --report-html stack.html
```

`none` rejects report destinations; `cheap` and `rich` require `--report` or
`--report-html`. HTML embeds the report with a JSON download. The CLI envelope
is now **schema 2**: file identities retain `path` and `bytes`, with `sha256: null`
when not computed. Consumers requiring hashes must request rich mode. The
nested `post_stack` document remains schema 1.

Rich source analysis is stored in `post_stack.provenance.reporting.analysis`,
with per-stage wall timings. It reads the original supplied lights, including
unsuccessful admission attempts, **without applying the stack's calibration**.
Its sorted-path, sampled, equal-weight noise curve is a source diagnostic,
not a measurement or prediction of final-stack noise, weighting or rejection.
Unsupported/unreadable inputs stay visible as analysis failures. Stacking
finishes before the extra analysis pass, and every level preserves numerical output.

The report separates admission decisions from final reintegration sample counts,
shows bounded support and rejection maps, and records admitted inputs,
calibration assignments and admission settings. With `--drizzle`, support
means accumulated drop area times frame weight, not frame count. Counts for
final per-frame rejection remain on the reintegration grid. Coverage is not SNR
or calibrated uncertainty. Reporting does not change the numerical stack.

### Combine saved stack reports

```sh
seiza stack-report --title "SHO session" --stack S=s.json --stack H=h.json --stack O=o.json --html sho.html --json sho.json
```

Accepts standalone snake_case `PostStackReport` JSON or `seiza stack --report`
files containing `post_stack`. No source images are opened; no stacking is run.
The first label is selected initially. Labels must be nonempty and unique.
Destinations must be new files. `--json` is optional. Reports with missing
context, different dimensions or RGB components retain those distinctions.

See the [release-build report benchmarks](../docs/stack-report-benchmarks.md) for measured costs and reproduction instructions.


### OSC / RGB analysis (schema 3)

Analysis automatically recognizes mono, raw Bayer and three-plane RGB sources.
No extra option is needed, including for rich post-stack reports. The input list
is read once per source; measurement and registration run per component.
`max_frames` limits source paths; `samples` is the budget **per component**.

A schema-3 `frames` record represents one **source/component**, not necessarily
one file. CFA produces `R`, `G_red` (green on a red row), `G_blue` (green on a blue
row), and `B`; RGB produces `R`, `G`, `B`; mono produces `Mono`. Source-level read
failures or filter exclusions produce one record without sampling metadata.
Groups separate `(filter, image_kind, component)`, so CFA/RGB/mono never share
normalization or noise baselines. Do not sum exposure across color components.

Frame `sampling` records `image_kind`, `component`, `source_width`,
`source_height`, `spacing_pixels`, `offset_pixels`, declared `bayer_pattern`,
`storage_bayer_pattern` (row-order adjusted, before offsets), `bayer_offsets`,
and declared `row_order`. C JSON uses camelCase spellings of these same keys.
Native CFA sample `(x,y)` is at original stored-image pixel
`(2*x + offset_pixels[0], 2*y + offset_pixels[1])`. Each lattice retains every
native sample, including odd edges. No demosaicing, green averaging, white
balance or new calibration occurs. Unrecognized Bayer declarations and invalid
origin offsets are reported as failures rather than guessed as mono.

HFR, FWHM and registration RMS are in **original-image pixels** (CFA component
values multiplied by two); this does not recover details lost to sparse CFA
sampling. Undersampled stars can have biased shapes. Noise/background retain
native component units; depth noise uses that component's reference units.
Registration and photometric normalization are independent per component. A
component with too few stars/common patches can keep measurements while its
noise curve is unavailable. RGB retains existing demosaicing/resampling
correlations; it must not be interpreted as independent raw detector samples.

Both HTML renderers select filter/layout/component explicitly. Schema 1/2
reports remain renderable; new reports use schema/algorithm version 3.
Stacking and stretching numerical output versions do not change.

## License

Apache-2.0
