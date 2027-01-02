# seiza (Python)

Python bindings for [seiza](https://github.com/theatrus/seiza): star detection,
WCS fitting, hinted and blind plate solving, satellite prediction, calibration,
deconvolution, and batch/live image stacking for astrophotography, implemented
in Rust.

```
pip install seiza
```

Binary wheels cover Linux (`x86_64`, `aarch64`), macOS (`universal2`), and
Windows (`x64`); each is a single `abi3` wheel for every CPython from 3.11 up.
Type stubs are included, and computational image operations release the GIL.
Some operations read input arrays in place while the GIL is released; others,
including continuum fitting/subtraction and color composition, copy their
inputs first. Do not mutate an array from another thread until the call returns.

## Installing ONNX Runtime

`seiza.install_onnxruntime(directory, progress=None, cancel=None)` installs a
verified CPU runtime and its dependencies into a host-owned directory. It
returns `{"version": "1.31.1", "library": "/absolute/path/to/library"}`.
Pass that library path to the model's runtime options. The installer never
loads a library or switches an active backend. An existing verified install
works offline. `seiza.installed_onnxruntime(directory)` verifies it and returns
the same dictionary, or `None` if missing or damaged, without network access.

`progress` receives download-event dictionaries, as `download_model` does.
`cancel` returns `True` to stop; callback exceptions are propagated. A failed
or canceled install preserves the previous runtime. Windows x64 includes
app-local VC++ dependencies; Linux x64 and Apple Silicon are also supported.
An unsupported platform raises an error and can use its own installed runtime.

## Project analysis

```python
from pathlib import Path
import json
import seiza

report = seiza.analyze_project([Path("lights")], filter="Ha", samples=262144)
Path("analysis.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
Path("analysis.html").write_text(seiza.analysis_html(report), encoding="utf-8")
```

`analyze_project(inputs, *, samples=262144, filter=None, max_frames=None, metrics_only=False)`
accepts paths to files, nonrecursive directories or UTF-8 text lists; relative
list entries resolve beside the list. `max_frames` limits sorted deduplicated
paths before header filtering. It releases the GIL during analysis and returns
a snake_case dictionary with `schema_version`, `algorithm_version`, `options`,
`frames`, `groups`, `timings`, and `warnings` (schema/algorithm version 3). Invalid requests raise `ValueError`;
individual inputs stay in `frames` with separate `measurement_status` and
`depth_status`. Measurement failures use `error`; depth failures use `depth_error`.
Measured frames contribute to native quality medians even if registration fails.
`metrics_only=True` skips registration, normalization, sampling and replay;
normalized noise and depth results remain unavailable. Groups count
`measured_frames`, `depth_frames` and `normalized_noise_frames` separately.
Use separate invocations per panel/pointing. No outcome is a quality verdict.

Mono, raw Bayer and RGB FITS/XISF frames are measured without producing a full stack.
Per-filter groups contain registration/photometry diagnostics, common-footprint
noise curves, known integration time, unknown-exposure counts and optional
conditional trend estimates. `analysis_html(report)` returns a portable HTML
dashboard with embedded data, filter controls and capture-time health plots.
Neither function writes reports or modifies source images.

Noise measurements at even depths use balanced frame differences, which cancel
shared systematic errors as well as scene structure. They do not reproduce
production weighting/rejection or guarantee improvement with more exposure.
See [the complete method and schema](../seiza-analysis/README.md).

`balance_narrowband(image, shadow_protection=1, oiii_boost=1, sii_boost=1,
max_samples=1000000)` accepts interleaved display samples in `[0, 1]`, with
three physical planes H-alpha/OIII/SII, and returns `(image, report)` without
changing the input. The report's `channels` list gives each physical channel's
`status`, `reason`, `samples`, `median`, `background`, `positiveDeviation` and
`midtone`. Curves protect the selected background; unreliable measurements
are skipped. This nonlinear display operation is not photometric calibration.
For HOO, duplicate OIII into the third plane and set `has_sii=False`; the
third plane is ignored and the report includes only H-alpha and OIII.

`screen_rgb_stars(nebula, original, starless)` returns a new display RGB image
with RGB stars screened onto the starless nebula. All inputs share one grid
and lie in `[0, 1]`; original and starless RGB must share the same display
transfer. Missing coverage masks whole pixels. Negative extraction noise is
suppressed for display. The function does not run a star-separation tool.

## Solve an image

The simplest way is to pass the file path to `solve_image`. It reads the image,
detects stars, uses metadata from the file (WCS, mount pointing, pixel scale,
and capture time), and solves—falling back to a blind solve when needed—just
like the C ABI's `seiza_solve_image_json`:

```python
import seiza

solution = seiza.solve_image("M31.fits", catalog_dir="data", sip_order=3)
print(solution.source)          # "header-checked", "header-hint", "blind" or "header-unchecked"
ra, dec = solution.wcs.pixel_to_world(100.0, 200.0)
```

`catalog_dir` must directly contain the named star catalog `.bin` files;
subdirectories are not searched. You can also pass a star catalog file.
Header-checked and hinted solves need only that catalog. The blind `.idx`
file is opened only when those stages cannot solve; an unavailable index
then produces a specific fallback error, or preserves the existing
`header-unchecked` result if the image contains a usable WCS.

FITS and XISF images have their stars measured on their own linear samples;
PNG, JPEG and TIFF images are detected as decoded, with a photo's EXIF focal
length as the first scale to try. To control each step instead, detect and
solve separately:

```python
import numpy as np
import seiza

# One-time: download the verified solver catalogs into the shared cache.
paths = seiza.fetch_catalogs("stars-lite-tycho2.bin")
catalog = seiza.StarCatalog.open(paths["stars-lite-tycho2.bin"])

# Detect stars in a 2D float32 (or uint8) luma array.
stars = seiza.detect(image_array)

# Hinted solve: approximate center and pixel scale. sip_order=3 also fits
# SIP distortion polynomials when enough matched stars support them.
solution = seiza.solve(
    stars, catalog, width, height,
    ra=150.1, dec=35.2, scale_arcsec_px=2.5, sip_order=3,
)
print(solution)                 # center, scale, matches, RMS
print(solution.rotation_deg, solution.flipped)
ra, dec = solution.wcs.pixel_to_world(100.0, 200.0)
```

`seiza.fetch_catalogs()` downloads the standard Gaia DR4 bundle through
G = 13. Use `seiza.fetch_catalogs("all", gaia_release="dr3")` for the previous
bundle. Requests for DR3-only filenames, such as `stars-gaia-spectra.bin`,
also select DR3 unless a release is specified.

To solve against the cached DR4 tiles with proper-motion correction, pass
both verified file paths.

```python
paths = seiza.fetch_catalogs("stars-gaia.bin")
catalog = seiza.StarCatalog.open(
    paths["stars-gaia.bin"], proper_motions=paths["stars-gaia.pm.bin"]
)
```

`Wcs.rotation_deg` and `Solution.rotation_deg` report the linear CD rotation
in [-180, 180] degrees, matching `Wcs.from_center_scale_rotation` modulo
360 degrees for either parity. It is `atan2(CD1_2, -CD2_2)`: the positive
image-y axis measured from south toward east on the tangent plane. Their
values are unchanged. The CLI and worker now use this convention too;
earlier CLI/worker results measured the direction of north in the image,
whose sign was reversed for conformal normal-parity images. Preserve the
full WCS or its FITS header cards to retain shear, unequal axis scales and
SIP distortion; rotation and scalar scale alone cannot express those.

`open` takes a file, a directory (the right catalog inside is picked — the
deepest star catalog wins), or nothing at all. With no argument the standard
places are searched: `SEIZA_STAR_DATA` / `SEIZA_BLIND_INDEX`, files next to
the program, and the `seiza setup` directories (`SEIZA_CATALOG_DIR`). These
are the same rules as the CLI's `--data`:

```python
catalog = seiza.StarCatalog.open("data")   # directory
catalog = seiza.StarCatalog.open()         # after seiza setup
```

Star files hold positions at one epoch, 2025.5 for the published Gaia files.
When a proper-motion sidecar sits beside one (`stars-gaia.pm.bin` beside
`stars-gaia.bin`, written by `seiza build-data gaia --motions`), `open`
reads it too, and `catalog.has_proper_motions` is true. Pass a solve the
image's date as a Julian year, and it searches the stars where they were then:

```python
solution = seiza.solve(stars, catalog, w, h, ra=..., dec=...,
                       scale_arcsec_px=..., epoch=2024.92)
```

Without a sidecar, or with `epoch=None`, the catalog is searched as written.

A solution is only as exact as the star positions it fits. When the array
you detect on is stretched, or the sky has a gradient, measure the stars
again on the image's linear samples before solving. `refine_centroids` fits
each star's background as a plane over an annulus around it and iterates a
Gaussian-weighted centroid, which is how the CLI and the C ABI place the stars
of a FITS or XISF image. For a raw color mosaic, pass it summed in 2 × 2
blocks, so every sample holds one red, one blue, and two green pixels:

```python
stars = seiza.detect(stretched_u8)
stars = seiza.refine_centroids(stars, raw_samples.astype(np.float32))
# A raw color mosaic (height and width even), binned 2 x 2:
binned = raw.reshape(h // 2, 2, w // 2, 2).sum(axis=(1, 3), dtype=np.float32)
stars = seiza.refine_centroids(stars, binned, binning=2)
```

Stars can also be plain `(x, y, flux)` tuples from any other detector — the
solver only needs positions and relative brightness:

```python
solution = seiza.solve([(x1, y1, f1), (x2, y2, f2), ...], catalog, w, h,
                       ra=..., dec=..., scale_arcsec_px=...)
```

## Measure stars and sensor tilt

The measurement detector is separate from the fast alignment detector above.
It reports HFR, FWHM, SNR, flux, and optional Gaussian/Moffat PSF fits from a
mono `uint16` frame. The returned coordinates and radii are always in input
pixels, including when detection binning is enabled:

```python
measured = seiza.detect_measured_stars(
    image_u16,
    focal_length_mm=550.0,
    pixel_size_um=3.76,
    psf_type="moffat4",
)
cells, tilt = seiza.tilt_analysis(measured)
triangle = seiza.triangle_tilt_analysis(measured, angle_degrees=0)
print(len(measured.stars), measured.average_hfr, measured.average_fwhm)
print(tilt.tilt_percent, tilt.curvature_percent, tilt.worst_corner)
print(triangle.ready, triangle.tilt_percent, triangle.worst_sector)
```

The nine cells cover a 3×3 sensor grid. Fitted star `theta` and cell
`mean_theta` values are ellipse major-axis orientations in radians over
`[0, π)`; `theta_coherence` describes how consistently stars in that cell
share the direction. Tilt and curvature need measurements in all four corner
cells, and curvature also needs the center cell.

`tilt_analysis` supplies the 3×3 measurements for a parallelogram diagram.
`triangle_tilt_analysis` reuses the same detected stars and groups an inscribed
circular annulus around three adjustment-screw axes. Its angle uses image
coordinates: `0` points to the top and positive values turn clockwise. Sector
IDs are 1-based, and their axes are the normalized input angle plus 0°, 120°,
and 240°. Per-sector medians remain available for sparse data, but `ready`,
`tilt_percent`, and best/worst sector enforce the native minimum of three
stars per sector. `overall_median_hfr` is the median of every selected annular
star, not the median of the sector medians.

One frame's tilt carries that frame's seeing, guiding and wind. To judge it
over a night's subs, measure each and combine them:

```python
frames = [seiza.detect_measured_stars_file(path) for path in sub_paths]
tilt = seiza.multi_frame_tilt_analysis(frames, triangle_angle_degrees=0)
print(tilt.summary.tilt_percent, tilt.summary.worst_corner)
print(tilt.worst_corner_frame_count, "of", len(tilt.frames), "frames agree")
print(tilt.frame_tilt_percent.lower_quartile, tilt.frame_tilt_percent.upper_quartile)
for cell in tilt.cells:
    print(cell.row, cell.col, cell.relative_hfr and cell.relative_hfr.median)
```

Each cell's and sector's HFR is divided by its frame's own median HFR, so
focus drift and changing seeing cancel, and those ratios are combined by
median over the frames (`relative_hfr`, with quartiles). A cell or sector
counts in a frame only with at least 3 stars there. `cells[i].median_hfr` is
the ratio times `median_frame_hfr`, and `summary` and `triangle.summary` are
the single-frame verdicts over those values. The frames need not be
registered, but must share one size; elongation directions pool every star.

`focal_plane` tells tilt from backfocus. It fits the nine cells as
`constant + tilt_x*u + tilt_y*v + radial*(u**2 + v**2)`, where `(u, v)` is a
pixel's offset from the sensor's middle over the middle-to-corner distance
(`u` right, `v` down):

```python
plane = tilt.focal_plane
print(plane.tilt_percent, plane.tilt_angle_degrees)  # across the diagonal; 0 up, clockwise
print(plane.radial_percent)                          # corners vs middle
print(plane.tilt_r_squared, plane.radial_r_squared, plane.r_squared)
```

Tilt softens one side and sharpens the other; a backfocus error softens every
edge alike, and stretches every edge cell's stars the same way, which each
cell's `elongation_from_radial_degrees` shows (0 toward the middle, 90
around it). A tilted plane also softens both sides of its in-focus line, so
`radial_percent` is an upper bound on a backfocus error. Removing the
`tilt_x` and `tilt_y` terms gives what a spot would show with the tilt fixed.

`detect_measured_stars_file(path, ...)` measures a FITS or XISF file
directly: its linear 16-bit luminance, with a Bayer mosaic debayered first,
and with the focal length (`FOCALLEN`, `FOCALLENGTH` or `FOCAL`) and pixel
size (`XPIXSZ`) read from its header when not given. Both calls take
`target_star_count`, which retries with looser settings until that many
stars are measured and otherwise returns the best pass.

For focusing tools, `pixel_scale_arcsec(focal_length_mm, pixel_size_um)`
gives a rig's pixel scale, `classify_pixel_scale(scale)` the `preset` for
it, and `recommend_detection_binning(hfr)` the `detection_binning` for a
measured in-focus HFR.

## Forced aperture photometry

`aperture_photometry` measures stars where you say they are, on one linear
mono plane: a circular aperture, a sky annulus, a local background, and from
them flux, its error and an instrumental magnitude. It detects nothing, moves
no position and needs no reference image, which is what a variable-star time
series wants: the same target and comparison positions on every sub.

```python
import numpy as np
import seiza

plane = rgb[..., 1].astype(np.float32)   # the green plane of a linear sub
target, comparison, check = (812.4, 603.1), (655.0, 710.8), (930.2, 488.6)
stars = seiza.aperture_photometry(
    plane, [target, comparison, check],
    aperture_radius=6, annulus_inner=10, annulus_outer=16,
    saturation=65535, gain=1.0)

t, c, k = stars
if not (t.flags or c.flags) and t.magnitude is not None and c.magnitude is not None:
    differential = t.magnitude - c.magnitude
    error = np.hypot(t.magnitude_error, c.magnitude_error)
```

[`examples/aperture_photometry.py`](examples/aperture_photometry.py) measures a
target against a comparison ensemble across a series.

- **Input.** `image` is a float32 `(height, width)` array, linear, and a view
  such as `rgb[..., 1]` is accepted as is. A color array is refused: no
  channel is picked or averaged for you. `positions` are `(x, y)` pairs or an
  `(n, 2)` array, zero-based with pixel centers on whole numbers (a FITS or
  DS9 position minus 1).
- **Sampling.** Only aperture and annulus pixels are copied, including for
  strided green-channel views and quality/noise maps. Sampling holds the GIL;
  fitting runs without it on owned samples. Large position lists are processed
  in batches of 64 to bound temporary storage.
- **Aperture.** Each pixel counts by the exact fraction of its area inside
  the circle, so the sum follows a star smoothly across subpixel shifts. The
  three radii are required; there is no default geometry.
- **Background.** A plane fitted to the annulus, clipped at 3.5 robust sigma
  so a neighbor does not bias it, and subtracted under each aperture pixel:
  a gradient across the star is removed. `background` is its value at the
  position and `background_noise` is the annulus's robust per-pixel scatter.
- **One result per position**, in order. `flux` is signed: a faint source in
  noise can measure below zero and is reported as such, with `magnitude` `None`.
  `flags` is empty when no issues are detected; otherwise it lists them:
  `saturated` (a pixel at or above `saturation`, or set in
  `saturation_mask`; the flux is a lower bound), `missing_coverage` (part of
  the aperture is off the image, masked by `mask`, or not finite; the flux
  sums the `aperture_area` pixels that remain), and `unusable` (no aperture
  pixel, or under half the annulus or twenty pixels left for a
  background; `flux` is `None`).
- **Flux error.** With `w` a pixel's weight, `area` their sum, and `sky_noise`
  the annulus's scatter: `variance = sum(w²)·sky_noise² + sky_variance`,
  where `sky_variance` propagates the fitted plane coefficient covariance
  through the weighted aperture. This includes slope uncertainty for an
  asymmetric annulus or aperture; for centered symmetric coverage it reduces
  to `area²·sky_noise²/n_sky`. Add the source's
  photons, `flux / gain`, when you give `gain` in electrons per sample unit
  (the mean of `n` subs has `n` times one sub's gain). `uncertainty`, a
  float32 map of each pixel's total 1-sigma noise, replaces the first and
  photon terms with `sum(w²·uncertainty²)`. The squared weights follow from
  propagating independent pixel errors through the weighted flux sum: a
  half-covered pixel contributes half its value and one quarter of its
  variance. Older Photutils releases used linear overlap weights for
  variance, so their reported aperture errors can be larger even when the
  flux sums agree. The comparison tests use Photutils' exact overlap masks
  to check the squared-weight propagation across versions.
- **What the error is not.** It assumes pixel noise is independent from
  pixel to pixel. Debayered, registered or stacked pixels are correlated,
  and their true error is larger. Scintillation, flat-field error and
  aperture losses are not in it either. Measure a constant check star with
  the same comparisons: the scatter of its differential magnitude across the
  series is the test of these errors. The held-out residuals that continuum
  fitting reports (below) are a different thing, the fit quality of a
  continuum model, and are not photometric uncertainties.

`magnitude` is `-2.5 log10(flux)` with no zero point, and `magnitude_error`
`2.5 / ln(10) · flux_error / flux`.

### Catalog-calibrated aperture measurements

Supply sky coordinates for vetted comparison stars, independent check stars,
and targets at the exposure epoch. `place_dr4_apertures` matches and places
them, flags ambiguous matches and known blends, and obtains DR4 colors. The
installed catalog depth bounds neighbor screening. For a standard filter,
supply a published magnitude and error in the same system, including a Gaia
synthetic standard magnitude when available. For a Gaia band choose `band="g"`,
`"bp"` or `"rp"` to read those magnitudes and errors from the local index.

```python
# standards contains dicts with ra, dec, role, magnitude and error.
# Roles are comparison, check, target or excluded.
rows = seiza.place_dr4_apertures(catalog, wcs, standards, match_arcsec=1.5,
                                blend_arcsec=8, epoch=2026.9, band="standard")
visible = [row for row in rows if row["position"] is not None]
apertures = seiza.aperture_photometry(green, [r["position"] for r in visible],
    aperture_radius=4, annulus_inner=8, annulus_outer=12, saturation=sensor_ceiling)
fit = seiza.calibrate_apertures(apertures, [r["standard"] for r in visible],
                               passband="Johnson V", exposure_seconds=30)
```

`fit["stars"]` holds the calibrated magnitudes, errors, and residuals for known
standards. Check and target stars stay out of the fit. At least four clean
comparisons with a spread of colors are required. Aperture errors propagate
through the fit. `relative_throughput(fit["calibration"], reference["calibration"])`
returns the count-rate ratio and its standard error at BP−RP = 1. Use the same
passband, detector gain and sample units on both frames, including panels with
different comparison stars. Review the check residuals alongside the ratio.

For a differential light curve, measure the same ordered stars on two
frames in the same filter, then call
`seiza.differential_apertures(current, reference, roles)`. Its fitted
offset removes the shared brightness change using at least three clean
comparisons. Each target or independent check receives a magnitude change
(positive means fainter) and uncertainty. This path uses instrumental flux
ratios and requires no catalog magnitudes.

### Real-data performance and parity check

[`examples/benchmark_aperture_real_data.py`](examples/benchmark_aperture_real_data.py)
uses five 20-second Seestar S30 Pro FITS frames supplied by Kai Yung. The
[`pinned manifest`](examples/v1337-cas-v1.json) records their public Spaces
URLs, sizes, SHA-256 hashes and fixed pixel positions. The FITS files stay
outside the repository and normal tests never download them.

Run with an installed Seiza build and NumPy (Python 3.11 or newer):

```sh
python seiza-py/examples/benchmark_aperture_real_data.py \
  --data-dir ./target/photometry-data --download --output before.json
# Install the other revision, built with the same optimized profile.
python seiza-py/examples/benchmark_aperture_real_data.py \
  --data-dir ./target/photometry-data --output after.json --compare before.json
```

Use the same script and manifest for both revisions. Existing local files
are verified every run; `--download` fetches only missing files (about 83 MB).
A size or checksum mismatch stops the run. Each result contains every
measurement field and flag, plus per-round timings and environment metadata.
`--compare` fails on different inputs or any numerical/flag difference and
records per-scenario speedups when parity passes. Timing is descriptive,
not a pass/fail threshold. Use `--iterations 100 --rounds 5` for longer runs;
the defaults are 20 calls per round and five rounds.

The 60 scenarios cover 1, 8, 9 and 100 positions, with contiguous float32,
strided RGB green views, and contiguous input with masks and uncertainty
maps. FITS reads go through Seiza's image I/O; the two green samples in each
GRBG cell are averaged into a 1080-by-1920 plane. Downloading, decoding and
green extraction are excluded from timings. The first nine positions are
distinct detected stars; the 100-position workload cycles the available
isolated stars. The aperture and annulus radii are 6, 10 and 16 green pixels.
These are performance and numerical-parity fixtures, not WCS-identified
comparison stars or a reproduction of Kai's full-night ALP reduction.
Desktop results do not establish Raspberry Pi performance; run the same
command on the Pi to measure that host.

## Measure the PSF field

`PsfField.measure` measures an empirical PSF that varies across a linear
`float32` image, mono `(H, W)` or RGB `(H, W, 3)`, from its isolated stars.
Each star's stamp, 33 px or seven FWHM when wider, is centered to a
fraction of a pixel and normalized to unit flux. Unsaturated stars give the
core: a mean stamp plus a few principal components whose coefficients vary
as polynomials in `x` and `y`, of the degree from 1 to 3 that best predicts
stars held out of the fit. Saturated stars add the wings,
scaled to the core over an annulus where both are reliable. Each RGB channel
has its own field.

```python
field = seiza.PsfField.measure(stack)
psf = field.stamp_at(1200.0, 800.0)          # (33, 33), sums to one
shape = field.shape_at(1200.0, 800.0)        # FWHM, e1, e2, Moffat beta
print(field.star_count, field.channel_fits[0].relative_residual)
```

`shape_at(x, y, channel=0)` fits an elliptical Moffat with free β to the
local stamp: `fwhm` (the mean of `fwhm_major` and `fwhm_minor`), the
ellipticity components `e1` and `e2`, the major axis `angle` and `beta`.
`stars` lists the stars used, each with its `role`, `"core"` or `"wing"`,
and `channel_fits` the median χ² per pixel against the background noise,
the median relative residual within 1.5 FWHM, and how many saturated stars
gave wings.

With fewer than `minimum_stars` (30) usable stars, `measure` raises
`seiza.TooFewStarsError`; pass `sparse="global"` to accept one PSF for the
whole image instead, which `is_global` and `warnings` then report. Pass `catalogue=[(x, y, magnitude), ...]` with catalog stars at their image
positions to keep only stars that match one. Neighbors within
`isolation_magnitudes` (5) of a star, detected or cataloged, are masked out
of its stamp, and disqualify it when they lie within 1.5 FWHM of its flux
aperture. `saturation`
sets the level from which a star counts as saturated; by default it is found
from the brightest stars' common clip level. `degree` fixes the degree, 1
to 3, of the polynomials the coefficients follow across the field; by
default each channel takes the degree that best predicts stars held out of
the fit, which is a cubic for a tilted sensor whose best focus crosses the
frame. `channel_fits` reports the degree chosen. The call releases the GIL.

<a id="fit-remove-and-render-catalogue-stars"></a>
### Fit, remove, and render catalog stars

`StarFit.fit` fits each catalog star's flux at its image position using
the local PSF of a `PsfField`: stars whose fit windows overlap are fitted
jointly, each group with its own background plane. Pass the stars as
`(x, y, magnitude)`, for instance from `StarCatalog.cone_search` and
`Wcs.world_to_pixel`, and the stack's per-pixel σ as `noise`:

```python
fit = seiza.StarFit.fit(stack, field, stars, noise=sigma, saturation=60000.0)
starless = fit.subtract(stack)         # the stars removed
truth = fit.render(2.0)                # the same stars at a 2 px Gaussian
sharpened = fit.sharpen(stack, 2.0)    # removed and rendered again
```

Each entry in `fit.stars` has its fitted `flux`, `flux_error`, and `background`
per channel, `reduced_chi_squared`, and whether its window contained `saturated`
samples, which are excluded so the wings determine its flux. Positions stay
fixed as given; `positions="refined"` lets each star shift up to `max_shift`
(1 px) when the plate solution is not accurate to a small fraction of a pixel.
Stars absent from the catalog remain in the image.

## Blind solve

No position hint, only a plausible scale range. Uses the prebuilt whole-sky
pattern index and the deep Gaia catalog:

```python
paths = seiza.fetch_catalogs(["stars-deep-gaia17.bin", "blind-gaia16.idx"])
catalog = seiza.StarCatalog.open(paths["stars-deep-gaia17.bin"])
index = seiza.BlindIndex.open(paths["blind-gaia16.idx"])
solution = seiza.solve_blind(stars, catalog, index, width, height,
                             min_scale_arcsec_px=0.5, max_scale_arcsec_px=15.0)
```

If an image already contains pointing metadata, you can reuse it.
`read_solve_prior(path)` reads a FITS or XISF file's WCS (including a
PixInsight solution), its `RA`/`DEC` or `OBJCTRA`/`OBJCTDEC`, and its pixel
scale from `PIXSCALE` or pixel size over focal length, without decoding the
pixels. `solve_with_prior` tries these stages in order: verify the header WCS,
run a hinted search around the position, solve blind (when given an `index`),
and if none succeed, return the file's WCS with `source == "header-unchecked"`:

```python
prior = seiza.read_solve_prior("processed.xisf")
solution = seiza.solve_with_prior(stars, catalog, width, height, prior, index=index)
print(solution.source)   # header-checked, header-hint, blind or header-unchecked
```

A field that will not solve can search for a minute or more. Both `solve` and
`solve_blind` take `time_limit=` in seconds, which raises `TimeoutError`, and
`cancel=`, a callable that returns true to stop (asked about every 50 ms),
which raises `SolveError`. Ctrl-C stops a solve either way, and an exception
from `cancel` reaches you as itself:

```python
solution = seiza.solve_blind(stars, catalog, index, width, height,
                             time_limit=30.0, cancel=stop_requested)
```

`solution.false_match_probability` is the chance that a wrong field would
match as well, counting every candidate the search tried. A true field scores
far below one in a billion; a blind solve above that is refused, and a hinted
one above one in a thousand.

A solve requested with SIP distortion returns a linear solution when distortion
cannot be fitted; `solution.sip_rejected` explains why, such as `"too-few-stars"`
or `"not-invertible"`. `"no-better-than-linear"` and `"no-more-stars"` are
normal for a field with little distortion.

For faint fields, the optional `stars-deep-gaia20.bin` catalog reaches Gaia
G≤20 (about 9 GB). It is intentionally not included in `fetch_catalogs("all")`,
so request it explicitly with the same G≤16 blind index:

```python
paths = seiza.fetch_catalogs(["stars-deep-gaia20.bin", "blind-gaia16.idx"])
catalog = seiza.StarCatalog.open(paths["stars-deep-gaia20.bin"])
index = seiza.BlindIndex.open(paths["blind-gaia16.idx"])
```

For phone and camera photos, `read_photo_metadata` reads the EXIF capture
time, GPS position and focal length. Given the upright image's size (after
`PIL.ImageOps.exif_transpose`), it also returns `scale_ranges` to try in
order, the first from the focal length and the last a wide fallback:

```python
from PIL import Image, ImageOps

image = ImageOps.exif_transpose(Image.open("phone.jpg"))
info = seiza.read_photo_metadata("phone.jpg", *image.size)
for min_scale, max_scale in info["scale_ranges"]:
    try:
        solution = seiza.solve_blind(stars, catalog, index, *image.size,
                                     min_scale_arcsec_px=min_scale,
                                     max_scale_arcsec_px=max_scale)
        break
    except seiza.SolveError:
        continue
```

## FITS WCS output

Solutions convert directly to FITS WCS keywords (1-indexed `CRPIX`, TAN or
TAN-SIP projection, CD matrix, and the complete `A_p_q`/`B_p_q`/`AP_p_q`/
`BP_p_q` set when distortion was fitted):

```python
cards = solution.fits_header_cards()   # dict of keyword -> value
text = solution.fits_header_text()     # 80-column cards ending with END
```

The header text form is suitable for header-injection APIs — for example
Siril's `sirilpy` scripting interface (`set_image_header`), which makes a
seiza solve usable from a Siril Python script.

## Reproject between plate solutions

`Wcs.pixel_to_world_array(x, y)` and `Wcs.world_to_pixel_array(ra, dec)` map
whole NumPy arrays of coordinates in one call, with the GIL released; a sky
position on the far hemisphere maps to NaN.

`seiza.reproject` resamples an image from one plate solution onto another,
SIP distortion included on both sides: for blink comparison, consensus stacks
or mosaics of finished masters from different rigs. Build the output grid
with `Wcs.from_center_scale_rotation`; rotation 0 is north up.

```python
grid = seiza.Wcs.from_center_scale_rotation(
    (305.2, 36.1), (799.5, 799.5), 3.0, 0.0, False,  # 1600 x 1600 at 3"/px
)
image, coverage = seiza.reproject(
    master, solution.wcs, grid, 1600, 1600, interpolation="lanczos3",
)
```

The output is NaN where nothing of the source lands, and `coverage` holds, per
output pixel, the share of its samples that landed on finite source samples.
When the output is coarser than the source, `antialias=True` (the default)
averages `ceil(output scale / source scale)` samples a side per pixel, up to
16, rather than aliasing. It runs on the CPU.

## Turn, flip or scale a picture

`seiza.resample_affine` resamples an image through an affine transform: a
turn, a flip, a shift, a scale or any mix of them. It suits a finished
picture, stretched onto 0 to 1 or with highlights above 1, as well as linear
data, because it measures no noise and compares no sample with zero.

```python
import math

angle = math.radians(7.5)
cosine, sine = math.cos(angle), math.sin(angle)
height, width = picture.shape[:2]
middle_x, middle_y = (width - 1) / 2, (height - 1) / 2
turned = seiza.resample_affine(
    picture, ((cosine, -sine), (sine, cosine)), width, height,
    translation_x=middle_x - (cosine * middle_x - sine * middle_y),
    translation_y=middle_y - (sine * middle_x + cosine * middle_y),
    fill=0.0,
)
```

A source pixel `(x, y)` lands at `(a x + b y + translation_x, c x + d y +
translation_y)`, with `matrix` `((a, b), (c, d))`, as `Wcs.transformed` takes
it. `interpolation="lanczos3"`, the default, reads the 6 x 6 nearest samples
and limits the result to their range, so a bright star gets no dark ring;
`"bilinear"` reads the four nearest. A quarter turn, a flip or a whole-pixel
shift keeps every sample exactly. `fill` is the value outside the source, NaN
by default. The kernel does not widen for a transform that shrinks the
picture, so a large reduction aliases. It runs on the CPU.

## Objects in a solved field

`field_objects` lists cataloged objects in a solved image: deep-sky objects and
named stars, transients, and comets and asteroids, projected into pixel
coordinates with their catalog outlines. It reads the catalogs installed by
`fetch_catalogs` (`objects.bin`, `transients.bin`, `minor-bodies.bin`); a
missing catalog returns no objects for that layer along with an error
explaining why. `read_capture_time` reads when a FITS or XISF image (or a photo)
was taken, which comets and asteroids need:

```python
found = seiza.field_objects(
    solution.wcs, width, height,
    capture_time=seiza.read_capture_time("light.fits"),
)
for item in found.objects:
    print(item.name, item.kind, item.layer, item.x, item.y)
    for outline in item.outlines:
        print(" ", outline.role, outline.method, len(outline.contours))
print(found.object_catalog_error, found.minor_body_error)
```

## Read pixel values from a file

`read_image` reads a whole FITS or XISF image of any size, compressed XISF
included, with its header:

```python
image, header = seiza.read_image("masterLight.xisf", normalized_full_scale=65535.0)
image.shape                    # (height, width), or (height, width, 3) for RGB
header["headers"]["FILTER"]
green, _ = seiza.read_image("rgb.fits", plane=1)
```

The array has the shape Seiza's other functions take. Its samples are in
physical units and stored row order, a raw Bayer mosaic stays one plane, and
the header is `read_image_header`'s. The scale is explained below.

`read_image_window` reads a rectangle of a FITS or XISF image's samples
without decoding the rest of the file, so a viewer can show the values under
a cursor on an image of any size. Only the rows of the window are read. The
samples are in physical units: FITS samples have `BZERO`, `BSCALE` and
`BLANK` applied (a blank sample is NaN), and XISF samples are as stored.
Rows count in the file's stored order.

```python
window = seiza.read_image_window("stack.fits", x=1200, y=840, width=16, height=16)
window.values.shape          # (planes, height, width), float32
window.x, window.y           # the window's corner, clipped to the image
value = window.values[0, 3, 5]   # plane 0 at (window.x + 5, window.y + 3)
```

A PixInsight XISF image normalized to 0..1 (`bounds="0:1"`) reads as stored
unless you pass `normalized_full_scale`, which puts it on that scale as
stacking does: `normalized_full_scale=65535.0` shows its values on the same
16-bit scale as camera frames. FITS images read the same either way.

```python
master = seiza.read_image_window(
    "masterLight.xisf", x=1200, y=840, width=16, height=16,
    normalized_full_scale=65535.0,
)
```

A rectangle that runs off the image is clipped to it, and one wholly off it
gives an empty window. A side may be at most 1024 pixels. A compressed,
CIELab or complex XISF image cannot be read this way, because its samples
are decoded as a whole. `read_image` reads the first two.

`read_image_header` reads a FITS or XISF file's header without decoding its
pixels. `headers` maps each keyword to its value; an XISF file's PixInsight
plate solution appears there as WCS cards. `history` and `comments` hold a
FITS file's `HISTORY` and `COMMENT` text, where calibration and stacking
programs record what they did.

```python
header = seiza.read_image_header("light.fits")
header["headers"]["EXPTIME"]   # 300.0
header["history"]              # ["Calibrated with a master dark", ...]
```

`read_master_info` reads what a stacked image records of its integration, from
PixInsight, Siril, Astro Pixel Processor and Seiza files:

```python
info = seiza.read_master_info("masterLight.xisf")
info.frames.value                   # 38
info.frames.source                  # "ImageIntegration.numberOfImages"
info.total_exposure_seconds.value   # 11400.0
info.total_exposure_seconds.source  # "EXPTIME × frames"
info.notes                          # what to know before relying on the values
```

The others are `sub_exposure_seconds`, `filter`, `integrator` and
`drizzle_scale`. Programs record these in different places, and some in ways
that contradict each other, so each has its `source`, and one that cannot be
told is `None`. Seiza's own stacks record a frame count but no exposure.

## Background extraction

Fit a compact background model to a C-contiguous mono `(H, W)` or RGB
`(H, W, 3)` linear `float32` array, inspect it, and then correct the image:

```python
model = seiza.fit_background(stack, model="automatic", degree=2)
print(model.diagnostics)

corrected = model.correct(stack)                 # additive subtraction
illumination_corrected = model.correct(stack, mode="divide")
partial = model.correct(stack, strength=0.6)      # tune without refitting
background = model.render()                      # explicit full-size model
```

`model="multiscale"` models the background from the whole frame down to
`scale`, a fraction of the longest side (default an eighth), and passes under
stars and objects smaller than each scale; `smoothness` and `protection` run
from 0 to 1. With `reference`, an image of the same sky registered to the
same pixel grid that has no gradient of its own, the model is fitted to what
the image has and the reference has not, and `scale` can be much smaller:

```python
model = seiza.fit_background(stack, model="multiscale", scale=0.125)
model = seiza.fit_background(stack, model="multiscale", scale=1 / 32, reference=survey)
print(model.diagnostics["reference_scale"])      # reference to image brightness
```

For a field filled with faint emission, use a calibrated, linear reference
in the same passband. `model="wavelet"` estimates a brightness multiplier
per channel from shared structure, then fits the large scales of the paired
pixel differences. Start with `scale=1/8` and inspect `render()` for real
sky features before using a finer scale. A missing or poorly matched
reference raises `seiza.EngineError`. Only use `reference_scale=[gain]`
(three gains for RGB) when you already know the conversion from reference
to target. It bypasses the structure check.

For a single registered reference, pass it directly. To join overlapping
fields, reproject each to the target grid first. Use NaN for gaps. All
panels must have the same photometric gain and units. At least 16 common
measurements must connect each field to the rest, possibly through
another field. `combine_background_references` returns the blended image
and the constants added to each panel, in panel then channel order.

```python
height, width = stack.shape[:2]
aligned = [
    seiza.reproject(pixels, wcs, stack_wcs, width, height)[0]
    for pixels, wcs in panels
]
survey, offsets = seiza.combine_background_references(aligned)
model = seiza.fit_background(stack, model="wavelet", reference=survey, scale=1 / 8)
print(offsets, model.diagnostics["reference_scale"], model.diagnostics["matching"])
gradient = model.render()
corrected = model.correct(stack)
```

For a structure that only one image shows, pass a boolean `mask` on the
target grid (true excludes a pixel) or normalized `protected_regions`.
These affect estimation. Correction still covers the excluded areas.
Coordinates and radii use fractions of the image width and height.

```python
regions = [
    {"kind": "ellipse", "center": [0.5, 0.5], "radii": [0.1, 0.06], "rotation_deg": 30},
    {"kind": "polygon", "points": [[0.1, 0.2], [0.15, 0.3], [0.25, 0.1]]},
]
model = seiza.fit_background(stack, model="wavelet", reference=survey,
                             protected_regions=regions)
```

To protect known structure on a solved stack, project the local
`objects.bin` catalog. The result is a boolean array of shape
`(height, width)` and a report. Combine masks with `|` as needed.

```python
height, width = stack.shape[:2]
mask, report = seiza.background_catalog_mask(
    stack_wcs, width, height, catalog_path="data", names=["IC 5070"], padding=12
)
print(report["pixels"], report["outlines"], report["extents"], report["oversized"])
model = seiza.fit_background(stack, model="wavelet", reference=survey, mask=mask)
```

Omit `names` for [automatic selection](../docs/design/reference-gradients.md#protecting-catalog-objects).
It skips large complexes listed under `oversized`. Named selections bypass
that limit. `padding` defaults to zero pixels. `catalog_path` accepts a
file or directory and defaults to Seiza's standard search locations.

`matching` reports the correction mode, usable grid fraction (`coverage`),
per-channel `matches`, `correlation` and `diffuse` flags, and wavelet
`levels`. A supplied multiplier gives zero matches and omits correlation.
`smoothness` controls wavelet noise suppression. `protection` only applies
to the multiscale model.

For a plate-solved mono Hα stack, Seiza can select and cache calibrated
MDW DR1 fields. Request `nsns-halpha`, `nsns-oiii` or `nsns-sii` for a
continuum-subtracted NSNS DR0.2 emission-line cutout. Use `shassa` for
broad southern Hα (48 arcsec pixels, scientific and educational use with
credit, commercial permission required). Check the
[survey terms](../docs/design/reference-gradients.md#distribution-and-attribution).
NSNS is CC BY-NC-SA 4.0. Requests send field IDs to Columbia or Swarthmore or sky
coordinates and extent to CDS. Target pixels stay local.

```python
stack, info = seiza.read_image("ha.fits")
height, width = stack.shape
stack_wcs = seiza.Wcs.from_header(info["headers"])
if stack_wcs is None:
    stack_wcs = seiza.solve_image("ha.fits", catalog_dir="data", sip_order=3).wcs
fields = seiza.survey_references("mdw", stack_wcs, width, height, cache_dir="refs")
aligned = []
for field in fields:
    pixels, info = seiza.read_image(field["path"])
    wcs = seiza.Wcs.from_header(info["headers"])
    aligned.append(seiza.reproject(pixels, wcs, stack_wcs, width, height)[0])
survey, offsets = seiza.combine_background_references(aligned)
model = seiza.fit_background(stack, model="wavelet", reference=survey)
```

Each dictionary contains `field`, `url`, `path`, `credit`, `terms`, nominal
MDW or SHASSA `coverage`
(or `None`), `cached` and `sha256`. Pass `plan_only=True` to skip the FITS
downloads and get paths with no checksums. A plan may still fetch the
MDW or SHASSA field index. Supply `mdw_index=path` to use a local copy or `offline=True`
to forbid network access. `max_fields` defaults to 16 per target.
The [batch example](examples/narrowband_reference.py) prints a plan by
default. Add `--catalog-dir DIR` for an unsolved target.

```sh
python examples/narrowband_reference.py a.fits b.xisf --survey mdw --cache-dir refs
python examples/narrowband_reference.py stack.fits --survey nsns-oiii --cache-dir refs --download
```

Use master flats first. If a broad multiplicative response remains and
both images show the same stars, fit it separately. The illumination
model requires consistent measurements at two spatial scales. After
division, refit the additive gradient on the resulting image.

```python
response = seiza.fit_background(stack, model="illumination", reference=survey)
flat = response.correct(stack, mode="divide")
model = seiza.fit_background(flat, model="wavelet", reference=survey)
corrected = model.correct(flat)
```

The polynomial and radial-basis models use deterministic low-noise sample
windows, robust rejection and independent per-channel surfaces.
Automatic mode chooses among polynomial
degrees from held-out sample errors. Use `model="radial_basis"` with
`rbf_smoothing`, or set `allow_radial_basis=True` in automatic mode, for an
irregular thin-plate model. RBF is explicit because background samples can
share real extended emission. `model.correct()` allocates only the corrected
array; a full-size background exists only after `render()`. Pass a boolean
`(H, W)` `mask` to exclude extended objects, dark clouds, registration borders,
or source masks:

```python
model = seiza.fit_background(stack, mask=structure_mask,
                             degree=1, samples_per_axis=12,
                             sample_radius=20)
for x, y, values, dispersion, weight, status in model.samples():
    print(x, y, values, status)
```

To correct an image one tile at a time, pass a rectangle
of it and the position of its top-left pixel to `model.correct_region()`:

```python
tile = np.ascontiguousarray(stack[y:y + 256, x:x + 256])
corrected_tile = model.correct_region(tile, x, y, strength=0.6)
```

`correct_region` takes the same `mode` and `strength` as `correct` and returns
a corrected copy of the rectangle, whose width and height come from the
array's shape. Each sample gets the value `correct` gives it in the whole
image. A rectangle that reaches outside the fitted image raises
`seiza.EngineError`. With `mode="divide"`, a rectangle is refused only when
the divisor is unusable at a pixel inside it, where `correct` refuses the
whole image.

Fitted one channel at a time, the channels of a color image can each pick
a different automatic surface, and the mismatch shows as a color cast toward
the edges. `select_shared_model` chooses one surface from the held-out errors
of every fit, and returns the `fit_background` keyword arguments to fit each
channel again with, or `None` when the fits share no choice:

```python
models = [seiza.fit_background(channel, model="automatic") for channel in channels]
shared = seiza.select_shared_model(models)       # the same automatic settings
if shared is not None:
    models = [seiza.fit_background(channel, **shared) for channel in channels]
```

The output remains linear and may retain negative or greater-than-one values.
Background extraction is not display stretching or color calibration.

## Light deconvolution

Apply the same conservative linear-image restoration as the Rust crate and
CLI to a C-contiguous mono `(H, W)` or RGB `(H, W, 3)` `float32` array:

```python
restored = seiza.deconvolve(stack, psf_fwhm=3.1)
```

`psf_fwhm` is a measured unsaturated-star FWHM in pixels. The defaults use four
damped Richardson-Lucy iterations and blend 35% of the estimate into the input.
Pass `masked=True` for registered images whose missing border samples are
`NaN`: the mask stays in the output and does not darken nearby data. Without
it, non-finite samples raise `seiza.EngineError`.
The returned array remains linear `float32`; no clipping or display stretch is
applied. The operation releases the GIL. Inspect identical stretches for noise,
rings, saturated-star failures, and field-dependent PSF mismatch before using a
stronger `iterations` or `amount`.

### Towards a target PSF across the field

Learned models take an image and nothing else, from any stacker. A
`NoiseModel` opens on the best backend this machine has, and the `Denoised` it
returns keeps what it found, so choosing how much noise to keep costs no second
run:

```python
model = seiza.NoiseModel("noise-v1")          # an installed model, or a bundle's directory
result = model.denoise(stack, progress=report, cancel=stop)
clean = result.blend(high=0.7, low=0.9, scale_px=5.0)
print(result.report.backend, result.report.channels[0].noise)
```

A model whose card asks for it keeps the image's holes from the network: pixels
far below the sky that every frame held, such as hot pixels a dark took too much
of, are filled from their surroundings before it runs and put back after, so the
network never fills one and overshoots into a bright spike. `result.report.holes`
gives the card's settings, or `None` for a model that runs on the image as it is.
A cache of results keys on `report.card_sha256`, the backend, the precision and
`MODEL_OUTPUT_VERSION`: the card names its graphs by their hashes and everything
the image is read by, so the key changes whenever the output could.

A `SharpenModel` brings an image's stars, and everything that is not a star, to
a share of their width. It too takes the image alone, and measures the PSF and
how it changes over the field, the point sources and the noise from it, each
channel's on its own:

```python
model = seiza.SharpenModel("sharpen-v1")
result = model.sharpen(stack, stars=0.46, rest=0.5, rolloff=0.0)
sharp = result.image
print(result.report.channels[0].psf_width_px, result.report.channels[0].points)
```

`model.sharpen_file("stack.fits", "sharp.fits")` does the same from one linear
FITS or XISF file to another, keeping the input's geometry and recording what
ran in the output's header. For a preview, pass `region=(x, y, width, height)`
with a zero-based origin and positive dimensions inside the image. The model
measures stars across the full field, then runs only the tiles that contribute
to the rectangle. The full-size output keeps the original pixels outside the
rectangle and carries the FITS keyword `MDPREV`. Omit `region` for final output.

`stars` and `rest` are those shares: 1 leaves things as they are, and less is
sharper. No star is asked to be narrower than the model's floor in pixels, and a
share left out is the model's own, which `installed_models()` lists under
`sharpen`. `rolloff` holds back the finest part of the change where it lies
under that many times the image's noise, and `hold_noise` its broad part,
between 4 and 16 px, where it lies under that many times the noise the image's
noise has in that band: structure stands over it and stays, and what the model
made of the noise there goes. An image with too few stars to measure a PSF from
raises `TooFewStarsError`.

Where a model's card has a scaled pass (`installed_models()` lists its
`scaled_px` under `sharpen`), an image whose stars are far wider than the model
was trained on is also sharpened binned, by the whole number of pixels a side
that brings its stars nearest `scaled_px`, and the two runs are put together by
scale: the binned run makes the finest detail, the full-size run the rest, and
the stars keep the full-size run's change, so they stay round.
`binned_rest` is the share asked of what is not a star on the binned image (the
card's own when left out), and `full_size_only=True` keeps a run at full size.
`report.channels[0].binned` says how many pixels a side a channel was binned by,
1 where it was not, as when the binned image has too few stars for a PSF. A
cache of results keys on `report.card_sha256`, the backend, the precision,
`stars`, `rest`, `rolloff`, `hold_noise`, `binned_rest`, `full_size_only`
and `MODEL_OUTPUT_VERSION`.

A `StarlessModel` takes an image's stars out, and gives them back as layers that
add up to the image. It reads the image, the noise map made from it, and the
stars the run lists and fits itself: the caller lists the star catalogue's stars
over the image's astrometric solution as (x, y, magnitude) in its pixels, or
none, and `galaxies`, the object catalogue's galaxies over it as (x, y,
semi_major, semi_minor, angle_deg). Each channel's PSF field is measured; the
catalogue stars a first fit shows are taken out, with the stars its detector
finds that the catalogue lacks (the detector's alone with no catalogue), less
the galaxies' own sources; and a model that heals a fit of them reads one the
run makes, which takes no halo about a star within a galaxy.
`report.channels[i].fit` says how (`StarlessFitReport`). An image
with too few stars for a PSF raises `TooFewStarsError`. The whole image is read
about one level and scale, so tiles do not show where they meet:

```python
model = seiza.StarlessModel("starless-v1-x74")
result = model.remove_stars(stack, stars, galaxies=galaxies)
layers = result.kept(halos=0.25)
starless, stars_layer = layers.starless, layers.stars
assert np.allclose(layers.starless + layers.stars + layers.spikes + layers.galaxies,
                   stack, equal_nan=True)
```

`kept` makes the outputs at any shares without running the model again:
`halos` is the share of the stars' halos kept in the starless image (the rest
goes with the stars), and `galaxies` the share of the galaxies kept (the rest
goes to `layers.galaxies`), each 0 to 1 and the model's own, which
`installed_models()` lists under `starless`, when left out. The model sees about
100 pixels about each one, so of the `galaxies` given, one larger than that is
moved as one piece, all that stands over the sky about it; it stays in the
starless image whole when no sky shows about it or it was not given. A caller
that made the fit itself passes it as `fit_starless` and `fit_model`, each
shaped as the image, with `stars` the stars it took out, which are then marked
as given. The published star-removal model is `starless-v1-x74`: install it
once with `seiza.download_model("starless-v1-x74")`.

A comet stack, whose frames were moved to hold the comet still, trails its
stars: no PSF can be measured on it, and none is. Pass its `track`,
((x1, y1), (x2, y2)), the comet's moves from its place in the reference frame
at the stack's first and last moments (`seiza stack --comet` writes the
nucleus as `CMTNUCX`, `CMTNUCY` and the path's ends as `CMTPTHX1` to
`CMTPTHY2`: the track is each end less the nucleus). Each of `stars` is then
marked from s − (x1, y1) to s − (x2, y2) and nothing is fitted, so list the
catalogue's every star whose track crosses the image, off it as well as on
it:

```python
result = model.remove_stars(comet_stack, stars, track=((-40.0, 12.5), (35.0, -11.0)))
```

Seiza can find the stars, galaxies and track itself, as the models were trained
with. `seiza.starless_inputs(path)` reads a linear FITS or XISF file and lists
the star catalogue's stars over the TAN plate solution in its headers (every
star within the field's half diagonal, and a twentieth more, that falls on the
image or within a comet track's reach of it), the object catalogue's galaxies,
and a comet stack's track from its `CMT` cards. `stars`, `star_data`,
`objects`, `nucleus` and `comet_path` replace what it would find or use. An
image with no solution and no `stars` gives none, and `notes` says so: the run
then takes out the stars its detector finds.

```python
inputs = seiza.starless_inputs("stack.fits")
for note in inputs.notes:
    print(note)
result = model.remove_stars(stack, inputs.stars, galaxies=inputs.galaxies, track=inputs.track)
```

`model.remove_stars_file(path, output)` does all of it from one linear file to
FITS files: the starless image to `output`, and the other layers to
`stars_output`, `spikes_output` and `galaxies_output` when given, at the shares
`halos_kept` and `galaxies_kept`, each the model's own when left out. Each file
keeps the input's geometry and says in its header what ran and which layer it
is. It returns a `StarlessFileReport`: the run's `report`, the shares written
and the `notes`.

```python
done = model.remove_stars_file("stack.fits", "starless.fits", stars_output="stars.fits")
print(done.report.channels[0].fit, done.notes)
```

Pass `region=(x, y, width, height)` to preview a zero-based rectangle in
each output. The full-size files carry `MDPREV` and show the input outside
the rectangle. Only the selected pixels form a layer split. The model fits
the whole field and skips distant tiles when keeping all galaxies. Separating
galaxies needs the whole field to measure their extent and surrounding sky.

`seiza.model_backends()` says which backends run here and why the others do not,
and `install_model`, `installed_models`, `verify_model` and `remove_model` manage
the store. `verify_model()` with no name checks every installed model, noise and
sharpening alike, against its card. Invalid tile geometry is refused when
opening or installing a bundle, before loading ONNX Runtime or replacing an
installed model.
`model.denoise_file(path, region=(x, y, width, height))` restores an explicit
preview rectangle in source pixels. The rectangle must be nonempty and fully
inside the source; it cannot be combined with `center=True`. Compressed XISF
may require decoding the full file, but inference runs only on the rectangle.
Use `result.write_preview_linear(path, high=..., low=..., scale_px=...)` to
feed the cached residual through a host's linear processing and stretch stages.
These preview files omit full-frame geometry and WCS. Alternatively,
`result.write_preview_in_context(source, output, high=..., low=..., scale_px=...)`
places the restored rectangle back into the unchanged source before writing a
full-sized preview. Use it to run global background/stretch stages without
a crop-specific contrast change. It retains source WCS and marks `MDPREV=T`. Full-image saving still
requires a separate full-image run; changing blend strengths does not rerun inference.

`model.denoise_file(path, center=True)` previews the center of a linear FITS or
XISF. Its `write_comparison(original, restored)` uses one display stretch for
both outputs. With `center=False`, `write_linear(path)` saves the full result
with geometry and model provenance. On Windows, a DirectML-enabled runtime can
run the `directml` backend. Pass `device_id` to select a DXGI adapter.

`seiza.model_catalog()` lists the published model bundles without downloading
their graphs. `seiza.download_model()` installs the latest noise model Seiza publishes at
downloads.seiza.fyi, and `seiza.download_model("noise-v1-d33")` one by name: it
fetches the model's card and graphs, verifying each by its SHA-256 as it
downloads, and installs it once the card matches the hosted manifest and the
graphs match the card. A name the manifest does not offer raises an error that
lists those it does. `progress=` is called with each step as a dict, its kind
under `"event"` (`"download-progress"` carries `name`, `downloaded` and `total`
bytes on the wire, and `written` once decompressed), as the C ABI's callback
has it. The files stay in the download cache, so installing the model again
needs no network; `cache_dir=` moves that cache, and `base_url=` reads another
copy of the hosted models.
Models run through ONNX Runtime, which the wheel does not carry.
`pip install seiza[ml]` brings the `onnxruntime` package, whose library Seiza finds
for itself; `library=` or `SEIZA_ONNXRUNTIME` names another. Microsoft's builds
report to Microsoft unless told not to, and Seiza tells them not to before it loads
the library, so a program that imports `onnxruntime` itself should first set
`ORT_DISABLE_TELEMETRY=1`.

`deconvolve_field` runs the same damped update with the PSF a
`PsfField` measured, which varies across the image, and deconvolves towards
a round Gaussian target `T` rather than a point. `RemainingKernel` holds the
blur `R` between them, with `P = T ∗ R`, on a grid of nodes, each node's
stamp deconvolved by `T`:

```python
field = seiza.PsfField.measure(stack)
kernel = seiza.RemainingKernel(field)               # the field's best round PSF
sharper = seiza.deconvolve_field(stack, kernel, iterations=8, amount=0.6)
check = seiza.reblur_consistency(sharper, stack, sigma, kernel)
print(check.channels[0].reduced_chi_squared, check.channels[0].spectral_flatness)
```

Give `target_fwhm=` for one FWHM in pixels everywhere, never below 1.5, or
`target_ratio=` for a fraction of the local FWHM; with neither, the target
is the field's narrowest local FWHM, which corrects tilt and elongation
without sharpening the field's best part. `node_spacing` (256) sets how
finely the kernel follows the field. `kernel.blur(image)` blurs an image by
`R`, each source pixel by its own kernel, and `kernel_at(x, y)` returns the
kernel there.

`reblur_consistency(output, input, noise, kernel)` needs no truth: blurred
by `R`, a sound estimate gives its input back to within the input's noise.
`noise` is the input's per-pixel σ, such as `sqrt(variance)` from a stack;
non-finite or zero entries, such as saturated cores, are left out. Each
channel reports the reduced χ² of the residual, near 1 when it is the
input's noise, its power in eight radial frequency bands, and their
`spectral_flatness`, 1 for a flat spectrum.

<a id="photometric-colour-calibration"></a>
## Photometric color calibration

`calibrate_color` fits per-channel gains for a linear RGB image from Gaia DR3
star colors: each star's instrumental color is fitted against Gaia BP−RP,
and the gains render a star of the white reference's color (the Sun's by
default) neutral, while neutralizing the sky background.

```python
import seiza
from astropy.io import fits

header = fits.getheader("stack.fits")
wcs = seiza.Wcs.from_header(header)
gaia = seiza.gaia_photometry_cone(56.75, 24.10, radius_deg=4.8)  # ESA archive; keep it
# Or offline, from the hosted catalog (about 460 MB, fetched once):
path = seiza.fetch_catalogs(["stars-gaia-photometry.bin"])["stars-gaia-photometry.bin"]
gaia = seiza.gaia_photometry_catalog_cone(path, 56.75, 24.10, radius_deg=4.8)  # file or directory
calibration = seiza.calibrate_color(rgb, wcs, gaia)               # rgb: (h, w, 3) float32
print(calibration.gains, calibration.red_fit, calibration.blue_fit)
calibrated = calibration.apply(rgb)
```

Use `fetch_catalogs("gaia-dr4-solver")` for only the solver and its annotations (2.63 GB download). Blind patterns reach G16 and the verification catalog reaches G17. The optional `gaia-dr4-solver-g20` selection uses the same index with the DR4 G20 verifier once published. Fetch a regional XP or science filename from the v6 manifest individually. Installed flat XP packs load beside the science catalog.

Pass `gaia_release="dr4-g17"` to `fetch_catalogs()` for the v6 all-sky
core. G17 science files read optional order-3 XP packs from the sibling
`gaia-dr4.xp/` directory. Cone results include the sampled spectrum when
a pack contains that source. The default release remains the G13 bundle.

`gaia_dr4_catalog_cone(path, ra, dec, radius_deg, max_mag=20.0)` reads a
[regional Gaia DR4 science catalog](../docs/design/gaia-dr4.md) offline. Pass
`fetch_xp=True` to fill missing spectra from local data, Seiza's published
XP packs, and then ESA. A source without XP keeps its astrometry and photometry.

Use `seiza.gaia_dr4_xp_live([source_id])` to look up XP by source ID through
the same sources. The result contains `wavelengths_nm` and `spectra`, keyed by
integer source ID. Missing spectra have no entry. Use
`gaia_dr4_xp_color(**result["spectra"][source_id])` to calculate XYZ.
For a star with XP, `gaia_dr4_xp_color(**star["xp"])` returns its CIE XYZ
flux and an upper bound on each axis's standard error. A missing visible flux
sample raises `ValueError`. A missing uncertainty leaves the XYZ result
available with `xyz_error_upper_bound=None`.
The result contains `coverage` (the bounding cone), `healpix_cell` (an order and
NESTED pixel for a shard, otherwise `None`), `epoch`, `wavelengths_nm`, and `stars`. Each
star includes G, BP, RP, flux-to-error ratios, proper motions, and the
measured parallax and error in mas. When available, `gsp_phot_distance`
contains `distance_pc`, `lower_pc`, and `upper_pc`, and `xp` contains
`flux` and `flux_error` samples. A query beyond the regional coverage raises
`ValueError`. Pass the same file as `catalog` to `calibrate_color_image`
or `calibrate_and_stretch` to use its DR4 photometry and mean XP spectra.
Pass the observation's Julian year as `epoch` to propagate DR4 positions
from J2017.5. DR4 fits weight the retained comparisons by their catalog
and aperture sky uncertainties. `calibration.prediction_counts` gives the
fitted [XP, color-model] counts for R/G and B/G. The DR4 default fit limit
is three magnitudes brighter than the file's depth.

`rgb, xp, modeled = seiza.tint_dr4_stars(mono_star_layer, wcs, catalog,
spectral=spectral, epoch=2026.9)` colors a linear monochrome star layer through
the supplied filter/sensor curves. The default uses Chroma RGB on an IMX571.
The counts refer to matched catalog sources. XP must cover the instrument
response, with a conservative integrated S/N of at least five in each channel.
Stars without a qualifying spectrum use BP−RP. Unmatched patches retain their
monochrome intensity.

`fit_bp_rp_range` (default `(0.0, 1.8)`) sets the color range of the stars
used in the fits, `rejection_sigma` (default 3) sets outlier rejection,
`minimum_stars` (default 20) sets the minimum stars required, and
`calibrator_max_g` sets the faintest Gaia G magnitude allowed for a calibrator
(defaulting to two magnitudes brighter than the faintest input row).
`calibration.measurements` lists every measured star with its position, `g`,
`bp_rp`, R/G/B `flux`, and `used` (whether the red and blue fits kept it).

`spectral=` switches to spectrophotometric calibration: each star's colors are
predicted through the channels' filter and sensor curves, and the fits solve
only for each channel's scale (`calibration.model` is then `"spectral"`, and
each fit's slope is 0). Specify a curve from `seiza.SPECTRAL_CURVE_NAMES` or
supply `[nanometers, value]` points:

```python
spectral = {"passbands": [
    {"filter": "chroma-27041-red", "sensor": "sony-imx571"},
    {"filter": "chroma-27042-green", "sensor": "sony-imx571"},
    {"filter": "chroma-27043-blue", "sensor": "sony-imx571"},
]}
calibration = seiza.calibrate_color(rgb, wcs, gaia, spectral=spectral)
```

For narrowband channels, give each passband a `line_nm` and set
`"white": "equal_line_flux"` so lines of equal flux scale equally.
A star is modeled as a black body at the temperature for its Gaia color:
`seiza.gaia_black_body_temperature(bp_rp)` returns its temperature, and
`seiza.spectral_star_temperature(bp_rp)` returns the main-sequence temperature
used when `"stars": "dwarf_sequence"`. With the optional
`stars-gaia-spectra.bin` installed,
`seiza.gaia_spectra_catalog(path, wcs, width, height)` reads the Gaia XP
spectra of stars in the image; pass them as `"xp_spectra"` to predict those
stars from their own spectra.

Without a `"space"`, a calibrated image stays in the camera's red, green, and
blue channels, which do not match standard display primaries. Set `"space"` to
`"srgb"`, `"display_p3"`, or `"rec2020"` and `calibration.apply` also converts
the image into that space using a matrix fitted from the passband curves to the
CIE 1931 color-matching functions. The white reference stays white and keeps
its brightness. A color outside the target space is desaturated toward gray at
the same luminance. `calibration.space` and `calibration.matrix` report the
space and matrix by rows. `"space"` requires `"white": "star"` because
narrowband palettes use false color.

`calibrate_color_image` and `calibrate_and_stretch` look up the Gaia stars
directly from rows or the offline catalog and do not raise when calibration
cannot run: the outcome explains why (`no_solution`, `no_catalog`, `no_stars`,
`too_few_stars`, `not_rgb`, `invalid_options`, `fit_failed`) and leaves the
image uncalibrated. `calibrate_and_stretch` then display-stretches the image.
Once calibration runs, any unlinked stage is switched to linked so the color
balance survives, and `result.linked_stages` lists those stages. For an image
made from a solved frame, `Wcs.transformed` carries the frame's solution
through the pixel mapping (zero-based, with pixel centers on whole numbers);
here is a half turn on a 1300 × 1100 grid and a crop at `(40, 60)`:

```python
wcs = frame_wcs.transformed(((-1.0, 0.0), (0.0, -1.0)), 1299.0 - 40.0, 1099.0 - 60.0)
result = seiza.calibrate_and_stretch(
    rgb,
    wcs,
    catalog=path,  # or gaia=rows; None searches the installed catalogs
    stretch={"model": {"type": "auto-mtf", "target_median": 0.25, "shadows_clip": -2.8},
             "color_strategy": "linked", "max_analysis_samples": 200000},
)
print(result.calibration.status, result.calibration.reason)
display = result.image  # (h, w, 3) float32 in [0, 1]
```

A sensor clips each channel at full scale, and a stack scaling each frame's
channels separately can leave a clipped star core at different levels across
channels, which color gains then tint (often blue). A live stack
records where its frames' raw pixels clipped: `stacker.clipped_fraction()`
returns each pixel's clipped share of its observations, from 0 to 1, as a
`(h, w)` array, or `None` when no frame clipped or the saturation level is
unknown (it comes from `SATURATE`, `SATLEVEL`, or the frames' integer
encoding). Pass it as `clipped=` to `calibrate_and_stretch`, or to
`seiza.neutralize_clipped(calibrated, clipped)` after `calibration.apply`,
and those pixels come out neutral: each pixel's channels rise toward its
brightest, fully from a share of one half, and the map is feathered over a
few pixels so a white core fades into its star's halo. A drizzled stack takes the live
stack's map as it is; each of its pixels reads the map pixel it lies in.

## Image stacking

`StackOptions(comet={"positions": [...]})` stacks on a comet. Each frame is
registered on the stars, then moved by the comet's motion along the track since
the reference frame, so the comet holds still and the stars trail for
`reintegrate` to reject. Each position gives the nucleus on the reference's
grid at a moment: `{"julian_date": ..., "x": ..., "y": ...}`, the date in UTC.
Two or more are needed; between them the comet moves in a straight line, and
beyond them it keeps the nearest pair's rate. Only differences matter, so a
track that is off by the same amount everywhere stacks as well as a true one.
The reference and every frame need a `DATE-OBS` or `DATE-AVG` card, so frames
are pushed as files.

```python
track = {"positions": [
    {"julian_date": 2460961.0156, "x": 3113.4, "y": 2074.2},
    {"julian_date": 2460961.0573, "x": 2937.6, "y": 2093.6},
]}
stacker = seiza.LiveStacker(lights[0], options=seiza.StackOptions(comet=track))
for light in lights[1:]:
    frame = stacker.push_fits(light)
    print(frame.comet_shift, frame.comet_nucleus_offset)
```

`comet_shift` is how far the frame was moved, and `comet_nucleus_offset` how
far its nucleus then lay from the reference's, both in the sensor's pixels: a
track that fits leaves offsets of a few tenths of a pixel that do not grow with
the shift. `seiza.locate_nucleus(image, x, y, radius)` finds the centre of a
coma near a position, to mark a comet in two frames or check one. An expanding
canvas refuses a track.

`StackOptions(track_clipping=False)` skips raw saturation-mask work when no
clipping-fraction map is needed. The default is `True`, exposed by the
`track_clipping` attribute. Disabling it changes no image samples but makes
`LiveStacker.clipped_fraction()` return `None`, also after saving and reopening
a context. Keep tracking enabled when using the map for colour calibration.

The wheel includes the same linear calibration, registration, normalization,
and online rejection engine as the Rust crate and CLI. Batch stacking accepts
FITS paths and writes an unstretched linear `float32` FITS result:

```python
options = seiza.StackOptions(
    normalization="local-background",
    local_tile_size=256,
    demosaic="vng",
    maximum_drift_pixels=256.0,
    maximum_drift_fraction=0.15,
)
result = seiza.stack_fits(
    sorted(light_paths),
    "stack.fits",
    options=options,
    bias="master-bias.fits",
    dark="master-dark.fits",
    flat="master-flat.fits",
)
for frame in result.frames:
    print(frame.source, frame.accepted, frame.reason, frame.registration_rms_pixels)
```

`normalization` is `"none"`, `"global"` (the default), `"local"`, or
`"local-background"`, which keeps one gain per channel and matches each tile's
background to the reference's to reduce seams. Offsets use the median of
differences at corresponding sky positions, after applying the gain, so
shared nebular structure cancels before the background fit. On an expanding
mosaic canvas, which keeps the first value each sample received, the live pass
fits one background offset per frame instead, so the stack does not take on
the sky of whichever frames filled the canvas first. Mosaic
reintegration builds this reference from the best exposures covering each
part of the sky, up to twenty per sample. It preserves their recorded spatial
corrections and fits remaining additive differences, keeping the gains and
shared sky structure. `demosaic` chooses
how one-shot-colour frames are demosaiced: `"vng"` (the default) keeps each
star's colour across its profile, `"mhc"` gives slightly sharper stars but rings
around small ones, and `"bilinear"` is fastest. `registration_model` is
`"similarity"`, `"affine"`, or `"quadratic"` (the default, as in the CLI),
which fits a polynomial to follow lens distortion, for example across a
meridian flip, and the differential atmospheric refraction that squeezes a
wide field as its target sinks; a frame with too few stars for its model keeps
the similarity. `weighting` is `"equal"` (the default) or
`"inverse-noise-variance"`, which weights each frame by the reference frame's
noise over its own, squared. The CLI's Bayer drizzle option is not yet exposed
here.

Under noise weighting, each accepted frame's `noise` and `weight` list one
value per channel, and `LiveStacker.reference_noise` gives the reference
frame's noise, the unit of the weights; under equal weighting they are empty.
`seiza.frame_noise(image)` measures any linear array the same way, pixel by
pixel; [comparing finished masters](#comparing-finished-masters) needs
`seiza.noise_at_scale`. Each
accepted frame's `mapping`, and `LiveStacker.reference_mapping` for the
reference, is a dict of its registration and normalization, to keep beside
the frame. Superpixel mappings include `channel_sites`, three `[x, y]`
offsets in source pixels in RGB order. Saved contexts retain these offsets,
so crop extraction from equally prepared source frames keeps colours aligned.

`disposition.resample(image, interpolation="lanczos3")` resamples another
image of the frame's size onto the stack's grid by that frame's registration
alone, without its normalization: its dark, a mask or a defect map. It
resamples as the stack did, warp and channel sites included, and leaves NaN
where the image does not reach. A rejected frame has no mapping to resample
by, and raises `ValueError`.

`LiveStacker.open_prepared_fits(path)` opens a stack from a frame already
calibrated and debayered, keeping its FITS header cards, so you can correct a
frame between calibration and registration; push later frames as arrays.

Without a `dark`, `stack_fits` learns the sensor's hot and dead pixels from up
to 16 of the lights and repairs them in every light before debayering and
registration, as the CLI's `--defects auto` does: a defect stays on its pixel
while dithering or drift moves the sky, so a pixel counts only when it stands
out in most of the lights, and never when its neighbours rise as a star's do.
`defects="on"` does so with a dark as well, for the defects its master leaves,
and `defects="off"` never. `seiza.detect_defects(paths, bias=..., flat=...)`
gives the map on its own, a `DefectMap` with `width`, `height`, `frames` (the
lights examined) and `pixels`, raw-frame indices `y * width + x`. A steady hot
pixel's `excess` over its neighbours, learned at `exposure_seconds`, is
subtracted from each light as a dark would subtract it, so a star the dither
carries onto it keeps its core; dead and wandering pixels take the median of
their neighbours. Pass the map as
`StackOptions(defects=...)` to any stack, or build one from a known list with
`DefectMap(width, height, pixels)`. Its `sigma` (5), `persistence` (0.6, the
fraction of lights) and `maximum_frames` (16) are the CLI's.

The first light is the reference unless `reference="auto"`, which scores every
light and takes the best, as the CLI's `--reference auto` does. The result's
`reference_light` names the light used. `seiza.choose_reference(paths)` gives
the same choice on its own: its `reference_path`, a `ranking` of the scored
lights' indices, best first, and each light's `scores`.

Pass `select=True` to keep only the lights that are not outliers and weight
each kept light by its noise and its stars' spread, as the CLI's `--select`
does. A light is turned away when, against the batch's own lights, its
starlight is too faint (cloud, haze), it has too few stars, its stars are too
elongated (wind, guiding) or too spread out (focus, seeing). Each kept light's
inverse-noise weight is multiplied by the reference's PSF area over its own:
noise variance times PSF area is the weight that gives faint stars the most
signal to noise. The best kept light becomes the reference, equal weighting
becomes inverse-noise, and `result.selection` reports every verdict:

```python
result = seiza.stack_fits(lights, "stack.fits", select=True)
for path, frame in zip(lights, result.selection.frames):
    if not frame.kept:
        print(f"{path}: {frame.reason} ({frame.value:.3f} against {frame.limit:.3f})")
print(result.selection.expected_snr_gain)
```

`seiza.select_frames(choice.scores)` gives the same verdicts on their own, with
keyword arguments for each limit (`minimum_relative_score`,
`eccentricity_sigma`, `maximum_eccentricity`, `psf_area_sigma`, ...). Each
score now also carries `psf_area`, its bright stars' median flux over peak,
and `eccentricity`, that of their mean shape: the stretch they share, which
guiding, wind and trailing give, while noise and neighbours cancel. For a live stack, pass the kept lights' factors to
`LiveStacker.set_frame_weight_factors([(path, factor), ...])` before pushing
them.

To stack each filter onto the same grid, pass every run the same
`reference_image`, as the CLI's `--reference-image` does. It sets only the
alignment grid and WCS; the reference light still sets normalization and noise
weighting, and every light listed is stacked, that one included. With
`reference="auto"`, if the best light does not align to the reference image,
the next-best lights are tried in turn, up to five in all. The reference image
is not calibrated and adds no pixels unless it is also listed as a light. It
must have the lights' channel count:

```python
for name in ["red", "green", "blue"]:
    seiza.stack_fits(lights[name], f"{name}.fits", reference_image="common.fits")
```

`LiveStacker.open_fits_with_reference_image(reference_image, channel_reference)`
does the same for a live stack. It starts with no frames, so push the channel
reference like every other light; `reference_integrated` is then false.
`LiveStacker.open_fits_with_reference_image_candidates(reference_image,
channel_references)` takes several lights, best first, and uses the first that
aligns. It returns the stack and a selection naming the light used and why
each earlier one was skipped:

```python
choice = seiza.choose_reference(red_lights)
best = [red_lights[index] for index in choice.ranking[:5]]
stacker, selection = seiza.LiveStacker.open_fits_with_reference_image_candidates(
    "common.fits", best
)
for index, path, reason in selection.skipped:
    print(f"{path} did not align: {reason}")
stacker.push_fits(selection.path)
```

For separate filter mosaics on one grid, first plan an expanded stack covering
the desired field, then use its `open_fits_on_canvas` method:

```python
options = seiza.StackOptions(normalization="global")
ha = seiza.LiveStacker.open_fits_expanding(ha_paths, options=options, flat=ha_flat)
oiii = ha.open_fits_on_canvas(oiii_paths, options=options, flat=oiii_flat)
sii = ha.open_fits_on_canvas(sii_paths, options=options, flat=sii_flat)
for stack, paths in [(ha, ha_paths), (oiii, oiii_paths), (sii, sii_paths)]:
    for path in paths:
        stack.push_fits(path)
```

Each stack starts empty. Only its own lights contribute pixels, calibration,
normalization and noise weighting. The canvas's dimensions, panel geometry,
lens correction and WCS (when available) are shared. A stack reopened with
`open_context` can also supply the canvas. Saving a context requires accepting
at least one light first.

`open_fits_on_canvas(paths, *, options=None, bias=None, dark=None, flat=None,
dark_exposure_seconds=None, cancel=None)` never grows the source canvas:
samples outside it are cropped and missing channel coverage stays empty.
Plan the full desired footprint first, and use the same bin factor for every
channel. The first supplied light anchors that channel's brightness; lights
without photometric overlap are retried after connecting panels join. Failed
joins are rejected when pushed. Cancellation and input/calibration errors abort
construction without changing the source stack.

For a repeatable mosaic, use `order = seiza.mosaic_order(paths)` and pass
`[paths[i] for i in order]` to planning and pushing. Apply the same indices
to any session assignments. This reads capture times newest first with
undated frames last and breaks ties by path.

`LiveStacker.open_fits_expanding(paths)` grows the canvas past the anchor to
hold every connected, overlapping light, as the CLI's `--reference expand`
does: mosaic panels, including ones that connect only through other panels,
or a dithered stack whose edges should be kept. The first path anchors the WCS
and photometric scale, so put `choose_reference`'s choice first to anchor on
the clearest light. Lights may differ in rotation by any amount. A light that
cannot join, such as one of another target, comes back rejected with the
reason; `StackError` is raised only when nothing joins the anchor. The stack starts empty; push every light, the
anchor included:

```python
from pathlib import Path

anchor = seiza.choose_reference(panel_lights).reference_path
order = [anchor] + [path for path in panel_lights if Path(path) != anchor]
options = seiza.StackOptions(
    normalization="local-background",
    registration_model="quadratic",  # warps frames across a meridian flip
)
stacker = seiza.LiveStacker.open_fits_expanding(
    order, options=options, dark="master-dark.fits", flat="master-flat.fits"
)
dispositions, report = stacker.push_fits_pipelined(order)
stacker.finish("mosaic.fits")
```

`max_canvas_megasamples` (256 by default) bounds the canvas's pixels times
channels; a run peaks at about 40 bytes per sample. When the panels' overlaps
show one lens distortion bending them all, planning undoes it and
`stacker.expanded_lens` describes it as a dict (its axis, coefficients,
largest shift in pixels, and the overlaps' residual with and without it);
otherwise it is `None`. The dict's `sensor_regions` holds nine cells in
sensor row order, or `None` after resume. Each cell gives `panels` with at
least 12 inlier pairs, the largest local `rms_pixels` in native anchor
pixels and its `pairs` count. Unsupported cells are `None`.
`stacker.expansion_planning_notes` lists what planning
noted: first, when lights did not join the canvas, how many, and the most that
those matching a panel overlapped it against `minimum_overlap`; then why it
skipped fitting one lens to every panel, or why it kept its first plan when the
lens-corrected one failed. Unless `options` set `minimum_overlap`, a light
joins the canvas sharing 0.05 of its footprint with it, as with the CLI's
`--reference expand`; a fixed reference needs 0.60. A mosaic planned for 10%
overlap lands nearer 9%, and a minimum of 0.1 can leave every panel but the
anchor's off the canvas. `cancel`, a callable, is
asked before each light is planned, and Ctrl-C also stops planning. Drizzle is
not supported on an expanded canvas. See the CLI documentation for how panels
are matched and what the result looks like on real data.

`stacker.pipeline_memory` gives what preparing frames needs, frame by frame,
for planning memory: `worker_bytes` for each worker, `integration_bytes` for
the frame being integrated, and `sequential_bytes` for one frame at a time. A
frame joining an expanded canvas is resampled onto only the part of the canvas
it covers, so it is costed at the largest frame planning read, at any rotation
and scale the acceptance admits, rather than at the canvas's size; a derived
`workers` count follows the same sizes. On a four-panel mosaic of 88
megapixels from 26-megapixel frames, each worker is costed at 2.4 GiB rather
than the canvas's 6.5 GiB.

Lens-corrected mosaics preserve each panel's sky projection even with
`registration_model="similarity"`, including new exposures added after
planning or reopening a saved context. Older saved lens-corrected contexts
without panel projections can still be replayed; replan from the source lights
before adding new exposures.

For live integration, construct from a FITS path or a C-contiguous mono/HWC
RGB NumPy `float32` array. An array-based stacker accepts only already-linear,
calibrated arrays through `push()`. A path-based stacker can use `push_fits()`
for its configured calibration path or `push()` for caller-prepared arrays. A
stacker keeps that input mode after checkpointing. Both methods return a typed
admission decision, and a rejected frame never mutates the accumulator:

```python
stacker = seiza.LiveStacker.from_array(reference, options=options)
for frame in incoming_arrays:
    disposition = stacker.push(frame)
    if not disposition.accepted:
        print(disposition.reason)

preview_state = stacker.snapshot()  # immutable copy
linear_mean = preview_state.image
coverage = preview_state.coverage
final = stacker.finish("stack.fits")  # consumes the live accumulator
```

On a weighted stack, `snapshot.weight_sum` gives the sum of the accepted
weights at each sample as a `float32` array with the same shape as
`snapshot.coverage`. It is a copy. If no separate weights were stored,
`weight_sum` is `None` and the coverage counts give the depth. For a
mono master, pass the resulting grid as `depth` to `FusionInput.prepare`
to account for differences in depth across the field.

To save the stack so far and keep going, call `stacker.write_fits(path)`,
which copies only the mean, or `write_fits(path)` on any `StackSnapshot`,
including one from `reintegrate()`. Both write linear `float32` FITS (XISF for
a `.xisf` path) with the reference frame's WCS, and refuse a path that is one
of the stack's inputs or masters.

Both also write the frames' summed exposure as `LIVETIME` and the filter they
share as `FILTER`, which a snapshot has as `total_exposure_seconds` and
`filter`. Each is left out, and `None`, unless every accepted frame's file
gives it, and the filter when they differ; frames pushed as arrays give
neither. A drizzled stack and a saved context keep them too.

`stacker.state()` describes the stack: its size and counts, a
`configuration_fingerprint` of its options, masters and input mode (to check
that a resumed stack is the one you meant), its `input_mode`, the
`input_paths` it has used, its `reference_frame` (role, master flag, signature
and calibration state), its `reference_image_path`, and
`reintegration_unavailable`, which says why `reintegrate()` would fail, or is
`None`. `stacker.set_calibration_fits(bias=..., dark=..., flat=...)` replaces
the masters for frames pushed from then on; frames already stacked keep the
calibration they had. Every file is read and checked against the reference
before anything changes, and passing none clears the masters:

```python
stacker.set_calibration_fits(dark="master-dark-300s.fits", flat="master-flat.fits")
print(stacker.state().configuration_fingerprint)
stacker.write_fits("so-far.fits")
```

When the paths are all known — a finished session rather than a live one —
`push_fits_pipelined()` prepares several frames at once while integrating in
the order given, so the result is identical to pushing them one at a time. It
measured 2.0x faster on local storage and 3.0x with a 300ms read latency:

```python
dispositions, report = stacker.push_fits_pipelined(paths)
print(report)  # PipelineReport(integrated=..., rejected=..., failed=...)
```

A path that cannot be read, or that repeats one already stacked, comes back in
place with `accepted` false and a reason rather than raising, so one bad path in
a night's listing does not lose the rest — check `report.failed` rather than
reading a clean return as success. Pass `workers=` when the frames arrive over a
network, since the library cannot tell a network mount from a local disk, and
`normalized_full_scale=65535.0` when the set mixes PixInsight XISF frames with
16-bit camera data.

Before pushing a light under masters you chose yourself, ask whether they
accept it. `validate_calibration()` raises `StackError` naming the reading that
failed and the tolerance in force; `compatible_calibration()` answers the same
question as the masters it would keep and why it would drop the rest. Pass the
`MatchTolerances` you matched the masters under, so both judge with your gate:

```python
light = seiza.FrameSignature(width=6248, height=4176, channels=1, rotation_deg=113.8)
wide = seiza.MatchTolerances(rotation_deg=180.0)
stacker.validate_calibration(light, wide)        # None, or raises StackError
kept, dropped = stacker.compatible_calibration(light, wide)
```

For flats taken at a different gain or offset, opt in with
`MatchTolerances(allow_flat_gain_offset_mismatch=True)` and pass it as
`StackOptions(match_tolerances=...)`. Use this only after verifying that
the camera's normalized flat response transfers across those settings.
The loaded master flat must record `DARKSUB=T`; normalization alone does
not qualify. Build it with flat-darks matching the flats' gain, offset,
readout mode and exposure. Light darks still need to match the lights.
The option also permits selecting different-gain flats in `plan_calibration`,
but never mixes different gains within one master or relaxes dark-flat
selection. Saved contexts and reintegration retain the policy.

Telescope names (`TELESCOP`) are free text from the capture software's
equipment profile. They match ignoring case, with each run of spaces,
underscores, `?` and non-ASCII characters read as one space, so
`William?Optics Pleiades?111` (a profile name's non-ASCII spaces as a FITS
header writes them) matches `William Optics Pleiades 111`. After a profile
was renamed, opt in with `MatchTolerances(allow_flat_telescope_mismatch=True)`
once you know the flat was shot through the same optics. Focal length,
filter and rotator checks still apply, flats averaged into one master must
still agree with each other, and saved contexts retain the policy.

`StackOptions(maximum_registration_rms=2.0)` sets an absolute registration
limit in original sensor pixels. There is no running-median RMS gate.
Plate-solve RMS measures a different fit and does not establish that a
similarity transform aligns mosaic panels. `registration_model="quadratic"`
can model curvature a similarity transform cannot; inspect alignment before
choosing it. `interpolation="lanczos3"` resamples each frame through Lanczos-3,
clamped against ringing at high-contrast edges: sharper than the default
`"bilinear"`, and the CLI's default. Rejections include the actual reason.
Fraction thresholds accept equality, and their messages preserve the precision
of the measured fraction.

Passing `tolerances` replaces the stack's own whole: a field you leave unset
takes the built-in default, not the stack's value. Both calls raise
`StackError` for a tolerance that is NaN, infinite, negative, or a rotation
above 180 degrees, which already accepts any angle.

The stack judges every light it is given under its own gate, so give it the
same one, or the light is refused when you push it.
`StackOptions(match_tolerances=...)` sets the gate a stack opens with, which
also judges the reference. `set_match_tolerances()` changes it for the lights
pushed after, and `match_tolerances()` reads it back. Each admitted frame keeps
the gate it was admitted under, and `reintegrate()` judges it by that gate, so
you can widen the gate for one light and narrow it again after:

```python
stacker.set_match_tolerances(wide)
stacker.push_fits("light-113.8deg.fits")
stacker.set_match_tolerances()                   # the defaults again
```

A rotator's angle can be wrong for the question a flat asks: after a re-home
it can read the same angle for another position. When you have measured which
flats a light's pixels follow, by plate solving it or fitting its sky against
the candidate flats, give that angle as `light_rotation`, and the gate compares
it in place of the light's recorded angle. `"unknown"` compares the light at no
angle, so any flat angle passes; `"recorded"` is the default. The flats keep
their recorded angles, and `plan_calibration` reads it the same way:

```python
stacker.set_match_tolerances(seiza.MatchTolerances(light_rotation=3.5))
stacker.match_tolerances().light_rotation        # 3.5
```

With the default recorded angles, a decoded light can use the same flat
after a meridian flip. Core checks opposite pier sides or, for ASIAIR mono
lights without both sides recorded, the sky angle and the detector pattern
against the bias and flat. The flat stays in sensor coordinates. This
applies to stacking and calibrated background checks. Metadata-only
planning stays strict. A physical camera turn that went unrecorded can
still be ambiguous. Supply the measured mechanical angle when available.

For a completed batch, `stacker.finish_reintegration(sigma_low=3.0,
sigma_high=3.0, scratch_directory=None)` consumes the stack and returns the
same `StackSnapshot` and per-frame diagnostics as `reintegrate()`. It releases
the live accumulator before replay allocates its output buffers (16 bytes per
CPU sample, or 20 with inverse-noise weighting, plus clipping fractions).
After replay starts the stack is finished even if replay fails; capture its
`report_context()` first if needed. The returned snapshot retains reference
headers and protects all input paths when writing. `reintegrate()` keeps the
stack available for further pushes.

Stack snapshot writes, final output paths and saved contexts reject paths
that refer to an input frame or calibration master, including hard-link
aliases. Reusing a frame through a hard link is also rejected as a duplicate.

A stacker built from FITS or XISF paths can integrate its admitted frames again
from their files, with leave-one-out rejection that removes trails the online
pass kept, and can drizzle that integration onto a finer grid as WBPP's
DrizzleIntegration does. Bayer frames drizzle each photosite into its own
colour:

```python
replayed = stacker.reintegrate()            # StackSnapshot; the live stack is unchanged
integrated, drizzled = stacker.reintegrate_drizzled(scale=2)
drizzled.write_fits("drizzle-2x.fits")      # reference WCS scaled to the grid
weights = drizzled.weight                   # drop area times frame weight
```

Each of those reads every frame from its file and prepares it again. Calling
`stacker.retain_frames_for_reintegration(scratch_directory=...)` before pushing
frames keeps each admitted frame's registered image on disk as it is stacked,
about four bytes per pixel per channel for each frame, so a reintegration reads
that instead and gives the same result sooner.

`reintegrate(frames=paths)` integrates only the admitted frames read from those
files, in that order. Each is normalized and weighted as in a reintegration of
every frame, against the same background reference, so stacks of disjoint
subsets share one grid and one normalization and differ only by their frames.
With retained frames, one registration serves any number of subsets:

```python
stacker.retain_frames_for_reintegration(scratch_directory="/nvme/scratch")
...                                         # push every frame of the night
half_a = stacker.reintegrate(frames=paths[0::2])
half_b = stacker.reintegrate(frames=paths[1::2])
noise = half_a.image - half_b.image         # independent noise, same sky
```

A path the stack did not admit, an empty list or a frame named twice raises
`StackError`.

For large mosaics, pass an existing writable directory on a disk with room
as `scratch_directory` to reintegration. An unusable explicit directory is
an error. With the implicit system temporary directory, cache failure may
fall back to reading whole frames and require substantially more RAM.
Mosaic scratch images and their background sample files store only the
registered footprints and intersecting sample tiles.

`StackOptions(bin_factor=2)` (or 3, or 4) area-mean bins each light after it is
calibrated, repaired and debayered, before registration, so a large sensor or a
mosaic stacks quickly and in a quarter (or a sixteenth) of the memory. Pixel
options keep their meaning in the sensor's pixels, and `registration_rms_pixels`
reports in them; the live view, snapshots and each frame's mapping (which then
carries `"bin_factor"`) are on the binned grid, and `measure_depth()` says what
the stack was binned by, since binning lowers each pixel's noise. Bayer drizzle
needs single photosites, so it is refused with a bin factor above 1. With an even
bin factor, `demosaic="superpixel"` makes each 2x2 cell of a colour sensor one
pixel, about ten times faster than VNG; registration reads each colour from where
its photosite lies, so the stack's colours line up. When the session is done,
reintegrate the same frames at full resolution without registering them again:

```python
options = seiza.StackOptions(bin_factor=2, normalization="local-background")
stacker = seiza.LiveStacker("light-001.fits", options=options)
...                                         # push the rest as usual
full, refined, rms = stacker.reintegrate_full_resolution()
full.write_fits("stack-full.fits")          # WCS carried to the sensor's grid
```

Each frame's transform is carried exactly from the binned grid, and with
`refine=True` (the default) a single field refits it against stars detected at
full resolution, as registration would find them there; a mosaic refits unwarped
frames against the canvas the other frames build at full resolution. Frames
with a panel warp keep it; when all frames have warps, the unnecessary refit
and its input reads are skipped. `refined`
counts the frames refitted and `rms` is the median registration RMS in the
sensor's pixels, or None when no frame's is known. A superpixel stack is
demosaiced with VNG at full resolution. For a quicker look,
`reintegrate_drizzled(scale=2)` on a stack binned by 2 drops each frame's sensor
pixels onto the sensor's grid, with rejection decided at the binned resolution.

Frames calibrated, registered and normalized somewhere else, one size on one
pixel grid with uncovered samples as NaN, take the same rejection through
`integrate_registered_frames`. It reads each file once, keeps its samples in a
scratch file inside `scratch_directory` (the system temporary directory by
default; four bytes per sample, removed when it returns), runs the three passes
over those files in bands of rows, and registers nothing again;
`frame_weights` gives one weight per channel for each frame:

```python
stack, frames = seiza.integrate_registered_frames(registered_paths, sigma_high=3.0)
stack.write_fits("stack.fits")                   # with the first frame's WCS
for frame in frames:
    print(frame.path, frame.finite_samples, frame.integrated_samples)
```

To drizzle those frames too, give each one's calibrated source, neither
debayered nor resampled, and its mapping, as a pushed frame's
`FrameDisposition.mapping` gives it, to
`integrate_and_drizzle_registered_frames`. After the integration each source
is read once more and dropped onto a grid `scale` times finer, leaving out the
pixels the integration rejected; Bayer sources drop each photosite into its
own colour:

```python
stack, drizzled, frames = seiza.integrate_and_drizzle_registered_frames(
    registered_paths, source_paths, mappings, scale=2
)
drizzled.write_fits("drizzled.fits")             # WCS on the finer grid
```

#### Comparing drizzle settings

Before a full integration, ask whether the frames are worth drizzling. From the
mappings alone, `analyze_drizzle_geometry` reports where they sample the
reference grid and the weight each `(scale, drop_shrink)` would give each output
pixel, over the whole grid or `(x, y, width, height)` regions of it:

```python
frames = [
    {"mapping": mapping, "width": 6248, "height": 4176,
     "layout": {"pattern": "RGGB"}}              # or None for monochrome
    for mapping in mappings
]
candidates = [(1, 1.0), (2, 0.6), (2, 0.85), (2, 1.0)]
geometry = seiza.analyze_drizzle_geometry(frames, candidates, sampled_tiles=256)
for region in geometry["regions"]:
    print(region["phases"][0]["distinct_phases_minimum"])   # sub-pixel positions
    for coverage in region["coverage"]:
        channel = coverage["channels"][0]
        print(channel["interior_hole_fraction"], channel["weight_lower_decile"])
```

`sampled_tiles` makes a whole field quick and gives the fractions standard
errors; 256 serves one field, a mosaic wants about 1,024, and without it the
figures are exact. Rejection is not foreseen, so a real
drizzle's weights are at most these.

`evaluate_drizzle_candidates` then makes the results, from one integration and
one read of each source, whatever the number of candidates and regions:

```python
regions = [(1024, 2048, 512, 512), (4000, 300, 512, 512)]
evaluation = seiza.evaluate_drizzle_candidates(
    registered_paths, source_paths, frames, candidates,
    regions=regions, memory_budget_bytes=4 * 2**30,
)
finer = evaluation.result(2, region=0)           # a DrizzleResult
plain = evaluation.baseline.crop(*regions[0])    # the same sky, integrated
finer.write_fits("region.fits")                  # with its own part of the WCS
```

A result over the whole grid is, to the bit, what
`integrate_and_drizzle_registered_frames` makes, and a region is that result's
crop. Omitting `regions` evaluates the whole grid, which at 2x takes 32 bytes
per reference pixel, channel and candidate; `estimate_drizzle_evaluation_memory`
gives the figure first, and `DrizzleMemoryBudgetError` is raised before a file
is read when it is over the budget. Neither counts decoding the files, which
takes up to about one registered frame and one source more. Only the square kernel is drizzled: asking
for another raises `DrizzleUnsupportedError`. Ranking the candidates is left to
the caller. `examples/drizzle_evaluation.py` runs the whole procedure on frames
it makes, and [drizzle evaluation](../docs/design/drizzle-evaluation.md) says
what each figure means.


For expanded-canvas replay, open the stack with
`StackOptions(match_mosaic_backgrounds=True)` to match panel backgrounds.
This defaults to `False`, independently of normalization, and applies to
reintegration, selected-frame replay and full-resolution replay. Use calibrated
panels with matching photometric gains; the matcher cannot distinguish
vignetting from sky gradients. The live pass is unchanged.

Optional `correct_mosaic_gradient=True` applies only with panel matching,
on replay or registered integration. It defaults to off. A pair of additional fits of
the same overlaps checks for a broad tilt along one edge. Only a consistent
improvement across several strips allows a smooth offset shared by all
panels. Real diffuse emission can resemble drift. Compare both settings
at the same stretch before using the result for photometry.

For registered mosaic panels, pass `mosaic_panels=[0, 0, 1, 1]` when the
first two inputs cover one panel and the next two cover another. Seiza matches
additive background planes across overlaps, then tapers remaining smooth
differences at panel edges. Inputs must share a pixel grid and photometric
scale; missing pixels stay NaN. The option accepts at most 256 distinct panel
IDs and leaves the existing rejection and frame weights in use. Matching
compares paired positions before clipping, including partial overlap cells
and independent channel coverage. See
[mosaic background matching](../docs/design/mosaic-backgrounds.md).

Where the hardware has a GPU, a build with seiza-stacking's `gpu` feature
(the default) runs stacking's heavy passes there, in single precision, so
results differ from the CPU's by rounding. A `GpuOptions` says which passes
may: give it as `gpu` to `StackOptions`, which governs the stack and its
reintegration, to `detect_defects` and to `integrate_registered_frames`.
`GpuOptions(enabled=False)` keeps every pass on the CPU; `defects`, `debayer`,
`detection`, `resampling`, `accumulator` and `integration` keep one each.
`concurrency` (3) is the frame calls the GPU takes at once. `memory_bytes`
caps the device memory the GPU's work is planned in, by default what the
device has: a live stack's accumulator stays on the CPU when it, the frames
prepared for it and the frame calls' buffers would need more than three
quarters of it. `trace=True` prints each call's timings to stderr:

```python
options = seiza.StackOptions(gpu=seiza.GpuOptions(debayer=False))
stack, frames = seiza.integrate_registered_frames(
    registered_paths, gpu=seiza.GpuOptions(enabled=False)
)
```

A context keeps the stack's GPU options, and its configuration fingerprint
leaves them out. `LiveStacker.open_context(path, gpu=...)` reopens a stack
under other options, for example when a user turns the GPU off, and the
fingerprint stays the same:

```python
stacker = seiza.LiveStacker.open_context(
    "m31.seiza-stack", gpu=seiza.GpuOptions(enabled=False)
)
```

Checkpointing is non-consuming. Reopening preserves the original registration
reference, calibration and options, online rejection statistics, coverage, and
the FITS/XISF source ledger:

```python
stacker.save_context("m31.seiza-stack")

stacker = seiza.LiveStacker.open_context("m31.seiza-stack")
decision = stacker.push(next_array)
stacker.save_context("m31.seiza-stack")
```

The context file is versioned, compressed, checksummed, and atomically
replaced. It is processing state for resumption; `finish("stack.fits")` remains
the interoperable final image output.

Frames taken after a German-equatorial-mount meridian flip are handled by
default. `maximum_rotation_degrees` limits deviation from either the reference
orientation or its 180-degree counterpart; frame diagnostics still report the
full fitted rotation.

Snapshot array properties are copies, so Python cannot mutate live Rust state.
All expensive FITS, calibration, registration, and integration work releases
the GIL.

### Color from mono stacks

Aligned mono `float32` arrays can be combined without writing intermediate
files. Outputs have shape `(height, width, 3)`:

```python
rgb = seiza.combine_rgb(red, green, blue)
lrgb = seiza.combine_lrgb(luminance, red, green, blue,
                          luminance_weight=1.0)
super_lrgb = seiza.combine_lrgb(luminance, red, green, blue,
                                luminance_mode="super")
super_rgb = seiza.combine_rgb(red, green, blue, luminance_mode="super")

sho = seiza.combine_narrowband(ha, oiii, sii, palette="sho")
hoo = seiza.combine_narrowband(ha, oiii, palette="hoo")
foraxx = seiza.combine_narrowband(ha, oiii, sii, palette="foraxx-sho")
custom = seiza.combine_narrowband_matrix(
    ha, oiii, sii,
    matrix={"red": {"sii": 0.7, "ha": 0.3}, "green": {"ha": 1.0},
            "blue": {"oiii": 1.0}},
)
```

`combine_narrowband_matrix` mixes the filters through your own weights: each
output channel maps `"sii"`, `"ha"` and `"oiii"` to a weight, and a weight
left out is zero. A matrix that weights SII needs `sii`.

Each `combine_*` also writes its result when given `output=`: 32-bit float
FITS, or XISF for a `.xisf` name, labelled in `SEIZACLR` and with `SEIZATRF`
saying whether the samples are linear or display-referred. Pass the first
channel's FITS header (an astropy `Header` or a dict) as `header=` and the
output keeps its WCS, moved by any crop:

```python
from astropy.io import fits

red, red_header = fits.getdata("red.fits", header=True)
seiza.combine_rgb(red.astype(np.float32), green, blue,
                  output="rgb.fits", header=red_header)
```

Pass `crop="bounds"` or `crop="inscribed"` to trim the blank edges that
registering one channel onto another leaves behind. `bounds` keeps the box
every channel covers; `inscribed` keeps the largest rectangle they all cover in
full, so nothing stays `NaN`. `seiza.crop_report` measures the same thing
without composing, and flags any channel whose coverage sits more than
`report["off_center_limit_pixels"]` from the others:

```python
report = seiza.crop_report({"red": red, "green": green, "blue": blue})
x, y, width, height = report["region"]
stray = [c["name"] for c in report["channels"] if c["off_center"]]
```

The default percentile normalization is a quick-look channel match. Pass
`normalization="none"` for already matched inputs. Foraxx inputs must also
already lie in `[0, 1]` in that mode; keep percentile normalization for
sensor-unit arrays. RGB, LRGB, additive super-LRGB (`L + R + G + B`),
synthetic super-RGB (`R + G + B`), the six direct S/H/O permutations, and HOO
are linear-light. Super-luminance output can exceed one.
Foraxx-SHO/HOO use a stretched working copy as required by the
published dynamic formula, so those returned arrays are display-referred.
Foraxx computes its blend factors from single pixels, so OIII noise shows as
speckle in the mixed channels. `foraxx_mask_smoothing` blurs the factors with
a Gaussian of that standard deviation, in pixels and at most 64, before they
mix the channels. The default, 0, applies no blur.
Composition releases the GIL.

### Comparing finished masters

`seiza.frame_noise` reads neighbouring pixels, so noise that neighbours share,
as after drizzle or resampling, reads low: a 2x drizzle's can read 2.7 times
low. `seiza.noise_at_scale(image, block)` gives the standard deviation of the
means of `block` by `block` pixels instead. Use blocks of one size on the sky,
several times the resampling's reach:

```python
native_noise = seiza.noise_at_scale(native, 8)     # 6" at 0.75"/px
drizzle_noise = seiza.noise_at_scale(drizzled, 16)  # 6" at 0.375"/px
```

For independent noise it is `frame_noise / block`. Stars pass, but structure
that covers much of the image and curves within four blocks reads as noise:
subtract a deeper image first, or measure a region of sky.

`seiza.match_linear(image, reference)` fits the gain and offset that put a
master on a registered reference's scale:

```python
(fit,) = seiza.match_linear(image, reference)
matched = image * fit.gain + fit.offset
```

It weighs the noise it measures in both images. A plain regression pulls the
gain toward 0 as the image's noise grows, and a regression the other way round
pushes it up as the reference's does. It gives one `ChannelMatch` per channel, with
`gain_error`, the gain's standard error from the noise, and how many `blocks`
it used and `rejected`. `gain_error` takes the noise as independent from block
to block and knows nothing of real differences, such as a gradient. The fit
reads means of `bin` by `bin` pixels (default 4), leaves out blocks with a
non-finite sample, a pixel the boolean `mask` excludes or one value in both
images (an empty border), and clips blocks more than `clip_sigma` (default 3)
from the line. It raises `StackError` when a channel has too few blocks left,
or too little signal in common to measure a gain.

### Fusing masters from different telescopes

`seiza.fuse` makes masters of one target, taken with different telescopes
and cameras, into one image: their mean, each weighted by its point-source
signal to noise, `1 / (σ² FWHM²)`, with `σ` from its measured noise
spectrum and `FWHM` from its stars. A sharp master then counts for more
than a plain stack gives it, and a broad one for less.
`FusionInput.prepare` puts a master on the common grid with the noise
spectrum and clipped cores fusion needs; PSFs, residual shifts and levels
are measured from the stars and sky the inputs share. They need not all
overlap: an input may be linked to the rest through another.

```python
# A north-up grid at the sharpest master's scale, covering all of them.
grid = seiza.Wcs.from_center_scale_rotation((ra, dec), ((width - 1) / 2, (height - 1) / 2), 0.8, 0.0, False)
inputs = [
    seiza.FusionInput.prepare(image, wcs, grid, width, height)
    for image, wcs in [(sharp, sharp_wcs), (medium, medium_wcs), (wide, wide_wcs)]
]
fusion = seiza.fuse(inputs)
print(fusion.report.stars, [w.message for w in fusion.report.warnings])
for report in fusion.report.inputs:
    print(report.fwhm, report.shift_x, report.shift_y, report.weight, report.share, report.filled)
```

A mosaic, or a stack of frames that only partly overlap, is deeper in one
part than in another. Give its depth, and it counts for more where it is
deeper, changing gradually between the two:

```python
# Frames that reached each part of the master: an array of any size, spread
# over the whole master. Only the ratios matter.
seiza.FusionInput.prepare(mosaic, wcs, grid, width, height, depth=frames)
```

`weight` is an input's weight where every input has data at its typical
depth. `share` is its part in the whole image, counting how much of the
image it covers and how deep it is there.

The result is not deconvolved: it is no sharper than its inputs' weighted
mean, and never rings. Outside an input's footprint and in its clipped
cores, the image is the weighted mean of the other inputs alone, and
changes smoothly across each edge. Inputs already on the grid can be
built directly: `seiza.FusionInput(image, noise_sigma=[σ], native_scale=4.0)`
or with `noise=` an image of their noise alone.

### Parameterized display stretching

`seiza.stretch` applies the shared `seiza-stretch` model to mono `(H, W)` or
RGB `(H, W, 3)` `float32` arrays and returns display-referred `float32` without
eight-bit quantization:

```python
preview = seiza.stretch(linear, model="percentile-asinh",
                        black_percentile=0.01,
                        white_percentile=0.995, strength=10)
preview = seiza.stretch(linear_rgb, model="auto-mtf",
                        target_median=0.2, shadows_clip=-2.8,
                        color_strategy="luminance-preserving")
preview = seiza.stretch(linear, model="ghs", stretch_factor=4,
                        local_intensity=-1, symmetry_point=0.35,
                        protect_shadows=0.1, protect_highlights=0.8)
preview = seiza.stretch(linear, model="ht", shadows=0.02, midtone=0.1,
                        highlights=0.8)
preview = seiza.stretch(linear, model="median-anchor", target_median=0.25,
                        black_point_sigma=2.7, hdr_amount=0.3)
preview = seiza.stretch(linear, model="masked", target_background=0.125,
                        iterations=100)
preview = seiza.stretch(linear_rgb, model="layered", target_background=0.15,
                        contrast_recovery=0.6, dynamic_range_compression=0.5,
                        saturation_amount=0.4)
```

Available models are `identity`, `linear`, `asinh`, `percentile-asinh`, `mtf`,
`ht`, manual `ghs`, `auto-mtf`, `median-anchor`, `masked`, and `layered`; color strategies are `linked`,
`unlinked`, and `luminance-preserving`. `ghs` also takes `headroom_start`
(`None` by default) and `headroom_strength` (1 by default), its HDR settings:
the input between black and white where the curve leaves its SDR shape for
an HDR picture's headroom, and the share of that headroom the brightest
sample reaches. A resolved stretch's `to_dict()` holds them for a host that
draws the curve into a headroom; the arrays `stretch` returns are 0 to 1 and
the same with or without them. `mtf` and `ht` both take `shadows`,
`midtone` and `highlights`. `mtf` shifts samples as N.I.N.A. does, the MTF of
`value - shadows + 1 - highlights`, so shadows 0.2 with highlights 0.8 gives
the same output as 0 with 1. `ht` clips and rescales as PixInsight's
HistogramTransformation does, the MTF of
`(value - shadows) / (highlights - shadows)`, read from a 24-bit table. `median-anchor` places the background
median exactly on `target_median` (default 0.25; `auto-mtf` defaults to 0.2),
with the black point `black_point_sigma` robust sigmas below the median
(`None` uses the image minimum), then optional `curves_boost`, `hdr_amount`
and `hdr_knee` highlight compression, and `normalize`. `masked` brightens in
`iterations` small midtones passes (1 to 1,000, default 100), each held back
by the sample's own brightness: the background reaches `target_background` (default 0.125) while bright structure
and star cores stay under white. It runs more passes than asked when the
background is so dark that the curve would otherwise fall where it should
rise; a resolved stretch's `iterations` is the number run. Its black point clips `clipping_fraction` of
the samples (default 0.0005), counted past those at or below zero, and its
background is the median of
the samples between `background_low` and `background_high` (defaults 0 and
0.05) once the black point is taken off. `layered` stretches
luminance with the same curve, `target_background` (default 0.15) and a black
point set by `aggressiveness` (0 to 1, default 0.5), and treats large and fine
structure apart: `scale_separation` (8 to 1024 pixels, default 256) splits
them, `contrast_recovery` (0 to 1) keeps detail on bright structure,
`dynamic_range_compression` (0 to 1) shrinks star cores, and
`saturation_amount`, `saturation_boost` (both 0 to 1) and `lightness_mask`
lift colour. It reads the array's height and width, and carries colour by
luminance, so it takes `linked` or `luminance-preserving`. Analysis and
application release the GIL.

Automatic models take their curve from the image they stretch, which hides the
differences between images. To compare some, put them on one brightness scale
(`match_linear`), resolve the stretch on a reference, and give all of them its
curve:

```python
resolved = seiza.resolve_stretch(reference, model="auto-mtf")
shown = [resolved.apply(image) for image in matched]
stored = resolved.to_dict()  # seiza.ResolvedStretch.from_dict(stored) later
```

`resolve_stretch` takes `stretch`'s keywords. The images may differ in size but
not in channels. `to_dict` gives `channels`, `color_strategy` and `curves`, in
the form of `calibrate_and_stretch`'s `stretch_plans`, which `from_dict` also
takes.

Calibration masters share the native bounded-memory builder:

```python
bias = seiza.build_bias(bias_paths, "master-bias.fits")
dark = seiza.build_dark(dark_paths, "master-dark.fits",
                        bias="master-bias.fits")
flat = seiza.build_flat(flat_paths, "master-flat.fits",
                        bias="master-bias.fits",
                        dark_flat="master-dark-flat.fits")
```

Bias uses two-pass leave-one-out rejection. Darks use temporal median/MAD
rejection for three or more accepted frames and report `MEDIAN_MAD`; this
rejects minority high/low states while preserving steady hot pixels and glow.
Two-input darks are averaged without rejection. When the entire set fits in half
the available physical memory, darks keep their validated frames in memory.
Otherwise they read bounded source tiles without a full-set scratch file;
formats without windowed reads decode one
frame per tile. If all samples are rejected at a dark pixel, the result uses
its temporal median and increments `fallback_pixels`. Flats use their prepared
scratch tiles. Builds can run for minutes. Pass `cancel=` a predicate to stop
early; it is checked between input/tile reads and combine batches and raises
`StackError` when true. Ctrl-C is honoured at the same points.

```python
stop = threading.Event()
dark = seiza.build_dark(dark_paths, "master-dark.fits", cancel=stop.is_set)
```

`build_flat(..., flat_star_masking=seiza.FlatStarMasking())` leaves stars and
broad saturated patches out of each sky flat before it is normalized, and
`scratch_directory=` keeps the build's temporary pixels in a directory you
choose. `build_dark(..., dark_level_screening=1.0)` sets aside darks whose
level sits more than that many times the quietest dark's pixel noise above
it, the mark of stray light. The result's `masked_samples`,
`input_masked_samples` and `flat_star_masking` say what masking left out, and
`rejection_method` which rejection the build used.

A build sets aside an input whose header contradicts the first one, such as a
flat from another rotator angle, rather than failing.
`result.skipped_inputs` lists each as `(path, reason)`. `result.input_paths`
lists the inputs used, and `result.input_statistics` their `(accepted,
rejected)` sample counts, in the same order. The build checks that these
account for every input before it writes the master.

Experimental per-input replacement is opt-in:

```python
flat = seiza.build_flat(
    flat_paths, "master-flat.fits",
    experimental_flat_preprocessing=True,
    spatial_sigma=6.0,  # omit for the conservative 10-sigma default
    spatial_minimum_relative_excess=0.01,
    spatial_noise_floor_adu=1.0,
    defect_suppression=True,
)
print(flat.experimental_flat_samples_replaced)  # input channel samples
print(flat.defect_pixels_replaced)              # finished-master samples
```

The core positive-only 5×5 MAD filter runs after calibration and before star
masking/normalization, with same-channel/CFA-phase neighborhoods. Threshold
keywords require `experimental_flat_preprocessing=True`. Default thresholds are
10 sigma, one percent relative excess, and a one-ADU local noise floor. It may
remove real photoresponse; improvements measured on the evaluation set were
very small. Negative impulses remain unchanged. Disabled builds report zero
experimental replacements and preserve existing pixel behavior.
The C master's matching JSON request takes
`"experimentalFlatPreprocessing": {"sigma": 6, "minimumRelativeExcess": 0.01,
"noiseFloorAdu": 1}`; `null`/omission disables it. Both bindings use the same
core operation and report the separate replacement count.

`build_flat(..., defect_suppression=True)` replaces hot and cold pixels in the
flat master with their neighbours' median. A defective pixel repeats in every
flat, so rejection across frames keeps it. `defect_sigma_low` and
`defect_sigma_high` (16 by default) set how many sigma from its neighbourhood a
pixel must sit; the default leaves star cores alone.
`result.defect_pixels_replaced` counts the pixels it replaced.

### Choosing calibration frames

`seiza.probe_frame(path)` reads a FITS or XISF header, without its pixels, into
the frame's `role` (`"bias"`, `"dark"`, `"dark-flat"`, `"flat"`, `"light"` or
`"unknown"`), whether it `is_master`, its `FrameSignature` and its
`calibration_state`. `seiza.plan_calibration` applies the whole matching
policy to those probes, as the desktop apps do. It keeps the candidates that
suit every light, orders them by capture time, nearest the reference light
first, and takes the first set of `minimum` frames that agree with each other.
It says why it left out each of the rest:

```python
light = seiza.probe_frame("light-001.fits")
darks = [seiza.probe_frame(path) for path in dark_paths]
plan = seiza.plan_calibration("dark", light, darks, minimum=5)
if plan.ready:
    seiza.build_dark(plan.selected_paths, "master-dark.fits")
for path, reason in plan.excluded:
    print(path, reason)  # for example "exposure-mismatch"
```

`kind` is `"bias"`, `"dark"`, `"dark-flat"` or `"flat"`. Dark flats are
planned against the flat they will calibrate rather than a light. Pass
`references=` to choose one set for several lights, `tolerances=` a
`MatchTolerances`, and `bias_available=True` once you have a bias master, so
that darks of another exposure can be scaled. A `seiza.CalibrationRecord(path,
signature, role=...)` stands in for a probe when your records come from
elsewhere. A bad request raises `ValueError`.

### Screening calibration frames

Before a master is built, judge its frames as a set. `measure_dark` and
`measure_flat` read one raw FITS or XISF frame each and return a small
measurement; keep it (`to_json()`, `DarkMeasurement.from_json()`) and judge it
again whenever its set changes. `screen_bias`, `screen_darks` and
`screen_flats` give each frame a `FrameVerdict`: a `grade` (`"ok"`,
`"suspect"` or `"poor"`) and the `findings` behind it, each with its `code`,
`value` and the `limit` it reached. Most checks compare a frame with its peers
and need three or more frames. The verdicts say what the pixels show, never
why:

```python
darks = [seiza.measure_dark(path) for path in dark_paths]
for path, verdict in zip(dark_paths, seiza.screen_darks(darks)):
    print(path, verdict.grade, [finding.code for finding in verdict.findings])

flats = [seiza.measure_flat(path) for path in flat_paths]   # raw, before calibration
report = seiza.screen_flats(flats, clipped=(0.001, 0.01))   # (suspect, poor)
print(report.master.grade, report.changing_features)
```

A flat is measured against `full_scale` (65535 by default), and is read as a
raw colour frame when its header records a Bayer pattern (`cfa=` decides
otherwise). Each limit is a `(suspect, poor)` pair.

A dark's level is compared with the quietest dark's, in units of that dark's
pixel spread (`level_excess`). A rise of fewer than `min_level_rise` sample
steps (5 by default), or noise that adds fewer than `min_added_noise` steps
(1 by default), is never flagged: a step is 1 ADU in 16-bit data and 16 for a
12-bit camera written as 16-bit, as `DarkMeasurement.sample_step` reports.

### Residual flat responses

A flat cannot correct dust that moved after it was taken. Given crops of
several lights cut at the same place on the detector, `build_residual_flat`
keeps only the light most of them lose, and returns that response with its
evidence. Show first that the dip stays put on the detector while the sky
moves; this does not decide what it is:

```python
response, diagnostics = seiza.build_residual_flat(crops)   # one crop per light
seiza.validate_residual_flat_response(stored_response)      # raises ValueError
corrected = seiza.apply_residual_flat_response(response, light, x, y)
```

The response is 1 where nothing is corrected and never gains more than
`maximum_gain` (1.2). `apply_residual_flat_response` returns a corrected copy
with the response's top-left corner at pixel `(x, y)`.

### Flat sessions and their dust

A flat set reduces to one response: its flats binned and combined. Two
responses of one light path compare by their ratio, and the change between
them carries a flat across, as when dust moved between two sessions. The
same calls as the C ABI's `seiza_flat_*` and `seiza_dust_*`; planes are 2-D
float32 arrays, and results are dicts of the core's own JSON:

```python
factor = seiza.flat_bin_factor(width, height)
planes = [seiza.flat_bin_frame(flat - pedestal, factor) for flat in flats]
response = seiza.flat_build_response(planes, factor)        # {"plane", "level", ...}
comparison = seiza.flat_compare(earlier["plane"], later["plane"], factor)
change = seiza.flat_change_map(earlier["plane"], later["plane"])
seiza.flat_apply_change_map(light, change, factor, divide=True)   # in place

session = seiza.dust_find_session(raw_planes, factor, pedestal)   # dust, counted per flat
seiza.dust_frame(raw_planes[0], pedestal, session)                # one flat against it
seiza.dust_find_changes(earlier["plane"], later["plane"], factor) # what came, went, moved
```

`flat_lights_background`, `flat_fit_change` and `flat_choose_response` weigh
a few lights' own sky against a change or a set of candidate responses;
`flat_encode_plane` and `flat_decode_plane` keep planes in a cache. Options
are a dict of `DustOptions` fields, such as `{"edge_sigma": 3.0}`.

`FlatGroups` holds PSF Guard's measured grouping policy: response families,
groups, changes, angle epochs, uncertain light placements and resolved personal
choices. Build it once from the stored rows, a mapping of `responses`,
`comparisons`, `evidence`, `imaging` (or `imaging_lights` with `profile_rigs`),
`limits`, `group_overrides`, `night_boundaries`, `epoch_samples`,
`family_evidence` and `light_choices`; omitted collections are empty. Its
properties are the book (`families`, `boundaries`, `events`, `overrides`,
`outliers`, `spanning`, `angle_terms`, `epochs`), and `pairs_to_compare`,
`sessions_in_windows` and `sessions_needing_evidence` are the measurement jobs
and evidence keys for later pixel passes. `place_light(light)` says where one
light stands: its automatic family among the `compatible_families` it names,
the pixel question that would settle a close call, its resolved choices, and
its placement against each change. Records use snake_case; times are Unix
seconds, angles degrees, levels ADU, dust/broad fractions of background.
Compatible families must already pass the host's sensor/optics gates.
Automatic results and personal choices stay distinct. This stage does not
grade frames or build masters. See [the schema and executable
fixture](../docs/flat-groups.md).

```python
groups = seiza.FlatGroups(rows)
groups.families[0]["groups"]
placed = groups.place_light({"file_name": "L_0001.fits", "rig_uuid": rig,
                             "filter": "Ha", "at": captured_at, "angle": 12.0,
                             "compatible_families": [groups.families[0]["key"]],
                             "rotation_tolerance": 2.0})
placed["events"][0]["placement"]
```

### Constellation figures

`project_constellations(wcs, width, height)` gives a solved image's
constellation stick figures as pixel polylines clipped to it, with a label
position for each; `constellation_figures()` gives every figure and the
stars its lines use, for drawing them another way. The figures are the
Constellation Lines dataset (Marc van der Sluys, CC BY 4.0): anything that
shows them must carry the returned `attribution`.

## Image processing primitives

OpenCV-compatible building blocks from `seiza-imgproc`, for detection
pipelines that need OpenCV's exact numerics without the dependency. All
operate on 2D single-channel arrays:

```python
import numpy as np
import seiza

image = np.asarray(..., dtype=np.uint8)      # (height, width)

blurred = seiza.gaussian_blur(image, sigma=1.4)      # uint8 or float32
denoised = seiza.median_blur3(image)
edges = seiza.canny(blurred, low=10, high=80)
binary = seiza.otsu_binary(image)
grown = seiza.dilate(binary, shape="rect", ksize=3)

contours = seiza.find_contours(grown)        # list of (n, 2) int32 arrays
areas = [seiza.contour_area(c) for c in contours]

# Edge-aware smoothing and multi-scale structure removal (float inputs).
flat = seiza.dt_filter(guide, src, sigma_spatial=10.0, sigma_color=30.0)
stars_plus_noise = seiza.remove_structures(image.astype(np.float64), layers=4)
```

## RC-Astro external tools

Drive RC-Astro's standalone `rc-astro` CLI (BlurXTerminator, StarXTerminator,
NoiseXTerminator) on image files. The CLI publishes its own contract — read
each tool's parameters from `rc_astro_tool_schema` rather than hard-coding
flags, because they change between CLI builds. Runs need an installed,
licensed CLI; the schema's `licensed` flag and `cli_version`/`ml_version`
(cache-key material) come from the same probe.

```python
import seiza

print(seiza.rc_astro_locate())               # None when not installed

schema = seiza.rc_astro_tool_schema("sxt")
for p in schema.parameters:
    print(p.name, p.type, p.default, p.min, p.max)

# Star removal, keeping the stars image as a sidecar so starless and
# stars can be stretched independently.
run = seiza.rc_astro_process_file(
    "sxt", "stack.fits", "starless.fits",
    parameters={"stars": True},
    progress=lambda fraction: print(f"{fraction:.0%}"),
)
print(run.primary, run.sidecars, run.device)
```

A linear stack is far outside the tools' 0..1 range, and they clamp it.
`rc_astro_process_image` runs a tool on an array and returns the result in
the input's units. An array on 0..1 keeps its scale: one with no sample
below -1 and at most one in a thousand above 1, such as a normalized
stack's overshooting star cores, which go to the tool at 1. Any other is
offset by its most negative sample and divided by 65535 or its span,
whichever is larger, as PixInsight opens a 16-bit camera frame. NaN and infinite samples,
such as a stack's uncovered edges, come back unchanged, and so do samples
more than 30 robust sigmas below their channel's median, such as a stack's
resampling ringing beside a saturated star, which take no part in the offset.

```python
processed = seiza.rc_astro_process_image(tool, stack, parameters=values)
processed.image                            # same shape and units as stack
print(processed.cli_version, processed.ml_version, processed.device)
```

Each call starts the CLI, which loads the tool's model before it works, so
on small images most of a run is start-up. To process many images with the
same tool and parameters, hand them over together: `rc_astro_process_files`,
`rc_astro_process_images` and `rc_astro_split_stars_batch` run them all in
one start of the CLI, and return one result per input, in order. Progress
is over the whole batch.

```python
starless = seiza.rc_astro_process_images("sxt", [m1, m2, m3])
runs = seiza.rc_astro_process_files("nxt", paths, "denoised/")
runs[0].primary                            # denoised/<stem>-nxt.<extension>
pairs = seiza.rc_astro_split_stars_batch(stretched_images)
```

`rc_astro_process_files` names each output as the CLI does,
`<input stem>-<tool>.<input extension>`, so it refuses two inputs with the
same stem, and an output that would overwrite an input, with `ValueError`
before the CLI starts.

Ctrl-C cancels a running tool within half a second, as does an optional
`cancel=lambda: ...` predicate returning true. A `False` switch emits the
CLI's `--no-` negation, overriding a true default. A child completely
silent for ten minutes is killed; a first run downloads ML models, which
`rc-astro download-models` handles ahead of time.

## PixInsight MLDenoise

Denoise an image with MLDenoise, PixInsight's neural-network noise
reduction, through an installed PixInsight with the MachineLearning module.
MLDenoise reads its network from a model file (`.xmlm`) that PixInsight
distributes separately. Seiza writes the image to a temporary XISF file,
runs PixInsight headless to apply MLDenoise, and reads the result back.
On Linux without a display, PixInsight runs under `xvfb-run`.

```python
import seiza

print(seiza.pixinsight_locate())            # None when not installed

model = "/path/to/MLDenoise_v42.xmlm"
header = seiza.pixinsight_ml_denoise_model(model)
print(header.mono, header.rgb, header.header_sha256)

denoised = seiza.pixinsight_ml_denoise_image(stack, model, amount=0.9)
denoised.image                              # same shape and units as stack
print(denoised.pixinsight_version, denoised.seconds)

seiza.pixinsight_ml_denoise_file(
    "stack.fits", "denoised.fits", model,
    precision="high",
    local_support=seiza.MlDenoiseLocalSupport(clip_low=0.0, background=0.25, smoothness=2),
)
```

PixInsight works on 0 to 1. An array on 0 to 1 keeps its scale: one with
no sample below -1 and at most one in a thousand above 1, which go to
PixInsight at 1. Any other array is offset by its most negative sample and
divided by 65535 or its span, whichever is larger, which is how PixInsight
opens a 16-bit camera frame; the result is mapped back. NaN and infinite
samples, such as a stack's uncovered edges, come back unchanged, and so do
samples more than 30 robust sigmas below their channel's median, such as a
stack's resampling ringing beside a saturated star. A one-channel image needs a model with a mono route, and an RGB image one
with an RGB route: `mono` and `rgb` on `pixinsight_ml_denoise_model(model)`
show which routes a model has. The options are PixInsight's, with its
ranges and defaults:

| Option | Range | Default | Effect |
|---|---|---|---|
| `amount` | 0 to 1 | 0.9 | Blend: `(1 - amount) * original + amount * denoised` |
| `overlap_percent` | 12 to 50 | 25 | Overlap of neighboring inference tiles |
| `precision` | `"fast"`, `"high"` | `"fast"` | GPU inference precision; CPU inference is always full precision |
| `local_support` | | none | A brightness mask that protects bright structures |
| `timeout_seconds` | above 0 | 600 + 20 per million samples | How long a run may take before PixInsight is closed |

`MlDenoiseLocalSupport` takes `clip_low` (-20 to 20, in robust sigma from
the median), `background` (0 to 1, the mask's mean background level) and
`smoothness` (0 to 7 pixels, the mask's median-filter radius).

A refused request, such as an option out of range or a model that cannot
denoise the image, raises `ValueError`; a missing model raises
`FileNotFoundError`; a run that fails raises `RuntimeError`. PixInsight
shows license dialogs even in automation mode, and the time limit stops a
run that waits on one.

Key a cached result on the model's `header_sha256`, the
`pixinsight_version` (which includes PixInsight's build) and the options.
Two releases of a model can share `weights_sha256` and still give different
results. PixInsight reports no progress. Ctrl-C cancels a run within a
quarter of a second and closes PixInsight, as does an optional
`cancel=lambda: ...` predicate returning true. Runs in one process start
PixInsight one at a time, and a run whose PixInsight failed to start
because another instance took its slot is started again.

## Parallax fly-through videos

Make the video `seiza parallax-video` makes, from a starless image, its
stars and a plate solution: the stars fly at their Gaia distances as the
camera moves toward a point of the nebula. `rc_astro_split_stars` splits a
stretched image with StarXTerminator, and `solve_blind` gives the WCS.

```python
import seiza

starless, stars = seiza.rc_astro_split_stars(image)   # float32 (h, w, 3), 0 to 1
video = seiza.ParallaxVideo(
    starless, stars, solution.wcs,
    focus=(5997, 2351), start="whole", dolly=0.8, seconds=16, size="4k",
    overlay=True, watermark=True,
    progress=lambda event: print(event.get("message", "")),
)
print(video.summary["background_distance_pc"], video.frame_count)

first = video.frame(0)                  # uint8 (height, width, 3)
for frame in video:                     # every frame in order, e.g. for PyAV
    container_stream_encode(frame)
video.render(lambda frame, index: encoder.write(frame), format="bgra")
video.write("iris.mp4")                 # through ffmpeg; encoder="png" for frames
```

A tour visits several places: `tour=` takes stops, each a `--stop` string
or a dict. `seiza.plan_parallax_tour(width, height, wcs, size=...)` plans
one from the catalogued objects in the field and returns it for editing:

```python
plan = seiza.plan_parallax_tour(width, height, solution.wcs, size="1080p-portrait")
for stop in plan["tour"]:
    print(stop["name"], stop["focus"], stop["dolly"])
stops = [stop for stop in plan["tour"] if stop["name"] != "LDN 1267"]
video = seiza.ParallaxVideo(starless, stars, solution.wcs, size="1080p-portrait",
                            tour=stops, distance_focus=plan["focus"])
```

`auto_tour=True` plans and renders in one go. Each planned stop's
`title` is its target's name; `tour_titles=True` shows it low in the frame
while the camera drifts through the stop, fading in and out, so change or
drop titles as you would stops. A tour ends on a longer final drift that
slows to rest; `tour_loop=True` instead ends where it began, so the last
frame leads into the first and the video loops. Images with transparency
go over the frames too: a stop's `card` (a path) shows in place of its
title, `intro_card` and `outro_card` over the start and the end for
`card_seconds`, and `watermark={"image": "logo.png", "corner":
"top_left"}` puts a logo in a corner, with `text`, `size` and `opacity`
keys as well.

Depth planes and dust work as in the command and the C API. `planes=` takes
`(mask, distance_pc)` or `(mask, distance_pc, name)`, each mask a path or a
2-D array, white where the image belongs to the plane; `auto_planes=True`
finds planes from the catalogued objects and the dust; and
`distance_overrides={"NGC 7822": 900}` gives catalogued objects distances of
your own. `summary["planes"]` lists the planes found. `dust_map=` (a path or
a 2-D array, white where the dust is opaque) replaces the dust counted from
the stars; `video.dust_map()` reads the dust back as an array, so it can be
painted over, `video.with_dust_map(painted)` swaps a map in without
preparing again, and `video.write_dust_map("dust.png")` saves it. Once a
video is made, `video.plan_tour(auto_tour)` plans a tour on its scene, each
stop framed at the depth of the plane its target lies on, as `auto_tour=`
would; `plan_parallax_tour` plans from the catalogue alone:

```python
video = seiza.ParallaxVideo(starless, stars, solution.wcs, auto_planes=True)
plan = video.plan_tour({"targets": 6})
toured = video.reconfigure(tour=plan["tour"], tour_titles=True, tour_loop=True)
```

`distance_focus` is where the nebula's distance is measured; `focus` only
aims the camera, so moving it never changes the scene's depth. To film the
same scene again with another camera, tour, size or quality, call
`reconfigure`. It returns a new video that shares the prepared scene, so
nothing is loaded, solved or looked up again, and leaves the first as it
was; both can draw frames at once. Options that change the scene, such as
the distances, `distance_focus`, star placement or dust, raise `ValueError`.
`summary["fit"]` gives each zoom and pan as asked and as used, and each tour
stop's dolly, after the camera was fitted to stay inside the image and to
show little of the fill behind depth planes, and `inside`, false when some
frames still show past the image's edge. `motion_zoom` gives the peak extra
magnification fitted during a transition when both endpoint views already fit;
the endpoint lenses stay unchanged. Held spins can still increase their own
stop's fitted zoom. For stops with `pull_back_to_whole_image=True`, pull-back
centering uses overall zoom multiplied by the stop's zoom:


```python
wide = video.reconfigure(size="4k", quality="high", rotate_deg=(0, -360))
print(wide.summary["fit"]["zoom"])      # (asked, used)
```

An image of another shape than the frame is cut to fill it by default.
`framing="fit"` shows all of it at the widest, with black beside it, and a
size ending `-image` takes the image's own shape: `"4k-image"` films a 4:3
image at 3840x2880, all of it. `crop=(x, y, width, height)` films part of
the image, and every other image point, such as `focus` and tour stops,
counts in the cropped image; pass the same `crop` to `plan_parallax_tour`:

```python
video = seiza.ParallaxVideo(starless, stars, solution.wcs,
                            crop=(800, 400, 6000, 4000), size="4k-image")
square = video.reconfigure(size=(1080, 1080), framing="fit", start="whole")
```

Images may be paths (PNG, JPEG, TIFF, FITS or XISF) or arrays, float32 from
0 to 1 or uint8; 16-bit or float files make the best videos, as 8 bits flatten bright star
cores and band smooth nebula. Options are the command's, in snake case,
with frame sizes such as `"720p"`, `"1080p"`, `"4k"`, `"1080p-portrait"` or
`"4k-image"`.
Distances come from the star distance file when installed, or the archives
unless `online=False`. `render` stops when its callback returns `False`;
Ctrl-C or `cancel` stop preparing, `reconfigure`, `render` and `write`.

## Predicted satellite tracks

After a solve, predict which satellites crossed the image while the shutter
was open. Predictions come from orbital elements — they are never pixel
detections. The exposure must be one continuous shutter-open interval (not a
stack's total integration) and needs an observer location:

```python
sats = seiza.SatelliteCatalog.fetch_celestrak()   # cached; ~2h refresh floor
# or offline / historical: seiza.SatelliteCatalog.open("elements.json")

result = sats.tracks_in_footprint(
    solution.wcs, width, height,
    start="2026-07-19T06:12:00Z",     # Unix seconds, RFC 3339, or tz-aware datetime
    duration_s=120.0,                 # or end=, in the same forms as start
    latitude=42.466, longitude=-71.1516, altitude_m=150.0,
)
for track in result.tracks:           # highest elevation first
    print(track.label, track.max_elevation_deg, track.clipped_segments)
```

Element records older than seven days are reported in
`result.stale_elements` and skipped rather than silently extrapolated
(`max_element_age_s=None` overrides). CelesTrak rate-limits repeated
downloads: keep reusing one cache directory, and check `sats.cache_state`
and `sats.warning` after `fetch_celestrak()`.

## Working on the bindings

This directory is its own cargo workspace, so `cargo fmt --all` and
`cargo clippy --workspace` at the repository root never reach it. Run its
checks from here, which is what CI does:

```bash
cd seiza-py
cargo fmt --check
cargo clippy --all-targets -- -D warnings
maturin develop && python -m pytest tests/ -q
```

## Notes

- Solving and detection release the GIL; other Python threads keep running.
- Parallel work runs in Rayon's global pool, which by default has a thread
  for every core. To cap it, set `RAYON_NUM_THREADS` before the first call
  into `seiza`, for example in the environment that starts Python.
- Catalog files are memory-mapped and SHA-256 verified at download time;
  `fetch_catalogs` caches under the platform cache directory (override with
  `cache_dir=` or `SEIZA_CACHE_DIR`).
- `seiza.StarCatalog.from_stars([...])` builds a small in-memory catalog for
  tests and synthetic fields.

## Advanced workflows

### Subtract stellar continuum before color composition

`fit_continuum(stars, sources, options=None)` fits premeasured, isolated common
stars. `measure_and_fit_continuum(narrowband, references, sources, positions=None,
fit_options=None, photometry_options=None)` measures them on aligned,
star-containing **linear** mono float32 arrays. Omit positions to detect stars.
Each function returns the core JSON: either `{"status": "fitted", "plan": ...}`
or `{"status": "skipped", "reason": ..., "detail": ..., "diagnostics": ...}`.
A skipped fit has no plan; decide how to recover before composing an image.

```python
source = lambda name, revision: dict(name=name, revision=revision,
                                    transfer="linear", saturation=65535)
sources = dict(width=ha.shape[1], height=ha.shape[0],
               narrowband=source("ha", "ha:registered:v1"),
               references=[source("red", "red:registered:v1")])
fit = seiza.measure_and_fit_continuum(ha, [red], sources,
                                    fit_options={"minimum_stars": 12})
if fit["status"] == "fitted":
    emission = seiza.subtract_continuum(ha, [red], sources, fit["plan"])
```

`saturation` is the physical saturation level in each plane's working units,
not its observed maximum. Use `1` for samples scaled from a sensor saturation
level to one. Change `revision` whenever pixels, scale, background treatment,
registration or masks change. Names must be distinct; the one to three
references and their order define coefficient order. Plans reject changed
sources, scales (through revisions), grids, order or non-linear transfer.
Python option dicts accept snake_case; returned plan/diagnostic keys match the
C ABI's camelCase JSON. Input arrays are copied before releasing the GIL.

The default fit requires 12 common unsaturated stars, SNR 20, width ratios at
most 1.3, centroid differences at most one pixel, and training/held-out RMS
fractional errors at most 0.15. Every fourth accepted star is held out; at
least 70% of both sets must remain after rejection. Aperture/sky radii default
to 8/12/20 pixels. `fit_options` accepts all `ContinuumFitOptions` fields;
`photometry_options` accepts `aperture_radius`, `annulus_inner`, `annulus_outer`.
Manual plans have `schemaVersion=1`, the same `sources`, a nonnegative
`coefficients` list, `origin="manual"`, and `diagnostics=None`.
`subtract_continuum(narrowband, references, sources, plan)` returns a new signed
array `N - sum(a_i * B_i)`, keeping negative values and NaN for missing
contributing coverage. It never clips, rescales, stretches or corrects filter
line transmission. A broadband reference can contain emission itself, so the
result is an emission residual rather than calibrated pure line flux.


### Use clipping masks and add emission

When no physical working-unit saturation ceiling is known, set each source's
`clipping_revision` and call `measure_and_fit_continuum_masked(narrowband,
references, sources, clipping_masks, *, positions=None, fit_options=None,
photometry_options=None)`. Supply a C-contiguous uint8 mono mask for each input,
narrowband first: 0 is usable and 1 is clipped. Pass `None` for an input whose
source has no `clipping_revision`, such as one with a `saturation` level alone.
The masks select stars; they do not alter pixels or signed subtraction.

A mask the stacker recorded is exact. When you measured a mask from the
finished stack's stars instead, set the source's `clipping_origin` to
`"measured"`. The fit accepts a measured mask, but automatic PSF matching
(`photometry_options={"psf_matching": ...}`) refuses it: matching widens every
clipped sample, so it needs the stacker's mask or a physical ceiling.

`saturation_level(header)` reads the raw saturation level a FITS header
declares, as an astropy `Header` or a dict: `SATURATE`, then `SATLEVEL`, then
the largest value the integer encoding (`BITPIX`, `BSCALE`, `BZERO`) holds. It
returns `{"level": 65535.0, "source": "encoding"}`, with `source` one of
`"saturate"`, `"satlevel"` and `"encoding"`, or `None` when the header declares
no level. It never reads an observed range such as `DATAMAX`. Automatic measurement examines up to
4096 candidates independently of the usable-star budget, applies eligibility
checks before that budget, samples across stellar brightness, and checks the
fit against the complete eligible pool. `eligibleStars`, `sampledStars` and
`samplingStabilityRms` report these decisions. A failed broader validation
returns a skipped outcome. Manual subtraction can omit saturation evidence.

`blend_emission_rgb(broadband, residuals, lines, *, negative="preserve")` projects
signed mono residuals into linear RGB. Each line contains its exact `plan`,
`reference_channels` (RGB indices in reference order), an artistic `amount`
from 0 to 5, and optional explicit `background_offset` (default 0). The original
residual remains signed. `negative="positive_contribution"` limits only the
added contribution. Fitted plans record `referenceFluxRatios`; manual plans
with multiple references must supply these measured or explicit ratios.
For stellar ratios r_j=F_Bj/F_B0, projection uses k_j=sum(a_i*r_i)/r_j and adds
amount*(E-background_offset)/k_j. Independent input gains commute with this
conversion. It is an empirical emission residual, not pure line flux.

Calibrate the broadband stars before adding emission. To apply their measured
gains to an already normalized RGB contribution, call
`add_rgb_contribution(base, contribution, *, gains=(1,1,1))`; offsets apply to
the base only. `blend_display_structure(narrowband, broadband, amount)` mixes
prepared starless RGB display images in [0,1], before restoring RGB stars once.
Amount 0 keeps narrowband, 1 keeps broadband, and intermediate amounts require
common coverage. All three functions return new arrays and preserve inputs.

### Validate profiles and export calibrated line flux

`measure_and_fit_continuum` and its masked twin accept
`photometry_options={"psf_matching": {"target_fwhm": 5.0}}` for explicit Gaussian
broadening on copies. Omit `target_fwhm` to choose 1.05 times the broadest measured
profile. The plan records raw/prepared revisions and kernels;
`subtract_continuum` replays them on the original arrays. Saturation evidence
is still required for every original input. Held-out pixel validation defaults
to `max_pixel_residual=0.15` and remains mandatory for automatic host use when
the plan is subtracted from images that still have their stars.
The result's `pixelValidation` report distinguishes cores/halos from aperture
flux error. Gaussian matching can still fail this check. When the plan will be
subtracted from starless images, pass `photometry_options={"target": "starless"}`:
the check still runs and its report (with `target: "starless"`) is kept, but a
failed check does not refuse the fit, since a starless image has no stars to
leave cores or halos. The weights are still fitted on the images with stars.

`balance_narrowband(..., star_mask_radius=8)` excludes star circles from curve
statistics while preserving image coverage. `None` includes stars.
`reduce_green_excess(image, amount)` returns a copy of bounded display RGB,
reducing green above both red and blue. Use it after palette mapping and before
restoring an RGB-star layer. The input is unchanged.

`solve_emission_flux(residuals, plans, calibration)` returns `(images, report)`.
The calibration mapping supplies `revision`, `unit`, `lines`, exact `sources`,
`narrowband_response`, `reference_response` and optional `residual_covariance`.
Rows follow the plan/line order, references follow each plan. Responses include
all exposure/gain/throughput factors in the exact input units. The operation
subtracts the fitted broadband responses before solving coupled lines. Signed
samples and common coverage are retained. The report embeds calibration/plans
and propagated covariance. Missing covariance means unknown uncertainty;
response, coefficient and zero-level uncertainty are not included. Filter labels cannot
supply a physical flux calibration.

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

Image-based validation also audits isolated candidates excluded for clipping or
saturation. They never train the fit. Their observed residual profiles must all
be measurable and below the same absolute limit; `clippedStars`,
`clippedProfiles` and `clippedMaxAbsoluteFraction` record this separate check.
It prevents a clean unsaturated sample from hiding clipped-core artifacts and
does not infer lost flux. The held-out report keeps both its 90th-percentile
and maximum profile error.

`screen_rgb_stars_reduced(nebula, original, starless, reduction)` returns display
RGB with a reduced screen-star layer. Reduction 0 preserves ordinary screen
recombination. Above 0, each star of the extracted layer is drawn again
smaller about its center, half its size at 1, from its own samples, so it
keeps its profile and colors; bright cores are dimmed more than faint stars,
and the faintest stars fade out. Missing coverage masks whole pixels. The
inputs and starless nebula are unchanged.
This changes display prominence/apparent size, not linear or PSF measurements.

Calibrated export requires `continuumCoefficients` (Python alias
`continuum_coefficients`): exact per-plan coefficient snapshots in reference
order. Residual zero-level calibration depends on these weights. A changed
fit/manual weight is rejected even when the raw source revisions are unchanged;
update the explicit zero levels and snapshots after recalibration. Reports and
cache identities retain the snapshots.

`split_rgb(image)` returns the red, green and blue planes of a **linear**
one-shot-color stack as three mono arrays: channel stacks for the color
composition functions. `unmix_lines(image, responses, noise=None, sky=None)`
separates the emission lines a dual-band filter passes instead. Each response
is a mapping of the sensor's `red`, `green` and `blue` shares of one line, such
as `{"red": 1.0, "green": 0.11, "blue": 0.07}` for H-alpha and
`{"red": 0.045, "green": 1.0, "blue": 0.63}` for OIII on a Sony IMX571. It
returns `(lines, report)`: one mono array per response, and the `weights`,
`noise`, `sky`, `lineSky` and `lineNoise` it used. `noise` and `sky` are
measured from the stack unless given, three numbers each. The result is linear
and signed, and a pixel uncovered in any plane is uncovered in every line.

`stretch_rgb_stars(original, starless, amount=5)` takes an aligned **linear** RGB
original and its linear starless result, extracts the residual, and returns
stars stretched with the SetiAstro-style rational tone. Amount [0,8] controls
prominence: lower is fainter; 0 keeps the normalized residual without nonlinear
lift. Shared source normalization handles physical units. This is the tone
formula, without PixInsight's optional saturation/SCNR processes.
`screen_rgb_star_layer(nebula, stars, reduction=0)` screens the display layer over
a display nebula with optional linked star reduction [0,1]. Inputs are unchanged;
missing coverage masks whole RGB pixels. Run star separation before stretching.

`compose_comet(comet, comet_starless, star_layer, nucleus=(x, y), path=[...])`
puts a comet over its star field. All three images are linear, mono or RGB, on
one grid: a stack made on the comet (`StackOptions(comet=...)`), the same with
what is left of its stars removed, and the stars alone of a stack made on the
stars, which is what `rc_astro_process_image` returns as the stars image of a
linear input. The result is the starless comet plus the star layer, still
linear. Within `head_radius` of `nucleus` the comet stack's own pixels are
kept, since a star removal tool takes parts of a coma for stars. Within
`path_radius` of `path`, the points the nucleus drew across the star stack (the
reference's nucleus less each frame's `comet_shift`), the star layer is left
out, since it holds pieces of the smeared comet. The radii default to 4% and
3% of the picture's longer side.

### Joint or reference canvas

```python
channels = [seiza.CanvasChannel(ha_lights, flat=ha_flat),
            seiza.CanvasChannel(oiii_lights, flat=oiii_flat)]
ha = seiza.LiveStacker.open_fits_joint_canvas(channels, channel=0, options=options)
for path in ha_lights:
    ha.push_fits(path)
ha.save_context("union.seiza-stack")
oiii = ha.open_fits_on_canvas(oiii_lights, flat=oiii_flat, options=options)
for path in oiii_lights:
    oiii.push_fits(path)
```

Joint mode builds the union of connected filter footprints; the first group's
first light anchors geometry. Each filter keeps its own calibration and
normalization, and missing coverage stays NaN. `CanvasChannel` accepts `paths`
and optional `bias`, `dark`, `flat`, `dark_exposure_seconds`, exposed as read-only
properties. `open_fits_joint_canvas` also accepts `max_canvas_megasamples` and
`cancel` like `open_fits_expanding`; `channel` is zero-based (default 0).

For faster reference mode when a saved canvas already covers all filters, use
`LiveStacker.open_context(...).open_fits_on_canvas(...)`. Joint mode adds a
geometry pass over every group; do it once and reuse its result. Stellar overlap
is required between panels; normalization needs overlap within each filter.

### Expanded mosaics with calibration sessions

For an ordinary fixed-size stack, pass Python records and paths directly.
The first light is already integrated using its session:

```python
session = {"flat": donor_flat, "sky_flat_pedestal_adu": 300.0}
stack = seiza.LiveStacker.open_fits_sessions(paths, [session], [0] * len(paths))
for path in paths[1:]:
    stack.push_fits(path)
```

`LiveStacker.open_fits_expanding_sessions` prepares every original light with
its assigned calibration before planning the canvas. It returns an empty stack;
push every original file, including the anchor, in its original order:

```python
sessions = [
    {"bias": "bias-a.fits", "flat": "flat-a.fits"},
    {"bias": "bias-b.fits", "flat": "flat-b.fits",
     "tolerances": {"light_rotation": {"basis": "measured", "degrees": 90.0}}},
]
stacker = seiza.LiveStacker.open_fits_expanding_sessions(
    paths, sessions, [0, 1, 0], max_canvas_megasamples=256)
for path in paths:
    stacker.push_fits(path)
```

For a monochrome panel missing its own flat, use a compatible donor, for
example `{"flat": "green-donor.fits", "sky_flat_pedestal_adu": 300.0}`.
This subtracts the detector's smooth sky imprint and retains the raw pedestal.
Use zero for an already bias/dark-subtracted sky level when the session has
a bias or dark master. Omit the key for ordinary flat division.

Pass the same `sessions` and `assignments` to `seiza.detect_defects(paths, sessions=sessions, assignments=indices)` to learn a defect map after each light’s assigned calibration.

Each session supplies a complete gate; omitted values use native defaults.
A fitted-pedestal recipe supplies `flat` (already normalized) and `pedestal`,
without bias or dark. `normalized_full_scale=65535` rescales only images that
declare normalized `0:1` bounds, matching PSF Guard's loader.
Assignments are immutable and survive checkpoints and reintegration. Changed
sources or masters are refused. See [session planning](../docs/calibration-sessions.md)
for file identity, memory and pipeline behavior.

`LiveStacker.open_fits_sessions_with_reference_image(reference_image, paths,
sessions, assignments, channel_reference)` takes the same sessions on one
reference grid instead of a canvas. `paths[channel_reference]`, calibrated by
its own session, sets normalization and noise weighting, and the stack starts
empty. Stacks that share the reference image, the channel reference and its
session put their lights on one grid, scale and weight, so each session can be
stacked on its own and the stacks combined, as distributed stacking does.

### Distributed stacking

`seiza.run_channel(plan, store)` stacks a channel as partial stacks, one per
session, into a store, and combines them, running only the steps whose
outputs the store lacks (see
[distributed stacking](../docs/design/distributed-stacking.md)). Each session
aligns to the reference image and is normalized and weighted against the
reference light, calibrated by its own recipe, so the partial stacks combine
into what one stack of every light gives, apart from rejection, which runs
within each session.

```python
reference = {"image": "n1/L_001.fits", "light": "n1/L_001.fits",
             "calibration": {"bias": "n1/bias.fits"}}
sessions = [{"lights": n1_lights, "calibration": {"bias": "n1/bias.fits"}},
            {"lights": n2_lights, "calibration": {"bias": "n2/bias.fits"}}]
outcome = seiza.run_channel(
    {"reference": reference, "sessions": sessions,
     "options": {"reintegration": {}, "contributor": "me"}},
    "store")
tile = seiza.PartialStack.open(outcome["tile"]["path"])
tile.mean, tile.weight, tile.coverage   # numpy arrays
```

`seiza.SessionStep.plan(reference, session, options)` computes one session's
key from its files' contents; `run()` stacks it, and `run_into(store)` returns
the stored partial stack or stacks and stores it. With `"keep_context": True`
in the options, a session that gains lights is extended from its stored
context, and the answer's `extended_from` names the step it was extended
from; `LiveStacker.add_session_lights(paths, session)` is the call underneath
for a host that pushes lights itself. `PartialStack.read_identity`
reads a file's identity cards without its pixels, and `PartialStack.combine`
combines stacks on one grid.

### Calibration library: grading and selection

Python holds the calibration library as Rust hosts such as PSF Guard do
(`seiza_calibration::library`): the same objects and calls, no request
round trip. Records are snake_case dicts of the `Calibration*` types (frames,
lights, quality rows); nothing here opens a file.

```python
rules = seiza.CalibrationRules(
    {"dark_choice": "complete"},                              # the server's layer
    {rig_uuid: {"name": "SpaceCat61", "values": {"dark_reach_days": 400}}},
)
nights = seiza.CalibrationNights(night_boundaries, frames=frames, rules=rules)
quality = seiza.CalibrationQuality(quality_rows)
grades = quality.regrade(frames, rules, nights)   # current measurements only
frames = quality.keep_out(frames, grades)         # each frame's kept-out reason
library = seiza.CalibrationLibrary(frames, groups=seiza.FlatGroups(grouping_rows), rules=rules)
for light in lights:
    selection = library.select(light, rules.for_light(light))
    session = seiza.calibration_resolve_session(selection, quality)
    print(session.key, session.recipes)
```

`CalibrationRules(global_settings, rigs)` checks every value the way a
settings panel saves it and raises `ValueError` naming the setting (and rig).
`for_rig` and `for_light` give a `CalibrationRigRules`: `value(key)`,
`source(key)`, `set_by(key)`, `mode(check)`, `notes()`, `tolerances()`,
`grouping_limits()`, and `admits_sensor(light, frame)`, the sensor test
selection asks. With `allow_flat_gain_offset_mismatch` on, it lets a flat
master whose `dark_subtracted` is set differ from the light in gain and
offset. `calibration_settings_schema()` lists the settings in
the order a panel shows them, with labels, help, ranges and defaults, and
`calibration_setting_check(key, value)` judges one value: `valid`, the
`error` in words, the value as `text`, and whether it means the `default`.

`CalibrationNights` holds where each frame's night begins; given the frames
and rules, each rig's `night_zone` setting applies over its frames.
`CalibrationQuality.regrade` grades only current, fingerprint-matching
measurements and returns `CalibrationGrades`; `measurement_state(frame)`
tells stale, failed and missing measurements apart. `keep_out` reads each
frame's `kept_out` as the stray-light mark an older build left, so give it
the frames as the catalog stores them, not frames it returned. A `FlatGroups` book is
built once from stored grouping rows, with each rig's limits from
`rules.for_rig(rig).grouping_limits()`, and reused across selections.

`select(light, rules, flat_association="automatic",
dark_association="automatic")` returns a `CalibrationSelection`: each kind's
frames nearest first, the kept-out matches, the flat basis and family, and
`match_tolerances()`. Set an association to `"one_set"` to take every
eligible frame of that kind as one supplied set, without the automatic
64-input cap; check the set first with `library.check_associations(rules,
...)`, which raises `ValueError` for frames that cannot integrate together.
`CalibrationSelection(frames, rules, ...)` builds the selection of frames a
host chose or verified itself.

`calibration_resolve_session(selection, quality, flat_star_masking=False,
flat_stability=None)` gives the `CalibrationSession`: its `key` (policy
version 5: what its masters are made from, as a set, so lights whose masters
take the same frames share one), the stack gate `tolerances`, and the bias,
dark-flat, dark and flat `recipes`. An unverified selection is a preview:
verify the sources and resolve again before building. Lights with equal
keys calibrate identically; the first one stands for the session.

### Shared calibration master execution

Build a session's recipes in order, telling the session what happened:
`session.record_failure(kind, reason)` blocks every master built on a failed
one. Once every master has built or failed, `session.plan_flat_use(lights,
without_masters="fit_pedestal")` decides how the flat applies to the
session's own lights; with neither a bias nor a dark master it asks for a
pedestal fitted from `application["sample_lights"]`, which
`session.accept_pedestal(estimates, pinned=None)` accepts or refuses
(`without_masters="force"` applies the flat regardless).
`calibration_coherent_cohort(kind, frames, rules)` gives the frames one
master integrates and those it drops, for previews. A host that builds its
own masters, as PSF Guard does, makes the decisions a session's recipes are
made of with the same calls: `calibration_adopted_master` (the external
master a light takes), `calibration_dark_level_screening`,
`calibration_pedestal_sample_lights`, `calibration_pedestal_hint`,
`calibration_pedestal_from_fits`, `calibration_family_key`,
`calibration_pedestal_moved`, `calibration_flat_set_label` and
`calibration_describe_finding`.

`FlatRetry(first, candidates, rules, session=...)` decides a flat master's
retries from measured build feedback (`FlatAttempt`): leave a drifting
minority out, else take the next flat session, else keep the first set with
a note, or withhold it when the policy keeps no unstable set. The session
gives the retry policy and held-back flats (a supplied set never takes
another session), and `rules` come from the selection; without a session,
pass `held_back` and `policy`:

```python
retry = seiza.FlatRetry(first_attempt, raw_flats, selection.rules, session=session)
decision = retry.next()
while decision["action"] in ("try_trimmed", "try_alternate"):
    built = build(decision["inputs"])              # None when no master came of it
    (retry.trimmed if decision["action"] == "try_trimmed" else retry.alternate)(built)
    decision = retry.next()
```

`rebuild_first` says the first build is a memo to build again for real. A
[complete host execution loop](examples/calibration_retry.py) shows retries,
memo rebuilding, publication and cleanup.

`master_flat_stability(master=..., inputs=[{path, exposure_seconds,
skipped}], bias=None, dark=None, dark_exposure_seconds=None,
normalized_full_scale=None)` measures each source against a master file. It
returns `algorithm_version` (2), `feature_pixels`, `drift_threshold`,
`disagreement` and indexed `errors`. Missing or incompatible inputs count as
drifting; skipped inputs have zero disagreement. `normalized_full_scale=65535`
preserves PSF Guard's declared-unit XISF handling. Mono, RGB and CFA data use
separate sample planes. See [the execution contract](../docs/calibration-library.md).

`master_flat_stability_images(master, inputs, *, bias=None, dark=None,
input_metadata=None, bayer=None, dark_exposure_seconds=None,
dark_bias_subtracted=False)` measures cached float32 NumPy images without file
I/O. Arrays must be C-contiguous mono `(H,W)` or interleaved RGB `(H,W,3)`;
raw CFA uses mono plus `bayer={pattern, x_offset, y_offset}`. All pixels already
use the same units. Metadata is omitted/empty or aligned to inputs, with
`exposure_seconds`, `bayer` and `skipped`. The bindings copy buffers for the call;
the host retains its original caches. File and cached-image measurement execute
the same algorithm and return `FlatSetStability`.

### Analysis baselines and stellar SNR

The result dictionary uses snake_case (`median_star_snr`, `median_normalized_noise`).
Frames now include median unsaturated-star peak SNR. Filter groups expose
measured-frame medians of star count, HFR, FWHM, eccentricity, noise, background
and stellar SNR, plus gain-normalized noise. Raw noise/background retain native
input units; normalized noise uses reference units. Missing measurements are
null/None. See [measurement definitions](../seiza-analysis/README.md#measurements-and-physical-meaning)
for population, units and limitations. Thresholds and rejection remain caller-owned.

### Completed-stack reports

Capture context at the same point as the result, before finishing or adding
more frames. Reporting reads the result's existing maps; it does not reread
images or run star detection.

```python
context = stacker.report_context()
snapshot = stacker.reintegrate()  # or stacker.snapshot()
report = snapshot.report(context)
Path("stack.html").write_text(seiza.stack_report_html(report), encoding="utf-8")
Path("stack.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
```

`DrizzleResult.report(context)` uses accumulated drop area times frame weight,
not frame counts. Final sample decisions refer to the reintegration grid.
Both `report` methods accept no context when input history is unavailable.
Use context from the same run; matching counts alone cannot establish identity.
Restored contexts can lack exposures and registration measurements. In-memory
inputs without file provenance have unknown exposures. The admitted ledger
does not retain failed attempts; preserve push outcomes separately if needed.
The standalone HTML has light/dark themes, bounded per-channel support maps,
expandable input records, and a download of its embedded JSON.

### Combining completed stacks

Report generation is optional. A collection contains independent stack results; it
never re-registers images or infers shared sky coverage. Labels are nonempty and
unique (ignoring case and surrounding whitespace), and input order determines the
initial selection. Missing filters and different output sizes are supported. RGB
components remain inside their own stack, distinct from collection labels.

The collection JSON is `{ "schema_version": 1, "title": "SHO", "stacks":
[{ "label": "S", "report": <PostStackReport> }, ...] }`.
The HTML embeds the validated collection for download, uses no network resources, and
supports keyboard controls, search, 100-row pagination and printing all stacks.
Rejected attempts appear when supplied in host provenance. Empty context remains
unknown, not zero exposure. Maps are bounded summaries; this is not a crop tool.

Rendering saved JSON does not reread images or compute checksums. Building the
original post-stack report scans existing support maps and copies ledger metadata;
CLI provenance additionally hashes input/output files. Reporting never enables
reintegration by itself.

Python: `html = seiza.stack_collection_html(collection)` returns a string and raises `ValueError` for invalid collections or nested reports.

### Cached flat evidence and correction workflow

The measuring stages of flat grouping are the ones PSF Guard runs, on
records the host keeps; the host reads headers and pixels when asked.

- `calibration_flat_sessions(frames, nights, rules)` gives the raw flat
  sessions to measure, one night of one family each. A `FlatSessionPlan`
  names the `combined()` flats to read, its `response_key()`, and the
  `pending_row(pedestal)` or `measured_row(pedestal, read, bin, response,
  unread)` to keep, `response` being `flat_build_response`'s answer.
  `PedestalTable(frames, quality)` gives each session's pedestal
  (`for_session`) and the pedestal under lights (`light_pedestal`).
- `calibration_family_questions(library, rules, rig, lights_of, header)`
  asks the lights of each imaging session which response family their flats
  come from. `lights_of(session)` returns a session's lights as `{path, at,
  angle, filter, target}`; `header(path)` returns a light's header record,
  or None. A `FamilyQuestion` that is `answered` needs nothing read.
  Otherwise read its `sample()` lights binned, take each
  `representatives()` session's response plane with its pedestal out
  (`flat_response_without_pedestal`), and keep `decide(representatives,
  binned, planes, pedestal)`'s row in the grouping's `family_evidence`.
- `calibration_change_question(groups, event, session, lights)` asks the
  lights shot during a change which side of it they stand on, for each
  `(event, session)` of `groups.sessions_in_windows()`; those in
  `groups.sessions_needing_evidence()` have no answer yet. For each
  `ChangeFilter`, measure `change_map(before, after)` from its
  `map_responses()` and keep `ChangeQuestion.row(fits)` with each filter's
  `fit(binned, reference, map, pedestal)` in the grouping's `evidence`.

Store the rows unchanged and build the `FlatGroups` book again. No lights
read means retry later; lights read but no useful background or fit are
kept as undecided. The core keeps PSF Guard's nearest-angle tie policy and
refuses missing fits as proof of similarity.

Correction masters use **`flat_change_map`**, preserving the full compact map;
`flat_evidence_change_map` masks border vignetting specifically for light fitting.
Apply a correction with `flat_apply_change_map(..., bin=..., divide=...)`. Keep
the original master metadata and include the correction key in cache identity.
File verification, atomic publication and failed cache recovery remain host
responsibilities.

Manual `group_overrides` and `light_choices` are already core features on grouping
rows. Feed PSF Guard's existing rows directly; the library selector enforces
hard physical gates and resolves stale/orphaned choices. Manual light-choice
entries can use an exact full path in `file_name`. It takes precedence over
basename entries for that light, keeping same-named files from different
folders separate.

### No report, cheap report, rich report

Skip context/report construction entirely when reporting is disabled. The shared
`prepare_stack_report(report=None, *, level="cheap", inputs=())` helper returns
`None` for `level="none"` and does not open inputs. Cheap uses the existing
completed-stack report; rich adds an explicit source-analysis pass:

```python
report = snapshot.report(context)
cheap = seiza.prepare_stack_report(report, level="cheap")
rich = seiza.prepare_stack_report(report, level="rich", inputs=light_paths)
Path("rich.html").write_text(seiza.stack_report_html(rich), encoding="utf-8")
```

Rich requires explicit source paths and retains failed measurements. It reads
original source pixels without stack calibration, measures stellar quality,
and computes sampled equal-weight depth curves; these are not final-stack
noise/SNR estimates. Results and per-stage timings are in
`report["provenance"]["reporting"]["analysis"]`. No mode changes the stack.
Cheap chart rendering also works on previously saved reports. Downgrading rich
to cheap removes the rich-analysis payload without reading source images.
The C twin is `seiza_prepare_stack_report_json`, taking `{report, level, inputs}`
with camelCase report keys and returning camelCase JSON (`null` for none).
Whole-file checksums are CLI provenance behavior, not performed by this helper.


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

### File-backed calibration coordinator

`CalibrationFiles(lights, cache, *, library=None, provided=None,
rules=None, incomplete="stop", flat_association="automatic",
dark_association="automatic", flat_star_masking=False, flat_stability=None,
choices=None, group_overrides=None, light_choices=None)` uses the same native
file coordinator as the desktop C ABI. `rules` is a `CalibrationRules` object.
`analyze(cancel=None, progress=None)` grades/groups/matches without building
masters; `prepare(review_key, cancel=None, progress=None)` revalidates the review
and publishes each unique dependency and corrected flat atomically. Reports
are snake_case records including `snapshot`, `flat_work`, `missing`,
`light_paths`, staged `paths`, `file_sessions` and `sources`.
`CalibrationFiles.verify(sources)` refuses changed inputs/masters before use.
Callback exceptions and Ctrl-C are preserved; work releases the GIL.

The coordinator is optional. Database-backed applications can keep using the
individual native calibration, quality, session, and evidence classes with
their own caches and pixels. See [file calibration](../docs/calibration-files.md)
for native Rust/C examples, cache identities, cancellation, and source rules.

## License

Apache-2.0

### Screen lights for trees and cloud

```python
for path, light in zip(paths, seiza.screen_lights(paths)):
    if light["finding"]:
        print(path, light["finding"])   # {"flag": "obstruction", "shadow": "branch"}
```

`screen_lights` looks for what passes in front of the sky during a run, before
a stack picks its reference. It compares each light with those taken just
before and after it, aligned by their stars. It changes no files.

Each result has these keys:

- `problem`: why the light could not be measured, or `None`.
- `shadow_contrast`: the strongest local fall in sky level, as a fraction. It
  says how dark a shadow is, not how much of the frame it covers.
- `finding`: `None`, or a dict whose `flag` is `obstruction` (with the kind of
  `shadow`), `streak`, `stars` (with `candidates` and the session's `typical`
  count, both 80 at most) or `haze` (with `transmission`, the share of
  starlight left).
- `cleared`: why a shadow is not an obstruction. `repeated_sky` moves with
  the stars, `matched_brightness` is as bright as in aligned exposures,
  `persistent_edge` is a small mark fixed to the sensor's edge, and
  `lasting_sky` still shows in exposures half an hour or more away.

Dark nebulae can look like an obstruction in a run too short to tell them
apart, so check flagged lights. Isolated
shadows and short runs can pass.

By default, lights are compared within their folder and filter. For uploads
stored in separate directories, use `seiza.screen_lights(paths, groups=session_ids)`
to replace folders with case-sensitive group names. Supply one string per path.
Repeated paths must have the same name and contribute evidence only once.
Within a group, screening follows file name order with the full path breaking
ties. Results follow input order. Pass the whole group again after adding lights.

Filter checks still apply. The checks over time need to know
when each light was taken. That comes from a Seestar or ASIAIR file name
(`Light_<target>_<exposure>_<filter>_<yyyyMMdd-HHmmss>.fit`), or else from
`DATE-OBS`.

The limits were tuned on Seestar S30 and S50 lights. They scale with the
sensor and the exposure for other cameras. Lights must be 16-bit and
single-plane, with sides of at least 480 pixels.

`progress(completed, total)` hears each light as it is read. `cancel` is a
callable that returns true to stop, which raises `ValueError`.

### Check the sky after bias and dark subtraction

```python
sky = seiza.calibration_diagnostics(light_path, bias=bias_path, dark=dark_path)
if sky["indeterminate"] is None:
    print(sky["corrected_median"], sky["units"], sky["negative_fraction"])
```

Pass one FITS or XISF light and optional master paths. `dark_exposure_seconds`
overrides the master dark's exposure. Seiza checks compatibility, including
gain and offset, and uses the same bias handling and dark scaling as stacking.
A supplied `flat` is checked but the measurement precedes flat correction.
Incompatible masters raise `ValueError`. No files are changed.

Each cell of a 3 by 3 grid contributes a centred patch up to 64 pixels on
each side. `sample_count` counts finite raw and corrected pairs across all
channels. `raw_median` and `corrected_median` use those same positions.
`negative_fraction` counts strictly negative residuals as a share of the
pairs. `dark_scale` is 1 for an unscaled dark and `None` without a dark
or when the scale cannot be determined. With no bias or dark, the two
medians agree.

Supply masters in the light's units. `units` reports declared XISF 0 to 1
bounds as `normalized`, otherwise the light's `BUNIT` or `native` if absent.
There is no automatic conversion or rejection threshold. If `indeterminate`
is `missing_exposure` or `no_valid_samples`, the count is zero and the
medians and fraction are `None`.

### Review raw lights before stacking

```python
measurements = [seiza.measure_light_quality(p, group="scope A") for p in paths]
for path, result in zip(paths, seiza.classify_light_quality(measurements)):
    if result["status"] != "OK":
        print(path, result["status"], result["reason"])
```

Each measurement reads one mono or raw Bayer exposure. Catch `ValueError`
for unreadable lights and keep their paths separate. Pass complete measurements
to the classifier in the same order. Use `group` and `panel` to separate rigs
and pointings, and `filter` or `exposure_s` to override missing header data.
Each frame uses one detection pass for its optical preset. The detector
uses 16-bit samples. A camera with a higher declared saturation level keeps
its physical sky and contrast measurements while the detector scales its
own copy. Clipped mono and Bayer cores are excluded even when filtering or
interpolation hides the clipped pixel.

For comparison, unit-range images and 8-bit camera data use a 0–65535
scale. This includes FITS integers normalized by 65535 or 65536. Supply
`SATURATE` or `SATLEVEL` when the camera uses only part of the storage
range. Floating-point FITS with samples above 65535 ADU also needs one
of these keywords. Without a known range, measurement raises `ValueError`
so the detector cannot silently clip the stars.

For normalized images, limits up to 1 are already in normalized units.
Larger limits are in camera ADU. Use `normalized_full_scale` to specify
the original ADU value represented by 1.0. For example, an 18-bit image
divided by 262143 with `SATURATE=200000` has a clipping limit of
200000/262143. Pass `normalized_full_scale=262143` for that image.
This option affects only the clipping limit on normalized inputs.

Without an override, normalized integer FITS uses its `BSCALE` step.
For normalized floats, conventional full-range limits such as 255, 65535
and 262143 represent 1.0. A partial limit between 255 and 65535 uses
65535 when the pixels round-trip to whole 16-bit counts. For other
ambiguous limits the reader raises `ValueError` and requests the divisor.

For wide integer files, a limit of 65535 or less identifies unexpanded ADU.
For larger values the reader checks whether the samples represent
16-bit counts expanded by a bit shift or across the full integer range.
If neither fits, a declared limit keeps the data in camera units.
Without a limit, values beyond the 16-bit range use the full storage
range. These checks tolerate up to 0.1% outliers among finite samples.

FITS keywords are matched without regard to case, including `XPOSURE` as an
exposure fallback. XISF accepts quoted and unquoted text keywords. The
astrometric solution and filter can also come from XISF properties.

Small dithers are allowed at scales below 120 arcseconds per pixel.
At coarser scales both pointing and scale must match exactly. Without a
scale, pointings must match exactly. If both lights lack coordinates, supply a
shared, nonempty `panel`. In that case the pixel scales must match exactly
or both be unknown. The order of the files does not affect grouping.
Regional comparisons need both a pointing and a compatible orientation
from WCS or from pier side plus a known angle (`ROTATANG`, `ROTATOR` or
`ROTPOS`) and matching `ROWORDER` declarations, if present.
For the 4×4 grid, a pointing must be within 0.5% of the short
image side of the reference pointing. Larger dithers up to 12% and
meridian flips can still contribute to whole-frame comparisons.

The classifier reports `flags`, `peers` (including the light) and median
`typical` metrics. Relative checks need at least three comparable lights with
the same known exposure length and filter, including two with usable stars.
Filter matching ignores case and surrounding spaces. Absolute checks such as
`dark_center` can still flag a single light. These flags suggest inspection.
They never change the source, stack membership or calibration.

The `illumination` flag compares center-to-ring differences across at least
six tightly aligned visits with usable stars. A change must also appear in
neighboring central cells. Stable vignetting and a bright nebula common to
all visits should not trigger it. A stronger change across neighboring
regions anywhere in the field can trigger `background`.

For solved mono lights you can also compare the same sky after flat correction.
Use matching master bias and flat paths, in the same detector units as the
lights. A bias-corrected flat must carry its calibration metadata.

```python
masters = {"bias": str(bias_path), "flat": str(flat_path)}
measurements = [
    seiza.measure_light_quality(p, group="scope A", background_calibration=masters)
    for p in paths
]
results = seiza.classify_light_quality(measurements)
```

Set `fixed_camera=True` in the masters dictionary only if the camera stayed
fixed on the scope as the sky rotated. Master compatibility errors raise
`ValueError`. The original star and illumination measurements stay on the
raw light. The optional `calibrated_grid` holds 12 × 12 cell medians relative
to the frame's overall level and the sky geometry. It is absent for Bayer,
unsolved or undersampled images. The classifier registers these grids by WCS,
including across meridian flips. A coherent bright or dark patch compared
with at least five other usable visits can flag `background`. Four neighboring
cells must agree in sign and exceed both the scatter across visits and a
noise allowance of at least 2% of the calibrated sky level. Keep different
calibration setups in separate groups. A persistent defect shared by the
whole group can go undetected.

### Overnight transient flags

For one field, pass independent solved mono images in increasing time order.
Each midpoint is a Julian date TT. The optional catalog is a local
`minor-bodies.bin`. Omit the reference to search for moving sources only.

```python
frames = [seiza.detect_frame(image, wcs, jd, sigma=4.0)
          for image, wcs, jd in exposures]
for flag in seiza.flag_transients(frames, reference=deep_frame["sources"],
                                  catalog_path="minor-bodies.bin"):
    print(flag["kind"], flag["ra"], flag["dec"], flag["east"], flag["north"])
    for frame_index, source_index in flag["hits"]:
        print(frames[frame_index]["sources"][source_index])
```

A frame is a dict with `jd` and `sources` (J2000 RA and Dec in degrees).
`radius_arcsec=1.5`, `min_frames=4`, `max_speed=600.0` (arcseconds per hour)
and `catalog_radius_arcsec=10.0` tune the search. See the
[science guide](../seiza-science/README.md) for motion units, reference
coverage and limitations. These flags require review.
