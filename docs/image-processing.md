# Image processing

[Documentation](README.md) · [Performance](performance.md)

Keep calibration and stacking inputs linear. Apply background correction and
deconvolution before display stretching.

## Stacking

Stack linear FITS or XISF light frames, with optional bias, dark, and flat
masters. Seiza selects a reference frame, calibrates and registers the lights,
normalizes backgrounds, and integrates them with online delta-sigma rejection.
Add `--reintegrate` to reject trails and other transients using the completed
stack. Use `--drizzle 2` for a grid twice as fine when the data is undersampled
and dithered.

The defaults use quadratic registration, local background matching, inverse-noise
weighting, and Lanczos-3 resampling. Seiza aligns cropped frames and frames
rotated by a meridian flip to the reference grid.

Add `--select` to pass every light and let Seiza choose which frames to keep.
It rejects outliers relative to the rest of the batch: too little starlight
(cloud or haze), too few stars, elongated stars (wind or guiding errors), or
bloated stars (lost focus or poor seeing). Seiza stacks the remaining frames
against the best frame, weighting each by its noise and star width together to
maximize faint-star signal-to-noise.

Three-plane inputs produce linear RGB stacks. Seiza calibrates raw Bayer frames
before VNG demosaicing; MHC, bilinear, and Bayer drizzle are also available.
The output is unstretched `float32` FITS, or XISF when the output path ends in
`.xisf`. `--preview` writes a separate display image.

```text
seiza stack lights/*.fits --output stack.fits \
  --bias master-bias.fits --dark master-dark.fits --flat master-flat.fits \
  --reintegrate --preview stack.png --report stack-report.json
```

![Eight-frame Sadr and Crescent Nebula H-alpha stack](images/stacking/sadr-ha-8-frame.jpg)

*Eight 300-second H-alpha frames stacked on the first frame's pixel grid. The
JPEG uses a display-only stretch; the stack itself remains linear `f32` FITS.*

Rust, Python, and C hosts use the incremental `LiveStacker` engine. Save a
`.seiza-stack` context to resume in another process with the registration and
rejection history intact. Rust hosts can use `SkyOrientationPlan` to reproject
a solved stack onto a north-up, east-left grid and obtain the updated FITS WCS.

`seiza stack --comet NAME` stacks on a comet: each frame is registered on the
stars, then shifted by the comet's motion since the reference frame, computed
from its orbit, the plate solution, and each frame's capture time.

| Stacked on the stars | Stacked on the comet | Comet over the star field |
| --- | --- | --- |
| ![Comet Lemmon smeared and split by color](images/stacking/comet-lemmon-on-stars.jpg) | ![Comet Lemmon sharp, with star trails](images/stacking/comet-lemmon-on-comet.jpg) | ![Comet Lemmon over round stars](images/stacking/comet-lemmon-composite.jpg) |

*C/2025 A6 (Lemmon), 110 raw 30-second red, green, and blue frames over an
hour, during which the comet moved 180 pixels. Stacked on the stars, the comet
smears and its colors separate because the filters were captured sequentially.
Stacked on the comet, tail streamers appear while the stars turn into rows of
dashes. The third image uses `seiza color comet`: the comet stack with its star
trails removed, combined with the stars from the first stack while linear, then
color-calibrated against 414 Gaia stars. StarXTerminator separates the stars
from both.*

```sh
seiza stack R/*.fits -o comet-R.fits --reintegrate --comet "C/2025 A6"
seiza stack G/*.fits -o comet-G.fits --reintegrate --comet "C/2025 A6" \
  --reference-image R/first.fits      # and blue; then all three without --comet
seiza color rgb --no-register --normalization none \
  --red comet-R.fits --green comet-G.fits --blue comet-B.fits -o comet.fits
seiza color comet --comet comet.fits --stars stars.fits -o picture.fits
seiza color-calibrate picture.fits -o calibrated.fits --display picture.jpg
```

For panels registered by a host, registered-frame integration accepts panel
IDs to match backgrounds and taper remaining differences across their
overlaps. It retains the shared diffuse sky, full-resolution star detail and
missing coverage. See [mosaic background matching](design/mosaic-backgrounds.md).

See the [CLI stacking guide](../seiza-cli/README.md#image-stacking),
[Python stacking API](../seiza-py/README.md#image-stacking),
[stacking design](design/image-stacking.md), and [GPU controls](#gpu-controls).

### Fusing masters from different telescopes

`seiza_stacking::fuse` makes masters of one target from different
telescopes and cameras, on one grid, into one image: their mean, each
weighted by its point-source signal to noise, `1 / (σ² FWHM²)`. The noise
`σ` comes from the input's noise spectrum and the `FWHM` from its stars, so
a sharp master counts for more than a plain stack gives it and a broad,
shallow one for less. `FusionInput::prepare` puts a master on the grid together with the
noise spectrum measured in its own pixels; a reprojected image's spectrum
cannot be measured directly. Each input's PSF, the shift left between the
inputs and their levels are measured from the stars and sky they share.
The inputs need not all overlap: where no stars are common to all of them,
each PSF comes from the input's own stars, and an input that shares too
little with the others' reference is registered and levelled through one
that links them. An input that nothing links is refused.
Where an input has no data, outside its footprint or in a saturated core,
the image there is the weighted mean of the inputs that do, and changes
smoothly across each edge.

A mosaic is often deeper in some panels than in others. Give
`FusionPrepareOptions::depth` a map of how many frames reached each part of
the master, and its weight follows the depth from place to place. Without a
map, the master's noise is taken to be the same everywhere, as low as in its
quietest sky, and its shallow panels count for too much.

The image is not deconvolved, so it never rings, and it is no sharper than
its inputs' weighted mean. It was tried on narrowband masters of one field
from several instruments: its stars were narrower than a plain stack's and,
blurred to the stack's sharpness, it was less noisy. Only one field was
tried, so undersampled inputs, PSFs that vary across the field and colour
data are untested. The [Python guide](../seiza-py/README.md#fusing-masters-from-different-telescopes)
has an example.

## Light deconvolution (experimental)

Apply deconvolution to a calibrated linear stack after background correction
and before display stretching. Supply a stellar FWHM in pixels for the circular
Gaussian PSF. The defaults use four damped Richardson–Lucy iterations and blend
35% of the estimate into the input while preserving flux in each channel.
Missing pixels at registration borders remain masked.

```text
seiza deconvolve stack-bg.fits --output stack-light-dc.fits \
  --psf-fwhm 3.1 --iterations 4 --amount 0.35
```

Python provides `seiza.deconvolve(image, psf_fwhm=3.1)`; C hosts can call
`seiza_deconvolve_in_place`.

Debayer raw mosaics first. Inspect the result for noise amplification, rings,
and differences across the field: a spatially invariant Gaussian PSF cannot
model every star shape. See the [deconvolution API](../seiza-deconvolution/README.md),
[algorithm limits](design/deconvolution.md), and
[corpus trial with a ringing failure](benchmarks/2026-07-deconvolution-corpus.md).

## Background extraction

Correct a smooth gradient in a linear mono or RGB FITS/XISF image. Seiza fits
background samples and selects a polynomial degree using held-out validation.
Output remains linear `float32` and preserves the input WCS.

For an irregular gradient, choose a smoothed thin-plate radial-basis model
manually or allow automatic selection with `--auto-rbf`. Inspect the model
before applying it: a flexible surface can fit real extended emission.

A library caller can correct one rectangle of the image at a time with
`BackgroundFit::correct_region_in_place_with_strength`. Each sample gets the
value it gets when the whole image is corrected, so a tiled viewer or a
mosaic too large for memory can apply one fit tile by tile. The C ABI offers it as
`seiza_background_model_correct_region_in_place_with_strength` and Python as
`BackgroundModel.correct_region`.

```text
seiza background stack.fits --output corrected.fits \
  --model-output background.fits --diagnostics background.json

# Force a conservative plane for a simple additive gradient
seiza background stack.fits --output corrected.fits --model polynomial --degree 1

# Tune an irregular model and apply only 70% of its correction
seiza background stack.fits --output corrected.fits --model radial-basis \
  --rbf-smoothing 0.03 --strength 0.7

# Let held-out selection consider RBF after inspecting or masking the field
seiza background stack.fits --output corrected.fits --auto-rbf

# Multiplicative illumination correction
seiza background stack.fits --output corrected.fits --mode divide
```

For a mono Hα stack, `seiza background stack.fits --survey mdw -o corrected.fits`
retrieves the matching calibrated panels, aligns them and fits a wavelet
gradient. See [survey selection and offline caching](design/reference-gradients.md#local-field-selection-and-cache)
for SHASSA fields, NSNS cutouts, batch downloads, attribution and limits.

For a custom image of extended emission use a linear, gradient-free reference of
the same sky through a similar filter. A single image already on the stack's
grid needs only `--reference`. Repeat the option for overlapping survey
panels in the same units and at the same gain. Use `--reproject-reference`
to register by TAN or TAN-SIP headers. Add `--solve-with CATALOG` to solve
any missing WCS with a local star catalog.

```sh
seiza background stack.fits --model wavelet --reference west.fits \
  --reference east.fits --reproject-reference --reference-output aligned.fits \
  --model-output gradient.fits --diagnostics fit.json --output corrected.fits
```

Inspect the aligned reference and gradient before stretching. The
wavelet fit estimates the brightness scale from shared structure and
refuses an unreliable match. A known `--reference-scale` (one multiplier
per channel, comma-separated) bypasses that check. For residual vignetting
after flat calibration, use `--model illumination` first, inspect the
response and run the wavelet fit on its output. See
[choosing and combining sky references](design/reference-gradients.md)
for survey links, diagnostics and limits.

In automatic mode the JSON diagnostics show each candidate's validation error
and the selected model. Use `--mask mask.fits` to exclude nonzero pixels of a
mono mask during estimation. For a solved field, add
`--protect-catalog data --protect-object "IC 5070"` to exclude a
catalogued source. Omit the name to pick extended objects automatically.
Use `--mask-output excluded.fits` to review the combined exclusions.
See [protecting catalog objects](design/reference-gradients.md#protecting-catalog-objects)
for size limits and padding. Rust, Python and the C ABI also accept
normalized ellipse or polygon regions.

Rust, Python, and C APIs separate fitting from correction. Fitting stores compact
samples and coefficients; correction can run in place. A full-resolution model
image is allocated only when requested. See the
[background design](design/background-extraction.md) for sampling, correction
math, memory use, and limits.

## Color from mono stacks

Mono stacks can be turned into RGB/LRGB or narrowband quick looks
without changing the linear stack accumulator:

```text
seiza color lrgb --luminance l.fits --red r.fits --green g.fits --blue b.fits \
  --output lrgb.fits --preview lrgb.png

seiza color lrgb --luminance l.fits --red r.fits --green g.fits --blue b.fits \
  --luminance-mode super --output super-lrgb.fits --preview super-lrgb.png

seiza color narrowband --ha ha.fits --oiii oiii.fits --sii sii.fits \
  --palette sho --output sho.fits --preview sho.png

seiza color narrowband --ha ha.fits --oiii oiii.fits --sii sii.fits \
  --palette foraxx-sho --preview foraxx.png

seiza color rgb --red r.fits --green g.fits --blue b.fits \
  --crop inscribed --output rgb.fits
```

RGB, LRGB, additive super-LRGB (`L + R + G + B`), synthetic super-RGB
(`R + G + B`), SHO/HOO, direct three-filter permutations, and custom mixing
matrices produce linear samples. Foraxx-SHO and Foraxx-HOO use internally
stretched channels and mark the output as display-referred in FITS metadata.
See the [color-composition design](design/color-composition.md) for the equations.

The CLI registers filter stacks onto L, R, or H-alpha before composition.
Use `--no-register` when the masters already share a grid. To remove blank edges,
use `--crop bounds` for the bounding box of shared coverage or `--crop inscribed`
for the largest rectangle fully covered by every channel. Seiza updates `CRPIX`
for the crop, calculates channel scaling from the kept pixels, and reports any
channel whose coverage suggests a pointing error.

| Direct linear SHO | Foraxx-SHO quick look |
| --- | --- |
| ![Sh2-132 rendered with the direct SHO palette](images/color/sh2-132-sho.jpg) | ![Sh2-132 rendered with the Foraxx-SHO palette](images/color/sh2-132-foraxx-sho.jpg) |

*Sh2-132 from twelve 300-second Askar107PHQ frames per H-alpha, OIII, and SII
channel. Seiza calibrated and stacked all 36 frames, handled the meridian-flip
orientation automatically, registered the three filter masters, and rendered
both previews from the same data. These images are cropped, downscaled
quick-look JPEGs; the composition outputs remain full-resolution `f32` FITS.*

## GPU controls

Stacking includes GPU acceleration by default through wgpu:
Metal on macOS, Vulkan on Linux, and Direct3D 12 or Vulkan on Windows. Supported
passes are defect screening, VNG debayering, detection preprocessing,
resampling, normalization application, live accumulation, and reintegration.

Small frames, unavailable adapters, buffer limits, or GPU errors use the CPU.
GPU single-precision rounding can differ from CPU output; see the
[GPU design and equivalence measurements](design/gpu-stacking.md). Decoding,
calibration, matching/transform fitting, normalization fitting, other demosaic
methods, and drizzle remain on the CPU.

```sh
seiza stack lights/*.fits --output stack.fits --no-gpu
seiza stack lights/*.fits --output stack.fits --cpu-pass debayer,detection
```

`--cpu-pass` accepts `defects`, `debayer`, `detection`, `resampling`,
`accumulator`, and `integration`. `seiza color` accepts the same GPU flags for
the star detection and resampling that align its channels; `--no-gpu` keeps
both on the CPU and never opens the GPU. `--gpu-concurrency` bounds concurrent
frame calls (default 3). `--gpu-memory-mib` caps the device memory budget used for GPU planning (by
default, the device's available memory). The live accumulator stays on the CPU
when it and the frames queued on the GPU would exceed three-quarters of that
budget. `--gpu-trace` prints per-call timings and allocated device memory. Python uses `GpuOptions` through `StackOptions`; the C ABI uses the
`gpu` options object; Rust uses `GpuOptions`. CPU-only builds can disable
`seiza-stacking`'s default features. Saved contexts retain their GPU options.

See [whole-stack performance](performance.md#stacking) and the
[Windows/NVIDIA measurements](benchmarks/2026-10-windows-nvidia-stacking.md).

## Display stretching

Stretching is explicit and separate from linear calibration/stacking output.
`seiza-stretch` separates image analysis, transfer-plan resolution, and
application, allowing previews and full-resolution processing to reuse a plan.
An ordered `StretchStack` stores float intermediates and each resolved plan.
Models include MTF/Auto-MTF, PixInsight's HT, GHS, asinh, percentile-asinh,
median-anchor, masked, and layered stretching.

See the [stretch API](../seiza-stretch/README.md),
[CLI JSON examples](../seiza-cli/README.md#parameterized-display-stretching), and
[display performance](performance.md#image-io-and-display).

## Photometric color calibration

Calibrate a solved linear RGB stack against Gaia DR3 stellar colors:

```sh
seiza color-calibrate stack-bg.fits --output stack-cc.fits --report color.json \
  --display stack-cc.png
```

The command measures isolated unsaturated stars, fits instrumental color
against Gaia BP−RP, applies gains for the white reference (solar by default),
and neutralizes the background. Input needs FITS WCS or XISF astrometric
metadata. Use the [optional offline photometry catalog](catalogs.md#install),
a supplied CSV, or a cached ESA/GAVO field query.

### Spectrophotometric calibration

With filter and sensor curves for each channel, calibration predicts each
star's colors instead of fitting a line through them. Each star's spectrum is
modeled as a black body at the temperature corresponding to its BP−RP on the
dwarf sequence (Pecaut & Mamajek 2013, Mamajek 2022), integrated through each
channel's filter transmission and the sensor's quantum efficiency. The stars
then determine only each channel's scale factor, so a field of similar stars
still calibrates and a skewed distribution of star colors does not tilt the
result.

Seiza ships these curves (`seiza_compose::spectral::CURVE_NAMES`):

| Name | Curve |
|---|---|
| `sony-imx571`, `sony-imx455` | Relative QE of Sony's back-illuminated APS-C and full-frame sensors, modeled from published values |
| `sony-imx585` | Relative response of Sony's IMX585, digitized from ToupTek's ATR585M chart |
| `chroma-27040-lum`, `chroma-27041-red`, `chroma-27042-green`, `chroma-27043-blue` | Chroma LRGB, measured transmission |
| `chroma-27001-ha-3nm`, `chroma-27006-oiii-3nm`, `chroma-27009-sii-3nm` | Chroma 3 nm narrowband, measured transmission |
| `chroma-27002-ha-5nm`, `chroma-27007-oiii-5nm`, `chroma-27010-sii-5nm` | Chroma 5 nm narrowband, measured transmission |
| `chroma-27003-ha-8nm`, `chroma-27008-oiii-8nm`, `chroma-27011-sii-8nm` | Chroma 8 nm narrowband, measured transmission |
| `chroma-27013-nii-3nm`, `chroma-27068-heii-4nm` | Chroma NII 3 nm (658.3 nm) and He II 4 nm (468.6 nm), measured transmission |
| `chroma-27055-sloan-u` to `chroma-27059-sloan-z` | Chroma Sloan u', g', r', i', z', measured transmission |
| `antlia-lrgb-v-pro-lum`, `-red`, `-green`, `-blue` | Antlia LRGB-V Pro, digitized from Antlia's chart |
| `astronomik-deep-sky-red`, `-green`, `-blue` | Astronomik Deep-Sky RGB, digitized from Astronomik's chart |
| `baader-lrgb-cmos-red`, `-green`, `-blue` | Baader LRGB CMOS-optimized, digitized from Baader's chart |
| `antlia-3nm-pro-*`, `antlia-4.5nm-edge-*`, `baader-ultra-3.5nm-*`, `baader-cmos-6.5nm-*`, `astronomik-maxfr-6nm-*`, `astronomik-maxfr-12nm-*` (`ha`, `oiii`, `sii`) | Narrowband, modeled as a flat top at the stated center and width (Baader's Ultra-Narrowband OIII is 4 nm wide; its H-alpha and SII are 3.5 nm) |

Digitized curves were checked against Siril's SPCC database: Antlia's and the
IMX585's agree within about 1% in the resulting gains. Astronomik's and
Baader's current charts differ from the older curves in Siril by 4 to 6 nm at
some edges, which shifts gains by 7 to 12%; the charts match the makers' stated
passbands.

A host can also supply custom curves as `[nanometers, value]` points.

For narrowband channels, set the white reference to equal line flux and assign
each passband its emission line wavelength (656.28 nm for H-alpha, 500.7 nm for
OIII, 671.6 nm for SII). The gains then scale lines of equal flux equally,
accounting for each filter's width and the sensor's efficiency at each line, so
line ratios remain physical. Stars are faint through 3 nm filters, so this mode
needs a field with many bright stars.

`--display` adds a stretched image; inspect diagnostics because this mode can
write uncalibrated outputs when calibration cannot run. See the
[CLI reference](../seiza-cli/README.md#photometric-color-calibration) and
[color-calibration design](design/color-calibration.md).

## Other operations

- [Calibration matching, frame grading, response fitting, and dust](../seiza-calibration/README.md)
- [Master construction](../seiza-stacking/README.md#calibration)
- [Parallax videos](../seiza-cli/README.md#parallax-fly-through-videos) and [scene API](../seiza-parallax/README.md)
- [Image-processing primitives](../seiza-imgproc/README.md)

See [benchmarks and methodology](performance.md) for recorded measurements.
