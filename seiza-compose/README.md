# seiza-compose

Color composition for astrophotography: registered mono stacks combined into
a color picture, Gaia color calibration, narrowband balance, and star layers.
The channels are `seiza_stacking::LinearImage`s, as stacking makes them.

These routines lived in `seiza-stacking` up to its 0.65 release; their behavior
did not change when they moved. `OUTPUT_VERSION` identifies the release of this
crate whose output a build reproduces, so a host caching compositions can key
them on it.

## The compositor

`picture::Picture` describes a color picture as layers, bottom first: an
input through its `Transfer` (Seiza stretch curves, a sample domain,
normalization) in a color, solid colors, groups, adjustments, and LRGB's
luminance layers, limited by painted and computed masks, with heals and
finishing steps (Seiza stretch plans, Tone and color, curves, saturation, a
tone curve, a color mixer, a color grading, Multiscale HDR, HDR to SDR, a
white balance, an unsharp mask, a glow, color noise reduction, local
histogram equalization, a roll-off).
Tone and color is Camera Raw's Basic panel: Highlights, Shadows, Texture,
Clarity and Dehaze read each pixel's neighborhood, through an
edge-preserving base, so stars get no halos. Texture scale and Clarity
scale set how large the detail is that the two change.
`grade::ColorMixer` changes the hue, saturation and luminance of each of
eight ranges of hue, and `grade::ColorGrading` tints the shadows, midtones
and highlights, as Lightroom's color panels do. Both work in OKLCh, so a
hue shift keeps a color's brightness, and neither clips what is above SDR
white.
`curve::ToneCurve` is Lightroom's Tone Curve: four regions with movable
splits and a monotone curve through up to 16 points, of the luminance or of
red, green and blue. Above SDR white it continues along a line, so an HDR
picture keeps its highlights.
`multiscale::Multiscale` maps a picture's large-scale brightness and keeps
the detail over it: Multiscale HDR compresses a bright core beneath white,
as HDRMultiscaleTransform does, or lifts it into the HDR headroom, and HDR
to SDR brings an HDR picture under SDR white. Its base is edge-aware over
two window sizes, so stars get no halos. On dark structure, Multiscale HDR
darkens what is darker than its surroundings.
`render::render` renders one in tiles from a `Source` into a `Sink`, in
32-bit floats, in the caller's Rayon pool; `render::render_image` keeps the
result in memory. Each tile reads a margin for mask smoothing, heals and
Tone's neighborhoods, reflected at the picture's edge, so any tiling gives
the same pixels. `heal::fit_match` matches a heal's copy to the place it
heals along the whole stroke, and `heal::find_source` chooses where a heal
copies from. Every
`combine_*` call below builds a picture and renders it here.

A sample that is not a number is a place its input has no sample.
`picture::Cover` chooses what a picture draws there. `EveryInput`, the
default, draws a pixel only where every input the picture reads has a
sample. `EachLayer` draws each layer where its own input has one, so light
added from a smaller frame leaves the rest of the picture whole. Its
`together` lists hold the inputs that make one color: none of them is drawn
where any of them has no sample, so a color is never drawn from only some of
its channels. Such a picture has no uncovered pixels: where no layer is
drawn it is black.

With the default `gpu` feature, `gpu::GpuCompositor` draws the same picture
with wgpu for a canvas, and `gpu::render_gpu` renders one on the GPU from a
`Source` into a `Sink`. The CPU render is the reference; `tests/gpu.rs`
holds the GPU's half-float approximation to it. See the [compositor
design](../docs/design/compositor.md).

## Composition

After integration, `combine_rgb`, `combine_lrgb`, `combine_super_lrgb`,
`combine_super_rgb`, and `combine_narrowband` compose aligned mono stacks
without coupling color into the live accumulator. The direct SHO permutations
and HOO remain linear-light; LRGB replaces or blends CIE luminance while
preserving RGB chromaticity, super-LRGB uses the additive `L + R + G + B`
target, and super-RGB synthesizes the same target as `R + G + B` with no
luminance stack. `NarrowbandMatrix`
supports arbitrary static SII/H-alpha/OIII mixes. Foraxx-SHO and Foraxx-HOO
are intentionally marked display-referred because their published dynamic
factors operate on stretched channels. That preparation resolves the shared
parameterized Auto-MTF model from `seiza-stretch`. `write_color_fits_f32`
records the palette and transfer semantics alongside preserved reference WCS
cards. See the [color-composition design](../docs/design/color-composition.md).

`calibrate_color` sets the gains of a linear RGB image from Gaia DR3 star
colors. `calibrate_color_image` places the Gaia stars itself, from the
offline photometry catalog or caller-supplied sources, and applies the gains;
`calibrate_and_stretch` then display-stretches the result. Neither fails when
calibration cannot run: the outcome returns a typed reason and the image stays
uncalibrated. `transform_wcs` carries a reference frame's solution through
registration, rotation, and crop to a composed image. See the [color
calibration design](../docs/design/color-calibration.md).
The composition functions themselves require aligned inputs. File-oriented
callers can use `seiza-stacking`'s `Registrar` and `resample_to_reference`; the CLI does this
automatically for every non-reference filter stack. `ColorOptions` controls
normalization and declares whether inputs are linear or already display-
referred. This lets an embedding application independently stretch each mono
input before composition; Foraxx then skips its shared preparation pass rather
than stretching those inputs twice. The separate `ForaxxOptions` controls the
default display preparation used only when dynamic Foraxx palettes receive
linear inputs. Its `mask_smoothing` field applies to linear and
display-referred inputs alike: it is the standard deviation, in pixels, of a
Gaussian blur applied to the Foraxx blend factors before they mix the
channels, which removes the speckle that OIII noise gives factors computed
from single pixels. The default, `0.0`, applies no blur.

`ColorOptions::crop` trims a composition to the area every channel covers,
which registration otherwise leaves ringed with `NaN`. `ColorCrop::Bounds`
keeps the bounding box of the covered pixels; `ColorCrop::Inscribed` keeps the
largest rectangle every channel covers in full, removing the corners a rotated
or meridian-flipped channel leaves behind. Percentile levels are then estimated
from the kept region alone, and composition indexes back into the caller's
full-size planes rather than copying cropped channels. The result carries its
`ReferenceRegion` on the input grid, and `write_color_fits_f32` moves `CRPIX`
onto that grid. `ColorComposition::crop` reports each channel's own coverage
and flags one that sits far from where the others agree — the channel that
pulled the crop in. `crop_report` and `covered_region` expose the same search
for callers cropping something other than a composition; `crop_report` takes
borrowed `ChannelSamples`, so a host measuring its own buffers copies nothing.

## Channel stacks from a one-shot-color stack

`split_rgb(&stack)` gives the red, green and blue planes of a color camera's
stack as three mono images. `unmix_lines(&stack, &responses, &options)`
separates the emission lines a dual-band filter passes: each
`LineResponse` holds the sensor's red, green and blue shares of one line,
and `LineResponse::IMX571_HA`, `IMX571_OIII` and `IMX571_SII` are those of a
Sony IMX571. The lines are solved by least squares weighted by each plane's
noise, measured from the stack unless `LineUnmixOptions` gives it. The result
is linear and signed: one channel stack per line, for `combine_narrowband` and
the other composition functions. The report gives the weights and the noise
and sky levels used. See the
[design](../docs/design/dual-band-extraction.md) for the model, what the
built-in responses assume, and what was measured.

## Display narrowband balance and RGB stars

`balance_narrowband(&mut image, &options)` takes three aligned interleaved
physical planes in H-alpha/OIII/SII order, already stretched into [0, 1]. For
HOO, duplicate OIII into plane three and set `has_sii=false`. The returned
report lists each measured channel's background, positive deviation, midpoint,
and application or skip reason. H-alpha and protected shadows keep their
samples; flat or noise-dominated channels remain unchanged.

`screen_rgb_stars(&mut nebula, &original_rgb, &starless_rgb)` derives a
screen-compatible stars layer and screens it onto a starless display nebula.
All images must share one RGB grid and [0, 1] display scaling. Apply the same
linked display transfer to original and starless RGB before calling it. Missing
coverage masks complete pixels. Neither function aligns images or runs external
tools. Both produce display-referred data, unsuitable for photometry or linear
continuum subtraction. C ABI, Python and CLI counterparts provide the same
operations; see the [color composition design](../docs/design/color-composition.md).

### Reduce restored RGB stars

`screen_rgb_stars_reduced(nebula, original, starless, reduction)` performs the
same display screen recombination with optional star minimization. An amount
in [0,1] blends the isolated star layer's maximum-channel intensity toward a
one-pixel cross erosion. A shared per-pixel RGB gain preserves layer color
ratios. The starless nebula is untouched. Invalid neighbors and outer edges retain
the unreduced layer; central coverage is unchanged. High values also remove
faint stars. Zero uses the original screen arithmetic bit for bit.

The operation is display-only; it does not sharpen a PSF or alter scientific
linear artifacts. C exports `seiza_color_screen_rgb_stars_reduced`; Python
returns a copy with the same name; CLI `seiza color screen-stars --reduction
0.4` applies it after a consistently stretched original/starless RGB pair.

<a id="catalogue-colours-for-a-monochrome-star-layer"></a>
### Catalog colors for a monochrome star layer

A star layer from one channel, such as stars extracted from an H-alpha
stack, has no color. `StarTints` assigns each star the color Gaia measured:

```rust
let patches = StarPatches::find_linear(&stars, width, height);
let gaia = GaiaColors::Catalog(&catalog).stars_on(&wcs, width, height, GaiaColorUse::Show)?;
let model = SpectralModel::chroma_rgb_imx571();
let tints = StarTints::from_catalog(&patches, &gaia, &model, SOLAR_BP_RP.into())?
    .color_unlisted();
let rgb = tints.color(&patches, &stars, 1.0, TintChange::Hue(WorkingSpace::Rec2020))?;
```

`StarPatches::find_linear` finds the stars of a linear plane in any unit.
Each Gaia star within 2 pixels of a patch assigns the color a calibrated
camera records for a star of that BP − RP (`SpectralModel::star_rgb`), relative
to the white reference. Where one patch contains several Gaia stars, each sample
takes the color of the star whose light most likely reaches it (combining G
flux and distance), so a faint star inside a bright star's halo leaves the halo
the bright star's color. `TintChange::Hue` scales each tint so its luma in the
layer's working space is 1: a star changes hue while keeping its brightness,
and its brightest channel rises above its input value.
`TintChange::HueAndBrightness` caps each tint's brightest channel at 1, so a
red or blue star loses some light and appears darker than a white star. A star
missing from the catalog stays unchanged, or with `color_unlisted` takes the
typical color of the listed stars. `StarTints::planes` returns the tints as
three planes to multiply a layer by, for a host that composites the layer
itself; the amount (0 to 4, 1 as measured) is the power each tint is raised to.
Both `planes` and `color` return an error for patches other than the ones the
tints were made from.

### A comet over its star field

`compose_comet(&comet, &comet_starless, &star_layer, &layers)` combines a stack
aligned on a comet with the stars from a stack aligned on the stars: linear
images, mono or RGB, on one grid. The result is the starless comet plus the
star layer, still linear. `star_layer` is the star stack minus its starless
image, which StarXTerminator writes as its stars image for a linear input.
`CometLayers` specifies the comet's position. Within `head_radius` of
`nucleus`, the comet stack's original pixels are kept because star removal can
mistake parts of a coma for stars. Within `path_radius` of `path` (the line the
nucleus traced across the star stack), the star layer is omitted because it
contains pieces of the smeared comet there. `CometLayers::new` sets the radii
to 4% and 3% of the picture's longer side.

### Stretch linear RGB stars independently

Run star separation on linear RGB after any linear sharpening and color
calibration. Pass that original/starless pair to `stretch_rgb_stars(original,
starless, amount)` to extract the linear residual and apply the SetiAstro-style
rational tone `3^amount*x / (1+(3^amount-1)*x)`. Amount is 0–8; 5 is the script's
starting tone, lower values make stars fainter, and 0 leaves the normalized
linear residual without nonlinear lift. One shared source range normalizes
physical units; do not normalize each channel or the stars-only layer to its
own peak. The background offset cancels in the residual.

Use `screen_rgb_star_layer(&mut nebula, &stars, reduction)` on the resulting
display stars and display nebula. Reduction is 0–1 and applies the existing
linked cross erosion only to the stars. Negative extraction noise is clipped
only in the display layer; missing coverage masks whole RGB pixels. Linear
inputs stay unchanged. This independently implements the published
[SetiAstro tone](https://www.setiastro.com/pjsr-scripts), without replicating
PixInsight's optional ColorSaturation or SCNR processes.

## License

Apache-2.0, apart from the `GAIA_BLACK_BODY` table in
`src/spectral/data.rs`. That table is derived from the Gaia EDR3 passbands
(Riello et al. 2021, A&A 649, A3; ESA/Gaia/DPAC) and is under CC BY-SA 3.0
IGO.
