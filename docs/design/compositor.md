# One compositor for every color picture

> Status: built. `seiza_compose::picture` and `seiza_compose::render` are the
> compositor and its CPU render, `combine_*` render through them, and
> `seiza_compose::gpu` renders the same pictures with wgpu.

## Why

A color picture is made in two places today. PSF Guard's color previews call
`combine_rgb`, `combine_lrgb` and `combine_narrowband`, which are fixed
recipes over whole channels. PSF Studio, its color editor, blends stretched
inputs as layers, with masks, groups, heals and finishing steps, on the GPU,
and has its own CPU copy of those passes for exports. With two renderers,
the same setup gives two different pictures, and every fix is made twice.

So Seiza gets one authoritative renderer: a compositor that takes a
description of a picture and renders it on the CPU, in 32-bit floats, in
tiles. The `combine_*` functions become builders of that description, so
their callers keep their calls and their output. PSF Studio's GPU canvas
draws the same description as a fast approximation, and a parity check holds
it to this renderer.

## The picture

A `Picture` lists:

- **Inputs:** the mono planes a picture reads, by name, each with its
  transfer: identity, a clamped affine map (percentile normalization), or a
  chain of `seiza_stretch` curves after a resolved sample domain. A transfer
  holds Seiza's resolved curves, never a lookup table; a GPU derives its
  tables from them.
- **Layers,** bottom first: an input in a color, with an opacity and a blend;
  a solid color; the start and end of a group; or an adjustment of what is
  beneath. Groups nest up to `MAX_GROUP_DEPTH` (4) deep; a group deeper than
  that is flattened, its members blending into the group around it. A layer
  can be limited by a painted mask, by the mask of the layer it is clipped
  to, and by a computed mask.
- **Adjustments:** exposure, a contrast curve, saturation, green
  reduction (green toward the brighter of red and blue where it is above
  both, as `seiza_stacking::reduce_green_excess`), and a raised black
  point: a value at or beneath it becomes 0 and the values up to SDR white
  spread over the whole range, so a layer with one of its own blends only
  its bright parts. A transfer can end with
  a narrowband channel's balance (`TransferStage::Balance`), the curve
  `balance_narrowband` resolves for it, so a host can draw the balance
  live from a channel's statistics.
- **Blends:** normal, screen, add, multiply, lighten, darken, luminance,
  soft light and overlay. Soft light (the W3C compositing formula) and
  overlay add contrast from the layer: a mid-gray layer changes nothing, a
  brighter one brightens and a darker one darkens. Both shape the values up
  to SDR white and keep what is above it, as both formulas keep 1. There
  are also two blends that LRGB needs: *luminance ratio*, which scales the
  colors beneath so their Rec. 709 luminance becomes the layer's (opacity
  is LRGB's weight), and *super luminance*, whose target is the layer plus
  `R + G + B`.
- **Computed masks:** the product of one or two transferred inputs, shaped
  `p^(1−p)` and raised to a reach, or a pixel math expression of up to
  eight inputs; optionally grown or shrunk by a number of pixels
  (`ComputedMask::grow`), then smoothed by Seiza's coverage-weighted
  Gaussian blur, with painted strokes added or removed. Foraxx's blend
  factors are such masks. Pixel math has functions for a mask by color:
  `hue` and `saturation` of three inputs, and `near_hue` and `within` to
  select a range of each with a soft edge.
- **Painted masks and heals:** brush strokes in document pixels, and heals
  of an input, a layer or the whole picture. A stroke's segment moves the
  mask toward its value by its coverage (`SegmentBlend::Toward`), or
  raises it to the value (`Raise`) or lowers it to the value (`Lower`).
  Raising and lowering keep the fuller or the emptier of the mask and the
  segment, so the overlapping segments of one stroke painted at part
  strength change the mask once and the stroke is that strength along its
  whole length. The GPU draws the three with one pipeline each, in runs,
  in the order painted. A heal copies the pixels
  `offset` away over its stroke and adds a `shift`, and with a
  `heal::HealMatch` an amount that varies over the stroke, so the copy
  keeps the source's grain and meets the place healed all along it.
  `heal::fit_match` fits that surface to the difference between the ring
  around the stroke and the ring around its source: two sides' values at
  64 places along the stroke's long direction, by least squares with a
  penalty on bending, leaving out pixels far from the fit, such as a star
  in either ring. `heal::find_source` chooses an offset when a person has
  not: the nearby place, clear of the stroke, whose surroundings are most
  like the stroke's and whose own area holds nothing that stands out from
  them. The GPU reads each surface from rows of the stretch table, so it
  adds what the CPU adds.
- **Finish steps** on the combined picture: output stretches (Seiza stretch
  plans), Tone and color, curves and saturation, a tone curve, a color
  mixer and a color grading, the multiscale steps (Multiscale HDR and HDR
  to SDR), a white balance, an unsharp mask, a glow, a color noise
  reduction, a local histogram equalization, a roll-off, pixel math,
  heals.
- **Steps in the stack** (`LayerKind::Step`): any Finish step as a layer,
  which changes what is beneath it: inside a group, the group's members
  beneath it; at the top, every layer beneath it. Its opacity, masks and
  clipping limit it as an adjustment's do, and a heal's stroke is its mask.
  The layers above it blend onto its result. Steps on top of the stack give
  what the same Finish steps give, sample for sample, so a host can keep
  one list of adjustments.

The CPU render blends the layers up to each step over a tile and its
margin, applies the step to that blend, and goes on from there. A step that
reads neighbors reads the blend beneath it, so a tile's margin grows by each
local Tone step's window and each multiscale step's wide window, and adds
each heal's reach.

## Tone and color

Tone and color has Camera Raw's Basic controls. Exposure, Whites and Blacks
set the luminance's range; Contrast, Vibrance and Saturation follow. The
rest read each pixel's neighborhood, so they change what is around a pixel
rather than every pixel of one brightness alike:

| Control | What it does |
|---|---|
| Highlights, Shadows | Move the tones of the local base, a pixel's surroundings, and keep the detail above it. A star in a lifted field stays as far above the field. |
| Clarity, Clarity scale | Clarity raises or lowers the detail around its own local base, most in the midtones. Clarity scale, 8 to 256 pixels, is the half-width of that base's window: how large the structure is that Clarity changes. |
| Texture, Texture scale | Texture raises or lowers the detail around the mean of a few pixels, as far as the window holds more than noise. A host measures the picture's noise with `tone::luminance_noise` and gives it to the step; unmeasured, a fixed level stands in. Texture scale, 1 to 12 pixels, is the half-width of the window. A star's light raises the mean of a wide window around it, which would draw a dark square there, so above 3 pixels the mean is drawn toward the pixel where the window holds a star. |
| Dehaze | Takes away a veil estimated from the darkest channel nearby, so a gray sky glow goes and a colored nebula stays. Negative adds a veil. |
| HDR, headroom | With HDR on, the brightest areas rise above SDR white, 1, instead of clipping at it: values pass as they are through the first 80 % of the headroom, then a shoulder that starts with slope 1 flattens toward the peak, so a core an HDR stretch already placed in the headroom keeps its contrast. Values above 1 continue on the extended sRGB curve that macOS's extended color spaces use, so the peak is the encoded value of 2 to the headroom (up to four stops) times SDR white's light: about 1.82 for two stops. Exposure and Whites push areas there; Vibrance and Saturation never push a channel past the peak. Below SDR white nothing changes. |

A neighborhood is the means of the luminance, its square, the darkest
channel and their product over a square window: 97 pixels across for the
local base, and unless their scales are changed, 97 for Clarity's base and
7 for Texture's. A base is the window's mean drawn toward
the pixel where the window's variance is large, as a guided filter does, so
an edge, such as a star's, is its own base and gets no halo. The veil is the
darkest channel's base, guided by the luminance. A pixel's neighborhood is
of the picture as the steps before Tone left it, heals left out, the
picture a heal copies from. The veil is never brighter than the window's
darkest channel on average, so a large bright area, such as a galaxy's
core, is not taken for one. Each Tone step that reads neighborhoods adds
its window to a tile's margin, since it reads around a picture an earlier
one already read around. With none of these controls set, the step is a
curve of each pixel's luminance, as before.

## Tone curve

`seiza_compose::curve::ToneCurve` is Lightroom's Tone Curve as one step,
with its regions and its point curve. Like the color steps it maps a pixel
alone and is a `FinishKind`.

- **Regions.** Shadows, Darks, Lights and Highlights, each from -1 to 1,
  bend the curve within one part of the range from black to white. Three
  splits (0.25, 0.5 and 0.75 unless a person moves them) divide the range.
  A region's bend is the bump `16 t² (1 − t)²` over its part, which is 0
  with no slope at both ends: the curve meets the diagonal with a slope of
  1 at every split, and a region changes nothing outside its part. The
  bump's height is at most 0.3 of the part's width, so the curve's slope
  stays above 0.07 at any setting.
- **Point curve.** Up to 16 control points, joined from black to white by
  a monotone cubic through them (Fritsch and Carlson's, with Butland's
  slopes), which stays between two points' values between them. A point at
  an input of 0 or 1 moves that end. `held` puts the points in order and
  keeps their values from falling.
- **Order.** `curve(x) = points(regions(x))`: the splits are places in the
  picture the step receives, where a histogram shows them. `place_of` and
  `point_at` take a control point to its place on the graph and back, for
  a host's editor.
- **Channels.** `Luminance`, the default, maps each pixel's luminance and
  multiplies its channels by one factor, so the pixel keeps its color;
  `Rgb` maps red, green and blue alike.

Above SDR white the curve continues along a line from its value at white,
with its slope there or 1 if that is less, so an HDR picture's highlights
keep their order and none is clipped.

The GPU reads the curve from a row of the stretch table, indexed by the
square root of the value as a stretch's row is. The row holds the curve's
difference from the identity: the table is half floats, whose 11 bits then
go to the change the curve makes and not to values up to 1, and a curve
that changes nothing is exact. The step's uniforms hold the value at white
and the slope above it.

## Color noise reduction

`seiza_compose::color_noise::ColorNoise` draws each pixel's color toward
the blurred color of its surroundings and keeps the pixel's luminance, so
colored speckle goes and the grain stays. **Amount** is how much of the
color changes, **Radius** is the Gaussian's standard deviation in picture
pixels, and areas brighter than **Protect above** keep their color. A pixel
far brighter or darker than its surroundings keeps its color too, so a star
keeps its color and gives the sky beside it none.

## Local histogram equalization

`seiza_compose::equalize::LocalEqualization` raises contrast in a square
window around each pixel, to at most **Contrast limit** times what it was.
The window's histogram has eight bins, counted from the luminances of its
pixels. Cut at the limit, its running sum is the curve that gives the pixel
its new luminance. The curve is then shifted to keep the window's mean, so
a dark window stays dark. A pixel's color channels scale alike, and a
luminance above SDR white does not change.

The GPU counts the bins as four channels in each of two layers of its local
textures, so this step uses two of the four windows one draw measures.

## Multiscale HDR and HDR to SDR

`seiza_compose::multiscale::Multiscale` is one operator that makes three
steps. The first two split a pixel's luminance into a large-scale base and the
detail over it, map the base with a curve, put the detail back, and scale
red, green and blue alike so the pixel keeps its color. Each is a
`FinishKind`: a step on the picture or an adjustment layer in the stack.

| Step | What it does |
|---|---|
| Multiscale HDR (`MultiscaleMode::Hdr`) | Where the base is above **Starts at**, it moves by **Amount**. **Into headroom** divides the move: at 0 the base is compressed beneath SDR white, as PixInsight's HDRMultiscaleTransform compresses a bright core (a base at white comes a quarter of the way down to the threshold at full Amount); at 1 the base rises into the picture's headroom (a base at white goes to the peak). A picture with no headroom is compressed whatever the setting. |
| HDR to SDR (`MultiscaleMode::ToSdr`) | The base's range from the knee, **Starts at**, to the picture's peak is brought onto the range from the knee to SDR white, with slope 1 at the knee and still rising at the peak. A pixel's detail rolls off toward white from its mapped base, and no channel is left above 1. |
| Multiscale HDR on dark structure (`MultiscaleMode::Dark`) | What is darker than its surroundings is made darker, so a dark nebula stands out from what it lies in front of. Nothing is made brighter. |

**Scale**, 4 to 256 picture pixels, is the half-width of the window whose
mean is the base. **Detail**, 0 to 1, adds up to twice the detail again
where the base is brightest; at 0 the detail keeps the contrast it had,
where a curve of each pixel would flatten it with the base.

The base is edge-aware over two scales, as a guided filter makes one. A
fine window, a quarter as wide, gives a fine base: its mean, drawn toward
the pixel where its variance is large. The base is the wide window's mean,
drawn toward the fine base where the wide window's variance is large. A
variance is large against a tenth of the window's mean, squared, so the
test is of contrast and holds in a bright core and in dark sky alike. In a
smooth area the base is the wide mean. Beside a star or across a core's
rim, where the wide window holds an edge, the base is the fine mean, which
the star is not in; on the star it is the star. A bloated star of 0.9 over
a sky of 0.3 moves the sky around it by under 0.01, where a plain mean
moves it by 0.037.

Two windows were chosen over a stack of wavelet layers because Tone and
color already measures two windows of means on both renders: the GPU draws
a multiscale step with the same local passes, with the step's own
half-widths in the globals, and it takes one of a draw's four layers of the
local textures. On the CPU a row's running sum is of whole numbers, each
sample in steps of 2 to the -32, so a window of any width costs the same
and a mean is the same to the bit wherever a tile starts. A tile's margin
grows by the wide window.

On dark structure the fine base is compared with the surroundings, the
wide window's mean. A pixel is multiplied by the share of the surroundings
its fine base is, to a power of two and a half at full **Amount**. The
surroundings are drawn toward the fine base only at edges far sharper than
a dark cloud's, so the sky beside a bright star is not taken for dark.
**Protect below**, 0 to 0.5, is the brightness of the surroundings beneath
which the picture stays as it is, and the darkening comes in over a tenth
above it: in the darkest sky, what is darker than its surroundings is
noise. Inverting the picture and compressing it there was tried and left
out: it lifts every dark area toward gray, the sky with it.

A picture with headroom gives the step its peak when it renders it, as it
makes a Tone step an HDR one. `Picture::peak` is 1 after an HDR to SDR
step over the whole picture of a picture with no headroom of its own.

The Layered, HDR stretch compresses a core as part of a stretch, on linear
samples, from maps at a quarter of the resolution. A multiscale step works
on the stretched picture, after any stretch, at full resolution.

## Color mixer and color grading

`seiza_compose::grade` holds two steps modeled on Lightroom's color panels.
Each maps a pixel alone, so it adds nothing to a tile's margin, and each is
a `FinishKind`: a step on the picture or, as `LayerKind::Step`, an
adjustment layer in the stack, with the opacity and masks of any step.

Both work in OKLCh, the polar form of OKLab. HSV and HSL are cheaper, but
their value and lightness are not how bright a color looks: a blue turned
to yellow in HSV is several times brighter. OKLab's lightness follows the
eye closely, so a hue turned or a chroma scaled at one lightness leaves the
picture's brightness nearly as it was. A pixel is decoded from the sRGB
curve to light, taken to OKLab through the working space's primaries,
changed, and brought back. A result outside the working space is
desaturated toward the gray of its luminance until no channel is negative.

| Step | Controls | What they do |
|---|---|---|
| `ColorMixer` | Hue, Saturation and Luminance for each of red, orange, yellow, green, aqua, blue, purple and magenta, each from -1 to 1 | A range's center is the OKLab hue of that color at full strength in sRGB. A color between two centers takes a smoothstep mix of the two ranges' settings, so the eight weights add up to 1 at every hue and have no slope at a center. Hue at 1 turns a color at the center to the next range's center, and at -1 to the one before. Saturation multiplies the chroma by 1 plus the setting. Luminance multiplies the light by 2 to the setting, in stops, fading to nothing toward gray, which has no hue. |
| `ColorGrading` | Hue (0 to 360 on the color wheel), Saturation (0 to 1) and Luminance (-1 to 1) for the shadows, the midtones, the highlights and the whole picture; Blending (0 to 1); Balance (-1 to 1) | A pixel's luminance, with the working space's weights, places it among three tonal ranges whose weights add up to 1. Blending sets the width of the ramps between them, from a fifth to four fifths of the range from black to white. Balance moves the middle, so more of the picture counts as highlights above 0 and as shadows below. Saturation adds chroma of the range's hue in proportion to the pixel's lightness, up to 0.12 of it. Luminance multiplies the light by 2 to half the setting, in stops. |

Above SDR white no control clips. A hue shift, a saturation change and a
tint keep a pixel's OKLab lightness, so the brighter of two pixels stays
the brighter. A luminance change is a multiple of the light. A color
grading reads a pixel above white as a highlight in full, so every such
pixel gets one factor. Neither step limits its result to the picture's
peak.

On the GPU each step is computed in the shader from the same resolved
numbers the CPU uses (`ResolvedMixer`, `ResolvedGrading`), with the working
space's matrices to and from OKLab's cone responses in the globals.

A pixel any layer's input does not cover is not covered in the output: it
is `NaN`, as `combine_*` return today.

### Cover layer by layer

That rule suits a recipe, whose inputs are the channels of one picture. It
does not suit a picture that adds light from a frame of another size: a
star layer, a narrowband line added to a broadband picture, a panel placed
on a mosaic. There the missing light should add nothing, and the rest of
the picture should stay.

`Picture::cover` chooses. `Cover::EveryInput` is the rule above, and the
default. With `Cover::EachLayer`:

- A layer that shows an input, and a luminance layer that reads one, is
  left out where its input has no sample.
- The inputs in one `together` list are drawn together: a layer of one of
  them is left out wherever any input in the list has no sample. A host
  lists the channels of one color, so red and green are not drawn alone
  where blue ends. An input may be in several lists. An input in a list
  counts whether or not a layer shows it, so a picture drawn in batches has
  the same cover in each batch.
- Whatever else reads an input (a computed mask, pixel math, a guide) reads
  a missing sample as 0.
- Every pixel is covered. Where no layer is drawn, the pixel is what the
  layers that need no sample leave: black with none. The CPU and the GPU
  then agree everywhere, and a host gets no `NaN` to deal with.

`Picture::layer_needs` gives the inputs a layer needs a sample of, and
`Picture::inputs` includes them.

On the GPU a host writes `NO_SAMPLE`, a texel below 0, where an input has
no sample. Every read takes a texel below 0 as 0. A layer's row holds the
bands it needs, up to `MAX_LAYER_NEEDS`, and the layer's cover is 0 where
one of them is below 0. Input tiles are read with a linear filter, so
between a texel with a sample and one without, the layer ends within the
texel that has one. A host that has no such places writes 0, as before,
and its pictures draw as before.

## Working space

A picture's `space` sets the primaries its colors are in: sRGB (the
default, so the recipes render as before), Display P3 or Rec. 2020. Every
space has D65 white and the sRGB transfer curve, extended past 1 for HDR,
as Apple's `ITUR_2020_sRGBGamma` pairs Rec. 2020 with that curve. The
space sets the luminance weights that Tone, Saturation, the Luminance
blend and LRGB use: BT.709's for sRGB, BT.2020's for Rec. 2020, and the
XYZ row for Display P3. The GPU reads them from the globals.

A host shows the picture on a display through
`WorkingSpace::map_to_display`, or its GPU twin `DISPLAY_SHADER` with a
`DisplayMapping`: decode, convert the light with a matrix, then bring a
color the display cannot show inside its gamut by desaturating it toward
the gray of its own luminance until no channel is negative. That keeps the
color's luminance and hue. Values above 1, HDR's highlights, are kept.

## HDR pictures

A picture's `headroom`, in stops, makes it HDR all the way through: the
combined picture and every Finish step may reach `Picture::peak`, the value
on the extended sRGB curve of 2 to the headroom, and every Tone step is an
HDR one with that headroom. A host shows every view of the picture, before
or after any step, up to that peak. Without it, an HDR Tone step alone
lifts the picture above SDR white from that step on.

Screen blends over the range 0 to the peak, `peak · (1 − (1 − a/peak)(1 −
b/peak))`, the usual screen when the peak is 1. Clamping both sides to 1
would flatten everything above SDR white wherever a screened layer is
drawn: stars screened over an HDR core turned its inner detail to white.

## HDR stretches

A stretch curve flattens toward 1, so the brightest part of an image, such
as a planetary nebula's core, loses its structure before Tone can lift it.
`TransferStage::TailedCurve` continues a resolved curve above a knee
(encoded 0.75 by default) into the headroom: the display light rises as a
power of the input above the curve's black, starting with the curve's own
slope and relaxing toward the power that reaches 2 to the headroom times
SDR white's light at the white. The curve and its slope match at the knee,
so the sky and faint halo are as the curve made them. `seiza_stretch::
HdrTail` resolves and maps it; a host sets the headroom to its HDR Tone
step's. On the Cat's Eye (NGC 6543) the tail alone keeps about a quarter of
the core's fine contrast at 3 stops, where the plain curve and Tone keep 1 %.

## Layered stretches

Seiza's layered stretch, plain or HDR, reads more than each pixel: the
HDR core compression blurs the log of luminance, and contrast recovery
blurs luminance into a large-scale layer. Both are smooth, so
`ResolvedLayered::measure` measures them once from the whole picture at a
quarter of its resolution (`reduce_luminance`, `MAP_REDUCTION`), along
with the HDR tail's white, the brightest large-scale luminance after the
compression. `seiza_stretch` itself stretches a whole image the same way.
`TransferStage::Layered` carries the stretch and its maps; the CPU render
reads the maps at each sample's place, and the GPU reads them from a
texture array, interpolating between map pixels as the CPU does, and works
out the curve, core gain, HDR tail and detail gain in the shader. Up to
twelve layers per draw take a layered stretch; a picture with more is
drawn in batches (see the GPU section). A layered stretch that a computed
mask or a luminance layer reads is drawn with its curve alone and named in
`left_out`. A host measures the maps again only when
a setting that moves them changes (the core compression's scale, or the
stretch's background statistics), so a slider redraws at once. Its sky
floor, a stretched level from 0 to 0.5, goes to black after the star
cores, with the range above it stretched to reach the peak again, so sky a
background model left uneven, such as narrowband blobs, can be taken to
black without clipping the bright end. Stages after a layered stage, such as a second
stretch, are drawn by the GPU from a stretch-table row of their own over 0
to the stage's peak, read at the end of the shader's layered stretch.
`TransferStage::BelowWhite` is such a stretch for an HDR picture: its curve
shapes the range up to SDR white and values above it pass as they are. The plain
layered stage can also read guide inputs at the same pixel: `luminance`, a
plane of the luminance of red, green and blue stretched together, which
the channel then follows as the whole-image stretch's color does, and
`fine`, that luminance blurred by `fine_luminance`, for the plain layered
stretch's star-core compression. A host computes such planes once from
the whole image, at full resolution. A channel that follows a luminance
divides its difference from it by at least one noise sigma, so the
darkest sky's noise does not become bright specks; a grey pixel keeps the
stretched luminance. One channel alone is held at the peak, where the
whole-image stretch brings a pixel back by its brightest channel. When the core compression leaves the white below
the knee, the knee comes down to 80 % of the white's curve value, so the
brightest structure still reaches the top of the headroom.

## A plain curve on color channels

Red, green and blue that are stretched together by a plain curve, one that
maps each sample by itself, come out nearer each other the brighter the
pixel is: a curve flattens toward white, so the brightest channel gains
least. A bright orange star is then drawn nearly white. `TransferStage::
LuminanceCurve` keeps the pixel's color: its `LuminanceCurveStage` holds
the curve, with an HDR tail if the picture has headroom, and the input
that holds the channels' luminance. The curve maps that luminance, and the
channel's sample is multiplied by what the luminance was multiplied by,
both measured from the curve's black (`ResolvedCurve::black`). The
pixel's luminance is then the curve's of its luminance, and the ratios
between its channels above the black are as they were.

Two limits are the layered stretch's own (`ResolvedLayered::
colour_channel`). A pixel whose luminance is within one sigma of its noise
above the black divides by that sigma, so the darkest sky does not turn to
bright specks. A channel that would pass the stage's peak is held there:
the brightest channel of a bright colored star's core can reach white
while its luminance is below it.

In the sky a channel follows the plain mean of red, green and blue instead
of their luminance when the stage has an `average` input, by the rule a
layered stretch has (`seiza_stretch::sky_guide`): the mean up to one sigma
above the stage's `median`, the luminance from four sigmas up, and a blend
between. Luminance weighs green most, so green's noise moves with it while
red's and blue's do not, and a neutral sky comes out with less green than
red and blue: by about 2% under a masked stretch. Following the mean, it
stays neutral.

The stage's `scale` brings the luminance input onto the curve's range when
the stages before bring the sample there, such as a `Scale` in front. The
GPU draws the stage past the row of the stages before it, in a place among
the layered stretches: it reads the curve from a stretch-table row over
the luminance input's range and scales the sample in the shader. Without
the luminance input, each sample is mapped by the curve itself on the CPU
and the GPU.

## The recipes as pictures

| Recipe | Picture |
|---|---|
| `combine_rgb` | R, G and B layers in red, green and blue, added. |
| Static palettes and `combine_narrowband_matrix` | One layer per matrix term, the weight in its color, added. |
| `combine_lrgb` | The RGB picture, then L in luminance ratio at opacity `luminance_weight`. |
| `combine_super_lrgb`, `combine_super_rgb` | The RGB picture, then a super luminance layer (L, or none). |
| Foraxx SHO and HOO | Each term (`f·H`, `(1−f)·O`, ...) as an added layer under a computed mask of the display-prepared inputs. |

Normalization becomes each input's transfer, measured once on the kept
region, as now. `tests/output_version.rs` holds every recipe to the output it
gave before the compositor existed.

## Tiles

The compositor never holds a whole picture. It renders the output in square
tiles. Each tile reads its inputs over the tile and a margin wide enough for
everything that reads beyond a pixel: the largest mask smoothing (its blur
reaches four standard deviations, as Foraxx's does), plus the largest heal
offsets, plus the local window of a Tone step that reads neighborhoods and
the wide window of a multiscale step. Inputs come from a `Source`, which reads a rectangle of the named
planes; outputs go to a `Sink`, which takes finished tiles in any order.

What needs the whole picture is measured before rendering, once, from
samples: percentile levels, stretch analyses, and the region every input
covers. A tile then needs nothing but its own pixels and margin, so tiles
render in parallel in the caller's Rayon pool, and peak memory follows the
tile size rather than the picture's.

`combine_*` read their `LinearImage`s through an in-memory source and write
to an in-memory sink, so they keep returning a `ColorComposition`. A host
with a picture larger than memory gives a source over its files and a sink
that writes a FITS, XISF or TIFF tile by tile.

## The GPU

Seiza owns the shaders as well. `seiza_compose::gpu` (the default `gpu`
feature) draws a `Picture` with wgpu:

- `GpuScene::new` packs a picture for the shaders: each transfer a row of a
  stretch table indexed by the square root of a sample, each finishing
  stretch its curves. Tone and color is computed in the shader.
- `GpuCompositor::draw` runs the passes (painted masks, healed layers,
  computed masks, their growing and their blur, layers, a Tone step's
  neighborhoods,
  finishing steps) into targets the
  size of the area drawn, from input tiles the host binds, and leaves the
  finished picture in the working space. A canvas applies its display
  transform after it.
- `render_gpu` renders a picture from a `Source` into a `Sink` in tiles,
  as `render` does, for a host without a canvas.

The CPU render is the reference. Where the GPU differs by design, it is
an approximation: inputs and stretch tables are half floats, a computed
mask's smoothing is a 33-tap Gaussian over three standard deviations,
clamped at the drawn area's edge, and a canvas draws an uncovered pixel
black. A Tone step's windows are cut at the edge of the picture drawn,
within the scissor, and are measured in drawn pixels: zoomed out, a window
covers the same part of the picture at the canvas's resolution; zoomed in
past about five times, a window is capped at 256 drawn pixels either side.
Up to four steps per draw read windows, Tone steps that read neighborhoods
and multiscale steps together, each measured into its own layer of the
local textures after the steps before it, with its own half-widths; a
picture with more is drawn in batches. A Tone step takes two layers when
Clarity's window is not the one its Highlights, Shadows or Dehaze read.
A step in the stack that maps each pixel alone is drawn by the layers
pass itself, from its entry after the Finish steps in their table. One
that reads neighbors, a heal, a Tone step with local controls or a
multiscale step, ends a stage, in a group or not. The layers pass draws the layers beneath it into
the combined texture; further passes of the same layers write what is
beneath each group the step is in (a layer of an array per depth) and the
step's whole cover: its opacity, masks, clip and computed mask. One pass
may write only so many bytes a pixel, so each is a pass of its own, chosen
by `outputs.x`. The step pass (`step_fragment`, with the local passes first
for a Tone step) reads the combined texture around each pixel and the
cover into the staged texture, and the next layers pass starts from the
staged texture and the pictures beneath its groups, so a step inside a
group works on the group's members alone, as on the CPU. A pass reads the
globals as they are at the next submit, so each stage's range (`stage`),
what it writes and the groups it starts in (`outputs`), and the step's
place in the Finish table (`counts.y` and `counts.w`) are written after the
passes before it are submitted. The combined and staged textures are full
floats: with half floats, a heal and two local Tone steps in the stack were
three times further from the CPU, from the extra rounding at each stage.
`tests/gpu.rs` renders the same picture both ways and bounds the gap; on
Apple silicon the mean difference is under 1e-4 and the 99th percentile
under 1e-3, smoothing and steps in the stack included. A planted shader change fails
it. Without a GPU the tests pass without checking.

One draw holds 24 layers, 8 Finish steps, 15 painted and 8 computed masks,
16 heals of 4 layers, 12 layered stretches and the stretch-table rows they
read. `GpuScene::new` draws a picture with more in batches: it splits the
layers into the longest runs that each pack, found by halving, and each
batch starts from what the one before it drew. A batch before the last
copies its combined picture and what lies beneath each open group into the
staged textures, and the next batch starts from them with the groups still
open, so a group may span batches. A layer and the adjustment of it alone
(`own`) are never split, because the shader applies that adjustment before
it blends the layer. The Finish steps stay Finish steps in the last batch,
or in a batch of their own after it, when one draw holds them. Past that
they become steps on top of the stack, where a heal copies from the
picture the steps before it healed and a local Tone step measures it, so
`left_out` says so when the picture has either; the headless render then
gives each tile the margin of the steps in the stack. A single layer that
still does not fit, such as one with more heals than a draw holds, is
drawn without what does not fit, named in `left_out` by its place in the
whole picture. A batched scene uploads each batch's tables, masks and maps
on every draw, so a canvas pays for that on each frame; packing a picture
of 300 layers takes about 80 ms.

PSF Studio keeps only what belongs to an interactive canvas: streaming tiles
from its pyramid, panes and the wipe divider, the brush overlay's strokes,
the transform to the display, and turning its document into a `Picture`.
PSF Guard's color previews render through the same crate.

## As built

- An added input layer is one fused multiply-add per channel
  (`tint·value + below`, or `(tint·value)·cover + below` under a mask), in
  the order each recipe always summed its terms, so `combine_rgb`, the
  matrix palettes, LRGB and unsmoothed Foraxx give the same bits as before.
- A smoothed computed mask is the coverage-weighted mean of its
  neighbours everywhere. Before, Foraxx divided by the blurred coverage only
  when some pixel of the region was uncovered; a tile cannot know that, and
  where every pixel is covered the blurred coverage is 1 within a few float
  steps. The recorded cases pass unchanged.
- A pixel any input of the picture does not cover is `NaN`, and has no
  weight in a computed mask's smoothing.
- A mask grown by a radius takes, at each pixel, the greatest value within
  an octagon of that radius, and one shrunk by it the least. The octagon
  is four passes along lines (across, down and the two diagonals), which
  the CPU and the GPU make the same way (`grow.rs`, `grown` in
  `layers.wgsl`); its edges are 4% inside the circle and its corners 4%
  outside. A pass reads whole pixels and one value between two pixels at
  each end, so a mask grows smoothly with its radius. A pixel no input
  covers does not count. The most is 32 pixels either way. The GPU grows a
  mask in drawn pixels, with at most sixteen steps to a side of a pass:
  zoomed in past where the reach is sixteen drawn pixels, its steps are
  spaced further apart than a pixel.
