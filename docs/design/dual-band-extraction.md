# Channel stacks from a one-shot-color stack

A color camera's stack is three planes on one grid. A host that composes
color from channel stacks, as PSF Guard and PSF Studio do, needs that stack
as channel stacks too. `seiza-compose` makes them in two ways:

- `split_rgb` gives the red, green and blue planes as three mono images.
  This is for a camera with no filter, or with a broadband one.
- `unmix_lines` solves for the emission lines a dual-band filter passes.
  Behind such a filter the planes do not hold red, green and blue light.
  They hold two lines, each recorded by all three kinds of photosite in
  different shares.

Both run on the integrated stack, not on the frames. `seiza color bands`
runs them on files, `seiza_color_split_rgb` and
`seiza_color_unmix_lines_json` from C, and `split_rgb` and `unmix_lines`
from Python.

## Why after integration

Registration needs demosaiced frames: a star that covers a few photosites
of one color cannot be centroided on that color's lattice alone. A frame
split into its four photosite lattices before registration would be
registered four times at half the resolution, and each lattice would have
to be resampled back onto a common grid. Stacking already offers the route
that avoids interpolation: Bayer drizzle (`CfaIntegration::BayerDrizzle`)
puts each photosite into its own color on the output grid. So the frames
are calibrated on the sensor grid, demosaiced or Bayer-drizzled, registered
and integrated as before, and the split takes the integrated planes.

A split is also exact after integration. Integration is linear in the
frames' samples apart from rejection, and both splits are linear in the
three planes, so splitting the stack gives what stacking split frames would
give, without the cost.

## The model

For one line, a pixel records

```
R = r·L,  G = g·L,  B = b·L
```

where `L` is the line's flux and `(r, g, b)` is the sensor's response to
its wavelength: the product of the photosites' quantum efficiency and the
color filters' transmission there. `LineResponse` holds one such triple.
With two lines over a sky level per plane,

```
(R, G, B) = sky + A · (L₁, L₂) + noise
```

with the two responses as the columns of the 3 × 2 matrix `A`. Only the
ratios within a response matter to the separation. Its scale sets the
scale of the line's image: a response whose largest share is 1 gives the
line as the photosite that records it best would have recorded it alone.

The filter does not enter. It scales each line by its transmission, which
is a scale on that line's image, and it sets which lines there are.
Because each passband is a few nanometers wide, everything that comes
through it is recorded in that line's shares: the line, the stars'
continuum, the sky. This is what makes the responses measurable
(see [What was measured](#what-was-measured)).

## The solution

`unmix_lines` solves the lines by least squares weighted by each plane's
noise:

```
(L₁, L₂) = (AᵀWA)⁻¹ AᵀW · ((R, G, B) − sky),   W = diag(1/σ_R², 1/σ_G², 1/σ_B²)
```

This is one fixed row of three weights per line, applied to every pixel.
`LineUnmixReport::weights` holds them. Two lines from three planes leave
one degree of freedom, which the weighting spends on noise: OIII is taken
from green and blue in the proportion that gives the least noise, and the
H-alpha that leaks into them is taken off through red.

- **Noise.** `LineUnmixOptions::noise` gives σ for the three planes. When
  it is `None`, each is measured: the robust spread of the difference
  between a pixel and the one two columns on, over √2, on at most a million
  pixels. A difference leaves out the sky and a nebula's slopes, and the
  median leaves out the stars. Two columns, because demosaicing shares
  noise between neighbors.
- **Sky.** `LineUnmixOptions::sky` gives the level taken off each plane.
  When it is `None`, each plane's median is taken. The level only moves
  each line's image by a constant: the result stays linear in the samples.
  Each line then gets the sky of the plane that records it best, so its
  background sits above zero as a mono stack's does.
- **Coverage.** A pixel with a non-finite sample in any plane is non-finite
  in every line.
- **Lines the sensor cannot tell apart.** Responses with nearly the same
  shares are refused: the determinant of their noise-weighted correlation
  matrix must reach 0.001. H-alpha with SII, and OIII with H-beta, are such
  pairs on a color sensor.

`LineUnmixReport::line_noise` gives the noise the weights carry into each
line from the planes' noise. It does not count noise the planes share, so
after VNG demosaicing the measured noise is higher
(see [What was measured](#what-was-measured)).

## The built-in responses

`LineResponse::IMX571_HA`, `IMX571_OIII` and `IMX571_SII` are for a Sony
IMX571 color sensor: the ASI2600MC, the QHY268C and cameras like them.

| Line | Red | Green | Blue | Where the shares come from |
|---|---|---|---|---|
| H-alpha, 656.3 nm | 1 | 0.11 | 0.07 | Green from the published relative response curves. Blue is 0.63 of green, as measured. |
| OIII, 500.7 nm | 0.045 | 1 | 0.63 | Blue as measured. Red from the published curves. |
| SII, 671.6 nm | 1 | 0.09 | 0.055 | The published curves. |

A host passes its own `LineResponse` values for another sensor.
`seiza color bands --response` takes them as `red,green,blue`, once per
line.

What the defaults assume:

- The sensor's color filters are those of an IMX571. Sony's other recent
  color sensors are close, and older or other makers' sensors may not be.
- H-beta, which some dual-band filters pass with OIII, is counted as OIII.
  Its shares differ a little from OIII's, and it cannot be separated.
- SII and NII inside an H-alpha passband are counted as H-alpha.
- H-alpha's green share, 0.11, is read from a curve and was not measured.
  It sets how much of H-alpha stays in OIII: an error of 0.03 in the share
  leaves about 3% of H-alpha's structure in the OIII image, or takes that
  much out.

## What this does not do

- It does not remove the continuum. A star is in each line it shines in.
  Continuum subtraction (`fit_continuum`, `subtract_continuum`) needs a
  broadband reference.
- It does not handle three-band filters as three lines in general. A
  filter that passes H-alpha, OIII and H-beta is two lines to the sensor.
  `unmix_lines` takes three responses when they do differ.
- It does not correct the planes for the demosaic. The split is of the
  integrated planes as they are.

## What was measured

All on an ASI2600MC (IMX571, RGGB) with no calibration frames, with the
build at this change.

**The plane.** Through a dual-band filter every sample is a sum of the two
responses, so the red, green and blue of everything in the frame lie in
one plane through the sky level. Two data sets taken through an Optolong
L-eXtreme were measured two ways each: the aperture fluxes of the stars,
whose colors spread them across the plane, and the differences of 16 and
32 pixel block medians two blocks apart, which follow the nebula's
structure and cancel sky and vignetting.

| Data | Method | Plane normal (R, G, B) | Blue over green |
|---|---|---|---|
| NGC 2238, two 300 s frames stacked | 1476 stars | 0.000, −0.528, 0.850 | 0.621 |
| NGC 2238, the same stack | 374 block differences, 16 px | 0.040, −0.524, 0.851 | 0.615 |
| NGC 2238, the same stack | 223 block differences, 32 px | 0.021, −0.535, 0.845 | 0.633 |
| M 101, an integrated master | 1037 stars | 0.000, −0.541, 0.841 | 0.643 |
| M 101, the same master | 557 block differences, 16 px | 0.047, −0.549, 0.835 | 0.657 |

The normal has next to no red component, so the plane is
`blue = 0.63 · green` whatever red is. Both responses must lie in it,
which gives OIII's blue share, 0.63, and ties H-alpha's blue share to its
green share. The plane does not give H-alpha's green share or OIII's red
share: those stay as read from the published curves. A broadband stack
(M45, 12,887 stars) shows no such plane, as expected.

**The separation, on the NGC 2238 stack.** Two frames is thin: these
figures show the direction, not a precision.

- Where the nebula's structure is nearest to H-alpha alone (the tenth of
  the strong red block differences with the least green, 20 pairs at
  32 px), the unmixed OIII image changes by 0.03 per unit of H-alpha. The
  plain split, the mean of green and blue, changes by 0.14 in the same
  units. Over all 209 strong pairs the two are 0.49 and 0.60: the nebula
  has OIII where it has H-alpha, and the plain split adds H-alpha's leak
  of 0.11 to it.
- Noise, as the spread of pixel differences two columns apart, in OIII's
  units: unmixed 24.4, mean of green and blue 26.0, green alone 24.5. The
  report predicts 19.4 for unmixed. The planes share noise after VNG
  demosaicing, which the prediction does not count, so combining green and
  blue gains 6% over their plain mean here and nothing over green alone.
- H-alpha: unmixed 18.0, red alone 18.9.
- Stars: the median OIII over H-alpha flux of 1478 stars is 1.43 unmixed
  and 1.18 for mean(G, B) over R. Neither makes stars neutral in a
  two-band palette: a star's continuum is in both lines.

Not measured: H-alpha's green share; any sensor but the IMX571; a filter
that passes SII and OIII; calibrated frames; Bayer-drizzled stacks.
