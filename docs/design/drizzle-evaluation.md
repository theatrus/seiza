# Drizzle evaluation

Two questions come before a long drizzle: are these frames worth drizzling, and
which settings deserve a full integration? Three calls give a host the
evidence. Ranking the settings and choosing the regions stay with the host.

| Call | Reads | Gives |
|---|---|---|
| `analyze_drizzle_geometry` | Mappings only | Where the frames sample the reference grid, and the weight each setting would give each output pixel |
| `estimate_drizzle_evaluation_memory` | Mappings only | The bytes the next call would hold |
| `evaluate_drizzle_candidates` | Each registered frame and each calibrated source, once | Every setting over every region, and the plain integration beside them |

Each is in `seiza-stacking`, the [C ABI](../../seiza-cabi/README.md#comparing-drizzle-settings)
and [Python](../../seiza-py/README.md#comparing-drizzle-settings). Runnable
examples that need no files:

```sh
cargo run --release -p seiza-stacking --example drizzle_evaluation
python seiza-py/examples/drizzle_evaluation.py
```

## What a host supplies

- **A mapping per frame**, `RegisteredFrameMapping`, as an accepted frame's
  disposition gives it: source to reference, or a warp from reference to
  source, on pixels counted from 0 with centres on whole numbers.
- **Each source's size and colour filter layout.** A mapping holds neither.
- **Registered frames**, each resampled by its mapping onto the reference grid
  and carrying the mapping's normalization, with NaN where the frame has no
  data. A finite value is always data, zero included.
- **Calibrated sources**, neither debayered nor resampled, in the units the
  normalization was made for.
- Optionally each frame's weight per channel, stellar FWHM in its own pixels,
  and registration residual in reference pixels. The mapping gives none of
  them, and the analysis reports as missing what it was not given.

Refused, with an error a caller can tell apart (`DrizzleUnsupported`): any
kernel but the square drop, mappings for binned frames, and mappings whose
channels have their own sites. Nothing is replaced with a square drop quietly.

## What the figures mean

**Regions** are rectangles in reference pixels: origin at the top left, last
row and column exclusive. Their order is kept and they may overlap. A region's
output pixel `c` lies at `(c + 0.5) / scale - 0.5 + x` on the reference. Files
written from a region carry its own part of the reference's WCS.

**Phases** are the fractional positions at which frames sample the grid, in a
two-dimensional histogram weighted by frame, read at nine points across each
region. For a Bayer colour the period is two pixels. Shifts by whole pixels
all fall in one bin and add no sampling; `distinct_phases_minimum` is the
count at the worst of the nine points.

**Coverage** is the weight each output pixel would gather: the share of its
area each drop covers, times the frame's weight. A boundary hole is a pixel no
frame's sensor reaches; an interior hole is one a frame reaches and no drop
touches. They are counted apart. The median and the lower decile count interior
holes as zero and leave boundary holes out.

Coverage is a prediction from geometry. It cannot see bad pixels, clipped
samples, rejected trails or frames dropped later, all of which lower a real
drizzle's weight.

**Memory** is planned before anything is read. Each result holds 8 bytes per
output sample from the start to the end, so six settings over the whole of a
large field can be many gigabytes, while regions hold only their own pixels.
The plain integration is always made over the whole grid, and its cost is
reported apart. Loading is the host's and is not counted: `FitsFrame::open`,
which the C ABI and Python load with, takes up to about one registered frame
and one source more.

## Why the results can be trusted

A setting over the whole grid is the same, bit for bit, as
`integrate_and_drizzle_registered_frames_banded` gives for it alone, and a
region is the same, bit for bit, as that result's crop: image, weight and NaN
alike. Tests hold this over monochrome and Bayer frames, shifts, turns, warps,
odd origins, tile edges, overlapping regions, rejected trails and mosaics, and
on a real set of forty-two 61-megapixel frames. One fixture is run through
Rust, C and Python.

## Comparing a result with the integration

The examples show one way:

- Measure the **same stars** over the same sky in both, in reference pixels.
  `100 x (integration's FWHM - candidate's) / integration's`, star by star,
  is a change in measured width. It is not resolution until a close pair or
  known detail shows it.
- Compare **noise in equal patches of sky** with `noise_at_scale`: squares of
  8 pixels against squares of 16 at twice the scale, over sky both images
  have. It needs about 36 squares a side and gives nothing for less. Noise
  from pixel to pixel reads low on drizzled data, whose neighbours share it.
- **Name the interpolation of the integration.** It decides the verdict. On
  the Rust example's frames (FWHM 1.7 pixels, twelve random dithers) a 2x
  drizzle with a 0.6 drop has stars 1.9% wider than a Lanczos-3 integration's
  and 7.7% narrower than a bilinear one's.
- Expect Lanczos-3 registration to **add a little flux** to undersampled
  stars, since its clamp removes the kernel's dark rings. In the same example
  drizzled stars hold 0.9956 of the Lanczos-3 integration's flux and 1.0000 of
  the bilinear one's.

In the tests, two stars two pixels apart under a point spread of 1.6 pixels
are drawn further apart by a 2x drizzle only when the frames sample between the
reference's pixels. Frames that share one sub-pixel position narrow nothing.

## Sampled or exact coverage

`sampled_tiles` sorts the 64-pixel output tiles into three groups. Those that
no single frame holds whole are all weighed: the field's edge runs through them
alone, so it stays exact. Of those that one frame holds and another's edge
crosses, that many are weighed, and as many again of those no edge crosses.
Each sample stands for its own group. The [benchmark](../benchmarks/drizzle-evaluation/README.md#sampled-against-exact-coverage)
compares it with the exact accumulation.

- **Screen a whole field with 256 tiles.** That is exact at the field's edge,
  was within 1.5% in the median and 3.2% in the lower decile on every set of
  one field, and was about thirty times quicker on a large one. Shifted frames
  repeat one pattern over the field and need no more than 16; turned and bent
  ones need the 256.
- **Give a mosaic more.** Its coverage changes from panel to panel, which the
  weights' median and decile follow and the sample only estimates. On a real
  one of 199 turned colour frames, 8 megapixels, 256 tiles took 7.1 s against
  62 s exactly and were within 1.3% and 2.4%; 1,024 took 22 s and were within
  0.3%. A made-up one of 60 panels was 3.9% and 6.5% off at 256, and 0.8% and
  3.2% at 1,024.
- **Read a hole fraction with its error.** Every miss in the study was within
  three stated errors. A sample that finds no hole does not show there are
  none: that is why its stated error is never zero.
- **Ask for exact figures over the regions** that will be evaluated. They are
  quick there.

## On a real set

Forty-two 30-second blue frames of 9576 x 6388, dithered and turned by up to
about a degree, one 24-thread machine, files cached. Six settings: 1x and 2x,
drops of 0.6, 0.85 and 1.0.

| Work | Time | Peak memory |
|---|---|---|
| The single call, six times | 227 s | 4.06 GiB |
| One evaluation, whole field | 114 s | 9.07 GiB, of 9.08 estimated |
| One evaluation, three 512 x 512 regions | 24 to 28 s | 2.32 GiB, of 2.33 estimated |
| Exact coverage, whole field | 96 s | 3.13 GiB |
| Coverage from 256 tiles, whole field | 2.6 s | 0.47 GiB |

All results agreed by hash. The analysis predicted no holes, and none was
found. A 256-tile sample gave every median within 0.1% and the worst decile
within 0.6%.

Over 72 stars, with a Lanczos-3 integration to compare with:

| | FWHM, px | Noise per reference pixel | Noise in 8-pixel squares |
|---|---|---|---|
| Integration | 2.505 | 5.26 | 0.840 |
| 2x, drop 0.6 | 2.573 | 4.65 | 0.825 |
| 2x, drop 0.85 | 2.609 | 4.25 | 0.817 |
| 2x, drop 1.0 | 2.641 | 3.97 | 0.804 |
| 1x, drop 0.6 | 2.664 | 4.65 | 0.827 |
| 1x, drop 1.0 | 2.723 | 3.97 | 0.804 |

These stars are well enough sampled that no setting narrowed them, and the
lower noise is mostly the drizzle's smoothing: at equal patches of sky it
nearly goes. For this set the evidence says not to drizzle. The frames were not
calibrated, so the figures describe the comparison, not the camera.

With only six of the frames, 2x with a 0.6 drop was predicted to leave 0.0137%
of one edge region without weight; the drizzle left 0.0129%.

## WBPP files

One WBPP output was studied: 131 monochrome frames in three filters, WBPP 2.9.1
on PixInsight 1.9.3, without calibration, distortion correction or a
DrizzleIntegration step. **What follows was measured on that sample alone.
PixInsight was not run, the sample holds no drizzle to compare with, and no
equivalence with PixInsight's drizzle is claimed.** Seiza reads none of these
files; a host converts them.

| Needed | Where WBPP has it | Conversion |
|---|---|---|
| Sources | The path in each `.xdrz`'s `SourceImage` | Put them on one scale with the registered images: FITS held 0 to 65535, registered XISF 0 to 1 |
| Registered frames | `registered/<group>/*_r.xisf` | Pixels without data are 0: set them to NaN |
| Mapping | `.xdrz`, `AlignmentMatrix` and `AlignmentOrigin` | See below |
| Normalization | `.xnml`: `Scale * value + ZeroOffset` on a grid | Resample the grid to Seiza's tiles, or let Seiza normalize |
| Weights | `.xdrz`, `Weights` | `frame_weights` as they are |
| Rejection | `.xdrz`, `RejectionMap` | None: Seiza rejects anew |
| FWHM, residuals | The log's text only | Optional |

**The matrix maps reference to source**, the opposite of
`SimilarityTransform`. Of one frame's stars, 4,673 pair that way and 15 the
other. With `AlignmentOrigin` at (0.5, 0.5), as in all 131 files, it acts on
pixels counted from 0 with centres on whole numbers, as Seiza's do, and **no
half pixel is added**: those stars then land within 0.0062 px RMS, against
0.0137 with a half added on both sides and 0.71 on one. Resampling the source
that way reproduces the registered image to a median of 0.26 ADU under 40 ADU
of sky noise. Two more frames agree on the direction, and one of them, turned
far enough to tell, on the origin. A host should refuse another
`AlignmentOrigin` until a sample tests it.

**The matrix is projective, so a similarity alone is not enough**: it is up to
1.57 px off at the corners. A `PolynomialWarp` of order 2, fitted to the matrix
from reference to source, is within 0.0003 px, and order 3 within 0.0000001.
Registering the frames again with Seiza instead gives a mapping 0.68 px RMS
away, which would not match registered images made with the matrix.

Still unknown, and for the partner to say or supply:

- the kernels and parameters the optimizer will ask for;
- projects with distortion correction, whose `.xdrz` should hold splines;
- where the normalization grid's nodes lie and how PixInsight interpolates
  them;
- whether PixInsight's own rejection maps must be honoured;
- colour filter sources, files with another origin, frames turned by half a
  turn, and what `SourceImage` names when WBPP calibrates.

## Not done here

- A typed constructor for a mapping from a projective matrix. Today a host
  fits the warp and gives it in the mapping's serialized form.
- Gaussian, circular and variable-shape drops.
- `integrate_and_drizzle_registered_frames_banded` takes mappings for binned
  frames and for channels with their own sites without using what sets them
  apart; the evaluation refuses them.
