# Reference gradient recovery

We measured how well the estimators recover a known gradient **and**
how much of a known sky signal is left in the corrected pixels. The
synthetic scenes exercise the design and were used while developing it.
The real image experiment measures the incremental response to injections.
Neither establishes the true sky level of a real exposure.

## Reproduce the synthetic comparison

From the repository root with the local [Python binding](../../../seiza-py/README.md)
and NumPy installed, run

```sh
python docs/benchmarks/reference-gradients/compare.py > seiza-results.jsonl
```

For the optional PixInsight side, run [mgc.js](mgc.js) in a separate
PixInsight instance with one argument specifying a **new** JSON file.
The script generates the same scene in memory, measures each trial and
includes the process log. On Linux with PixInsight installed in `/opt`
we used

```sh
xvfb-run -a --server-args="-screen 0 1920x1200x24" \
  /opt/PixInsight/bin/PixInsight.sh -n --automation-mode \
  --no-focus-stealing --no-startup-scripts \
  -r="$PWD/docs/benchmarks/reference-gradients/mgc.js,$PWD/mgc-results.json" \
  --force-exit
```

The target is a 2048 × 1536 mono float image. In the first scene both images contain a
faint emission cloud and dark lane, 2,400 Gaussian stars and independent
uniform noise (σ = 0.002). Only the target includes the gradient, a plane
plus a corner glow with a combined RMS of 0.01273 and range of 0.062.
The first three cases use the same target and noise sequence.

- **Matched** uses σ = 1.4 px for both stellar PSFs.
- **Blurred** doubles the reference σ to 2.8 px at conserved stellar flux.
- **Wide** averages the blurred reference over 8 × 8 pixels. The central
  256 × 192 pixels contain the scene. Edge replication extends that
  reference to eight times the field width for reprojection. There is
  no independent simulated sky beyond the target.
- **Band** uses the same wide sampling with a new seed and 6,000 stars.
  The sky is a diffuse ring with a darker interior. An oblique Gaussian
  band (199 px vertical FWHM) on a cosine gradient adds 0.00795 RMS to
  the target. This probes a gradient close to the chosen cutoff.

The generators agree on the sums of the target (504214.694837), matched
reference (383936.884485), blurred reference (383934.011989) and central
binned patch (5998.968938). The second scene also agrees for target,
reference and binned patch (490389.673923, 383992.209096 and 5999.878268).
See [compare.py](compare.py) for the scene,
seed, noise and estimators.

PixInsight Core 1.9.6 ran MultiscaleGradientCorrection with a **custom
reference**. No MARS assets or real spectrophotometric calibration were
used. The script supplies synthetic tangent-plane astrometry (target
1.8 arcsec/px), PSF sizes, unit normalization and SPFC scale factors of 1
or 1/64 for the mean-binned reference. Binning by the mean divides an
isolated star's summed flux by 64. MGC uses a fixed relative scale of 1,
with automatic scaling disabled. The equal-sampling trials use a 512 px
reference margin with field limits disabled. The wide trial enables
field limits. MGC applies bicubic B-spline reprojection. Seiza takes the
registered samples directly or uses bilinear reprojection for the wide case.

Seiza's `multiscale` mesh uses `protection=0` with a reference. The
wavelet fit runs both with automatic gain and with the known gain of 1.
Other Seiza settings use defaults. Nominal scales are fractions of the
long side converted to pixels. The methods have different filter
responses at a given setting.

### Measurements

For each pixel define `e = target − corrected − planted_gradient`. Remove
only its spatial mean. The first number is the RMS of `e` in **millionths
of an image unit**. The second is the retained sky projection, in percent,
computed as `100 × (1 − cov(e, sky)/var(sky))` for the planted diffuse sky.
Ideal values are **0 / 100**. A number over 100 indicates residual
structure correlated with the sky. This projection can hide local errors.

| Reference | Scale (px) | MGC | MGC with edges | Seiza mesh | Wavelet auto | Wavelet known |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Matched | 512 | 1775.9 / 65.02 | 649.4 / 79.91 | 924.5 / 78.57 | 63.7 / 99.45 | 63.0 / 99.97 |
| Matched | 256 | 514.4 / 92.43 | 317.9 / 94.10 | 323.7 / 96.84 | 44.5 / 99.40 | 43.5 / 99.94 |
| Matched | 128 | 150.0 / 98.46 | 150.0 / 98.46 | 111.2 / 98.93 | 68.4 / 99.46 | 67.7 / 100.00 |
| Blurred | 512 | 1765.6 / 65.02 | 639.0 / 80.25 | 923.8 / 78.59 | 56.6 / 99.99 | 56.8 / 99.77 |
| Blurred | 256 | 506.9 / 92.79 | 308.4 / 94.56 | 321.4 / 96.67 | 55.7 / 100.16 | 55.7 / 99.92 |
| Blurred | 128 | 145.4 / 98.83 | 145.4 / 98.83 | 121.7 / 101.38 | 92.5 / 100.25 | 92.3 / 100.01 |
| Wide | 512 | 1754.0 / 67.77 | 619.9 / 82.64 | 918.2 / 79.23 | 62.6 / 100.75 | 62.0 / 99.46 |
| Wide | 256 | 492.0 / 93.76 | 297.3 / 95.55 | 316.3 / 98.52 | 89.3 / 101.01 | 87.1 / 99.69 |
| Wide | 128 | 149.1 / 99.60 | 149.1 / 99.60 | 129.3 / 104.40 | 138.5 / 101.01 | 136.3 / 99.68 |
| Band | 512 | 3982.3 / 45.10 | 3328.1 / 48.35 | 4550.6 / 35.07 | 1762.6 / 98.25 | 1763.1 / 96.89 |
| Band | 256 | 1706.9 / 103.24 | 1611.5 / 102.99 | 2771.6 / 89.67 | 538.9 / 101.78 | 536.7 / 99.80 |
| Band | 128 | 594.6 / 109.71 | 594.6 / 109.71 | 1223.9 / 109.65 | 382.9 / 101.80 | 376.1 / 99.63 |

MGC reports that no smaller edge scale is available at 128 px. On the
wide case at that scale the older mesh has the lowest gradient RMS and
the largest sky projection error. MGC has a smaller projection error
than automatic wavelet matching there. At 256 px the wavelet model
recovers the broad, smooth corner glow particularly well. In the band
test it benefits from reducing the scale to 128 px. At 512 px the mesh
found too little common structure to measure a positive gain and used
the target alone. A different gradient shape, denser field or contaminated
reference can change the ranking. Report both measures and the scale.

## What if a feature is missing from the reference?

```sh
python docs/benchmarks/reference-gradients/compare.py --missing-signal
```

Add one round Gaussian with peak 0.003 to the **target alone** in the
wide corner-glow case. Fit the automatic wavelet model at 256 px both
before and after the injection. For each protected trial use the same
mask of radius three Gaussian standard deviations in both fits.
Measure the projection of the change in the fitted model onto the
injected source. Also measure gradient RMS error against the true
corner glow over the entire image, including the masked area.

| Source FWHM | Retained, unmasked | Retained, masked | Gradient RMS, unmasked | Gradient RMS, masked |
| --- | ---: | ---: | ---: | ---: |
| 128 px | 25.75% | 98.18% | 0.000150 | 0.000090 |
| 256 px | 5.26% | 97.82% | 0.000305 | 0.000098 |
| 512 px | 1.17% | 98.13% | 0.000572 | 0.000294 |

The sky in both images still matches very well away from the source.
A high global correlation cannot catch this failure. Masking protects
contrast but leaves less sky to constrain the gradient. In the 512 px
case only 48.84% of cells remain usable. A reference with the same
spectral response and the same diffuse structures is preferable.

## Injecting a known error into IC 5070

The target is the 9576 × 6388 mono Hα exposure in
[hosted.json](../../../regression/hosted.json). Use the SHA-256 values
there for `testdata/ic5070-ha-61mp-mono.fit` and
`data/stars-lite-tycho2.bin`. This single uncalibrated exposure is a
stress test. For production, flat-field the data first.

The [reference guide](../../design/reference-gradients.md#local-field-selection-and-cache) covers local caching.
We used the [MDW DR1 calibrated Hα stacks](https://mdw.astro.columbia.edu/dr1_images.html?fields=1518,1519,1435,1436#field-downloads)
from [Aftab et al. (2026)](https://doi.org/10.3847/1538-3881/ae17b4).
See [credits and terms](../../design/reference-gradients.md#distribution-and-attribution)
for MDW and NSNS. No survey data are bundled with this benchmark.

```sh
t=testdata/ic5070-ha-61mp-mono.fit
catfile=data/stars-lite-tycho2.bin
seiza download-data survey "$t" --survey mdw --survey-cache refs --solve-with "$catfile"
seiza background "$t" --model wavelet --reproject-reference --solve-with "$catfile" \
  --reference refs/calibrated_*_1518-Mean-HAlpha_DR1-V2_img.fits \
  --reference refs/calibrated_*_1519-Mean-HAlpha_DR1-V2_img.fits \
  --reference refs/calibrated_*_1435-Mean-HAlpha_DR1-V2_img.fits \
  --reference refs/calibrated_*_1436-Mean-HAlpha_DR1-V2_img.fits \
  --reference-output aligned-mdw.fits --model-output mdw-model.fits \
  --diagnostics mdw.json -o corrected-mdw.fits
python docs/benchmarks/reference-gradients/compare.py \
  --inject "$t" aligned-mdw.fits --gain 147000
```

| Input | SHA-256 of the observed bytes |
| --- | --- |
| MDW_DR1_web_v2.1.csv | `ad7346ee5ddb0ee1d342bf633ff861551d5b34be28d5a7a5ca646c1aa73ae33c` |
| 1518 | `e5eab8c4fcbc9471703c67b2e2b94c74559bca9e8f2091d9ed116e4c42168143` |
| 1519 | `344351031a85bc89a3d1d74a3afe0a0d0b65c44112700d876bbd7a30c642c0f2` |
| 1435 | `ccef13de72c37e39bec18f23cbd4d85501bdb42682128c342b1361149b2c134c` |
| 1436 | `bc13654511cf9bb3160f790df9c97c81d13fefe01d349e57663c67e9c3738897` |

Let `B(T,R)` be the rendered model on target `T` against aligned reference
`R`. Add `G = 60u − 36v + 90 exp(−((1−u)²+v²)/0.18)` using coordinates
from 0 to 1. This injects 38.170 ADU RMS of additive light. Measure
the standard deviation of `B(T+G,R) − B(T,R) − G`. A second test adds
the cloud and lane `S` (5.835 ADU RMS) to both the brightened target and
the reference. The planted conversion of 147000 ADU per reference unit
is close to the measured gain. Use `B(T+G+S,R+S/147000) − B(T+G,R)` as
the sky error in the projection formula above.

The four fields cover all but 201 pixels (99.99967%). After the border
exclusion, 90.83% of grid cells supplied paired measurements. Automatic
matching used 8,374 diffuse contrasts with correlation 0.9968 and gain
146684.42. The seam corrections in command order were −141.89, +67.54,
+83.17 and −8.81 µJy. At scale 1/8 the wavelet fit retained 9,852 of
9,882 candidate cells.

| Scale | Model | Gradient RMS (ADU) | Peak error (ADU) | Shared sky RMS error (ADU) | Retained (%) |
| --- | --- | ---: | ---: | ---: | ---: |
| 1/8 | Mesh | 1.2806 | 11.788 | 0.27573 | 102.58 |
| 1/8 | Wavelet auto | 0.0659 | 1.742 | 0.01433 | 99.80 |
| 1/8 | Wavelet known | 0.0649 | 1.659 | <0.00001 | 100.00 |
| 1/16 | Mesh | 0.4518 | 7.751 | 0.15004 | 101.26 |
| 1/16 | Wavelet auto | 0.0813 | 1.739 | 0.01453 | 99.79 |
| 1/16 | Wavelet known | 0.0804 | 1.666 | <0.00001 | 100.00 |
| 1/32 | Mesh | 0.2047 | 2.081 | 0.25705 | 104.29 |
| 1/32 | Wavelet auto | 0.0778 | 1.776 | 0.01466 | 99.79 |
| 1/32 | Wavelet known | 0.0772 | 1.710 | <0.00001 | 100.00 |

The known-gain sky injection nearly cancels by construction. It checks
the paired subtraction path. The automatic column additionally tests
whether adding the sky changes the estimated calibration.

The separate illumination fit against this MDW mosaic refused to divide
the uncalibrated exposure. The two normalized response estimates differed
by 8.3% RMS, exceeding the 3% limit. In the [controlled Rust test](../../../seiza-background/tests/wavelet.rs)
with shared stars and known smooth vignetting, the estimated relative
response had 0.61% RMS error after removing its arbitrary normalization.

### Automatic acquisition check

```sh
seiza background "$t" --survey mdw --solve-with "$catfile" --survey-cache refs \
  --reference-output aligned-auto.fits --model-output auto-model.fits \
  --diagnostics auto.json -o corrected-auto.fits
```

We started with three original panel files and let Seiza acquire the
index and missing field 1518. The automatic selection orders panels
by nominal overlap (1518, 1436, 1519, 1435). The explicit order above
reproduces the benchmark's floating-point accumulation. The maximum
absolute difference between fitted surfaces was 0.0000611 ADU.
For NSNS, the automatic Hα request covered the target with a 1957 × 1316
cutout. Both runs repeated with `--offline` produced byte-identical
corrected, reference, model and JSON files to their respective online runs.

### Catalog protection on IC 5070

What if a diffuse source in this exposure is completely absent from MDW?
Use the aligned reference from the automatic run above and the local
[object catalog](../../design/reference-gradients.md#protecting-catalog-objects).

```sh
seiza download-data prebuilt --output data --file objects.bin
python docs/benchmarks/reference-gradients/compare.py \
  --catalog-test "$t" aligned-auto.fits data/objects.bin
```

The tested v4 `objects.bin` had SHA-256
`cf5a0f1ec6830ad2cd828d8657088df7abaf6a148e57495dbc690d1add6d09f7`.
Its IC 5070 entry has two closed OpenNGC contours. Automatic selection
used the IC 5070 and IC 5068 outlines plus 12 smaller size estimates.
It skipped 29 objects, including an NGC 7000 outline covering 66% of
the image. New catalog releases can change the selected objects.

Fit at scale 1/8 with automatic brightness matching. For each mask,
measure the residual of the same 38.170 ADU RMS gradient `G` as above.
Then add a circular Gaussian `S` with peak 24 ADU to the **target only**,
at the catalog center (312.753°, +44.4015°). Project
`B(T+G+S,R) − B(T+G,R)` onto `S` after removing constants to measure
the contrast absorbed by the model. The last two columns give the
fraction retained for each full width at half maximum. Usable cells
also reflect border and reference coverage cuts.

| Selection | Margin (px) | Pixels excluded | Usable cells | Gradient error (ADU RMS) | 512 px | 1536 px |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| None | 0 | 0.00% | 90.83% | 0.066 | 40.78% | 3.25% |
| Automatic | 0 | 21.92% | 70.02% | 0.102 | 93.10% | 16.04% |
| IC 5070 | 0 | 13.70% | 77.05% | 0.090 | 93.13% | 17.15% |
| IC 5070 | 400 | 26.03% | 64.95% | 0.431 | 100.00% | 68.93% |
| IC 5070 | 800 | 39.01% | 51.72% | 0.495 | 100.00% | 97.78% |
| IC 5070 | 1200 | 52.44% | 39.15% | 1.348 | 100.00% | 99.89% |

The wider source extends well beyond the traced edge. The 800 px margin
about this particular outline protects most of that signal. Extending
the margin to 1200 px nearly triples the gradient error. Choose a margin
from the actual mismatch and image scale, and check the fitted surface
under the mask. These injections measure the response to added signals.
The true flux of the Pelican Nebula in this exposure is unknown.

## Two surveys of the same sky

For an independent check, save this [CDS NSNS DR0.2 Hα cutout](https://alasky.cds.unistra.fr/hips-image-services/hips2fits?hips=simg.de%2FP%2FNSNS%2FDR0_2%2Fhalpha&width=1536&height=1536&fov=5&ra=313.1&dec=44.0&projection=TAN&coordsys=icrs&format=fits)
as `nsns-halpha.fits`. This fixed 5° square differs from the tighter
cutout generated by the field finder. Credit Stefan Ziegenbalg,
[NSNS](https://www.simg.de/nebulae3/dr0_2/), WHAM and CDS.
The FITS file carries CC BY-NC-SA 4.0. Our file's SHA-256 was
`f157bfbc61167b5192fa55db612b9f1f7eaf57f741f20efdb93291b1b8db86df`.
Service-generated headers may vary between requests.

```sh
seiza background "$t" --model wavelet --reproject-reference --solve-with "$catfile" \
  --reference nsns-halpha.fits --model-output nsns-model.fits \
  --diagnostics nsns.json -o corrected-nsns.fits
python docs/benchmarks/reference-gradients/compare.py --compare mdw-model.fits nsns-model.fits
```

NSNS supplied 8,197 diffuse contrasts with correlation 0.9960. The two
rendered, mean-subtracted gradients have RMS 32.09 and 29.45 ADU and
correlation 0.9795. **They still differ by 6.76 ADU RMS** and the 95th
percentile absolute difference is 12.48 ADU. That disagreement is two
orders of magnitude larger than the injected gradient recovery error.
Either survey, or both, may have systematic errors relative to this
target. Their treatment of stars, continuum and line emission differs.
Use disagreement to locate suspect regions and assess sensitivity to
reference choice. These figures cannot identify which survey is closer
to the true sky.

## Southern H-alpha and a bright core

The Orion trial uses an independent [4° NSNS DR0.2 Hα cutout](https://alasky.cds.unistra.fr/hips-image-services/hips2fits?hips=simg.de%2FP%2FNSNS%2FDR0_2%2Fhalpha&width=2048&height=1536&fov=4.0&ra=85.5&dec=-5.0&projection=TAN&coordsys=icrs&format=fits)
as the target. Save it as `orion.fits`. Credit Stefan Ziegenbalg, WHAM
and CDS. The cutout carries CC BY-NC-SA 4.0. We acknowledge the Southern
H-Alpha Sky Survey Atlas (SHASSA), supported by the National Science
Foundation, and [Gaustad et al. (2001)](https://doi.org/10.1086/323969).
Follow the [terms for both surveys](../../design/reference-gradients.md#distribution-and-attribution).

```sh
seiza background orion.fits --survey shassa --survey-cache refs \
  --reference-output aligned-shassa.fits --model-output orion-model.fits \
  --diagnostics orion.json -o corrected-orion.fits
python docs/benchmarks/reference-gradients/compare.py \
  --inject orion.fits aligned-shassa.fits --gain 0.1
```

Seiza selected [field 706](https://amundsen.swarthmore.edu/ImagePages/706.html).
The SHASSA continuum-corrected image has 47.65 arcsec pixels. Our NSNS
file's SHA-256 was `6a97df1580d2b2ceb2cb28d2be2ff200b6ee42641e8bf57604ea8e783437fc2d`.
The decompressed `706.fl.fits` gave
`0b4ce28b277dab85a4daacc99194fec5a7c40d720731b0500dc7a4438f262d83`.
Online acquisition and offline reuse gave byte-identical output files.

The surveys differ strongly in the bright core. Isolated outlier rejection
alone failed because entire groups of cells disagreed. The fitted surface
had a standard deviation of 1,280 R. Excluding connected bright regions
with high scatter in the paired differences reduced it to 14.13 R.
Neither number measures error against true sky. The trial helped design
this exclusion, so it is a development case.

We then injected a 38.19 R RMS glow and a shared 5.83 R RMS sky feature.
Here the target is in rayleighs and SHASSA in decirayleighs. A multiplier
of 0.1 describes the **injected** feature exactly. Real bandpass and
continuum differences can still change the observed ratio.
At scale 1/8, the automatic wavelet fit found a gain of 0.10842 and a
contrast correlation of 0.808 from 7,207 matches.

| Model | Injected gradient error, RMS (R) | Planted sky contrast retained |
| --- | ---: | ---: |
| Multiscale mesh, protection 0 | 1.824 | 190.8% |
| Wavelet, automatic gain | 0.441 | 108.6% |
| Wavelet, known injected gain | 0.422 | 99.9% |

A value above 100% means amplification. The automatic result still
overstates the planted feature. Inspect the difference between target
and aligned reference near bright objects, protect suspect areas with a
mask and avoid drawing photometric conclusions from a corrected image.

## Repeat exposures across a meridian flip

Test whether two exposures of the same sky agree after the detector
has rotated through approximately 180°. This needs repeat linear mono Hα
exposures with the same gain and duration. Include the `PIERSIDE` header
(`East` or `West`) and place the first exposure near the centre of the
common footprint. Use an optimized build of the Python extension for
large frames. Prefetch [MDW DR1](https://mdw.astro.columbia.edu/dr1_images.html)
once, following the [attribution notes](../../design/reference-gradients.md#distribution-and-attribution).

```sh
seiza download-data survey lights/*.fits --survey mdw --survey-cache refs \
  --solve-with data/stars-lite-tycho2.bin
python docs/benchmarks/reference-gradients/repeatability.py lights/*.fits \
  --cache refs --catalog data/stars-lite-tycho2.bin
```

The [script](repeatability.py) fits each exposure on its native grid
using the same survey selection and reprojection as the CLI. It projects
the input and both corrected images onto the first exposure's grid. In
the central 90% of each axis, take the median in nonoverlapping 64 × 64
pixel squares. For each pair of exposures, subtract the two maps and
take the standard deviation over finite squares. This removes an
arbitrary constant per pair. No gain normalization is applied to the
exposures. The two estimators each determine their own reference gain.

We used seven local Sh2 86 lights, each 6248 × 4176 pixels, 300 s, gain
100, with four exposures on one side and three on the other. We excluded
one truncated file. The inputs are private and uncalibrated. This is
a repeatability check using 5,046 squares per image and no synthetic
sky. All seven selected the same [MDW field 0860](https://mdw.astro.columbia.edu/dr1_images.html?fields=0860#field-downloads)
with SHA-256 `55c163ac67d739faa702b7859b2ef01420d5188fe8206a13ce63b22bbe359c37`.
We used scale 1/8 with automatic gain and set mesh protection to zero.

| Pairing | Pairs | Input (ADU) | Mesh (ADU) | Wavelet (ADU) |
| --- | ---: | ---: | ---: | ---: |
| Same side | 9 | 0.349 | 0.315 | 0.249 |
| Opposite sides | 12 | 0.580 | 0.373 | 0.288 |

Each entry is the median spatial RMS difference for that group. The
opposite-side median fell 50% from the raw exposures and 23% from the
mesh. Across those twelve pairs the wavelet result ranged from 0.249
to 0.426 ADU. The wavelet fit used integrated contrasts on this field,
with correlation from 0.927 to 0.944. The median within one side stayed
lower than the median across the flip, even after correction.

The pairs share exposures. A common reference defect could appear in
every result and drop out of every difference. Read this measure
alongside the independent surveys and signal injections above.
