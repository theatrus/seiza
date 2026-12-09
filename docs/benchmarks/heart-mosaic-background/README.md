# Heart mosaic background after Seiza 0.67.0

The green and blue background follows the camera as it moves between panels. A detector-aligned model reduced the median difference between two measurements of the same sky by 59% in green and 60% in blue. Its illumination amplitude came from raw lights. A stronger background fit on the completed mosaic also made the field look flatter, but removed most of a deliberately planted, diffuse blue source.

The monolithic stacks use four pointings on the Heart and Soul Nebula, with 60 exposures per pointing and RGB filter. Panel 2 alone had a flat in green and blue. Red had no flat on any panel. These are the same RGB inputs and release builds used for [the seam comparison](../../design/mosaic-backgrounds.md).

## What follows the detector

| Median held-out disagreement, ADU | Green | Blue |
| --- | ---: | ---: |
| Relative panel planes | 0.234 | 0.230 |
| Planes and radial average of the flat, fitted amplitude | 0.222 | 0.208 |
| Planes and full flat rotated 180°, fitted amplitude | 0.237 | 0.233 |
| Planes and full flat in detector orientation, fitted amplitude | 0.099 | 0.101 |
| Planes and full flat in detector orientation, amplitude from raw lights | **0.096** | **0.093** |

On the **right-hand top/bottom overlap** (panels 1 and 3), the raw-light prediction took the median difference from **0.323 to 0.096 ADU in green** and **0.296 to 0.091 ADU in blue**. Across all overlaps, the 90th percentile fell from 0.572 to 0.231 ADU in green and 0.555 to 0.230 ADU in blue. These measure panel disagreement before final blending. The much narrower seam transition in the release has its own [measurement](../../design/mosaic-backgrounds.md).

![Green and blue master flats, spatially held-out errors, and blue signal recovery](detector-and-signal.png)

Each observation compares two registered panel means over the same 64 × 64 native-pixel cell. Both panels must have over 85% exposure depth in at least 48 of the 64 underlying eight-pixel bins. The comparison uses the median of the paired pixel differences, yielding 5,159 green and 5,184 blue observations. All observations in a 768 × 768 sky block stay together in one of five validation folds. We fit relative offsets and slopes on the other four folds and report errors on the held-out observations.

The detector model uses panel 2's master flat for each filter. We median-binned it over 32 × 32 detector pixels, normalized it to its central response and projected it into each unflatted panel with every exposure's registration warp, normalization gain and stack weight. The profile averaged in circular annuli is only about 2% down at 90% of the center-to-corner distance. Its radial average loses much of the measurable two-dimensional pattern.

The last row fixes the amplitude to the median detector signal above the pedestal, measured in five evenly spaced raw lights per unflatted panel. It fits the same nine relative plane coefficients as the first row. For green, the three amplitudes were 104, 134 and 118 ADU on panels 1, 3 and 4. For blue they were 90, 125 and 114 ADU. The available pedestal estimates, 300.22 and 300.30 ADU, come from panel 2's calibration. The comparison assumes these estimates transfer across these nights. The rotated control and the prediction from raw brightness both support an illumination contribution in these green and blue data. Red and OIII lack an equivalent same-filter anchor in this replay.

![Green and blue panel reconstructions with the fitted planes and with the measured detector correction](panel-reconstruction.jpg)

This preview reconstructs the eight-pixel registered panel means and anchors both fits to panel 2. Each pair uses identical weights, coverage and stretch. It illustrates a first-order additive correction for illumination of the sky background. A proper raw flat also corrects the throughput affecting sources. The preview uses averaged panels, so features normally removed by rejection, including blue satellite trails, can be visible. Broad gradients common to all pointings still require an independent sky constraint.

## What final-stack gradient removal preserves

| Spread across the 30 right-hand sky tiles, ADU | Stack | Quadratic | Multiscale | Radial basis |
| --- | ---: | ---: | ---: | ---: |
| Red | 1.47 | 0.75 | 0.76 | 0.49 |
| Green | 2.05 | 0.94 | 0.78 | 0.40 |
| Blue | 1.92 | 1.16 | 0.86 | 0.37 |

All three fits use the release defaults for that model and full-strength subtraction on the native linear FITS. In each fixed 512 × 512 tile, the original stack's 10th–20th percentile selects the same faint pixels for every model. The table measures the 90th minus 10th percentile of the tile medians. This spread includes real faint emission.

![One blue mosaic under three full-resolution background fits at a common display stretch](blue-models.jpg)

| Blue source contrast recovered across three positions | Quadratic | Multiscale | Radial basis |
| --- | ---: | ---: | ---: |
| 1,200 px FWHM | 100% | 97–100% | 80–105% |
| 3,000 px FWHM | **85–98%** | **63–71%** | **7–16%** |

For each trial we added one 3 ADU Gaussian to the native blue FITS, refit the background, and differenced the corrected result against a fresh fit to the unmodified image. The measurement compares a source-centered disk within 0.6σ with an annulus at 1.8–2.4σ, sampled at one in eight pixels on each axis. The three centers sample two panel interiors and the central overlap. A value above 100% reflects a change in the fitted background that increased the measured contrast. These trials measure sensitivity to the specified source width, position and brightness.

For this mosaic, use session-matched flat calibration first. The candidate to test for missing-flat sessions is a detector-coordinate illumination term anchored by an independently compatible flat and validated on overlapping sky. We tested this on the native Heart exposures and on calibrated M31 and Sadr mosaics, including stellar aperture photometry. [Native replay results and images](native/README.md). The quadratic model remains the best of these three for protecting the broad planted source.

## Reproduce

Use Seiza 0.67.0, NumPy, SciPy and Matplotlib. The archived replay supplies the RGB manifests, weight-normalized panel means and fractional depths at eight-pixel sampling in `mono/{R,G,B}/reference.npz`, the raw light paths recorded in the manifests, and the native release stacks under `right/results`. Point `FLATS` at the directory holding the masters named in the manifests. The multi-gigabyte observation files are external to this repository.

```sh
study=docs/benchmarks/heart-mosaic-background
models=target/heart-radial
mkdir -p "$VALIDATION/right/gradient" "$models/multiscale" "$models/radial-basis"
for band in R G B; do
    input="$VALIDATION/right/results/$band.fits"
    seiza background "$input" --model polynomial --degree 2 --output "$VALIDATION/right/gradient/$band.fits"
    for model in multiscale radial-basis; do
        seiza background "$input" --model "$model" --output "$models/$model/$band.fits"
    done
done
python "$study/overlaps.py" "$VALIDATION/mono" "$FLATS" "$study/overlaps.json"
python "$study/compare.py" "$VALIDATION" "$models" "$study"
python "$study/plot.py" "$VALIDATION" "$FLATS" "$study"
python "$study/preview.py" "$VALIDATION/mono" "$FLATS" "$study"
```

The [overlap measurements](overlaps.json) include all panel pairs, held-out median and 90th-percentile errors, training-fold amplitudes and raw brightness estimates. The [background measurements](models.json) include whole-canvas results and the injected and recovered contrast at every position.
