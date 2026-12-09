# Native mosaic flat recovery and stellar photometry

A detector-coordinate sky correction reduces broad illumination errors. The matched-flat controls show that a compatible flat also recovers the source throughput, including stellar flux and bright diffuse nebulosity. That distinction matters when choosing a treatment for a missing-flat session.

This study uses 533 distinct native lights across Heart, M31 and Sadr. All arms within a comparison have identical finite-pixel coverage. The methods and replay scripts are below. [Acquisitions, master flats and measured overlap fractions](results/datasets.json).

## Heart at full depth

All 240 accepted lights per band went through the monolithic stacker. Panel 2 supplies the only available green or blue flat. Each row applies one treatment to panels 1, 3 and 4. The table gives the spread in faint sky on the right-hand side of the final stack, the spread after a further native quadratic subtraction, and the median disagreement in held-out 64-pixel sky cells on the right-hand panel 1/3 overlap before blending. The last column compares fixed stellar apertures against the original calibration mix.

| Band | Input treatment | Right-hand sky spread (ADU) | After quadratic (ADU) | Panel 1/3 disagreement (ADU) | 90th-percentile absolute flux change |
| --- | --- | ---: | ---: | ---: | ---: |
| G | Original flat coverage | 2.88 | 1.67 | 0.305 | 0.000% |
| G | Additive sky correction | 1.27 | 1.14 | 0.099 | 0.032% |
| G | Transferred flat division | 1.24 | 1.11 | 0.095 | 1.172% |
| B | Original flat coverage | 2.66 | 1.69 | 0.291 | 0.000% |
| B | Additive sky correction | 1.26 | 1.00 | 0.090 | 0.041% |
| B | Transferred flat division | 1.22 | 1.01 | 0.089 | 1.154% |

Both detector treatments cut the same-sky disagreement at the join by about two-thirds. A quadratic fit alone left about 1.7 ADU of right-hand sky variation in either band. With a detector correction first, 1.0–1.14 ADU remained after the quadratic fit. This residual includes true diffuse emission. This table uses 256-pixel tiles and native samples. The [earlier model comparison](../README.md) used 512-pixel tiles and eight-pixel block means.

The common photometry sample contains 2,155 green and 2,151 blue stars. Heart has no independent same-session flat for these three pointings, so a flux change here has no known sign of improvement. The matched references below measure that directly. The original Heart red and OIII inputs lack a same-filter donor for this trial. [Green measurements](results/FullG.json) · [Blue measurements](results/FullB.json) · [Quadratic measurements](results/quadratic.json).

![Green and blue native mosaics under each detector treatment](results/heart-native.jpg)

![Right-hand top/bottom join after native quadratic subtraction in the same three treatments](results/heart-quadratic.jpg)

## Production stacking workflow

For a fixed-size stack we ran the first and fifth panel 2 exposures in the
green pilot (`G.json`) through the ordinary CLI with its default reference
selection and normalization, CPU reintegration and defect detection off.
We supplied the panel 2 flat and measured pedestal (300.21768 ADU) directly
with `--flat` and `--sky-flat-pedestal-adu`, then repeated with the same
recipe assigned to both lights in a manifest. Both runs accepted both lights.
All 26,091,648 output samples on the 6,248 × 4,176 grid were bit-identical.
This checks the two ways to configure calibration on a single pointing.

The monolithic CLI replay used two native exposures per pointing in each filter. All eight lights per band were admitted in both treatments. Each run selected its reference and refit registration, normalization, weights and panel backgrounds. The test donor and lights differed by up to 2.58° in recorded rotator angle. The additive sessions explicitly set a 3° rotation tolerance for this experiment. The known-flat session used the normal gate.

| Heart band | Panel 1/3 disagreement before blending (ADU) | Join-region sky spread in the mosaic (ADU) | Join-region sky spread after quadratic removal (ADU) |
| --- | ---: | ---: | ---: |
| G | 0.399 → 0.306 | 3.356 → 3.630 | 3.292 → 3.644 |
| B | 0.395 → 0.300 | 3.762 → 3.838 | 3.866 → 3.939 |

Each cell compares original → additive calibration. The first column measures held-out, same-sky overlap cells using each run’s fitted mappings. The other columns measure the same reference-selected faint samples in 98 tiles across a 3,584 × 1,792-pixel region centered on that join. The region contains real nebulosity. The panel disagreement improved in both bands. Sky variation in the shallow final mosaics increased slightly, so that statistic alone did not improve when the CLI refit the canvas.

![Monolithic CLI Heart join with ordinary and additive calibration](results/cli-heart.jpg)

We also loaded the production calibration from the public session-aware stacker and compared its detector pixels against the original independent implementation on **all 480 Heart lights**. All 12,523,991,040 f32 samples matched bit for bit before registration. That isolates the correction itself from the shallow run’s changed integration and normalization. [CLI measurements](results/cli-heart.json) · [Green pixel comparison](results/cli-pixels-G.json) · [Blue pixel comparison](results/cli-pixels-B.json) · [Configuration example](../../../calibration-sessions.md#correcting-detector-illumination-in-a-monochrome-mosaic).

## Matched-flat controls

Each range spans two replays. First we hid panel 1’s flat, then panel 2’s. Errors compare each native science stack against the matched-flat stack for the same footprint. Lower values indicate closer agreement with that reference.

| Field | Measurement | Flat withheld | Additive sky | Flat division |
| --- | --- | ---: | ---: | ---: |
| M31 OIII, acquired footprint | Faint-sky error spread (ADU) | 0.098–0.165 | 0.012–0.025 | 0.0071–0.0075 |
| M31 OIII, 674 stars | 90th-percentile absolute flux error | 0.52–0.84% | 0.51–0.84% | 0.08–0.18% |
| M31 OIII, 20% overlap | Faint-sky error spread (ADU) | 0.198–0.219 | 0.035–0.038 | 0.008–0.012 |
| M31 OIII, 668 stars | 90th-percentile absolute flux error | 1.01–1.15% | 1.01–1.15% | 0.17–0.18% |
| Sadr Hα, acquired footprint | Faint-sky error spread (ADU) | 5.09–6.14 | 0.32–0.34 | 0.066–0.068 |
| Sadr Hα, 1,100 stars | 90th-percentile absolute flux error | 1.37–1.49% | 1.39–1.46% | 0.18–0.24% |

Only 23% of the well-covered Sadr canvas is shared by both pointings. In the withheld pointing’s single-panel area, the 90th-percentile flux error was 1.83–1.92% with the flat withheld, 1.83–1.89% after additive subtraction and 0.27–0.36% after flat division. Each direction has more than 400 stars in that area. This isolates the part of the mosaic where a calibrated neighbor cannot average down the error. After additive subtraction, stars near the detector center were still 0.98–1.00% too bright in the median, and stars near its corners were 1.08–1.10% too faint. Flat division brought each signed median within 0.02% of the reference.

![Matched-flat Sadr stack and three difference maps displayed on the same ADU scale](results/sadr-native.jpg)

The additive treatment suppresses the broad detector glow. A residual follows the brighter Sadr nebulosity because the sky subtraction also leaves the detector’s response to source light in place. An independently built flat from the same sequence corrects that response. On M31, division also won with genuinely separate flat acquisitions, including the narrower overlap.

![Faint-sky and stellar errors for both holdouts and all three control geometries](results/control-errors.png)

## How the replays work

Each comparison starts from raw linear exposures. The runner applies calibration in detector coordinates, uses Seiza’s CPU Lanczos-3 registration and impulse repair, and calls the released monolithic banded integrator with the recorded panel IDs. Each arm of a field shares its input lights, geometry, weights, rejection settings and coverage. All image reads and writes go through Seiza.

- **Missing.** Apply the available bias/dark treatment and omit the selected flat. On Heart, panel 2 retains its original flat. The other panels retain the bias convention of the original Heart replay.
- **Sky.** Subtract the per-light median signal above the electronic pedestal times the donor flat’s fractional response. The response is median-binned in 32 × 32 detector cells, normalized to the median cell and bilinearly interpolated. The sky estimate samples every 32nd pixel along each detector axis. This is a first-order additive model of illumination of the sky background.
- **Division.** Apply Seiza’s normal multiplicative flat calibration to the same lights, using the donor’s full-resolution master. On the unflatted Heart panels, restore the pedestal convention expected by their archived normalization maps.
- **Matched reference.** On M31 and Sadr, each pointing uses its assigned flat. Each reciprocal trial hides one master from the candidate and makes the other master available as donor. Both arms and the reference use the same raw photons, so the differences measure processing sensitivity. Their absolute photometric accuracy still depends on the reference calibration.

### Acquisitions

**Heart, G and B.** Replay all 60 accepted lights per pointing on the original four-panel canvas, separately for each filter. Panel 2 had a same-filter flat and a measured pedestal of about 300 ADU. Its master supplies the experimental corrections for panels 1, 3 and 4. The archived master-flat headers are dated November 11, 2026, over a year after the October–November 2025 lights. The archive assigned them to panel 2. Their dust patterns and photometric suitability for the other pointings are unverified. Here stellar differences measure how much each treatment changes the existing photometry. This full replay traverses lights in panel and filename order. Comparing its baseline with the archived release stack gave identical finite masks in both bands. The 99th percentile absolute difference on an eight-pixel grid was 0.000122 ADU in each band. A few individual pixels differed more, up to 1.60 ADU in green and 3.88 ADU in blue. All comparisons in the table use the freshly replayed baseline.

**M31, OIII.** The two RedCat 61 sessions share bias and dark masters and have separately acquired OIII flats, recorded on November 28 and December 8, 2026. Both flats use gain 100 and offset 30. Native registration on the raw lights accepted 37 of 38 previously admitted exposures. One frame had seven matched stars and failed the prespecified 15-star minimum. The maximum RMS among accepted frames was 0.128 pixel. Use identity intensity normalization for both sessions to keep the reference flat out of the candidate fit. The archived pointings are almost coincident. The additional 20%-overlap trial retains the left 60% of one registered canvas and the right 60% of the other before stacking. That trial uses real pixels with deliberately restricted support.

**Sadr and Butterfly, Hα.** Use eight lights from each of the July 25–26, 2025 Radian 61 pointings. They share the ASI2600MM camera, filter, gain, offset and binning of the July 23 calibration sequence. All 16 exposures registered with at least 475 stars. The detector centers land about 2,660 native pixels apart. Build independent seven- and eight-exposure flat masters from alternating acquisitions among the 15 flats. This tests transfer within the same calibration sequence. A master of the ten 0.36145-second darks removes the pedestal from the flats and serves as an unscaled pedestal correction for every light. Long-exposure dark current is common to the trial and reference.

### Measurements

For **faint sky**, fix the 10th–30th percentile of reference pixels in each 256 × 256 native tile, sampling every eighth pixel on each axis. Require at least 98% finite reference support. On the controls, take the median of the paired candidate-minus-reference differences, then report the 90th minus 10th percentile across tile medians. This cancels a uniform zero-point shift. On Heart, use the original no-additional-flat stack to select pixels and measure the spread of the actual sky, which includes real diffuse emission. The right-hand region covers the rightmost third and the central 31% in height, excluding the outermost 1.5% in width.

For **stellar flux**, select at most one isolated, compact, unsaturated peak per 192 × 192 tile in the reference. Keep positions fixed across all treatments, use a seven-pixel aperture with a local 10–16 pixel sky annulus, and keep stars with valid, positive Seiza aperture measurements in every arm. Report the 90th percentile of absolute fractional flux error. The data tables also give signed medians and single-panel results. The inner and outer groups use the median detector radius of a star across that pointing’s lights, below 40% and above 70% of the center-to-corner distance respectively. This measures relative aperture flux in ADU.

The JSON files also contain **overlap measurements before blending**. They compare matched sky positions after holding out 768-pixel sky blocks from relative plane fits. Full-depth Heart diagnostics use eight-pixel block means. The controls use native samples at eight-pixel intervals and difference each panel pair against its matched-flat counterpart. The final mosaics and stellar apertures in every case use native pixels.

## Reproduce

Use the archived Heart validation manifests, the Astrobin mount, Python with Seiza 0.67.0, NumPy, SciPy and Matplotlib, and the Rust worktree for this PR. The helper crate builds against the local Seiza stacking crate. For the production workflow, put this branch’s seiza CLI on PATH. Allow roughly 85 GB of working storage per full-depth Heart run, in addition to saved outputs. The runner processes one arm at a time and records completion after the outputs have been written. Use a fresh work directory when changing the input selection or algorithm.

```sh
study=docs/benchmarks/heart-mosaic-background/native
work="$PWD/target/native-background"
bin="$work/build/release/heart-background-replay"
out="$study/results"
mkdir -p "$work" "$out"
export CARGO_TARGET_DIR="$work/build" OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg
cargo build --release --locked --manifest-path "$study/Cargo.toml"
python "$study/inputs.py" "$ASTROBIN" "$HEART_VALIDATION/mono" "$work" --align "$bin"
python "$study/sadr.py" "$ASTROBIN" "$work" "$bin"
for field in FullG FullB M31 M31-strip Sadr; do
    python "$study/run.py" "$bin" "$work" "$field"
    python "$study/measure.py" "$work" "$field" "$out/$field.json"
done
python "$study/provenance.py" "$work" "$out/datasets.json"
python "$study/figures.py" "$work" "$out"
python "$study/quadratic.py" "$work" "$out" --cli seiza
for band in G B; do
    "$bin" verify-heart-sessions "$work/Full$band.json" "$out/cli-pixels-$band.json"
done
python "$study/cli_replay.py" "$work" "$work/cli" "$out" --cli seiza --replay "$bin"
```

The reciprocal control measurements are available for [M31](results/M31.json), [M31 at 20% overlap](results/M31-strip.json) and [Sadr](results/Sadr.json).
