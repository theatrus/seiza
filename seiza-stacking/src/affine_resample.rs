//! Resample a picture through an affine transform: turning, flipping,
//! shifting or scaling a finished picture onto a new grid.
//!
//! Registration's resamplers are built for a calibrated frame on its way
//! into a stack. Their Lanczos-3 measures the frame's noise to decide where
//! it may clamp, and its clamp compares the samples with zero. Neither
//! suits a picture that has been stretched, so [`resample_affine`] shares
//! the kernel and nothing else: it bounds each sample by the samples it was
//! interpolated from.

use crate::registration::{AffineTransform, Interpolation, lanczos3_table, within_source};
use crate::{Error, LinearImage, Result};
use rayon::prelude::*;

/// How [`resample_affine`] reads each sample, and what it writes where the
/// source does not reach.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AffineResampling {
    /// The kernel each sample is read with. [`Interpolation::Lanczos3`] is
    /// the sharper one; see [`resample_affine`] for how it is kept from
    /// ringing.
    pub interpolation: Interpolation,
    /// The value of every channel of an output pixel whose centre lies
    /// outside the source. It may be `NaN`, as registration leaves such a
    /// pixel.
    pub fill: f32,
}

impl Default for AffineResampling {
    /// Lanczos-3, with `NaN` outside the source.
    fn default() -> Self {
        Self {
            interpolation: Interpolation::Lanczos3,
            fill: f32::NAN,
        }
    }
}

/// Resample `source` onto a `width` × `height` grid through `transform`,
/// which takes a source pixel to its place on that grid: a turn, a flip, a
/// shift, a scale or any mix of them. Pixels count from 0 with centres on
/// whole numbers, and every channel is resampled alike.
///
/// It is for any image, and is the one to use for a picture that has been
/// stretched, whether it lies in 0 to 1 or holds highlights above 1. It
/// measures no noise and compares no sample with zero, so adding a
/// constant to the picture, or multiplying it by a positive one, does the
/// same to the result.
///
/// - [`Interpolation::Bilinear`] reads the four nearest samples, exactly
///   as [`crate::resample_to_reference_affine`] does on the CPU.
/// - [`Interpolation::Lanczos3`] reads the 6 × 6 nearest samples and then
///   limits the result to the lowest and the highest of those 36. A
///   Lanczos kernel overshoots beside a sharp edge: a bright star gets a
///   dark ring below the sky around it, and a peak can rise above every
///   sample under it. The limit removes both and leaves the rest of the
///   picture as the kernel gave it. A crest that lies between pixels is
///   held to its brightest sample, as bilinear holds it. At the source's edge the kernel reads
///   the edge's samples again in place of the ones past it.
///
/// An output pixel whose centre lands on a source pixel's centre, to
/// within a 2048th of a pixel, takes that sample unchanged under Lanczos-3,
/// so the identity, a whole-pixel shift, a flip and a quarter turn keep the
/// source's samples exactly. They do under bilinear too, when the
/// transform puts the centres on whole numbers.
///
/// An output pixel whose centre lies outside the source's pixel centres
/// is [`AffineResampling::fill`]. A sample is `NaN` where the source's own
/// samples are missing: under Lanczos-3, where one of the 36 is not finite
/// the four nearest are read bilinearly instead, and where one of those is
/// not finite the sample is `NaN`, as registration leaves it.
///
/// The kernel is as wide as the source's pixels whatever the transform's
/// scale, so a transform that makes the picture much smaller aliases. It
/// runs on the CPU, in the calling thread's Rayon pool.
///
/// Refuses an empty output, a source whose buffer does not match its
/// dimensions, and a transform that is not finite and invertible.
pub fn resample_affine(
    source: &LinearImage,
    width: usize,
    height: usize,
    transform: AffineTransform,
    resampling: &AffineResampling,
) -> Result<LinearImage> {
    if width == 0 || height == 0 {
        return Err(Error::InvalidImage(
            "an affine resampling needs an output of at least one pixel".into(),
        ));
    }
    let channels = source.channels;
    let expected = source
        .width
        .checked_mul(source.height)
        .and_then(|pixels| pixels.checked_mul(channels));
    if source.width == 0
        || source.height == 0
        || channels == 0
        || expected != Some(source.data.len())
    {
        return Err(Error::InvalidImage(
            "an affine resampling needs a source whose buffer matches its dimensions".into(),
        ));
    }
    transform.validate()?;
    let row_samples = width
        .checked_mul(channels)
        .filter(|row| row.checked_mul(height).is_some())
        .ok_or_else(|| {
            Error::InvalidImage("affine resampling output dimensions overflow".into())
        })?;
    let inverse = transform.inverse_map();
    let mut data = vec![resampling.fill; row_samples * height];
    data.par_chunks_mut(row_samples)
        .enumerate()
        .for_each(|(y, row)| {
            resample_row(source, y, &inverse, resampling.interpolation, row);
        });
    LinearImage::new(width, height, channels, data)
}

/// One output row, already holding the fill: every pixel whose centre lies
/// within the source is written.
fn resample_row(
    source: &LinearImage,
    y: usize,
    inverse: &impl Fn(f64, f64) -> (f64, f64),
    interpolation: Interpolation,
    row: &mut [f32],
) {
    let channels = source.channels;
    let (last_x, last_y) = (source.width - 1, source.height - 1);
    let sample = |x: usize, y: usize, channel: usize| {
        source.data[(y * source.width + x) * channels + channel]
    };
    for (x, output) in row.chunks_exact_mut(channels).enumerate() {
        let (source_x, source_y) = inverse(x as f64, y as f64);
        if !within_source(source_x, source_y, last_x as f64, last_y as f64) {
            continue;
        }
        // As registration reads a position: a turn's trigonometry leaves a
        // position on the source's edge a hair outside it.
        let source_x = source_x.clamp(0.0, last_x as f64);
        let source_y = source_y.clamp(0.0, last_y as f64);
        // Neither is negative, so truncating is the floor.
        let (x0, y0) = (source_x as usize, source_y as usize);
        let (x1, y1) = ((x0 + 1).min(last_x), (y0 + 1).min(last_y));
        let tx = (source_x - x0 as f64) as f32;
        let ty = (source_y - y0 as f64) as f32;
        // Registration's bilinear sample, operation for operation.
        let bilinear = |channel: usize| {
            let values = [
                sample(x0, y0, channel),
                sample(x1, y0, channel),
                sample(x0, y1, channel),
                sample(x1, y1, channel),
            ];
            if values.iter().all(|value| value.is_finite()) {
                let top = values[0] * (1.0 - tx) + values[1] * tx;
                let bottom = values[2] * (1.0 - tx) + values[3] * tx;
                top * (1.0 - ty) + bottom * ty
            } else {
                f32::NAN
            }
        };
        if interpolation == Interpolation::Bilinear {
            for (channel, value) in output.iter_mut().enumerate() {
                *value = bilinear(channel);
            }
            continue;
        }
        let (step_x, step_y) = (weight_step(tx), weight_step(ty));
        if step_x % LAST_STEP == 0 && step_y % LAST_STEP == 0 {
            // On a source pixel's centre: that pixel, whose sample the
            // kernel's rounded weights would only approach.
            let (x, y) = (
                if step_x == 0 { x0 } else { x1 },
                if step_y == 0 { y0 } else { y1 },
            );
            for (channel, value) in output.iter_mut().enumerate() {
                let sample = sample(x, y, channel);
                *value = if sample.is_finite() { sample } else { f32::NAN };
            }
            continue;
        }
        let table = lanczos3_table();
        let (weights_x, weights_y) = (&table[step_x], &table[step_y]);
        // The taps at offsets -2..=3, the edge's sample standing in for
        // each one past it.
        let columns: [usize; 6] =
            std::array::from_fn(|tap| (x0 + tap).saturating_sub(2).min(last_x));
        let rows: [usize; 6] = std::array::from_fn(|tap| (y0 + tap).saturating_sub(2).min(last_y));
        for (channel, value) in output.iter_mut().enumerate() {
            let (mut lowest, mut highest) = (f32::INFINITY, f32::NEG_INFINITY);
            let mut sum = 0.0_f32;
            for (&row, &weight_y) in rows.iter().zip(weights_y) {
                let mut across = 0.0_f32;
                for (&column, &weight_x) in columns.iter().zip(weights_x) {
                    let tap = sample(column, row, channel);
                    lowest = lowest.min(tap);
                    highest = highest.max(tap);
                    across += weight_x * tap;
                }
                sum += weight_y * across;
            }
            // A tap that is not finite leaves the sum not finite.
            *value = if sum.is_finite() {
                sum.clamp(lowest, highest)
            } else {
                bilinear(channel)
            };
        }
    }
}

/// The last step of [`lanczos3_table`], which holds the weights a whole
/// pixel on from its first.
const LAST_STEP: usize = 1024;

/// The step of [`lanczos3_table`] nearest a fraction `t` of a pixel, as
/// registration's Lanczos-3 picks it.
fn weight_step(t: f32) -> usize {
    ((t * LAST_STEP as f32 + 0.5) as usize).min(LAST_STEP)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::GpuOptions;

    fn image(
        width: usize,
        height: usize,
        channels: usize,
        mut at: impl FnMut(usize, usize, usize) -> f32,
    ) -> LinearImage {
        let mut data = Vec::with_capacity(width * height * channels);
        for y in 0..height {
            for x in 0..width {
                for channel in 0..channels {
                    data.push(at(x, y, channel));
                }
            }
        }
        LinearImage::new(width, height, channels, data).unwrap()
    }

    /// Samples with no pattern a kernel could favour, from 0 to 1.
    fn noise(width: usize, height: usize, channels: usize) -> LinearImage {
        let mut state = 0x9e37_79b9_7f4a_7c15_u64;
        image(width, height, channels, |_, _, _| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 40) as f32 / (1_u64 << 24) as f32
        })
    }

    /// A turn by `degrees` about the middle of a `width` × `height` image,
    /// onto a grid of the same size.
    fn turn_about_middle(width: usize, height: usize, degrees: f64) -> AffineTransform {
        let (sine, cosine) = degrees.to_radians().sin_cos();
        let middle = ((width - 1) as f64 / 2.0, (height - 1) as f64 / 2.0);
        AffineTransform {
            matrix: [[cosine, -sine], [sine, cosine]],
            translation_x: middle.0 - (cosine * middle.0 - sine * middle.1),
            translation_y: middle.1 - (sine * middle.0 + cosine * middle.1),
        }
    }

    fn with(interpolation: Interpolation, fill: f32) -> AffineResampling {
        AffineResampling {
            interpolation,
            fill,
        }
    }

    const BOTH: [Interpolation; 2] = [Interpolation::Bilinear, Interpolation::Lanczos3];

    #[test]
    fn the_identity_returns_the_source() {
        for channels in [1, 3] {
            let source = noise(23, 17, channels);
            for interpolation in BOTH {
                let same = resample_affine(
                    &source,
                    23,
                    17,
                    AffineTransform::IDENTITY,
                    &with(interpolation, -1.0),
                )
                .unwrap();
                assert_eq!(same, source, "{interpolation} of {channels} channels");
            }
        }
    }

    #[test]
    fn quarter_turns_half_turns_flips_and_whole_shifts_keep_every_sample() {
        let (width, height) = (19_usize, 13_usize);
        for channels in [1, 3] {
            let source = noise(width, height, channels);
            for interpolation in BOTH {
                let resampling = with(interpolation, -1.0);
                // Through a turn's own sine and cosine, which are not whole.
                let (sine, cosine) = 90.0_f64.to_radians().sin_cos();
                let quarter = resample_affine(
                    &source,
                    height,
                    width,
                    AffineTransform {
                        matrix: [[cosine, -sine], [sine, cosine]],
                        translation_x: (height - 1) as f64,
                        translation_y: 0.0,
                    },
                    &resampling,
                )
                .unwrap();
                let (sine, cosine) = 180.0_f64.to_radians().sin_cos();
                let half = resample_affine(
                    &source,
                    width,
                    height,
                    AffineTransform {
                        matrix: [[cosine, -sine], [sine, cosine]],
                        translation_x: (width - 1) as f64,
                        translation_y: (height - 1) as f64,
                    },
                    &resampling,
                )
                .unwrap();
                let flipped = resample_affine(
                    &source,
                    width,
                    height,
                    AffineTransform {
                        matrix: [[-1.0, 0.0], [0.0, 1.0]],
                        translation_x: (width - 1) as f64,
                        translation_y: 0.0,
                    },
                    &resampling,
                )
                .unwrap();
                let shifted = resample_affine(
                    &source,
                    width,
                    height,
                    AffineTransform {
                        matrix: [[1.0, 0.0], [0.0, 1.0]],
                        translation_x: 3.0,
                        translation_y: -2.0,
                    },
                    &resampling,
                )
                .unwrap();
                for y in 0..height {
                    for x in 0..width {
                        for channel in 0..channels {
                            let expected = source.data[(y * width + x) * channels + channel];
                            // A quarter turn puts (x, y) at (height - 1 - y, x).
                            assert_eq!(
                                quarter.data[(x * height + height - 1 - y) * channels + channel],
                                expected,
                                "{interpolation} quarter turn at {x}, {y}"
                            );
                            assert_eq!(
                                half.data[((height - 1 - y) * width + width - 1 - x) * channels
                                    + channel],
                                expected,
                                "{interpolation} half turn at {x}, {y}"
                            );
                            assert_eq!(
                                flipped.data[(y * width + width - 1 - x) * channels + channel],
                                expected,
                                "{interpolation} flip at {x}, {y}"
                            );
                            let moved = if x + 3 < width && y >= 2 {
                                source.data[(y * width + x) * channels + channel]
                            } else {
                                continue;
                            };
                            assert_eq!(
                                shifted.data[((y - 2) * width + x + 3) * channels + channel],
                                moved,
                                "{interpolation} shift at {x}, {y}"
                            );
                        }
                    }
                }
                // The shift uncovers three columns and two rows.
                assert_eq!(shifted.data[0], -1.0);
                assert_eq!(shifted.data[shifted.data.len() - 1], -1.0);
            }
        }
    }

    /// A smooth pattern with nothing finer than 14 pixels to a cycle, and
    /// its value anywhere between the pixels.
    fn smooth(x: f64, y: f64, channel: usize) -> f64 {
        let phase = channel as f64 * 0.7;
        0.5 + 0.2 * (x * 0.31 + phase).sin() * (y * 0.23).cos()
            + 0.15 * ((x + y) * 0.17 + phase).cos()
            + 0.1 * ((x - 2.0 * y) * 0.19).sin()
    }

    /// Lanczos-3 from its definition, in `f64` and with no table: the sum
    /// over the 6 × 6 samples about a position well inside the image,
    /// limited to their range.
    fn lanczos_by_definition(source: &LinearImage, x: f64, y: f64, channel: usize) -> f64 {
        let kernel = |distance: f64| {
            if distance.abs() < 1.0e-12 {
                1.0
            } else if distance.abs() < 3.0 {
                let turn = std::f64::consts::PI * distance;
                3.0 * turn.sin() * (turn / 3.0).sin() / (turn * turn)
            } else {
                0.0
            }
        };
        let (x0, y0) = (x.floor() as isize, y.floor() as isize);
        let (mut sum, mut weights) = (0.0, 0.0);
        let (mut lowest, mut highest) = (f64::INFINITY, f64::NEG_INFINITY);
        for row in y0 - 2..=y0 + 3 {
            for column in x0 - 2..=x0 + 3 {
                let weight = kernel(column as f64 - x) * kernel(row as f64 - y);
                let at = (row as usize * source.width + column as usize) * source.channels;
                let tap = f64::from(source.data[at + channel]);
                (lowest, highest) = (lowest.min(tap), highest.max(tap));
                sum += weight * tap;
                weights += weight;
            }
        }
        (sum / weights).clamp(lowest, highest)
    }

    #[test]
    fn a_small_turn_matches_the_pattern_itself_and_lanczos_by_definition() {
        let (width, height) = (96_usize, 80_usize);
        for channels in [1, 3] {
            let source = image(width, height, channels, |x, y, channel| {
                smooth(x as f64, y as f64, channel) as f32
            });
            let transform = turn_about_middle(width, height, 7.5);
            let inverse = transform.inverse_map();
            let turned = |interpolation| {
                resample_affine(
                    &source,
                    width,
                    height,
                    transform,
                    &with(interpolation, f32::NAN),
                )
                .unwrap()
            };
            let (sharp, soft) = (
                turned(Interpolation::Lanczos3),
                turned(Interpolation::Bilinear),
            );
            let (mut worst_sharp, mut worst_soft, mut worst_defined) = (0.0_f64, 0.0_f64, 0.0_f64);
            let (mut squares_sharp, mut squares_soft) = (0.0_f64, 0.0_f64);
            let mut compared = 0;
            for y in 0..height {
                for x in 0..width {
                    let (source_x, source_y) = inverse(x as f64, y as f64);
                    let inside = source_x >= 3.0
                        && source_y >= 3.0
                        && source_x <= (width - 4) as f64
                        && source_y <= (height - 4) as f64;
                    if !inside {
                        continue;
                    }
                    compared += 1;
                    for channel in 0..channels {
                        let at = (y * width + x) * channels + channel;
                        let truth = smooth(source_x, source_y, channel);
                        worst_sharp = worst_sharp.max((f64::from(sharp.data[at]) - truth).abs());
                        worst_soft = worst_soft.max((f64::from(soft.data[at]) - truth).abs());
                        squares_sharp += (f64::from(sharp.data[at]) - truth).powi(2);
                        squares_soft += (f64::from(soft.data[at]) - truth).powi(2);
                        let defined = lanczos_by_definition(&source, source_x, source_y, channel);
                        worst_defined =
                            worst_defined.max((f64::from(sharp.data[at]) - defined).abs());
                    }
                }
            }
            assert!(compared > 4000, "{compared} pixels compared");
            // The pattern spans 0.05 to 0.95. Lanczos-3 is never more than
            // a few thousandths from it, and that only at the pattern's
            // crests between pixels, where the range limit holds it;
            // over the picture it is more than twice as close as bilinear.
            let (sharp, soft) = (squares_sharp.sqrt(), squares_soft.sqrt());
            assert!(
                worst_sharp < 6.0e-3,
                "lanczos is {worst_sharp} from the pattern"
            );
            assert!(
                sharp * 2.0 < soft,
                "lanczos {sharp} against bilinear {soft}"
            );
            // The table's 1/1024-pixel steps are all that separate it from
            // the definition.
            assert!(
                worst_defined < 5.0e-4,
                "{worst_defined} from the definition"
            );
        }
    }

    /// A star of one pixel, 1.0 on a sky of 0.1 in every channel but for
    /// the channel's own small offset.
    fn point_source(channels: usize) -> LinearImage {
        image(41, 41, channels, |x, y, channel| {
            let sky = 0.1 + 0.01 * channel as f32;
            if (x, y) == (20, 20) { 1.0 } else { sky }
        })
    }

    #[test]
    fn lanczos_never_leaves_the_range_of_the_samples_beside_a_point_source() {
        for channels in [1, 3] {
            let source = point_source(channels);
            for degrees in [0.0, 7.5, 31.0, 45.0] {
                let mut transform = turn_about_middle(41, 41, degrees);
                // Off the pixel grid, where the kernel's lobes are largest.
                transform.translation_x += 0.5;
                transform.translation_y += 0.37;
                let turned = resample_affine(
                    &source,
                    41,
                    41,
                    transform,
                    &with(Interpolation::Lanczos3, f32::NAN),
                )
                .unwrap();
                let mut peak = 0.0_f32;
                for pixel in turned.data.chunks_exact(channels) {
                    for (channel, &value) in pixel.iter().enumerate() {
                        if value.is_nan() {
                            continue;
                        }
                        let sky = 0.1 + 0.01 * channel as f32;
                        assert!(
                            (sky..=1.0).contains(&value),
                            "{value} at {degrees} degrees leaves {sky} to 1"
                        );
                        peak = peak.max(value);
                    }
                }
                assert!(peak > 0.3, "the star is still there: {peak}");
            }
        }
    }

    #[test]
    fn the_range_limit_is_what_holds_lanczos_beside_a_point_source() {
        // The kernel alone, by its definition, dips below the sky beside
        // the star and the resampled picture does not: so the limit is at
        // work, and the test above would fail without it.
        let source = point_source(1);
        let transform = AffineTransform {
            matrix: [[1.0, 0.0], [0.0, 1.0]],
            translation_x: 0.5,
            translation_y: 0.0,
        };
        let shifted = resample_affine(
            &source,
            41,
            41,
            transform,
            &with(Interpolation::Lanczos3, f32::NAN),
        )
        .unwrap();
        // Output pixel 22 reads the source at 21.5, a pixel and a half
        // from the star.
        let kernel = |distance: f64| {
            let turn = std::f64::consts::PI * distance;
            3.0 * turn.sin() * (turn / 3.0).sin() / (turn * turn)
        };
        let weights: f64 = (-2..=3).map(|tap| kernel(f64::from(tap) - 0.5)).sum();
        let unlimited = 0.1 + 0.9 * kernel(1.5) / weights;
        assert!(unlimited < 0.1 - 0.05, "the kernel alone gives {unlimited}");
        assert_eq!(shifted.data[20 * 41 + 22], 0.1);
    }

    /// The contrast a grating of `period` pixels keeps through a turn of
    /// 7.5 degrees and back: the root mean square of its swing about the
    /// mean, over the original's, well inside the image.
    fn kept_contrast(period: usize, interpolation: Interpolation) -> f64 {
        let (width, height) = (128_usize, 128_usize);
        let source = image(width, height, 1, |x, _, _| {
            if x % period < period / 2 { 0.8 } else { 0.2 }
        });
        let resampling = with(interpolation, f32::NAN);
        let there = resample_affine(
            &source,
            width,
            height,
            turn_about_middle(width, height, 7.5),
            &resampling,
        )
        .unwrap();
        let back = resample_affine(
            &there,
            width,
            height,
            turn_about_middle(width, height, -7.5),
            &resampling,
        )
        .unwrap();
        let swing = |image: &LinearImage| {
            let (mut squares, mut count) = (0.0_f64, 0_usize);
            for y in 32..height - 32 {
                for x in 32..width - 32 {
                    let value = f64::from(image.data[y * width + x]);
                    assert!(value.is_finite());
                    squares += (value - 0.5) * (value - 0.5);
                    count += 1;
                }
            }
            (squares / count as f64).sqrt()
        };
        swing(&back) / swing(&source)
    }

    #[test]
    fn lanczos_keeps_more_of_a_fine_grating_than_bilinear() {
        for (period, least_sharp, most_soft) in [(2, 0.55, 0.50), (4, 0.78, 0.73)] {
            let sharp = kept_contrast(period, Interpolation::Lanczos3);
            let soft = kept_contrast(period, Interpolation::Bilinear);
            assert!(
                sharp > least_sharp,
                "lanczos keeps {sharp} of period {period}"
            );
            assert!(soft < most_soft, "bilinear keeps {soft} of period {period}");
        }
    }

    #[test]
    fn outside_the_source_is_the_fill_and_the_edge_is_resampled() {
        for channels in [1, 3] {
            let source = noise(12, 9, channels);
            for interpolation in BOTH {
                for fill in [0.25_f32, f32::NAN] {
                    // Half a pixel right and down, onto a larger grid.
                    let moved = resample_affine(
                        &source,
                        16,
                        12,
                        AffineTransform {
                            matrix: [[1.0, 0.0], [0.0, 1.0]],
                            translation_x: 0.5,
                            translation_y: 0.5,
                        },
                        &with(interpolation, fill),
                    )
                    .unwrap();
                    assert_eq!(
                        (moved.width, moved.height, moved.channels),
                        (16, 12, channels)
                    );
                    for y in 0..12 {
                        for x in 0..16 {
                            // Output (x, y) reads the source at half a
                            // pixel less each way.
                            let inside = (1..12).contains(&x) && (1..9).contains(&y);
                            for channel in 0..channels {
                                let value = moved.data[(y * 16 + x) * channels + channel];
                                if inside {
                                    assert!(
                                        (0.0..=1.0).contains(&value),
                                        "{interpolation} at {x}, {y}: {value}"
                                    );
                                } else if fill.is_nan() {
                                    assert!(value.is_nan());
                                } else {
                                    assert_eq!(value, fill);
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn bilinear_matches_registrations_affine_resampler_on_the_cpu() {
        for channels in [1, 3] {
            let source = noise(40, 31, channels);
            let mut transform = turn_about_middle(40, 31, 11.0);
            transform.matrix[0][0] *= 1.1;
            transform.translation_x += 2.3;
            let ours = resample_affine(
                &source,
                50,
                37,
                transform,
                &with(Interpolation::Bilinear, f32::NAN),
            )
            .unwrap();
            let registrations = crate::resample_to_reference_affine_with_gpu(
                &source,
                50,
                37,
                transform,
                &GpuOptions::cpu(),
            )
            .unwrap();
            assert_eq!(ours.data.len(), registrations.data.len());
            for (ours, theirs) in ours.data.iter().zip(&registrations.data) {
                assert_eq!(ours.to_bits(), theirs.to_bits());
            }
        }
    }

    #[test]
    fn a_missing_sample_falls_back_to_bilinear_and_then_stays_missing() {
        let mut source = image(24, 24, 1, |x, y, _| 0.2 + 0.01 * (x + y) as f32);
        source.data[12 * 24 + 12] = f32::NAN;
        let shifted = resample_affine(
            &source,
            24,
            24,
            AffineTransform {
                matrix: [[1.0, 0.0], [0.0, 1.0]],
                translation_x: 0.5,
                translation_y: 0.5,
            },
            &with(Interpolation::Lanczos3, 0.0),
        )
        .unwrap();
        // Output (x, y) reads the source at (x - 0.5, y - 0.5): its four
        // nearest are x - 1 and x, y - 1 and y.
        assert!(shifted.data[12 * 24 + 12].is_nan());
        assert!(shifted.data[13 * 24 + 13].is_nan());
        // Two pixels on, the 6 × 6 still holds the missing sample and the
        // four nearest do not: bilinear, which on this plane is exact.
        let near = shifted.data[14 * 24 + 14];
        assert!((near - (0.2 + 0.01 * 27.0)).abs() < 1.0e-6, "{near}");
        // On the missing sample itself, with no shift, the sample is NaN
        // and never the fill.
        let same = resample_affine(
            &source,
            24,
            24,
            AffineTransform::IDENTITY,
            &with(Interpolation::Lanczos3, 0.0),
        )
        .unwrap();
        assert!(same.data[12 * 24 + 12].is_nan());
        assert_eq!(same.data.iter().filter(|value| value.is_nan()).count(), 1);
    }

    #[test]
    fn a_picture_above_one_or_offset_resamples_as_the_same_picture_scaled() {
        // No sample is compared with zero and no noise is measured, so a
        // picture and the same picture brightened and offset give the same
        // result, brightened and offset.
        let source = noise(48, 40, 3);
        let brighter = LinearImage::new(
            48,
            40,
            3,
            source.data.iter().map(|value| value * 8.0 - 2.0).collect(),
        )
        .unwrap();
        let transform = turn_about_middle(48, 40, 7.5);
        let resampling = with(Interpolation::Lanczos3, f32::NAN);
        let plain = resample_affine(&source, 48, 40, transform, &resampling).unwrap();
        let scaled = resample_affine(&brighter, 48, 40, transform, &resampling).unwrap();
        for (plain, scaled) in plain.data.iter().zip(&scaled.data) {
            if plain.is_nan() {
                assert!(scaled.is_nan());
            } else {
                assert!(
                    (plain * 8.0 - 2.0 - scaled).abs() < 2.0e-5,
                    "{plain} and {scaled}"
                );
            }
        }
    }

    #[test]
    fn it_refuses_an_empty_output_a_bad_buffer_and_a_flat_transform() {
        let source = noise(8, 8, 1);
        let resampling = AffineResampling::default();
        assert!(resample_affine(&source, 0, 8, AffineTransform::IDENTITY, &resampling).is_err());
        let mut short = source.clone();
        short.data.pop();
        assert!(resample_affine(&short, 8, 8, AffineTransform::IDENTITY, &resampling).is_err());
        let flat = AffineTransform {
            matrix: [[1.0, 1.0], [1.0, 1.0]],
            translation_x: 0.0,
            translation_y: 0.0,
        };
        assert!(resample_affine(&source, 8, 8, flat, &resampling).is_err());
    }
}
