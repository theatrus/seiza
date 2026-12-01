//! Channel stacks from a one-shot-color stack.
//!
//! A color camera's stack is three planes on one grid. [`split_rgb`] gives
//! them as red, green and blue channel stacks. Behind a dual-band filter
//! the planes are not red, green and blue light but two emission lines,
//! each recorded by all three kinds of photosite in different shares;
//! [`unmix_lines`] solves for the lines.
//!
//! Both are linear: a sample of the result is a fixed weighted sum of the
//! three samples of its pixel, so photometry, registration and the plate
//! solution of the stack carry over to each channel.
use crate::{Error, LinearImage, Result};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

/// How strongly a color sensor's red, green and blue photosites record one
/// emission line. Only the ratios matter to the separation; the scale sets
/// the scale of the line's image. A response whose largest share is 1, as
/// the built-in ones are, gives the line as the photosite that records it
/// best would have recorded it alone.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LineResponse {
    pub red: f64,
    pub green: f64,
    pub blue: f64,
}

impl LineResponse {
    /// H-alpha, 656.3 nm, on a Sony IMX571 color sensor (ASI2600MC,
    /// QHY268C and the like): red records the line, and green and blue
    /// leak a little. Green's share is read from the published relative
    /// response curves. Blue's is 0.63 of green's, the ratio every sample
    /// of two stacks taken through an L-eXtreme with an ASI2600MC held to
    /// (`docs/design/dual-band-extraction.md`).
    pub const IMX571_HA: Self = Self {
        red: 1.0,
        green: 0.11,
        blue: 0.07,
    };
    /// OIII, 500.7 nm, on a Sony IMX571 color sensor: green records the
    /// line and blue 0.63 as strongly, as measured on those two stacks;
    /// red's small share is read from the published curves.
    pub const IMX571_OIII: Self = Self {
        red: 0.045,
        green: 1.0,
        blue: 0.63,
    };
    /// SII, 671.6 nm, on a Sony IMX571 color sensor, read from the
    /// published curves. It differs from H-alpha's response by less than
    /// the curves can be read to, so the two lines cannot be separated from
    /// each other: this is for a filter that passes SII and OIII and no
    /// H-alpha.
    pub const IMX571_SII: Self = Self {
        red: 1.0,
        green: 0.09,
        blue: 0.055,
    };

    fn shares(self) -> [f64; 3] {
        [self.red, self.green, self.blue]
    }
}

/// What [`unmix_lines`] measures unless it is told.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct LineUnmixOptions {
    /// The noise of the red, green and blue planes, in the image's units.
    /// `None` measures each from the image. The planes are weighted by the
    /// inverse of its square, so a noisier plane counts for less.
    pub noise: Option<[f64; 3]>,
    /// The sky level of the red, green and blue planes, which is taken off
    /// before the lines are solved. `None` takes each plane's median.
    pub sky: Option<[f64; 3]>,
}

/// What [`unmix_lines`] did.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct LineUnmixReport {
    /// One row per line: the weights of red, green and blue in the line's
    /// image.
    pub weights: Vec<[f64; 3]>,
    /// The noise of the red, green and blue planes the weights rest on.
    pub noise: [f64; 3],
    /// The sky level taken off each plane.
    pub sky: [f64; 3],
    /// The level added to each line's image: the sky of the plane that
    /// records the line best, so a line has a sky above zero as a mono
    /// stack has.
    pub line_sky: Vec<f64>,
    /// The noise each line's image has, as the weights carry the planes'
    /// noise into it. Noise shared between planes, which demosaicing
    /// leaves, is not counted.
    pub line_noise: Vec<f64>,
}

/// The lines of a stack, in the order their responses were given, and what
/// was done to get them.
#[derive(Clone, Debug)]
pub struct LineUnmix {
    pub lines: Vec<LinearImage>,
    pub report: LineUnmixReport,
}

/// The most pixels the noise and the sky are measured on.
const MEASURED_PIXELS: usize = 1_000_000;

/// The least a set of responses may differ, as the determinant of their
/// weighted correlation matrix: below it two lines are one to the sensor.
const LEAST_SEPARATION: f64 = 1e-3;

fn invalid(message: impl Into<String>) -> Error {
    Error::Color(message.into())
}

fn three_planes(image: &LinearImage) -> Result<()> {
    if image.channels != 3
        || image.width == 0
        || image.height == 0
        || image
            .width
            .checked_mul(image.height)
            .and_then(|pixels| pixels.checked_mul(3))
            != Some(image.data.len())
    {
        return Err(invalid(
            "A one-shot-color stack has three planes: red, green and blue",
        ));
    }
    Ok(())
}

/// The red, green and blue planes of a one-shot-color stack as three
/// channel stacks on its grid. An uncovered sample stays uncovered in its
/// own channel.
pub fn split_rgb(image: &LinearImage) -> Result<[LinearImage; 3]> {
    three_planes(image)?;
    let plane = |channel: usize| {
        LinearImage::new(
            image.width,
            image.height,
            1,
            image
                .data
                .iter()
                .skip(channel)
                .step_by(3)
                .copied()
                .collect(),
        )
    };
    Ok([plane(0)?, plane(1)?, plane(2)?])
}

/// Every `stride`th covered pixel's three samples.
fn sampled(image: &LinearImage) -> [Vec<f32>; 3] {
    let pixels = image.width * image.height;
    let stride = pixels.div_ceil(MEASURED_PIXELS).max(1);
    let mut planes: [Vec<f32>; 3] = Default::default();
    for pixel in image.data.as_chunks::<3>().0.iter().step_by(stride) {
        if pixel.iter().all(|value| value.is_finite()) {
            for (plane, value) in planes.iter_mut().zip(pixel) {
                plane.push(*value);
            }
        }
    }
    planes
}

/// Each plane's median over the sampled pixels.
fn measured_sky(image: &LinearImage) -> Result<[f64; 3]> {
    let mut sky = [0.0; 3];
    for (level, mut plane) in sky.iter_mut().zip(sampled(image)) {
        *level = f64::from(
            seiza_stats::median_in_place(&mut plane)
                .ok_or_else(|| invalid("The stack has no covered pixels to measure its sky on"))?,
        );
    }
    Ok(sky)
}

/// Each plane's noise: the robust spread, around their median, of the
/// differences between a pixel and the one two columns on, which leaves out
/// the sky, a nebula's slopes and, as outliers, the stars. Two columns apart, because demosaicing
/// shares noise between neighbors.
fn measured_noise(image: &LinearImage) -> Result<[f64; 3]> {
    const APART: usize = 2;
    if image.width <= APART {
        return Err(invalid("The stack is too narrow to measure its noise on"));
    }
    let pairs = (image.width - APART) * image.height;
    let stride = pairs.div_ceil(MEASURED_PIXELS).max(1);
    let mut differences: [Vec<f32>; 3] = Default::default();
    let mut at = 0_usize;
    for row in image.data.chunks_exact(image.width * 3) {
        for x in 0..image.width - APART {
            at += 1;
            if !at.is_multiple_of(stride) {
                continue;
            }
            let (here, there) = (&row[x * 3..x * 3 + 3], &row[(x + APART) * 3..][..3]);
            if here.iter().chain(there).all(|value| value.is_finite()) {
                for channel in 0..3 {
                    differences[channel].push(there[channel] - here[channel]);
                }
            }
        }
    }
    let mut noise = [0.0; 3];
    for (sigma, mut plane) in noise.iter_mut().zip(differences) {
        // Around the differences' median, so a slope across the stack is
        // not counted as noise.
        let center = seiza_stats::median_in_place(&mut plane.clone())
            .ok_or_else(|| invalid("The stack has no covered pixels to measure its noise on"))?;
        let spread = seiza_stats::robust_sigma_in_place(&mut plane, center)
            .ok_or_else(|| invalid("The stack has no covered pixels to measure its noise on"))?;
        *sigma = f64::from(spread) / std::f64::consts::SQRT_2;
    }
    Ok(noise)
}

/// The inverse of a symmetric matrix of up to three rows, by elimination
/// with pivoting. `None` when it has none.
fn inverse(matrix: &[Vec<f64>]) -> Option<Vec<Vec<f64>>> {
    let size = matrix.len();
    let mut rows: Vec<Vec<f64>> = matrix
        .iter()
        .enumerate()
        .map(|(at, row)| {
            let mut wide = row.clone();
            wide.extend((0..size).map(|column| f64::from(u8::from(column == at))));
            wide
        })
        .collect();
    for column in 0..size {
        let pivot = (column..size)
            .max_by(|a, b| rows[*a][column].abs().total_cmp(&rows[*b][column].abs()))?;
        if rows[pivot][column].abs() < f64::MIN_POSITIVE {
            return None;
        }
        rows.swap(column, pivot);
        let scale = rows[column][column];
        for value in &mut rows[column] {
            *value /= scale;
        }
        for row in 0..size {
            if row != column {
                let factor = rows[row][column];
                let pivot_row = rows[column].clone();
                for (value, pivot_value) in rows[row].iter_mut().zip(pivot_row) {
                    *value -= factor * pivot_value;
                }
            }
        }
    }
    Some(rows.into_iter().map(|row| row[size..].to_vec()).collect())
}

/// The weights that solve the lines from a pixel's red, green and blue by
/// weighted least squares: `(AᵀWA)⁻¹AᵀW`, with the responses as the
/// columns of `A` and `W` the inverse variances of the planes.
fn line_weights(responses: &[LineResponse], noise: [f64; 3]) -> Result<Vec<[f64; 3]>> {
    let lines = responses.len();
    let inverse_variance = noise.map(|sigma| 1.0 / (sigma * sigma));
    let shares: Vec<[f64; 3]> = responses.iter().map(|response| response.shares()).collect();
    let gram: Vec<Vec<f64>> = (0..lines)
        .map(|row| {
            (0..lines)
                .map(|column| {
                    (0..3)
                        .map(|c| shares[row][c] * inverse_variance[c] * shares[column][c])
                        .sum()
                })
                .collect()
        })
        .collect();
    // The same matrix with each line scaled to unit length: its
    // determinant is 1 for lines the planes tell apart fully and 0 for
    // lines they record in the same shares.
    let correlation: Vec<Vec<f64>> = (0..lines)
        .map(|row| {
            (0..lines)
                .map(|column| gram[row][column] / (gram[row][row] * gram[column][column]).sqrt())
                .collect()
        })
        .collect();
    let separation = match lines {
        1 => 1.0,
        2 => 1.0 - correlation[0][1] * correlation[0][1],
        _ => {
            let m = &correlation;
            m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
                - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
                + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
        }
    };
    if !separation.is_finite() || separation < LEAST_SEPARATION {
        return Err(invalid(
            "Two of the lines have nearly the same red, green and blue response, \
             so the sensor cannot tell them apart",
        ));
    }
    let solved =
        inverse(&gram).ok_or_else(|| invalid("The line responses do not determine the lines"))?;
    Ok((0..lines)
        .map(|line| {
            let mut weights = [0.0; 3];
            for (c, weight) in weights.iter_mut().enumerate() {
                *weight = (0..lines)
                    .map(|other| solved[line][other] * shares[other][c] * inverse_variance[c])
                    .sum();
            }
            weights
        })
        .collect())
}

/// Separates the emission lines a dual-band filter passes from a
/// one-shot-color stack.
///
/// Each pixel's red, green and blue are modeled as the lines' fluxes times
/// their `responses`, one to three of them, over a sky level per plane.
/// The lines are solved by least squares weighted by each plane's noise,
/// which is one fixed weighted sum of the three planes per line. With two
/// lines and three planes the solution also averages down noise: OIII is
/// taken from green and blue in the proportion that gives the least noise,
/// and the H-alpha that leaks into them is taken off.
///
/// The result is linear and signed. A pixel with an uncovered sample in
/// any plane is uncovered in every line. Each line keeps the sky of the
/// plane that records it best, so its background sits above zero.
///
/// What this cannot do: tell apart two lines the sensor records in the
/// same shares (H-alpha and SII, or OIII and H-beta), which are solved as
/// one; and remove the continuum, so a star is in each line it shines in.
pub fn unmix_lines(
    image: &LinearImage,
    responses: &[LineResponse],
    options: &LineUnmixOptions,
) -> Result<LineUnmix> {
    three_planes(image)?;
    if !(1..=3).contains(&responses.len()) {
        return Err(invalid("Give one, two or three line responses"));
    }
    if responses.iter().any(|response| {
        let shares = response.shares();
        shares
            .iter()
            .any(|share| !share.is_finite() || *share < 0.0)
            || shares.iter().all(|share| *share == 0.0)
    }) {
        return Err(invalid(
            "A line response is three finite shares, none below zero and one above it",
        ));
    }
    if options.noise.is_some_and(|noise| {
        noise
            .iter()
            .any(|sigma| !sigma.is_finite() || *sigma <= 0.0)
    }) {
        return Err(invalid("Each plane's noise must be finite and above zero"));
    }
    if options
        .sky
        .is_some_and(|sky| sky.iter().any(|level| !level.is_finite()))
    {
        return Err(invalid("Each plane's sky level must be finite"));
    }
    let noise = match options.noise {
        Some(noise) => noise,
        None => {
            let measured = measured_noise(image)?;
            if measured.iter().any(|sigma| *sigma <= 0.0) {
                return Err(invalid(
                    "A plane of the stack has no noise to weight it by; give the noise",
                ));
            }
            measured
        }
    };
    let sky = match options.sky {
        Some(sky) => sky,
        None => measured_sky(image)?,
    };
    let weights = line_weights(responses, noise)?;
    let line_sky: Vec<f64> = responses
        .iter()
        .map(|response| {
            let shares = response.shares();
            let best = (0..3)
                .max_by(|a, b| shares[*a].total_cmp(&shares[*b]))
                .expect("three planes");
            sky[best]
        })
        .collect();
    let line_noise = weights
        .iter()
        .map(|row| {
            row.iter()
                .zip(noise)
                .map(|(weight, sigma)| (weight * sigma).powi(2))
                .sum::<f64>()
                .sqrt()
        })
        .collect();
    let lines = weights
        .iter()
        .zip(&line_sky)
        .map(|(row, level)| {
            // The sky comes off each plane and the line's own goes on: one
            // constant per line.
            let offset = level - row.iter().zip(sky).map(|(w, s)| w * s).sum::<f64>();
            let data = image
                .data
                .par_chunks_exact(3)
                .map(|pixel| {
                    if pixel.iter().all(|value| value.is_finite()) {
                        (offset
                            + row[0] * f64::from(pixel[0])
                            + row[1] * f64::from(pixel[1])
                            + row[2] * f64::from(pixel[2])) as f32
                    } else {
                        f32::NAN
                    }
                })
                .collect();
            LinearImage::new(image.width, image.height, 1, data)
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(LineUnmix {
        lines,
        report: LineUnmixReport {
            weights,
            noise,
            sky,
            line_sky,
            line_noise,
        },
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const DUAL: [LineResponse; 2] = [LineResponse::IMX571_HA, LineResponse::IMX571_OIII];

    /// A stack of `ha` and `oiii` as a sensor with `responses` records
    /// them, over a sky per plane, with noise of each plane's own size.
    fn recorded(
        (width, height): (usize, usize),
        responses: [LineResponse; 2],
        sky: [f32; 3],
        noise: [f32; 3],
        lines: impl Fn(usize, usize) -> (f32, f32),
    ) -> LinearImage {
        let mut state = 0x2545_f491_u32;
        let mut uniform = move || {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            state as f32 / u32::MAX as f32
        };
        let mut data = Vec::with_capacity(width * height * 3);
        for y in 0..height {
            for x in 0..width {
                let (ha, oiii) = lines(x, y);
                for c in 0..3 {
                    // The sum of twelve uniform draws is close to normal,
                    // with a spread of 1.
                    let normal = (0..12).map(|_| uniform()).sum::<f32>() - 6.0;
                    data.push(
                        sky[c]
                            + ha * responses[0].shares()[c] as f32
                            + oiii * responses[1].shares()[c] as f32
                            + noise[c] * normal,
                    );
                }
            }
        }
        LinearImage::new(width, height, 3, data).unwrap()
    }

    fn spread(values: impl Iterator<Item = f32>) -> f64 {
        let values: Vec<f64> = values.map(f64::from).collect();
        let mean = values.iter().sum::<f64>() / values.len() as f64;
        (values.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / values.len() as f64).sqrt()
    }

    #[test]
    fn rgb_planes_come_apart_with_their_gaps() {
        let image = LinearImage::new(2, 1, 3, vec![1.0, 2.0, 3.0, 4.0, f32::NAN, 6.0]).unwrap();
        let [red, green, blue] = split_rgb(&image).unwrap();
        assert_eq!(red.data, [1.0, 4.0]);
        assert_eq!(green.data[0], 2.0);
        assert!(green.data[1].is_nan());
        assert_eq!(blue.data, [3.0, 6.0]);
        assert_eq!((red.width, red.height, red.channels), (2, 1, 1));
        let mono = LinearImage::new(2, 1, 1, vec![1.0, 2.0]).unwrap();
        assert!(split_rgb(&mono).is_err());
    }

    #[test]
    fn noiseless_lines_are_recovered_exactly_over_any_sky() {
        let lines = |x: usize, y: usize| (10.0 * x as f32, 7.0 * y as f32);
        let image = recorded((16, 12), DUAL, [300.0, 500.0, 200.0], [0.0; 3], lines);
        let options = LineUnmixOptions {
            noise: Some([3.0, 2.0, 4.0]),
            sky: Some([300.0, 500.0, 200.0]),
        };
        let unmix = unmix_lines(&image, &DUAL, &options).unwrap();
        assert_eq!(unmix.report.line_sky, [300.0, 500.0]);
        for y in 0..12 {
            for x in 0..16 {
                let (ha, oiii) = lines(x, y);
                let at = y * 16 + x;
                assert!((unmix.lines[0].data[at] - 300.0 - ha).abs() < 2e-3);
                assert!((unmix.lines[1].data[at] - 500.0 - oiii).abs() < 2e-3);
            }
        }
    }

    #[test]
    fn h_alpha_alone_leaves_no_structure_in_oiii() {
        // A bar of H-alpha with no OIII anywhere. The plain split, the mean
        // of green and blue, shows the bar at the leak's strength.
        let bar = |x: usize, _: usize| (if (20..40).contains(&x) { 4000.0 } else { 0.0 }, 0.0);
        let image = recorded((64, 64), DUAL, [100.0; 3], [5.0, 4.0, 6.0], bar);
        let unmix = unmix_lines(&image, &DUAL, &LineUnmixOptions::default()).unwrap();
        let mean = |image: &LinearImage, columns: std::ops::Range<usize>| {
            let mut sum = 0.0;
            for y in 0..64 {
                for x in columns.clone() {
                    sum += f64::from(image.data[y * 64 + x]);
                }
            }
            sum / (64 * columns.len()) as f64
        };
        let oiii = &unmix.lines[1];
        let step = mean(oiii, 20..40) - mean(oiii, 44..64);
        assert!(
            step.abs() < 1.0,
            "OIII rose by {step} under the H-alpha bar"
        );
        let [_, green, blue] = split_rgb(&image).unwrap();
        let plain = (mean(&green, 20..40) + mean(&blue, 20..40)) / 2.0
            - (mean(&green, 44..64) + mean(&blue, 44..64)) / 2.0;
        assert!(
            (plain - 4000.0 * (DUAL[0].green + DUAL[0].blue) / 2.0).abs() < 2.0,
            "{plain}"
        );
        let ha = &unmix.lines[0];
        assert!((mean(ha, 20..40) - mean(ha, 44..64) - 4000.0).abs() < 2.0);
    }

    #[test]
    fn noise_is_measured_and_the_lines_have_the_noise_the_report_gives() {
        let noise = [6.0_f32, 3.0, 9.0];
        let image = recorded((256, 256), DUAL, [400.0, 600.0, 300.0], noise, |_, _| {
            (0.0, 0.0)
        });
        let unmix = unmix_lines(&image, &DUAL, &LineUnmixOptions::default()).unwrap();
        for (measured, given) in unmix.report.noise.iter().zip(noise) {
            assert!(
                (measured / f64::from(given) - 1.0).abs() < 0.03,
                "{measured} for {given}"
            );
        }
        for (line, predicted) in unmix.lines.iter().zip(&unmix.report.line_noise) {
            let actual = spread(line.data.iter().copied());
            assert!(
                (actual / predicted - 1.0).abs() < 0.03,
                "{actual} for {predicted}"
            );
        }
        // OIII from green and blue weighted by their noise is quieter than
        // their plain mean scaled to the line.
        let [_, green, blue] = split_rgb(&image).unwrap();
        let plain = spread(
            green
                .data
                .iter()
                .zip(&blue.data)
                .map(|(g, b)| (g + b) / (DUAL[1].green + DUAL[1].blue) as f32),
        );
        assert!(unmix.report.line_noise[1] < plain);
        // The sky each line keeps is its best plane's.
        assert!((unmix.report.line_sky[0] - 400.0).abs() < 1.0);
        assert!((unmix.report.line_sky[1] - 600.0).abs() < 1.0);
    }

    #[test]
    fn a_noisy_plane_counts_for_less() {
        let quiet_blue = line_weights(&DUAL, [1.0, 1.0, 1.0]).unwrap();
        let noisy_blue = line_weights(&DUAL, [1.0, 1.0, 10.0]).unwrap();
        assert!(noisy_blue[1][2].abs() < quiet_blue[1][2].abs() / 10.0);
        // Either way a pure line comes out at its own strength and absent
        // from the other.
        for weights in [quiet_blue, noisy_blue] {
            for (line, response) in DUAL.iter().enumerate() {
                for (other, row) in weights.iter().enumerate() {
                    let through: f64 = row.iter().zip(response.shares()).map(|(w, s)| w * s).sum();
                    let expected = f64::from(u8::from(line == other));
                    assert!((through - expected).abs() < 1e-12);
                }
            }
        }
    }

    #[test]
    fn uncovered_pixels_stay_uncovered_in_every_line() {
        let mut image = recorded((8, 8), DUAL, [10.0; 3], [1.0; 3], |_, _| (5.0, 5.0));
        image.data[3 * 9 + 1] = f32::NAN;
        let unmix = unmix_lines(&image, &DUAL, &LineUnmixOptions::default()).unwrap();
        for line in &unmix.lines {
            assert!(line.data[9].is_nan());
            assert_eq!(line.data.iter().filter(|v| v.is_nan()).count(), 1);
        }
    }

    #[test]
    fn lines_the_sensor_cannot_tell_apart_and_bad_input_are_refused() {
        let image = recorded((8, 8), DUAL, [10.0; 3], [1.0; 3], |_, _| (5.0, 5.0));
        let options = LineUnmixOptions::default();
        let same = [LineResponse::IMX571_HA, LineResponse::IMX571_SII];
        assert!(unmix_lines(&image, &same, &options).is_err());
        assert!(unmix_lines(&image, &[], &options).is_err());
        let negative = LineResponse {
            red: -1.0,
            green: 0.0,
            blue: 0.0,
        };
        assert!(unmix_lines(&image, &[negative], &options).is_err());
        let empty = LineResponse {
            red: 0.0,
            green: 0.0,
            blue: 0.0,
        };
        assert!(unmix_lines(&image, &[empty], &options).is_err());
        let zero_noise = LineUnmixOptions {
            noise: Some([1.0, 0.0, 1.0]),
            sky: None,
        };
        assert!(unmix_lines(&image, &DUAL, &zero_noise).is_err());
        let mono = LinearImage::new(2, 1, 1, vec![1.0, 2.0]).unwrap();
        assert!(unmix_lines(&mono, &DUAL, &options).is_err());
        // A flat image has no noise to measure.
        let flat = LinearImage::new(8, 8, 3, vec![1.0; 192]).unwrap();
        assert!(unmix_lines(&flat, &DUAL, &options).is_err());
        // SII and OIII, as a filter with no H-alpha passes them, do come apart.
        let sii = [LineResponse::IMX571_SII, LineResponse::IMX571_OIII];
        assert_eq!(unmix_lines(&image, &sii, &options).unwrap().lines.len(), 2);
    }
}
