//! An unsharp mask for a finished picture: Amount, Radius, Threshold and
//! Masking.
//!
//! The step sharpens the picture's luminance and keeps each pixel's color,
//! as Lightroom's sharpening and a sharpening of Lab's lightness do. A
//! sharpening of red, green and blue each on its own puts colored fringes
//! on a star whose channels differ in width, and raises the color noise of
//! a faint sky with its luminance noise. Tone's Texture and Clarity change
//! the luminance alone for the same reason.
//!
//! # The step
//!
//! With `Y` a pixel's luminance, as the picture's working space weighs it:
//!
//! ```text
//! detail = Y − blur(Y)                    a Gaussian of Radius pixels
//! cored  = sign(detail) × max(|detail| − Threshold, 0)
//! edge   = variance / (variance + (Masking × MASKING_REACH)²)
//! Y'     = Y + Amount × edge × cored, kept within the window's range
//! ```
//!
//! - **Radius** is the Gaussian's standard deviation in the picture's
//!   pixels.
//! - **Threshold** is in the picture's values, where 1 is SDR white: the
//!   part of a pixel's difference from its blurred surroundings below it
//!   is not sharpened. It is taken off the difference, so the step has no
//!   jump where a difference crosses it.
//! - **Masking** keeps the step to edges, as the Masking of Lightroom's
//!   sharpening does. `variance` is the luminance's variance over the
//!   step's window, the measure Tone's Texture tells detail from noise
//!   with. At 0 the step applies everywhere. Above 0, a window whose
//!   standard deviation is `Masking × MASKING_REACH` gets half the step, a
//!   flat sky far less, and a star's edge nearly all of it.
//! - **The window's range** limits halos. The sharpened luminance stays
//!   between the least and the greatest luminance in the step's window, as
//!   `seiza_stacking`'s Lanczos-3 resampling keeps a sample within the
//!   range of the samples its kernel reads. So the sky beside a bright
//!   star does not go darker than the sky around it, and a star's peak
//!   does not rise above itself: the step steepens edges and adds no
//!   overshoot. The window is a square of [`UnsharpMask::window`] pixels
//!   either side: twice the Radius, and no less than Texture's window.
//!
//! The color follows the luminance: a pixel whose luminance is above 0 is
//! scaled by `Y' / Y`, which keeps its hue and saturation, and a pixel
//! with none has the difference added to each channel.
//!
//! # Above white and below 0
//!
//! Nothing is clipped at SDR white: the step is the same above 1 as below
//! it, and the window's range holds its result within what the picture
//! already holds, so an HDR picture's peak is kept. A pixel of positive
//! luminance stays at or above 0, and its negative channels are scaled
//! with the others. A pixel whose luminance is 0 or less is changed by
//! adding, and may stay negative.
//!
//! # Tiles and zoom
//!
//! The step reads each pixel's surroundings, as a local Tone step does: a
//! tile is rendered with a margin of [`UnsharpMask::reach`] pixels, and
//! every window is summed afresh in 64 bits in one order, so a pixel is the
//! same to the bit wherever a tile starts and however many threads render.
//! The Radius is in the picture's pixels. The GPU draws a view at a zoom
//! with the Gaussian and the window scaled by the zoom, as it scales
//! Tone's windows, so the step sharpens the same structures at every zoom.

use crate::picture::SettingOutOfRange;
use crate::space::WorkingSpace;
use serde::{Deserialize, Serialize};

/// The settings of an unsharp mask step. An Amount of 0 leaves the picture
/// as it is; a setting left out of its serialized form is at its default.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct UnsharpMask {
    /// How much of the detail is added, from 0 to [`MAX_AMOUNT`]: 1 adds
    /// the detail once, as Photoshop's 100%.
    pub amount: f32,
    /// The Gaussian's standard deviation, in the picture's pixels, from
    /// [`MIN_RADIUS`] to [`MAX_RADIUS`].
    pub radius: f32,
    /// The difference that is not sharpened, in the picture's values, from
    /// 0 to [`MAX_THRESHOLD`].
    pub threshold: f32,
    /// From 0, everywhere, to 1, only the strongest edges.
    pub masking: f32,
}

impl Default for UnsharpMask {
    /// An Amount of 0 at a Radius of 1 pixel: a step that changes nothing
    /// until its Amount is raised.
    fn default() -> Self {
        Self {
            amount: CONTROL_DEFAULTS[0],
            radius: CONTROL_DEFAULTS[1],
            threshold: CONTROL_DEFAULTS[2],
            masking: CONTROL_DEFAULTS[3],
        }
    }
}

/// The greatest Amount: four times the detail.
pub const MAX_AMOUNT: f32 = 4.0;
/// The least Radius, in pixels. Below it the Gaussian is the pixel alone.
pub const MIN_RADIUS: f32 = 0.5;
/// The greatest Radius, in pixels: the widest Gaussian the GPU draws in
/// full at eight times zoom. Clarity raises contrast at larger scales.
pub const MAX_RADIUS: f32 = 8.0;
/// The greatest Threshold, in the picture's values.
pub const MAX_THRESHOLD: f32 = 0.2;
/// The standard deviation of luminance, over the step's window, at which
/// Masking at 1 gives half the step.
pub const MASKING_REACH: f32 = 0.1;
/// The step's window's half-width as a multiple of the Radius.
pub const WINDOW_RADII: f32 = 2.0;

/// Each control: its field name, its label, and its range.
/// [`UnsharpMask::held`] keeps a value within its range.
pub const CONTROLS: [(&str, &str, f32, f32); 4] = [
    ("amount", "Amount", 0.0, MAX_AMOUNT),
    ("radius", "Radius", MIN_RADIUS, MAX_RADIUS),
    ("threshold", "Threshold", 0.0, MAX_THRESHOLD),
    ("masking", "Masking", 0.0, 1.0),
];
/// Each control's value in a step left as it is made, in the order of
/// [`CONTROLS`].
pub const CONTROL_DEFAULTS: [f32; 4] = [0.0, 1.0, 0.0, 0.0];
/// The smallest change of each control a slider makes, in the order of
/// [`CONTROLS`].
pub const CONTROL_STEPS: [f32; 4] = [0.01, 0.1, 0.001, 0.01];

/// What an unsharp mask reads around one pixel: the Gaussian blur of the
/// luminance there, and, over the step's window, the means of the
/// luminance and of its square, and its least and greatest values.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Surroundings {
    pub blurred: f32,
    pub mean: f32,
    pub mean_squared: f32,
    pub low: f32,
    pub high: f32,
}

impl Surroundings {
    /// The surroundings of a pixel alone, which no step changes.
    pub fn of_pixel(luminance: f32) -> Self {
        Self {
            blurred: luminance,
            mean: luminance,
            mean_squared: luminance * luminance,
            low: luminance,
            high: luminance,
        }
    }
}

/// Each pixel's [`Surroundings`] for `step` in a picture of `width` by
/// `height` pixels whose luminances are `luminance`, as
/// [`crate::multiscale::luminances`] gives them. A window near the
/// picture's edge holds only the pixels inside it.
pub(crate) fn surroundings(
    luminance: &[f32],
    width: usize,
    height: usize,
    step: &UnsharpMask,
) -> Vec<Surroundings> {
    if luminance.is_empty() || width == 0 || height == 0 {
        return Vec::new();
    }
    let blurred = gaussian_mean(luminance, width, height, f64::from(step.held().radius));
    let window = step.window();
    let squared: Vec<f32> = luminance.iter().map(|value| value * value).collect();
    let mean = crate::multiscale::box_mean(luminance, width, height, window);
    let mean_squared = crate::multiscale::box_mean(&squared, width, height, window);
    let low = window_extreme(luminance, width, height, window, f32::min);
    let high = window_extreme(luminance, width, height, window, f32::max);
    (0..luminance.len())
        .map(|at| Surroundings {
            blurred: blurred[at],
            mean: mean[at],
            mean_squared: mean_squared[at],
            low: low[at],
            high: high[at],
        })
        .collect()
}

/// The half-width of the Gaussian of `sigma` pixels: half the kernel
/// `seiza_imgproc` gives a float image, four standard deviations.
pub(crate) fn kernel_radius(sigma: f64) -> usize {
    seiza_imgproc::blur::auto_ksize_f32(sigma) / 2
}

/// Each row of `plane` blurred by `kernel`, the kernel cut at the row's
/// ends and its weights there made to sum to 1 again. Each sample is
/// summed afresh in 64 bits, in order, so it depends only on its window,
/// wherever its row starts.
fn rows_blurred(plane: &[f32], width: usize, kernel: &[f64]) -> Vec<f32> {
    use rayon::prelude::*;
    let half = kernel.len() / 2;
    let mut out = vec![0.0_f32; plane.len()];
    out.par_chunks_mut(width)
        .zip(plane.par_chunks(width))
        .for_each(|(out, row)| {
            for (x, value) in out.iter_mut().enumerate() {
                let low = x.saturating_sub(half);
                let high = (x + half).min(width - 1);
                let (mut sum, mut weight) = (0.0_f64, 0.0_f64);
                for at in low..=high {
                    let tap = kernel[at + half - x];
                    sum += tap * f64::from(row[at]);
                    weight += tap;
                }
                *value = (sum / weight) as f32;
            }
        });
    out
}

/// `plane` blurred by a Gaussian of `sigma` pixels, with the kernel
/// `seiza_imgproc` gives: across, then down.
pub(crate) fn gaussian_mean(plane: &[f32], width: usize, height: usize, sigma: f64) -> Vec<f32> {
    use crate::multiscale::transposed;
    let kernel = seiza_imgproc::blur::gaussian_kernel(2 * kernel_radius(sigma) + 1, sigma);
    let across = rows_blurred(plane, width, &kernel);
    let down = rows_blurred(&transposed(&across, width, height), height, &kernel);
    transposed(&down, height, width)
}

/// The Gaussian of `sigma` pixels around each pixel of a picture of `width`
/// by `height` pixels whose colors are `rgb`, of what `source` makes of
/// each color.
pub(crate) fn gaussian_colors(
    rgb: &[f32],
    width: usize,
    height: usize,
    sigma: f64,
    source: impl Fn([f32; 3]) -> [f32; 3],
) -> Vec<[f32; 3]> {
    if rgb.is_empty() || width == 0 || height == 0 {
        return Vec::new();
    }
    let pixels = rgb.as_chunks::<3>().0;
    let blurred: [Vec<f32>; 3] = std::array::from_fn(|channel| {
        let plane: Vec<f32> = pixels.iter().map(|pixel| source(*pixel)[channel]).collect();
        gaussian_mean(&plane, width, height, sigma)
    });
    (0..pixels.len())
        .map(|at| [blurred[0][at], blurred[1][at], blurred[2][at]])
        .collect()
}

/// The least or the greatest of `plane` over the square of `2 × radius +
/// 1` pixels around each pixel, the square cut at the plane's edges:
/// `pick` is `f32::min` or `f32::max`.
fn window_extreme(
    plane: &[f32],
    width: usize,
    height: usize,
    radius: usize,
    pick: fn(f32, f32) -> f32,
) -> Vec<f32> {
    use crate::multiscale::transposed;
    use rayon::prelude::*;
    let rows = |plane: &[f32], width: usize| -> Vec<f32> {
        let mut out = vec![0.0_f32; plane.len()];
        out.par_chunks_mut(width)
            .zip(plane.par_chunks(width))
            .for_each(|(out, row)| {
                for (x, value) in out.iter_mut().enumerate() {
                    let low = x.saturating_sub(radius);
                    let high = (x + radius).min(width - 1);
                    *value = row[low..=high].iter().copied().fold(row[x], pick);
                }
            });
        out
    };
    let across = rows(plane, width);
    let down = rows(&transposed(&across, width, height), height);
    transposed(&down, height, width)
}

impl UnsharpMask {
    /// The same settings with each held to its range. A setting that is
    /// not a number takes its default.
    pub fn held(self) -> Self {
        let hold = |value: f32, index: usize| {
            let (_, _, low, high) = CONTROLS[index];
            if value.is_finite() {
                value.clamp(low, high)
            } else {
                CONTROL_DEFAULTS[index]
            }
        };
        Self {
            amount: hold(self.amount, 0),
            radius: hold(self.radius, 1),
            threshold: hold(self.threshold, 2),
            masking: hold(self.masking, 3),
        }
    }

    /// `Ok` when each setting is a finite number within its range.
    pub fn checked(&self) -> Result<(), SettingOutOfRange> {
        let values = [self.amount, self.radius, self.threshold, self.masking];
        for (index, value) in values.into_iter().enumerate() {
            let (key, _, low, high) = CONTROLS[index];
            SettingOutOfRange::check(key, value, low, high)?;
        }
        Ok(())
    }

    /// Whether the step leaves every pixel as it is: an Amount of 0.
    pub fn is_identity(&self) -> bool {
        self.held().amount == 0.0
    }

    /// Whether the step reads each pixel's surroundings: whether it
    /// changes the picture at all.
    pub fn is_local(&self) -> bool {
        !self.is_identity()
    }

    /// The half-width, in pixels, of the window whose range limits the
    /// step and whose variance Masking reads: [`WINDOW_RADII`] times the
    /// Radius, and no less than [`crate::tone::DETAIL_RADIUS`].
    pub fn window(&self) -> usize {
        let wide = (WINDOW_RADII * self.held().radius).ceil() as usize;
        wide.max(crate::tone::DETAIL_RADIUS)
    }

    /// How far, in pixels, the step reads around a pixel: the wider of its
    /// Gaussian's half-width and its window's.
    pub fn reach(&self) -> usize {
        kernel_radius(f64::from(self.held().radius)).max(self.window())
    }

    /// The step as a render applies it.
    pub fn resolved(&self) -> ResolvedUnsharp {
        let held = self.held();
        let reach = held.masking * MASKING_REACH;
        ResolvedUnsharp {
            amount: held.amount,
            sigma: held.radius,
            threshold: held.threshold,
            edge: reach * reach,
        }
    }
}

/// An unsharp mask's settings held to their ranges, with Masking as the
/// variance it stands for.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ResolvedUnsharp {
    pub amount: f32,
    /// The Gaussian's standard deviation, in pixels.
    pub sigma: f32,
    pub threshold: f32,
    /// The variance of luminance, over the step's window, that gets half
    /// the step. 0 gives every window all of it.
    pub edge: f32,
}

impl ResolvedUnsharp {
    /// The sharpened luminance of a pixel whose luminance is `own`.
    /// `measured` is the luminance `around` was measured with at this
    /// pixel; it differs from `own` where a heal changed the pixel after
    /// the surroundings were measured.
    pub fn luminance(&self, own: f32, measured: f32, around: &Surroundings) -> f32 {
        let detail = measured - around.blurred;
        let cored = (detail.abs() - self.threshold).max(0.0).copysign(detail);
        let weight = if self.edge > 0.0 {
            let variance = (around.mean_squared - around.mean * around.mean).max(0.0);
            variance / (variance + self.edge)
        } else {
            1.0
        };
        let change = self.amount * weight * cored;
        if change == 0.0 {
            return own;
        }
        (own + change)
            .max(around.low.min(own))
            .min(around.high.max(own))
    }

    /// The step applied to one pixel, `color`, whose surroundings are
    /// `around`, measured with the luminance `measured` at this pixel.
    pub fn apply_around(
        &self,
        color: [f32; 3],
        measured: f32,
        around: &Surroundings,
        space: WorkingSpace,
    ) -> [f32; 3] {
        let own = space.luma(color);
        let target = self.luminance(own, measured, around);
        if target == own {
            return color;
        }
        if own > 1.0e-8 {
            let scale = target.max(0.0) / own;
            color.map(|channel| channel * scale)
        } else {
            let shift = target - own;
            color.map(|channel| channel + shift)
        }
    }

    /// The step's numbers as the GPU reads them: the amount, the
    /// threshold and the masking variance.
    pub fn packed(&self) -> [f32; 3] {
        [self.amount, self.threshold, self.edge]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::multiscale::luminances;
    use serde_json::json;

    const SRGB: WorkingSpace = WorkingSpace::Srgb;

    /// A gray picture of `width` by `height` with `value(x, y)` at each
    /// pixel.
    fn gray(width: usize, height: usize, value: impl Fn(usize, usize) -> f32) -> Vec<f32> {
        (0..width * height)
            .flat_map(|at| [value(at % width, at / width); 3])
            .collect()
    }

    /// `rgb` sharpened by `step`, as a render applies it to a whole
    /// picture.
    fn sharpened(rgb: &[f32], width: usize, height: usize, step: &UnsharpMask) -> Vec<f32> {
        let measured = luminances(rgb, SRGB);
        let around = surroundings(&measured, width, height, step);
        let resolved = step.resolved();
        rgb.as_chunks::<3>()
            .0
            .iter()
            .enumerate()
            .flat_map(|(at, pixel)| resolved.apply_around(*pixel, measured[at], &around[at], SRGB))
            .collect()
    }

    /// Noise of standard deviation about `sigma`, from a fixed sequence.
    fn noise_at(index: usize, sigma: f32) -> f32 {
        let mut state = (index as u64)
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let mut sum = 0.0;
        for _ in 0..12 {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            sum += (state >> 40) as f32 / (1u64 << 24) as f32;
        }
        (sum - 6.0) * sigma
    }

    fn step(amount: f32, radius: f32) -> UnsharpMask {
        UnsharpMask {
            amount,
            radius,
            ..UnsharpMask::default()
        }
    }

    #[test]
    fn settings_left_out_are_the_defaults_and_an_amount_of_zero_is_the_identity() {
        let read: UnsharpMask = serde_json::from_value(json!({})).unwrap();
        assert_eq!(read, UnsharpMask::default());
        assert_eq!(
            [read.amount, read.radius, read.threshold, read.masking],
            CONTROL_DEFAULTS
        );
        assert!(read.is_identity() && !read.is_local());
        let some: UnsharpMask = serde_json::from_value(json!({ "amount": 1.5 })).unwrap();
        assert_eq!((some.amount, some.radius), (1.5, 1.0));
        assert!(some.is_local());
        // At an amount of 0 a pixel is as it was, to the bit, whatever is
        // around it and whatever its sign.
        let (width, height) = (40, 30);
        let rgb: Vec<f32> = (0..width * height)
            .flat_map(|at| {
                let wave = (at as f32 * 0.37).sin();
                [wave, 0.5 + wave, 2.0 * wave * wave]
            })
            .collect();
        let off = UnsharpMask {
            amount: 0.0,
            radius: 3.0,
            threshold: 0.01,
            masking: 0.5,
        };
        assert_eq!(sharpened(&rgb, width, height, &off), rgb);
        for (low, default) in CONTROLS.iter().zip(CONTROL_DEFAULTS) {
            assert!(low.2 <= default && default <= low.3);
        }
    }

    #[test]
    fn the_gaussian_is_the_kernel_seiza_blurs_with() {
        let (width, height) = (64, 48);
        let plane: Vec<f32> = (0..width * height)
            .map(|at| ((at * 7919) % 101) as f32 / 100.0)
            .collect();
        for sigma in [0.5, 1.0, 2.5] {
            let ours = gaussian_mean(&plane, width, height, sigma);
            let theirs = seiza_imgproc::blur::gaussian_blur_f32(
                &plane,
                width,
                height,
                seiza_imgproc::blur::auto_ksize_f32(sigma),
                sigma,
                seiza_imgproc::BorderMode::Reflect,
            );
            // Away from the edges, where one reflects and the other cuts.
            let margin = kernel_radius(sigma);
            for y in margin..height - margin {
                for x in margin..width - margin {
                    let at = y * width + x;
                    assert!((ours[at] - theirs[at]).abs() < 2e-6, "{sigma} at {x},{y}");
                }
            }
        }
        // A flat plane stays flat to its edges, where the kernel is cut.
        let flat = gaussian_mean(&vec![0.3; width * height], width, height, 2.0);
        assert!(flat.iter().all(|value| (value - 0.3).abs() < 1e-7));
    }

    #[test]
    fn a_window_s_range_is_its_least_and_greatest() {
        let (width, height, radius) = (13, 7, 2);
        let plane: Vec<f32> = (0..width * height)
            .map(|at| ((at * 7919) % 101) as f32 / 100.0)
            .collect();
        let low = window_extreme(&plane, width, height, radius, f32::min);
        let high = window_extreme(&plane, width, height, radius, f32::max);
        for y in 0..height {
            for x in 0..width {
                let (mut least, mut greatest) = (f32::MAX, f32::MIN);
                for v in y.saturating_sub(radius)..=(y + radius).min(height - 1) {
                    for u in x.saturating_sub(radius)..=(x + radius).min(width - 1) {
                        least = least.min(plane[v * width + u]);
                        greatest = greatest.max(plane[v * width + u]);
                    }
                }
                assert_eq!(low[y * width + x], least);
                assert_eq!(high[y * width + x], greatest);
            }
        }
    }

    #[test]
    fn an_edge_grows_steeper_and_does_not_overshoot() {
        // A soft edge from 0.2 to 0.6 across the middle.
        let (width, height) = (64, 16);
        let level = |x: usize| 0.2 + 0.4 / (1.0 + (-(x as f32 - 31.5) / 1.5).exp());
        let rgb = gray(width, height, |x, _| level(x));
        let out = sharpened(&rgb, width, height, &step(2.0, 2.0));
        let row = |values: &[f32]| -> Vec<f32> {
            (0..width).map(|x| values[(8 * width + x) * 3]).collect()
        };
        let (before, after) = (row(&rgb), row(&out));
        let steepest = |row: &[f32]| {
            row.windows(2)
                .map(|pair| pair[1] - pair[0])
                .fold(0.0_f32, f32::max)
        };
        assert!(
            steepest(&after) > 1.5 * steepest(&before),
            "{} against {}",
            steepest(&after),
            steepest(&before)
        );
        // Still rising all the way, and within what the picture held.
        for pair in after.windows(2) {
            assert!(pair[1] >= pair[0] - 1e-6, "{pair:?}");
        }
        let (least, greatest) = (before[0], before[width - 1]);
        assert!(after.iter().all(|value| *value >= least - 1e-6));
        assert!(after.iter().all(|value| *value <= greatest + 1e-6));
        // More amount, steeper.
        let more = row(&sharpened(&rgb, width, height, &step(4.0, 2.0)));
        assert!(steepest(&more) > steepest(&after));
    }

    #[test]
    fn the_sky_beside_a_bright_star_does_not_go_dark() {
        // A star of 2.5, above SDR white, on a sky of 0.1.
        let (width, height) = (41, 41);
        let star = |x: usize, y: usize| {
            let r2 = (x as f32 - 20.0).powi(2) + (y as f32 - 20.0).powi(2);
            0.1 + 2.4 * (-r2 / 4.5).exp()
        };
        let rgb = gray(width, height, star);
        let out = sharpened(&rgb, width, height, &step(4.0, 1.5));
        let least = out.iter().copied().fold(f32::MAX, f32::min);
        let greatest = out.iter().copied().fold(f32::MIN, f32::max);
        assert!(least >= 0.1 - 1e-6, "no ring darker than the sky: {least}");
        assert!(
            (greatest - 2.5).abs() < 1e-5,
            "the peak stays above white and does not rise: {greatest}"
        );
        // The star's shoulder is brighter: its edge is steeper.
        let at = (20 * width + 21) * 3;
        assert!(out[at] > rgb[at], "{} against {}", out[at], rgb[at]);
        // Without the window's range the same step would ring.
        let measured = luminances(&rgb, SRGB);
        let around = surroundings(&measured, width, height, &step(4.0, 1.5));
        let unlimited = (0..width * height)
            .map(|at| measured[at] + 4.0 * (measured[at] - around[at].blurred))
            .fold(f32::MAX, f32::min);
        assert!(unlimited < 0.0, "{unlimited}");
    }

    #[test]
    fn threshold_leaves_small_differences_and_has_no_jump() {
        // A ripple of 0.01 on the left, a soft edge of 0.3 on the right.
        let (width, height) = (80, 12);
        let rgb = gray(width, height, |x, _| {
            if x < 40 {
                0.3 + 0.01 * (x as f32 * std::f32::consts::FRAC_PI_4).sin()
            } else {
                0.3 + 0.3 / (1.0 + (-(x as f32 - 60.0) / 0.6).exp())
            }
        });
        let with = UnsharpMask {
            threshold: 0.008,
            ..step(2.0, 1.0)
        };
        let out = sharpened(&rgb, width, height, &with);
        let changed =
            |x: usize, values: &[f32]| values[(6 * width + x) * 3] - rgb[(6 * width + x) * 3];
        for x in 8..32 {
            assert_eq!(changed(x, &out), 0.0, "the ripple at {x}");
        }
        assert!(changed(59, &out).abs() > 0.02, "the edge is sharpened");
        let without = sharpened(&rgb, width, height, &step(2.0, 1.0));
        assert!(changed(21, &without).abs() > 0.002);
        let with = UnsharpMask {
            threshold: 0.02,
            ..step(2.0, 1.0)
        };
        // The cored difference meets 0 at the threshold: no jump.
        let resolved = with.resolved();
        let around = Surroundings {
            blurred: 0.5,
            mean: 0.5,
            mean_squared: 0.25,
            low: 0.0,
            high: 1.0,
        };
        let just_over = resolved.luminance(0.52001, 0.52001, &around);
        assert!((just_over - 0.52001).abs() < 1e-4, "{just_over}");
        assert_eq!(resolved.luminance(0.519, 0.519, &around), 0.519);
        // Below the blur as above it.
        let under = resolved.luminance(0.45, 0.45, &around);
        assert!((under - (0.45 - 2.0 * 0.03)).abs() < 1e-6, "{under}");
    }

    #[test]
    fn masking_keeps_the_step_off_a_noisy_sky_and_on_an_edge() {
        // A noisy sky, with a bright bar down its right part.
        let (width, height) = (120, 40);
        let rgb = gray(width, height, |x, y| {
            let bar = if (90..100).contains(&x) { 0.5 } else { 0.0 };
            0.15 + bar + noise_at(y * width + x, 0.01)
        });
        let change = |masking: f32, columns: std::ops::Range<usize>| {
            let with = UnsharpMask {
                masking,
                ..step(2.0, 1.0)
            };
            let out = sharpened(&rgb, width, height, &with);
            let mut sum = 0.0;
            for x in columns.clone() {
                let at = (20 * width + x) * 3;
                sum += (out[at] - rgb[at]).abs();
            }
            sum / columns.len() as f32
        };
        let sky = 10..70;
        let edge = 88..102;
        assert!(
            change(0.5, sky.clone()) < 0.1 * change(0.0, sky.clone()),
            "the sky: {} against {}",
            change(0.5, sky.clone()),
            change(0.0, sky.clone())
        );
        assert!(
            change(0.5, edge.clone()) > 0.5 * change(0.0, edge.clone()),
            "the edge: {} against {}",
            change(0.5, edge.clone()),
            change(0.0, edge.clone())
        );
        // More masking, less of the sky.
        assert!(change(1.0, sky.clone()) < change(0.5, sky.clone()));
        assert!(change(0.2, sky.clone()) < change(0.0, sky));
    }

    #[test]
    fn a_pixel_keeps_its_color_and_its_sign() {
        let around = Surroundings {
            blurred: 0.3,
            mean: 0.3,
            mean_squared: 0.1,
            low: 0.0,
            high: 2.0,
        };
        let resolved = step(1.0, 1.0).resolved();
        // A colored pixel brighter than its surroundings: each channel
        // scaled alike, a negative channel with the others.
        let color = [0.8_f32, 0.4, -0.05];
        let own = SRGB.luma(color);
        let out = resolved.apply_around(color, own, &around, SRGB);
        let scale = out[0] / color[0];
        assert!(scale > 1.0);
        for channel in 0..3 {
            assert!((out[channel] - color[channel] * scale).abs() < 1e-6);
        }
        assert!(out[2] < 0.0);
        // A pixel darker than its surroundings stays at or above 0.
        let dark = [0.02_f32, 0.01, 0.03];
        let out = resolved.apply_around(dark, SRGB.luma(dark), &around, SRGB);
        assert!(out.iter().all(|channel| *channel >= 0.0), "{out:?}");
        // A pixel with no luminance has the difference added.
        let below = [-0.1_f32, -0.1, -0.1];
        let around = Surroundings {
            blurred: -0.2,
            mean: -0.15,
            mean_squared: 0.03,
            low: -0.3,
            high: 0.0,
        };
        let out = resolved.apply_around(below, -0.1, &around, SRGB);
        assert!((out[0] - 0.0).abs() < 1e-6 && out[0] == out[1] && out[1] == out[2]);
        // An uncovered pixel stays uncovered.
        let out = resolved.apply_around([f32::NAN; 3], 0.0, &around, SRGB);
        assert!(out.iter().all(|channel| channel.is_nan()));
    }

    #[test]
    fn settings_out_of_range_are_held_and_named() {
        let step = UnsharpMask {
            amount: 9.0,
            radius: 0.0,
            threshold: f32::NAN,
            masking: -1.0,
        };
        assert_eq!(
            step.held(),
            UnsharpMask {
                amount: MAX_AMOUNT,
                radius: MIN_RADIUS,
                threshold: 0.0,
                masking: 0.0
            }
        );
        assert_eq!(
            step.checked().unwrap_err().to_string(),
            "amount is 9, outside 0 to 4"
        );
        let error = UnsharpMask {
            radius: 30.0,
            ..UnsharpMask::default()
        }
        .checked()
        .unwrap_err();
        assert_eq!(error.to_string(), "radius is 30, outside 0.5 to 8");
        assert!(UnsharpMask::default().checked().is_ok());
    }

    #[test]
    fn the_window_and_the_reach_follow_the_radius() {
        assert_eq!(step(1.0, 0.5).window(), crate::tone::DETAIL_RADIUS);
        assert_eq!(step(1.0, 1.0).window(), 3);
        assert_eq!(step(1.0, 2.2).window(), 5);
        assert_eq!(step(1.0, 8.0).window(), 16);
        // Four standard deviations of the Gaussian.
        assert_eq!(step(1.0, 1.0).reach(), 4);
        assert_eq!(step(1.0, 8.0).reach(), 32);
        assert_eq!(step(1.0, 0.5).reach(), 3);
    }
}
