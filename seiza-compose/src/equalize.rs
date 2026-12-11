//! Local histogram equalization: contrast raised within a window around
//! each pixel, up to a limit. Amount, Contrast limit and Radius.
//!
//! A bright core or a dust lane may use a small part of the picture's
//! range, so what is in it looks flat. Equalizing the histogram of the
//! window around each pixel gives each part of the picture more of the
//! range, and shows structure there.
//!
//! # The step
//!
//! The window is a square of Radius pixels either side. Its luminances are
//! counted in [`BINS`] bins evenly spaced from black to white, each pixel
//! shared between the two bins it lies between. The counts, as a density,
//! are cut at the **Contrast limit**, and what is cut off is spread over
//! every bin: a limit of 2 raises contrast to at most twice what it was. The
//! running sum of the density is a curve, which takes the pixel's
//! luminance to its new one.
//!
//! A window's own curve would also lift a dark window to middle gray: the
//! sky would turn to haze. The curve's mean over the window is therefore
//! taken back to the window's mean, so the step changes contrast within
//! the window and not how bright the window is.
//!
//! A pixel made darker goes toward black and never reaches it, and one made
//! brighter goes toward SDR white. Red, green and blue are scaled alike, so
//! a pixel keeps its color. A luminance above SDR white counts as white and
//! is left as it is.
//!
//! # Tiles and zoom
//!
//! The counts are means over the window of eight planes, taken as
//! [`crate::multiscale`] takes its means, so the step is the same in any
//! tiling and on any number of threads. The GPU draws the same counts, in
//! two layers of its local textures.

use crate::picture::SettingOutOfRange;
use crate::space::WorkingSpace;
use serde::{Deserialize, Serialize};

/// The bins of a window's histogram.
pub const BINS: usize = 8;
/// How many times the cut of a histogram is worked out, each time closer
/// to the one that leaves no bin above the Contrast limit.
const CUTS: usize = 8;
/// The least Radius, in pixels.
pub const MIN_RADIUS: f32 = 8.0;
/// The greatest Radius, in pixels: the widest window the GPU draws.
pub const MAX_RADIUS: f32 = 256.0;
/// The greatest Contrast limit.
pub const MAX_LIMIT: f32 = 4.0;

/// The settings of a Local histogram equalization step. An Amount of 0, or
/// a Contrast limit of 1, leaves the picture as it is; a setting left out
/// of its serialized form is at its default.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct LocalEqualization {
    /// How much of the change is made, from 0 to 1.
    pub amount: f32,
    /// How much contrast may be raised, from 1 to [`MAX_LIMIT`].
    pub limit: f32,
    /// The half-width of the window, in the picture's pixels, from
    /// [`MIN_RADIUS`] to [`MAX_RADIUS`].
    pub radius: f32,
}

impl Default for LocalEqualization {
    fn default() -> Self {
        Self {
            amount: CONTROL_DEFAULTS[0],
            limit: CONTROL_DEFAULTS[1],
            radius: CONTROL_DEFAULTS[2],
        }
    }
}

/// Each control: its field name, its label, and its range.
pub const CONTROLS: [(&str, &str, f32, f32); 3] = [
    ("amount", "Amount", 0.0, 1.0),
    ("limit", "Contrast limit", 1.0, MAX_LIMIT),
    ("radius", "Radius", MIN_RADIUS, MAX_RADIUS),
];
/// Each control's value in a step left as it is made, in the order of
/// [`CONTROLS`].
pub const CONTROL_DEFAULTS: [f32; 3] = [0.5, 2.0, 128.0];
/// The smallest change of each control a slider makes, in the order of
/// [`CONTROLS`].
pub const CONTROL_STEPS: [f32; 3] = [0.01, 0.05, 1.0];

/// The histogram of a window: the share of its pixels in each bin.
pub type Histogram = [f32; BINS];

impl LocalEqualization {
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
            limit: hold(self.limit, 1),
            radius: hold(self.radius, 2),
        }
    }

    /// `Ok` when each setting is a finite number within its range.
    pub fn checked(&self) -> Result<(), SettingOutOfRange> {
        let values = [self.amount, self.limit, self.radius];
        for (index, value) in values.into_iter().enumerate() {
            let (key, _, low, high) = CONTROLS[index];
            SettingOutOfRange::check(key, value, low, high)?;
        }
        Ok(())
    }

    /// Whether the step reads each pixel's surroundings: whether it
    /// changes the picture at all.
    pub fn is_local(&self) -> bool {
        let held = self.held();
        held.amount > 0.0 && held.limit > 1.0
    }

    /// The half-width of the window, in pixels: how far the step reads
    /// around a pixel.
    pub fn window(&self) -> usize {
        self.held().radius.round() as usize
    }

    /// The step as a render applies it.
    pub fn resolved(&self) -> ResolvedEqualization {
        let held = self.held();
        ResolvedEqualization {
            amount: held.amount,
            limit: held.limit,
        }
    }
}

/// A Local histogram equalization step's settings held to their ranges.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ResolvedEqualization {
    pub amount: f32,
    pub limit: f32,
}

/// The share of a pixel of this `luminance` in each bin: all of it in one,
/// or split between two.
fn bins_of(luminance: f32) -> Histogram {
    let along = luminance.clamp(0.0, 1.0) * (BINS - 1) as f32;
    std::array::from_fn(|bin| (1.0 - (along - bin as f32).abs()).max(0.0))
}

impl ResolvedEqualization {
    /// The new luminance of a pixel whose luminance is `own`, in a window
    /// with this `histogram`.
    pub fn luminance(&self, own: f32, histogram: &Histogram) -> f32 {
        if own <= 0.0 || own >= 1.0 {
            return own;
        }
        let width = 1.0 / (BINS - 1) as f32;
        // The density in each bin, cut at the limit. The first and the last
        // bin are half as wide as the others.
        let widths: [f32; BINS] = std::array::from_fn(|bin| {
            if bin == 0 || bin == BINS - 1 {
                0.5 * width
            } else {
                width
            }
        });
        let counted: [f32; BINS] = std::array::from_fn(|bin| histogram[bin] / widths[bin]);
        // What is cut off is spread over every bin, which raises the ones
        // cut as well: the cut is lowered until they end at the limit.
        let mut cut = self.limit;
        let mut spread = 0.0;
        for _ in 0..CUTS {
            let kept: f32 = (0..BINS)
                .map(|bin| counted[bin].min(cut) * widths[bin])
                .sum();
            spread = 1.0 - kept;
            cut = (self.limit - spread).max(0.0);
        }
        let density = counted.map(|value| value.min(cut) + spread);
        // Its running sum at each bin, and the window's mean before and
        // after the curve.
        let mut sums = [0.0_f32; BINS];
        for bin in 1..BINS {
            sums[bin] = sums[bin - 1] + 0.5 * width * (density[bin - 1] + density[bin]);
        }
        let mut shift = 0.0;
        for bin in 0..BINS {
            shift += histogram[bin] * (bin as f32 * width - sums[bin]);
        }
        let along = own * (BINS - 1) as f32;
        let first = (along as usize).min(BINS - 2);
        let part = along - first as f32;
        let curved = sums[first]
            + width
                * (density[first] * part
                    + 0.5 * (density[first + 1] - density[first]) * part * part);
        let change = self.amount * (curved + shift - own);
        // Toward black or white, and never past it.
        if change < 0.0 {
            own * (change / own).exp()
        } else {
            let room = 1.0 - own;
            own + room * (1.0 - (-change / room).exp())
        }
    }

    /// The step applied to one pixel, `color`, in a window with this
    /// `histogram`. A pixel that is not covered stays so.
    pub fn apply_around(
        &self,
        color: [f32; 3],
        histogram: &Histogram,
        space: WorkingSpace,
    ) -> [f32; 3] {
        if !color.iter().all(|channel| channel.is_finite()) {
            return color;
        }
        let own = space.luma(color);
        if own <= 1.0e-6 {
            return color;
        }
        let brightest = color[0].max(color[1]).max(color[2]);
        let limit = brightest.max(1.0);
        let mut scale = self.luminance(own, histogram) / own;
        if brightest * scale > limit {
            scale = limit / brightest;
        }
        color.map(|channel| channel * scale)
    }

    /// The step's numbers as the GPU reads them: the amount and the
    /// contrast limit.
    pub fn packed(&self) -> [f32; 2] {
        [self.amount, self.limit]
    }
}

/// The histogram of the window around each pixel for `step`, in a picture
/// of `width` by `height` pixels whose luminances are `luminance`. A window
/// near the picture's edge holds only the pixels inside it.
pub(crate) fn histograms(
    luminance: &[f32],
    width: usize,
    height: usize,
    step: &LocalEqualization,
) -> Vec<Histogram> {
    let radius = step.window();
    let mut out = vec![[0.0_f32; BINS]; luminance.len()];
    for bin in 0..BINS {
        let plane: Vec<f32> = luminance.iter().map(|value| bins_of(*value)[bin]).collect();
        let means = crate::multiscale::box_mean(&plane, width, height, radius);
        for (histogram, mean) in out.iter_mut().zip(means) {
            histogram[bin] = mean;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    const SRGB: WorkingSpace = WorkingSpace::Srgb;

    fn through(
        step: &LocalEqualization,
        width: usize,
        height: usize,
        value: impl Fn(usize, usize) -> f32,
    ) -> (Vec<f32>, Vec<f32>) {
        let before: Vec<f32> = (0..width * height)
            .map(|at| value(at % width, at / width))
            .collect();
        let around = histograms(&before, width, height, step);
        let resolved = step.resolved();
        let after = before
            .iter()
            .zip(&around)
            .map(|(value, around)| resolved.apply_around([*value; 3], around, SRGB)[0])
            .collect();
        (before, after)
    }

    fn mean(values: &[f32]) -> f32 {
        values.iter().sum::<f32>() / values.len() as f32
    }

    fn spread(values: &[f32]) -> f32 {
        let middle = mean(values);
        (values
            .iter()
            .map(|value| (value - middle).powi(2))
            .sum::<f32>()
            / values.len() as f32)
            .sqrt()
    }

    #[test]
    fn contrast_rises_up_to_the_limit_and_the_window_keeps_its_brightness() {
        let wave = |level: f32| {
            move |x: usize, y: usize| {
                level + 0.03 * ((x as f32 * 0.4).sin() + (y as f32 * 0.4).cos())
            }
        };
        for level in [0.15, 0.5, 0.85] {
            let mut last = 1.0;
            for limit in [1.5, 2.0, 3.0] {
                let step = LocalEqualization {
                    amount: 1.0,
                    limit,
                    radius: 24.0,
                };
                let (before, after) = through(&step, 96, 96, wave(level));
                let raised = spread(&after) / spread(&before);
                assert!(
                    raised > last && raised < limit + 0.01,
                    "{level} {limit}: {raised}"
                );
                last = raised;
                assert!(
                    (mean(&after) - mean(&before)).abs() < 0.02,
                    "{level} {limit}"
                );
            }
        }
    }

    #[test]
    fn a_limit_of_one_or_an_amount_of_zero_changes_nothing() {
        let value = |x: usize, y: usize| 0.2 + 0.005 * ((x * 7 + y * 3) % 40) as f32;
        let at_one = LocalEqualization {
            amount: 1.0,
            limit: 1.0,
            radius: 16.0,
        };
        assert!(!at_one.is_local());
        let (before, after) = through(&at_one, 64, 48, value);
        for (before, after) in before.iter().zip(&after) {
            assert!((before - after).abs() < 1e-3, "{before} {after}");
        }
        let off = LocalEqualization {
            amount: 0.0,
            limit: 3.0,
            radius: 16.0,
        };
        assert!(!off.is_local());
        let (before, after) = through(&off, 64, 48, value);
        for (before, after) in before.iter().zip(&after) {
            assert!((before - after).abs() < 1e-6, "{before} {after}");
        }
    }

    #[test]
    fn a_curve_never_turns_back_and_stays_between_black_and_white() {
        let step = ResolvedEqualization {
            amount: 1.0,
            limit: MAX_LIMIT,
        };
        for histogram in [
            bins_of(0.0),
            bins_of(0.13),
            bins_of(1.0),
            [0.4, 0.0, 0.0, 0.0, 0.0, 0.0, 0.1, 0.5],
            [0.125; BINS],
        ] {
            let mut last = 0.0;
            for at in 1..1000 {
                let value = step.luminance(at as f32 / 1000.0, &histogram);
                assert!(value >= last - 1e-6 && value <= 1.0, "{histogram:?} {at}");
                last = value;
            }
            // Outside that range a pixel is left as it is.
            assert_eq!(step.luminance(1.5, &histogram), 1.5);
            assert_eq!(step.luminance(-0.1, &histogram), -0.1);
        }
        // A color stays itself, and a pixel not covered stays so.
        let after = step.apply_around([0.4, 0.2, 0.1], &bins_of(0.25), SRGB);
        assert!((after[0] / after[1] - 2.0).abs() < 1e-5, "{after:?}");
        assert!(step.apply_around([f32::NAN; 3], &bins_of(0.2), SRGB)[0].is_nan());
    }

    #[test]
    fn settings_are_held_and_checked() {
        let read: LocalEqualization = serde_json::from_str("{}").unwrap();
        assert_eq!(read, LocalEqualization::default());
        assert!(read.checked().is_ok() && read.is_local());
        let wild = LocalEqualization {
            amount: f32::NAN,
            limit: 99.0,
            radius: 1.0,
        };
        assert!(wild.checked().is_err());
        let held = wild.held();
        assert_eq!((held.amount, held.limit, held.radius), (0.5, 4.0, 8.0));
        assert!((bins_of(0.3).iter().sum::<f32>() - 1.0).abs() < 1e-6);
    }
}
