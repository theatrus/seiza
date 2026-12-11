//! Color noise reduction: each pixel's color drawn toward the color of its
//! surroundings, with its brightness kept. Amount, Radius and Protect
//! above.
//!
//! A sky stretched hard is speckled with red, green and blue, which the
//! eye takes for noise long before it sees grain. Smoothing the color and
//! not the brightness takes the speckle out and keeps the grain, so the
//! sky does not look painted.
//!
//! # The step
//!
//! With `c` a pixel's red, green and blue, and `Y` its luminance:
//!
//! ```text
//! around = blur(clamp(c, 0, 1))           a Gaussian of Radius pixels
//! smooth = around × Y(c) / Y(around)
//! c'     = c + share × (smooth − c)
//! ```
//!
//! `share` is the Amount, less:
//!
//! - where the surroundings are brighter than **Protect above**, over
//!   [`PROTECT_RAMP`]: what is bright has color of its own.
//! - where the pixel is far brighter or darker than its surroundings, as
//!   [`EDGE`] counts it: a star keeps its color, and gives the sky beside
//!   it none.
//!
//! # Above white and below 0
//!
//! A value above SDR white counts as white in the surroundings, so a star
//! in the headroom colors nothing. A channel is not raised above SDR white,
//! or above the pixel's brightest channel where that is brighter. A pixel
//! with no light is left as it is.
//!
//! # Tiles and zoom
//!
//! The step reads each pixel's surroundings as [`crate::glow`] does, and is
//! the same in any tiling, on any number of threads and at any zoom for the
//! same reasons.

use crate::picture::SettingOutOfRange;
use crate::space::WorkingSpace;
use serde::{Deserialize, Serialize};

/// The settings of a Color noise reduction step. An Amount of 0 leaves the
/// picture as it is; a setting left out of its serialized form is at its
/// default.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ColorNoise {
    /// How far a pixel's color is drawn toward its surroundings', from 0 to
    /// 1.
    pub amount: f32,
    /// The Gaussian's standard deviation, in the picture's pixels, from
    /// [`MIN_RADIUS`] to [`MAX_RADIUS`].
    pub radius: f32,
    /// The luminance of the surroundings above which a pixel keeps its
    /// color, in the picture's values, from 0 to 1. At 1 only what is
    /// above SDR white is kept.
    pub protect_above: f32,
}

impl Default for ColorNoise {
    fn default() -> Self {
        Self {
            amount: CONTROL_DEFAULTS[0],
            radius: CONTROL_DEFAULTS[1],
            protect_above: CONTROL_DEFAULTS[2],
        }
    }
}

/// The least Radius, in pixels.
pub const MIN_RADIUS: f32 = 1.0;
/// The greatest Radius, in pixels.
pub const MAX_RADIUS: f32 = 32.0;
/// The range of luminance above Protect above over which the step ends.
pub const PROTECT_RAMP: f32 = 0.15;
/// How far a pixel's luminance is from its surroundings', as a share of
/// them, for the step to fall to about a third.
pub const EDGE: f32 = 0.6;
/// The luminance added to the surroundings before that share is taken, so
/// the grain of a black sky is not all edges.
pub const EDGE_FLOOR: f32 = 0.02;

/// Each control: its field name, its label, and its range.
pub const CONTROLS: [(&str, &str, f32, f32); 3] = [
    ("amount", "Amount", 0.0, 1.0),
    ("radius", "Radius", MIN_RADIUS, MAX_RADIUS),
    ("protect_above", "Protect above", 0.0, 1.0),
];
/// Each control's value in a step left as it is made, in the order of
/// [`CONTROLS`].
pub const CONTROL_DEFAULTS: [f32; 3] = [0.7, 4.0, 0.5];
/// The smallest change of each control a slider makes, in the order of
/// [`CONTROLS`].
pub const CONTROL_STEPS: [f32; 3] = [0.01, 0.5, 0.01];

impl ColorNoise {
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
            protect_above: hold(self.protect_above, 2),
        }
    }

    /// `Ok` when each setting is a finite number within its range.
    pub fn checked(&self) -> Result<(), SettingOutOfRange> {
        let values = [self.amount, self.radius, self.protect_above];
        for (index, value) in values.into_iter().enumerate() {
            let (key, _, low, high) = CONTROLS[index];
            SettingOutOfRange::check(key, value, low, high)?;
        }
        Ok(())
    }

    /// Whether the step reads each pixel's surroundings: whether it
    /// changes the picture at all.
    pub fn is_local(&self) -> bool {
        self.held().amount > 0.0
    }

    /// How far, in pixels, the step reads around a pixel: its Gaussian's
    /// half-width.
    pub fn reach(&self) -> usize {
        crate::sharpen::kernel_radius(f64::from(self.held().radius))
    }

    /// The step as a render applies it.
    pub fn resolved(&self) -> ResolvedColorNoise {
        let held = self.held();
        ResolvedColorNoise {
            amount: held.amount,
            sigma: held.radius,
            protect_above: held.protect_above,
        }
    }
}

/// A Color noise reduction step's settings held to their ranges.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ResolvedColorNoise {
    pub amount: f32,
    /// The Gaussian's standard deviation, in pixels.
    pub sigma: f32,
    pub protect_above: f32,
}

impl ResolvedColorNoise {
    /// What a pixel of `color` gives its surroundings, before the blur:
    /// itself from 0 to 1, or nothing where a channel is not a number.
    pub fn source(color: [f32; 3]) -> [f32; 3] {
        if !color.iter().all(|channel| channel.is_finite()) {
            return [0.0; 3];
        }
        color.map(|channel| channel.clamp(0.0, 1.0))
    }

    /// The step applied to one pixel, `color`, whose surroundings' blurred
    /// color is `around`. A pixel that is not covered stays so.
    pub fn apply_around(&self, color: [f32; 3], around: [f32; 3], space: WorkingSpace) -> [f32; 3] {
        if !color.iter().all(|channel| channel.is_finite()) {
            return color;
        }
        let (own, near) = (space.luma(color), space.luma(around));
        if own <= 1.0e-5 || near <= 1.0e-5 {
            return color;
        }
        let past = ((near - self.protect_above) / PROTECT_RAMP).clamp(0.0, 1.0);
        let apart = (own - near) / (EDGE * (near + EDGE_FLOOR));
        let share =
            self.amount * (1.0 - past * past * (3.0 - 2.0 * past)) * (-(apart * apart)).exp();
        let limit = color[0].max(color[1]).max(color[2]).max(1.0);
        let scale = own / near;
        std::array::from_fn(|channel| {
            let smooth = (around[channel] * scale).min(limit);
            color[channel] + share * (smooth - color[channel])
        })
    }

    /// The step's numbers as the GPU reads them: the amount, then Protect
    /// above.
    pub fn packed(&self) -> [f32; 2] {
        [self.amount, self.protect_above]
    }
}

/// The blurred color around each pixel for `step`, in a picture of `width`
/// by `height` pixels whose colors are `rgb`. The Gaussian near the
/// picture's edge holds only the pixels inside it.
pub(crate) fn surroundings(
    rgb: &[f32],
    width: usize,
    height: usize,
    step: &ColorNoise,
) -> Vec<[f32; 3]> {
    crate::sharpen::gaussian_colors(
        rgb,
        width,
        height,
        f64::from(step.resolved().sigma),
        ResolvedColorNoise::source,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    const SRGB: WorkingSpace = WorkingSpace::Srgb;

    fn through(rgb: &[f32], width: usize, step: &ColorNoise) -> Vec<[f32; 3]> {
        let around = surroundings(rgb, width, rgb.len() / 3 / width, step);
        let resolved = step.resolved();
        rgb.as_chunks::<3>()
            .0
            .iter()
            .zip(around)
            .map(|(pixel, around)| resolved.apply_around(*pixel, around, SRGB))
            .collect()
    }

    /// A speckled gray sky of 64 by 64.
    fn sky() -> Vec<f32> {
        (0..64 * 64 * 3)
            .map(|at| {
                let noise = ((at as f32 * 12.9898).sin() * 43_758.547).fract();
                0.15 + 0.04 * noise
            })
            .collect()
    }

    /// How far, on average, a pixel's channels are from its luminance.
    fn speckle(pixels: &[[f32; 3]]) -> f32 {
        pixels
            .iter()
            .map(|pixel| {
                let own = SRGB.luma(*pixel);
                pixel
                    .iter()
                    .map(|channel| (channel - own).abs())
                    .sum::<f32>()
            })
            .sum::<f32>()
            / pixels.len() as f32
    }

    #[test]
    fn a_sky_loses_its_colored_speckle_and_keeps_its_grain() {
        let rgb = sky();
        let before: Vec<[f32; 3]> = rgb.as_chunks::<3>().0.to_vec();
        let step = ColorNoise {
            amount: 1.0,
            ..ColorNoise::default()
        };
        let after = through(&rgb, 64, &step);
        assert!(speckle(&after) < 0.3 * speckle(&before));
        for (before, after) in before.iter().zip(&after) {
            assert!((SRGB.luma(*before) - SRGB.luma(*after)).abs() < 1e-5);
        }
        let off = ColorNoise {
            amount: 0.0,
            ..step
        };
        assert!(!off.is_local());
        assert_eq!(through(&rgb, 64, &off), before);
    }

    #[test]
    fn a_star_keeps_its_color_and_gives_the_sky_none() {
        let mut rgb = sky();
        for y in 30..34 {
            for x in 30..34 {
                rgb[(y * 64 + x) * 3..][..3].copy_from_slice(&[0.9, 0.5, 0.3]);
            }
        }
        let step = ColorNoise {
            amount: 1.0,
            protect_above: 1.0,
            ..ColorNoise::default()
        };
        let after = through(&rgb, 64, &step);
        let star = after[32 * 64 + 32];
        assert!(
            (star[0] - 0.9).abs() < 0.05 && (star[2] - 0.3).abs() < 0.05,
            "{star:?}"
        );
        let beside = after[32 * 64 + 37];
        assert!(beside[0] / beside[2] < 1.35, "{beside:?}");
    }

    #[test]
    fn what_is_brighter_than_protect_above_keeps_its_color() {
        let rgb: Vec<f32> = sky().iter().map(|value| value + 0.6).collect();
        let before: Vec<[f32; 3]> = rgb.as_chunks::<3>().0.to_vec();
        let mut step = ColorNoise {
            amount: 1.0,
            protect_above: 0.5,
            ..ColorNoise::default()
        };
        assert_eq!(through(&rgb, 64, &step), before);
        step.protect_above = 1.0;
        assert!(speckle(&through(&rgb, 64, &step)) < 0.3 * speckle(&before));
    }

    #[test]
    fn settings_are_held_and_checked() {
        let read: ColorNoise = serde_json::from_str("{}").unwrap();
        assert_eq!(read, ColorNoise::default());
        assert!(read.checked().is_ok());
        let wild = ColorNoise {
            amount: 9.0,
            radius: f32::NAN,
            protect_above: -1.0,
        };
        assert!(wild.checked().is_err());
        let held = wild.held();
        assert_eq!(
            (held.amount, held.radius, held.protect_above),
            (1.0, 4.0, 0.0)
        );
        // A pixel not covered, and one with no light, stay as they are.
        let step = read.resolved();
        let empty = step.apply_around([f32::NAN; 3], [0.5; 3], SRGB);
        assert!(empty.iter().all(|channel| channel.is_nan()));
        assert_eq!(step.apply_around([0.0; 3], [0.5; 3], SRGB), [0.0; 3]);
    }
}
