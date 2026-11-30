//! White balance for a finished picture: Temperature and Tint.
//!
//! The step multiplies the light of red, green and blue by one gain each,
//! as a camera's white balance does. A picture's values are encoded on the
//! extended sRGB curve, so the step decodes a value to light, multiplies it
//! and encodes it again. The gains depend only on the two settings and the
//! picture's working space, never on the pixel.
//!
//! # The gains
//!
//! Each setting moves the gains by a number of stops. With `T` the
//! Temperature and `t` the Tint, each from -1 to 1:
//!
//! ```text
//! red   = T × TEMPERATURE_STOPS / 2 + t × TINT_STOPS / 3
//! green =                           − t × TINT_STOPS × 2 / 3
//! blue  = −T × TEMPERATURE_STOPS / 2 + t × TINT_STOPS / 3
//! ```
//!
//! A positive Temperature warms the picture: red rises against blue by
//! `T × TEMPERATURE_STOPS` stops. A positive Tint moves it toward magenta:
//! red and blue rise against green by `t × TINT_STOPS` stops. Then one
//! number is taken from all three, the mean of the three weighted by the
//! working space's luminance weights, and each gain is 2 to the power of
//! what is left.
//!
//! # What stays the same
//!
//! Taking the weighted mean away makes the gains' weighted geometric mean
//! 1: the luminance-weighted mean of the three channels' changes, in
//! stops, is 0. That is the convention this step keeps a neutral gray's
//! luminance by. It is chosen because it makes the opposite settings the
//! exact inverse: the gains of `(-T, -t)` are the reciprocals of the gains
//! of `(T, t)`. Gains scaled so that a gray's linear luminance is exactly
//! unchanged cannot have that property, since the weighted sum of three
//! unequal gains and the weighted sum of their reciprocals cannot both
//! equal 1. With this convention a gray's linear luminance rises a little
//! as the gains spread: by under 1.5% at a third of either control's range,
//! and by 4% (Temperature) to 13% (Tint toward magenta) at a control's
//! end in sRGB.
//!
//! The step is the identity at 0 and 0, where a render leaves each pixel
//! as it is to the bit. Each channel's map is strictly increasing. Nothing
//! is clipped: a value above SDR white is scaled as the values beneath it,
//! and a negative value is mapped as its positive twin and keeps its sign,
//! on the CPU and on the GPU alike.
//!
//! # Beside color calibration
//!
//! [`crate::calibrate_color`] measures stars in linear channel stacks
//! against their Gaia colors and gives each channel a gain and an offset
//! before any stretch: it makes the picture's colors true to the sky, and
//! needs a plate solution and a catalog. This step is a correction by eye
//! of a picture that is already stretched: for a picture with no
//! calibration (narrowband, or a stack with no solution), for a cast a
//! stretch or a later step left, or for taste. A stretch is not linear, so
//! a gain after it does not undo a miscalibration before it at every
//! brightness: calibrate the linear data when it can be calibrated, and
//! use this step for what remains.

use crate::picture::SettingOutOfRange;
use crate::space::{WorkingSpace, signed_decode, signed_encode};
use serde::{Deserialize, Serialize};

/// The settings of a white balance step. Both at 0 leave the picture as it
/// is; a setting left out of its serialized form is 0.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct WhiteBalance {
    /// From -1, bluer, to 1, yellower.
    pub temperature: f32,
    /// From -1, greener, to 1, more magenta.
    pub tint: f32,
}

/// Each control: its field name, its label, and its range.
/// [`WhiteBalance::held`] keeps a value within its range.
pub const CONTROLS: [(&str, &str, f32, f32); 2] = [
    ("temperature", "Temperature", -1.0, 1.0),
    ("tint", "Tint", -1.0, 1.0),
];
/// Each control's value in a step left as it is made, in the order of
/// [`CONTROLS`].
pub const CONTROL_DEFAULTS: [f32; 2] = [0.0, 0.0];
/// The smallest change of each control a slider makes, in the order of
/// [`CONTROLS`].
pub const CONTROL_STEPS: [f32; 2] = [0.01, 0.01];

/// How many stops Temperature at 1 raises red against blue.
pub const TEMPERATURE_STOPS: f32 = 1.5;
/// How many stops Tint at 1 raises red and blue against green.
pub const TINT_STOPS: f32 = 1.5;

impl WhiteBalance {
    /// The same settings with each held to its range. A setting that is
    /// not a number is 0.
    pub fn held(self) -> Self {
        let hold = |value: f32, index: usize| {
            let (_, _, low, high) = CONTROLS[index];
            if value.is_finite() {
                value.clamp(low, high)
            } else {
                0.0
            }
        };
        Self {
            temperature: hold(self.temperature, 0),
            tint: hold(self.tint, 1),
        }
    }

    /// `Ok` when each setting is a finite number within its range.
    pub fn checked(&self) -> Result<(), SettingOutOfRange> {
        for (index, value) in [self.temperature, self.tint].into_iter().enumerate() {
            let (key, _, low, high) = CONTROLS[index];
            SettingOutOfRange::check(key, value, low, high)?;
        }
        Ok(())
    }

    /// Whether the step leaves every pixel as it is: both settings at 0.
    pub fn is_identity(&self) -> bool {
        let held = self.held();
        held.temperature == 0.0 && held.tint == 0.0
    }

    /// The gains of the light of red, green and blue in `space`.
    pub fn gains(&self, space: WorkingSpace) -> [f32; 3] {
        let held = self.held();
        let warm = f64::from(held.temperature) * f64::from(TEMPERATURE_STOPS) / 2.0;
        let magenta = f64::from(held.tint) * f64::from(TINT_STOPS) / 3.0;
        let stops = [warm + magenta, -2.0 * magenta, magenta - warm];
        let weights = space.luma_weights().map(f64::from);
        let total: f64 = weights.iter().sum();
        let mean = (0..3).map(|at| weights[at] * stops[at]).sum::<f64>() / total;
        stops.map(|stops| (stops - mean).exp2() as f32)
    }

    /// The step applied to one pixel of a picture in `space`.
    pub fn apply(&self, color: [f32; 3], space: WorkingSpace) -> [f32; 3] {
        if self.is_identity() {
            return color;
        }
        apply_gains(color, self.gains(space))
    }

    /// The settings that make `color`, a pixel of a picture, neutral: red,
    /// green and blue equal, in any working space. A host gives it the mean color
    /// of an area a person picks as gray, such as a patch of sky
    /// background.
    ///
    /// `None` when a channel is not above 0, since no gain makes such a
    /// color gray. The answer is not held to the controls' ranges: a color
    /// further from gray than the controls reach gives settings outside
    /// them, which [`Self::held`] and a render bring back to the nearest
    /// they can do. [`Self::checked`] tells the two cases apart.
    pub fn neutralizing(color: [f32; 3]) -> Option<Self> {
        if color
            .iter()
            .any(|value| !value.is_finite() || *value <= 0.0)
        {
            return None;
        }
        let [red, green, blue] = color.map(|value| f64::from(signed_decode(value)).log2());
        // The gains are equal up to one factor for all three, which the
        // working space sets and the color's neutrality does not depend
        // on: red against blue gives the Temperature, and green against
        // the two gives the Tint.
        Some(Self {
            temperature: ((blue - red) / f64::from(TEMPERATURE_STOPS)) as f32,
            tint: ((green - (red + blue) / 2.0) / f64::from(TINT_STOPS)) as f32,
        })
    }
}

/// `color` with the light of its channels multiplied by `gains`. A
/// negative value is mapped as its positive twin and keeps its sign.
pub(crate) fn apply_gains(color: [f32; 3], gains: [f32; 3]) -> [f32; 3] {
    std::array::from_fn(|channel| signed_encode(gains[channel] * signed_decode(color[channel])))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    const SPACES: [WorkingSpace; 3] = [
        WorkingSpace::Srgb,
        WorkingSpace::DisplayP3,
        WorkingSpace::Rec2020,
    ];

    /// The linear luminance of a color in `space`.
    fn light(color: [f32; 3], space: WorkingSpace) -> f64 {
        let weights = space.luma_weights();
        (0..3)
            .map(|at| f64::from(weights[at]) * f64::from(signed_decode(color[at])))
            .sum()
    }

    #[test]
    fn settings_left_out_are_zero_and_zero_is_the_identity() {
        let step: WhiteBalance = serde_json::from_value(json!({})).unwrap();
        assert_eq!(step, WhiteBalance::default());
        assert!(step.is_identity());
        for space in SPACES {
            assert_eq!(step.gains(space), [1.0; 3]);
            // To the bit, negative and HDR values included.
            for color in [[0.2, 0.5, 0.9], [-0.3, 0.0, 2.5], [1.0e-6, 3.0, -1.0e-6]] {
                assert_eq!(step.apply(color, space), color);
            }
        }
        let warm: WhiteBalance = serde_json::from_value(json!({ "temperature": 0.4 })).unwrap();
        assert_eq!((warm.temperature, warm.tint), (0.4, 0.0));
        assert!(!warm.is_identity());
    }

    #[test]
    fn each_control_moves_the_color_it_names() {
        for space in SPACES {
            let gray = [0.5_f32; 3];
            let warm = WhiteBalance {
                temperature: 0.5,
                tint: 0.0,
            }
            .apply(gray, space);
            assert!(warm[0] > warm[1] && warm[1] > warm[2], "{warm:?}");
            let cool = WhiteBalance {
                temperature: -0.5,
                tint: 0.0,
            }
            .apply(gray, space);
            assert!(cool[0] < cool[1] && cool[1] < cool[2], "{cool:?}");
            let magenta = WhiteBalance {
                temperature: 0.0,
                tint: 0.5,
            }
            .apply(gray, space);
            assert!(
                magenta[0] > magenta[1] && magenta[2] > magenta[1],
                "{magenta:?}"
            );
            // Tint leaves red and blue in the ratio they had.
            assert!((magenta[0] - magenta[2]).abs() < 1e-6, "{magenta:?}");
            let green = WhiteBalance {
                temperature: 0.0,
                tint: -0.5,
            }
            .apply(gray, space);
            assert!(green[1] > green[0] && green[1] > green[2], "{green:?}");
        }
        // At a control's end, red against blue, and red and blue against
        // green, are the stops the constants give.
        let gains = WhiteBalance {
            temperature: 1.0,
            tint: 0.0,
        }
        .gains(WorkingSpace::Srgb);
        assert!((gains[0] / gains[2] - TEMPERATURE_STOPS.exp2()).abs() < 1e-5);
        let gains = WhiteBalance {
            temperature: 0.0,
            tint: 1.0,
        }
        .gains(WorkingSpace::Srgb);
        assert!((gains[0] / gains[1] - TINT_STOPS.exp2()).abs() < 1e-5);
        assert!((gains[2] / gains[1] - TINT_STOPS.exp2()).abs() < 1e-5);
    }

    #[test]
    fn the_gains_weighted_geometric_mean_is_one() {
        for space in SPACES {
            let weights = space.luma_weights();
            for (temperature, tint) in [(1.0, 0.0), (-1.0, 1.0), (0.3, -0.7), (-0.2, -1.0)] {
                let gains = WhiteBalance { temperature, tint }.gains(space);
                let mean: f64 = (0..3)
                    .map(|at| f64::from(weights[at]) * f64::from(gains[at]).log2())
                    .sum();
                assert!(mean.abs() < 1e-6, "{space:?} {temperature} {tint}: {mean}");
            }
        }
    }

    #[test]
    fn a_gray_keeps_its_luminance_nearly() {
        // By the convention the gains keep, a gray's linear luminance
        // rises a little as the gains spread: the bounds the module's
        // documentation gives.
        let mut largest_third = 0.0_f64;
        let mut largest = 0.0_f64;
        for space in SPACES {
            for gray in [0.1_f32, 0.5, 0.9, 1.6] {
                let before = light([gray; 3], space);
                for (temperature, tint) in [(1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0)] {
                    let change = |scale: f32| {
                        let step = WhiteBalance {
                            temperature: temperature * scale,
                            tint: tint * scale,
                        };
                        light(step.apply([gray; 3], space), space) / before - 1.0
                    };
                    assert!(change(1.0) >= -1e-5 && change(1.0 / 3.0) >= -1e-5);
                    largest = largest.max(change(1.0));
                    largest_third = largest_third.max(change(1.0 / 3.0));
                }
            }
        }
        assert!(largest_third < 0.015, "{largest_third}");
        assert!(largest < 0.14, "{largest}");
        // Temperature alone, in sRGB: 4%.
        let warm = WhiteBalance {
            temperature: 1.0,
            tint: 0.0,
        };
        let change = light(warm.apply([0.5; 3], WorkingSpace::Srgb), WorkingSpace::Srgb)
            / light([0.5; 3], WorkingSpace::Srgb)
            - 1.0;
        assert!((0.03..0.045).contains(&change), "{change}");
    }

    #[test]
    fn the_opposite_settings_undo_the_step() {
        for space in SPACES {
            for (temperature, tint) in [(0.7, -0.3), (-1.0, 1.0), (0.25, 0.9), (1.0, 1.0)] {
                let step = WhiteBalance { temperature, tint };
                let back = WhiteBalance {
                    temperature: -temperature,
                    tint: -tint,
                };
                let (gains, inverse) = (step.gains(space), back.gains(space));
                for channel in 0..3 {
                    assert!(
                        (gains[channel] * inverse[channel] - 1.0).abs() < 1e-6,
                        "{gains:?} {inverse:?}"
                    );
                }
                // Dark, bright, HDR and negative values alike.
                for color in [
                    [0.02_f32, 0.3, 0.7],
                    [0.9, 0.1, 0.004],
                    [1.4, 2.6, 0.8],
                    [-0.2, 0.5, -0.001],
                ] {
                    let there = step.apply(color, space);
                    let again = back.apply(there, space);
                    for channel in 0..3 {
                        let scale = color[channel].abs().max(1.0);
                        assert!(
                            (again[channel] - color[channel]).abs() < 2e-6 * scale,
                            "{color:?} -> {there:?} -> {again:?}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn each_channel_rises_with_its_value_through_zero_and_above_white() {
        let step = WhiteBalance {
            temperature: 0.8,
            tint: -0.6,
        };
        let space = WorkingSpace::Rec2020;
        let values: Vec<f32> = (-200..=1200).map(|index| index as f32 / 400.0).collect();
        for channel in 0..3 {
            let mapped: Vec<f32> = values
                .iter()
                .map(|value| {
                    let mut color = [0.3; 3];
                    color[channel] = *value;
                    step.apply(color, space)[channel]
                })
                .collect();
            for pair in mapped.windows(2) {
                assert!(pair[1] > pair[0], "channel {channel}: {pair:?}");
            }
        }
        // 0 stays 0, a negative value stays negative, and a value above
        // white is not held at it.
        let mapped = step.apply([0.0, -0.4, 3.0], space);
        assert_eq!(mapped[0], 0.0);
        assert!(mapped[1] < 0.0);
        assert!(mapped[2] > 1.0);
        // A negative value is its positive twin's map, with its sign.
        let twin = step.apply([0.0, 0.4, 3.0], space);
        assert_eq!(mapped[1], -twin[1]);
    }

    #[test]
    fn the_neutralizing_settings_make_a_sampled_color_neutral() {
        for space in SPACES {
            for color in [
                [0.31_f32, 0.42, 0.36],
                [0.08, 0.06, 0.11],
                [0.7, 0.55, 0.5],
                [1.3, 1.1, 1.5],
                [0.02, 0.03, 0.025],
            ] {
                let step = WhiteBalance::neutralizing(color).expect("a color above 0");
                assert!(step.checked().is_ok(), "{color:?}: {step:?}");
                let [red, green, blue] = step.apply(color, space);
                assert!(
                    (red - green).abs() < 1e-5 && (blue - green).abs() < 1e-5,
                    "{color:?} -> {:?} with {step:?}",
                    [red, green, blue]
                );
            }
            // A gray needs nothing.
            let step = WhiteBalance::neutralizing([0.4; 3]).unwrap();
            assert!(step.temperature.abs() < 1e-6 && step.tint.abs() < 1e-6);
        }
        // No gain makes a channel at or below 0 gray.
        assert_eq!(WhiteBalance::neutralizing([0.3, 0.0, 0.2]), None);
        assert_eq!(WhiteBalance::neutralizing([0.3, f32::NAN, 0.2]), None);
        // A color further from gray than the controls reach gives settings
        // outside their ranges, which a render holds.
        let far = WhiteBalance::neutralizing([0.9, 0.5, 0.01]).unwrap();
        assert!(far.checked().is_err());
        assert_eq!(far.held().temperature, -1.0);
    }

    #[test]
    fn settings_out_of_range_are_held_and_named() {
        let step = WhiteBalance {
            temperature: 4.0,
            tint: f32::NAN,
        };
        assert_eq!(
            step.held(),
            WhiteBalance {
                temperature: 1.0,
                tint: 0.0
            }
        );
        let error = step.checked().unwrap_err();
        assert_eq!(error.setting, "temperature");
        assert_eq!(error.to_string(), "temperature is 4, outside -1 to 1");
        let error = WhiteBalance {
            temperature: 0.0,
            tint: f32::NAN,
        }
        .checked()
        .unwrap_err();
        assert_eq!(
            error.to_string(),
            "tint is NaN, which is not a finite number"
        );
        assert!(WhiteBalance::default().checked().is_ok());
    }

    #[test]
    fn the_control_tables_agree_with_the_defaults() {
        let default = WhiteBalance::default();
        assert_eq!(CONTROL_DEFAULTS, [default.temperature, default.tint]);
        for ((_, _, low, high), (default, step)) in CONTROLS
            .iter()
            .zip(CONTROL_DEFAULTS.iter().zip(CONTROL_STEPS))
        {
            assert!(low <= default && default <= high);
            assert!(step > 0.0 && step < high - low);
        }
    }
}
