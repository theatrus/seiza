//! Glow: a blurred copy of the picture's bright parts, added back as
//! light. Amount, Radius and Black point.
//!
//! The step is the darkroom's soft-focus print done in one step: a copy of
//! the picture has its dark parts taken out with a black point, is blurred
//! widely, and is combined with the picture by a screen blend. Bright
//! nebula gains a soft halo and the faint parts beside it are lifted, while
//! the sky away from anything bright stays as dark as it was.
//!
//! # The step
//!
//! For each of red, green and blue, with `c` a pixel's value:
//!
//! ```text
//! source = clamp((c − Black point) / (1 − Black point), 0, 1)
//! glow   = blur(source)                   a Gaussian of Radius pixels
//! c'     = c + Amount × glow × (1 − clamp(c, 0, 1))
//! ```
//!
//! - **Black point** is in the picture's values, where 1 is SDR white.
//!   A value at or below it gives no light to the glow, so a sky below it
//!   adds none of its own. The copy is scaled as a black point of that
//!   value scales a picture, each channel alone, so the glow of a colored
//!   region is more saturated than the region.
//! - **Radius** is the Gaussian's standard deviation in the picture's
//!   pixels.
//! - **Amount** is how much of the glow is added: the opacity of the
//!   blurred copy. At 1 the last line is a screen blend of the picture and
//!   the glow, `1 − (1 − c)(1 − glow)`.
//!
//! # Above white and below 0
//!
//! A value above SDR white gives the glow what white gives it, so a star
//! in the headroom does not flood its surroundings, and such a value is
//! left as it is: a screen blend adds nothing at white. A value from 0 to
//! 1 stays from 0 to 1. A value below 0 has the glow added in full.
//!
//! # Tiles and zoom
//!
//! The step reads each pixel's surroundings, as an unsharp mask does: a
//! tile is rendered with a margin of [`Glow::reach`] pixels, and every
//! sample of the blur is summed afresh in 64 bits in one order, so a pixel
//! is the same to the bit wherever a tile starts and however many threads
//! render. The Radius is in the picture's pixels. The GPU draws a view at
//! a zoom with the Gaussian scaled by the zoom, so the glow is as wide
//! against the picture at every zoom. Zoomed in until the Gaussian is
//! wider than the GPU's widest window, the GPU blurs a copy at a part of
//! the drawn size, which a blur that wide hides. A view shows the glow of
//! what it draws: a bright region outside the view adds none to it.

use crate::picture::SettingOutOfRange;
use serde::{Deserialize, Serialize};

/// The settings of a Glow step. An Amount of 0 leaves the picture as it
/// is; a setting left out of its serialized form is at its default.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Glow {
    /// How much of the glow is added, from 0 to [`MAX_AMOUNT`]: 1 is a
    /// screen blend of the picture and the glow.
    pub amount: f32,
    /// The Gaussian's standard deviation, in the picture's pixels, from
    /// [`MIN_RADIUS`] to [`MAX_RADIUS`].
    pub radius: f32,
    /// The value at and below which a pixel gives the glow no light, in
    /// the picture's values, from 0 to [`MAX_BLACK_POINT`].
    pub black_point: f32,
}

impl Default for Glow {
    /// An Amount of 0: a step that changes nothing until its Amount is
    /// raised.
    fn default() -> Self {
        Self {
            amount: CONTROL_DEFAULTS[0],
            radius: CONTROL_DEFAULTS[1],
            black_point: CONTROL_DEFAULTS[2],
        }
    }
}

/// The greatest Amount: the glow screened on in full.
pub const MAX_AMOUNT: f32 = 1.0;
/// The least Radius, in pixels.
pub const MIN_RADIUS: f32 = 1.0;
/// The greatest Radius, in pixels: the widest Gaussian the GPU draws in
/// full at the picture's own size.
pub const MAX_RADIUS: f32 = 64.0;
/// The greatest Black point, in the picture's values.
pub const MAX_BLACK_POINT: f32 = 0.95;

/// Each control: its field name, its label, and its range. [`Glow::held`]
/// keeps a value within its range.
pub const CONTROLS: [(&str, &str, f32, f32); 3] = [
    ("amount", "Amount", 0.0, MAX_AMOUNT),
    ("radius", "Radius", MIN_RADIUS, MAX_RADIUS),
    ("black_point", "Black point", 0.0, MAX_BLACK_POINT),
];
/// Each control's value in a step left as it is made, in the order of
/// [`CONTROLS`].
pub const CONTROL_DEFAULTS: [f32; 3] = [0.0, 20.0, 0.25];
/// The smallest change of each control a slider makes, in the order of
/// [`CONTROLS`].
pub const CONTROL_STEPS: [f32; 3] = [0.01, 0.5, 0.01];

impl Glow {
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
            black_point: hold(self.black_point, 2),
        }
    }

    /// `Ok` when each setting is a finite number within its range.
    pub fn checked(&self) -> Result<(), SettingOutOfRange> {
        let values = [self.amount, self.radius, self.black_point];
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

    /// How far, in pixels, the step reads around a pixel: its Gaussian's
    /// half-width.
    pub fn reach(&self) -> usize {
        crate::sharpen::kernel_radius(f64::from(self.held().radius))
    }

    /// The step as a render applies it.
    pub fn resolved(&self) -> ResolvedGlow {
        let held = self.held();
        ResolvedGlow {
            amount: held.amount,
            sigma: held.radius,
            black_point: held.black_point,
        }
    }
}

/// A Glow step's settings held to their ranges.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ResolvedGlow {
    pub amount: f32,
    /// The Gaussian's standard deviation, in pixels.
    pub sigma: f32,
    pub black_point: f32,
}

impl ResolvedGlow {
    /// The light a pixel of `color` gives the glow, before the blur: each
    /// channel above the Black point, scaled so white stays white, and no
    /// more than white. A pixel with a channel that is not a number gives
    /// none.
    pub fn source(&self, color: [f32; 3]) -> [f32; 3] {
        if !color.iter().all(|channel| channel.is_finite()) {
            return [0.0; 3];
        }
        let scale = 1.0 / (1.0 - self.black_point);
        color.map(|channel| ((channel - self.black_point) * scale).clamp(0.0, 1.0))
    }

    /// The step applied to one pixel, `color`, where the blurred light of
    /// its surroundings is `around`.
    pub fn apply_around(&self, color: [f32; 3], around: [f32; 3]) -> [f32; 3] {
        std::array::from_fn(|channel| {
            let value = color[channel];
            let added = self.amount * around[channel];
            if added == 0.0 || !value.is_finite() {
                return value;
            }
            value + added * (1.0 - value.clamp(0.0, 1.0))
        })
    }

    /// The step's numbers as the GPU reads them: the amount and the black
    /// point.
    pub fn packed(&self) -> [f32; 2] {
        [self.amount, self.black_point]
    }
}

/// The blurred light around each pixel for `step`, in a picture of `width`
/// by `height` pixels whose colors are `rgb`: [`ResolvedGlow::source`] of
/// each pixel under a Gaussian of the step's Radius. The Gaussian near the
/// picture's edge holds only the pixels inside it.
pub(crate) fn surroundings(rgb: &[f32], width: usize, height: usize, step: &Glow) -> Vec<[f32; 3]> {
    if rgb.is_empty() || width == 0 || height == 0 {
        return Vec::new();
    }
    let resolved = step.resolved();
    let pixels = rgb.as_chunks::<3>().0;
    let sigma = f64::from(resolved.sigma);
    let blurred: [Vec<f32>; 3] = std::array::from_fn(|channel| {
        let plane: Vec<f32> = pixels
            .iter()
            .map(|pixel| resolved.source(*pixel)[channel])
            .collect();
        crate::sharpen::gaussian_mean(&plane, width, height, sigma)
    });
    (0..pixels.len())
        .map(|at| [blurred[0][at], blurred[1][at], blurred[2][at]])
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// `rgb` with `step` applied, as a render applies it to a whole
    /// picture.
    fn glowing(rgb: &[f32], width: usize, height: usize, step: &Glow) -> Vec<f32> {
        let around = surroundings(rgb, width, height, step);
        let resolved = step.resolved();
        rgb.as_chunks::<3>()
            .0
            .iter()
            .zip(&around)
            .flat_map(|(pixel, around)| resolved.apply_around(*pixel, *around))
            .collect()
    }

    /// A dark sky of `sky` with a square of `bright` in the middle.
    fn square(width: usize, height: usize, sky: [f32; 3], bright: [f32; 3]) -> Vec<f32> {
        (0..width * height)
            .flat_map(|at| {
                let (x, y) = (at % width, at / width);
                let inside = x.abs_diff(width / 2) < 4 && y.abs_diff(height / 2) < 4;
                if inside { bright } else { sky }
            })
            .collect()
    }

    #[test]
    fn settings_left_out_are_the_defaults_and_an_amount_of_zero_is_the_identity() {
        let read: Glow = serde_json::from_value(json!({})).unwrap();
        assert_eq!(read, Glow::default());
        assert_eq!(
            [read.amount, read.radius, read.black_point],
            CONTROL_DEFAULTS
        );
        assert!(read.is_identity() && !read.is_local());
        let some: Glow = serde_json::from_value(json!({ "amount": 0.5 })).unwrap();
        assert_eq!(
            (some.amount, some.radius, some.black_point),
            (0.5, 20.0, 0.25)
        );
        assert!(some.is_local());
        let (width, height) = (40, 30);
        let rgb: Vec<f32> = (0..width * height)
            .flat_map(|at| {
                let wave = (at as f32 * 0.37).sin();
                [wave, 0.5 + wave, 2.0 * wave * wave]
            })
            .collect();
        let off = Glow {
            amount: 0.0,
            radius: 6.0,
            black_point: 0.1,
        };
        let out = glowing(&rgb, width, height, &off);
        assert!(
            out.iter()
                .zip(&rgb)
                .all(|(a, b)| a.to_bits() == b.to_bits())
        );
    }

    #[test]
    fn settings_are_held_to_their_ranges_and_checked() {
        let wild = Glow {
            amount: 7.0,
            radius: f32::NAN,
            black_point: -1.0,
        };
        assert_eq!(
            wild.held(),
            Glow {
                amount: MAX_AMOUNT,
                radius: CONTROL_DEFAULTS[1],
                black_point: 0.0,
            }
        );
        let error = wild.checked().unwrap_err();
        assert_eq!(error.setting, "amount");
        assert!(Glow::default().checked().is_ok());
        assert_eq!(
            Glow {
                radius: 64.0,
                ..Glow::default()
            }
            .reach(),
            crate::sharpen::kernel_radius(64.0)
        );
    }

    /// A bright square lights the sky beside it and leaves the sky far
    /// from it as it was. The light falls off with distance, and it has
    /// the square's color.
    #[test]
    fn a_bright_region_lights_what_is_beside_it() {
        let (width, height) = (96, 96);
        let sky = [0.05, 0.05, 0.05];
        let rgb = square(width, height, sky, [0.9, 0.5, 0.1]);
        let step = Glow {
            amount: 1.0,
            radius: 4.0,
            black_point: 0.2,
        };
        let out = glowing(&rgb, width, height, &step);
        let pixel = |x: usize, y: usize| -> [f32; 3] {
            let at = (y * width + x) * 3;
            [out[at], out[at + 1], out[at + 2]]
        };
        let near = pixel(width / 2 + 6, height / 2);
        let further = pixel(width / 2 + 12, height / 2);
        let far = pixel(2, 2);
        assert!(near[0] > sky[0] + 0.1, "{near:?}");
        assert!(near[0] > further[0] && further[0] > sky[0], "{further:?}");
        // Red is well above the Black point, green a little, and blue is
        // below it: the glow is redder than the square.
        assert!(near[0] > near[1] && near[1] > near[2], "{near:?}");
        assert_eq!(near[2].to_bits(), sky[2].to_bits());
        assert_eq!(far.map(f32::to_bits), sky.map(f32::to_bits));
    }

    /// A picture wholly at or below the Black point has no glow, and a
    /// higher Black point leaves less of one.
    #[test]
    fn the_black_point_keeps_dark_parts_out_of_the_glow() {
        let (width, height) = (64, 64);
        let rgb = square(width, height, [0.1; 3], [0.4; 3]);
        let with = |black_point: f32| {
            glowing(
                &rgb,
                width,
                height,
                &Glow {
                    amount: 1.0,
                    radius: 3.0,
                    black_point,
                },
            )
        };
        let none = with(0.4);
        assert!(
            none.iter()
                .zip(&rgb)
                .all(|(a, b)| a.to_bits() == b.to_bits())
        );
        let beside = (height / 2 * width + width / 2 + 6) * 3;
        let (low, high) = (with(0.0)[beside], with(0.2)[beside]);
        assert!(low > high && high > rgb[beside], "{low} {high}");
    }

    /// A value from 0 to 1 stays there at any Amount, a value above white
    /// is left as it is and gives the glow no more than white does, and a
    /// value that is not a number is left alone and gives none.
    #[test]
    fn nothing_is_pushed_past_white_and_values_above_it_are_kept() {
        let (width, height) = (64, 64);
        let step = Glow {
            amount: 1.0,
            radius: 5.0,
            black_point: 0.0,
        };
        let white = glowing(
            &square(width, height, [0.3; 3], [1.0; 3]),
            width,
            height,
            &step,
        );
        assert!(white.iter().all(|value| (0.0..=1.0).contains(value)));
        let hot_in = square(width, height, [0.3; 3], [6.0; 3]);
        let hot = glowing(&hot_in, width, height, &step);
        let center = (height / 2 * width + width / 2) * 3;
        assert_eq!(hot[center], 6.0);
        // The sky beside a square of 6 is lit as the sky beside white.
        let beside = (height / 2 * width + width / 2 + 7) * 3;
        assert_eq!(hot[beside].to_bits(), white[beside].to_bits());
        let mut broken = square(width, height, [0.3; 3], [1.0; 3]);
        broken[center] = f32::NAN;
        let out = glowing(&broken, width, height, &step);
        assert!(out[center].is_nan());
        assert!(out[beside].is_finite() && out[beside] < white[beside]);
        // A negative value has the glow added in full.
        let resolved = step.resolved();
        assert_eq!(resolved.apply_around([-0.2; 3], [0.5; 3]), [0.3; 3]);
    }
}
