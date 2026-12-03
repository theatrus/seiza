//! A roll-off of a picture's highlights: values above a knee are brought
//! under the picture's peak along a curve that flattens as it rises, so a
//! value above the peak is not clipped there.
//!
//! Layers that add, an exposure, a white balance and other steps can leave
//! values above the peak, which a host clips when it presents or saves the
//! picture. A star core that clips so loses its color: each channel stops
//! at the peak, and the core is white. This step, as a picture's last, is
//! the other choice: the pixel's brightest channel follows the curve, and
//! the other two are scaled with it, so the pixel keeps its color.
//!
//! The curve leaves the knee with slope 1 and approaches the peak without
//! reaching it, so the brighter of two values stays the brighter however
//! far above the peak they are. Values under the knee are not changed.
//!
//! With a [`RollOff::ceiling`] the step compresses a range a host chooses:
//! the values above the knee are brought under the ceiling, which may be
//! any value of the picture, in place of its peak. So the top of an HDR
//! picture's range is brought down to a level under its peak, or a bright
//! core under SDR white, and what is under the knee stays as it is.

use serde::{Deserialize, Serialize};

/// The settings of a roll-off step.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct RollOff {
    /// Where the roll-off starts, as a share of the peak, from
    /// [`KNEE`]'s low to its high. A lower knee gives the values above it
    /// more of the range, and changes more of the picture.
    pub knee: f32,
    /// The brightest value of the picture the step works on: 1 for an SDR
    /// picture. Not a control; a picture sets it when it renders the step,
    /// to the peak the steps before leave.
    pub peak: f32,
    /// The value the roll-off brings the picture under, in place of the
    /// peak: the knee is then a share of it, from 0 to [`MAX_KNEE_SHARE`].
    /// `None` rolls off to the peak.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ceiling: Option<f32>,
}

/// The knee's field name, its label, and its range.
pub const KNEE: (&str, &str, f32, f32) = ("knee", "Knee", 0.3, 0.95);
/// The knee of a step left as it is made.
pub const DEFAULT_KNEE: f32 = 0.8;
/// The highest knee of a step with a [`RollOff::ceiling`], as a share of
/// the ceiling. Such a step's knee may be as low as 0, where every value
/// is compressed.
pub const MAX_KNEE_SHARE: f32 = 0.99;
/// The lowest [`RollOff::ceiling`].
pub const MIN_CEILING: f32 = 0.01;

impl Default for RollOff {
    fn default() -> Self {
        Self {
            knee: DEFAULT_KNEE,
            peak: 1.0,
            ceiling: None,
        }
    }
}

impl RollOff {
    /// The same settings with the knee held to its range and a peak of 1 or
    /// more. A knee that is not a number is [`DEFAULT_KNEE`]. A ceiling is
    /// [`MIN_CEILING`] or more, and one that is not a number is none.
    pub fn held(self) -> Self {
        let ceiling = self
            .ceiling
            .filter(|ceiling| ceiling.is_finite())
            .map(|ceiling| ceiling.max(MIN_CEILING));
        let (low, high) = match ceiling {
            Some(_) => (0.0, MAX_KNEE_SHARE),
            None => (KNEE.2, KNEE.3),
        };
        Self {
            ceiling,
            knee: if self.knee.is_finite() {
                self.knee.clamp(low, high)
            } else {
                DEFAULT_KNEE
            },
            peak: if self.peak.is_finite() {
                self.peak.max(1.0)
            } else {
                1.0
            },
        }
    }

    /// The step's numbers as the GPU's shader reads them: where the
    /// roll-off starts, and the value it brings the picture under, which
    /// is the ceiling or the peak.
    pub fn packed(self) -> [f32; 2] {
        let held = self.held();
        let top = held.ceiling.unwrap_or(held.peak);
        [held.knee * top, top]
    }

    /// Where a value goes: itself up to the knee, and above it along the
    /// curve toward the peak.
    pub fn curve(self, value: f32) -> f32 {
        let [start, peak] = self.packed();
        rolled(value, start, peak)
    }

    /// The step applied to one pixel: its brightest channel follows
    /// [`Self::curve`] and the other two are scaled with it. A pixel with a
    /// channel that is not a number stays as it is.
    pub fn apply(self, color: [f32; 3]) -> [f32; 3] {
        let [start, peak] = self.packed();
        let brightest = color[0].max(color[1]).max(color[2]);
        if !color.iter().all(|channel| channel.is_finite()) || brightest <= start {
            return color;
        }
        let scale = rolled(brightest, start, peak) / brightest;
        color.map(|channel| channel * scale)
    }
}

/// `value` above `start` brought toward `peak`: slope 1 at `start`, and
/// rising still at any value.
fn rolled(value: f32, start: f32, peak: f32) -> f32 {
    // A value that is not a number stays so.
    if value.is_nan() || value <= start {
        return value;
    }
    let room = peak - start;
    start + room * (1.0 - (-(value - start) / room).exp())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn values_under_the_knee_are_not_changed() {
        let step = RollOff::default();
        for value in [-0.2, 0.0, 0.3, 0.8] {
            assert_eq!(step.curve(value), value);
        }
        assert_eq!(step.apply([0.8, 0.2, -0.1]), [0.8, 0.2, -0.1]);
    }

    #[test]
    fn values_above_the_knee_stay_in_order_under_the_peak() {
        for peak in [1.0, 3.2] {
            let step = RollOff {
                knee: 0.8,
                peak,
                ceiling: None,
            };
            let mut last = step.curve(0.8 * peak);
            for value in [0.9, 1.0, 1.5, 2.0, 2.5] {
                let mapped = step.curve(value * peak);
                assert!(mapped > last && mapped < peak, "{value}: {mapped}");
                last = mapped;
            }
            // Slope 1 at the knee.
            let near = step.curve(0.8 * peak + 1e-3) - 0.8 * peak;
            assert!((near - 1e-3).abs() < 1e-5, "{near}");
        }
    }

    /// A star core above white keeps the ratios of its channels, which a
    /// clip at white makes 1.
    #[test]
    fn a_pixel_above_the_peak_keeps_its_color() {
        let step = RollOff::default();
        let core = [2.4, 1.8, 1.2];
        let rolled = step.apply(core);
        assert!(rolled[0] < 1.0 && rolled[0] > 0.95, "{rolled:?}");
        assert!((rolled[1] / rolled[0] - 0.75).abs() < 1e-5, "{rolled:?}");
        assert!((rolled[2] / rolled[0] - 0.5).abs() < 1e-5, "{rolled:?}");
    }

    #[test]
    fn settings_out_of_range_are_held() {
        let step = RollOff {
            knee: f32::NAN,
            peak: 0.2,
            ceiling: Some(f32::NAN),
        }
        .held();
        assert_eq!(step, RollOff::default());
        assert_eq!(
            RollOff {
                knee: 2.0,
                peak: 1.0,
                ceiling: None,
            }
            .held()
            .knee,
            KNEE.3
        );
        let not_a_number = [f32::NAN, 0.5, 2.0];
        assert!(RollOff::default().apply(not_a_number)[0].is_nan());
    }

    /// A ceiling compresses a chosen range: an HDR picture's values above
    /// the knee come under the ceiling, whatever the picture's peak, and
    /// those under the knee stay.
    #[test]
    fn a_ceiling_brings_the_range_above_the_knee_under_it() {
        let step = RollOff {
            knee: 0.5,
            peak: 4.0,
            ceiling: Some(1.6),
        };
        assert_eq!(step.packed(), [0.8, 1.6]);
        assert_eq!(step.curve(0.7), 0.7);
        let mut last = step.curve(0.8);
        for value in [1.0, 1.6, 2.5, 4.0, 9.0] {
            let mapped = step.curve(value);
            assert!(mapped > last && mapped < 1.6, "{value}: {mapped}");
            last = mapped;
        }
        // A pixel keeps its color.
        let rolled = step.apply([3.0, 1.5, 0.75]);
        assert!(rolled[0] < 1.6, "{rolled:?}");
        assert!((rolled[1] / rolled[0] - 0.5).abs() < 1e-5, "{rolled:?}");
        // The knee may be 0, and a ceiling may be under white.
        let under = RollOff {
            knee: 0.0,
            peak: 1.0,
            ceiling: Some(0.5),
        };
        assert!(under.curve(1.0) < 0.5 && under.curve(0.1) < 0.1);
        // The settings are written and read back; a step with no ceiling
        // is written as it was before there was one.
        let text = serde_json::to_string(&step).unwrap();
        assert_eq!(serde_json::from_str::<RollOff>(&text).unwrap(), step);
        assert!(
            !serde_json::to_string(&RollOff::default())
                .unwrap()
                .contains("ceiling")
        );
    }

    #[test]
    fn a_step_read_with_no_settings_is_the_default() {
        let step: RollOff = serde_json::from_str("{}").unwrap();
        assert_eq!(step, RollOff::default());
    }
}
