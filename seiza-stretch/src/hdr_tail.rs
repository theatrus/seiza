//! An HDR tail on a stretch curve: above a knee, the curve continues into
//! the headroom above SDR white instead of flattening toward 1, so the
//! brightest part of an image keeps its structure on an HDR display.
//!
//! The curve's output is read as a value on the extended sRGB curve, as an
//! HDR picture's values are. Below the knee the curve is as it was; above
//! it, the display light rises as a power of the input above the curve's
//! black, starting with the curve's own slope and relaxing toward the power
//! that reaches 2 to the headroom times SDR white's light at the white. The
//! join is smooth: the value and its slope match at the knee.
//!
//! A generalized hyperbolic stretch may have HDR settings of its own,
//! [`GhsParams::headroom_start`](crate::GhsParams::headroom_start) and
//! [`GhsParams::headroom_strength`](crate::GhsParams::headroom_strength).
//! [`HdrTail::resolve`] reads them from the curve: the start takes the
//! place of [`HdrTailParams::knee`], and the strength scales
//! [`HdrTailParams::headroom`].

use crate::ResolvedCurve;
use serde::{Deserialize, Serialize};

/// The value on the extended sRGB curve of `light`, linear light as a
/// multiple of SDR white's: the sRGB curve, continued past 1.
pub fn extended_srgb_encode(light: f32) -> f32 {
    if light <= 0.003_130_8 {
        12.92 * light.max(0.0)
    } else {
        1.055 * light.powf(1.0 / 2.4) - 0.055
    }
}

/// The light of `value` on the extended sRGB curve: the inverse of
/// [`extended_srgb_encode`].
pub fn extended_srgb_decode(value: f32) -> f32 {
    if value <= 0.040_45 {
        value.max(0.0) / 12.92
    } else {
        ((value + 0.055) / 1.055).powf(2.4)
    }
}

/// The light of `value` on the extended sRGB curve and the light's slope
/// there, per unit of value, in double precision.
pub(crate) fn light_and_slope(value: f64) -> (f64, f64) {
    if value <= 0.040_45 {
        (value.max(0.0) / 12.92, 1.0 / 12.92)
    } else {
        let base = (value + 0.055) / 1.055;
        (base.powf(2.4), 2.4 * base.powf(1.4) / 1.055)
    }
}

/// [`HdrTailParams::relax`] for a tail with no headroom, which rolls off to
/// SDR white at the image's brightest sample.
///
/// A star's core is tens to hundreds of times brighter than the knee. At
/// the default of 1 the tail keeps the curve's slope for so long that all
/// of that range is drawn within a ten-thousandth of white: on a real
/// narrowband stack of 61 megapixels, 55,610 pixels. At a quarter the tail
/// turns to its own slope at once, 3 pixels of that stack are that close to
/// white, and its 99th percentile is where it was.
pub const ROLL_OFF_RELAX: f64 = 0.25;

/// How an HDR tail is asked for.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct HdrTailParams {
    /// The curve's output where the tail starts, from 0.3 to 0.95. A GHS
    /// curve with a [`GhsParams::headroom_start`](crate::GhsParams::headroom_start)
    /// starts there instead, and this is not read.
    pub knee: f64,
    /// How far above SDR white the tail reaches at the white, in stops,
    /// from 0 to 4. At 0 the tail rolls off smoothly to 1 instead of the
    /// curve's clip. A GHS curve reaches its
    /// [`GhsParams::headroom_strength`](crate::GhsParams::headroom_strength)
    /// share of it.
    pub headroom: f64,
    /// The input, in the curve's unit domain, that reaches the top of the
    /// headroom: the brightest part of the image to keep.
    pub white: f64,
    /// How quickly the tail turns from the curve's slope to its own, in
    /// natural-log units of the input; 1 by default.
    pub relax: f64,
}

impl Default for HdrTailParams {
    fn default() -> Self {
        Self {
            knee: 0.75,
            headroom: 2.0,
            white: 1.0,
            relax: 1.0,
        }
    }
}

/// An HDR tail resolved for one curve.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct HdrTail {
    /// The curve's black: the largest input it maps to 0.
    pub black: f64,
    /// The input above the black where the tail starts.
    pub knee_input: f64,
    /// The natural log of the display light at the knee.
    pub knee_light: f64,
    /// The curve's slope at the knee, in log light per log input.
    pub slope: f64,
    /// The tail's own slope, in the same units.
    pub power: f64,
    /// How quickly the tail turns from the curve's slope to its own.
    pub relax: f64,
    /// The brightest value the tail gives.
    pub peak: f32,
}

/// Where a tail joins its curve.
pub(crate) struct Join {
    /// The curve's black: the largest input it maps to 0.
    pub black: f64,
    /// The input above the black where the tail starts.
    pub input: f64,
    /// The natural log of the display light there.
    pub log_light: f64,
    /// The curve's slope there, in log light per log input.
    pub slope: f64,
}

impl HdrTail {
    /// The tail of `curve` that `params` ask for. `None` when the curve
    /// never reaches the knee below the white, or the white is at or below
    /// the knee: the curve is then left as it is.
    ///
    /// A GHS curve's own HDR settings are read here. Its
    /// [`GhsParams::headroom_strength`](crate::GhsParams::headroom_strength)
    /// is the share of `params.headroom` the tail reaches, and its
    /// [`GhsParams::headroom_start`](crate::GhsParams::headroom_start),
    /// when set, is where the tail starts, in place of `params.knee`. With
    /// neither set the curve is treated as any other.
    pub fn resolve(curve: ResolvedCurve, params: HdrTailParams) -> Option<Self> {
        let mut headroom = params.headroom.clamp(0.0, 4.0);
        if let ResolvedCurve::Ghs(ghs) = curve {
            let own = ghs.params();
            // At the default strength of 1 the headroom is exactly as given.
            headroom *= own.headroom_strength.clamp(0.0, 1.0);
            if let Some(start) = own.headroom_start {
                return ghs.tail_from(start, headroom, params.white, params.relax);
            }
        }
        let knee = params.knee.clamp(0.3, 0.95);
        let map = |x: f64| f64::from(curve.map(x as f32));
        let white = params.white;
        if !white.is_finite() || white <= 0.0 || map(white) < knee {
            return None;
        }
        // The curve rises from its black to the knee below the white.
        let black = bisect(0.0, white, |x| map(x) > 0.0);
        let knee_at = bisect(black, white, |x| map(x) >= knee);
        let knee_input = knee_at - black;
        if knee_input <= 0.0 || white - black <= knee_input * 1.0001 {
            return None;
        }
        let light = |x: f64| {
            f64::from(extended_srgb_decode(map(x) as f32))
                .max(1e-12)
                .ln()
        };
        let knee_light = f64::from(extended_srgb_decode(knee as f32)).ln();
        // The curve's slope at the knee in log light per log input, from
        // just below it, where the curve still is the curve.
        let step: f64 = 0.02;
        let below = black + knee_input * (-step).exp();
        let slope = (knee_light - light(below)) / step;
        Self::from_join(
            Join {
                black,
                input: knee_input,
                log_light: knee_light,
                slope,
            },
            headroom,
            white,
            params.relax,
        )
    }

    /// The tail from `join` that takes `white` to the top of `headroom`,
    /// in stops from 0 to 4. `None` when `white` is not above the join.
    pub(crate) fn from_join(join: Join, headroom: f64, white: f64, relax: f64) -> Option<Self> {
        let relax = relax.max(0.05);
        let Join {
            black,
            input: knee_input,
            log_light: knee_light,
            slope,
        } = join;
        if !white.is_finite()
            || !knee_light.is_finite()
            || knee_input <= 0.0
            || white - black <= knee_input * 1.0001
        {
            return None;
        }
        let slope = slope.max(1e-3);
        let span = ((white - black) / knee_input).ln();
        let wanted = headroom * std::f64::consts::LN_2 - knee_light;
        // Under a steep curve the turn from the curve's slope alone would
        // use all the light left above the knee, and the tail would reach
        // its peak long before the white: everything between, such as a
        // comet's head far above the curve's own white, would be drawn at
        // one value. A roll-off to white has little light left; an HDR
        // picture's headroom runs out the same way once the curve is steep
        // enough. The turn is held to half of what is left.
        let relax = if wanted > 0.0 {
            relax.min(0.5 * wanted / slope)
        } else {
            relax
        };
        let turned = relax * (1.0 - (-span / relax).exp());
        let power = ((wanted - slope * turned) / (span - turned)).max(1e-3);
        Some(Self {
            black,
            knee_input,
            knee_light,
            slope,
            power,
            relax,
            peak: extended_srgb_encode(headroom.exp2() as f32),
        })
    }

    /// The brightest value the tail gives: the value on the extended sRGB
    /// curve of 2 to the headroom.
    pub fn peak(&self) -> f32 {
        self.peak
    }

    /// `curve` with this tail: the curve below the knee, the tail above it.
    pub fn map(&self, curve: ResolvedCurve, value: f32) -> f32 {
        self.map_with(value, |value| curve.map(value))
    }

    /// [`Self::map`] for a curve made ready to map many samples.
    pub fn map_prepared(&self, curve: &crate::PreparedCurve, value: f32) -> f32 {
        self.map_with(value, |value| curve.map(value))
    }

    #[inline(always)]
    fn map_with(&self, value: f32, curve: impl Fn(f32) -> f32) -> f32 {
        let above = f64::from(value) - self.black;
        if above.is_nan() || above <= self.knee_input {
            return curve(value);
        }
        let u = (above / self.knee_input).ln();
        let log_light = self.knee_light
            + self.power * u
            + (self.slope - self.power) * self.relax * (1.0 - (-u / self.relax).exp());
        extended_srgb_encode(log_light.exp() as f32).clamp(0.0, self.peak)
    }
}

/// The point between `low` and `high` where `reached` turns true, for a
/// `reached` that is false at `low` and stays true once true.
pub(crate) fn bisect(mut low: f64, mut high: f64, reached: impl Fn(f64) -> bool) -> f64 {
    if reached(low) {
        return low;
    }
    for _ in 0..60 {
        let middle = 0.5 * (low + high);
        if reached(middle) {
            high = middle;
        } else {
            low = middle;
        }
    }
    high
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{StretchAnalysis, StretchConfig, StretchModel};

    /// A median anchor stretch resolved for a faint sky with a bright core.
    fn curve() -> ResolvedCurve {
        let mut samples: Vec<f32> = (0..20_000)
            .map(|index| 0.01 + 0.002 * ((index * 7919 % 1000) as f32 / 1000.0))
            .collect();
        samples.extend((0..200).map(|index| 0.05 + index as f32 / 200.0 * 0.9));
        let analysis = StretchAnalysis::analyze(&samples, 1, samples.len()).unwrap();
        let config = StretchConfig {
            model: StretchModel::MedianAnchor(Default::default()),
            color_strategy: Default::default(),
            max_analysis_samples: samples.len(),
        };
        config.resolve(&analysis).unwrap().curves()[0]
    }

    #[test]
    fn below_the_knee_the_curve_is_as_it_was() {
        let curve = curve();
        let tail = HdrTail::resolve(curve, HdrTailParams::default()).unwrap();
        for x in [0.0_f32, 0.011, 0.012, 0.02, 0.03] {
            if curve.map(x) < 0.74 {
                assert_eq!(tail.map(curve, x), curve.map(x), "{x}");
            }
        }
    }

    #[test]
    fn the_tail_joins_smoothly_and_reaches_the_peak_at_the_white() {
        let curve = curve();
        let params = HdrTailParams {
            headroom: 3.0,
            ..Default::default()
        };
        let tail = HdrTail::resolve(curve, params).unwrap();
        assert!((tail.peak() - 2.454).abs() < 1e-3, "{}", tail.peak());
        // At the white, the top of the headroom.
        assert!((tail.map(curve, 1.0) - tail.peak()).abs() < 2e-3);
        // Rising all the way.
        let mut last = 0.0;
        for index in 0..=4000 {
            let x = index as f32 / 4000.0;
            let value = tail.map(curve, x);
            assert!(value >= last, "{x}: {value} after {last}");
            last = value;
        }
        // No kink at the knee: the slope just above matches the slope just
        // below, in log light per log input.
        let knee = tail.black + tail.knee_input;
        let log_light = |x: f64| f64::from(extended_srgb_decode(tail.map(curve, x as f32))).ln();
        let h = 0.002;
        let below = (log_light(knee * (1.0 - h)) - log_light(knee * (1.0 - 3.0 * h))) / (2.0 * h);
        let above = (log_light(knee * (1.0 + 3.0 * h)) - log_light(knee * (1.0 + h))) / (2.0 * h);
        assert!(
            (above / below - 1.0).abs() < 0.15,
            "{below} below, {above} above"
        );
    }

    /// A roll-off to white under a curve that is steep at the knee does
    /// not reach white long before the white: the turn from the curve's
    /// slope is held to half of the light that is left, so samples a tenth
    /// as bright as the white and the white itself are drawn apart.
    #[test]
    fn a_roll_off_under_a_steep_curve_keeps_bright_samples_apart() {
        let knee_light = f64::from(extended_srgb_decode(0.75)).ln();
        let join = |slope: f64| Join {
            black: 0.0,
            input: 0.01,
            log_light: knee_light,
            slope,
        };
        let white = 6.0;
        let tail = HdrTail::from_join(join(5.0), 0.0, white, crate::ROLL_OFF_RELAX).unwrap();
        // Unheld, the turn alone would pass white: 5 x 0.25 is more than
        // the 0.65 of log light between the knee and white.
        assert!(tail.relax < crate::ROLL_OFF_RELAX, "{tail:?}");
        assert!(tail.power > 1e-3, "{tail:?}");
        let curve = ResolvedCurve::Identity;
        let (tenth, top) = (tail.map(curve, 0.6), tail.map(curve, white as f32));
        assert!(tenth < top - 0.02, "{tenth} {top}");
        assert!((top - 1.0).abs() < 1e-3, "{top}");
        // A gentle curve keeps the turn it was asked for.
        let gentle = HdrTail::from_join(join(0.5), 0.0, white, crate::ROLL_OFF_RELAX).unwrap();
        assert_eq!(gentle.relax, crate::ROLL_OFF_RELAX);
        // With headroom a gentle curve keeps the turn it was asked for too.
        let hdr = HdrTail::from_join(join(0.5), 2.0, white, 1.0).unwrap();
        assert_eq!(hdr.relax, 1.0);
    }

    /// An HDR tail under a curve that is steep at the knee does not reach
    /// the top of the headroom long before the white. A comet's head is
    /// hundreds of times brighter than the white of a range set by the
    /// sky; unheld, the turn from the curve's slope used the whole
    /// headroom within the first stop above the knee and drew the rest of
    /// the head at the peak.
    #[test]
    fn an_hdr_tail_under_a_steep_curve_keeps_bright_samples_apart() {
        let knee_light = f64::from(extended_srgb_decode(0.75)).ln();
        let join = Join {
            black: 0.0,
            input: 0.01,
            log_light: knee_light,
            slope: 6.0,
        };
        let white = 140.0;
        let tail = HdrTail::from_join(join, 2.0, white, 1.0).unwrap();
        assert!(tail.relax < 1.0, "{tail:?}");
        assert!(tail.power > 1e-3, "{tail:?}");
        let curve = ResolvedCurve::Identity;
        let drawn: Vec<f32> = [0.05_f32, 0.5, 5.0, 50.0, 140.0]
            .iter()
            .map(|x| tail.map(curve, *x))
            .collect();
        assert!(
            drawn.windows(2).all(|pair| pair[0] < pair[1] - 0.02),
            "{drawn:?}"
        );
        assert!((drawn[4] - tail.peak()).abs() < 2e-3, "{drawn:?}");
    }

    #[test]
    fn no_headroom_rolls_off_to_white() {
        let curve = curve();
        let params = HdrTailParams {
            headroom: 0.0,
            ..Default::default()
        };
        let tail = HdrTail::resolve(curve, params).unwrap();
        assert!((tail.peak() - 1.0).abs() < 1e-6);
        assert!(tail.map(curve, 0.5) < 1.0);
        assert!((tail.map(curve, 1.0) - 1.0).abs() < 2e-3);
    }

    #[test]
    fn a_white_below_the_knee_leaves_the_curve_alone() {
        let curve = curve();
        let params = HdrTailParams {
            white: 0.01,
            ..Default::default()
        };
        assert!(HdrTail::resolve(curve, params).is_none());
    }

    #[test]
    fn the_extended_curve_inverts() {
        for light in [0.0_f32, 0.002, 0.18, 1.0, 4.0, 16.0] {
            let back = extended_srgb_decode(extended_srgb_encode(light));
            assert!(
                (back - light).abs() < 1e-4 * light.max(1.0),
                "{light}: {back}"
            );
        }
    }

    use crate::GhsParams;

    fn ghs_params() -> GhsParams {
        GhsParams {
            stretch_factor: 4.0,
            local_intensity: 2.0,
            symmetry_point: 0.05,
            protect_shadows: 0.0,
            protect_highlights: 1.0,
            black: 0.0,
            white: 1.0,
            headroom_start: None,
            headroom_strength: 1.0,
        }
    }

    fn ghs_curve(params: GhsParams) -> ResolvedCurve {
        StretchConfig {
            model: StretchModel::Ghs(params),
            color_strategy: Default::default(),
            max_analysis_samples: 1,
        }
        .resolve_explicit(1)
        .unwrap()
        .curves()[0]
    }

    /// The tail as it was resolved before a GHS curve had settings of its
    /// own, kept to hold the defaults to it.
    fn previous_resolve(curve: ResolvedCurve, params: HdrTailParams) -> Option<HdrTail> {
        let knee = params.knee.clamp(0.3, 0.95);
        let headroom = params.headroom.clamp(0.0, 4.0);
        let map = |x: f64| f64::from(curve.map(x as f32));
        let white = params.white;
        if !white.is_finite() || white <= 0.0 || map(white) < knee {
            return None;
        }
        let black = bisect(0.0, white, |x| map(x) > 0.0);
        let knee_at = bisect(black, white, |x| map(x) >= knee);
        let knee_input = knee_at - black;
        if knee_input <= 0.0 || white - black <= knee_input * 1.0001 {
            return None;
        }
        let light = |x: f64| {
            f64::from(extended_srgb_decode(map(x) as f32))
                .max(1e-12)
                .ln()
        };
        let knee_light = f64::from(extended_srgb_decode(knee as f32)).ln();
        let step: f64 = 0.02;
        let below = black + knee_input * (-step).exp();
        let slope = ((knee_light - light(below)) / step).max(1e-3);
        let span = ((white - black) / knee_input).ln();
        let wanted = headroom * std::f64::consts::LN_2 - knee_light;
        let relax = params.relax.max(0.05).min(0.5 * wanted / slope);
        let turned = relax * (1.0 - (-span / relax).exp());
        let power = ((wanted - slope * turned) / (span - turned)).max(1e-3);
        Some(HdrTail {
            black,
            knee_input,
            knee_light,
            slope,
            power,
            relax,
            peak: extended_srgb_encode(headroom.exp2() as f32),
        })
    }

    #[test]
    fn a_ghs_curve_without_settings_of_its_own_is_drawn_as_before() {
        // Settings written before the HDR ones existed read as the defaults,
        // and the defaults are written as they were.
        let written = r#"{"stretch_factor":4.0,"local_intensity":2.0,"symmetry_point":0.05,"protect_shadows":0.0,"protect_highlights":1.0,"black":0.0,"white":1.0}"#;
        let read: GhsParams = serde_json::from_str(written).unwrap();
        assert_eq!(read, ghs_params());
        assert_eq!(serde_json::to_string(&read).unwrap(), written);

        for (stretch_factor, local_intensity, protect_highlights) in [
            (4.0, 2.0, 1.0),
            (8.0, -1.0, 0.7),
            (2.0, 0.0, 0.9),
            (0.0, 0.0, 1.0),
        ] {
            let curve = ghs_curve(GhsParams {
                stretch_factor,
                local_intensity,
                protect_highlights,
                ..ghs_params()
            });
            for (knee, headroom, white) in [(0.75, 2.0, 1.6), (0.5, 3.0, 1.0), (0.9, 1.0, 4.0)] {
                let params = HdrTailParams {
                    knee,
                    headroom,
                    white,
                    relax: 1.0,
                };
                let tail = HdrTail::resolve(curve, params);
                assert_eq!(tail, previous_resolve(curve, params));
                let tail = tail.unwrap();
                for index in 0..=4000 {
                    let x = index as f32 / 4000.0 * white as f32;
                    let previous = previous_resolve(curve, params).unwrap().map(curve, x);
                    assert_eq!(tail.map(curve, x).to_bits(), previous.to_bits(), "{x}");
                }
            }
        }
    }

    #[test]
    fn ghs_headroom_settings_leave_the_sdr_curve_as_it_is() {
        let plain = ghs_curve(ghs_params());
        let set = ghs_curve(GhsParams {
            headroom_start: Some(0.4),
            headroom_strength: 0.5,
            ..ghs_params()
        });
        for index in 0..=4000 {
            let x = index as f32 / 2000.0 - 0.5;
            assert_eq!(set.map(x).to_bits(), plain.map(x).to_bits(), "{x}");
        }
    }

    /// GHS curves of each kind, with starts on every piece of the curve and
    /// a range of strengths, headrooms and whites.
    fn ghs_grid() -> Vec<(GhsParams, HdrTailParams)> {
        let mut grid = Vec::new();
        for (stretch_factor, local_intensity, symmetry_point, shadows, highlights) in [
            (4.0, 2.0, 0.05, 0.0, 1.0),
            (6.0, -1.0, 0.1, 0.02, 0.8),
            (3.0, 0.0, 0.2, 0.1, 0.6),
            (2.0, 1.0, 0.0, 0.0, 0.9),
            (5.0, -3.0, 0.3, 0.0, 1.0),
            (0.0, 0.0, 0.0, 0.0, 1.0),
        ] {
            for start in [0.0, 0.05, 0.15, 0.4, 0.7, 0.95, 1.0] {
                for strength in [0.0, 0.25, 0.5, 1.0] {
                    for (black, white) in [(0.0, 1.0), (0.02, 0.6)] {
                        for (headroom, brightest) in [(2.0, 1.8), (4.0, 1.2), (1.0, 6.0)] {
                            grid.push((
                                GhsParams {
                                    stretch_factor,
                                    local_intensity,
                                    symmetry_point,
                                    protect_shadows: shadows,
                                    protect_highlights: highlights,
                                    black,
                                    white,
                                    headroom_start: Some(start),
                                    headroom_strength: strength,
                                },
                                HdrTailParams {
                                    knee: 0.75,
                                    headroom,
                                    white: brightest,
                                    relax: 1.0,
                                },
                            ));
                        }
                    }
                }
            }
        }
        grid
    }

    #[test]
    fn a_ghs_tail_rises_and_joins_the_curve_in_value_and_slope() {
        for (ghs, params) in ghs_grid() {
            let curve = ghs_curve(ghs);
            let tail = HdrTail::resolve(curve, params).unwrap();
            let context = format!("{ghs:?} {params:?}");
            // Rising from black to the brightest sample.
            let mut last = 0.0;
            for index in 0..=6000 {
                let x = (ghs.black + (params.white - ghs.black) * index as f64 / 6000.0) as f32;
                let value = tail.map(curve, x);
                // The tail's first value is the curve's through a log and
                // back, which may round one step of an `f32` below it.
                assert!(
                    value >= last - 2.0 * f32::EPSILON * last,
                    "{context} at {x}: {value} after {last}"
                );
                last = last.max(value);
            }
            // Continuous at the join: the value just above is the curve's.
            let join = tail.black + tail.knee_input;
            let at = |x: f64| f64::from(tail.map(curve, x as f32));
            let gap = (at(join * (1.0 + 1e-6)) - at(join * (1.0 - 1e-6))).abs();
            assert!(gap < 2e-5, "{context}: a step of {gap} at the join");
            // One slope at the join. Where the tail has turned down to the
            // peak within the span measured, it is flat and has no slope to
            // compare.
            // Each side's slope is measured from that side alone.
            let h = tail.knee_input * 2e-3;
            let here = at(join);
            let below = (3.0 * here - 4.0 * at(join - h) + at(join - 2.0 * h)) / (2.0 * h);
            let above = (4.0 * at(join + h) - 3.0 * here - at(join + 2.0 * h)) / (2.0 * h);
            if at(join + 2.0 * h) < f64::from(tail.peak()) - 1e-4 {
                assert!(
                    (above - below).abs() <= 0.02 * below.max(above) + 2e-3,
                    "{context}: slope {below} below the join, {above} above"
                );
            }
        }
    }

    #[test]
    fn a_ghs_tail_takes_the_brightest_sample_to_its_share_of_the_headroom() {
        for (ghs, params) in ghs_grid() {
            let curve = ghs_curve(ghs);
            let tail = HdrTail::resolve(curve, params).unwrap();
            let context = format!("{ghs:?} {params:?}");
            let peak =
                extended_srgb_encode((ghs.headroom_strength * params.headroom).exp2() as f32);
            assert!((tail.peak() - peak).abs() < 1e-6, "{context}");
            let brightest = tail.map(curve, params.white as f32);
            assert!(
                (brightest - peak).abs() < 2e-3 * peak,
                "{context}: the brightest sample at {brightest}, the peak {peak}"
            );
            if ghs.headroom_strength == 1.0 {
                let picture = extended_srgb_encode(params.headroom.exp2() as f32);
                assert!((brightest - picture).abs() < 2e-3 * picture, "{context}");
            }
            if ghs.headroom_strength == 0.0 {
                for index in 0..=6000 {
                    let x = (params.white * 1.5 * index as f64 / 6000.0) as f32;
                    assert!(tail.map(curve, x) <= 1.0, "{context} at {x}");
                }
            }
        }
    }

    #[test]
    fn a_ghs_start_takes_the_place_of_the_picture_s_knee() {
        let ghs = GhsParams {
            headroom_start: Some(0.3),
            ..ghs_params()
        };
        let curve = ghs_curve(ghs);
        let params = HdrTailParams {
            white: 1.5,
            ..Default::default()
        };
        let tail = HdrTail::resolve(curve, params).unwrap();
        assert!((tail.knee_input - 0.3).abs() < 1e-12);
        // The picture's knee is not read.
        for knee in [0.3, 0.6, 0.95] {
            assert_eq!(
                HdrTail::resolve(curve, HdrTailParams { knee, ..params }),
                Some(tail)
            );
        }
        // Below the start the curve is the SDR curve.
        for x in [0.0_f32, 0.05, 0.2, 0.299] {
            assert_eq!(tail.map(curve, x), curve.map(x));
        }
        // The start that matches a knee gives that knee's tail.
        let ResolvedCurve::Ghs(resolved) = ghs_curve(ghs_params()) else {
            panic!("a GHS curve");
        };
        let matching = ghs_curve(GhsParams {
            headroom_start: Some(resolved.input_at(0.75)),
            ..ghs_params()
        });
        let own = HdrTail::resolve(matching, params).unwrap();
        let picture = HdrTail::resolve(ghs_curve(ghs_params()), params).unwrap();
        for index in 0..=300 {
            let x = index as f32 / 200.0;
            let (own, picture) = (own.map(matching, x), picture.map(matching, x));
            // The picture's tail measures its slope by a difference.
            assert!((own - picture).abs() < 1e-2, "{x}: {own} against {picture}");
        }
    }

    #[test]
    fn a_ghs_strength_alone_keeps_the_picture_s_knee() {
        let curve = ghs_curve(GhsParams {
            headroom_strength: 0.5,
            ..ghs_params()
        });
        let params = HdrTailParams {
            white: 1.5,
            headroom: 2.0,
            ..Default::default()
        };
        let tail = HdrTail::resolve(curve, params).unwrap();
        let picture = HdrTail::resolve(ghs_curve(ghs_params()), params).unwrap();
        assert_eq!(tail.knee_input, picture.knee_input);
        assert!((tail.peak() - extended_srgb_encode(2.0)).abs() < 1e-6);
        assert!((tail.map(curve, 1.5) - tail.peak()).abs() < 2e-3);
    }

    #[test]
    fn a_ghs_start_below_the_least_output_is_moved_up() {
        let curve = ghs_curve(GhsParams {
            headroom_start: Some(0.0),
            ..ghs_params()
        });
        let params = HdrTailParams {
            white: 1.5,
            ..Default::default()
        };
        let tail = HdrTail::resolve(curve, params).unwrap();
        let join = (tail.black + tail.knee_input) as f32;
        assert!((curve.map(join) - 0.01).abs() < 1e-4, "{}", curve.map(join));
    }

    #[test]
    fn ghs_headroom_settings_out_of_range_are_refused() {
        for (start, strength) in [
            (Some(-0.1), 1.0),
            (Some(1.1), 1.0),
            (Some(f64::NAN), 1.0),
            (None, -0.1),
            (None, 1.5),
            (None, f64::NAN),
        ] {
            let config = StretchConfig {
                model: StretchModel::Ghs(GhsParams {
                    headroom_start: start,
                    headroom_strength: strength,
                    ..ghs_params()
                }),
                color_strategy: Default::default(),
                max_analysis_samples: 1,
            };
            assert!(config.resolve_explicit(1).is_err(), "{start:?} {strength}");
        }
    }
}
