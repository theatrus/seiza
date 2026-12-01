//! A tone curve: Lightroom's Tone Curve for a picture, with its regions and
//! its point curve in one step.
//!
//! **Regions.** Shadows, Darks, Lights and Highlights each bend the curve
//! within one part of the range from black to white. Three splits, which a
//! person can move, divide the range into the four parts. A region's bend
//! is a bump that is 0, with no slope, at both ends of its part, so the
//! curve meets the diagonal at every split with a slope of 1, a region
//! changes nothing outside its part, and the joins are smooth. The bump is
//! limited to [`REGION_REACH`] of the part's width, which keeps the curve
//! rising at any setting.
//!
//! **Point curve.** Up to [`MAX_POINTS`] control points, joined from black
//! to white by a monotone cubic through them (Fritsch and Carlson's, with
//! Butland's slopes): between two points the curve stays between their
//! values, with no overshoot. With no points it is the identity. A point at
//! an input of 0 or 1 moves the black or the white end.
//!
//! **Order.** The regions apply first and the point curve to their result:
//! `curve(x) = points(regions(x))`. The splits are then places in the
//! picture the step receives, where a histogram shows them, and a control
//! point's input is a value the regions give. [`ToneCurve::place_of`] and
//! [`ToneCurve::point_at`] take a point to its place on the graph and back,
//! for a host's editor. Both renders compose in this order.
//!
//! **What it applies to.** [`CurveChannels::Luminance`], the default, maps
//! each pixel's luminance and multiplies its red, green and blue by one
//! factor, so the pixel keeps its color, as Tone does.
//! [`CurveChannels::Rgb`] maps red, green and blue alike, each on its own.
//!
//! # Above SDR white
//!
//! The curve is defined from 0 to 1. A value above 1 continues along a
//! line from the curve's value at white, with the curve's slope there or 1
//! if that is less. So an HDR picture's highlights keep their order, and
//! none is clipped: the step does not limit its result to the picture's
//! peak. With Luminance, a strongly colored pixel whose luminance the
//! curve raises can pass white in one channel, as under an Exposure
//! adjustment.
//!
//! # On the GPU
//!
//! The GPU reads the curve from a row of the stretch table, as it reads a
//! stretch: 4096 entries indexed by the square root of the value, read
//! with linear filtering. The row holds the curve's difference from the
//! identity, not its value: the table is half floats, whose 11 bits then
//! go to the change the curve makes (at most a few tenths) instead of to
//! values up to 1, and a curve that changes nothing is exact. The CPU
//! evaluates the curve itself. Computing the monotone cubic in the shader
//! would need each of up to 18 knots as uniforms; the row is one read, and
//! its error is below the half floats the picture's inputs already have.

use crate::space::WorkingSpace;
use serde::{Deserialize, Serialize};
use std::fmt;
use std::str::FromStr;

/// The most control points a curve keeps.
pub const MAX_POINTS: usize = 16;
/// The splits of a curve that sets none: quarters of the range.
pub const DEFAULT_SPLITS: [f32; 3] = [0.25, 0.5, 0.75];
/// The lowest and the highest a split may be.
pub const SPLIT_RANGE: (f32, f32) = (0.05, 0.95);
/// The least distance between two splits.
pub const SPLIT_GAP: f32 = 0.05;
/// How far a region at 1 lifts the middle of its part, as a share of the
/// part's width. The bump's steepest slope is 3.08 times its height over
/// its width, so at 0.3 the curve's slope stays above 0.07.
pub const REGION_REACH: f32 = 0.3;
/// Each region's control: its field name, its label and its range, from
/// the darkest part to the brightest.
pub const REGION_CONTROLS: [(&str, &str, f32, f32); 4] = [
    ("shadows", "Shadows", -1.0, 1.0),
    ("darks", "Darks", -1.0, 1.0),
    ("lights", "Lights", -1.0, 1.0),
    ("highlights", "Highlights", -1.0, 1.0),
];
/// The least distance between two control points' inputs. A point nearer
/// than this to the one before it is left out.
const POINT_GAP: f32 = 1.0e-3;

/// What a [`ToneCurve`] maps.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CurveChannels {
    /// Each pixel's luminance, with its color kept.
    #[default]
    Luminance,
    /// Red, green and blue alike, each on its own.
    Rgb,
}

impl fmt::Display for CurveChannels {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::Luminance => "luminance",
            Self::Rgb => "rgb",
        })
    }
}

/// A word that is not one of [`CurveChannels`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UnknownCurveChannels(pub String);

impl fmt::Display for UnknownCurveChannels {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "{:?} is neither luminance nor rgb, the channels a tone curve maps",
            self.0
        )
    }
}

impl std::error::Error for UnknownCurveChannels {}

impl FromStr for CurveChannels {
    type Err = UnknownCurveChannels;

    fn from_str(word: &str) -> Result<Self, Self::Err> {
        match word {
            "luminance" => Ok(Self::Luminance),
            "rgb" => Ok(Self::Rgb),
            other => Err(UnknownCurveChannels(other.to_string())),
        }
    }
}

/// The settings of a tone curve. The default leaves the picture as it is;
/// a setting left out of the serialized form is at its default.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ToneCurve {
    /// The four regions, each from -1 to 1: above 0 a region brightens its
    /// part of the range, below 0 it darkens it.
    pub shadows: f32,
    pub darks: f32,
    pub lights: f32,
    pub highlights: f32,
    /// Where the shadows end, the darks end and the lights end, each from
    /// 0 to 1 and rising. [`Self::held`] keeps them in order and
    /// [`SPLIT_GAP`] apart.
    pub splits: [f32; 3],
    /// The point curve's control points, each an input and the value it
    /// maps to, from 0 to 1. [`Self::held`] puts them in order of input and
    /// keeps the values from falling, so the curve never turns back.
    pub points: Vec<[f32; 2]>,
    pub channels: CurveChannels,
}

impl Default for ToneCurve {
    fn default() -> Self {
        Self {
            shadows: 0.0,
            darks: 0.0,
            lights: 0.0,
            highlights: 0.0,
            splits: DEFAULT_SPLITS,
            points: Vec::new(),
            channels: CurveChannels::default(),
        }
    }
}

impl ToneCurve {
    /// The same settings held to what the curve can draw: each region
    /// within -1 to 1; the splits in order, [`SPLIT_GAP`] apart, within
    /// [`SPLIT_RANGE`]; the first [`MAX_POINTS`] points, within 0 to 1, in
    /// order of input, without a point nearer than a thousandth to the one
    /// before it, and with no value below the one before it.
    pub fn held(&self) -> Self {
        let region = |value: f32| {
            if value.is_finite() {
                value.clamp(-1.0, 1.0)
            } else {
                0.0
            }
        };
        let (lowest, highest) = SPLIT_RANGE;
        let split = |at: usize| {
            if self.splits[at].is_finite() {
                self.splits[at]
            } else {
                DEFAULT_SPLITS[at]
            }
        };
        let first = split(0).clamp(lowest, highest - 2.0 * SPLIT_GAP);
        let second = split(1).clamp(first + SPLIT_GAP, highest - SPLIT_GAP);
        let third = split(2).clamp(second + SPLIT_GAP, highest);
        let mut points: Vec<[f32; 2]> = self
            .points
            .iter()
            .filter(|point| point.iter().all(|value| value.is_finite()))
            .take(MAX_POINTS)
            .map(|point| point.map(|value| value.clamp(0.0, 1.0)))
            .collect();
        points.sort_by(|a, b| a[0].total_cmp(&b[0]));
        let mut kept: Vec<[f32; 2]> = Vec::with_capacity(points.len());
        for [input, value] in points {
            match kept.last() {
                Some(last) if input - last[0] < POINT_GAP => {}
                Some(last) => kept.push([input, value.max(last[1])]),
                None => kept.push([input, value]),
            }
        }
        Self {
            shadows: region(self.shadows),
            darks: region(self.darks),
            lights: region(self.lights),
            highlights: region(self.highlights),
            splits: [first, second, third],
            points: kept,
            channels: self.channels,
        }
    }

    /// Whether the curve leaves every value as it is: no region set and no
    /// control point.
    pub fn is_identity(&self) -> bool {
        let held = self.held();
        held.points.is_empty()
            && [held.shadows, held.darks, held.lights, held.highlights]
                .iter()
                .all(|region| *region == 0.0)
    }

    /// The curve at `x`: the regions, then the point curve. Above 1 it
    /// continues along a line (see the module's notes on SDR white); below
    /// 0 it is the curve at 0.
    pub fn map(&self, x: f32) -> f32 {
        self.resolved().map(x)
    }

    /// The regions alone at `x`, from 0 to 1: what the point curve reads.
    pub fn regions(&self, x: f32) -> f32 {
        self.resolved().regions(x)
    }

    /// The control point that lies on the curve at `input`: the regions'
    /// value there and the curve's. A host adds it where a person clicks
    /// the curve or picks a brightness in the picture; it leaves the curve
    /// as it is until it is moved.
    pub fn point_at(&self, input: f32) -> [f32; 2] {
        let resolved = self.resolved();
        let input = input.clamp(0.0, 1.0);
        [resolved.regions(input), resolved.map(input)]
    }

    /// Where a control point is on the curve's graph: the input the regions
    /// take to the point's input, and the point's value. A host draws the
    /// point there.
    pub fn place_of(&self, point: [f32; 2]) -> [f32; 2] {
        let resolved = self.resolved();
        let wanted = point[0].clamp(0.0, 1.0);
        // The regions rise, so halving finds the input.
        let (mut low, mut high) = (0.0_f32, 1.0_f32);
        for _ in 0..32 {
            let middle = 0.5 * (low + high);
            if resolved.regions(middle) < wanted {
                low = middle;
            } else {
                high = middle;
            }
        }
        [0.5 * (low + high), point[1]]
    }

    /// The curve applied to one pixel of a picture in `space`. A pixel that
    /// is not covered (not a number) stays as it is.
    pub fn apply(&self, color: [f32; 3], space: WorkingSpace) -> [f32; 3] {
        self.resolved().apply(color, space)
    }

    /// The curve as both renders apply it.
    pub(crate) fn resolved(&self) -> ResolvedToneCurve {
        let held = self.held();
        let edges = [0.0, held.splits[0], held.splits[1], held.splits[2], 1.0];
        let regions = [held.shadows, held.darks, held.lights, held.highlights];
        let lift =
            std::array::from_fn(|at| regions[at] * REGION_REACH * (edges[at + 1] - edges[at]));
        let knots = knots(&held.points);
        let (white, slope) = knots
            .last()
            .map_or((1.0, 1.0), |[_, value, slope]| (*value, slope.max(1.0)));
        ResolvedToneCurve {
            edges,
            lift,
            knots,
            white,
            slope,
            channels: held.channels,
            identity: held.points.is_empty() && regions.iter().all(|region| *region == 0.0),
        }
    }
}

/// The knots of the point curve through `points`, held and in order: each
/// an input, a value and the curve's slope there, from an input of 0 to an
/// input of 1. Empty with no points, which is the identity.
fn knots(points: &[[f32; 2]]) -> Vec<[f32; 3]> {
    if points.is_empty() {
        return Vec::new();
    }
    let mut placed: Vec<[f32; 2]> = Vec::with_capacity(points.len() + 2);
    // A point at black or white is that end; otherwise the curve starts at
    // black and ends at white.
    if points[0][0] >= POINT_GAP {
        placed.push([0.0, 0.0]);
    }
    placed.extend(points.iter().copied());
    if placed[placed.len() - 1][0] <= 1.0 - POINT_GAP {
        placed.push([1.0, 1.0]);
    }
    let last = placed.len() - 1;
    if placed[0][0] < POINT_GAP {
        placed[0][0] = 0.0;
    }
    if placed[last][0] > 1.0 - POINT_GAP {
        placed[last][0] = 1.0;
    }
    let width = |at: usize| f64::from(placed[at + 1][0] - placed[at][0]);
    let secant = |at: usize| f64::from(placed[at + 1][1] - placed[at][1]) / width(at);
    // An end's slope from its two nearest secants, kept from overshooting.
    let end = |near: usize, far: Option<usize>| -> f64 {
        let Some(far) = far else {
            return secant(near);
        };
        let (h0, h1, m0, m1) = (width(near), width(far), secant(near), secant(far));
        let slope = ((2.0 * h0 + h1) * m0 - h0 * m1) / (h0 + h1);
        if slope * m0 <= 0.0 {
            0.0
        } else if m0 * m1 <= 0.0 && slope.abs() > 3.0 * m0.abs() {
            3.0 * m0
        } else {
            slope
        }
    };
    (0..=last)
        .map(|at| {
            let slope = if at == 0 {
                end(0, (last > 1).then_some(1))
            } else if at == last {
                end(last - 1, (last > 1).then(|| last - 2))
            } else {
                let (before, after) = (secant(at - 1), secant(at));
                if before * after <= 0.0 {
                    0.0
                } else {
                    // Butland's weighted harmonic mean of the two secants.
                    let (h0, h1) = (width(at - 1), width(at));
                    let (w0, w1) = (2.0 * h1 + h0, h1 + 2.0 * h0);
                    (w0 + w1) / (w0 / before + w1 / after)
                }
            };
            [placed[at][0], placed[at][1], slope as f32]
        })
        .collect()
}

/// A [`ToneCurve`] as both renders apply it.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct ResolvedToneCurve {
    /// Black, the three splits and white.
    edges: [f32; 5],
    /// How far each region lifts the middle of its part.
    lift: [f32; 4],
    /// The point curve's knots: an input, a value and a slope each. Empty
    /// for the identity.
    knots: Vec<[f32; 3]>,
    /// The curve's value at white, and the slope it continues with above
    /// it.
    pub(crate) white: f32,
    pub(crate) slope: f32,
    pub(crate) channels: CurveChannels,
    identity: bool,
}

impl ResolvedToneCurve {
    fn regions(&self, x: f32) -> f32 {
        let x = x.clamp(0.0, 1.0);
        let part = (1..4).find(|at| x < self.edges[*at]).unwrap_or(4) - 1;
        let (low, high) = (self.edges[part], self.edges[part + 1]);
        let along = (x - low) / (high - low);
        let bump = 16.0 * along * along * (1.0 - along) * (1.0 - along);
        x + self.lift[part] * bump
    }

    fn points(&self, x: f32) -> f32 {
        if self.knots.len() < 2 {
            return x;
        }
        let after = self
            .knots
            .iter()
            .skip(1)
            .position(|knot| x < knot[0])
            .map_or(self.knots.len() - 1, |at| at + 1);
        let [x0, y0, m0] = self.knots[after - 1];
        let [x1, y1, m1] = self.knots[after];
        let width = x1 - x0;
        let t = ((x - x0) / width).clamp(0.0, 1.0);
        let (t2, t3) = (t * t, t * t * t);
        (2.0 * t3 - 3.0 * t2 + 1.0) * y0
            + (t3 - 2.0 * t2 + t) * width * m0
            + (3.0 * t2 - 2.0 * t3) * y1
            + (t3 - t2) * width * m1
    }

    pub(crate) fn map(&self, x: f32) -> f32 {
        if x.is_nan() {
            return x;
        }
        if x >= 1.0 {
            return self.white + self.slope * (x - 1.0);
        }
        self.points(self.regions(x.max(0.0)))
    }

    /// The curve as a row of the GPU's stretch table: entry `i` of `width`
    /// is the curve's difference from the identity at the square of
    /// `i / (width - 1)`, as the shaders index a row.
    #[cfg_attr(not(feature = "gpu"), allow(dead_code))]
    pub(crate) fn row(&self, width: usize) -> Vec<f32> {
        let last = (width.max(2) - 1) as f32;
        (0..width)
            .map(|entry| {
                let value = (entry as f32 / last).powi(2);
                if self.identity {
                    0.0
                } else {
                    self.points(self.regions(value)) - value
                }
            })
            .collect()
    }

    pub(crate) fn apply(&self, color: [f32; 3], space: WorkingSpace) -> [f32; 3] {
        if self.identity || !color.iter().all(|channel| channel.is_finite()) {
            return color;
        }
        match self.channels {
            CurveChannels::Rgb => color.map(|channel| self.map(channel)),
            CurveChannels::Luminance => {
                let luminance = space.luma(color);
                let mapped = self.map(luminance);
                if luminance <= 1.0e-8 {
                    [mapped; 3]
                } else {
                    let scale = mapped / luminance;
                    color.map(|channel| (channel * scale).max(0.0))
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    const SRGB: WorkingSpace = WorkingSpace::Srgb;

    fn regions(shadows: f32, darks: f32, lights: f32, highlights: f32) -> ToneCurve {
        ToneCurve {
            shadows,
            darks,
            lights,
            highlights,
            ..ToneCurve::default()
        }
    }

    fn with_points(points: &[[f32; 2]]) -> ToneCurve {
        ToneCurve {
            points: points.to_vec(),
            ..ToneCurve::default()
        }
    }

    #[test]
    fn a_curve_at_its_defaults_leaves_the_picture_as_it_is() {
        let curve: ToneCurve = serde_json::from_value(json!({})).unwrap();
        assert_eq!(curve, ToneCurve::default());
        assert_eq!(curve.splits, [0.25, 0.5, 0.75]);
        assert_eq!(curve.channels, CurveChannels::Luminance);
        assert!(curve.is_identity());
        for step in 0..=300 {
            let x = step as f32 / 100.0;
            assert!((curve.map(x) - x).abs() < 1e-6, "{x}");
        }
        for channels in [CurveChannels::Luminance, CurveChannels::Rgb] {
            let curve = ToneCurve {
                channels,
                ..ToneCurve::default()
            };
            for color in [
                [0.0; 3],
                [0.3, 0.2, 0.7],
                [1.7, 1.2, 0.4],
                [f32::NAN, 0.1, 0.1],
            ] {
                let out = curve.apply(color, SRGB);
                assert!(
                    out.iter()
                        .zip(&color)
                        .all(|(a, b)| a.to_bits() == b.to_bits())
                );
            }
            assert_eq!(channels.to_string().parse::<CurveChannels>(), Ok(channels));
        }
        assert!("hue".parse::<CurveChannels>().is_err());
        let rgb: ToneCurve = serde_json::from_value(json!({ "channels": "rgb" })).unwrap();
        assert_eq!(rgb.channels, CurveChannels::Rgb);
    }

    #[test]
    fn a_region_bends_its_part_alone_and_meets_the_others_smoothly() {
        let curve = regions(1.0, 0.0, -1.0, 0.0);
        // The shadows rise within the first quarter, most at its middle.
        assert!((curve.map(0.125) - (0.125 + REGION_REACH * 0.25)).abs() < 1e-6);
        assert!(curve.map(0.05) > 0.05 && curve.map(0.2) > 0.2);
        // The darks and the highlights, not set, are as they were.
        for x in [0.25, 0.3, 0.4, 0.5, 0.75, 0.8, 0.9, 1.0] {
            assert!((curve.map(x) - x).abs() < 1e-6, "{x}");
        }
        // The lights fall within the third quarter.
        assert!((curve.map(0.625) - (0.625 - REGION_REACH * 0.25)).abs() < 1e-6);
        // At a split the curve is continuous and its slope is 1 from both
        // sides, at any splits.
        for splits in [DEFAULT_SPLITS, [0.1, 0.3, 0.6], [0.05, 0.5, 0.95]] {
            let curve = ToneCurve {
                splits,
                ..regions(1.0, -1.0, 1.0, -1.0)
            };
            for split in splits {
                let step = 1e-4;
                let (below, at, above) = (
                    curve.map(split - step),
                    curve.map(split),
                    curve.map(split + step),
                );
                assert!((at - split).abs() < 1e-6, "{splits:?} at {split}");
                assert!(
                    ((at - below) / step - 1.0).abs() < 0.03,
                    "{splits:?} {split}"
                );
                assert!(
                    ((above - at) / step - 1.0).abs() < 0.03,
                    "{splits:?} {split}"
                );
            }
        }
    }

    #[test]
    fn the_curve_rises_at_the_extremes_of_every_setting() {
        let point_sets: [&[[f32; 2]]; 4] = [
            &[],
            &[[0.1, 0.6], [0.2, 0.62], [0.9, 0.65]],
            &[[0.0, 0.2], [0.5, 0.2], [0.6, 0.9], [1.0, 0.9]],
            &[[0.3, 0.05], [0.31, 0.95]],
        ];
        let split_sets = [
            DEFAULT_SPLITS,
            [0.05, 0.10, 0.15],
            [0.85, 0.90, 0.95],
            [0.05, 0.50, 0.95],
            // Out of order and out of range: held to order.
            [0.9, 0.1, 2.0],
        ];
        let ends = [-1.0_f32, 0.0, 1.0];
        for points in point_sets {
            for splits in split_sets {
                for shadows in ends {
                    for darks in ends {
                        for lights in ends {
                            for highlights in ends {
                                let curve = ToneCurve {
                                    splits,
                                    points: points.to_vec(),
                                    ..regions(shadows, darks, lights, highlights)
                                };
                                let resolved = curve.resolved();
                                let mut before = resolved.map(0.0);
                                assert!(before >= 0.0);
                                for step in 1..=6000 {
                                    // Up to white and half as far again.
                                    let x = step as f32 / 4000.0;
                                    let here = resolved.map(x);
                                    assert!(
                                        here >= before - 1e-6,
                                        "{curve:?} turns back at {x}: {before} to {here}"
                                    );
                                    // Without a point curve it rises
                                    // everywhere, never flat.
                                    if points.is_empty() {
                                        assert!(here > before, "{curve:?} is flat at {x}");
                                    }
                                    before = here;
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn the_point_curve_passes_through_each_point_without_overshoot() {
        let points = [[0.1, 0.3], [0.25, 0.32], [0.5, 0.8], [0.8, 0.82]];
        let curve = with_points(&points);
        assert!(curve.map(0.0).abs() < 1e-6 && (curve.map(1.0) - 1.0).abs() < 1e-6);
        for [input, value] in points {
            assert!((curve.map(input) - value).abs() < 1e-5, "{input}");
        }
        // Between two points the curve stays between their values.
        let all: Vec<[f32; 2]> = [[0.0, 0.0]]
            .into_iter()
            .chain(points)
            .chain([[1.0, 1.0]])
            .collect();
        for pair in all.windows(2) {
            for step in 0..=200 {
                let x = pair[0][0] + (pair[1][0] - pair[0][0]) * step as f32 / 200.0;
                let y = curve.map(x);
                assert!(
                    y >= pair[0][1] - 1e-5 && y <= pair[1][1] + 1e-5,
                    "{y} at {x} leaves {pair:?}"
                );
            }
        }
        // A point at black or white moves that end.
        let ends = with_points(&[[0.0, 0.1], [1.0, 0.9]]);
        assert!((ends.map(0.0) - 0.1).abs() < 1e-6 && (ends.map(1.0) - 0.9).abs() < 1e-6);
        assert!((ends.map(0.5) - 0.5).abs() < 1e-5);
        assert!((ends.map(-3.0) - 0.1).abs() < 1e-6);
        // With the regions set, a point is on the graph at its place, and
        // the point found at that place is the point.
        let both = ToneCurve {
            points: points.to_vec(),
            ..regions(1.0, -0.6, 0.8, -1.0)
        };
        for point in points {
            let [input, value] = both.place_of(point);
            assert!((both.regions(input) - point[0]).abs() < 1e-5);
            assert!((both.map(input) - value).abs() < 1e-5, "{point:?}");
            let found = both.point_at(input);
            assert!((found[0] - point[0]).abs() < 1e-5 && (found[1] - point[1]).abs() < 1e-5);
        }
        // A point added on the curve leaves it as it was.
        let mut added = both.clone();
        added.points.push(both.point_at(0.4));
        for step in 0..=100 {
            let x = step as f32 / 100.0;
            assert!((added.map(x) - both.map(x)).abs() < 0.03, "{x}");
        }
    }

    #[test]
    fn values_above_white_stay_in_order_and_are_not_clipped() {
        let curves = [
            regions(1.0, 1.0, 1.0, 1.0),
            regions(-1.0, -1.0, -1.0, -1.0),
            // A steep end: the slope at white is above 1.
            with_points(&[[0.8, 0.4]]),
            // A flat end: the line above white has a slope of 1.
            with_points(&[[0.6, 1.0]]),
            // White brought down.
            with_points(&[[1.0, 0.8]]),
            ToneCurve {
                points: vec![[0.2, 0.5], [0.7, 0.75]],
                ..regions(0.5, -0.5, 1.0, -1.0)
            },
        ];
        for curve in curves {
            let resolved = curve.resolved();
            assert!(resolved.slope >= 1.0, "{curve:?}");
            // Continuous at white.
            assert!((curve.map(1.0) - curve.map(0.999_99)).abs() < 1e-3);
            assert!((curve.map(1.0) - resolved.white).abs() < 1e-6);
            let mut before = curve.map(1.0);
            for step in 1..=300 {
                let x = 1.0 + step as f32 / 100.0;
                let here = curve.map(x);
                // At least as far apart as they were: nothing is clipped.
                assert!(here - before >= 0.01 - 1e-5, "{curve:?} at {x}");
                before = here;
            }
            // A pixel above white, with Luminance and with RGB: brighter
            // stays brighter, in every channel.
            for channels in [CurveChannels::Luminance, CurveChannels::Rgb] {
                let curve = ToneCurve {
                    channels,
                    ..curve.clone()
                };
                let mut last = curve.apply([1.2, 1.0, 0.9], SRGB);
                for step in 1..=100 {
                    let scale = 1.0 + step as f32 / 50.0;
                    let out = curve.apply([1.2, 1.0, 0.9].map(|c| c * scale), SRGB);
                    assert!(SRGB.luma(out) > SRGB.luma(last), "{curve:?} at {scale}");
                    last = out;
                }
                assert!(SRGB.luma(last) > 2.0, "{curve:?}: {last:?}");
            }
        }
        // The steep end continues with its own slope.
        let steep = with_points(&[[0.8, 0.4]]).resolved();
        assert!(steep.slope > 2.0 && (steep.map(1.5) - (1.0 + steep.slope * 0.5)).abs() < 1e-5);
    }

    #[test]
    fn luminance_keeps_a_pixel_s_color_and_rgb_maps_each_channel() {
        let curve = ToneCurve {
            points: vec![[0.3, 0.5]],
            ..regions(0.0, 0.0, 0.6, 0.0)
        };
        let color = [0.5, 0.3, 0.2];
        let out = curve.apply(color, SRGB);
        let luminance = SRGB.luma(color);
        assert!((SRGB.luma(out) - curve.map(luminance)).abs() < 1e-5);
        assert!((out[0] / out[1] - color[0] / color[1]).abs() < 1e-5);
        assert!((out[2] / out[1] - color[2] / color[1]).abs() < 1e-5);
        let rgb = ToneCurve {
            channels: CurveChannels::Rgb,
            ..curve.clone()
        };
        assert_eq!(
            rgb.apply(color, SRGB),
            color.map(|channel| rgb.map(channel))
        );
        // Black takes the curve's value at black as a gray.
        let lifted = with_points(&[[0.0, 0.1]]);
        assert!(
            lifted
                .apply([0.0; 3], SRGB)
                .iter()
                .all(|channel| (channel - 0.1).abs() < 1e-6)
        );
    }

    #[test]
    fn settings_are_held_to_what_the_curve_can_draw() {
        let mut points: Vec<[f32; 2]> = (0..30).map(|at| [at as f32 / 30.0, 0.5]).collect();
        points.insert(0, [f32::NAN, 0.2]);
        let held = ToneCurve {
            shadows: 4.0,
            darks: f32::NAN,
            splits: [0.9, 0.1, f32::NAN],
            points,
            ..ToneCurve::default()
        }
        .held();
        assert_eq!((held.shadows, held.darks), (1.0, 0.0));
        assert!((held.splits[0] - 0.85).abs() < 1e-6);
        assert!((held.splits[1] - 0.90).abs() < 1e-6);
        assert!((held.splits[2] - 0.95).abs() < 1e-6);
        assert_eq!(held.points.len(), MAX_POINTS);
        // Out of order, too close, and falling: in order, apart, rising.
        let held = with_points(&[[0.8, 0.3], [0.2, 0.6], [0.2004, 0.9], [1.4, -2.0]]).held();
        assert_eq!(held.points, vec![[0.2, 0.6], [0.8, 0.6], [1.0, 0.6]]);
    }

    #[test]
    fn the_table_row_gives_the_curve_as_the_gpu_reads_it() {
        let curve = ToneCurve {
            points: vec![[0.05, 0.2], [0.4, 0.6], [0.9, 0.92]],
            ..regions(1.0, -1.0, 0.7, -0.4)
        };
        let resolved = curve.resolved();
        let width = 4096;
        let row = resolved.row(width);
        // The shaders' read: the entry at the square root of the value,
        // with linear filtering, added to the value.
        let read = |value: f32| {
            let place = value.sqrt() * (width - 1) as f32;
            let at = (place.floor() as usize).min(width - 2);
            let part = place - at as f32;
            value + row[at] + (row[at + 1] - row[at]) * part
        };
        let mut largest = 0.0_f32;
        for step in 0..=20_000 {
            let x = step as f32 / 20_000.0;
            largest = largest.max((read(x) - resolved.map(x)).abs());
        }
        assert!(largest < 2e-5, "the row is {largest} from the curve");
        assert!(
            ToneCurve::default()
                .resolved()
                .row(64)
                .iter()
                .all(|v| *v == 0.0)
        );
    }
}
