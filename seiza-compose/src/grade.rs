//! Color mixer and color grading: Lightroom's color panels for a picture.
//!
//! [`ColorMixer`] changes the hue, saturation and luminance of the colors in
//! each of eight ranges of hue ([`HueRange`]). A color between two ranges'
//! centers takes a smooth mix of their settings, so a gradient of hues
//! shows no edge. [`ColorGrading`] tints the shadows, midtones and
//! highlights, each with a hue, a strength and a luminance, and tints the
//! whole picture; Blending sets how far the three tonal ranges overlap and
//! Balance where the shadows end and the highlights begin.
//!
//! # The color model
//!
//! Both work in OKLCh, the polar form of OKLab: a lightness, a chroma and a
//! hue. HSV and HSL were the alternatives. They are cheaper, but their
//! value and lightness are not how bright a color looks: turning a blue's
//! hue to yellow in HSV makes it several times brighter, and scaling its
//! saturation moves its luminance. OKLab's lightness follows what the eye
//! sees closely, so a hue turned or a chroma scaled at one lightness leaves
//! the picture's brightness nearly as it was, and its hue is even enough
//! around the circle that a range's falloff is as wide as it looks.
//!
//! A picture's values are on the sRGB curve in its working space
//! ([`WorkingSpace`]). A pixel is decoded to light, taken to OKLab through
//! the space's primaries, changed, and brought back. A result with a
//! negative channel, a color outside the working space, is desaturated
//! toward the gray of its luminance until no channel is negative
//! ([`crate::space::within_gamut`]), with the space's luminance weights.
//!
//! A range's center is the OKLab hue of that color at full strength in
//! sRGB, whatever the working space: red is the same red in a wider space.
//!
//! # Above SDR white
//!
//! The extended sRGB curve and OKLab are both defined past white, so no
//! control clips, and a pixel above white is changed by the same rule as
//! one beneath it:
//!
//! - A hue shift, a saturation change and a tint keep the pixel's OKLab
//!   lightness, so the brighter of two pixels stays the brighter.
//! - A luminance change multiplies the pixel's light, so it keeps the order
//!   of two pixels of one color and reaches as far above white as the
//!   factor takes it. [`ColorGrading`] reads a pixel above white as a
//!   highlight in full, so every such pixel gets one factor.
//!
//! Neither step limits its result to the picture's peak; a host presents
//! and saves values up to it, as it does after an Exposure adjustment.

use crate::space::{self, WorkingSpace};
use crate::tone::{extended_srgb_decode, extended_srgb_encode};
use serde::{Deserialize, Serialize};
use std::fmt;
use std::str::FromStr;

/// One of the eight ranges of hue a [`ColorMixer`] changes, in order
/// around the hue circle.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum HueRange {
    Red,
    Orange,
    Yellow,
    Green,
    Aqua,
    Blue,
    Purple,
    Magenta,
}

/// Each range's center: the OKLab hue, in degrees, of the color at full
/// strength in sRGB (orange is red with half of green, purple blue with
/// half of red). They rise around the circle, so a range's neighbors are
/// the entries beside it.
const CENTERS: [f32; 8] = [29.23, 52.78, 109.77, 142.50, 194.77, 264.05, 293.77, 328.36];

/// The ratio of chroma to lightness at which a color counts as colored in
/// full for a mixer's luminance change. A gray has no hue, so the change
/// fades to nothing toward gray: without that, noise around gray would
/// take a different luminance at each pixel.
const NEUTRAL: f32 = 0.06;
/// The most stops a mixer's Luminance at 1 brightens a color.
const MIXER_STOPS: f32 = 1.0;
/// The chroma, as a share of a pixel's lightness, that a grading
/// Saturation of 1 adds: a gray becomes about as colorful as a pastel.
const TINT: f32 = 0.12;
/// The most stops a grading Luminance at 1 brightens its tonal range. Half
/// a stop: at the default Blending, opposite settings on two neighboring
/// ranges still leave a gray ramp rising.
const GRADE_STOPS: f32 = 0.5;
/// The width of the ramp between two tonal ranges at a Blending of 0, and
/// how much a Blending of 1 adds to it, as shares of the range from black
/// to white.
const EDGE: f32 = 0.2;
const EDGE_REACH: f32 = 0.6;
/// How far a Balance of 1 moves the middle of the tonal ranges: to this
/// much above or below half.
const BALANCE_REACH: f32 = 0.3;

/// A hue on the familiar color wheel, in degrees (red at 0, yellow at 60,
/// green at 120, cyan at 180, blue at 240, magenta at 300), as the OKLab
/// hue of that color: the wheel's six colors at their own hues, and a line
/// between each pair.
const WHEEL: [f32; 7] = [29.23, 109.77, 142.50, 194.77, 264.05, 328.36, 389.23];

impl HueRange {
    /// Every range, in order around the hue circle from red.
    pub const ALL: [HueRange; 8] = [
        HueRange::Red,
        HueRange::Orange,
        HueRange::Yellow,
        HueRange::Green,
        HueRange::Aqua,
        HueRange::Blue,
        HueRange::Purple,
        HueRange::Magenta,
    ];

    /// The OKLab hue at the middle of the range, in degrees from 0 to 360.
    pub fn center(self) -> f32 {
        CENTERS[self as usize]
    }

    /// How much of the range a color of OKLab hue `hue`, in degrees, is in:
    /// 1 at the range's center, falling smoothly to 0 at each neighbor's
    /// center. The eight ranges' weights add up to 1 at every hue.
    pub fn weight(self, hue: f32) -> f32 {
        let (first, second, share) = between(hue.rem_euclid(360.0));
        let mut weight = 0.0;
        if first == self as usize {
            weight += 1.0 - share;
        }
        if second == self as usize {
            weight += share;
        }
        weight
    }
}

impl fmt::Display for HueRange {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::Red => "red",
            Self::Orange => "orange",
            Self::Yellow => "yellow",
            Self::Green => "green",
            Self::Aqua => "aqua",
            Self::Blue => "blue",
            Self::Purple => "purple",
            Self::Magenta => "magenta",
        })
    }
}

/// A word that is not one of the hue ranges.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UnknownHueRange(pub String);

impl fmt::Display for UnknownHueRange {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{:?} is not a hue range", self.0)
    }
}

impl std::error::Error for UnknownHueRange {}

impl FromStr for HueRange {
    type Err = UnknownHueRange;

    fn from_str(word: &str) -> Result<Self, Self::Err> {
        Self::ALL
            .into_iter()
            .find(|range| range.to_string() == word)
            .ok_or_else(|| UnknownHueRange(word.to_string()))
    }
}

/// The two ranges a hue from 0 to 360 degrees lies between, as places in
/// [`CENTERS`], and the second one's share of it: 0 at the first range's
/// center, 1 at the second's, with no slope at either.
fn between(hue: f32) -> (usize, usize, f32) {
    // Below the first center, the hue is past the last one.
    let hue = if hue < CENTERS[0] { hue + 360.0 } else { hue };
    let mut first = CENTERS.len() - 1;
    for (index, center) in CENTERS.iter().enumerate().skip(1) {
        if hue < *center {
            first = index - 1;
            break;
        }
    }
    let second = (first + 1) % CENTERS.len();
    let low = CENTERS[first];
    let high = if second == 0 {
        CENTERS[0] + 360.0
    } else {
        CENTERS[second]
    };
    (first, second, smoothstep(low, high, hue))
}

/// What a [`ColorMixer`] does to one range of hue. Every control at 0
/// leaves the range's colors as they are.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct HueAdjust {
    /// From -1 to 1. At 1 a color at the range's center takes the hue of
    /// the next range's center (red turns orange); at -1, of the one
    /// before (red turns magenta). The color keeps its OKLab lightness and
    /// chroma, above SDR white as beneath it.
    pub hue: f32,
    /// From -1 to 1: the chroma times `1 + saturation`, so -1 is gray and 1
    /// twice as colorful. The color keeps its lightness and hue, above SDR
    /// white as beneath it.
    pub saturation: f32,
    /// From -1 to 1: the color's light times 2 to this many stops, less
    /// for a color near gray. A multiple, so a value above SDR white stays
    /// above it and is not clipped.
    pub luminance: f32,
}

/// Each control of a [`HueAdjust`]: its field name, its label and its
/// range.
pub const MIXER_CONTROLS: [(&str, &str, f32, f32); 3] = [
    ("hue", "Hue", -1.0, 1.0),
    ("saturation", "Saturation", -1.0, 1.0),
    ("luminance", "Luminance", -1.0, 1.0),
];

impl HueAdjust {
    fn held(self) -> Self {
        let hold = |value: f32| {
            if value.is_finite() {
                value.clamp(-1.0, 1.0)
            } else {
                0.0
            }
        };
        Self {
            hue: hold(self.hue),
            saturation: hold(self.saturation),
            luminance: hold(self.luminance),
        }
    }
}

/// The settings of a color mixer: a [`HueAdjust`] for each [`HueRange`].
/// The default leaves the picture as it is; a range left out of the
/// serialized form is at its default.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ColorMixer {
    pub red: HueAdjust,
    pub orange: HueAdjust,
    pub yellow: HueAdjust,
    pub green: HueAdjust,
    pub aqua: HueAdjust,
    pub blue: HueAdjust,
    pub purple: HueAdjust,
    pub magenta: HueAdjust,
}

impl ColorMixer {
    /// The settings of one range.
    pub fn range(&self, range: HueRange) -> HueAdjust {
        self.ranges()[range as usize]
    }

    /// The settings of one range, to change.
    pub fn range_mut(&mut self, range: HueRange) -> &mut HueAdjust {
        match range {
            HueRange::Red => &mut self.red,
            HueRange::Orange => &mut self.orange,
            HueRange::Yellow => &mut self.yellow,
            HueRange::Green => &mut self.green,
            HueRange::Aqua => &mut self.aqua,
            HueRange::Blue => &mut self.blue,
            HueRange::Purple => &mut self.purple,
            HueRange::Magenta => &mut self.magenta,
        }
    }

    /// Every range's settings, in the order of [`HueRange::ALL`].
    fn ranges(&self) -> [HueAdjust; 8] {
        [
            self.red,
            self.orange,
            self.yellow,
            self.green,
            self.aqua,
            self.blue,
            self.purple,
            self.magenta,
        ]
    }

    /// The same settings with each control held to its range.
    pub fn held(self) -> Self {
        let mut held = self;
        for range in HueRange::ALL {
            *held.range_mut(range) = self.range(range).held();
        }
        held
    }

    /// The mixer applied to one pixel of a picture in `space`. A pixel that
    /// is not covered (not a number) stays as it is.
    pub fn apply(&self, color: [f32; 3], space: WorkingSpace) -> [f32; 3] {
        self.resolved().apply(color, &Oklab::of(space))
    }

    /// The mixer as both renders apply it.
    pub(crate) fn resolved(&self) -> ResolvedMixer {
        let ranges = self.held().ranges();
        let count = CENTERS.len();
        let mut resolved = ResolvedMixer {
            shift: [0.0; 8],
            gain: [1.0; 8],
            stops: [0.0; 8],
        };
        for (index, range) in ranges.iter().enumerate() {
            // The way to the next center, or back to the one before.
            let next = (CENTERS[(index + 1) % count] - CENTERS[index]).rem_euclid(360.0);
            let before = (CENTERS[index] - CENTERS[(index + count - 1) % count]).rem_euclid(360.0);
            let turn = if range.hue >= 0.0 { next } else { before };
            resolved.shift[index] = (range.hue * turn).to_radians();
            resolved.gain[index] = 1.0 + range.saturation;
            resolved.stops[index] = MIXER_STOPS * range.luminance;
        }
        resolved
    }
}

/// A [`ColorMixer`] as both renders apply it: for each range, the turn of
/// the hue in radians, the factor of the chroma and the stops of light.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct ResolvedMixer {
    shift: [f32; 8],
    gain: [f32; 8],
    stops: [f32; 8],
}

impl ResolvedMixer {
    /// The mixer as the shaders read it: the eight turns, then the eight
    /// factors, then the eight stops.
    #[cfg_attr(not(feature = "gpu"), allow(dead_code))]
    pub(crate) fn packed(&self) -> [f32; 24] {
        let mut packed = [0.0; 24];
        packed[..8].copy_from_slice(&self.shift);
        packed[8..16].copy_from_slice(&self.gain);
        packed[16..].copy_from_slice(&self.stops);
        packed
    }

    pub(crate) fn apply(&self, color: [f32; 3], ok: &Oklab) -> [f32; 3] {
        if !color.iter().all(|channel| channel.is_finite()) {
            return color;
        }
        let [lightness, a, b] = ok.lab(color);
        let chroma = (a * a + b * b).sqrt();
        // A gray has no hue, and black no color.
        if chroma <= 0.0 || lightness <= 0.0 {
            return color;
        }
        let (first, second, share) = between(hue_of(a, b));
        let at = |values: &[f32; 8]| mix(values[first], values[second], share);
        let (shift, gain, stops) = (at(&self.shift), at(&self.gain), at(&self.stops));
        if shift == 0.0 && gain == 1.0 && stops == 0.0 {
            return color;
        }
        let colored = smoothstep(0.0, NEUTRAL, chroma / lightness);
        // A factor of the light is its cube root on each of OKLab's axes.
        let scale = (stops * colored / 3.0).exp2();
        let (sin, cos) = shift.sin_cos();
        ok.color([
            lightness * scale,
            gain * scale * (a * cos - b * sin),
            gain * scale * (a * sin + b * cos),
        ])
    }
}

/// What a [`ColorGrading`] does to one tonal range, or to the whole
/// picture. A saturation and a luminance of 0 leave it as it is.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Grade {
    /// The tint's hue on the color wheel, in degrees from 0 to 360: red at
    /// 0, yellow at 60, green at 120, cyan at 180, blue at 240, magenta at
    /// 300.
    pub hue: f32,
    /// The tint's strength, from 0 to 1: chroma of that hue added to each
    /// pixel in proportion to its lightness. The pixel keeps its OKLab
    /// lightness, above SDR white as beneath it, where it gets the same
    /// share of chroma.
    pub saturation: f32,
    /// From -1 to 1: the light times 2 to half this many stops. A
    /// multiple, so a value above SDR white stays above it and is not
    /// clipped.
    pub luminance: f32,
}

/// Each control of a [`Grade`]: its field name, its label and its range.
pub const GRADE_CONTROLS: [(&str, &str, f32, f32); 3] = [
    ("hue", "Hue", 0.0, 360.0),
    ("saturation", "Saturation", 0.0, 1.0),
    ("luminance", "Luminance", -1.0, 1.0),
];
/// [`ColorGrading::blending`]: its field name, its label and its range.
pub const BLENDING: (&str, &str, f32, f32) = ("blending", "Blending", 0.0, 1.0);
/// [`ColorGrading::balance`]: its field name, its label and its range.
pub const BALANCE: (&str, &str, f32, f32) = ("balance", "Balance", -1.0, 1.0);

impl Grade {
    fn held(self) -> Self {
        let hold = |value: f32, low: f32, high: f32| {
            if value.is_finite() {
                value.clamp(low, high)
            } else {
                0.0
            }
        };
        Self {
            hue: if self.hue.is_finite() {
                // 360 itself stays, the top of the control; it is 0's hue.
                if self.hue == 360.0 {
                    360.0
                } else {
                    self.hue.rem_euclid(360.0)
                }
            } else {
                0.0
            },
            saturation: hold(self.saturation, 0.0, 1.0),
            luminance: hold(self.luminance, -1.0, 1.0),
        }
    }

    /// The tint as chroma on OKLab's two color axes for a pixel of
    /// lightness 1, and the stops of light.
    fn resolved(self) -> [f32; 3] {
        let held = self.held();
        let sector = held.hue / 60.0;
        let from = sector.floor().min(5.0);
        let low = WHEEL[from as usize];
        let high = WHEEL[from as usize + 1];
        let hue = mix(low, high, sector - from).to_radians();
        let chroma = TINT * held.saturation;
        [
            chroma * hue.cos(),
            chroma * hue.sin(),
            GRADE_STOPS * held.luminance,
        ]
    }
}

/// The settings of a color grading: a [`Grade`] for the shadows, the
/// midtones, the highlights and the whole picture, and how the three tonal
/// ranges divide the picture. The default leaves the picture as it is; a
/// setting left out of the serialized form is at its default.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ColorGrading {
    pub shadows: Grade,
    pub midtones: Grade,
    pub highlights: Grade,
    /// A tint and a luminance for every pixel alike.
    pub global: Grade,
    /// How far the three tonal ranges overlap, from 0 to 1. At 0 the
    /// shadows end a fifth of the way up from black and the highlights
    /// start a fifth below white; at 1 each reaches four fifths of the way
    /// across, and most tones get some of all three.
    pub blending: f32,
    /// Where the shadows end and the highlights begin, from -1 to 1. Above
    /// 0 more of the picture counts as highlights; below 0, as shadows.
    pub balance: f32,
}

impl Default for ColorGrading {
    fn default() -> Self {
        Self {
            shadows: Grade::default(),
            midtones: Grade::default(),
            highlights: Grade::default(),
            global: Grade::default(),
            blending: Self::DEFAULT_BLENDING,
            balance: 0.0,
        }
    }
}

impl ColorGrading {
    /// The Blending of a grading that sets none: each tonal range ends
    /// where the one after next begins.
    pub const DEFAULT_BLENDING: f32 = 0.5;

    /// The same settings with each control held to its range.
    pub fn held(self) -> Self {
        Self {
            shadows: self.shadows.held(),
            midtones: self.midtones.held(),
            highlights: self.highlights.held(),
            global: self.global.held(),
            blending: if self.blending.is_finite() {
                self.blending.clamp(0.0, 1.0)
            } else {
                Self::DEFAULT_BLENDING
            },
            balance: if self.balance.is_finite() {
                self.balance.clamp(-1.0, 1.0)
            } else {
                0.0
            },
        }
    }

    /// How much of the shadows, the midtones and the highlights a pixel of
    /// this luminance is in, each from 0 to 1. The three add up to 1 at
    /// any Blending and Balance. A luminance above SDR white is a
    /// highlight in full, and one below 0 a shadow.
    pub fn weights(&self, luminance: f32) -> [f32; 3] {
        self.resolved().weights(luminance)
    }

    /// The grading applied to one pixel of a picture in `space`. A pixel
    /// that is not covered (not a number) stays as it is.
    pub fn apply(&self, color: [f32; 3], space: WorkingSpace) -> [f32; 3] {
        self.resolved().apply(color, &Oklab::of(space))
    }

    /// The grading as both renders apply it.
    pub(crate) fn resolved(&self) -> ResolvedGrading {
        let held = self.held();
        ResolvedGrading {
            ranges: [
                held.shadows.resolved(),
                held.midtones.resolved(),
                held.highlights.resolved(),
                held.global.resolved(),
            ],
            edge: EDGE + EDGE_REACH * held.blending,
            middle: 0.5 + BALANCE_REACH * held.balance,
        }
    }
}

/// A [`ColorGrading`] as both renders apply it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct ResolvedGrading {
    /// For the shadows, the midtones, the highlights and the whole
    /// picture: the tint on OKLab's two color axes for a pixel of
    /// lightness 1, and the stops of light.
    ranges: [[f32; 3]; 4],
    /// The width of the ramp out of the shadows and into the highlights.
    edge: f32,
    /// Where a luminance of one half is placed among the ranges.
    middle: f32,
}

impl ResolvedGrading {
    /// The grading as the shaders read it: four numbers for each of the
    /// shadows, midtones, highlights and whole picture (the tint's two
    /// axes, the stops, and a spare), then the edge and the middle.
    #[cfg_attr(not(feature = "gpu"), allow(dead_code))]
    pub(crate) fn packed(&self) -> [f32; 24] {
        let mut packed = [0.0; 24];
        for (slot, range) in packed.as_chunks_mut::<4>().0.iter_mut().zip(&self.ranges) {
            slot[..3].copy_from_slice(range);
        }
        packed[16] = self.edge;
        packed[17] = self.middle;
        packed
    }

    fn weights(&self, luminance: f32) -> [f32; 3] {
        let tone = if luminance.is_nan() {
            0.0
        } else {
            luminance.clamp(0.0, 1.0)
        };
        // Schlick's bias: one half goes to `middle`, and the ends stay.
        let placed = tone / ((1.0 / self.middle - 2.0) * (1.0 - tone) + 1.0);
        let shadows = 1.0 - smoothstep(0.0, self.edge, placed);
        let highlights = smoothstep(1.0 - self.edge, 1.0, placed);
        [shadows, 1.0 - shadows - highlights, highlights]
    }

    pub(crate) fn apply(&self, color: [f32; 3], ok: &Oklab) -> [f32; 3] {
        if !color.iter().all(|channel| channel.is_finite()) {
            return color;
        }
        let [shadows, midtones, highlights] = self.weights(ok.space.luma(color));
        let [dark, middle, bright, all] = self.ranges;
        let of = |axis: usize| {
            shadows * dark[axis] + midtones * middle[axis] + highlights * bright[axis] + all[axis]
        };
        let (tint_a, tint_b, stops) = (of(0), of(1), of(2));
        if tint_a == 0.0 && tint_b == 0.0 && stops == 0.0 {
            return color;
        }
        let [lightness, a, b] = ok.lab(color);
        // A factor of the light is its cube root on each of OKLab's axes.
        let scale = (stops / 3.0).exp2();
        ok.color([
            lightness * scale,
            scale * (a + lightness * tint_a),
            scale * (b + lightness * tint_b),
        ])
    }
}

/// CIE XYZ to the cone responses OKLab starts from, by rows.
const XYZ_TO_LMS: [[f32; 3]; 3] = [
    [0.818_933, 0.361_866_74, -0.128_859_71],
    [0.032_984_544, 0.929_311_9, 0.036_145_64],
    [0.048_200_3, 0.264_366_27, 0.633_851_7],
];
/// The cube roots of the cone responses to OKLab's lightness and two color
/// axes, by rows.
const LMS_TO_LAB: [[f32; 3]; 3] = [
    [0.210_454_26, 0.793_617_8, -0.004_072_047],
    [1.977_998_5, -2.428_592_2, 0.450_593_7],
    [0.025_904_037, 0.782_771_77, -0.808_675_77],
];
/// OKLab to the cube roots of the cone responses, by rows.
const LAB_TO_LMS: [[f32; 3]; 3] = [
    [1.0, 0.396_337_78, 0.215_803_76],
    [1.0, -0.105_561_346, -0.063_854_17],
    [1.0, -0.089_484_18, -1.291_485_5],
];

/// The way between a working space's values and OKLab.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Oklab {
    space: WorkingSpace,
    /// Linear light in the space to OKLab's cone responses, by rows, each
    /// row adding up to 1 so the space's white has no chroma.
    pub(crate) to_lms: [[f32; 3]; 3],
    /// The cone responses to linear light in the space, by rows.
    pub(crate) from_lms: [[f32; 3]; 3],
}

impl Oklab {
    pub(crate) fn of(space: WorkingSpace) -> Self {
        let to_lms = space::multiply(XYZ_TO_LMS, space.to_xyz()).map(|row| {
            let sum: f32 = row.iter().sum();
            row.map(|value| value / sum)
        });
        Self {
            space,
            to_lms,
            from_lms: space::inverse(to_lms),
        }
    }

    /// A pixel's OKLab lightness and two color axes. A channel below 0 is
    /// read as 0.
    fn lab(&self, color: [f32; 3]) -> [f32; 3] {
        let light = color.map(extended_srgb_decode);
        let roots = space::apply(self.to_lms, light).map(|cone| cone.max(0.0).cbrt());
        space::apply(LMS_TO_LAB, roots)
    }

    /// The pixel of an OKLab color, brought inside the working space.
    fn color(&self, lab: [f32; 3]) -> [f32; 3] {
        let cones = space::apply(LAB_TO_LMS, lab).map(|root| root * root * root);
        let light = space::apply(self.from_lms, cones);
        space::within_gamut(light, self.space.luma_weights()).map(extended_srgb_encode)
    }
}

/// The hue of a color on OKLab's two axes, in degrees from 0 to 360.
fn hue_of(a: f32, b: f32) -> f32 {
    let hue = b.atan2(a).to_degrees();
    if hue < 0.0 { hue + 360.0 } else { hue }
}

fn mix(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    const SRGB: WorkingSpace = WorkingSpace::Srgb;
    const WIDE: WorkingSpace = WorkingSpace::Rec2020;

    fn close(a: [f32; 3], b: [f32; 3], tolerance: f32) -> bool {
        a.iter().zip(&b).all(|(a, b)| (a - b).abs() <= tolerance)
    }

    /// A pixel's OKLab lightness, chroma and hue in degrees.
    fn lch(color: [f32; 3], space: WorkingSpace) -> [f32; 3] {
        let [lightness, a, b] = Oklab::of(space).lab(color);
        [lightness, (a * a + b * b).sqrt(), hue_of(a, b)]
    }

    /// The pixel of an OKLab lightness, chroma and hue in degrees.
    fn pixel(lightness: f32, chroma: f32, hue: f32, space: WorkingSpace) -> [f32; 3] {
        let hue = hue.to_radians();
        Oklab::of(space).color([lightness, chroma * hue.cos(), chroma * hue.sin()])
    }

    fn mixer(range: HueRange, adjust: HueAdjust) -> ColorMixer {
        let mut mixer = ColorMixer::default();
        *mixer.range_mut(range) = adjust;
        mixer
    }

    /// The shortest way around the circle between two hues, in degrees.
    fn apart(a: f32, b: f32) -> f32 {
        let turn = (a - b).rem_euclid(360.0);
        turn.min(360.0 - turn)
    }

    #[test]
    fn settings_at_their_defaults_leave_the_picture_as_it_is() {
        let mixer: ColorMixer = serde_json::from_value(json!({})).unwrap();
        assert_eq!(mixer, ColorMixer::default());
        let grading: ColorGrading = serde_json::from_value(json!({})).unwrap();
        assert_eq!(grading, ColorGrading::default());
        assert_eq!(grading.blending, 0.5);
        for space in [SRGB, WIDE] {
            for color in [
                [0.0, 0.0, 0.0],
                [0.3, 0.3, 0.3],
                [0.9, 0.2, 0.1],
                [0.05, 0.4, 0.8],
                [1.6, 1.2, 0.4],
                [f32::NAN, 0.2, 0.2],
            ] {
                let same = |out: [f32; 3]| {
                    out.iter()
                        .zip(&color)
                        .all(|(a, b)| a.to_bits() == b.to_bits())
                };
                assert!(same(mixer.apply(color, space)), "{color:?}");
                assert!(same(grading.apply(color, space)), "{color:?}");
            }
        }
        // A range left out is at its default; one given keeps its others.
        let partly: ColorMixer =
            serde_json::from_value(json!({ "green": { "hue": -0.5 } })).unwrap();
        assert_eq!(partly.green.hue, -0.5);
        assert_eq!(partly.green.saturation, 0.0);
        assert_eq!(partly.red, HueAdjust::default());
    }

    #[test]
    fn a_range_s_center_is_its_color_s_hue_in_srgb() {
        let colors = [
            [1.0, 0.0, 0.0],
            [1.0, 0.5, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 1.0, 1.0],
            [0.0, 0.0, 1.0],
            [0.5, 0.0, 1.0],
            [1.0, 0.0, 1.0],
        ];
        for (range, color) in HueRange::ALL.into_iter().zip(colors) {
            let hue = lch(color, SRGB)[2];
            assert!(
                (hue - range.center()).abs() < 0.05,
                "{range}: {hue} against {}",
                range.center()
            );
            assert_eq!(range.to_string().parse::<HueRange>(), Ok(range));
        }
        assert!("teal".parse::<HueRange>().is_err());
        // The wheel's six colors are at those hues too.
        for (index, range) in [0, 2, 3, 4, 5, 7].into_iter().enumerate() {
            assert_eq!(WHEEL[index], HueRange::ALL[range].center());
        }
        assert_eq!(WHEEL[6], WHEEL[0] + 360.0);
        // A gray has no chroma in any space.
        for space in [SRGB, WorkingSpace::DisplayP3, WIDE] {
            for gray in [0.2, 1.0, 1.8] {
                assert!(lch([gray; 3], space)[1] < 2e-5, "{space:?} {gray}");
            }
        }
    }

    #[test]
    fn a_range_s_falloff_is_continuous_and_the_ranges_add_up_to_one() {
        let steps = 36_000;
        let hue = |step: usize| step as f32 * 360.0 / steps as f32;
        for range in HueRange::ALL {
            assert!((range.weight(range.center()) - 1.0).abs() < 1e-6, "{range}");
            for other in HueRange::ALL {
                if other != range {
                    assert!(range.weight(other.center()) < 1e-6, "{range} at {other}");
                }
            }
            let mut largest = 0.0_f32;
            for step in 0..steps {
                let (here, next) = (range.weight(hue(step)), range.weight(hue(step + 1)));
                assert!((0.0..=1.0).contains(&here));
                largest = largest.max((next - here).abs());
            }
            // The narrowest gap is 23.55 degrees, where a hundredth of a
            // degree moves a weight by 0.00064 at most.
            assert!(largest < 1e-3, "{range}: a step of {largest}");
            // No slope at the center or at a neighbor's: no corner there.
            let near = range.weight(range.center() + 0.05);
            assert!(1.0 - near < 2e-5, "{range}: {near}");
        }
        for step in 0..steps {
            let sum: f32 = HueRange::ALL
                .into_iter()
                .map(|range| range.weight(hue(step)))
                .sum();
            assert!((sum - 1.0).abs() < 1e-6, "{}: {sum}", hue(step));
        }
        // The hue wraps.
        assert_eq!(
            HueRange::Red.weight(10.0),
            HueRange::Red.weight(370.0 - 720.0)
        );
        assert!(HueRange::Magenta.weight(10.0) > 0.0 && HueRange::Red.weight(10.0) > 0.0);
    }

    #[test]
    fn a_sweep_of_hues_shows_no_edge_under_a_mixer() {
        let mixer = ColorMixer {
            red: HueAdjust {
                hue: 0.6,
                saturation: -0.5,
                luminance: 0.4,
            },
            green: HueAdjust {
                hue: -1.0,
                saturation: 0.8,
                luminance: -1.0,
            },
            blue: HueAdjust {
                hue: 0.3,
                saturation: 1.0,
                luminance: 1.0,
            },
            ..ColorMixer::default()
        };
        let steps = 7200;
        let at = |step: usize| {
            let hue = step as f32 * 360.0 / steps as f32;
            mixer.apply(pixel(0.6, 0.06, hue, WIDE), WIDE)
        };
        let mut largest = 0.0_f32;
        let mut before = at(0);
        for step in 1..=steps {
            let here = at(step);
            for channel in 0..3 {
                largest = largest.max((here[channel] - before[channel]).abs());
            }
            before = here;
        }
        assert!(largest < 2e-3, "a step of {largest} between hues");
    }

    #[test]
    fn a_mixer_s_controls_change_their_range_alone() {
        let green = pixel(0.7, 0.1, HueRange::Green.center(), WIDE);
        let blue = pixel(0.5, 0.1, HueRange::Blue.center(), WIDE);
        let [lightness, chroma, _] = lch(green, WIDE);
        // Hue: toward the next range's center, or the one before.
        for (hue, wanted) in [(1.0, HueRange::Aqua), (-1.0, HueRange::Yellow)] {
            let turned = mixer(
                HueRange::Green,
                HueAdjust {
                    hue,
                    ..HueAdjust::default()
                },
            );
            let out = lch(turned.apply(green, WIDE), WIDE);
            assert!(apart(out[2], wanted.center()) < 0.1, "{out:?}");
            // The lightness and the chroma stay.
            assert!((out[0] - lightness).abs() < 1e-4, "{out:?}");
            assert!((out[1] - chroma).abs() < 1e-4, "{out:?}");
            assert_eq!(turned.apply(blue, WIDE), blue);
        }
        // Saturation: gray at -1, twice the chroma at 1.
        let saturation = |saturation| {
            let mixer = mixer(
                HueRange::Green,
                HueAdjust {
                    saturation,
                    ..HueAdjust::default()
                },
            );
            assert_eq!(mixer.apply(blue, WIDE), blue);
            lch(mixer.apply(green, WIDE), WIDE)
        };
        assert!(saturation(-1.0)[1] < 1e-4);
        assert!((saturation(1.0)[1] - 2.0 * chroma).abs() < 2e-4);
        assert!((saturation(1.0)[0] - lightness).abs() < 1e-4);
        // Luminance: a stop of light at 1, with the color kept.
        let brighter = mixer(
            HueRange::Green,
            HueAdjust {
                luminance: 1.0,
                ..HueAdjust::default()
            },
        );
        let out = brighter.apply(green, WIDE);
        for channel in 0..3 {
            let ratio = extended_srgb_decode(out[channel]) / extended_srgb_decode(green[channel]);
            assert!((ratio - 2.0).abs() < 2e-3, "{ratio}");
        }
        assert_eq!(brighter.apply(blue, WIDE), blue);
        // A gray has no hue: no range changes it, and a color near gray
        // gets little of a luminance change.
        let every = ColorMixer {
            red: HueAdjust {
                hue: 1.0,
                saturation: 1.0,
                luminance: 1.0,
            },
            ..ColorMixer::default()
        };
        assert!(close(every.apply([0.4; 3], WIDE), [0.4; 3], 1e-5));
        let faint = pixel(0.6, 0.6 * NEUTRAL * 0.1, HueRange::Red.center(), WIDE);
        let lifted = every.apply(faint, WIDE);
        assert!(close(lifted, faint, 0.02), "{faint:?} to {lifted:?}");
    }

    #[test]
    fn a_mixer_gives_the_same_color_in_every_space() {
        let mixer = ColorMixer {
            orange: HueAdjust {
                hue: -0.6,
                saturation: 0.4,
                luminance: -0.3,
            },
            aqua: HueAdjust {
                hue: 0.5,
                saturation: -0.4,
                luminance: 0.5,
            },
            ..ColorMixer::default()
        };
        for color in [[0.8, 0.5, 0.3], [0.3, 0.6, 0.65], [1.4, 1.0, 0.7]] {
            let narrow = mixer.apply(color, SRGB);
            let wide = WIDE.convert(mixer.apply(SRGB.convert(color, WIDE), WIDE), SRGB);
            assert!(close(narrow, wide, 2e-3), "{narrow:?} against {wide:?}");
        }
    }

    #[test]
    fn the_tonal_ranges_add_up_to_one_at_any_blending_and_balance() {
        for blending in [0.0, 0.25, 0.5, 0.75, 1.0, 7.0] {
            for balance in [-1.0, -0.5, 0.0, 0.3, 1.0, -9.0] {
                let grading = ColorGrading {
                    blending,
                    balance,
                    ..ColorGrading::default()
                };
                let mut before = grading.weights(0.0);
                assert_eq!(before, [1.0, 0.0, 0.0]);
                for step in 0..=1000 {
                    let luminance = step as f32 / 1000.0;
                    let weights = grading.weights(luminance);
                    let sum: f32 = weights.iter().sum();
                    assert!(
                        (sum - 1.0).abs() < 1e-6,
                        "{blending} {balance}: {weights:?}"
                    );
                    assert!(
                        weights.iter().all(|weight| (-1e-6..=1.0).contains(weight)),
                        "{blending} {balance}: {weights:?}"
                    );
                    // The shadows only fall and the highlights only rise,
                    // with no jump.
                    assert!(weights[0] <= before[0] + 1e-6 && weights[2] >= before[2] - 1e-6);
                    assert!((weights[0] - before[0]).abs() < 0.04);
                    assert!((weights[2] - before[2]).abs() < 0.04);
                    before = weights;
                }
                assert_eq!(grading.weights(1.0), [0.0, 0.0, 1.0]);
                // Above white is a highlight in full; below black, a shadow.
                assert_eq!(grading.weights(2.5), [0.0, 0.0, 1.0]);
                assert_eq!(grading.weights(-0.5), [1.0, 0.0, 0.0]);
            }
        }
        // Balance above 0 gives the highlights more of the picture, and
        // Blending more overlap.
        let balanced = |balance| {
            ColorGrading {
                balance,
                ..ColorGrading::default()
            }
            .weights(0.4)
        };
        assert!(balanced(0.8)[2] > balanced(0.0)[2] && balanced(-0.8)[0] > balanced(0.0)[0]);
        let blended = |blending| {
            ColorGrading {
                blending,
                ..ColorGrading::default()
            }
            .weights(0.5)
        };
        assert_eq!(blended(0.0), [0.0, 1.0, 0.0]);
        assert!(blended(1.0)[0] > 0.2 && blended(1.0)[2] > 0.2);
    }

    #[test]
    fn a_grade_tints_its_tonal_range_and_keeps_the_lightness() {
        let tint = |hue: f32| Grade {
            hue,
            saturation: 1.0,
            luminance: 0.0,
        };
        // The wheel's hues tint a gray toward their colors.
        for (hue, most) in [(0.0, 0), (120.0, 1), (240.0, 2)] {
            let grading = ColorGrading {
                global: tint(hue),
                ..ColorGrading::default()
            };
            let out = grading.apply([0.5; 3], SRGB);
            let least = (0..3).filter(|channel| *channel != most);
            for channel in least {
                assert!(out[most] > out[channel] + 0.02, "{hue}: {out:?}");
            }
            let [lightness, chroma, _] = lch(out, SRGB);
            assert!((lightness - lch([0.5; 3], SRGB)[0]).abs() < 1e-4);
            assert!((chroma - TINT * lightness).abs() < 1e-4);
        }
        // 360 is 0's hue.
        let around = |hue| {
            ColorGrading {
                global: tint(hue),
                ..ColorGrading::default()
            }
            .apply([0.5; 3], SRGB)
        };
        assert!(close(around(360.0), around(0.0), 1e-5));
        // The shadows' tint colors a dark gray and leaves a bright one;
        // the highlights' the other way.
        let grading = ColorGrading {
            shadows: tint(240.0),
            highlights: tint(60.0),
            ..ColorGrading::default()
        };
        let dark = grading.apply([0.05; 3], SRGB);
        let bright = grading.apply([0.97; 3], SRGB);
        assert!(dark[2] > dark[0] && bright[0] > bright[2]);
        assert!(close(grading.apply([0.5; 3], SRGB), [0.5; 3], 1e-6));
        // Luminance: half a stop of light at 1.
        let lifted = ColorGrading {
            midtones: Grade {
                luminance: 1.0,
                ..Grade::default()
            },
            ..ColorGrading::default()
        };
        let out = lifted.apply([0.5, 0.4, 0.5], SRGB);
        let weight = lifted.weights(SRGB.luma([0.5, 0.4, 0.5]))[1];
        let ratio = extended_srgb_decode(out[0]) / extended_srgb_decode(0.5);
        assert!((ratio - (0.5 * weight).exp2()).abs() < 2e-3, "{ratio}");
    }

    #[test]
    fn values_above_white_stay_in_order_and_are_not_clipped() {
        // A gray and a color, each from a luminance of white up to four stops
        // of headroom.
        let peak = extended_srgb_encode(16.0);
        let ramp = |tint: [f32; 3]| {
            (0..=400).map(move |step| {
                let value = 1.0 + (peak - 1.0) * step as f32 / 400.0;
                tint.map(|channel| channel * value)
            })
        };
        let grading = ColorGrading {
            shadows: Grade {
                hue: 220.0,
                saturation: 1.0,
                luminance: 1.0,
            },
            highlights: Grade {
                hue: 40.0,
                saturation: 1.0,
                luminance: -1.0,
            },
            global: Grade {
                hue: 300.0,
                saturation: 0.5,
                luminance: 1.0,
            },
            blending: 0.0,
            balance: -1.0,
            ..ColorGrading::default()
        };
        let mixer = ColorMixer {
            orange: HueAdjust {
                hue: 1.0,
                saturation: 1.0,
                luminance: 1.0,
            },
            red: HueAdjust {
                hue: -1.0,
                saturation: -0.5,
                luminance: -1.0,
            },
            ..ColorMixer::default()
        };
        type Step = Box<dyn Fn([f32; 3]) -> [f32; 3]>;
        let steps: [(&str, Step); 2] = [
            ("grading", Box::new(move |color| grading.apply(color, WIDE))),
            ("mixer", Box::new(move |color| mixer.apply(color, WIDE))),
        ];
        for (name, step) in &steps {
            for tint in [[1.0; 3], [1.0, 0.75, 0.6]] {
                let tint = tint.map(|channel: f32| channel / WIDE.luma(tint));
                let mut before: Option<([f32; 3], f32)> = None;
                for color in ramp(tint) {
                    let out = step(color);
                    let lightness = lch(out, WIDE)[0];
                    assert!(out.iter().all(|channel| channel.is_finite()));
                    if let Some((last, last_lightness)) = before {
                        assert!(lightness > last_lightness, "{name} {tint:?} at {color:?}");
                        assert!(
                            WIDE.luma(out) > WIDE.luma(last),
                            "{name} {tint:?} at {color:?}"
                        );
                    }
                    before = Some((out, lightness));
                }
                // The top of the ramp is nowhere near a ceiling: the mixer
                // darkens a red by a stop, and the grading the highlights
                // by half a stop less the whole picture's half a stop up.
                let top = step(tint.map(|channel| channel * peak));
                let middle = step(tint.map(|channel| channel * (1.0 + (peak - 1.0) * 0.5)));
                assert!(WIDE.luma(top) > 1.3 * WIDE.luma(middle), "{name}: {top:?}");
                assert!(WIDE.luma(top) > 1.5, "{name}: {top:?}");
            }
        }
    }

    #[test]
    fn a_gray_ramp_keeps_rising_under_opposite_luminance_at_the_default_blending() {
        for [shadows, midtones, highlights] in [[1.0, -1.0, 1.0], [-1.0, 1.0, -1.0]] {
            let luminance = |luminance| Grade {
                luminance,
                ..Grade::default()
            };
            let grading = ColorGrading {
                shadows: luminance(shadows),
                midtones: luminance(midtones),
                highlights: luminance(highlights),
                ..ColorGrading::default()
            };
            let mut before = -1.0_f32;
            for step in 0..=2000 {
                let gray = step as f32 / 2000.0;
                let out = grading.apply([gray; 3], SRGB)[1];
                assert!(out >= before, "{shadows} {midtones} {highlights} at {gray}");
                before = out;
            }
        }
    }

    #[test]
    fn settings_out_of_range_are_held_to_it() {
        let mixer: ColorMixer = serde_json::from_value(json!({
            "red": { "hue": 4.0, "saturation": -3.0, "luminance": 2.0 },
        }))
        .unwrap();
        let held = mixer.held();
        assert_eq!(
            held.red,
            HueAdjust {
                hue: 1.0,
                saturation: -1.0,
                luminance: 1.0
            }
        );
        let color = [0.7, 0.2, 0.15];
        assert_eq!(mixer.apply(color, SRGB), held.apply(color, SRGB));
        let grading = ColorGrading {
            shadows: Grade {
                hue: -30.0,
                saturation: 5.0,
                luminance: f32::NAN,
            },
            blending: f32::NAN,
            balance: 3.0,
            ..ColorGrading::default()
        }
        .held();
        assert_eq!(
            grading.shadows,
            Grade {
                hue: 330.0,
                saturation: 1.0,
                luminance: 0.0
            }
        );
        assert_eq!((grading.blending, grading.balance), (0.5, 1.0));
        assert_eq!(
            Grade {
                hue: 360.0,
                ..Grade::default()
            }
            .held()
            .hue,
            360.0
        );
    }
}
