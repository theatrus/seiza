//! The color space a picture is composed in, and the way from it to a
//! display's or a file's.
//!
//! Every [`WorkingSpace`] has D65 white and the sRGB transfer curve,
//! extended past 1 for HDR as [`crate::tone::extended_srgb_encode`] gives
//! it; they differ in their primaries. A picture's values are encoded on
//! that curve, so a change of space decodes, converts the light through a
//! matrix and encodes again. An [`OutputSpace`], where a picture is shown
//! or written, may have a curve of its own: Adobe RGB's is a power.

use crate::tone::{extended_srgb_decode, extended_srgb_encode};
use serde::{Deserialize, Serialize};

/// The primaries a picture's red, green and blue are.
///
/// Spelled `srgb`, `display_p3` and `rec2020` ([`std::str::FromStr`],
/// [`std::fmt::Display`] and serde).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
#[serde(rename_all = "snake_case")]
pub enum WorkingSpace {
    /// sRGB's, the narrowest: what a picture is in unless its host says
    /// otherwise.
    #[default]
    Srgb,
    /// Display P3's, as Apple's wide-gamut displays show.
    DisplayP3,
    /// ITU-R BT.2020's, wide enough to keep any color a display can show,
    /// as Apple's `ITUR_2020_sRGBGamma` space pairs them with the sRGB curve.
    #[serde(rename = "rec2020")]
    Rec2020,
}

impl WorkingSpace {
    /// Every working space, narrowest first.
    pub const ALL: [WorkingSpace; 3] = [Self::Srgb, Self::DisplayP3, Self::Rec2020];

    /// The space's word: `srgb`, `display_p3` or `rec2020`.
    pub fn as_word(self) -> &'static str {
        match self {
            Self::Srgb => "srgb",
            Self::DisplayP3 => "display_p3",
            Self::Rec2020 => "rec2020",
        }
    }

    /// CIE XYZ to linear red, green and blue, by rows: the inverse of
    /// [`WorkingSpace::to_xyz`].
    pub fn from_xyz(self) -> [[f32; 3]; 3] {
        inverse(self.to_xyz())
    }

    /// `color`, encoded in this space, written in `target` instead: the
    /// same light on the target's curve, brought inside its gamut as
    /// [`WorkingSpace::map_to_display`] does. Values above 1, HDR's
    /// highlights, are kept.
    pub fn map_to(self, color: [f32; 3], target: OutputSpace) -> [f32; 3] {
        self.map_to_with(color, target, Intent::Relative)
    }

    /// [`WorkingSpace::map_to`], bringing a color inside `target`'s gamut
    /// as `intent` does.
    pub fn map_to_with(self, color: [f32; 3], target: OutputSpace, intent: Intent) -> [f32; 3] {
        let source = color.map(|value| extended_srgb_decode(value.max(0.0)));
        let light = apply(multiply(target.from_xyz(), self.to_xyz()), source);
        bring_inside(
            light,
            target.luma_weights(),
            intent,
            source,
            self.luma_weights(),
        )
        .map(|light| target.encode(light))
    }
}

impl std::fmt::Display for WorkingSpace {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(self.as_word())
    }
}

impl std::str::FromStr for WorkingSpace {
    type Err = UnknownSpace;

    fn from_str(word: &str) -> Result<Self, Self::Err> {
        Self::ALL
            .into_iter()
            .find(|space| space.as_word() == word)
            .ok_or_else(|| UnknownSpace(word.to_string()))
    }
}

/// A space's word that names no space of its kind.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UnknownSpace(pub String);

impl std::fmt::Display for UnknownSpace {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(formatter, "no color space is called {:?}", self.0)
    }
}

impl std::error::Error for UnknownSpace {}

/// The space a picture is shown or written in: a [`WorkingSpace`], or
/// Adobe RGB (1998), which prints use. Each has D65 white.
///
/// Spelled `srgb`, `display_p3`, `rec2020` and `adobe_rgb`
/// ([`std::str::FromStr`], [`std::fmt::Display`] and serde).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OutputSpace {
    /// sRGB, on the sRGB curve.
    Srgb,
    /// Display P3, on the sRGB curve.
    DisplayP3,
    /// Rec. 2020's primaries on the sRGB curve, as [`WorkingSpace::Rec2020`].
    #[serde(rename = "rec2020")]
    Rec2020,
    /// Adobe RGB (1998): a green wider than Display P3's, on a power curve
    /// of 563/256 with no linear part near black.
    AdobeRgb,
}

/// Adobe RGB (1998)'s exponent: 2 51/256, which its specification gives.
const ADOBE_RGB_GAMMA: f32 = 563.0 / 256.0;

impl OutputSpace {
    /// Every output space.
    pub const ALL: [OutputSpace; 4] = [Self::Srgb, Self::DisplayP3, Self::Rec2020, Self::AdobeRgb];

    /// The space's word: `srgb`, `display_p3`, `rec2020` or `adobe_rgb`.
    pub fn as_word(self) -> &'static str {
        match self {
            Self::Srgb => "srgb",
            Self::DisplayP3 => "display_p3",
            Self::Rec2020 => "rec2020",
            Self::AdobeRgb => "adobe_rgb",
        }
    }

    /// Linear red, green and blue to CIE XYZ, by rows.
    pub fn to_xyz(self) -> [[f32; 3]; 3] {
        match self {
            Self::Srgb => WorkingSpace::Srgb.to_xyz(),
            Self::DisplayP3 => WorkingSpace::DisplayP3.to_xyz(),
            Self::Rec2020 => WorkingSpace::Rec2020.to_xyz(),
            // From the primaries (0.64, 0.33), (0.21, 0.71) and (0.15, 0.06),
            // with the D65 white the working spaces' matrices have.
            Self::AdobeRgb => [
                [0.576_669, 0.185_558_2, 0.188_228_7],
                [0.297_345, 0.627_363_6, 0.075_291_5],
                [0.027_031_4, 0.070_688_9, 0.991_337_6],
            ],
        }
    }

    /// CIE XYZ to linear red, green and blue, by rows.
    pub fn from_xyz(self) -> [[f32; 3]; 3] {
        inverse(self.to_xyz())
    }

    /// The weights that give a color's luminance from its linear red, green
    /// and blue: [`WorkingSpace::luma_weights`] for a working space, the
    /// middle row of [`OutputSpace::to_xyz`] for Adobe RGB.
    pub fn luma_weights(self) -> [f32; 3] {
        match self.working() {
            Some(space) => space.luma_weights(),
            None => self.to_xyz()[1],
        }
    }

    /// The working space with this space's primaries and curve, if there
    /// is one.
    pub fn working(self) -> Option<WorkingSpace> {
        match self {
            Self::Srgb => Some(WorkingSpace::Srgb),
            Self::DisplayP3 => Some(WorkingSpace::DisplayP3),
            Self::Rec2020 => Some(WorkingSpace::Rec2020),
            Self::AdobeRgb => None,
        }
    }

    /// Linear `light` encoded on the space's curve, extended past 1 and
    /// mirrored for negative light.
    pub fn encode(self, light: f32) -> f32 {
        match self {
            Self::AdobeRgb => light.abs().powf(ADOBE_RGB_GAMMA.recip()).copysign(light),
            _ => signed_encode(light),
        }
    }

    /// The linear light of `value`, encoded on the space's curve: the
    /// inverse of [`OutputSpace::encode`].
    pub fn decode(self, value: f32) -> f32 {
        match self {
            Self::AdobeRgb => value.abs().powf(ADOBE_RGB_GAMMA).copysign(value),
            _ => signed_decode(value),
        }
    }
}

impl From<WorkingSpace> for OutputSpace {
    fn from(space: WorkingSpace) -> Self {
        match space {
            WorkingSpace::Srgb => Self::Srgb,
            WorkingSpace::DisplayP3 => Self::DisplayP3,
            WorkingSpace::Rec2020 => Self::Rec2020,
        }
    }
}

impl std::fmt::Display for OutputSpace {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(self.as_word())
    }
}

impl std::str::FromStr for OutputSpace {
    type Err = UnknownSpace;

    fn from_str(word: &str) -> Result<Self, Self::Err> {
        Self::ALL
            .into_iter()
            .find(|space| space.as_word() == word)
            .ok_or_else(|| UnknownSpace(word.to_string()))
    }
}

impl WorkingSpace {
    /// Linear red, green and blue to CIE XYZ, by rows.
    pub fn to_xyz(self) -> [[f32; 3]; 3] {
        match self {
            Self::Srgb => [
                [0.412_390_8, 0.357_584_3, 0.180_480_8],
                [0.212_639, 0.715_168_7, 0.072_192_3],
                [0.019_330_8, 0.119_194_8, 0.950_532_2],
            ],
            Self::DisplayP3 => [
                [0.486_570_9, 0.265_667_7, 0.198_217_3],
                [0.228_974_6, 0.691_738_5, 0.079_286_9],
                [0.0, 0.045_113_4, 1.043_944_4],
            ],
            Self::Rec2020 => [
                [0.636_958, 0.144_616_9, 0.168_881],
                [0.262_700_2, 0.677_998_1, 0.059_301_7],
                [0.0, 0.028_072_7, 1.060_985_1],
            ],
        }
    }

    /// The weights that give a color's luminance from its red, green and
    /// blue: the middle row of [`Self::to_xyz`], with sRGB's and Rec.
    /// 2020's as ITU-R BT.709 and BT.2020 round them, so a picture in sRGB
    /// renders as it did before pictures had a space.
    pub fn luma_weights(self) -> [f32; 3] {
        match self {
            Self::Srgb => [0.2126, 0.7152, 0.0722],
            Self::DisplayP3 => self.to_xyz()[1],
            Self::Rec2020 => [0.2627, 0.6780, 0.0593],
        }
    }

    /// A color's luminance, with this space's weights.
    pub fn luma(self, color: [f32; 3]) -> f32 {
        let [r, g, b] = self.luma_weights();
        r.mul_add(color[0], g.mul_add(color[1], b * color[2]))
    }

    /// Linear light in this space to linear light in `target`, by rows.
    pub fn matrix_to(self, target: WorkingSpace) -> [[f32; 3]; 3] {
        multiply(inverse(target.to_xyz()), self.to_xyz())
    }

    /// `color`, encoded in this space, encoded in `target` instead: the
    /// same light. A color outside `target`'s gamut keeps its negative or
    /// out-of-range channels' light as the extended curve allows; use
    /// [`Self::map_to_display`] for a display.
    pub fn convert(self, color: [f32; 3], target: WorkingSpace) -> [f32; 3] {
        let light = apply(self.matrix_to(target), color.map(signed_decode));
        light.map(signed_encode)
    }

    /// `color`, encoded in this space, for a display whose primaries are
    /// `target`'s: converted, then brought inside the display's gamut. A
    /// color the display cannot show keeps its luminance and its hue as it
    /// is desaturated toward gray until no channel is negative. Values above
    /// 1, HDR's highlights, are kept.
    pub fn map_to_display(self, color: [f32; 3], target: WorkingSpace) -> [f32; 3] {
        self.map_to_display_with(color, target, Intent::Relative)
    }

    /// [`WorkingSpace::map_to_display`], bringing a color inside the
    /// display's gamut as `intent` does.
    pub fn map_to_display_with(
        self,
        color: [f32; 3],
        target: WorkingSpace,
        intent: Intent,
    ) -> [f32; 3] {
        let source = color.map(|value| extended_srgb_decode(value.max(0.0)));
        let light = apply(self.matrix_to(target), source);
        bring_inside(
            light,
            target.luma_weights(),
            intent,
            source,
            self.luma_weights(),
        )
        .map(extended_srgb_encode)
    }

    /// `color`, encoded in this space, for a display whose primaries are
    /// `target`'s, as a file written with `proof` would show there: brought
    /// inside the file's space as [`WorkingSpace::map_to_with`] does, then
    /// inside the display's gamut as `intent` does, for a file that holds
    /// colors the display lacks.
    pub fn proof_on_display(
        self,
        color: [f32; 3],
        proof: Proof,
        target: WorkingSpace,
        intent: Intent,
    ) -> [f32; 3] {
        let source = color.map(|value| extended_srgb_decode(value.max(0.0)));
        let light = apply(multiply(proof.space.from_xyz(), self.to_xyz()), source);
        let written = bring_inside(
            light,
            proof.space.luma_weights(),
            proof.intent,
            source,
            self.luma_weights(),
        );
        let display = OutputSpace::from(target);
        let light = apply(multiply(display.from_xyz(), proof.space.to_xyz()), written);
        bring_inside(
            light,
            target.luma_weights(),
            intent,
            written,
            proof.space.luma_weights(),
        )
        .map(extended_srgb_encode)
    }
}

/// The file a picture is soft proofed as: the space it will be written in,
/// and how its colors are brought inside that space.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Proof {
    /// The space the file will be written in.
    pub space: OutputSpace,
    /// How a color outside the space is brought inside it.
    pub intent: Intent,
}

/// How a color outside a space's gamut is brought inside it. Both intents
/// move a color along the line toward the gray of its own luminance, so
/// they keep its luminance and its hue as that line keeps them.
///
/// Spelled `relative` and `perceptual` ([`std::str::FromStr`],
/// [`std::fmt::Display`] and serde).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Intent {
    /// Relative colorimetric: a color inside the gamut is kept exactly, and
    /// a color outside is desaturated just to the gamut's edge
    /// ([`within_gamut`]). Colors outside that differ only in saturation
    /// become the same color.
    #[default]
    Relative,
    /// Perceptual: saturation is compressed smoothly from
    /// [`PERCEPTUAL_THRESHOLD`] of the way to the gamut's edge, so the
    /// source space's most saturated color of each hue lands on the edge
    /// and colors outside keep their order of saturation. The most
    /// saturated colors inside the gamut lose a little saturation too,
    /// in the hues where the source space reaches past the target's.
    Perceptual,
}

/// The share of the way to a gamut's edge, as [`gamut_reach`] measures it,
/// below which [`Intent::Perceptual`] keeps a color as it is.
pub const PERCEPTUAL_THRESHOLD: f32 = 0.8;

/// The shape of [`Intent::Perceptual`]'s compression: higher bends later
/// and more sharply toward the edge.
const PERCEPTUAL_POWER: f32 = 1.2;

impl Intent {
    /// Both intents.
    pub const ALL: [Intent; 2] = [Self::Relative, Self::Perceptual];

    /// The intent's word: `relative` or `perceptual`.
    pub fn as_word(self) -> &'static str {
        match self {
            Self::Relative => "relative",
            Self::Perceptual => "perceptual",
        }
    }
}

impl std::fmt::Display for Intent {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(self.as_word())
    }
}

/// A word that names no intent.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UnknownIntent(pub String);

impl std::fmt::Display for UnknownIntent {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(formatter, "no rendering intent is called {:?}", self.0)
    }
}

impl std::error::Error for UnknownIntent {}

impl std::str::FromStr for Intent {
    type Err = UnknownIntent;

    fn from_str(word: &str) -> Result<Self, Self::Err> {
        Self::ALL
            .into_iter()
            .find(|intent| intent.as_word() == word)
            .ok_or_else(|| UnknownIntent(word.to_string()))
    }
}

/// How far linear `light` reaches from the gray of its luminance toward
/// the edge of the gamut whose luminance `weights` are given: 0 for gray, 1
/// on the edge, where its lowest channel is 0, and above 1 outside. Light
/// with no luminance reaches 0.
pub fn gamut_reach(light: [f32; 3], weights: [f32; 3]) -> f32 {
    let luminance = weights[0].mul_add(
        light[0],
        weights[1].mul_add(light[1], weights[2] * light[2]),
    );
    if luminance <= 0.0 {
        return 0.0;
    }
    let least = light[0].min(light[1]).min(light[2]);
    (luminance - least) / luminance
}

/// Linear `light` brought inside the gamut whose luminance `weights` are
/// given, as `intent` does. `source` is the same light in the space it
/// comes from, linear and with no channel below 0, and `source_weights`
/// that space's luminance weights.
///
/// [`Intent::Perceptual`] finds where the source space's gamut ends along
/// the line from the light's gray through the light: that point's
/// [`gamut_reach`] in the target is the light's own over its reach in the
/// source. A reach above [`PERCEPTUAL_THRESHOLD`] is compressed so that
/// point lands on the target's edge. Where the source's gamut ends inside
/// the target's, the light is kept.
pub fn bring_inside(
    light: [f32; 3],
    weights: [f32; 3],
    intent: Intent,
    source: [f32; 3],
    source_weights: [f32; 3],
) -> [f32; 3] {
    let threshold = PERCEPTUAL_THRESHOLD;
    let from = gamut_reach(light, weights);
    let in_source = gamut_reach(source, source_weights);
    if intent == Intent::Relative || from <= threshold || in_source <= 0.0 {
        return within_gamut(light, weights);
    }
    let reach = from / in_source;
    if reach <= 1.0 + 1e-4 {
        return within_gamut(light, weights);
    }
    let to = compress_reach(from, threshold, reach);
    let luminance = weights[0].mul_add(
        light[0],
        weights[1].mul_add(light[1], weights[2] * light[2]),
    );
    let share = to / from;
    // Rounding may leave the light a hair outside: the clip takes it to
    // the edge.
    within_gamut(
        light.map(|channel| luminance + share * (channel - luminance)),
        weights,
    )
}

/// `from`, a reach above `threshold`, compressed so that `reach` lands on
/// 1, the gamut's edge, along a curve that leaves `threshold` with slope 1.
fn compress_reach(from: f32, threshold: f32, reach: f32) -> f32 {
    let power = PERCEPTUAL_POWER;
    let span = ((reach - threshold) / (1.0 - threshold)).powf(power) - 1.0;
    let scale = (reach - threshold) / span.powf(power.recip());
    let past = (from - threshold) / scale;
    threshold + scale * past / (1.0 + past.powf(power)).powf(power.recip())
}

/// Linear `light` with no channel below 0: the color desaturated toward the
/// gray of its luminance just enough. A color with no luminance is black.
pub fn within_gamut(light: [f32; 3], weights: [f32; 3]) -> [f32; 3] {
    let least = light[0].min(light[1]).min(light[2]);
    if least >= 0.0 {
        return light;
    }
    let luminance = weights[0].mul_add(
        light[0],
        weights[1].mul_add(light[1], weights[2] * light[2]),
    );
    if luminance <= 0.0 {
        return [0.0; 3];
    }
    // Along the line from gray to the color, the point where the lowest
    // channel reaches 0.
    let share = luminance / (luminance - least);
    light.map(|channel| (luminance + share * (channel - luminance)).max(0.0))
}

/// The extended sRGB decode, mirrored for negative values.
pub(crate) fn signed_decode(value: f32) -> f32 {
    extended_srgb_decode(value.abs()).copysign(value)
}

/// The extended sRGB encode, mirrored for negative light.
pub(crate) fn signed_encode(light: f32) -> f32 {
    extended_srgb_encode(light.abs()).copysign(light)
}

pub(crate) fn apply(matrix: [[f32; 3]; 3], color: [f32; 3]) -> [f32; 3] {
    matrix.map(|row| row[0].mul_add(color[0], row[1].mul_add(color[1], row[2] * color[2])))
}

pub(crate) fn multiply(a: [[f32; 3]; 3], b: [[f32; 3]; 3]) -> [[f32; 3]; 3] {
    std::array::from_fn(|row| {
        std::array::from_fn(|column| (0..3).map(|k| a[row][k] * b[k][column]).sum())
    })
}

pub(crate) fn inverse(m: [[f32; 3]; 3]) -> [[f32; 3]; 3] {
    let m = m.map(|row| row.map(f64::from));
    let cofactor =
        |r0: usize, r1: usize, c0: usize, c1: usize| m[r0][c0] * m[r1][c1] - m[r0][c1] * m[r1][c0];
    let adjugate = [
        [
            cofactor(1, 2, 1, 2),
            -cofactor(0, 2, 1, 2),
            cofactor(0, 1, 1, 2),
        ],
        [
            -cofactor(1, 2, 0, 2),
            cofactor(0, 2, 0, 2),
            -cofactor(0, 1, 0, 2),
        ],
        [
            cofactor(1, 2, 0, 1),
            -cofactor(0, 2, 0, 1),
            cofactor(0, 1, 0, 1),
        ],
    ];
    let determinant: f64 = (0..3)
        .map(|column| m[0][column] * adjugate[column][0])
        .sum();
    adjugate.map(|row| row.map(|value| (value / determinant) as f32))
}

#[cfg(test)]
mod tests {
    use super::*;

    const SPACES: [WorkingSpace; 3] = [
        WorkingSpace::Srgb,
        WorkingSpace::DisplayP3,
        WorkingSpace::Rec2020,
    ];

    fn close(a: [f32; 3], b: [f32; 3], tolerance: f32) -> bool {
        a.iter().zip(&b).all(|(a, b)| (a - b).abs() <= tolerance)
    }

    #[test]
    fn white_is_white_in_every_space() {
        for from in SPACES {
            for to in SPACES {
                let white = from.convert([1.0; 3], to);
                assert!(
                    close(white, [1.0; 3], 1e-4),
                    "{from:?} to {to:?}: {white:?}"
                );
                assert!((to.luma([1.0; 3]) - 1.0).abs() < 1e-4);
            }
        }
    }

    #[test]
    fn a_conversion_and_back_is_the_same_color() {
        let color = [0.8, 0.3, 0.1];
        for from in SPACES {
            for to in SPACES {
                let back = to.convert(from.convert(color, to), from);
                assert!(close(back, color, 1e-4), "{from:?} to {to:?}: {back:?}");
            }
        }
    }

    #[test]
    fn srgb_and_display_p3_red_are_inside_rec_2020() {
        for from in [WorkingSpace::Srgb, WorkingSpace::DisplayP3] {
            let red = from.convert([1.0, 0.0, 0.0], WorkingSpace::Rec2020);
            // Display P3's red is a hair outside: -0.0012 of blue light.
            assert!(red.iter().all(|channel| *channel >= -0.02), "{red:?}");
            assert!(red[0] > red[1] && red[1] > 0.05, "{red:?}");
        }
    }

    #[test]
    fn a_color_outside_the_display_keeps_its_luminance_and_hue() {
        // Rec. 2020's green is outside Display P3.
        let green = [0.0, 1.0, 0.0];
        let converted = WorkingSpace::Rec2020.convert(green, WorkingSpace::DisplayP3);
        assert!(
            converted.iter().any(|channel| *channel < 0.0),
            "{converted:?}"
        );
        let mapped = WorkingSpace::Rec2020.map_to_display(green, WorkingSpace::DisplayP3);
        assert!(mapped.iter().all(|channel| *channel >= 0.0), "{mapped:?}");
        let luminance =
            |color: [f32; 3]| WorkingSpace::DisplayP3.luma(color.map(extended_srgb_decode));
        let wanted = WorkingSpace::Rec2020.luma(green.map(extended_srgb_decode));
        assert!((luminance(mapped) - wanted).abs() < 1e-4, "{mapped:?}");
        assert!(mapped[1] > mapped[0] && mapped[1] > mapped[2], "{mapped:?}");
        // A color the display shows is left as it is.
        let inside = [0.6, 0.4, 0.3];
        let shown = WorkingSpace::DisplayP3.map_to_display(inside, WorkingSpace::DisplayP3);
        assert!(close(shown, inside, 1e-4), "{shown:?}");
    }

    #[test]
    fn spaces_are_spelled_as_words() {
        for space in WorkingSpace::ALL {
            assert_eq!(space.to_string().parse::<WorkingSpace>(), Ok(space));
            let json = serde_json::to_string(&space).unwrap();
            assert_eq!(json, format!("\"{space}\""));
        }
        for space in OutputSpace::ALL {
            assert_eq!(space.to_string().parse::<OutputSpace>(), Ok(space));
            let json = serde_json::to_string(&space).unwrap();
            assert_eq!(serde_json::from_str::<OutputSpace>(&json).unwrap(), space);
        }
        assert_eq!("rec2020".parse::<WorkingSpace>(), Ok(WorkingSpace::Rec2020));
        assert_eq!(
            "adobe_rgb".parse::<OutputSpace>(),
            Ok(OutputSpace::AdobeRgb)
        );
        assert!("adobe_rgb".parse::<WorkingSpace>().is_err());
        assert!("prophoto".parse::<OutputSpace>().is_err());
    }

    #[test]
    fn adobe_rgb_has_the_working_spaces_white_and_a_power_curve() {
        let white: [f32; 3] =
            std::array::from_fn(|axis| OutputSpace::AdobeRgb.to_xyz()[axis].iter().sum());
        let d65: [f32; 3] =
            std::array::from_fn(|axis| WorkingSpace::Srgb.to_xyz()[axis].iter().sum());
        assert!(close(white, d65, 1e-6), "{white:?} {d65:?}");
        for space in WorkingSpace::ALL {
            let shown = space.map_to([1.0; 3], OutputSpace::AdobeRgb);
            assert!(close(shown, [1.0; 3], 1e-4), "{space:?}: {shown:?}");
        }
        // Mid gray is 0.5 ^ (1 / 2.2).
        let gray = OutputSpace::AdobeRgb.encode(0.5);
        assert!((gray - 0.5_f32.powf(256.0 / 563.0)).abs() < 1e-6, "{gray}");
        for light in [-0.3, 0.0, 0.02, 0.5, 1.0, 1.7] {
            for space in OutputSpace::ALL {
                let back = space.decode(space.encode(light));
                assert!((back - light).abs() < 1e-5, "{space:?} {light}: {back}");
            }
        }
    }

    #[test]
    fn writing_in_a_working_space_is_showing_on_its_display() {
        let colors = [[0.6, 0.4, 0.3], [0.0, 1.0, 0.0], [1.4, 0.2, 0.9]];
        for color in colors {
            for from in WorkingSpace::ALL {
                for to in WorkingSpace::ALL {
                    let written = from.map_to(color, to.into());
                    let shown = from.map_to_display(color, to);
                    assert!(
                        close(written, shown, 1e-5),
                        "{from:?} to {to:?}: {written:?}"
                    );
                }
            }
        }
        // Rec. 2020's green is outside Adobe RGB, and is brought in.
        let green = WorkingSpace::Rec2020.map_to([0.0, 1.0, 0.0], OutputSpace::AdobeRgb);
        assert!(green.iter().all(|channel| *channel >= 0.0), "{green:?}");
        assert!(green[1] > green[0] && green[1] > green[2], "{green:?}");
    }

    #[test]
    fn hdr_highlights_stay_above_sdr_white() {
        let bright = [1.6, 1.5, 1.4];
        let shown = WorkingSpace::Rec2020.map_to_display(bright, WorkingSpace::DisplayP3);
        assert!(shown.iter().all(|channel| *channel > 1.0), "{shown:?}");
    }

    /// Perceptual keeps a color well inside as it is, lands the working
    /// space's primaries on the target's edge rather than past it, keeps
    /// colors outside apart where the clip makes them one, and keeps each
    /// color's luminance.
    #[test]
    fn perceptual_compresses_toward_the_edge_and_keeps_luminance() {
        let to = WorkingSpace::DisplayP3;
        let weights = to.luma_weights();
        let light_of = |color: [f32; 3]| color.map(extended_srgb_decode);
        // A pale color is kept by both intents.
        let pale = [0.6, 0.5, 0.45];
        let relative = WorkingSpace::Rec2020.map_to_display(pale, to);
        let perceptual = WorkingSpace::Rec2020.map_to_display_with(pale, to, Intent::Perceptual);
        for (a, b) in relative.iter().zip(perceptual) {
            assert!((a - b).abs() < 1e-5, "{relative:?} {perceptual:?}");
        }
        // Rec. 2020's primaries and secondaries land on P3's edge: each
        // one's lowest channel is 0.
        for color in [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 1.0, 1.0],
            [1.0, 0.0, 1.0],
            [1.0, 1.0, 0.0],
            [0.5, 0.0, 0.0],
        ] {
            let shown = WorkingSpace::Rec2020.map_to_display_with(color, to, Intent::Perceptual);
            let light = light_of(shown);
            assert!(
                light.iter().all(|channel| *channel >= -1e-5),
                "{color:?} {light:?}"
            );
            assert!(
                (gamut_reach(light, weights) - 1.0).abs() < 2e-3,
                "{color:?} {light:?}"
            );
        }
        // Two greens outside P3 on one line from gray, which the clip makes
        // one color, stay apart.
        let rec2020 = WorkingSpace::Rec2020.luma_weights();
        let full = [0.0, 0.6, 0.0];
        let gray = (0..3).map(|at| rec2020[at] * full[at]).sum::<f32>();
        let paler = full.map(|channel| gray + 0.85 * (channel - gray));
        let greens = [full, paler].map(|light| {
            let color = light.map(extended_srgb_encode);
            (
                WorkingSpace::Rec2020.map_to_display(color, to),
                WorkingSpace::Rec2020.map_to_display_with(color, to, Intent::Perceptual),
            )
        });
        let apart = |a: [f32; 3], b: [f32; 3]| {
            a.iter()
                .zip(b)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0, f32::max)
        };
        assert!(apart(greens[0].0, greens[1].0) < 1e-3, "{greens:?}");
        assert!(apart(greens[0].1, greens[1].1) > 1e-2, "{greens:?}");
        // A saturated green inside P3, where Rec. 2020 reaches much further,
        // loses a little saturation, and keeps
        // its luminance.
        let inside = WorkingSpace::DisplayP3.convert([0.1, 0.9, 0.1], WorkingSpace::Rec2020);
        let kept = light_of(WorkingSpace::Rec2020.map_to_display(inside, to));
        let pressed =
            light_of(WorkingSpace::Rec2020.map_to_display_with(inside, to, Intent::Perceptual));
        assert!(gamut_reach(pressed, weights) < gamut_reach(kept, weights));
        let luma = |light: [f32; 3]| (0..3).map(|at| weights[at] * light[at]).sum::<f32>();
        assert!((luma(pressed) - luma(kept)).abs() < 1e-4);
        // From a space no wider than the target, perceptual keeps colors.
        let srgb_red = WorkingSpace::Srgb.convert([1.0, 0.0, 0.0], WorkingSpace::Srgb);
        assert_eq!(
            WorkingSpace::Srgb.map_to_display_with(srgb_red, to, Intent::Perceptual),
            WorkingSpace::Srgb.map_to_display(srgb_red, to)
        );
        // The compression is continuous where it starts and rises with the
        // reach it is given.
        let reach = 1.6;
        let start = compress_reach(PERCEPTUAL_THRESHOLD + 1e-4, PERCEPTUAL_THRESHOLD, reach);
        assert!((start - PERCEPTUAL_THRESHOLD).abs() < 2e-4, "{start}");
        let mut last = PERCEPTUAL_THRESHOLD;
        for step in 1..=20 {
            let from = PERCEPTUAL_THRESHOLD + (reach - PERCEPTUAL_THRESHOLD) * step as f32 / 20.0;
            let to = compress_reach(from, PERCEPTUAL_THRESHOLD, reach);
            assert!(to > last && to <= from, "{from} {to}");
            last = to;
        }
        assert!((last - 1.0).abs() < 1e-4, "{last}");
    }

    #[test]
    fn a_proof_shows_what_the_file_will_hold() {
        let working = WorkingSpace::Rec2020;
        let mut differs = 0;
        for step in 0..343 {
            let color = [step % 7, step / 7 % 7, step / 49].map(|value| value as f32 / 5.0);
            for intent in Intent::ALL {
                // On a display with the file's own primaries, the proof is
                // the file's numbers.
                let space = OutputSpace::DisplayP3;
                let proof = Proof { space, intent };
                let relative = Intent::Relative;
                let shown =
                    working.proof_on_display(color, proof, WorkingSpace::DisplayP3, relative);
                let file = working.map_to_with(color, space, intent);
                assert!(
                    close(shown, file, 2e-3),
                    "{color:?} {intent}: {shown:?}, {file:?}"
                );
                // A file that holds every working color changes nothing,
                // whatever the display's intent.
                let proof = Proof {
                    space: OutputSpace::Rec2020,
                    intent: relative,
                };
                let shown = working.proof_on_display(color, proof, WorkingSpace::DisplayP3, intent);
                let plain = working.map_to_display_with(color, WorkingSpace::DisplayP3, intent);
                assert!(
                    close(shown, plain, 2e-3),
                    "{color:?} {intent}: {shown:?}, {plain:?}"
                );
                // A narrower file takes saturation away on a wider display.
                let proof = Proof {
                    space: OutputSpace::Srgb,
                    intent,
                };
                let shown =
                    working.proof_on_display(color, proof, WorkingSpace::DisplayP3, relative);
                let in_srgb = WorkingSpace::DisplayP3.convert(shown, WorkingSpace::Srgb);
                assert!(
                    in_srgb.iter().all(|value| *value > -0.03),
                    "{color:?} {intent}: {in_srgb:?} in sRGB"
                );
                differs += usize::from(!close(shown, plain, 0.01));
            }
        }
        assert!(differs > 100, "{differs} colors changed");
    }

    #[test]
    fn intents_are_spelled_as_words() {
        for intent in Intent::ALL {
            assert_eq!(intent.to_string().parse::<Intent>().unwrap(), intent);
        }
        assert!("absolute".parse::<Intent>().is_err());
    }
}
