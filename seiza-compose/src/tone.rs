//! Tone and color: Camera Raw's Basic controls for a finished picture.
//!
//! Exposure, Whites and Blacks set the luminance's range. Highlights and
//! Shadows move the tones of each pixel's neighborhood rather than of the
//! pixel itself, so a bright star in a dark field keeps its contrast while
//! the field is lifted. Texture and Clarity raise or lower the detail
//! around a pixel, each at a scale of its own, and Dehaze takes away a veil
//! estimated from the darkest channel nearby. Contrast, then Vibrance and Saturation,
//! follow. The luminance is changed with each pixel's color kept.
//!
//! A neighborhood is described by [`Neighborhood`]: means over a square
//! window of the luminance, its square, the darkest channel and the
//! product of the two. [`neighborhoods`] computes them for a picture, and
//! [`Tone::apply_around`] applies the step with them. From those means the
//! step takes an edge-preserving base, as a guided filter does: the mean,
//! drawn toward the pixel where the window's variance is large. So a
//! star's edge is its own base and gets no halo. [`Tone::apply`] is the
//! step with a neighborhood of the pixel alone, which no local control
//! changes: a curve of the pixel's luminance, [`Tone::curve`].

use crate::render::contrast_curve;
use crate::space::WorkingSpace;
use serde::{Deserialize, Serialize};

/// The settings of a Tone and color step. The default leaves the picture as
/// it is: every control is 0 but the two scales, which change nothing while
/// Texture and Clarity are 0. A control left out of its serialized form has
/// its default.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Tone {
    /// Stops, from -3 to 3.
    pub exposure: f32,
    /// From -1 to 1, as every control below.
    pub contrast: f32,
    pub highlights: f32,
    pub shadows: f32,
    pub whites: f32,
    pub blacks: f32,
    /// Fine detail, over a window of [`Self::texture_scale`].
    pub texture: f32,
    /// How large the detail is that Texture changes: the half-width of its
    /// window, in picture pixels, from 1 to [`MAX_TEXTURE_SCALE`].
    pub texture_scale: f32,
    /// Local contrast in the midtones, over a window of
    /// [`Self::clarity_scale`].
    pub clarity: f32,
    /// How large the structure is that Clarity changes: the half-width of
    /// its window, in picture pixels, from [`MIN_CLARITY_SCALE`] to
    /// [`MAX_CLARITY_SCALE`].
    pub clarity_scale: f32,
    /// Positive takes away a veil over the picture; negative adds one.
    pub dehaze: f32,
    pub vibrance: f32,
    pub saturation: f32,
    /// The standard deviation of the noise in the luminance the step
    /// works on, as [`luminance_noise`] measures it: detail at this level
    /// is what Texture leaves alone. Not a control; a host measures it. 0
    /// is not measured.
    pub noise: f32,
    /// Whether the picture is HDR: its brightest areas rise above SDR
    /// white, 1, up to [`Self::peak`], instead of clipping at it. Above 1 a
    /// value continues on the extended sRGB curve, as macOS's extended color
    /// spaces read it, so every channel of a pixel is on one curve whether
    /// it is above 1 or not; a host presents and saves it so.
    pub hdr: bool,
    /// How far above SDR white an HDR picture reaches, in stops, from 0 to
    /// [`MAX_HEADROOM`]. Not used for an SDR picture.
    pub headroom: f32,
}

impl Default for Tone {
    fn default() -> Self {
        Self {
            exposure: 0.0,
            contrast: 0.0,
            highlights: 0.0,
            shadows: 0.0,
            whites: 0.0,
            blacks: 0.0,
            texture: 0.0,
            texture_scale: DETAIL_RADIUS as f32,
            clarity: 0.0,
            clarity_scale: LOCAL_RADIUS as f32,
            dehaze: 0.0,
            vibrance: 0.0,
            saturation: 0.0,
            noise: 0.0,
            hdr: false,
            headroom: 0.0,
        }
    }
}

/// The most stops of HDR headroom a picture may have: 16 times SDR white.
pub const MAX_HEADROOM: f32 = 4.0;

/// Each control: its field name, its label, and its range, in Camera Raw's
/// order. [`Tone::held`] keeps a value within its range.
pub const CONTROLS: [(&str, &str, f32, f32); 13] = [
    ("exposure", "Exposure", -3.0, 3.0),
    ("contrast", "Contrast", -1.0, 1.0),
    ("highlights", "Highlights", -1.0, 1.0),
    ("shadows", "Shadows", -1.0, 1.0),
    ("whites", "Whites", -1.0, 1.0),
    ("blacks", "Blacks", -1.0, 1.0),
    ("texture", "Texture", -1.0, 1.0),
    ("texture_scale", "Texture scale", 1.0, MAX_TEXTURE_SCALE),
    ("clarity", "Clarity", -1.0, 1.0),
    (
        "clarity_scale",
        "Clarity scale",
        MIN_CLARITY_SCALE,
        MAX_CLARITY_SCALE,
    ),
    ("dehaze", "Dehaze", -1.0, 1.0),
    ("vibrance", "Vibrance", -1.0, 1.0),
    ("saturation", "Saturation", -1.0, 1.0),
];

/// The half-width, in pixels, of the window Highlights, Shadows and Dehaze
/// read: a square of `2 × LOCAL_RADIUS + 1` pixels. Clarity's window is as
/// wide unless its scale is changed.
pub const LOCAL_RADIUS: usize = 48;
/// The half-width, in pixels, of the window Texture reads unless its scale
/// is changed.
pub const DETAIL_RADIUS: usize = 3;
/// The widest half-width of Texture's window, in pixels.
pub const MAX_TEXTURE_SCALE: f32 = 12.0;
/// The least half-width of Clarity's window, in pixels.
pub const MIN_CLARITY_SCALE: f32 = 8.0;
/// The greatest half-width of Clarity's window, in pixels: the widest
/// window the GPU draws.
pub const MAX_CLARITY_SCALE: f32 = 256.0;

/// How far Highlights or Shadows at 1 moves the tone it changes most. Any
/// larger and the two together could make the curve turn back.
const SHIFT: f32 = 0.14;
/// How far Whites at 1 brings the white point down.
const WHITE_REACH: f32 = 0.3;
/// How far Blacks at -1 brings the black point up.
const BLACK_REACH: f32 = 0.1;
/// The variance of luminance, over [`LOCAL_RADIUS`], at which a window
/// counts as half edge: below it the base is the window's mean, above it
/// the pixel. A standard deviation of 0.05.
const LOCAL_EDGE: f32 = 0.0025;
/// The same over [`DETAIL_RADIUS`], a standard deviation of 0.03: detail
/// smaller than this is left as it is when the noise is not measured.
const DETAIL_EDGE: f32 = 0.0009;
/// How many times the measured noise Texture leaves alone: a window whose
/// detail varies by less than this is taken for noise.
const NOISE_REACH: f32 = 3.0;
/// How much Clarity at 1 adds of the detail around the local base.
const CLARITY_GAIN: f32 = 1.0;
/// How much Texture at 1 adds of the detail around the fine base.
const TEXTURE_GAIN: f32 = 1.5;
/// The share of the veil Dehaze at 1 takes away.
const DEHAZE_STRENGTH: f32 = 0.95;
/// How far Dehaze at -1 draws each pixel toward its local base.
const HAZE: f32 = 0.5;
/// The share of an HDR picture's headroom above SDR white that values pass
/// through as they are; the shoulder rolls off only the rest, so a core an
/// HDR stretch has already placed in the headroom keeps its contrast.
const SHOULDER_START: f32 = 0.8;

/// Means over the square windows around one pixel of a picture: over
/// [`LOCAL_RADIUS`], of the luminance, its square, the darkest channel and
/// the luminance times the darkest channel; over Texture's window and over
/// Clarity's, of the luminance and its square.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Neighborhood {
    pub local: [f32; 4],
    pub detail: [f32; 2],
    pub clarity: [f32; 2],
}

/// The half-widths, in pixels, of the windows a Tone step reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Windows {
    /// The window of Highlights, Shadows and Dehaze, [`LOCAL_RADIUS`].
    pub local: usize,
    /// Texture's.
    pub detail: usize,
    /// Clarity's.
    pub clarity: usize,
}

impl Windows {
    /// How far from a pixel the windows reach.
    pub fn reach(&self) -> usize {
        self.local.max(self.detail).max(self.clarity)
    }
}

impl Neighborhood {
    /// The neighborhood of a pixel alone.
    pub fn of_pixel(color: [f32; 3], space: WorkingSpace) -> Self {
        let [luminance, darkest] = sample(color, space);
        Self {
            local: [
                luminance,
                luminance * luminance,
                darkest,
                luminance * darkest,
            ],
            detail: [luminance, luminance * luminance],
            clarity: [luminance, luminance * luminance],
        }
    }
}

/// The luminance and the darkest channel of a pixel, 0 where it is not
/// covered.
fn sample(color: [f32; 3], space: WorkingSpace) -> [f32; 2] {
    if color.iter().all(|channel| channel.is_finite()) {
        [space.luma(color), color[0].min(color[1]).min(color[2])]
    } else {
        [0.0; 2]
    }
}

/// The noise in the luminance of a picture of `width` by `height` pixels,
/// red, green and blue interleaved, as Texture sees it: the median, over
/// the picture, of the luminance's standard deviation within each window
/// of [`DETAIL_RADIUS`]. Most of an astronomical picture is sky, so the
/// median window holds noise and little else. Measured over the window
/// Texture reads, it counts noise that registration made smooth over a few
/// pixels, which a measure of single-pixel differences misses. An uncovered
/// pixel counts as 0. 0 for an empty picture.
pub fn luminance_noise(rgb: &[f32], width: usize, height: usize, space: WorkingSpace) -> f32 {
    if width == 0 || height == 0 || rgb.len() < width * height * 3 {
        return 0.0;
    }
    let luminance: Vec<f32> = rgb[..width * height * 3]
        .as_chunks::<3>()
        .0
        .iter()
        .map(|pixel| sample(*pixel, space)[0])
        .collect();
    let squared: Vec<f32> = luminance.iter().map(|value| value * value).collect();
    let means = box_mean(&luminance, width, height, DETAIL_RADIUS);
    let squares = box_mean(&squared, width, height, DETAIL_RADIUS);
    let mut deviations: Vec<f32> = means
        .iter()
        .zip(&squares)
        .map(|(mean, squared)| (squared - mean * mean).max(0.0).sqrt())
        .collect();
    let middle = deviations.len() / 2;
    let (_, median, _) = deviations.select_nth_unstable_by(middle, f32::total_cmp);
    *median
}

/// Each pixel's [`Neighborhood`] in a picture of `width` by `height`
/// pixels, red, green and blue interleaved, over `windows`. A window near
/// the picture's edge holds only the pixels inside it.
pub fn neighborhoods(
    rgb: &[f32],
    width: usize,
    height: usize,
    windows: Windows,
    space: WorkingSpace,
) -> Vec<Neighborhood> {
    let samples: Vec<[f32; 2]> = rgb
        .as_chunks::<3>()
        .0
        .iter()
        .map(|pixel| sample(*pixel, space))
        .collect();
    let plane = |value: &dyn Fn([f32; 2]) -> f32| -> Vec<f32> {
        samples.iter().map(|sample| value(*sample)).collect()
    };
    let luminance = plane(&|[l, _]| l);
    let squared = plane(&|[l, _]| l * l);
    let local = [
        box_mean(&luminance, width, height, windows.local),
        box_mean(&squared, width, height, windows.local),
        box_mean(&plane(&|[_, d]| d), width, height, windows.local),
        box_mean(&plane(&|[l, d]| l * d), width, height, windows.local),
    ];
    let detail = [
        box_mean(&luminance, width, height, windows.detail),
        box_mean(&squared, width, height, windows.detail),
    ];
    // Clarity's window is usually the local one. One of its own may be far
    // wider, so its means are worked out by running sums.
    let clarity = (windows.clarity != windows.local).then(|| {
        [&luminance, &squared]
            .map(|plane| crate::multiscale::box_mean(plane, width, height, windows.clarity))
    });
    (0..samples.len())
        .map(|at| Neighborhood {
            local: local.each_ref().map(|plane| plane[at]),
            detail: detail.each_ref().map(|plane| plane[at]),
            clarity: match &clarity {
                Some(own) => own.each_ref().map(|plane| plane[at]),
                None => [local[0][at], local[1][at]],
            },
        })
        .collect()
}

/// The mean of `plane` over the square of `2 × radius + 1` pixels around
/// each pixel, the square cut at the plane's edges: a mean across, then a
/// mean down. Each window is summed afresh in 64 bits, in order, so a
/// pixel's mean depends only on its window, wherever a tile starts.
fn box_mean(plane: &[f32], width: usize, height: usize, radius: usize) -> Vec<f32> {
    use rayon::prelude::*;
    if plane.is_empty() {
        return Vec::new();
    }
    let window = |index: usize, count: usize| {
        (
            index.saturating_sub(radius),
            (index + radius).min(count - 1),
        )
    };
    let mut across = vec![0.0_f32; plane.len()];
    across
        .par_chunks_mut(width)
        .zip(plane.par_chunks(width))
        .for_each(|(out, row)| {
            for (x, mean) in out.iter_mut().enumerate() {
                let (low, high) = window(x, width);
                let sum: f64 = row[low..=high].iter().map(|value| f64::from(*value)).sum();
                *mean = (sum / (high - low + 1) as f64) as f32;
            }
        });
    let mut down = vec![0.0_f32; plane.len()];
    down.par_chunks_mut(width).enumerate().for_each(|(y, out)| {
        let (low, high) = window(y, height);
        for (x, mean) in out.iter_mut().enumerate() {
            let sum: f64 = (low..=high)
                .map(|row| f64::from(across[row * width + x]))
                .sum();
            *mean = (sum / (high - low + 1) as f64) as f32;
        }
    });
    down
}

impl Tone {
    /// The same settings with each control held to its range.
    pub fn held(self) -> Self {
        let hold = |value: f32, index: usize| {
            let (_, _, low, high) = CONTROLS[index];
            if value.is_finite() {
                value.clamp(low, high)
            } else {
                0.0
            }
        };
        let scale = |value: f32, index: usize, default: usize| {
            hold(
                if value.is_finite() {
                    value
                } else {
                    default as f32
                },
                index,
            )
        };
        Self {
            exposure: hold(self.exposure, 0),
            contrast: hold(self.contrast, 1),
            highlights: hold(self.highlights, 2),
            shadows: hold(self.shadows, 3),
            whites: hold(self.whites, 4),
            blacks: hold(self.blacks, 5),
            texture: hold(self.texture, 6),
            texture_scale: scale(self.texture_scale, 7, DETAIL_RADIUS),
            clarity: hold(self.clarity, 8),
            clarity_scale: scale(self.clarity_scale, 9, LOCAL_RADIUS),
            dehaze: hold(self.dehaze, 10),
            vibrance: hold(self.vibrance, 11),
            saturation: hold(self.saturation, 12),
            noise: if self.noise.is_finite() {
                self.noise.max(0.0)
            } else {
                0.0
            },
            hdr: self.hdr,
            headroom: if self.headroom.is_finite() {
                self.headroom.clamp(0.0, MAX_HEADROOM)
            } else {
                0.0
            },
        }
    }

    /// The brightest value the step gives: 1 for an SDR picture; for an
    /// HDR one, the value on the extended sRGB curve whose light is 2 to the
    /// headroom times SDR white's (about 1.82 for two stops).
    pub fn peak(&self) -> f32 {
        let tone = self.held();
        if tone.hdr {
            extended_srgb_encode(tone.headroom.exp2())
        } else {
            1.0
        }
    }

    /// The variance of fine detail Texture treats as half noise: the
    /// measured noise's, widened by [`NOISE_REACH`], and no less than
    /// [`DETAIL_EDGE`].
    pub fn detail_edge(&self) -> f32 {
        let reach = NOISE_REACH * self.held().noise;
        DETAIL_EDGE.max(reach * reach)
    }

    /// How far Texture keeps off stars, from 0 to 1. Around a star the mean
    /// of a wide window is bright, and Texture, which raises the detail
    /// around that mean, would draw a dark square there. At
    /// [`DETAIL_RADIUS`] the window is no wider than the star and Texture
    /// draws as it always has; from twice that it keeps off fully.
    pub(crate) fn texture_off_stars(&self) -> f32 {
        let usual = DETAIL_RADIUS as f32;
        ((self.held().texture_scale - usual) / usual).clamp(0.0, 1.0)
    }

    /// Whether the step reads each pixel's neighborhood: whether a control
    /// that does is set.
    pub fn is_local(&self) -> bool {
        let tone = self.held();
        [
            tone.highlights,
            tone.shadows,
            tone.texture,
            tone.clarity,
            tone.dehaze,
        ]
        .iter()
        .any(|value| *value != 0.0)
    }

    /// The windows the step reads. A window is at its usual width while
    /// the control that reads it is 0, so a scale that changes nothing
    /// costs nothing.
    pub fn windows(&self) -> Windows {
        let tone = self.held();
        let width = |amount: f32, scale: f32, usual: usize| {
            if amount == 0.0 {
                usual
            } else {
                scale.round() as usize
            }
        };
        Windows {
            local: LOCAL_RADIUS,
            detail: width(tone.texture, tone.texture_scale, DETAIL_RADIUS),
            clarity: width(tone.clarity, tone.clarity_scale, LOCAL_RADIUS),
        }
    }

    /// Whether a control that reads the local window is set: Highlights,
    /// Shadows or Dehaze.
    pub(crate) fn reads_local(&self) -> bool {
        let tone = self.held();
        [tone.highlights, tone.shadows, tone.dehaze]
            .iter()
            .any(|value| *value != 0.0)
    }

    /// The step applied to one pixel with a neighborhood of the pixel
    /// alone.
    pub fn apply(&self, color: [f32; 3], space: WorkingSpace) -> [f32; 3] {
        let [luminance, _] = sample(color, space);
        self.apply_around(
            color,
            luminance,
            &Neighborhood::of_pixel(color, space),
            space,
        )
    }

    /// The step applied to one pixel, `color`, whose neighborhood is
    /// `around`. `luminance` is the luminance the neighborhood was measured
    /// with at this pixel; it differs from `color`'s where a heal changed
    /// the pixel after the neighborhood was measured.
    pub fn apply_around(
        &self,
        color: [f32; 3],
        luminance: f32,
        around: &Neighborhood,
        space: WorkingSpace,
    ) -> [f32; 3] {
        let tone = self.held();
        let [mean, mean_squared, dark, mean_product] = around.local;
        // The edge-preserving bases, and the veil: the darkest channel's
        // base, guided by the luminance.
        let variance = (mean_squared - mean * mean).max(0.0);
        let edge = variance / (variance + LOCAL_EDGE);
        let mut base = mean + edge * (luminance - mean);
        let guided = (mean_product - mean * dark) / (variance + LOCAL_EDGE);
        // No brighter than the window's darkest channel on average: a large
        // bright area, such as a galaxy's core, is not a veil.
        let veil = (dark + guided * (luminance - mean))
            .min(dark)
            .clamp(0.0, 1.0);
        // Clarity's base, over its own window.
        let [wide_mean, wide_squared] = around.clarity;
        let wide_variance = (wide_squared - wide_mean * wide_mean).max(0.0);
        let mut wide =
            wide_mean + wide_variance / (wide_variance + LOCAL_EDGE) * (luminance - wide_mean);
        let [fine_mean, fine_squared] = around.detail;
        let fine_variance = (fine_squared - fine_mean * fine_mean).max(0.0);
        let detailed = fine_variance / (fine_variance + tone.detail_edge());
        // Texture raises the detail around the fine window's mean, as far as
        // the window holds more than noise. A wide window's is drawn toward
        // the pixel where the window holds a star.
        let star = fine_variance / (fine_variance + LOCAL_EDGE);
        let mut fine = fine_mean + tone.texture_off_stars() * star * (luminance - fine_mean);

        let mut color = color;
        let mut own = space.luma(color);
        // Dehaze changes each channel by one line, so the luminance and its
        // bases follow it by the same line.
        let line = if tone.dehaze > 0.0 {
            let lifted = DEHAZE_STRENGTH * tone.dehaze * veil;
            let scale = 1.0 / (1.0 - lifted);
            Some((scale, -lifted * scale))
        } else if tone.dehaze < 0.0 {
            let toward = HAZE * -tone.dehaze;
            Some((1.0 - toward, toward * base))
        } else {
            None
        };
        if let Some((scale, offset)) = line {
            let map = |value: f32| scale.mul_add(value, offset);
            color = color.map(|channel| map(channel).max(0.0));
            own = map(own);
            base = map(base);
            wide = map(wide);
            fine = map(fine);
        }

        // Exposure, Whites and Blacks: one line too.
        let gain = tone.exposure.exp2();
        let white = 1.0 - WHITE_REACH * tone.whites;
        let black = -BLACK_REACH * tone.blacks;
        let range = |value: f32| (value.max(0.0) * gain - black) / (white - black);
        let pixel = range(own);
        let local = range(base);
        let toned = local.clamp(0.0, 1.0);
        // Shadows and Highlights move the base's tones a third and two
        // thirds of the way up most, keeping the detail around it; 6.75
        // makes each bump 1 at its peak. Highlights moves the tone Shadows
        // left.
        let lifted = toned + SHIFT * tone.shadows * 6.75 * toned * (1.0 - toned) * (1.0 - toned);
        let moved = lifted + SHIFT * tone.highlights * 6.75 * lifted * lifted * (1.0 - lifted);
        let mut value = pixel + (moved - toned);
        // Clarity scales the detail around its base, most in the midtones;
        // Texture the detail around the fine mean, where there is more of
        // it than noise.
        let wide = range(wide);
        let midtone = wide.clamp(0.0, 1.0);
        value += tone.clarity * CLARITY_GAIN * (pixel - wide) * 4.0 * midtone * (1.0 - midtone);
        value += tone.texture * TEXTURE_GAIN * detailed * (pixel - range(fine));
        let peak = tone.peak();
        let mapped = hdr_shoulder(
            contrast_curve(value.clamp(0.0, 1.0), tone.contrast),
            value,
            peak,
        );

        let luminance = space.luma(color);
        let scaled = if luminance <= 1.0e-8 {
            [mapped; 3]
        } else {
            let mut scale = mapped / luminance;
            let maximum = color[0].max(color[1]).max(color[2]).max(0.0);
            if maximum * scale > peak {
                scale = peak / maximum;
            }
            color.map(|channel| (channel * scale).clamp(0.0, peak))
        };
        // Vibrance and Saturation may push a channel up; none goes past
        // the peak.
        colorfulness(scaled, tone.vibrance, tone.saturation, space).map(|channel| channel.min(peak))
    }

    /// The luminance curve of a pixel on its own at `x`, from 0 to 1. A
    /// gray's curve is the same in every space.
    pub fn curve(&self, x: f32) -> f32 {
        let gray = x.max(0.0);
        let space = WorkingSpace::default();
        space.luma(self.apply([gray; 3], space))
    }
}

pub use seiza_stretch::{extended_srgb_decode, extended_srgb_encode};

/// The luminance above SDR white in an HDR picture: `sdr`, the curve's
/// value within 0 to 1, plus the part of `value` above 1: as it is through
/// [`SHOULDER_START`] of the headroom, then a shoulder that starts with
/// slope 1 and flattens toward `peak`. With a peak of 1, `sdr` alone.
fn hdr_shoulder(sdr: f32, value: f32, peak: f32) -> f32 {
    let room = peak - 1.0;
    if room <= 0.0 || value <= 1.0 {
        return sdr;
    }
    let over = value - 1.0;
    let straight = SHOULDER_START * room;
    if over <= straight {
        return sdr + over;
    }
    let rest = room - straight;
    sdr + straight + rest * (1.0 - (-(over - straight) / rest).exp())
}

/// Vibrance and saturation, each from -1 to 1. Vibrance changes a muted
/// color more than a vivid one.
pub(crate) fn colorfulness(
    color: [f32; 3],
    vibrance: f32,
    saturation: f32,
    space: WorkingSpace,
) -> [f32; 3] {
    let luminance = space.luma(color);
    let high = color[0].max(color[1]).max(color[2]);
    let low = color[0].min(color[1]).min(color[2]);
    let vivid = if high > 1.0e-6 {
        ((high - low) / high).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let gain =
        (1.0 + saturation.clamp(-1.0, 1.0)) * (1.0 + vibrance.clamp(-1.0, 1.0) * (1.0 - vivid));
    color.map(|channel| (luminance + (channel - luminance) * gain).max(0.0))
}

#[cfg(test)]
mod tests {
    use super::*;

    const SRGB: WorkingSpace = WorkingSpace::Srgb;
    use serde_json::json;

    #[test]
    fn controls_at_zero_leave_the_picture_as_it_is() {
        let tone: Tone = serde_json::from_value(json!({})).unwrap();
        assert_eq!(tone, Tone::default());
        for x in [0.0_f32, 0.01, 0.2, 0.5, 0.9, 1.0] {
            assert!((tone.curve(x) - x).abs() < 1e-6, "{x}");
        }
    }

    #[test]
    fn each_control_moves_the_tones_it_names() {
        let at = |settings: serde_json::Value, x: f32| {
            serde_json::from_value::<Tone>(settings).unwrap().curve(x)
        };
        assert!((at(json!({ "exposure": 1.0 }), 0.2) - 0.4).abs() < 1e-6);
        assert!(at(json!({ "shadows": 1.0 }), 0.3) > 0.35);
        assert!((at(json!({ "shadows": 1.0 }), 0.9) - 0.9).abs() < 0.02);
        assert!(at(json!({ "highlights": -1.0 }), 0.7) < 0.65);
        assert!((at(json!({ "highlights": -1.0 }), 0.1) - 0.1).abs() < 0.02);
        // Whites up clips the brightest tones; Blacks down clips the darkest.
        assert_eq!(at(json!({ "whites": 1.0 }), 0.75), 1.0);
        assert_eq!(at(json!({ "blacks": -1.0 }), 0.05), 0.0);
        // Contrast darkens below the middle and brightens above it.
        assert!(at(json!({ "contrast": 1.0 }), 0.25) < 0.25);
        assert!(at(json!({ "contrast": 1.0 }), 0.75) > 0.75);
    }

    #[test]
    fn the_curve_never_turns_back() {
        for values in [
            [1.0, 1.0, 1.0, 1.0],
            [-1.0, -1.0, -1.0, -1.0],
            [1.0, -1.0, 1.0, -1.0],
            [-1.0, 1.0, -1.0, 1.0],
        ] {
            let [highlights, shadows, whites, blacks] = values;
            let tone = Tone {
                highlights,
                shadows,
                whites,
                blacks,
                contrast: values[0],
                ..Tone::default()
            };
            let row: Vec<f32> = (0..4096)
                .map(|index| tone.curve((index as f32 / 4095.0).powi(2)))
                .collect();
            for pair in row.windows(2) {
                assert!(pair[1] >= pair[0] - 1e-6, "{values:?}");
            }
        }
    }

    #[test]
    fn settings_out_of_range_are_held_to_it() {
        let tone: Tone =
            serde_json::from_value(json!({ "exposure": 9.0, "contrast": -4.0 })).unwrap();
        let held = tone.held();
        assert_eq!(held.exposure, 3.0);
        assert_eq!(held.contrast, -1.0);
        assert_eq!(tone.curve(0.1), held.curve(0.1));
    }

    /// A gray picture of `width` by `height` with `value(x, y)` at each
    /// pixel, and each pixel's neighborhood in it.
    fn gray(
        width: usize,
        height: usize,
        value: impl Fn(usize, usize) -> f32,
    ) -> (Vec<f32>, Vec<Neighborhood>) {
        let rgb: Vec<f32> = (0..width * height)
            .flat_map(|at| [value(at % width, at / width); 3])
            .collect();
        let around = neighborhoods(&rgb, width, height, Tone::default().windows(), SRGB);
        (rgb, around)
    }

    fn at(tone: &Tone, rgb: &[f32], around: &[Neighborhood], index: usize) -> [f32; 3] {
        let color = [rgb[index * 3], rgb[index * 3 + 1], rgb[index * 3 + 2]];
        tone.apply_around(color, SRGB.luma(color), &around[index], SRGB)
    }

    #[test]
    fn box_means_match_a_sum_over_each_window() {
        let (width, height, radius) = (13, 7, 3);
        let plane: Vec<f32> = (0..width * height)
            .map(|at| ((at * 7919) % 101) as f32 / 100.0)
            .collect();
        let means = box_mean(&plane, width, height, radius);
        for y in 0..height {
            for x in 0..width {
                let (mut sum, mut count) = (0.0, 0.0);
                for v in y.saturating_sub(radius)..=(y + radius).min(height - 1) {
                    for u in x.saturating_sub(radius)..=(x + radius).min(width - 1) {
                        sum += plane[v * width + u];
                        count += 1.0;
                    }
                }
                assert!((means[y * width + x] - sum / count).abs() < 1e-6, "{x},{y}");
            }
        }
    }

    #[test]
    fn a_pixel_alone_is_the_plain_curve() {
        let tone = Tone {
            shadows: 0.7,
            highlights: -0.4,
            clarity: 1.0,
            texture: 1.0,
            ..Tone::default()
        };
        assert!(tone.is_local());
        assert!(!Tone::default().is_local());
        // Alone, a pixel has no detail around it: Clarity and Texture do
        // nothing, and Shadows and Highlights move its own tone.
        let plain = Tone {
            clarity: 0.0,
            texture: 0.0,
            ..tone
        };
        for x in [0.02_f32, 0.2, 0.5, 0.8] {
            assert!((tone.curve(x) - plain.curve(x)).abs() < 1e-6, "{x}");
        }
        assert!(tone.curve(0.3) > 0.32);
    }

    /// The per-pixel curve before neighborhoods, as it was written.
    fn earlier_curve(tone: &Tone, x: f32) -> f32 {
        let mut y = x.max(0.0) * tone.exposure.exp2();
        let white = 1.0 - WHITE_REACH * tone.whites;
        let black = -BLACK_REACH * tone.blacks;
        y = ((y - black) / (white - black)).clamp(0.0, 1.0);
        y += SHIFT * tone.shadows * 6.75 * y * (1.0 - y) * (1.0 - y);
        y += SHIFT * tone.highlights * 6.75 * y * y * (1.0 - y);
        contrast_curve(y.clamp(0.0, 1.0), tone.contrast)
    }

    #[test]
    fn a_pixel_alone_follows_the_earlier_curve() {
        for (shadows, highlights) in [(1.0, 1.0), (-1.0, 1.0), (0.4, -0.3), (1.0, -1.0)] {
            let tone = Tone {
                exposure: 0.5,
                contrast: 0.3,
                shadows,
                highlights,
                whites: 0.2,
                blacks: -0.2,
                ..Tone::default()
            };
            for index in 0..=200 {
                let x = index as f32 / 160.0;
                let (now, before) = (tone.curve(x), earlier_curve(&tone, x));
                assert!(
                    (now - before).abs() < 1e-6,
                    "{shadows} {highlights} at {x}: {now} {before}"
                );
            }
        }
    }

    /// Noise of standard deviation about `sigma`, from a fixed sequence:
    /// the sum of twelve uniform draws, less six.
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

    #[test]
    fn the_noise_estimate_finds_the_noise_and_not_the_gradient() {
        let (width, height) = (200, 150);
        let (rgb, _) = gray(width, height, |x, y| {
            0.2 + 0.4 * x as f32 / 200.0 + noise_at(y * width + x, 0.02)
        });
        let noise = luminance_noise(&rgb, width, height, SRGB);
        assert!((noise - 0.02).abs() < 0.002, "{noise}");
        let (smooth, _) = gray(width, height, |x, y| 0.2 + 0.3 * (x + y) as f32 / 350.0);
        assert!(luminance_noise(&smooth, width, height, SRGB) < 0.003);
        // Noise smoothed over a few pixels, as registration leaves it: its
        // standard deviation, not only the part that differs pixel to pixel.
        let white: Vec<f32> = (0..width * height).map(|at| noise_at(at, 0.03)).collect();
        let smoothed = |x: usize, y: usize| {
            let (mut sum, mut count) = (0.0, 0.0);
            for v in y.saturating_sub(1)..=(y + 1).min(height - 1) {
                for u in x.saturating_sub(1)..=(x + 1).min(width - 1) {
                    sum += white[v * width + u];
                    count += 1.0;
                }
            }
            0.3 + sum / count
        };
        let (blurred, _) = gray(width, height, smoothed);
        let values: Vec<f32> = blurred.iter().step_by(3).copied().collect();
        let mean = values.iter().sum::<f32>() / values.len() as f32;
        let deviation =
            (values.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / values.len() as f32).sqrt();
        let noise = luminance_noise(&blurred, width, height, SRGB);
        assert!(
            (noise / deviation - 1.0).abs() < 0.2,
            "{noise} against {deviation}"
        );
    }

    #[test]
    fn texture_leaves_measured_noise_alone_and_raises_detail() {
        // A noisy flat sky, with a sharp ripple in its right sixth: most of
        // the picture is sky, as in an astronomical picture.
        let (width, height) = (240, 40);
        let (rgb, around) = gray(width, height, |x, y| {
            let ripple = if x >= 200 && x % 4 < 2 { 0.15 } else { 0.0 };
            0.3 + ripple + noise_at(y * width + x, 0.04)
        });
        let noise = luminance_noise(&rgb[..], width, height, SRGB);
        let texture = |noise: f32| Tone {
            texture: 1.0,
            noise,
            ..Tone::default()
        };
        // How far Texture moves pixels, on average, in a band of columns.
        let change = |tone: &Tone, columns: std::ops::Range<usize>| {
            let mut sum = 0.0;
            for x in columns.clone() {
                let at_ = 20 * width + x;
                sum += (at(tone, &rgb, &around, at_)[0] - rgb[at_ * 3]).abs();
            }
            sum / columns.len() as f32
        };
        let unmeasured = change(&texture(0.0), 10..70);
        let measured = change(&texture(noise), 10..70);
        assert!(
            measured < unmeasured * 0.5,
            "the sky's noise: {measured} against {unmeasured}"
        );
        assert!(
            change(&texture(noise), 205..235) > 0.03,
            "the ripple is still raised"
        );
    }

    #[test]
    fn hdr_lifts_highlights_toward_the_peak_and_leaves_the_rest() {
        let sdr = Tone {
            exposure: 1.5,
            whites: 0.5,
            ..Tone::default()
        };
        let hdr = Tone {
            hdr: true,
            headroom: 2.0,
            ..sdr
        };
        assert_eq!(sdr.peak(), 1.0);
        // Two stops: four times SDR white's light, on the extended curve.
        assert!((extended_srgb_decode(hdr.peak()) - 4.0).abs() < 1e-4);
        let peak = hdr.peak();
        // Below SDR white the two agree.
        for x in [0.0_f32, 0.02, 0.05, 0.1] {
            assert!((sdr.curve(x) - hdr.curve(x)).abs() < 1e-6, "{x}");
        }
        // Above it SDR clips at 1; HDR rises with the input until it meets
        // its peak, and never passes it.
        let mut last = 1.0;
        for x in [0.4_f32, 0.6, 0.8, 1.0] {
            assert!(sdr.curve(x) <= 1.0, "{x}");
            let lifted = hdr.curve(x);
            assert!(lifted > last && lifted < peak, "{x}: {lifted}");
            last = lifted;
        }
        assert!(hdr.curve(2.0) <= peak);
        // Through most of the headroom a value passes as it is, so an HDR
        // stretch's highlights keep their contrast.
        let plain = Tone {
            hdr: true,
            headroom: 2.0,
            ..Tone::default()
        };
        for value in [1.1_f32, 1.3, 1.6] {
            let toned = plain.apply([value; 3], SRGB);
            assert!((toned[0] - value).abs() < 1e-5, "{value}: {toned:?}");
        }
        // A colored highlight keeps its color, within the peak.
        let color = hdr.apply([0.9, 0.5, 0.2], SRGB);
        assert!(color.iter().all(|channel| *channel <= peak));
        assert!(color[0] > color[1] && color[1] > color[2], "{color:?}");
        assert!(SRGB.luma(color) > 1.0, "{color:?}");
        // Saturation pushes no channel past the peak.
        let saturated = Tone {
            saturation: 1.0,
            ..hdr
        }
        .apply([0.95, 0.2, 0.1], SRGB);
        assert!(
            saturated.iter().all(|channel| *channel <= peak + 1e-6),
            "{saturated:?}"
        );
    }

    #[test]
    fn dehaze_keeps_a_large_bright_area() {
        // A gray square of 0.9, 41 pixels across, in a sky of 0.1.
        let (width, height) = (121, 121);
        let (rgb, around) = gray(width, height, |x, y| {
            if (40..81).contains(&x) && (40..81).contains(&y) {
                0.9
            } else {
                0.1
            }
        });
        let dehaze = Tone {
            dehaze: 1.0,
            ..Tone::default()
        };
        let core = at(&dehaze, &rgb, &around, 60 * width + 60)[0];
        assert!(core > 0.8, "the core stays bright: {core}");
        let sky = at(&dehaze, &rgb, &around, 5 * width + 5)[0];
        assert!(sky < 0.02, "the sky's veil goes: {sky}");
    }

    #[test]
    fn shadows_lift_a_dark_field_and_keep_a_star_s_contrast() {
        // A dark field with one bright pixel in the middle.
        let (width, height) = (61, 61);
        let middle = 30 * width + 30;
        let (rgb, around) = gray(
            width,
            height,
            |x, y| {
                if (x, y) == (30, 30) { 0.8 } else { 0.1 }
            },
        );
        let shadows = Tone {
            shadows: 1.0,
            ..Tone::default()
        };
        let field = at(&shadows, &rgb, &around, 0)[0];
        let star = at(&shadows, &rgb, &around, middle)[0];
        assert!(field > 0.15, "the field is lifted: {field}");
        // On its own a pixel of 0.8 would barely move; in a dark field it
        // moves with the field, so the star stays as far above it.
        assert!(star - field > 0.8 - 0.1 - 0.02, "{star} over {field}");
    }

    #[test]
    fn clarity_and_texture_raise_detail_around_their_bases() {
        // A smooth ramp with a faint ripple of 3 pixels across it.
        let (width, height) = (120, 9);
        let ripple = |x: usize| if x.is_multiple_of(3) { 0.03 } else { 0.0 };
        let (rgb, around) = gray(width, height, |x, _| {
            0.3 + 0.3 * x as f32 / 120.0 + ripple(x)
        });
        let spread = |tone: &Tone| {
            let row: Vec<f32> = (40..80)
                .map(|x| at(tone, &rgb, &around, 4 * width + x)[0])
                .collect();
            row.windows(3).map(|w| (w[0] - w[1]).abs()).sum::<f32>()
        };
        let base = spread(&Tone::default());
        assert!(
            spread(&Tone {
                texture: 1.0,
                ..Tone::default()
            }) > base * 1.2
        );
        assert!(
            spread(&Tone {
                texture: -1.0,
                ..Tone::default()
            }) < base * 0.9
        );
        assert!(
            spread(&Tone {
                clarity: 1.0,
                ..Tone::default()
            }) > base * 1.2
        );
    }

    /// A Tone step over waves of `length` pixels, `swing` to each side of
    /// their middle: how many times as high the step leaves them, along
    /// the middle of a wide gray picture.
    fn wave_gain(tone: &Tone, length: f32, swing: f32) -> f32 {
        let (width, height) = (900, 5);
        let wave = |x: usize| 0.4 + swing * (x as f32 * std::f32::consts::TAU / length).sin();
        let rgb: Vec<f32> = (0..width * height)
            .flat_map(|at| [wave(at % width); 3])
            .collect();
        let around = neighborhoods(&rgb, width, height, tone.windows(), SRGB);
        let row: Vec<f32> = (300..600)
            .map(|x| at(tone, &rgb, &around, 2 * width + x)[0])
            .collect();
        let (low, high) = row.iter().fold((f32::MAX, f32::MIN), |(low, high), value| {
            (low.min(*value), high.max(*value))
        });
        (high - low) / (2.0 * swing)
    }

    #[test]
    fn a_scale_chooses_how_large_the_detail_is() {
        let clarity = |clarity_scale: f32| Tone {
            clarity: 1.0,
            clarity_scale,
            ..Tone::default()
        };
        // Waves of 30 pixels are detail to every window but the smallest;
        // waves of 300 are detail to the wide one alone.
        assert!(wave_gain(&clarity(48.0), 30.0, 0.02) > 1.7);
        assert!(wave_gain(&clarity(200.0), 30.0, 0.02) > 1.7);
        assert!(wave_gain(&clarity(8.0), 30.0, 0.02) < 1.6);
        assert!(
            wave_gain(&clarity(200.0), 300.0, 0.02) > wave_gain(&clarity(48.0), 300.0, 0.02) + 0.5
        );
        let texture = |texture_scale: f32| Tone {
            texture: 1.0,
            texture_scale,
            ..Tone::default()
        };
        assert!(wave_gain(&texture(8.0), 24.0, 0.06) > wave_gain(&texture(3.0), 24.0, 0.06) + 0.1);
    }

    /// Texture over a wide window draws no dark square around a star.
    #[test]
    fn a_wide_texture_keeps_off_stars() {
        let (width, height) = (81, 81);
        let (rgb, _) = gray(width, height, |x, y| {
            let from = (x as f32 - 40.0).powi(2) + (y as f32 - 40.0).powi(2);
            0.15 + 0.7 * (-from / 18.0).exp()
        });
        let darkest = |tone: &Tone| {
            let around = neighborhoods(&rgb, width, height, tone.windows(), SRGB);
            (0..width * height)
                .map(|index| at(tone, &rgb, &around, index)[0])
                .fold(f32::MAX, f32::min)
        };
        for texture_scale in [6.0, 9.0, 12.0] {
            let tone = Tone {
                texture: 1.0,
                texture_scale,
                ..Tone::default()
            };
            let darkest = darkest(&tone);
            assert!(darkest > 0.135, "{texture_scale}: {darkest}");
        }
        assert_eq!(Tone::default().texture_off_stars(), 0.0);
    }

    /// A step that does not set the scales, as one saved before they were
    /// made, reads the windows it always read. A scale whose control is 0
    /// widens nothing.
    #[test]
    fn a_step_without_scales_reads_the_usual_windows() {
        let usual = Windows {
            local: LOCAL_RADIUS,
            detail: DETAIL_RADIUS,
            clarity: LOCAL_RADIUS,
        };
        let earlier: Tone =
            serde_json::from_value(json!({ "clarity": 0.5, "texture": 0.5 })).unwrap();
        assert_eq!(earlier.windows(), usual);
        let unused: Tone = serde_json::from_value(
            json!({ "dehaze": 0.5, "clarity_scale": 200.0, "texture_scale": 9.0 }),
        )
        .unwrap();
        assert_eq!(unused.windows(), usual);
        let set: Tone = serde_json::from_value(
            json!({ "clarity": 0.5, "clarity_scale": 900.0, "texture": 0.5, "texture_scale": 0.0 }),
        )
        .unwrap();
        assert_eq!(
            set.windows(),
            Windows {
                local: LOCAL_RADIUS,
                detail: 1,
                clarity: 256
            }
        );
        assert_eq!(set.windows().reach(), 256);
        let not_a_number = Tone {
            clarity_scale: f32::NAN,
            texture_scale: f32::NAN,
            ..Tone::default()
        };
        assert_eq!(not_a_number.held(), Tone::default());
    }

    #[test]
    fn dehaze_takes_away_a_gray_veil_and_keeps_a_colored_glow() {
        // A gray veil of 0.2 with a red glow on its right half.
        let (width, height) = (60, 9);
        let rgb: Vec<f32> = (0..width * height)
            .flat_map(|at| {
                if at % width < 30 {
                    [0.2, 0.2, 0.2]
                } else {
                    [0.6, 0.2, 0.2]
                }
            })
            .collect();
        let around = neighborhoods(&rgb, width, height, Tone::default().windows(), SRGB);
        let dehaze = Tone {
            dehaze: 1.0,
            ..Tone::default()
        };
        let sky = at(&dehaze, &rgb, &around, 4 * width + 5);
        let glow = at(&dehaze, &rgb, &around, 4 * width + 55);
        assert!(sky[0] < 0.05, "the veil goes: {sky:?}");
        // The glow keeps more red than green: its color grows stronger.
        assert!(glow[0] > 0.4 && glow[1] < 0.05, "{glow:?}");
        // Negative Dehaze adds a veil: the sky's contrast with the glow
        // falls.
        let haze = Tone {
            dehaze: -1.0,
            ..Tone::default()
        };
        let sky = at(&haze, &rgb, &around, 4 * width + 25);
        let glow = at(&haze, &rgb, &around, 4 * width + 35);
        assert!(SRGB.luma(glow) - SRGB.luma(sky) < 0.8 * (SRGB.luma([0.6, 0.2, 0.2]) - 0.2));
    }
}
