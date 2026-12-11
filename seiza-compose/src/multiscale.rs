//! Multiscale tone: a curve of a picture's large-scale brightness, with the
//! fine detail over it kept.
//!
//! One operator, [`Multiscale`], makes three steps:
//!
//! - [`MultiscaleMode::Hdr`], Multiscale HDR. Where the large-scale
//!   brightness is above [`Multiscale::starts_at`], it moves: down, beneath
//!   SDR white, as PixInsight's HDRMultiscaleTransform compresses a bright
//!   core, or up, into the picture's HDR headroom, or part of each, as
//!   [`Multiscale::into_headroom`] says. The detail over it stays, or is
//!   strengthened, so a core that was pressed against white shows its
//!   structure.
//! - [`MultiscaleMode::ToSdr`], HDR to SDR. The large-scale brightness above
//!   a knee is brought under SDR white, and the detail goes back over it, so
//!   highlights keep the contrast a clip at white would flatten. Its result
//!   has nothing above 1.
//! - [`MultiscaleMode::Dark`], Multiscale HDR on dark structure. What is
//!   darker than its surroundings is made darker, the darker the more, so
//!   a dark nebula stands out from what it lies in front of. See
//!   [`ResolvedMultiscale::darkening`].
//!
//! # The base
//!
//! The large-scale brightness, the base, is the luminance's mean over a
//! square window of [`Multiscale::scale`] pixels either side, made
//! edge-aware over two scales as a guided filter makes one. A second, fine
//! window a quarter as wide gives a fine base: the fine window's mean,
//! drawn toward the pixel where the fine window's variance is large. The
//! base is the wide window's mean, drawn toward the fine base where the
//! wide window's variance is large. A window's variance counts as large
//! against [`EDGE`] of its mean, so the test is of contrast and holds in a
//! bright core and in dark sky alike.
//!
//! So in a smooth area the base is the wide mean and everything smaller
//! than the window is detail. Beside a star or across the rim of a core,
//! where the wide window holds an edge, the base falls back to the fine
//! mean, which the star is not in; on the star itself it is the star. A
//! plain blur would lift the sky around every star into a halo.
//!
//! Two windows were chosen over a stack of wavelet layers, as
//! HDRMultiscaleTransform has, because Tone and color already measures two
//! windows of means on the CPU and on the GPU, each across then down: the
//! step is drawn by the same passes, costs the same at any scale, and a
//! tile needs a margin of one window. The windows are in picture pixels,
//! so a picture is the same at any zoom and in an export.
//!
//! # The curve and the detail
//!
//! [`ResolvedMultiscale::curve`] maps the base; it never turns back, so
//! the brighter of two bases stays the brighter. The pixel's luminance
//! becomes the mapped base plus its own difference from the base, times a
//! gain that [`Multiscale::detail`] raises where the base moved. A result
//! above the mapped base rolls off toward the ceiling, the picture's peak
//! or SDR white, and red, green and blue are scaled alike, so a pixel
//! keeps its color.
//!
//! The Layered, HDR stretch of `seiza-stretch` compresses a core too, but
//! as part of a stretch, on linear samples, from maps measured at a quarter
//! of the resolution. This step works on the stretched picture, after any
//! stretch, at full resolution, and holds no stretch of its own.

use crate::space::WorkingSpace;
use serde::{Deserialize, Serialize};

/// Which of the three steps a [`Multiscale`] is.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MultiscaleMode {
    /// Multiscale HDR: the base above the threshold compressed beneath
    /// white, lifted into the headroom, or both.
    #[default]
    Hdr,
    /// HDR to SDR: the base above the knee brought under SDR white.
    ToSdr,
    /// Multiscale HDR on dark structure: what is darker than its
    /// surroundings made darker.
    Dark,
}

/// The settings of a multiscale step. A setting left out of its serialized
/// form takes [`Multiscale::hdr`]'s value.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Multiscale {
    pub mode: MultiscaleMode,
    /// How far the base moves, from 0, not at all, to 1; on dark structure,
    /// how much it is darkened. HDR to SDR always brings the whole range
    /// under white and does not read it.
    pub amount: f32,
    /// The base brightness where the step begins, from 0 to
    /// [`MAX_START`], on the picture's own scale, where 1 is SDR white.
    /// Beneath it the picture stays as it is.
    pub starts_at: f32,
    /// The half-width, in picture pixels, of the window whose mean is the
    /// base, from [`MIN_SCALE`] to [`MAX_SCALE`]: structure larger than
    /// this is large-scale, and smaller is detail.
    pub scale: f32,
    /// How much the detail over a base that moved is strengthened, from 0,
    /// kept as it is, to 1, [`DETAIL_GAIN`] times more of it where the base
    /// is brightest.
    pub detail: f32,
    /// For Multiscale HDR, the share of the change that goes above SDR
    /// white, from 0, all of it compression beneath white, to 1, all of it
    /// a lift into the headroom. A picture with no headroom is compressed
    /// whatever this is.
    pub into_headroom: f32,
    /// On dark structure, the brightness of the surroundings beneath which
    /// the picture stays as it is, on the picture's own scale: the darkest
    /// sky, where what is darker than its surroundings is noise. Over
    /// [`DARK_RAMP`] above it the step comes in.
    pub protect_below: f32,
    /// The brightest value of the picture the step works on: 1 for an SDR
    /// picture. Not a control; a picture sets it when it renders the step,
    /// to the peak the steps before leave, which is above 1 in a picture
    /// with headroom and after an HDR Tone step.
    pub peak: f32,
}

/// The least half-width of the wide window, in pixels.
pub const MIN_SCALE: f32 = 4.0;
/// The greatest half-width of the wide window, in pixels: the widest
/// window the GPU draws.
pub const MAX_SCALE: f32 = 256.0;
/// The highest threshold or knee, so some range is left above it.
pub const MAX_START: f32 = 0.98;
/// How many times narrower the fine window is than the wide one.
pub const FINE_DIVISOR: f32 = 4.0;
/// A window's standard deviation, as a share of its mean, at which the
/// window counts as half edge.
pub const EDGE: f32 = 0.1;
/// The variance added to that, so a window of black is not all edge: a
/// standard deviation of 0.01.
pub const EDGE_FLOOR: f32 = 1.0e-4;
/// How far Multiscale HDR at full amount compresses: a base at SDR white
/// comes down to `1 / (1 + COMPRESSION)` of the way from the threshold.
pub const COMPRESSION: f32 = 3.0;
/// How much detail a `detail` of 1 adds where the base is brightest.
pub const DETAIL_GAIN: f32 = 2.0;

/// How much dark structure is darkened at full amount: a pixel is
/// multiplied by its brightness as a share of its surroundings', to this
/// power.
pub const DARK_POWER: f32 = 2.5;
/// [`EDGE`] for the surroundings of dark structure. A dark nebula is itself
/// an edge in its window, and the surroundings stay the window's mean
/// except at far sharper ones, such as a bright star's.
pub const DARK_EDGE: f32 = 0.35;
/// The range of brightness above [`Multiscale::protect_below`] over which
/// the darkening of dark structure comes in.
pub const DARK_RAMP: f32 = 0.1;

/// Each control: its field name, its label, and its range.
pub const CONTROLS: [(&str, &str, f32, f32); 6] = [
    ("amount", "Amount", 0.0, 1.0),
    ("starts_at", "Starts at", 0.0, MAX_START),
    ("scale", "Scale", MIN_SCALE, MAX_SCALE),
    ("detail", "Detail", 0.0, 1.0),
    ("into_headroom", "Into headroom", 0.0, 1.0),
    ("protect_below", "Protect below", 0.0, 0.5),
];

impl Default for Multiscale {
    fn default() -> Self {
        Self::hdr()
    }
}

/// Means over the two square windows around one pixel: of the luminance
/// and of its square, over the wide window and over the fine one.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Surroundings {
    pub wide: [f32; 2],
    pub fine: [f32; 2],
}

impl Surroundings {
    /// The surroundings of a pixel alone, whose base is the pixel.
    pub fn of_pixel(luminance: f32) -> Self {
        let means = [luminance, luminance * luminance];
        Self {
            wide: means,
            fine: means,
        }
    }
}

/// The luminance of a pixel, 0 where it is not covered.
fn luminance_of(color: [f32; 3], space: WorkingSpace) -> f32 {
    if color.iter().all(|channel| channel.is_finite()) {
        space.luma(color)
    } else {
        0.0
    }
}

/// Each pixel's luminance in a picture, red, green and blue interleaved, as
/// [`surroundings`] measures it: 0 where a pixel is not covered.
pub fn luminances(rgb: &[f32], space: WorkingSpace) -> Vec<f32> {
    rgb.as_chunks::<3>()
        .0
        .iter()
        .map(|pixel| luminance_of(*pixel, space))
        .collect()
}

/// Each pixel's [`Surroundings`] in a picture of `width` by `height`
/// pixels whose luminances are `luminance`, over windows of `radius` and
/// `fine` pixels either side. A window near the picture's edge holds only
/// the pixels inside it.
pub fn surroundings(
    luminance: &[f32],
    width: usize,
    height: usize,
    radius: usize,
    fine: usize,
) -> Vec<Surroundings> {
    let squared: Vec<f32> = luminance.iter().map(|value| value * value).collect();
    let wide = [
        box_mean(luminance, width, height, radius),
        box_mean(&squared, width, height, radius),
    ];
    let fine = [
        box_mean(luminance, width, height, fine),
        box_mean(&squared, width, height, fine),
    ];
    (0..luminance.len())
        .map(|at| Surroundings {
            wide: [wide[0][at], wide[1][at]],
            fine: [fine[0][at], fine[1][at]],
        })
        .collect()
}

/// The mean of each row of `plane` over `radius` samples either side, the
/// window cut at the row's ends. A row's running sum is of whole numbers,
/// each sample in steps of 2 to the -32, so a sum is exact: a mean is the
/// same wherever its row starts, to the bit, and a window of any width
/// costs the same.
fn row_means(plane: &[f32], width: usize, radius: usize) -> Vec<f32> {
    use rayon::prelude::*;
    /// The steps in 1, and the largest sample counted: sums of a row of
    /// such samples fit 64 bits.
    const STEPS: f64 = 4_294_967_296.0;
    const LARGEST: f64 = 1024.0;
    let mut out = vec![0.0_f32; plane.len()];
    out.par_chunks_mut(width)
        .zip(plane.par_chunks(width))
        .for_each(|(out, row)| {
            let mut sums = Vec::with_capacity(width + 1);
            let mut sum = 0_i64;
            sums.push(sum);
            for value in row {
                sum += (f64::from(*value).clamp(-LARGEST, LARGEST) * STEPS).round() as i64;
                sums.push(sum);
            }
            for (x, mean) in out.iter_mut().enumerate() {
                let low = x.saturating_sub(radius);
                let high = (x + radius).min(width - 1);
                let total = (sums[high + 1] - sums[low]) as f64;
                *mean = (total / STEPS / (high - low + 1) as f64) as f32;
            }
        });
    out
}

/// `plane`, of `width` by `height`, with its rows as columns.
pub(crate) fn transposed(plane: &[f32], width: usize, height: usize) -> Vec<f32> {
    use rayon::prelude::*;
    let mut out = vec![0.0_f32; plane.len()];
    out.par_chunks_mut(height)
        .enumerate()
        .for_each(|(x, column)| {
            for (y, value) in column.iter_mut().enumerate() {
                *value = plane[y * width + x];
            }
        });
    out
}

/// The mean of `plane` over the square of `2 × radius + 1` pixels around
/// each pixel, the square cut at the plane's edges: a mean across, then a
/// mean down.
pub(crate) fn box_mean(plane: &[f32], width: usize, height: usize, radius: usize) -> Vec<f32> {
    if plane.is_empty() || width == 0 || height == 0 {
        return Vec::new();
    }
    let across = row_means(plane, width, radius);
    let down = row_means(&transposed(&across, width, height), height, radius);
    transposed(&down, height, width)
}

/// A window's mean, drawn toward `value` where the window's standard
/// deviation is large beside `edge` of the mean.
fn toward([mean, squared]: [f32; 2], value: f32, edge: f32) -> f32 {
    let variance = (squared - mean * mean).max(0.0);
    let edge = edge * mean;
    mean + variance / (variance + edge * edge + EDGE_FLOOR) * (value - mean)
}

impl Multiscale {
    /// Multiscale HDR at its defaults.
    pub fn hdr() -> Self {
        Self {
            mode: MultiscaleMode::Hdr,
            amount: 0.5,
            starts_at: 0.6,
            scale: 64.0,
            detail: 0.5,
            into_headroom: 0.5,
            protect_below: 0.15,
            peak: 1.0,
        }
    }

    /// Multiscale HDR on dark structure at its defaults.
    pub fn dark() -> Self {
        Self {
            mode: MultiscaleMode::Dark,
            ..Self::hdr()
        }
    }

    /// HDR to SDR at its defaults.
    pub fn to_sdr() -> Self {
        Self {
            mode: MultiscaleMode::ToSdr,
            amount: 1.0,
            starts_at: 0.8,
            detail: 0.0,
            into_headroom: 0.0,
            ..Self::hdr()
        }
    }

    /// The same settings with each held to its range. A setting that is not
    /// a number takes [`Self::hdr`]'s value.
    pub fn held(self) -> Self {
        let defaults = Self::hdr();
        let hold = |value: f32, index: usize, default: f32| {
            let (_, _, low, high) = CONTROLS[index];
            if value.is_finite() {
                value.clamp(low, high)
            } else {
                default
            }
        };
        Self {
            mode: self.mode,
            amount: hold(self.amount, 0, defaults.amount),
            starts_at: hold(self.starts_at, 1, defaults.starts_at),
            scale: hold(self.scale, 2, defaults.scale),
            detail: hold(self.detail, 3, defaults.detail),
            into_headroom: hold(self.into_headroom, 4, defaults.into_headroom),
            protect_below: hold(self.protect_below, 5, defaults.protect_below),
            peak: if self.peak.is_finite() {
                self.peak.max(1.0)
            } else {
                1.0
            },
        }
    }

    /// Whether the step changes the picture, and so reads each pixel's
    /// surroundings: HDR to SDR always, Multiscale HDR above an amount of 0.
    pub fn is_local(&self) -> bool {
        match self.mode {
            MultiscaleMode::ToSdr => true,
            MultiscaleMode::Hdr | MultiscaleMode::Dark => self.held().amount > 0.0,
        }
    }

    /// The half-widths of the wide and the fine windows, in pixels.
    pub fn windows(&self) -> [usize; 2] {
        let scale = self.held().scale;
        [
            scale.round() as usize,
            (scale / FINE_DIVISOR).round().max(1.0) as usize,
        ]
    }

    /// The step as a render applies it.
    pub fn resolved(&self) -> ResolvedMultiscale {
        let held = self.held();
        let to_sdr = held.mode == MultiscaleMode::ToSdr;
        let dark = held.mode == MultiscaleMode::Dark;
        let amount = if to_sdr { 1.0 } else { held.amount };
        ResolvedMultiscale {
            mode: held.mode,
            amount,
            start: if dark {
                held.protect_below
            } else {
                held.starts_at
            },
            detail: DETAIL_GAIN * held.detail * amount,
            // With no headroom there is nowhere to lift to.
            into_headroom: if to_sdr || dark || held.peak <= 1.0 {
                0.0
            } else {
                held.into_headroom
            },
            peak: held.peak,
        }
    }
}

/// A [`Multiscale`] step with its settings held and worked out: what the
/// CPU render applies and what the GPU's shader reads.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ResolvedMultiscale {
    /// Which of the three steps it is.
    pub mode: MultiscaleMode,
    /// How far the base moves, from 0 to 1.
    pub amount: f32,
    /// The base brightness where the step begins; on dark structure, the
    /// surroundings' brightness.
    pub start: f32,
    /// How much detail is added where the base is brightest.
    pub detail: f32,
    /// The share of Multiscale HDR's change that is a lift into the
    /// headroom.
    pub into_headroom: f32,
    /// The brightest value of the picture the step works on, 1 or more.
    pub peak: f32,
}

impl ResolvedMultiscale {
    fn is_to_sdr(&self) -> bool {
        self.mode == MultiscaleMode::ToSdr
    }

    /// What a pixel of this `luminance` with these surroundings is
    /// multiplied by, on dark structure: 1 where it is as bright as its
    /// surroundings or brighter, and less the further beneath them it is.
    ///
    /// The fine base is compared with the surroundings, the wide window's
    /// mean, so the noise of single pixels is not taken for structure. The
    /// surroundings are drawn toward the fine base where the wide window
    /// holds a sharp edge, as [`DARK_EDGE`] counts one, so the sky beside a
    /// bright star is not taken for dark.
    ///
    /// Inverting the picture and compressing it there would lift every dark
    /// area toward gray, the sky first. This takes the dark down and leaves
    /// the sky.
    pub fn darkening(&self, luminance: f32, around: &Surroundings) -> f32 {
        let fine = toward(around.fine, luminance, EDGE);
        let surroundings = toward(around.wide, fine, DARK_EDGE).max(0.0);
        let left = (fine / surroundings.max(1.0e-4)).clamp(1.0e-3, 1.0);
        let along = ((around.wide[0] - self.start) / DARK_RAMP).clamp(0.0, 1.0);
        let applies = along * along * (3.0 - 2.0 * along);
        left.powf(DARK_POWER * self.amount * applies)
    }

    /// The base of a pixel of this `luminance` with these surroundings.
    pub fn base(&self, luminance: f32, around: &Surroundings) -> f32 {
        toward(around.wide, toward(around.fine, luminance, EDGE), EDGE).max(0.0)
    }

    /// The curve of the base: where a base of `base` goes. Beneath
    /// [`Self::start`] it is the base itself, and it never turns back.
    pub fn curve(&self, base: f32) -> f32 {
        let start = self.start;
        if base <= start {
            return base;
        }
        if self.is_to_sdr() {
            // The range from the knee to the peak onto the range from the
            // knee to white: slope 1 at the knee, and still rising at the
            // peak.
            let top = self.peak.max(1.0);
            let ratio = (top - start) / (1.0 - start);
            let along = (base.min(top) - start) / (top - start);
            return start + (1.0 - start) * along * ratio / (1.0 + (ratio - 1.0) * along);
        }
        let along = (base - start) / (1.0 - start);
        let down = start + (1.0 - start) * along / (1.0 + COMPRESSION * along);
        // A base at SDR white goes to the peak, along a curve that leaves
        // the threshold with slope 1.
        let within = along.min(1.0);
        let up = (start + (1.0 - start) * within + (self.peak - 1.0) * within * within).max(base);
        let moved = (1.0 - self.into_headroom) * (down - base) + self.into_headroom * (up - base);
        base + self.amount * moved
    }

    /// How far above the threshold a base is, from 0 to 1: where detail is
    /// strengthened most.
    fn reach(&self, base: f32) -> f32 {
        let top = if self.is_to_sdr() {
            self.peak.max(1.0)
        } else {
            1.0
        };
        let along = ((base - self.start) / (top - self.start)).clamp(0.0, 1.0);
        along * (2.0 - along)
    }

    /// The brightest value the step gives a pixel it changes: SDR white for
    /// HDR to SDR, the picture's peak for Multiscale HDR.
    pub fn ceiling(&self) -> f32 {
        if self.is_to_sdr() { 1.0 } else { self.peak }
    }

    /// The new luminance of a pixel whose luminance is `own` and whose
    /// base is `base`.
    pub fn luminance(&self, own: f32, base: f32) -> f32 {
        let mapped = self.curve(base);
        let gain = self.detail * self.reach(base);
        // The pixel, moved as its base moved, with more of its detail.
        let value = own + (mapped - base) + gain * (own - base);
        // What is above both the mapped base and the pixel as it was rolls
        // off toward the ceiling. HDR to SDR counts the pixel only up to
        // its knee, so a pixel above white comes under it.
        let kept = if self.is_to_sdr() {
            own.min(self.start)
        } else {
            own
        };
        let from = mapped.max(kept);
        if value <= from {
            return value.max(0.0);
        }
        let room = self.ceiling() - from;
        if room <= 0.0 {
            return from;
        }
        from + room * (1.0 - (-(value - from) / room).exp())
    }

    /// The step applied to one pixel with surroundings of the pixel alone:
    /// the curve of its own luminance.
    pub fn apply(&self, color: [f32; 3], space: WorkingSpace) -> [f32; 3] {
        let luminance = luminance_of(color, space);
        self.apply_around(color, luminance, &Surroundings::of_pixel(luminance), space)
    }

    /// The step applied to one pixel, `color`, whose surroundings are
    /// `around`. `luminance` is the luminance the surroundings were
    /// measured with at this pixel; it differs from `color`'s where a heal
    /// changed the pixel after they were measured. A pixel that is not
    /// covered stays so.
    pub fn apply_around(
        &self,
        color: [f32; 3],
        luminance: f32,
        around: &Surroundings,
        space: WorkingSpace,
    ) -> [f32; 3] {
        if !color.iter().all(|channel| channel.is_finite()) {
            return color;
        }
        if self.mode == MultiscaleMode::Dark {
            let left = self.darkening(luminance, around);
            return color.map(|channel| channel * left);
        }
        let ceiling = self.ceiling();
        let brightest = color[0].max(color[1]).max(color[2]).max(0.0);
        // Multiscale HDR leaves a channel already above the peak where it
        // is; HDR to SDR brings every channel under white.
        let limit = if self.is_to_sdr() {
            ceiling
        } else {
            ceiling.max(brightest)
        };
        let own = space.luma(color);
        let mapped = self.luminance(own, self.base(luminance, around));
        if own <= 1.0e-8 {
            return [mapped.min(limit); 3];
        }
        let mut scale = mapped / own;
        if brightest * scale > limit {
            scale = limit / brightest;
        }
        color.map(|channel| (channel * scale).clamp(0.0, limit))
    }

    /// The step's numbers as the GPU's shader reads them: amount, start,
    /// detail, the share into the headroom, 1 for HDR to SDR and 2 for dark
    /// structure, the peak.
    pub fn packed(&self) -> [f32; 6] {
        [
            self.amount,
            self.start,
            self.detail,
            self.into_headroom,
            match self.mode {
                MultiscaleMode::Hdr => 0.0,
                MultiscaleMode::ToSdr => 1.0,
                MultiscaleMode::Dark => 2.0,
            },
            self.peak,
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SRGB: WorkingSpace = WorkingSpace::Srgb;

    /// A gray picture of `width` by `height` with `value(x, y)` at each
    /// pixel, through `step`.
    fn through(
        step: &Multiscale,
        width: usize,
        height: usize,
        value: impl Fn(usize, usize) -> f32,
    ) -> Vec<f32> {
        let rgb: Vec<f32> = (0..width * height)
            .flat_map(|at| [value(at % width, at / width); 3])
            .collect();
        let measured = luminances(&rgb, SRGB);
        let [radius, fine] = step.windows();
        let around = surroundings(&measured, width, height, radius, fine);
        let resolved = step.resolved();
        rgb.as_chunks::<3>()
            .0
            .iter()
            .enumerate()
            .map(|(at, pixel)| {
                SRGB.luma(resolved.apply_around(*pixel, measured[at], &around[at], SRGB))
            })
            .collect()
    }

    fn hdr(peak: f32) -> Multiscale {
        Multiscale {
            peak,
            ..Multiscale::hdr()
        }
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
    fn an_amount_of_zero_leaves_the_picture_as_it_is() {
        let step = Multiscale {
            amount: 0.0,
            ..hdr(1.8)
        };
        assert!(!step.is_local());
        let resolved = step.resolved();
        let picture = |x: usize, y: usize| 0.2 + 1.4 * ((x * 31 + y * 17) % 97) as f32 / 96.0;
        let rgb: Vec<f32> = (0..64 * 64)
            .flat_map(|at| {
                let value = picture(at % 64, at / 64);
                [value, value * 0.7, value * 1.1]
            })
            .collect();
        let measured = luminances(&rgb, SRGB);
        let around = surroundings(&measured, 64, 64, 16, 4);
        for (at, pixel) in rgb.as_chunks::<3>().0.iter().enumerate() {
            assert_eq!(
                resolved.apply_around(*pixel, measured[at], &around[at], SRGB),
                *pixel
            );
        }
    }

    #[test]
    fn a_flat_field_stays_flat_and_beneath_the_threshold_is_unchanged() {
        for step in [hdr(1.0), hdr(1.8), Multiscale::to_sdr()] {
            // Beneath the threshold, nothing changes.
            for value in through(&step, 48, 48, |_, _| 0.4) {
                assert!((value - 0.4).abs() < 1e-6, "{step:?}");
            }
        }
        // Above it, a flat field moves as the curve says, and stays flat.
        let step = hdr(1.0);
        let out = through(&step, 48, 48, |_, _| 0.9);
        let expected = step.resolved().curve(0.9);
        assert!(expected < 0.9);
        for value in out {
            assert!((value - expected).abs() < 1e-6);
        }
    }

    #[test]
    fn the_curve_never_turns_back() {
        let mut steps = vec![Multiscale::to_sdr(), hdr(1.0)];
        for share in [0.0, 0.3, 1.0] {
            for amount in [0.2, 1.0] {
                steps.push(Multiscale {
                    amount,
                    into_headroom: share,
                    ..hdr(1.82)
                });
            }
        }
        steps.push(Multiscale {
            peak: 1.82,
            ..Multiscale::to_sdr()
        });
        for step in steps {
            let resolved = step.resolved();
            let row: Vec<f32> = (0..=4000)
                .map(|index| resolved.curve(index as f32 / 2000.0))
                .collect();
            for pair in row.windows(2) {
                assert!(pair[1] >= pair[0] - 1e-6, "{step:?}");
            }
            // Beneath the threshold the curve is the base itself.
            assert_eq!(resolved.curve(0.3), 0.3);
        }
    }

    #[test]
    fn dark_structure_is_darkened_and_its_surroundings_are_kept() {
        let (width, height) = (240, 240);
        // A dark cloud 40 pixels across, half as bright as what it lies in
        // front of, and a star beside it.
        let from = |x: usize, y: usize, at: f32| {
            ((x as f32 - at).powi(2) + (y as f32 - 120.0).powi(2)).sqrt()
        };
        let scene = |x: usize, y: usize| {
            let cloud = 1.0 / (1.0 + (-(from(x, y, 90.0) - 20.0) / 2.0).exp());
            let star = 0.7 * (-(from(x, y, 190.0) / 2.5).powi(2)).exp();
            0.15 + 0.15 * cloud + star
        };
        let step = Multiscale {
            amount: 1.0,
            scale: 64.0,
            ..Multiscale::dark()
        };
        let out = through(&step, width, height, scene);
        let at = |x: usize, y: usize| out[y * width + x] / scene(x, y);
        // The cloud is darker, and as dark at its middle as it is wide.
        assert!(at(90, 120) < 0.5, "{}", at(90, 120));
        // Open sky, the star and the sky beside it are as they were.
        for (x, y) in [(20, 30), (190, 120), (198, 120), (190, 132)] {
            assert!((at(x, y) - 1.0).abs() < 0.03, "{x},{y}: {}", at(x, y));
        }
        // Nothing is made brighter.
        for y in 0..height {
            for x in 0..width {
                assert!(at(x, y) <= 1.0 + 1e-5, "{x},{y}");
            }
        }
        // Where the surroundings are as dark as the protected sky, the
        // picture stays as it is.
        let protected = Multiscale {
            protect_below: 0.4,
            ..step
        };
        for (at, value) in through(&protected, width, height, scene).iter().enumerate() {
            assert!((value - scene(at % width, at / width)).abs() < 1e-5);
        }
        // Nor does an amount of 0 change it.
        let off = Multiscale {
            amount: 0.0,
            ..step
        };
        assert!(!off.is_local());
        // A pixel alone has nothing to be darker than.
        assert_eq!(step.resolved().apply([0.2; 3], SRGB), [0.2; 3]);
    }

    #[test]
    fn into_headroom_chooses_compression_or_a_lift() {
        let at = |share: f32, peak: f32| {
            Multiscale {
                amount: 1.0,
                into_headroom: share,
                ..hdr(peak)
            }
            .resolved()
            .curve(1.0)
        };
        // All compression: a base at white comes down, as on an SDR picture.
        assert!((at(0.0, 1.82) - (0.6 + 0.4 / (1.0 + COMPRESSION))).abs() < 1e-6);
        // All lift: a base at white goes to the peak.
        assert!((at(1.0, 1.82) - 1.82).abs() < 1e-6);
        // With no headroom there is only compression, whatever the share.
        assert_eq!(at(1.0, 1.0), at(0.0, 1.0));
        assert!(at(1.0, 1.0) < 1.0);
    }

    /// The largest difference between neighbors three pixels apart along
    /// the middle row: the ripple's swing.
    fn swing(row: &[f32]) -> f32 {
        let (low, high) = row[20..row.len() - 20]
            .iter()
            .fold((f32::MAX, f32::MIN), |(low, high), value| {
                (low.min(*value), high.max(*value))
            });
        high - low
    }

    #[test]
    fn detail_on_a_moved_base_is_kept() {
        let (width, height) = (160, 96);
        // A ripple four pixels long and 0.04 from trough to crest, on a
        // plateau that climbs slowly.
        let plateau = |x: usize, _: usize| {
            0.85 + 0.0005 * x as f32 + 0.02 * (x as f32 * std::f32::consts::FRAC_PI_2).sin()
        };
        let middle = |out: &[f32]| -> Vec<f32> {
            let row = &out[(height / 2) * width..(height / 2 + 1) * width];
            // Take the slow climb out: each pixel less the mean of the four
            // around it, a whole ripple.
            (2..width - 2)
                .map(|x| row[x] - (row[x - 2] + row[x - 1] + row[x + 1] + row[x + 2]) / 4.0)
                .collect()
        };
        let before = swing(&middle(
            &(0..width * height)
                .map(|at| plateau(at % width, at / width))
                .collect::<Vec<_>>(),
        ));
        let plain = Multiscale {
            amount: 1.0,
            detail: 0.0,
            scale: 32.0,
            ..hdr(1.0)
        };
        // Compressed beneath white with Detail at 0: the base comes down
        // by a quarter of the range and the ripple keeps 97 % of its swing
        // or more. A curve of each pixel alone keeps a fifth of it.
        let compressed = through(&plain, width, height, plateau);
        let kept = swing(&middle(&compressed)) / before;
        assert!(kept > 0.97 && kept < 1.01, "{kept}");
        assert!(compressed[(height / 2) * width + 80] < 0.75);
        let resolved = plain.resolved();
        let alone: Vec<f32> = (0..width * height)
            .map(|at| resolved.curve(plateau(at % width, at / width)))
            .collect();
        assert!(swing(&middle(&alone)) / before < 0.25);
        // With Detail it is strengthened.
        let detailed = Multiscale {
            detail: 0.5,
            ..plain
        };
        let more = swing(&middle(&through(&detailed, width, height, plateau))) / before;
        assert!(more > 1.5, "{more}");
        // Lifted into the headroom, the ripple grows with its base.
        let lifted = Multiscale {
            into_headroom: 1.0,
            peak: 1.82,
            ..plain
        };
        let out = through(&lifted, width, height, plateau);
        assert!(out[(height / 2) * width + 80] > 1.2);
        assert!(swing(&middle(&out)) / before >= 1.0);
        // HDR to SDR: a ripple on a plateau above white comes under white
        // with most of its swing; a curve of each pixel keeps a fifth.
        let to_sdr = Multiscale {
            scale: 32.0,
            peak: 1.82,
            ..Multiscale::to_sdr()
        };
        let bright = |x: usize, y: usize| plateau(x, y) + 0.6;
        let out = through(&to_sdr, width, height, bright);
        assert!(out.iter().all(|value| *value <= 1.0));
        let kept = swing(&middle(&out)) / before;
        assert!(kept > 0.6, "{kept}");
        let resolved = to_sdr.resolved();
        let alone: Vec<f32> = (0..width * height)
            .map(|at| resolved.curve(bright(at % width, at / width)))
            .collect();
        assert!(swing(&middle(&alone)) / before < 0.3);
    }

    #[test]
    fn a_bright_star_on_dark_sky_gets_no_halo() {
        let (width, height) = (161, 161);
        // Sky at 0.3 with a bloated star of Gaussian width 5 pixels reaching
        // 1.2;
        // the threshold is beneath the sky, so the whole picture moves.
        let star = |x: usize, y: usize| {
            let (dx, dy) = (x as f32 - 80.0, y as f32 - 80.0);
            0.3 + 0.9 * (-(dx * dx + dy * dy) / 50.0).exp()
        };
        for step in [
            Multiscale {
                amount: 1.0,
                starts_at: 0.1,
                scale: 32.0,
                ..hdr(1.0)
            },
            Multiscale {
                amount: 1.0,
                starts_at: 0.1,
                scale: 32.0,
                into_headroom: 1.0,
                ..hdr(1.82)
            },
            Multiscale {
                starts_at: 0.1,
                scale: 32.0,
                peak: 1.82,
                ..Multiscale::to_sdr()
            },
        ] {
            let out = through(&step, width, height, star);
            // Far from the star the sky is where the curve puts it.
            let sky = step.resolved().curve(0.3);
            assert!((out[5 * width + 5] - sky).abs() < 1e-4, "{step:?}");
            // The same with a plain mean over the wide window as the base.
            let resolved = step.resolved();
            let measured: Vec<f32> = (0..width * height)
                .map(|at| star(at % width, at / width))
                .collect();
            let [radius, fine] = step.windows();
            let around = surroundings(&measured, width, height, radius, fine);
            // From 19 pixels out, where the star itself is under 1e-3 of
            // the sky, to the window's reach: the sky is within 0.01 of
            // where the curve puts it (0.008 compressed, where a plain mean
            // moves it 0.037). The fine window still takes the star's
            // faint wing for part of the sky's base.
            let (mut worst, mut blurred) = (0.0_f32, 0.0_f32);
            for y in 0..height {
                for x in 0..width {
                    let (dx, dy) = (x as f32 - 80.0, y as f32 - 80.0);
                    let distance = (dx * dx + dy * dy).sqrt();
                    if (19.0..60.0).contains(&distance) {
                        let at = y * width + x;
                        worst = worst.max((out[at] - sky).abs());
                        let plain = resolved.luminance(measured[at], around[at].wide[0]);
                        blurred = blurred.max((plain - sky).abs());
                    }
                }
            }
            assert!(worst < 0.01, "{step:?}: {worst}");
            assert!(
                blurred < 0.01 || blurred > 3.0 * worst,
                "{step:?}: {worst} against {blurred}"
            );
        }
    }

    #[test]
    fn hdr_to_sdr_leaves_nothing_above_white_and_keeps_the_order_of_bases() {
        let step = Multiscale {
            peak: 1.82,
            scale: 16.0,
            detail: 1.0,
            ..Multiscale::to_sdr()
        };
        let resolved = step.resolved();
        // A picture of every brightness up to past the peak, in color.
        let (width, height) = (96, 96);
        let rgb: Vec<f32> = (0..width * height)
            .flat_map(|at| {
                let (x, y) = (at % width, at / width);
                let value = 2.0 * x as f32 / width as f32 + 0.3 * ((y * 7 + x * 3) % 5) as f32;
                [value * 1.2, value, value * 0.6]
            })
            .collect();
        let measured = luminances(&rgb, SRGB);
        let [radius, fine] = step.windows();
        let around = surroundings(&measured, width, height, radius, fine);
        for (at, pixel) in rgb.as_chunks::<3>().0.iter().enumerate() {
            let out = resolved.apply_around(*pixel, measured[at], &around[at], SRGB);
            assert!(out.iter().all(|channel| (0.0..=1.0).contains(channel)));
        }
        // Flat fields of rising brightness come out in the same order, and
        // one beneath the knee is unchanged.
        let fields: Vec<f32> = [0.5, 0.8, 0.9, 1.0, 1.2, 1.5, 1.8]
            .into_iter()
            .map(|value| through(&step, 40, 40, |_, _| value)[20 * 40 + 20])
            .collect();
        assert_eq!(fields[0], 0.5);
        for pair in fields.windows(2) {
            assert!(pair[1] > pair[0], "{fields:?}");
        }
        assert!(fields[6] <= 1.0);
        // An uncovered pixel stays uncovered.
        let uncovered = resolved.apply([f32::NAN; 3], SRGB);
        assert!(uncovered.iter().all(|channel| channel.is_nan()));
    }

    #[test]
    fn settings_are_held_to_their_ranges_and_read_from_json() {
        let step: Multiscale = serde_json::from_value(serde_json::json!({
            "mode": "to_sdr", "starts_at": 3.0, "scale": 1.0
        }))
        .unwrap();
        let held = Multiscale {
            detail: f32::NAN,
            ..step
        }
        .held();
        assert_eq!(held.mode, MultiscaleMode::ToSdr);
        assert_eq!(held.starts_at, MAX_START);
        assert_eq!(held.scale, MIN_SCALE);
        assert_eq!(held.detail, Multiscale::hdr().detail);
        assert_eq!(held.peak, 1.0);
        assert_eq!(Multiscale::hdr().windows(), [64, 16]);
    }
}
