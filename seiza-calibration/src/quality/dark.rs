//! Bias and dark frames: level, noise, banding, and hot pixels.
//!
//! A bias is a dark of zero length, so one measurement serves both. Frames are
//! measured raw, as the camera wrote them; a CFA frame needs no special
//! handling because no light reaches it.

use super::{
    FRAME_QUALITY_ALGORITHM_VERSION, Finding, FindingCode, FrameVerdict, Limits, MIN_PEERS,
    first_frame_quality_algorithm_version, median_of,
};
use crate::{Error, LinearImageRef, Result};
use rayon::prelude::*;
use seiza_stats::{NORMAL_MAD_SCALE, median_in_place, robust_sigma_in_place};
use serde::{Deserialize, Serialize};

/// Read every this many samples to find the level, as
/// `seiza_stacking::DarkLevel` does, so the two agree.
const LEVEL_STRIDE: usize = 16;
/// Most rows read to estimate noise.
const NOISE_ROWS: usize = 512;
/// Most second differences kept from those rows along each axis.
const NOISE_SAMPLES: usize = 1 << 20;
/// Fewest second differences a noise estimate needs.
const MIN_NOISE_SAMPLES: usize = 1024;
/// A second difference has coefficients 1, -2, 1, so independent samples
/// with noise sigma give a difference with sqrt(6) sigma.
const SECOND_DIFFERENCE_GAIN_SQUARED: f64 = 6.0;
/// Second differences further than this many robust sigmas from their median
/// are left out of the noise.
const DIFFERENCE_CLIP_SIGMA: f64 = 4.0;
/// Samples further than this many pixel spreads from the level are left out
/// of row and column means, so hot pixels and cosmic rays do not read as
/// banding.
const PROFILE_CLIP_SIGMA: f32 = 5.0;
/// Rows or columns in the running median that removes slow trends, such as
/// amplifier glow, before banding is measured.
const TREND_WINDOW: usize = 33;

/// Settings for [`measure_dark`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct DarkMeasureOptions {
    /// A sample this many times the pixel noise above the level counts as a
    /// hot pixel.
    pub hot_sigma: f32,
}

impl Default for DarkMeasureOptions {
    fn default() -> Self {
        Self { hot_sigma: 10.0 }
    }
}

/// What [`measure_dark`] found in one bias or dark frame. Values are in the
/// frame's own sample units.
#[cfg_attr(feature = "json", derive(schemars::JsonSchema))]
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct DarkMeasurement {
    /// [`super::FRAME_QUALITY_ALGORITHM_VERSION`] when this was measured; 1
    /// in a measurement stored before measurements carried a version.
    #[serde(default = "first_frame_quality_algorithm_version")]
    pub algorithm_version: u32,
    /// Image width in pixels.
    pub width: usize,
    /// Image height in pixels.
    pub height: usize,
    /// Median of every sixteenth sample: the estimator
    /// `seiza_stacking::DarkLevel` uses. On whole-number samples it moves in
    /// whole steps; [`Self::mean_level`] does not.
    pub level: f32,
    /// Mean of every sample within five pixel spreads of [`Self::level`], so
    /// hot pixels and cosmic rays are left out. It follows a drift smaller
    /// than one sample step, which the median cannot. Screening compares
    /// levels by it. `None` in a measurement made before version 2.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[cfg_attr(feature = "ts", ts(optional))]
    pub mean_level: Option<f32>,
    /// The spacing of the sample values the camera writes, from the values
    /// near the level: 1 for 16-bit data, 16 for 12-bit data written as
    /// 16-bit, 4 for 14-bit. `None` when those values are not whole numbers,
    /// as in a frame that was scaled or calibrated, and in a measurement made
    /// before version 2.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[cfg_attr(feature = "ts", ts(optional))]
    pub sample_step: Option<f32>,
    /// Normal-equivalent median absolute deviation of those samples around
    /// the level. It includes glow and pattern as well as noise.
    pub sigma: f32,
    /// Pixel-scale noise from second differences, along whichever axis is
    /// quieter so banding does not inflate it. Outliers are clipped, and the
    /// rest give a root mean square, which moves smoothly even on integer
    /// samples.
    pub noise: f32,
    /// Robust spread of row means once a slow trend is removed.
    pub row_banding: f32,
    /// Robust spread of column means once a slow trend is removed.
    pub column_banding: f32,
    /// Samples above [`Self::hot_threshold`].
    pub hot_pixels: u64,
    /// The level plus [`DarkMeasureOptions::hot_sigma`] times the noise.
    pub hot_threshold: f32,
}

/// Measure one bias or dark frame. Non-finite samples are ignored.
pub fn measure_dark(
    image: LinearImageRef<'_>,
    options: &DarkMeasureOptions,
) -> Result<DarkMeasurement> {
    if !options.hot_sigma.is_finite() || options.hot_sigma <= 0.0 {
        return Err(Error::FrameQuality(
            "hot_sigma must be finite and positive".into(),
        ));
    }
    let (width, height, channels) = (image.width(), image.height(), image.channels());
    if width < 3 || height < 3 {
        return Err(Error::InvalidImage(
            "a dark must be at least 3 pixels on each side to measure".into(),
        ));
    }
    let data = image.data();
    let mut samples: Vec<f32> = data
        .iter()
        .step_by(LEVEL_STRIDE)
        .copied()
        .filter(|value| value.is_finite())
        .collect();
    let level = median_in_place(&mut samples).unwrap_or(0.0);
    let sigma = robust_sigma_in_place(&mut samples, level).unwrap_or(0.0);
    let noise = pixel_noise(image).unwrap_or(sigma);

    let spread = sigma.max(noise);
    let (low, high) = (
        level - PROFILE_CLIP_SIGMA * spread,
        level + PROFILE_CLIP_SIGMA * spread,
    );
    let sample_step = sample_step(data.iter().step_by(LEVEL_STRIDE).copied(), low, high);
    let hot_threshold = level + options.hot_sigma * noise;
    let row_width = width * channels;
    let profiles = data
        .par_chunks(row_width)
        // Each task keeps a column profile of its own; bound how many.
        .with_min_len(64)
        .fold(
            || Profiles::new(width),
            |mut profiles, row| {
                let (mut sum, mut count) = (0.0_f64, 0_u32);
                for (index, value) in row.iter().enumerate() {
                    if *value > hot_threshold {
                        profiles.hot_pixels += 1;
                    }
                    if *value >= low && *value <= high {
                        let column = index / channels;
                        profiles.column_sums[column] += f64::from(*value);
                        profiles.column_counts[column] += 1;
                        sum += f64::from(*value);
                        count += 1;
                    }
                }
                profiles.rows.push(if count == 0 {
                    f64::NAN
                } else {
                    sum / f64::from(count)
                });
                profiles
            },
        )
        .collect::<Vec<_>>();
    let mut rows = Vec::with_capacity(height);
    let mut column_sums = vec![0.0_f64; width];
    let mut column_counts = vec![0_u32; width];
    let mut hot_pixels = 0;
    for part in profiles {
        rows.extend(part.rows);
        for (total, sum) in column_sums.iter_mut().zip(part.column_sums) {
            *total += sum;
        }
        for (total, count) in column_counts.iter_mut().zip(part.column_counts) {
            *total += count;
        }
        hot_pixels += part.hot_pixels;
    }
    let columns: Vec<f64> = column_sums
        .iter()
        .zip(&column_counts)
        .map(|(sum, count)| {
            if *count == 0 {
                f64::NAN
            } else {
                sum / f64::from(*count)
            }
        })
        .collect();
    // The column sums hold every sample inside the clipping range once.
    let kept: u64 = column_counts.iter().map(|count| u64::from(*count)).sum();
    let mean_level = if kept == 0 {
        level
    } else {
        (column_sums.iter().sum::<f64>() / kept as f64) as f32
    };

    Ok(DarkMeasurement {
        algorithm_version: FRAME_QUALITY_ALGORITHM_VERSION,
        width,
        height,
        level,
        mean_level: Some(mean_level),
        sample_step,
        sigma,
        noise,
        row_banding: banding(&rows),
        column_banding: banding(&columns),
        hot_pixels,
        hot_threshold,
    })
}

/// Limits for [`screen_bias`]. Each [`Limits`] says where a frame turns
/// suspect and then poor; for each, higher is worse.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct BiasScreening {
    /// Distance of a frame's level from the set median, in units of the set's
    /// median pixel noise.
    pub level: Limits,
    /// Pixel noise as a ratio to the set median.
    pub noise: Limits,
    /// Row or column banding as a ratio to the frame's own pixel noise.
    pub banding: Limits,
}

impl Default for BiasScreening {
    fn default() -> Self {
        Self {
            level: Limits::new(1.0, 3.0),
            noise: Limits::new(1.1, 1.3),
            banding: Limits::new(0.25, 0.5),
        }
    }
}

/// Judge a set of bias frames that should match: one camera, gain, offset,
/// readout mode, and binning.
///
/// Banding is judged on each frame alone. With three or more frames, each is
/// also compared with the set median for level and noise. Levels are compared
/// by [`DarkMeasurement::mean_level`], so a level that moved by less than one
/// sample step does not read as a whole step. Returns one verdict per frame,
/// in input order.
pub fn screen_bias(frames: &[DarkMeasurement], screening: &BiasScreening) -> Vec<FrameVerdict> {
    let level = median_of(frames.iter().map(DarkMeasurement::screened_level));
    let noise = median_of(frames.iter().map(|frame| f64::from(frame.noise)));
    let peers = frames.len() >= MIN_PEERS && noise > 0.0;
    frames
        .iter()
        .map(|frame| {
            let mut findings = Vec::new();
            if peers {
                screening.level.check_above_against(
                    &mut findings,
                    FindingCode::Level,
                    (frame.screened_level() - level).abs() / noise,
                    Some(level),
                );
                screening.noise.check_above_against(
                    &mut findings,
                    FindingCode::Noise,
                    f64::from(frame.noise) / noise,
                    Some(noise),
                );
            }
            check_banding(&mut findings, screening.banding, frame);
            FrameVerdict::from_findings(findings)
        })
        .collect()
}

/// Limits for [`screen_darks`]. Each [`Limits`] says where a frame turns
/// suspect and then poor; for each, higher is worse. The two minimums count
/// in the camera's sample step ([`DarkMeasurement::sample_step`]), so a
/// change of a few ADU, normal at the low levels of a dark, is never flagged
/// however steady the rest of the set is.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct DarkScreening {
    /// How far a frame's level rises above the median level of its set, in
    /// units of the robust scatter of the set's levels, at least one sample
    /// step. A level below the median is never flagged: light can only add
    /// to a dark.
    pub level_rise: Limits,
    /// The smallest rise above the set's median level that is flagged, in
    /// sample steps.
    pub min_level_rise: f64,
    /// Pixel noise as a ratio to the median noise of the frames whose level
    /// passed, or of the whole set when fewer than half passed.
    pub noise: Limits,
    /// The smallest noise a frame adds to its set's median that is flagged,
    /// in sample steps. Noise sources add in quadrature, so the added noise
    /// is the square root of the difference of the squares.
    pub min_added_noise: f64,
    /// Hot pixel count as a ratio to the median count of the frames whose
    /// level passed, or of the whole set when fewer than half passed.
    pub hot_pixels: Limits,
    /// Row or column banding as a ratio to the frame's own pixel noise.
    pub banding: Limits,
}

impl Default for DarkScreening {
    fn default() -> Self {
        Self {
            // Levels that drift steadily through a session lie within about
            // 1.4 scatters of their median; stray light lifts a frame by
            // tens of ADU.
            level_rise: Limits::new(3.0, 5.0),
            min_level_rise: 5.0,
            noise: Limits::new(1.1, 1.3),
            // One step is about 3.5 times the noise rounding to whole steps
            // adds; below it a ratio of two small noises means little.
            min_added_noise: 1.0,
            hot_pixels: Limits::new(1.5, 3.0),
            banding: Limits::new(0.25, 0.5),
        }
    }
}

/// When the samples are not whole numbers the step is unknown, and screening
/// takes this share of the set's median pixel noise as one step: a 16-bit
/// camera with four ADU of read noise has a step a quarter of its noise.
const UNKNOWN_STEP_NOISE_SHARE: f64 = 0.25;

impl DarkMeasurement {
    /// The level screening compares: [`Self::mean_level`], or
    /// [`Self::level`] in a measurement made before it.
    pub(crate) fn screened_level(&self) -> f64 {
        f64::from(
            self.mean_level
                .filter(|level| level.is_finite())
                .unwrap_or(self.level),
        )
    }
}

/// The sample step of a set: the median of the steps its frames measured, or
/// without one a share of its median pixel noise. Zero when neither is known.
fn set_step(frames: &[DarkMeasurement]) -> f64 {
    let measured = median_of(
        frames
            .iter()
            .filter_map(|frame| frame.sample_step)
            .map(f64::from)
            .filter(|step| *step > 0.0),
    );
    if measured > 0.0 {
        return measured;
    }
    let noise = median_of(frames.iter().map(|frame| f64::from(frame.noise)));
    if noise > 0.0 {
        noise * UNKNOWN_STEP_NOISE_SHARE
    } else {
        0.0
    }
}

/// What [`screen_darks`] compares each dark's level with.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct LevelReference {
    /// The median level of three or more frames; of two, the lower level.
    pub level: f64,
    /// The unit a rise is counted in: the robust scatter of the levels, at
    /// least one sample step. Two frames give no scatter, so the lower
    /// frame's pixel noise stands in for it, at least one step.
    pub scale: f64,
    /// The smallest rise that is flagged, in the frames' sample units.
    pub min_rise: f64,
    /// Whether two frames set the reference, rather than a set's median.
    pub pair: bool,
}

impl LevelReference {
    /// The reference for a set of darks; `None` for fewer than two frames or
    /// levels that give no scale.
    pub(crate) fn of(frames: &[DarkMeasurement], screening: &DarkScreening) -> Option<Self> {
        let step = set_step(frames);
        let min_rise = screening.min_level_rise * step;
        let reference = match frames.len() {
            0 | 1 => return None,
            2 => {
                let lower = frames
                    .iter()
                    .min_by(|a, b| a.screened_level().total_cmp(&b.screened_level()))?;
                Self {
                    level: lower.screened_level(),
                    scale: f64::from(lower.noise).max(step),
                    min_rise,
                    pair: true,
                }
            }
            _ => {
                let mut levels: Vec<f64> = frames
                    .iter()
                    .map(DarkMeasurement::screened_level)
                    .filter(|level| level.is_finite())
                    .collect();
                // Frames that rise past the poor limit are set aside and the
                // median and scatter measured again from the rest, until no
                // more are set aside. When light reached half a set, the
                // first median sits among the lit frames; the brightest are
                // set aside first, and the median falls back to the clean
                // frames.
                loop {
                    let level = median_of(levels.iter().copied());
                    let scatter = seiza_stats::robust_sigma_f64(&levels, level).unwrap_or(0.0);
                    let scale = scatter.max(step);
                    let limit = (screening.level_rise.poor * scale).max(min_rise);
                    let before = levels.len();
                    if before > 2 {
                        levels.retain(|frame| *frame <= level || *frame - level < limit);
                    }
                    if levels.len() == before || levels.len() < 2 {
                        break Self {
                            level,
                            scale,
                            min_rise,
                            pair: false,
                        };
                    }
                }
            }
        };
        (reference.level.is_finite() && reference.scale.is_finite() && reference.scale > 0.0)
            .then_some(reference)
    }

    /// How far `frame`'s level rises above the reference, in units of
    /// [`Self::scale`]. `None` for a rise below [`Self::min_rise`], which is
    /// never flagged.
    pub(crate) fn rise(&self, frame: &DarkMeasurement) -> Option<f64> {
        let rise = frame.screened_level() - self.level;
        (rise >= self.min_rise && rise > 0.0).then(|| rise / self.scale)
    }
}

/// Judge a set of darks that should match: one camera mode, one exposure,
/// one sensor temperature.
///
/// Banding is judged on each frame alone. With three or more frames, each
/// frame's level ([`DarkMeasurement::mean_level`]) is compared with the
/// set's median level, in units of how much the set's levels scatter: a
/// session's levels drift by a few ADU with the sensor's temperature and
/// bias, and the quietest frame is only the far end of that drift. Only a
/// rise is flagged, since light can only add to a dark, and only one of at
/// least [`DarkScreening::min_level_rise`] sample steps. Frames past the
/// poor limit are set aside and the median measured again from the rest, so
/// a set where light reached half the frames, such as darks shot as dawn
/// came, falls back to its clean frames. A set where most frames caught
/// light moves its median with them, so those frames no longer stand out;
/// a host that grades darks against matching darks from other nights
/// catches them there.
///
/// Two frames give no scatter: the higher is compared with the lower, in
/// units of the lower frame's pixel noise.
///
/// With three or more frames, noise and hot pixels are compared with the
/// median of the frames whose level passed, or of the whole set when fewer
/// than half passed, so a few quiet frames do not set the reference for all.
/// Light raises the noise and so the hot pixel threshold; leaving the frames
/// that caught light out keeps them from making the good ones look hot.
/// Returns one verdict per frame, in input order.
pub fn screen_darks(frames: &[DarkMeasurement], screening: &DarkScreening) -> Vec<FrameVerdict> {
    let reference = LevelReference::of(frames, screening);
    let rise = |frame: &DarkMeasurement| reference.and_then(|reference| reference.rise(frame));
    let clean: Vec<&DarkMeasurement> = frames
        .iter()
        .filter(|frame| rise(frame).is_none_or(|rise| rise < screening.level_rise.suspect))
        .collect();
    let peers: Vec<&DarkMeasurement> = if clean.len() * 2 >= frames.len() {
        clean
    } else {
        frames.iter().collect()
    };
    let noise = median_of(peers.iter().map(|frame| f64::from(frame.noise)));
    let hot = median_of(peers.iter().map(|frame| frame.hot_pixels as f64));
    let min_added_noise = screening.min_added_noise * set_step(frames);
    let enough = frames.len() >= MIN_PEERS;
    frames
        .iter()
        .map(|frame| {
            let mut findings = Vec::new();
            if let Some(value) = rise(frame) {
                screening.level_rise.check_above_against(
                    &mut findings,
                    FindingCode::LevelExcess,
                    value,
                    reference.map(|reference| reference.level),
                );
            }
            let frame_noise = f64::from(frame.noise);
            let added_noise = (frame_noise * frame_noise - noise * noise).max(0.0).sqrt();
            if enough && noise > 0.0 && added_noise >= min_added_noise {
                screening.noise.check_above_against(
                    &mut findings,
                    FindingCode::Noise,
                    frame_noise / noise,
                    Some(noise),
                );
            }
            if enough && hot.is_finite() {
                // One hot pixel against none is no evidence; count from one.
                screening.hot_pixels.check_above_against(
                    &mut findings,
                    FindingCode::HotPixels,
                    frame.hot_pixels as f64 / hot.max(1.0),
                    Some(hot),
                );
            }
            check_banding(&mut findings, screening.banding, frame);
            FrameVerdict::from_findings(findings)
        })
        .collect()
}

fn check_banding(findings: &mut Vec<Finding>, limits: Limits, frame: &DarkMeasurement) {
    if frame.noise <= 0.0 {
        return;
    }
    let noise = f64::from(frame.noise);
    limits.check_above(
        findings,
        FindingCode::RowBanding,
        f64::from(frame.row_banding) / noise,
    );
    limits.check_above(
        findings,
        FindingCode::ColumnBanding,
        f64::from(frame.column_banding) / noise,
    );
}

/// Row means, column sums, and hot pixels from one run of rows.
struct Profiles {
    rows: Vec<f64>,
    column_sums: Vec<f64>,
    column_counts: Vec<u32>,
    hot_pixels: u64,
}

impl Profiles {
    fn new(width: usize) -> Self {
        Self {
            rows: Vec::new(),
            column_sums: vec![0.0; width],
            column_counts: vec![0; width],
            hot_pixels: 0,
        }
    }
}

/// The spacing of the sample values between `low` and `high`: the greatest
/// common divisor of their differences. Values outside the range are left
/// out, so a saturated hot pixel written at full scale does not break a
/// 12-bit camera's step of 16. `None` when a value in the range is not a
/// whole number, or when every value in it is the same.
fn sample_step(samples: impl Iterator<Item = f32>, low: f32, high: f32) -> Option<f32> {
    let mut first = None;
    let mut step = 0_u64;
    for value in samples {
        if !(low..=high).contains(&value) {
            continue;
        }
        if value.fract() != 0.0 {
            return None;
        }
        match first {
            None => first = Some(value),
            Some(origin) if step != 1 => {
                step = greatest_common_divisor(step, (value - origin).abs() as u64);
            }
            Some(_) => {}
        }
    }
    (step > 0).then_some(step as f32)
}

fn greatest_common_divisor(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

/// Pixel noise from second differences along each axis, averaged over
/// channels; the quieter axis of each channel is kept. `None` when the frame
/// gives too few differences.
fn pixel_noise(image: LinearImageRef<'_>) -> Option<f32> {
    let (width, height, channels) = (image.width(), image.height(), image.channels());
    let data = image.data();
    let stride = (height - 2).div_ceil(NOISE_ROWS).max(1);
    let rows: Vec<usize> = (1..height - 1).step_by(stride).collect();
    let column_stride = (rows.len() * (width - 2)).div_ceil(NOISE_SAMPLES).max(1);
    let per_channel: Vec<f64> = (0..channels)
        .map(|channel| {
            let (mut horizontal, mut vertical) = rows
                .par_iter()
                .map(|&y| {
                    let mut horizontal = Vec::with_capacity(width / column_stride + 1);
                    let mut vertical = Vec::with_capacity(width / column_stride + 1);
                    for x in (1..width - 1).step_by(column_stride) {
                        let index = (y * width + x) * channels + channel;
                        let value = data[index];
                        let (left, right) = (data[index - channels], data[index + channels]);
                        let (above, below) = (
                            data[index - width * channels],
                            data[index + width * channels],
                        );
                        if [value, left, right].iter().all(|v| v.is_finite()) {
                            horizontal.push(left - 2.0 * value + right);
                        }
                        if [value, above, below].iter().all(|v| v.is_finite()) {
                            vertical.push(above - 2.0 * value + below);
                        }
                    }
                    (horizontal, vertical)
                })
                .reduce(
                    || (Vec::new(), Vec::new()),
                    |mut a, mut b| {
                        a.0.append(&mut b.0);
                        a.1.append(&mut b.1);
                        a
                    },
                );
            match (
                second_difference_noise(&mut horizontal),
                second_difference_noise(&mut vertical),
            ) {
                (Some(h), Some(v)) => Some(h.min(v)),
                _ => None,
            }
        })
        .collect::<Option<_>>()?;
    Some((per_channel.iter().sum::<f64>() / per_channel.len() as f64) as f32)
}

/// The noise second differences imply. The median absolute deviation sets a
/// clipping range that keeps hot pixels and cosmic rays out, but on integer
/// samples it moves in whole steps, an eighth of the noise or more; the root
/// mean square of the differences inside that range moves smoothly.
fn second_difference_noise(differences: &mut [f32]) -> Option<f64> {
    if differences.len() < MIN_NOISE_SAMPLES {
        return None;
    }
    let centre = median_in_place(differences)?;
    let mut deviations: Vec<f32> = differences
        .iter()
        .map(|difference| (difference - centre).abs())
        .collect();
    let spread = f64::from(median_in_place(&mut deviations)?) * NORMAL_MAD_SCALE;
    let limit = if spread > 0.0 {
        DIFFERENCE_CLIP_SIGMA * spread
    } else {
        f64::INFINITY
    };
    let (sum, count) = deviations
        .iter()
        .map(|deviation| f64::from(*deviation))
        .filter(|deviation| *deviation <= limit)
        .fold((0.0, 0_u64), |(sum, count), deviation| {
            (sum + deviation * deviation, count + 1)
        });
    (count > 0).then(|| (sum / count as f64 / SECOND_DIFFERENCE_GAIN_SQUARED).sqrt())
}

/// Robust spread of a profile around its running median.
fn banding(profile: &[f64]) -> f32 {
    let half = TREND_WINDOW / 2;
    let mut window = Vec::with_capacity(TREND_WINDOW);
    let residuals: Vec<f64> = (0..profile.len())
        .filter(|index| profile[*index].is_finite())
        .map(|index| {
            let (start, end) = (
                index.saturating_sub(half),
                (index + half + 1).min(profile.len()),
            );
            window.clear();
            window.extend(
                profile[start..end]
                    .iter()
                    .copied()
                    .filter(|v| v.is_finite()),
            );
            let trend = seiza_stats::median_f64(&window).unwrap_or(profile[index]);
            profile[index] - trend
        })
        .collect();
    if residuals.len() < 3 {
        return 0.0;
    }
    let centre = seiza_stats::median_f64(&residuals).unwrap_or(0.0);
    seiza_stats::robust_sigma_f64(&residuals, centre).unwrap_or(0.0) as f32
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quality::Grade;

    const WIDTH: usize = 300;
    const HEIGHT: usize = 200;

    /// Deterministic standard normal noise.
    fn gaussian(index: usize, seed: u64) -> f32 {
        let mut state = (index as u64)
            .wrapping_mul(0x9E37_79B9_7F4A_7C15)
            .wrapping_add(seed.wrapping_mul(0xD1B5_4A32_D192_ED03));
        let mut uniform = || {
            state ^= state >> 30;
            state = state.wrapping_mul(0xBF58_476D_1CE4_E5B9);
            state ^= state >> 27;
            state = state.wrapping_mul(0x94D0_49BB_1331_11EB);
            state ^= state >> 31;
            ((state >> 11) as f64 + 0.5) / (1_u64 << 53) as f64
        };
        let (a, b) = (uniform(), uniform());
        ((-2.0 * a.ln()).sqrt() * (std::f64::consts::TAU * b).cos()) as f32
    }

    /// A frame at `level` with Gaussian read noise and `hot` hot pixels.
    fn frame(seed: u64, level: f32, noise: f32, hot: usize) -> Vec<f32> {
        let mut data: Vec<f32> = (0..WIDTH * HEIGHT)
            .map(|index| level + noise * gaussian(index, seed))
            .collect();
        let samples = data.len();
        for index in 0..hot {
            data[(index * 7919) % samples] = level + 500.0;
        }
        data
    }

    fn measure(data: &[f32]) -> DarkMeasurement {
        measure_dark(
            LinearImageRef::new(data, WIDTH, HEIGHT, 1).unwrap(),
            &DarkMeasureOptions::default(),
        )
        .unwrap()
    }

    fn codes(verdict: &FrameVerdict) -> Vec<(FindingCode, Grade)> {
        verdict
            .findings
            .iter()
            .map(|finding| (finding.code, finding.grade))
            .collect()
    }

    #[test]
    fn a_clean_bias_reads_its_level_and_noise() {
        let measurement = measure(&frame(1, 500.0, 4.0, 0));
        assert!((measurement.level - 500.0).abs() < 0.2);
        assert!(
            (measurement.noise - 4.0).abs() < 0.2,
            "{}",
            measurement.noise
        );
        assert!((measurement.sigma - 4.0).abs() < 0.2);
        // White noise leaves row means spread by about 4 / sqrt(300).
        assert!(measurement.row_banding < 0.4, "{}", measurement.row_banding);
        assert!(
            measurement.column_banding < 0.5,
            "{}",
            measurement.column_banding
        );
        assert_eq!(measurement.hot_pixels, 0);
    }

    #[test]
    fn bias_banding_and_outliers_are_found() {
        let mut frames: Vec<Vec<f32>> = (0..6).map(|seed| frame(seed, 500.0, 4.0, 0)).collect();
        // Frame 1: rows offset by up to three counts, as interference does.
        for (index, sample) in frames[1].iter_mut().enumerate() {
            *sample += 3.0 * gaussian(index / WIDTH, 99);
        }
        // Frame 2: column stripes.
        for (index, sample) in frames[2].iter_mut().enumerate() {
            *sample += 2.5 * gaussian(index % WIDTH, 98);
        }
        // Frame 3: read at a higher offset. Frame 4: noisier.
        for sample in &mut frames[3] {
            *sample += 20.0;
        }
        frames[4] = frame(40, 500.0, 6.0, 0);
        let measurements: Vec<DarkMeasurement> = frames.iter().map(|data| measure(data)).collect();
        let verdicts = screen_bias(&measurements, &BiasScreening::default());
        assert_eq!(verdicts[0].grade, Grade::Ok, "{:?}", verdicts[0]);
        assert_eq!(verdicts[5].grade, Grade::Ok, "{:?}", verdicts[5]);
        assert_eq!(
            codes(&verdicts[1]),
            vec![(FindingCode::RowBanding, Grade::Poor)]
        );
        assert_eq!(
            codes(&verdicts[2]),
            vec![(FindingCode::ColumnBanding, Grade::Poor)]
        );
        assert_eq!(codes(&verdicts[3]), vec![(FindingCode::Level, Grade::Poor)]);
        assert_eq!(codes(&verdicts[4]), vec![(FindingCode::Noise, Grade::Poor)]);
        // Each records what it was compared with: the set's median level and
        // noise. Banding is judged on the frame alone and records nothing.
        let level = verdicts[3].findings[0].reference.unwrap();
        assert!((level - 500.0).abs() < 0.5, "{level}");
        let noise = verdicts[4].findings[0].reference.unwrap();
        assert!((noise - 4.0).abs() < 0.3, "{noise}");
        assert_eq!(verdicts[1].findings[0].reference, None);
    }

    #[test]
    fn dark_hot_pixels_and_stray_light_stand_out() {
        let mut frames: Vec<Vec<f32>> = (0..5).map(|seed| frame(seed, 600.0, 5.0, 200)).collect();
        frames[1] = frame(11, 600.0, 5.0, 900);
        // Frame 3 caught light: its level rose by two pixel spreads.
        for sample in &mut frames[3] {
            *sample += 10.0;
        }
        let measurements: Vec<DarkMeasurement> = frames.iter().map(|data| measure(data)).collect();
        assert_eq!(measurements[0].hot_pixels, 200);
        let verdicts = screen_darks(&measurements, &DarkScreening::default());
        for index in [0, 2, 4] {
            assert_eq!(verdicts[index].grade, Grade::Ok, "{:?}", verdicts[index]);
        }
        assert_eq!(
            codes(&verdicts[1]),
            vec![(FindingCode::HotPixels, Grade::Poor)]
        );
        assert_eq!(
            codes(&verdicts[3]),
            vec![(FindingCode::LevelExcess, Grade::Poor)]
        );
    }

    #[test]
    fn light_in_a_few_frames_does_not_make_the_good_ones_look_hot() {
        // Warm pixels at three heights above the level. Light raises a
        // frame's noise and with it the hot pixel threshold, so the frames
        // that caught light count fewer of them.
        let warm = |data: &mut [f32], level: f32| {
            for (index, height) in [(0, 60.0), (1, 150.0), (2, 500.0)] {
                let count = if index == 2 { 20 } else { 100 };
                for k in 0..count {
                    let at = ((index * 100 + k) * 7919 + 13) % data.len();
                    data[at] = level + height;
                }
            }
        };
        let settings = [
            (600.0, 5.0),
            (600.0, 5.0),
            (600.0, 5.0),
            (610.0, 8.0),
            (650.0, 20.0),
        ];
        let frames: Vec<Vec<f32>> = settings
            .iter()
            .enumerate()
            .map(|(seed, &(level, noise))| {
                let mut data = frame(seed as u64 + 1, level, noise, 0);
                warm(data.as_mut_slice(), level);
                data
            })
            .collect();
        let measurements: Vec<DarkMeasurement> = frames.iter().map(|data| measure(data)).collect();
        assert_eq!(measurements[0].hot_pixels, 220);
        assert!(measurements[4].hot_pixels < 100);
        let verdicts = screen_darks(&measurements, &DarkScreening::default());
        for verdict in &verdicts[..3] {
            assert_eq!(verdict.grade, Grade::Ok, "{verdict:?}");
        }
        for verdict in &verdicts[3..] {
            assert_eq!(verdict.grade, Grade::Poor, "{verdict:?}");
            assert!(codes(verdict).contains(&(FindingCode::LevelExcess, Grade::Poor)));
            assert!(codes(verdict).contains(&(FindingCode::Noise, Grade::Poor)));
            // The level is measured from the set's median, and the noise
            // against the frames without stray light.
            let reference = |code| {
                verdict
                    .findings
                    .iter()
                    .find(|finding| finding.code == code)
                    .and_then(|finding| finding.reference)
                    .unwrap()
            };
            assert!((reference(FindingCode::LevelExcess) - 600.0).abs() < 0.2);
            let clean_noise = median_of(measurements[..3].iter().map(|m| f64::from(m.noise)));
            assert_eq!(reference(FindingCode::Noise), clean_noise);
        }
    }

    /// A frame of whole-number samples `step` apart, as a camera writes them.
    fn camera_frame(seed: u64, level: f32, noise: f32, step: f32) -> Vec<f32> {
        frame(seed, level, noise, 0)
            .into_iter()
            .map(|value| (value / step).round() * step)
            .collect()
    }

    #[test]
    fn a_drifting_set_of_quiet_darks_is_clean() {
        // Twenty 300 s darks from a 16-bit camera: the level drifts by ten
        // ADU through the session, dark current differs a little from frame
        // to frame, and the noise rises with the level from 3.9 to 6 ADU.
        // None caught light. The highest frames once read as stray light
        // against the quietest one, and as noisy against the few quiet
        // frames that passed.
        let noises = [
            3.9, 4.2, 4.5, 4.8, 5.0, 5.2, 5.3, 5.4, 5.45, 5.5, 5.5, 5.55, 5.6, 5.65, 5.7, 5.75,
            5.8, 5.85, 5.9, 6.0,
        ];
        let measurements: Vec<DarkMeasurement> = noises
            .iter()
            .enumerate()
            .map(|(index, &noise)| {
                let drift = 155.0 + 9.5 * index as f32 / 19.0;
                let dark_current = 0.3 * (index as f32 * 1.7).sin();
                let mut data = camera_frame(100 + index as u64, drift + dark_current, noise, 1.0);
                // Hot pixels, a few more in some frames than in others.
                let samples = data.len();
                for hot in 0..200 + (index * 7) % 30 {
                    data[(hot * 7919 + 31) % samples] = 4000.0;
                }
                measure(&data)
            })
            .collect();
        for measurement in &measurements {
            assert_eq!(measurement.sample_step, Some(1.0));
            assert_eq!(measurement.level.fract(), 0.0);
        }
        // The mean level follows the drift between whole steps.
        let mean = |index: usize| measurements[index].mean_level.unwrap();
        assert!((mean(1) - mean(0) - 0.5 - 0.3 * (1.7_f32.sin())).abs() < 0.1);
        let verdicts = screen_darks(&measurements, &DarkScreening::default());
        for (index, verdict) in verdicts.iter().enumerate() {
            assert_eq!(verdict.grade, Grade::Ok, "{index}: {verdict:?}");
        }
        // Light that lifts one frame by 25 ADU still stands out.
        let mut lit = camera_frame(140, 185.0, 5.4, 1.0);
        let samples = lit.len();
        for hot in 0..210 {
            lit[(hot * 7919 + 31) % samples] = 4000.0;
        }
        let mut with_light = measurements.clone();
        with_light[7] = measure(&lit);
        let verdicts = screen_darks(&with_light, &DarkScreening::default());
        assert_eq!(
            codes(&verdicts[7]),
            vec![(FindingCode::LevelExcess, Grade::Poor)]
        );
        for (index, verdict) in verdicts.iter().enumerate().filter(|(i, _)| *i != 7) {
            assert_eq!(verdict.grade, Grade::Ok, "{index}: {verdict:?}");
        }
    }

    #[test]
    fn darks_that_brighten_with_dawn_are_caught_without_other_nights() {
        // A 300 s set where the roof opened at dawn: three clean frames,
        // then frames lifted by 85, 271 and 669 ADU, each noisier than the
        // last from the light's own shot noise. Half the set caught light,
        // so the set's median sits among the lit frames.
        let settings = [
            (504.0, 5.0),
            (504.0, 5.0),
            (505.0, 5.0),
            (588.0, 7.0),
            (774.0, 12.0),
            (1172.0, 20.0),
        ];
        let measurements: Vec<DarkMeasurement> = settings
            .iter()
            .enumerate()
            .map(|(seed, &(level, noise))| {
                measure(&camera_frame(seed as u64 + 300, level, noise, 1.0))
            })
            .collect();
        let verdicts = screen_darks(&measurements, &DarkScreening::default());
        for verdict in &verdicts[..3] {
            assert_eq!(verdict.grade, Grade::Ok, "{verdict:?}");
        }
        for verdict in &verdicts[3..] {
            assert!(
                codes(verdict).contains(&(FindingCode::LevelExcess, Grade::Poor)),
                "{verdict:?}"
            );
        }
    }

    #[test]
    fn a_twelve_bit_camera_counts_its_own_steps() {
        // A 12-bit camera writes 16-bit files in steps of 16, so its whole
        // ADU are 16 apart. A saturated hot pixel written at full scale does
        // not hide the step.
        let measure_at = |seed: u64, level: f32| {
            let mut data = camera_frame(seed, level, 40.0, 16.0);
            data[17] = 65535.0;
            measure(&data)
        };
        let mut measurements: Vec<DarkMeasurement> =
            (0..8).map(|seed| measure_at(seed, 1600.0)).collect();
        assert_eq!(measurements[0].sample_step, Some(16.0));
        // Three camera ADU above an otherwise steady set: under the minimum
        // rise of five steps, so not flagged.
        measurements.push(measure_at(20, 1648.0));
        // Seven camera ADU above it: flagged.
        measurements.push(measure_at(21, 1712.0));
        let verdicts = screen_darks(&measurements, &DarkScreening::default());
        for verdict in &verdicts[..9] {
            assert_eq!(verdict.grade, Grade::Ok, "{verdict:?}");
        }
        assert_eq!(
            codes(&verdicts[9]),
            vec![(FindingCode::LevelExcess, Grade::Poor)]
        );
        // The same rises in 16-bit data are three and seven steps of 16: as
        // many steps, as the same camera ADU would be.
        let value = verdicts[9].findings[0].value;
        assert!((value - 7.0).abs() < 0.5, "{value}");
    }

    #[test]
    fn noise_below_one_step_is_not_flagged() {
        // A camera with one ADU of read noise. A frame at 1.3 times the
        // noise adds less than one ADU to it; a frame at 1.7 times adds more.
        let mut measurements: Vec<DarkMeasurement> = (0..5)
            .map(|seed| measure(&camera_frame(seed, 300.0, 1.0, 1.0)))
            .collect();
        measurements.push(measure(&camera_frame(10, 300.0, 1.3, 1.0)));
        measurements.push(measure(&camera_frame(11, 300.0, 1.7, 1.0)));
        let reference = median_of(measurements.iter().map(|m| f64::from(m.noise)));
        let ratio = |index: usize| f64::from(measurements[index].noise) / reference;
        assert!(ratio(5) > 1.2, "{}", ratio(5));
        let verdicts = screen_darks(&measurements, &DarkScreening::default());
        for verdict in &verdicts[..6] {
            assert_eq!(verdict.grade, Grade::Ok, "{verdict:?}");
        }
        assert_eq!(codes(&verdicts[6]), vec![(FindingCode::Noise, Grade::Poor)]);
    }

    #[test]
    fn a_scaled_frame_has_no_step_and_old_measurements_still_screen() {
        let measurement = measure(&frame(1, 500.0, 4.0, 0));
        assert_eq!(measurement.sample_step, None);
        assert!((measurement.mean_level.unwrap() - 500.0).abs() < 0.1);
        // A measurement stored before version 2 has neither new field, and
        // reads as version 1; screening compares its median level.
        let stored = r#"{"width":300,"height":200,"level":500.0,"sigma":4.0,"noise":4.0,
            "row_banding":0.2,"column_banding":0.2,"hot_pixels":0,"hot_threshold":540.0}"#;
        let old: DarkMeasurement = serde_json::from_str(stored).unwrap();
        assert_eq!(old.algorithm_version, 1);
        assert_eq!((old.mean_level, old.sample_step), (None, None));
        assert!(!serde_json::to_string(&old).unwrap().contains("mean_level"));
        let mut lifted = old.clone();
        lifted.level = 540.0;
        let verdicts = screen_darks(
            &[old.clone(), old.clone(), old, lifted],
            &DarkScreening::default(),
        );
        assert_eq!(
            codes(&verdicts[3]),
            vec![(FindingCode::LevelExcess, Grade::Poor)]
        );
    }

    #[test]
    fn noise_moves_smoothly_on_integer_samples() {
        // Rounded samples quantize a median absolute deviation into whole
        // steps; the clipped root mean square follows the true noise.
        for (seed, sigma) in [(1, 3.6_f32), (2, 3.9), (3, 4.2)] {
            let data: Vec<f32> = frame(seed, 500.0, sigma, 0)
                .into_iter()
                .map(f32::round)
                .collect();
            let noise = measure(&data).noise;
            assert!((noise - sigma).abs() < 0.1, "{sigma}: {noise}");
        }
    }

    #[test]
    fn small_sets_skip_peer_checks() {
        let measurements = [
            measure(&frame(1, 500.0, 4.0, 0)),
            measure(&frame(2, 530.0, 9.0, 0)),
        ];
        assert!(
            screen_bias(&measurements, &BiasScreening::default())
                .iter()
                .all(|verdict| verdict.grade == Grade::Ok)
        );
        // Two darks still show which caught light.
        let verdicts = screen_darks(&measurements, &DarkScreening::default());
        assert_eq!(verdicts[0].grade, Grade::Ok);
        assert_eq!(
            codes(&verdicts[1]),
            vec![(FindingCode::LevelExcess, Grade::Poor)]
        );
    }

    #[test]
    fn rgb_frames_and_bad_options() {
        let data: Vec<f32> = (0..WIDTH * HEIGHT * 3)
            .map(|index| 100.0 + 2.0 * gaussian(index, 7))
            .collect();
        let measurement = measure_dark(
            LinearImageRef::new(&data, WIDTH, HEIGHT, 3).unwrap(),
            &DarkMeasureOptions::default(),
        )
        .unwrap();
        assert!(
            (measurement.noise - 2.0).abs() < 0.1,
            "{}",
            measurement.noise
        );
        let image = LinearImageRef::new(&data, WIDTH, HEIGHT, 3).unwrap();
        assert!(measure_dark(image, &DarkMeasureOptions { hot_sigma: 0.0 }).is_err());
        let json = serde_json::to_string(&measurement).unwrap();
        assert_eq!(
            serde_json::from_str::<DarkMeasurement>(&json).unwrap(),
            measurement
        );
    }
}
