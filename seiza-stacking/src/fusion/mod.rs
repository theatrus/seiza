//! Fusing masters of one target taken with different telescopes and
//! cameras: one image as sharp as the sharpest of them and as deep as all
//! of them together.
//!
//! Masters from different instruments differ in resolution, depth and
//! field. Feathering, the usual way to combine them, takes large scales
//! from the wide image and fine detail from the sharp one, which wastes the
//! sharp images' depth at large scales and the wide image's at small ones,
//! and rings where a wide image is shallow. [`fuse`] weighs every input at
//! every spatial frequency by the information it holds there: its signal,
//! from its PSF, over its noise, from its measured noise spectrum. Two
//! methods ([`FusionMethod`]):
//!
//! - [`FusionMethod::TargetPsf`] (the default) is the least-squares estimate
//!   of the sky as seen through a target PSF: the sharpest input's own,
//!   widened to 1.25 times its width. It keeps the sharpest input's fine detail and,
//!   at large scales, is as deep as all inputs together. Around the
//!   brightest stars, where a stacked-star PSF is least true and dividing by
//!   it rings, it falls back to the weighted mean ([`FusionOptions::guard`]).
//! - [`FusionMethod::Weighted`] is a mean weighted by each input's
//!   point-source signal to noise, `1 / (σ² FWHM²)`. It never rings and
//!   needs only each PSF's width, but is softer than the sharpest input.
//!
//! Both were chosen in a comparison of fusion methods on narrowband masters
//! of one field, from 0.78 to 3.1 arcseconds per pixel: target-PSF fusion
//! kept the sharpest master's fine detail and was as deep at large scales
//! as all of them together; the weighted mean was nearly as deep but kept
//! about half of that detail. One field: undersampled inputs, PSFs that
//! vary across the field and colour masters are untested.
//!
//! The inputs must be on one grid, as [`reproject`](crate::reproject) puts
//! them, registered to a small fraction of a pixel: a shift of half a pixel
//! costs several times the noise. [`fuse`] measures what shift remains on
//! the stars the inputs share and takes it out. [`FusionInput::prepare`]
//! puts a master on the grid with the noise spectrum and clipped cores
//! fusion needs.

mod coverage;
mod engine;
mod fft;
mod fill;
mod guard;
mod psf;
mod spectrum;
mod support;

pub use psf::FusionPsf;
pub use spectrum::NoiseSpectrum;
use std::borrow::Borrow;

use crate::LinearImage;
use crate::linear_match::{LinearMatchError, LinearMatchOptions, match_linear};
use crate::registration::Interpolation;
use crate::reproject::{ReprojectOptions, reproject};
use engine::{Model, padding};
use rayon::prelude::*;
use seiza::Wcs;
use support::{channel_plane, dilate, gaussian_blur};
use thiserror::Error;

/// How [`fuse`] combines its inputs.
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize,
)]
#[serde(rename_all = "snake_case")]
pub enum FusionMethod {
    /// A mean weighted by each input's point-source signal to noise,
    /// `1 / (σ² FWHM²)`: no gain at any frequency, so no rings, but softer
    /// than the sharpest input.
    Weighted,
    /// The least-squares estimate of the sky through a target PSF: as sharp
    /// as the sharpest input and as deep as all of them.
    #[default]
    TargetPsf,
}

impl std::fmt::Display for FusionMethod {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Weighted => "weighted",
            Self::TargetPsf => "target_psf",
        })
    }
}

impl std::str::FromStr for FusionMethod {
    type Err = FusionError;

    fn from_str(text: &str) -> Result<Self, FusionError> {
        match text {
            "weighted" => Ok(Self::Weighted),
            "target_psf" => Ok(Self::TargetPsf),
            _ => Err(FusionError::Option(
                "a fusion method is \"weighted\" or \"target_psf\"",
            )),
        }
    }
}

/// How [`fuse`] works.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FusionOptions {
    /// How the inputs are combined.
    pub method: FusionMethod,
    /// The target PSF's width, as a multiple of the sharpest input's
    /// (default 1.25). At 1 the output is as sharp as that input but rings
    /// faintly around stars where the inputs' PSFs are not quite true; above
    /// 1.5 it gives away detail for little more depth.
    /// [`FusionMethod::TargetPsf`] only.
    pub target_fwhm_factor: f64,
    /// Regularisation of frequencies the inputs barely constrain, as a share
    /// of the information at zero frequency (default 0.001). Larger trades
    /// resolution for noise. [`FusionMethod::TargetPsf`] only.
    pub regularization: f64,
    /// The share of the stars found in the output, brightest first, around
    /// which target-PSF fusion falls back to the weighted mean (default
    /// 0.02, at least ten stars); 0 turns the guard off.
    /// [`FusionMethod::TargetPsf`] only.
    pub guard: f64,
    /// Measure the shift that remains between the inputs on the stars they
    /// share and take it out (default true).
    pub align: bool,
    /// Put every input on the reference input's levels first, with a gain
    /// and an offset per channel from [`match_linear`](crate::match_linear)
    /// (default true). Without it, the inputs must already be on one scale.
    pub match_levels: bool,
    /// The input whose levels the output takes (default 0).
    pub reference: usize,
    /// The taper, in multiples of the broadest input's FWHM, over which an
    /// input gives way to the others inside the edge of its footprint
    /// (default 32). A narrow taper shows the narrow inputs' edges as steps
    /// in noise and sharpness.
    pub edge_taper: f64,
}

impl Default for FusionOptions {
    fn default() -> Self {
        Self {
            method: FusionMethod::TargetPsf,
            target_fwhm_factor: 1.25,
            regularization: 1e-3,
            guard: 0.02,
            align: true,
            match_levels: true,
            reference: 0,
            edge_taper: 32.0,
        }
    }
}

/// One master on the common grid, with what fusion needs to know of it.
#[derive(Clone, Debug, PartialEq)]
pub struct FusionInput {
    /// The master on the common grid, non-finite where it has no data.
    pub image: LinearImage,
    /// Its noise spectrum on the common grid; see [`NoiseSpectrum`].
    pub noise: NoiseSpectrum,
    /// Per pixel, row by row, `true` where the master clipped: a saturated
    /// star core. Fusion grows each by the PSF's reach and takes the image
    /// there from the other inputs. Empty when none clipped.
    pub clipped: Vec<bool>,
    /// The master's own pixel size in grid pixels (its scale over the
    /// grid's, 1 when it was not resampled). Above 1 its weight falls to
    /// zero at its own Nyquist frequency.
    pub native_scale: f64,
    /// Its PSF on the common grid, or `None` to measure it from the stars
    /// all inputs share.
    pub psf: Option<FusionPsf>,
}

impl FusionInput {
    /// An input already on the common grid, with no clipped samples, at the
    /// grid's own scale, its PSF to be measured.
    pub fn new(image: LinearImage, noise: NoiseSpectrum) -> Self {
        Self {
            image,
            noise,
            clipped: Vec::new(),
            native_scale: 1.0,
            psf: None,
        }
    }

    /// Put `native`, a master solved by `from`, on a `width × height` grid
    /// solved by `to`, with the noise spectrum and clipped cores fusion
    /// needs.
    ///
    /// Its noise spectrum is measured on the master in its own pixels
    /// ([`NoiseSpectrum::measure`]), a noise image of that spectrum is made
    /// there and resampled as the master is, and the spectrum is measured
    /// again on the grid, so it carries the resampling's correlations and
    /// cut-off. Clipped samples are those at or above 98% of the saturation
    /// level, grown by three native pixels and resampled.
    ///
    /// Refuses what [`reproject`](crate::reproject) refuses, and a master
    /// whose noise cannot be measured.
    pub fn prepare(
        native: &LinearImage,
        from: &Wcs,
        to: &Wcs,
        width: usize,
        height: usize,
        options: &FusionPrepareOptions,
    ) -> Result<Self, FusionError> {
        let reproject_options = ReprojectOptions {
            interpolation: options.interpolation,
            antialias: true,
        };
        let image_error = |error: crate::Error| FusionError::Image(error.to_string());
        let resampled =
            reproject(native, from, to, width, height, &reproject_options).map_err(image_error)?;
        let native_noise = NoiseSpectrum::measure(native)?;
        let mut twin = native_noise.realize(native.width, native.height, options.seed)?;
        for (noise, &sample) in twin.data.iter_mut().zip(&native.data) {
            if !sample.is_finite() {
                *noise = f32::NAN;
            }
        }
        let twin =
            reproject(&twin, from, to, width, height, &reproject_options).map_err(image_error)?;
        let noise = NoiseSpectrum::measure_noise(&twin.image)?;
        let clipped = match options.saturation.or_else(|| clipping_plateau(native)) {
            None => Vec::new(),
            Some(level) => {
                let channels = native.channels;
                let clipped: Vec<bool> = native
                    .data
                    .chunks(channels)
                    .map(|pixel| pixel.iter().any(|&v| v.is_finite() && v >= 0.98 * level))
                    .collect();
                let grown = dilate(&clipped, native.width, native.height, 3.0);
                let mask = LinearImage::new(
                    native.width,
                    native.height,
                    1,
                    grown.iter().map(|&g| f32::from(u8::from(g))).collect(),
                )
                .map_err(image_error)?;
                let bilinear = ReprojectOptions {
                    interpolation: Interpolation::Bilinear,
                    antialias: true,
                };
                let on_grid =
                    reproject(&mask, from, to, width, height, &bilinear).map_err(image_error)?;
                let clipped: Vec<bool> = on_grid
                    .image
                    .data
                    .iter()
                    .map(|&v| v.is_finite() && v > 0.01)
                    .collect();
                if clipped.iter().any(|&c| c) {
                    clipped
                } else {
                    Vec::new()
                }
            }
        };
        let native_scale = from.scale_arcsec_per_px() / to.scale_arcsec_per_px();
        Ok(Self {
            image: resampled.image,
            noise,
            clipped,
            native_scale,
            psf: None,
        })
    }
}

/// How [`FusionInput::prepare`] puts a master on the grid.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FusionPrepareOptions {
    /// The resampling kernel (default Lanczos-3, which keeps more of a
    /// master's detail than bilinear).
    pub interpolation: Interpolation,
    /// The master's saturation level in its own units, or `None` to find
    /// it: the largest sample, when at least nine samples lie within 2% of
    /// it, as a clipped star's flat top does; else nothing clipped.
    pub saturation: Option<f32>,
    /// Seed of the noise image the spectrum is carried to the grid with.
    pub seed: u64,
}

impl Default for FusionPrepareOptions {
    fn default() -> Self {
        Self {
            interpolation: Interpolation::Lanczos3,
            saturation: None,
            seed: 0,
        }
    }
}

/// The largest sample of `image`, when at least nine samples lie within 2%
/// of it.
fn clipping_plateau(image: &LinearImage) -> Option<f32> {
    let top = image
        .data
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .fold(f32::NEG_INFINITY, f32::max);
    if !(top.is_finite() && top > 0.0) {
        return None;
    }
    let near = image
        .data
        .iter()
        .filter(|&&v| v.is_finite() && v >= 0.98 * top)
        .count();
    (near >= 9).then_some(top)
}

/// A fused image and how it was made.
#[derive(Clone, Debug, PartialEq)]
pub struct Fusion {
    /// The fused image, on the inputs' grid and the reference input's
    /// levels; NaN where no input has data.
    pub image: LinearImage,
    /// How it was made.
    pub report: FusionReport,
}

/// How [`fuse`] made its image.
#[derive(Clone, Debug, PartialEq)]
pub struct FusionReport {
    /// The method used.
    pub method: FusionMethod,
    /// The target PSF's FWHM per channel where every input has data,
    /// pixels; empty for [`FusionMethod::Weighted`]. Where the sharpest
    /// input has none, the target is wider.
    pub target_fwhm: Vec<f64>,
    /// Stars the PSFs and shifts were measured from; 0 when neither was
    /// measured.
    pub stars: usize,
    /// Stars the bright-star guard surrounded; 0 without the guard.
    pub guarded_stars: usize,
    /// The share of the image's data pixels the guard gave, wholly or in
    /// part, to the weighted mean.
    pub guarded_area: f64,
    /// Per input, in the order given.
    pub inputs: Vec<FusionInputReport>,
    /// What the caller should know about the result.
    pub warnings: Vec<FusionWarning>,
}

/// What [`fuse`] made of one input.
#[derive(Clone, Debug, PartialEq)]
pub struct FusionInputReport {
    /// Per channel, the gain that put it on the reference's levels.
    pub gain: Vec<f64>,
    /// Per channel, the offset added after the gain.
    pub offset: Vec<f64>,
    /// Per channel, its PSF's FWHM on the grid, pixels.
    pub fwhm: Vec<f64>,
    /// The shift that registered it to the sharpest input, pixels.
    pub shift_x: f64,
    /// The shift along y.
    pub shift_y: f64,
    /// The robust scatter, per axis, of its stars' offsets about that
    /// shift, pixels: centroiding noise and any misregistration a shift
    /// cannot take out. `None` when not measured.
    pub alignment_scatter: Option<f64>,
    /// Per channel, its weight in the weighted mean.
    pub weight: Vec<f64>,
    /// The share of the image's data pixels where it clipped.
    pub clipped: f64,
    /// The share of the image's data pixels where it counts less than
    /// fully, or not at all: outside its footprint and inside the taper at
    /// its edge, and in its clipped cores. There the image comes from the
    /// other inputs.
    pub filled: f64,
}

/// Something the caller should know about a fusion.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FusionWarning {
    pub kind: FusionWarningKind,
    /// The input it concerns, if one.
    pub input: Option<usize>,
    /// The measurement behind it, in the units its kind gives.
    pub value: f64,
}

/// What a [`FusionWarning`] says.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FusionWarningKind {
    /// The input's PSF is under two of its own pixels wide (`value`, in its
    /// own pixels): it is undersampled, and its finest detail is aliased.
    /// Its weight is cut at its own Nyquist frequency, but drizzling it, or
    /// leaving it out, may serve better.
    Undersampled,
    /// The input's stars scatter about its shift by `value` pixels: a
    /// misregistration that varies across the field, which one shift cannot
    /// take out, such as a distortion one plate solution missed.
    Misregistered,
    /// Its PSF and shift rest on only `value` stars.
    FewStars,
    /// The bright-star guard found no stars.
    NoGuardStars,
}

impl std::fmt::Display for FusionWarningKind {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Undersampled => "undersampled",
            Self::Misregistered => "misregistered",
            Self::FewStars => "few_stars",
            Self::NoGuardStars => "no_guard_stars",
        })
    }
}

impl std::str::FromStr for FusionWarningKind {
    type Err = FusionError;

    fn from_str(text: &str) -> Result<Self, FusionError> {
        match text {
            "undersampled" => Ok(Self::Undersampled),
            "misregistered" => Ok(Self::Misregistered),
            "few_stars" => Ok(Self::FewStars),
            "no_guard_stars" => Ok(Self::NoGuardStars),
            _ => Err(FusionError::Option("not a fusion warning kind")),
        }
    }
}

impl std::fmt::Display for FusionWarning {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let input = self.input.map_or(String::new(), |i| format!("input {i}: "));
        match self.kind {
            FusionWarningKind::Undersampled => write!(
                f,
                "{input}its PSF is {:.2} of its own pixels wide, under 2: its finest detail is aliased",
                self.value
            ),
            FusionWarningKind::Misregistered => write!(
                f,
                "{input}its stars scatter by {:.2} px about its shift: a misregistration one shift cannot take out",
                self.value
            ),
            FusionWarningKind::FewStars => write!(
                f,
                "{input}its PSF and shift rest on only {} stars",
                self.value
            ),
            FusionWarningKind::NoGuardStars => write!(f, "the bright-star guard found no stars"),
        }
    }
}

/// Why [`fuse`] or [`FusionInput::prepare`] gave no result.
#[derive(Debug, Error, PartialEq)]
pub enum FusionError {
    #[error("fusion needs at least one input")]
    NoInputs,
    #[error(
        "input {input} differs from the first in size or channels, or a buffer does not match its size"
    )]
    Shape { input: usize },
    #[error(
        "input {input}'s noise spectrum or PSF describes {found} channels, not its image's {expected}"
    )]
    Channels {
        input: usize,
        expected: usize,
        found: usize,
    },
    #[error("input {input}'s native scale must be finite and positive")]
    NativeScale { input: usize },
    #[error(
        "input {input} has {stars} isolated, unclipped stars in common with the others: too few to measure its PSF"
    )]
    PsfStars { input: usize, stars: usize },
    #[error("input {input} could not be put on the reference input's levels: {source}")]
    LevelMatch {
        input: usize,
        #[source]
        source: LinearMatchError,
    },
    #[error(
        "input {input}'s channel {channel} could not be put on the reference input's levels: \
         its gain came out {gain:.4} ± {gain_error:.4}; fuse with match_levels off if its levels already agree"
    )]
    UncertainLevels {
        input: usize,
        channel: usize,
        gain: f64,
        gain_error: f64,
    },
    #[error("invalid fusion option: {0}")]
    Option(&'static str),
    #[error("noise spectrum: {0}")]
    Noise(&'static str),
    #[error("{0}")]
    Image(String),
}

/// A gain whose standard error is above this share of it is refused.
const MAXIMUM_GAIN_ERROR: f64 = 0.05;

/// A Gaussian's FWHM over its sigma.
const FWHM_PER_SIGMA: f64 = 2.354_820_045_030_949;

/// A one-channel image of a plane, for [`match_linear`].
fn single_channel(data: Vec<f32>, width: usize, height: usize) -> LinearImage {
    LinearImage {
        width,
        height,
        channels: 1,
        data,
    }
}

/// Alignment scatter, per axis in pixels, above which an input is reported
/// as misregistered.
const MISREGISTERED: f64 = 0.35;

/// Fuse `inputs`, masters of one target on one grid, into one image, by
/// one of the methods [`FusionMethod`] describes.
///
/// Each input is put on the reference input's levels
/// ([`FusionOptions::match_levels`]), its PSF is measured where not given
/// from isolated, unclipped stars all inputs share, and the shift that
/// remains between it and the sharpest input is measured on those stars and
/// taken out ([`FusionOptions::align`]). Where an input has no data, outside
/// its footprint or in a clipped core, the image comes from the inputs that
/// do, alone: each set of inputs that has data somewhere is fused on its
/// own, towards a target its sharpest input can reach, so no input is
/// sharpened past what it holds, and the sets are blended over a taper at
/// each edge, so the output's resolution and noise change smoothly across
/// the edges of the narrow inputs. Where no input has data the output is
/// NaN.
///
/// Every input is transformed whole, so the result does not depend on how
/// a caller might tile it, and the frame must fit in memory several times
/// over: about 16 bytes per pixel per input and channel, plus 40 per pixel.
///
/// Refuses no inputs, inputs of different sizes or channels, a noise
/// spectrum or PSF for another number of channels, an option out of range,
/// and an input whose PSF it must measure but which shares too few stars
/// with the others.
///
/// Takes the inputs or references to them (`&[FusionInput]` or
/// `&[&FusionInput]`), so a caller holding them apart need not copy them.
pub fn fuse<I: Borrow<FusionInput>>(
    inputs: &[I],
    options: &FusionOptions,
) -> Result<Fusion, FusionError> {
    let inputs: Vec<&FusionInput> = inputs.iter().map(Borrow::borrow).collect();
    let inputs = inputs.as_slice();
    let first = inputs.first().ok_or(FusionError::NoInputs)?;
    let (width, height, channels) = (first.image.width, first.image.height, first.image.channels);
    validate(inputs, options, width, height, channels)?;
    let n = inputs.len();
    let pixels = width * height;

    // Per input, per channel, planes as given.
    let mut planes: Vec<Vec<Vec<f32>>> = inputs
        .iter()
        .map(|input| {
            (0..channels)
                .map(|channel| channel_plane(&input.image.data, channels, channel))
                .collect()
        })
        .collect();
    let any_data: Vec<bool> = (0..pixels)
        .into_par_iter()
        .map(|p| planes.iter().any(|input| input[0][p].is_finite()))
        .collect();
    let data_pixels = any_data.iter().filter(|&&d| d).count().max(1);

    // PSFs and shifts, from the stars the inputs share. A star's shape
    // and position do not depend on the input's levels, so they are
    // measured first, and the levels are matched with their help.
    let raw_missing: Vec<Vec<bool>> = inputs
        .iter()
        .enumerate()
        .map(|(i, input)| {
            (0..pixels)
                .into_par_iter()
                .map(|p| !planes[i][0][p].is_finite() || clipped_at(input, p))
                .collect()
        })
        .collect();
    let star_inputs: Vec<psf::StarInput<'_>> = inputs
        .iter()
        .enumerate()
        .map(|(i, input)| psf::StarInput {
            planes: &planes[i],
            missing: &raw_missing[i],
            psf: input.psf.as_ref(),
            native_scale: input.native_scale,
        })
        .collect();
    let measured = psf::measure(&star_inputs, width, height, options.align && n > 1)?;
    drop(star_inputs);

    // Levels: each input against the reference, both blurred to the
    // broader of their two PSFs, so that stars and nebulae agree between
    // them and the fit reads the gain from all of the signal, not from the
    // sky's noise alone.
    let mut gains = vec![vec![1.0; channels]; n];
    let mut offsets = vec![vec![0.0; channels]; n];
    if options.match_levels {
        let r = options.reference;
        for i in (0..n).filter(|&i| i != r) {
            for channel in 0..channels {
                let (own, theirs) = (
                    measured.psfs[i].fwhm(channel),
                    measured.psfs[r].fwhm(channel),
                );
                let broader = own.max(theirs);
                let blur = |plane: &[f32], fwhm: f64| {
                    let sigma = (broader * broader - fwhm * fwhm).max(0.0).sqrt() / FWHM_PER_SIGMA;
                    gaussian_blur(plane, width, height, sigma)
                };
                let reach = (3.0 * broader / FWHM_PER_SIGMA) as f32 + 1.0;
                let excluded: Vec<bool> = raw_missing[i]
                    .iter()
                    .zip(&raw_missing[r])
                    .map(|(a, b)| *a || *b)
                    .collect();
                let excluded = dilate(&excluded, width, height, reach);
                let image = single_channel(blur(&planes[i][channel], own), width, height);
                let reference = single_channel(blur(&planes[r][channel], theirs), width, height);
                // The blur already averages over the PSF, so the default
                // small blocks serve, and leave enough of them in a small
                // field.
                let fit = match_linear(
                    &image,
                    &reference,
                    Some(&excluded),
                    &LinearMatchOptions::default(),
                )
                .map_err(|source| FusionError::LevelMatch { input: i, source })?[0];
                let certain = fit.gain > 0.0 && fit.gain_error < MAXIMUM_GAIN_ERROR * fit.gain;
                if !certain {
                    return Err(FusionError::UncertainLevels {
                        input: i,
                        channel,
                        gain: fit.gain,
                        gain_error: fit.gain_error,
                    });
                }
                gains[i][channel] = fit.gain;
                offsets[i][channel] = fit.offset;
            }
        }
        for (i, input_planes) in planes.iter_mut().enumerate() {
            for (channel, plane) in input_planes.iter_mut().enumerate() {
                let (gain, offset) = (gains[i][channel] as f32, offsets[i][channel] as f32);
                plane.par_iter_mut().for_each(|v| *v = gain * *v + offset);
            }
        }
    }
    drop(raw_missing);
    let mut warnings = Vec::new();
    let measured_psf = inputs.iter().any(|input| input.psf.is_none());
    if (measured_psf || (options.align && n > 1)) && measured.stars < psf::FEW_STARS {
        warnings.push(FusionWarning {
            kind: FusionWarningKind::FewStars,
            input: None,
            value: measured.stars as f64,
        });
    }
    for (i, input) in inputs.iter().enumerate() {
        let fwhm = (0..channels).map(|c| measured.psfs[i].fwhm(c)).sum::<f64>() / channels as f64;
        let native_fwhm = fwhm / input.native_scale;
        if native_fwhm < 2.0 {
            warnings.push(FusionWarning {
                kind: FusionWarningKind::Undersampled,
                input: Some(i),
                value: native_fwhm,
            });
        }
        if measured.scatter[i].is_finite() && measured.scatter[i] > MISREGISTERED {
            warnings.push(FusionWarning {
                kind: FusionWarningKind::Misregistered,
                input: Some(i),
                value: measured.scatter[i],
            });
        }
    }

    // Clipped cores, grown by twice the PSF's width and two pixels.
    let clipped: Vec<Vec<bool>> = inputs
        .iter()
        .enumerate()
        .map(|(i, input)| {
            if input.clipped.is_empty() {
                return vec![false; pixels];
            }
            let fwhm = (0..channels)
                .map(|c| measured.psfs[i].fwhm(c))
                .fold(0.0, f64::max);
            dilate(&input.clipped, width, height, (2.0 * fwhm + 2.0) as f32)
        })
        .collect();

    let broadest = measured
        .psfs
        .iter()
        .flat_map(|psf| (0..channels).map(move |c| psf.fwhm(c)))
        .fold(0.0, f64::max);
    let edge_taper = (options.edge_taper * broadest).max(1.0) as f32;
    let pad = padding(broadest);
    let target_psf = options.method == FusionMethod::TargetPsf;

    let mut weights = vec![vec![0.0; channels]; n];
    let mut filled = vec![0.0; n];
    let mut target_fwhm = Vec::new();
    let mut sharp_planes: Vec<Vec<f32>> = Vec::with_capacity(channels);
    let mut mean_planes: Vec<Vec<f32>> = Vec::with_capacity(channels);
    for channel in 0..channels {
        // Noise spectra are in each input's own units; the weights must see
        // them on the reference's.
        let scaled_noise: Vec<NoiseSpectrum> = (0..n)
            .map(|i| {
                inputs[i]
                    .noise
                    .scaled(gains[i][channel] * gains[i][channel])
            })
            .collect();
        let models: Vec<Model<'_>> = (0..n)
            .map(|i| {
                Model::new(
                    &measured.psfs[i],
                    &scaled_noise[i],
                    channel,
                    inputs[i].native_scale,
                    measured.shifts[i],
                )
            })
            .collect();
        // Point-source signal to noise: 1 / (σ² FWHM²).
        let raw: Vec<f64> = (0..n)
            .map(|i| {
                let fwhm = measured.psfs[i].fwhm(channel);
                1.0 / (scaled_noise[i].variance(channel) * fwhm * fwhm)
            })
            .collect();
        let total: f64 = raw.iter().sum();
        for i in 0..n {
            weights[i][channel] = raw[i] / total;
        }
        let fill_inputs: Vec<fill::FillInput<'_>> = (0..n)
            .map(|i| fill::FillInput {
                plane: &planes[i][channel],
                clipped: &clipped[i],
                model: models[i],
                weight: weights[i][channel],
            })
            .collect();
        let completed = fill::fill(
            &fill_inputs,
            width,
            height,
            edge_taper,
            options.regularization,
        );
        for (share, &replaced) in filled.iter_mut().zip(&completed.replaced) {
            *share = f64::max(*share, replaced);
        }
        let sources: Vec<&[f32]> = completed.planes.iter().map(Vec::as_slice).collect();
        let fwhm: Vec<f64> = (0..n).map(|i| measured.psfs[i].fwhm(channel)).collect();
        if target_psf {
            let everyone = if n == 64 { u64::MAX } else { (1_u64 << n) - 1 };
            target_fwhm.push(coverage::pattern_target(
                &fwhm,
                everyone,
                options.target_fwhm_factor,
            ));
        }
        let combined = coverage::combine(
            &coverage::Coverage {
                planes: &sources,
                models: &models,
                keep: &completed.keep,
                snr: &raw,
                fwhm: &fwhm,
                width,
                height,
                pad,
            },
            target_psf.then_some((options.target_fwhm_factor, options.regularization)),
        );
        if let Some(sharp) = combined.sharp {
            sharp_planes.push(sharp);
        }
        mean_planes.push(combined.mean);
    }

    // The bright-star guard.
    let (mut guarded_stars, mut guarded_area) = (0, 0.0);
    let result_planes = if target_psf {
        if options.guard > 0.0 {
            let luminance: Vec<f32> = (0..pixels)
                .into_par_iter()
                .map(|p| {
                    if any_data[p] {
                        mean_planes.iter().map(|plane| plane[p]).sum::<f32>() / channels as f32
                    } else {
                        f32::NAN
                    }
                })
                .collect();
            let unit = target_fwhm.iter().sum::<f64>() / channels as f64;
            let guarded = guard::guard(&luminance, width, height, unit, options.guard);
            if guarded.stars == 0 {
                warnings.push(FusionWarning {
                    kind: FusionWarningKind::NoGuardStars,
                    input: None,
                    value: 0.0,
                });
            }
            guarded_stars = guarded.stars;
            guarded_area = guarded
                .mask
                .iter()
                .zip(&any_data)
                .filter(|(m, d)| **d && **m > 0.01)
                .count() as f64
                / data_pixels as f64;
            sharp_planes
                .into_iter()
                .zip(&mean_planes)
                .map(|(sharp, mean)| {
                    sharp
                        .par_iter()
                        .zip(mean)
                        .zip(&guarded.mask)
                        .map(|((s, m), g)| g * m + (1.0 - g) * s)
                        .collect()
                })
                .collect()
        } else {
            sharp_planes
        }
    } else {
        mean_planes
    };

    let mut data = vec![f32::NAN; pixels * channels];
    data.par_chunks_mut(channels)
        .enumerate()
        .for_each(|(p, pixel)| {
            if any_data[p] {
                for (channel, value) in pixel.iter_mut().enumerate() {
                    *value = result_planes[channel][p];
                }
            }
        });
    let image = LinearImage::new(width, height, channels, data)
        .map_err(|e| FusionError::Image(e.to_string()))?;
    let reports = (0..n)
        .map(|i| FusionInputReport {
            gain: gains[i].clone(),
            offset: offsets[i].clone(),
            fwhm: (0..channels).map(|c| measured.psfs[i].fwhm(c)).collect(),
            shift_x: measured.shifts[i].0,
            shift_y: measured.shifts[i].1,
            alignment_scatter: measured.scatter[i]
                .is_finite()
                .then_some(measured.scatter[i]),
            weight: weights[i].clone(),
            clipped: clipped[i]
                .iter()
                .zip(&any_data)
                .filter(|(c, d)| **c && **d)
                .count() as f64
                / data_pixels as f64,
            filled: filled[i],
        })
        .collect();
    Ok(Fusion {
        image,
        report: FusionReport {
            method: options.method,
            target_fwhm,
            stars: measured.stars,
            guarded_stars,
            guarded_area,
            inputs: reports,
            warnings,
        },
    })
}

fn clipped_at(input: &FusionInput, pixel: usize) -> bool {
    !input.clipped.is_empty() && input.clipped[pixel]
}

fn validate(
    inputs: &[&FusionInput],
    options: &FusionOptions,
    width: usize,
    height: usize,
    channels: usize,
) -> Result<(), FusionError> {
    for (i, input) in inputs.iter().enumerate() {
        let image = &input.image;
        if (image.width, image.height, image.channels) != (width, height, channels)
            || image.data.len() != width * height * channels
            || width == 0
            || height == 0
            || (!input.clipped.is_empty() && input.clipped.len() != width * height)
        {
            return Err(FusionError::Shape { input: i });
        }
        if input.noise.channels() != channels {
            return Err(FusionError::Channels {
                input: i,
                expected: channels,
                found: input.noise.channels(),
            });
        }
        if let Some(psf) = &input.psf
            && psf.channels() != channels
        {
            return Err(FusionError::Channels {
                input: i,
                expected: channels,
                found: psf.channels(),
            });
        }
        if !(input.native_scale.is_finite() && input.native_scale > 0.0) {
            return Err(FusionError::NativeScale { input: i });
        }
    }
    if inputs.len() > 63 {
        return Err(FusionError::Option("fusion takes at most 63 inputs"));
    }
    if !(options.target_fwhm_factor.is_finite() && options.target_fwhm_factor > 0.0) {
        return Err(FusionError::Option(
            "the target FWHM factor must be finite and positive",
        ));
    }
    if !(options.regularization.is_finite() && options.regularization > 0.0) {
        return Err(FusionError::Option(
            "the regularization must be finite and positive",
        ));
    }
    if !(options.guard.is_finite() && (0.0..=1.0).contains(&options.guard)) {
        return Err(FusionError::Option(
            "the guard share must be between 0 and 1",
        ));
    }
    if !(options.edge_taper.is_finite() && options.edge_taper >= 0.0) {
        return Err(FusionError::Option(
            "the edge taper must be finite and not negative",
        ));
    }
    if options.reference >= inputs.len() {
        return Err(FusionError::Option(
            "the reference must be one of the inputs",
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests;
