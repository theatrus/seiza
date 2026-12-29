//! Robust background and gradient modelling for linear astrophotography images.
//!
//! # Threads
//!
//! Rendering and applying a model split the image across the Rayon pool of
//! the calling thread, or the global pool when that thread belongs to none.
//! To hold them to a number of cores, call them inside a pool that size with
//! `pool.install(..)`. The crate starts no threads of its own.

use rayon::prelude::*;
use seiza_stats::{median_f64 as median, median_in_place, robust_sigma_in_place};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

#[cfg(feature = "catalog")]
pub mod catalog;
mod multiscale;
mod references;
#[cfg(feature = "surveys")]
pub mod survey;
mod wavelet;

pub use multiscale::fit_background_against_reference;
pub use references::{BackgroundReference, combine_background_references};

/// Largest overlap graph fitted by [`combine_background_references`].
pub const MAX_REFERENCE_PANELS: usize = 256;

/// Parameters for estimating a smooth background from linear image samples.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
#[serde(default)]
pub struct BackgroundConfig {
    /// Smooth surface family fitted to accepted background samples.
    pub model: ModelConfig,
    /// Number of deterministic seed positions along the image's longest axis.
    pub samples_per_axis: usize,
    /// Radius of each square sample window. `None` chooses from image size.
    pub sample_radius: Option<usize>,
    /// Maximum number of local low-background moves made by each seed.
    pub search_steps: usize,
    /// Robust sigma threshold for rejecting locally noisy sample windows.
    pub sample_rejection_sigma: f64,
    /// Robust sigma threshold for rejecting samples inconsistent with the fit.
    pub fit_rejection_sigma: f64,
    /// Maximum robust refit/rejection passes.
    pub fit_rejection_iterations: usize,
    /// Fractional border excluded from automatic sampling, in `[0, 0.45)`.
    pub border_fraction: f64,
    /// Normalized target or structure bounds excluded from sampling. Solved
    /// image/catalog projections can populate these without a full-size mask.
    #[serde(alias = "protectedRegions")]
    pub protected_regions: Vec<ProtectedRegion>,
}

impl Default for BackgroundConfig {
    fn default() -> Self {
        Self {
            model: ModelConfig::default(),
            samples_per_axis: 12,
            sample_radius: None,
            search_steps: 4,
            sample_rejection_sigma: 3.5,
            fit_rejection_sigma: 3.0,
            fit_rejection_iterations: 3,
            border_fraction: 0.03,
            protected_regions: Vec::new(),
        }
    }
}

impl BackgroundConfig {
    /// Validate the configuration without fitting an image.
    ///
    /// API and UI callers can use this before they enqueue expensive work.
    pub fn validate(&self) -> Result<()> {
        validate_config(self)
    }
}

/// Image-relative bounds that protect known targets or extended structures.
/// Coordinates and radii are fractions of image width and height.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
#[serde(tag = "kind", rename_all = "snake_case")]
#[non_exhaustive]
pub enum ProtectedRegion {
    /// A rotated ellipse projected into the image by a solver or catalog.
    Ellipse {
        center: [f64; 2],
        radii: [f64; 2],
        #[serde(default, alias = "rotationDegrees", alias = "rotation_deg")]
        rotation_degrees: f64,
    },
    /// One projected closed catalog outline. Use more than one region for
    /// disconnected contours.
    Polygon { points: Vec<[f64; 2]> },
}

impl ProtectedRegion {
    /// Normalize a solver-projected pixel contour for reuse at any render size.
    pub fn polygon_from_pixels(points: &[[f64; 2]], width: usize, height: usize) -> Result<Self> {
        if width < 2 || height < 2 {
            return Err(Error::InvalidImage(
                "protected polygon normalization needs image dimensions of at least 2 by 2".into(),
            ));
        }
        let mut points = points
            .iter()
            .map(|point| {
                [
                    point[0] / (width - 1) as f64,
                    point[1] / (height - 1) as f64,
                ]
            })
            .collect::<Vec<_>>();
        points.dedup();
        if points.len() > 1 && points.first() == points.last() {
            points.pop();
        }
        let region = Self::Polygon { points };
        validate_protected_regions(std::slice::from_ref(&region))?;
        Ok(region)
    }
}

/// Surface families available to the background estimator.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
#[serde(tag = "kind", rename_all = "snake_case")]
#[non_exhaustive]
pub enum ModelConfig {
    /// Select a conservative polynomial or a thin-plate radial-basis surface
    /// from held-out background samples.
    Automatic {
        /// Highest polynomial degree considered by automatic selection.
        #[serde(default = "default_automatic_max_degree")]
        max_degree: u8,
        /// Regularization applied to polynomial candidates.
        #[serde(default = "default_polynomial_ridge")]
        ridge: f64,
        /// Thin-plate spline smoothing. Larger values produce a stiffer model.
        #[serde(default = "default_rbf_smoothing")]
        rbf_smoothing: f64,
        /// Largest number of radial-basis control points retained for a fit.
        #[serde(default = "default_rbf_max_control_points")]
        max_control_points: usize,
        /// Include the flexible radial-basis candidate. This is off by default
        /// because held-out samples can still share real extended emission.
        #[serde(default)]
        allow_radial_basis: bool,
        /// Fractional validation-error improvement required before selecting a
        /// more flexible model.
        #[serde(default = "default_minimum_improvement")]
        minimum_improvement: f64,
    },
    /// A total-degree polynomial in normalized image coordinates.
    Polynomial {
        /// Total polynomial degree. Zero is a constant pedestal; four is the
        /// highest supported degree.
        degree: u8,
        /// Scale-independent Tikhonov regularization applied to non-constant
        /// coefficients after coordinate normalization.
        ridge: f64,
    },
    /// A smoothed thin-plate radial-basis surface with an affine tail.
    RadialBasis {
        /// Thin-plate spline smoothing. Zero interpolates the control points;
        /// larger values produce a stiffer surface.
        #[serde(default = "default_rbf_smoothing")]
        smoothing: f64,
        /// Largest number of accepted samples retained as control points.
        #[serde(default = "default_rbf_max_control_points")]
        max_control_points: usize,
    },
    /// A model of the background at several scales, from the whole image
    /// down to `scale`, with stars and objects smaller than each scale left
    /// out of it. It follows a gradient more closely than a polynomial and
    /// holds less of a faint extended object than a radial-basis surface,
    /// which follows every sample.
    ///
    /// The image is measured in cells rather than in sample windows, so
    /// `samples_per_axis`, `sample_radius`, `search_steps`,
    /// `sample_rejection_sigma`, `fit_rejection_sigma` and
    /// `fit_rejection_iterations` are not used. The fit is a
    /// [`FittedModel::Grid`].
    Multiscale {
        /// Size of the smallest structure the model follows, as a fraction
        /// of the image's longest side, in `[1/64, 1/2]`. Smaller follows
        /// more local gradients and holds more of an extended object.
        #[serde(default = "default_multiscale_scale")]
        scale: f64,
        /// How much each scale is smoothed across its neighbours, in
        /// `[0, 1]`.
        #[serde(default = "default_multiscale_smoothness")]
        smoothness: f64,
        /// How far, in `[0, 1]`, a region the size of one cell of a scale
        /// is held to what its surroundings give, so the model passes under
        /// an object that size. Zero follows every cell.
        #[serde(default = "default_multiscale_protection")]
        protection: f64,
    },
    /// Fit the target’s additive gradient relative to the reference with signed
    /// à trous wavelet bands of their difference. Requires a registered
    /// reference in [`fit_background_against_reference`]. Apply the resulting
    /// [`FittedModel::Grid`] with [`CorrectionMode::Subtract`].
    Wavelet {
        /// Smallest gradient scale as a fraction of the longest side, in
        /// `[1/64, 1/2]`. The default is one eighth.
        #[serde(default = "default_multiscale_scale")]
        scale: f64,
        /// Suppress detail consistent with cell noise, from 0 to 1.
        #[serde(default = "default_multiscale_smoothness")]
        smoothness: f64,
        /// Known positive multipliers from reference to target, one per
        /// channel. Omit to measure them from shared structure.
        #[serde(
            default,
            rename = "referenceScale",
            alias = "reference_scale",
            skip_serializing_if = "Option::is_none"
        )]
        #[cfg_attr(feature = "ts", ts(optional))]
        reference_scale: Option<Vec<f64>>,
    },
    /// Estimate residual vignetting from the variation in the contrast of
    /// shared structure across a registered pair. Apply the resulting
    /// quadratic response with [`CorrectionMode::Divide`] before fitting
    /// an additive [`Self::Wavelet`] gradient.
    Illumination,
}

const fn default_multiscale_scale() -> f64 {
    0.125
}

const fn default_multiscale_smoothness() -> f64 {
    0.5
}

const fn default_multiscale_protection() -> f64 {
    1.0
}

const fn default_automatic_max_degree() -> u8 {
    2
}

const fn default_polynomial_ridge() -> f64 {
    1.0e-8
}

const fn default_rbf_smoothing() -> f64 {
    0.01
}

const fn default_rbf_max_control_points() -> usize {
    192
}

const fn default_minimum_improvement() -> f64 {
    0.12
}

impl Default for ModelConfig {
    fn default() -> Self {
        Self::Polynomial {
            degree: 2,
            ridge: default_polynomial_ridge(),
        }
    }
}

/// How a fitted background is removed from the input.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
#[serde(rename_all = "snake_case")]
pub enum CorrectionMode {
    /// Remove an additive gradient while retaining the robust background level.
    #[default]
    Subtract,
    /// Correct a multiplicative field response while retaining image scale.
    Divide,
}

/// Why a candidate sample was retained or rejected.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
#[serde(rename_all = "snake_case")]
pub enum SampleStatus {
    Accepted,
    RejectedNoise,
    RejectedResidual,
}

/// One measured background window, useful for diagnostics and overlays.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct BackgroundSample {
    /// Zero-indexed sample center in the input image.
    pub x: usize,
    pub y: usize,
    /// Per-channel location, paired difference or local illumination ratio.
    pub values: Vec<f32>,
    /// Mean normal-equivalent per-channel MAD, zero for contrast ratios.
    pub dispersion: f32,
    /// Fit weight, or the least channel weight for a local illumination ratio.
    pub weight: f32,
    pub status: SampleStatus,
}

/// Counts and resolved parameters from background fitting.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct FitDiagnostics {
    pub candidate_samples: usize,
    pub accepted_samples: usize,
    pub rejected_noise: usize,
    pub rejected_residual: usize,
    pub rejection_iterations: usize,
    pub sample_radius: usize,
    #[serde(default)]
    pub protected_regions: usize,
    /// Candidate validation scores when automatic model selection was used.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[cfg_attr(feature = "ts", ts(optional))]
    pub model_selection: Option<ModelSelectionDiagnostics>,
    /// For a fit against a reference image, the factor per channel that
    /// brings the reference's brightness to the image's.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[cfg_attr(feature = "ts", ts(optional))]
    pub reference_scale: Option<Vec<f64>>,
    /// Evidence for the reference match in a wavelet or illumination fit.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[cfg_attr(feature = "ts", ts(optional))]
    pub matching: Option<ReferenceDiagnostics>,
}

/// How well the two images support a reference-guided correction.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct ReferenceDiagnostics {
    /// Correction for which the surface was fitted.
    pub mode: CorrectionMode,
    /// Fraction of the grid with usable paired measurements.
    pub coverage: f64,
    /// Number of contrast measurements retained per channel, zero for
    /// supplied brightness multipliers.
    pub matches: Vec<usize>,
    /// Correlation of the measured contrasts per channel, before clipping
    /// discrepant pairs. Absent for supplied brightness multipliers.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[cfg_attr(feature = "ts", ts(optional))]
    pub correlation: Option<Vec<f64>>,
    /// True where the scale came from diffuse structure after excluding
    /// outlying pixels in both images. False for integrated flux or a
    /// supplied multiplier.
    pub diffuse: Vec<bool>,
    /// Number of wavelet bands analysed for the additive surface.
    pub levels: usize,
}

/// Held-out errors and the selected surface from automatic model selection.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct ModelSelectionDiagnostics {
    pub selected: String,
    pub candidates: Vec<ModelCandidateDiagnostics>,
}

/// One surface considered by automatic model selection.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct ModelCandidateDiagnostics {
    pub model: String,
    /// Median absolute held-out residual, normalized per channel.
    pub validation_error: f64,
}

/// A compact surface fitted independently for each channel.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
#[serde(tag = "kind", rename_all = "snake_case")]
#[non_exhaustive]
pub enum FittedModel {
    Polynomial {
        degree: u8,
        /// One coefficient vector per channel. Terms are ordered by increasing
        /// total degree, then decreasing x exponent within each degree.
        coefficients: Vec<Vec<f64>>,
    },
    RadialBasis {
        smoothing: f64,
        /// Control points in normalized image coordinates.
        centers: Vec<[f64; 2]>,
        /// One coefficient vector per channel. Radial weights come first,
        /// followed by the constant, x, and y affine terms.
        coefficients: Vec<Vec<f64>>,
    },
    /// A smooth surface through a grid of nodes: a Catmull-Rom spline, which
    /// passes through every node, has no creases, and follows a plane or a
    /// quadratic through its nodes exactly.
    ///
    /// Node (`column`, `row`) is at the middle of cell (`column`, `row`) of
    /// the image divided into `columns` by `rows` equal cells. Beyond the
    /// outermost nodes the surface continues in a straight line.
    Grid {
        columns: usize,
        rows: usize,
        /// One value per node and channel, row by row:
        /// `values[channel][row * columns + column]`.
        values: Vec<Vec<f64>>,
    },
}

impl FittedModel {
    /// Stable short name for diagnostics and file metadata.
    pub const fn family_name(&self) -> &'static str {
        match self {
            Self::Polynomial { .. } => "polynomial",
            Self::RadialBasis { .. } => "radial_basis",
            Self::Grid { .. } => "grid",
        }
    }
}

/// A fitted background, small enough to retain without a full image-sized map.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
pub struct BackgroundFit {
    pub width: usize,
    pub height: usize,
    pub channels: usize,
    pub model: FittedModel,
    /// Robust per-channel background level retained by correction operations.
    pub reference: Vec<f64>,
    pub samples: Vec<BackgroundSample>,
    pub diagnostics: FitDiagnostics,
}

#[derive(Debug, thiserror::Error, PartialEq)]
#[non_exhaustive]
pub enum Error {
    #[error("invalid image: {0}")]
    InvalidImage(String),
    #[error("invalid background configuration: {0}")]
    InvalidConfig(String),
    #[error("invalid fitted background: {0}")]
    InvalidFit(String),
    #[error("not enough usable background samples: found {found}, need at least {required}")]
    NotEnoughSamples { found: usize, required: usize },
    #[error("background surface fit is singular")]
    SingularFit,
    /// A panel has no path to the first panel through usable overlaps.
    #[error(
        "reference panel at index {index} is disconnected from the first panel (need 16 shared samples per overlap)"
    )]
    DisconnectedReference { index: usize },
    /// The reference does not establish a reliable positive brightness
    /// scale for this channel.
    #[error(
        "insufficient shared structure with the reference in channel {channel} ({matches} matches, correlation {correlation:.3})"
    )]
    ReferenceMismatch {
        channel: usize,
        matches: usize,
        correlation: f64,
    },
    /// Two measurement scales give incompatible spatial responses.
    #[error(
        "inconsistent illumination in channel {channel} (normalized RMS difference {rms:.3} between measurement scales)"
    )]
    InconsistentIllumination { channel: usize, rms: f64 },
    /// The paired measurements do not constrain a full-frame model.
    #[error("insufficient reference coverage across the image ({usable} of {total} cells)")]
    ReferenceCoverage { usable: usize, total: usize },
    #[error("multiplicative background reference is zero or non-finite for channel {channel}")]
    InvalidReference { channel: usize },
    #[error("multiplicative background is unsafe at ({x}, {y}), channel {channel}")]
    InvalidDivisor { x: usize, y: usize, channel: usize },
    #[error("invalid correction strength: expected a finite value in [0, 1], got {0}")]
    InvalidStrength(f64),
}

pub type Result<T> = std::result::Result<T, Error>;

#[derive(Clone, Debug)]
struct RawSample {
    x: usize,
    y: usize,
    values: Vec<f64>,
    dispersion: f64,
    weight: f64,
    status: SampleStatus,
}

#[derive(Clone, Copy, Debug)]
enum SurfaceSpec {
    Polynomial {
        degree: u8,
        ridge: f64,
    },
    RadialBasis {
        smoothing: f64,
        max_control_points: usize,
    },
}

/// Fit a background without an exclusion mask.
pub fn fit_background(
    data: &[f32],
    width: usize,
    height: usize,
    channels: usize,
    config: &BackgroundConfig,
) -> Result<BackgroundFit> {
    fit_background_masked(data, width, height, channels, None, config)
}

/// Fit a background while excluding pixels whose mask entry is `true`.
///
/// The mask has one entry per pixel, independent of the channel count. This is
/// the extension point for user regions, source masks, and future learned
/// structure masks.
pub fn fit_background_masked(
    data: &[f32],
    width: usize,
    height: usize,
    channels: usize,
    exclusion_mask: Option<&[bool]>,
    config: &BackgroundConfig,
) -> Result<BackgroundFit> {
    validate_image(data, width, height, channels, exclusion_mask)?;
    validate_config(config)?;
    if matches!(config.model, ModelConfig::Multiscale { .. }) {
        return multiscale::fit(data, width, height, channels, exclusion_mask, config);
    }
    if matches!(
        config.model,
        ModelConfig::Wavelet { .. } | ModelConfig::Illumination
    ) {
        return Err(Error::InvalidConfig(
            "wavelet and illumination models require a registered reference image".into(),
        ));
    }
    let radius = resolved_radius(config.sample_radius, width, height);
    let mut samples = collect_samples(
        data,
        width,
        height,
        channels,
        exclusion_mask,
        &config.protected_regions,
        config,
        radius,
    );
    let required = required_samples(&config.model);
    if samples.len() < required {
        return Err(Error::NotEnoughSamples {
            found: samples.len(),
            required,
        });
    }

    let dispersions: Vec<f64> = samples.iter().map(|sample| sample.dispersion).collect();
    let dispersion_median = median(&dispersions).unwrap_or(0.0);
    let dispersion_sigma =
        seiza_stats::robust_sigma_f64(&dispersions, dispersion_median).unwrap_or(0.0);
    let noise_limit = dispersion_median + config.sample_rejection_sigma * dispersion_sigma;
    for sample in &mut samples {
        if dispersion_sigma > 0.0 && sample.dispersion > noise_limit {
            sample.status = SampleStatus::RejectedNoise;
        }
    }
    if accepted_count(&samples) < required {
        // A small or unusually structured frame can make dispersion rejection
        // too aggressive. Keep only the quietest candidates needed for a
        // valid fit instead of admitting every noisy window.
        samples.sort_by(|a, b| a.dispersion.total_cmp(&b.dispersion));
        for (index, sample) in samples.iter_mut().enumerate() {
            sample.status = if index < required {
                SampleStatus::Accepted
            } else {
                SampleStatus::RejectedNoise
            };
        }
    }

    let weight_scale = dispersion_median.max(1.0e-12);
    for sample in &mut samples {
        let relative = sample.dispersion / weight_scale;
        sample.weight = (1.0 / (1.0 + relative * relative)).clamp(0.05, 1.0);
    }

    let (surface, model_selection) =
        select_surface(&samples, width, height, channels, &config.model)?;
    let mut model = fit_surface(&samples, width, height, channels, surface)?;
    let mut rejection_iterations = 0;
    for _ in 0..config.fit_rejection_iterations {
        let residuals: Vec<(usize, Vec<f64>)> = samples
            .iter()
            .enumerate()
            .filter(|(_, sample)| sample.status == SampleStatus::Accepted)
            .map(|(index, sample)| {
                let residuals = (0..channels)
                    .map(|channel| {
                        sample.values[channel]
                            - evaluate_model_normalized(
                                &model,
                                normalized_coordinate(sample.x, width),
                                normalized_coordinate(sample.y, height),
                                channel,
                            )
                    })
                    .collect();
                (index, residuals)
            })
            .collect();
        let channel_limits: Vec<(f64, f64)> = (0..channels)
            .map(|channel| {
                let values: Vec<f64> = residuals
                    .iter()
                    .map(|(_, residuals)| residuals[channel])
                    .collect();
                let center = median(&values).unwrap_or(0.0);
                (
                    center,
                    seiza_stats::robust_sigma_f64(&values, center).unwrap_or(0.0),
                )
            })
            .collect();
        if channel_limits.iter().all(|(_, sigma)| *sigma <= 1.0e-12) {
            break;
        }
        let rejected: Vec<usize> = residuals
            .iter()
            .filter(|(_, residuals)| {
                residuals
                    .iter()
                    .zip(&channel_limits)
                    .any(|(residual, (center, sigma))| {
                        *sigma > 1.0e-12
                            && (*residual - *center).abs() > config.fit_rejection_sigma * *sigma
                    })
            })
            .map(|(index, _)| *index)
            .collect();
        if rejected.is_empty() || accepted_count(&samples).saturating_sub(rejected.len()) < required
        {
            break;
        }
        for index in rejected {
            samples[index].status = SampleStatus::RejectedResidual;
        }
        model = fit_surface(&samples, width, height, channels, surface)?;
        rejection_iterations += 1;
    }

    let reference = (0..channels)
        .map(|channel| {
            let values: Vec<f64> = samples
                .iter()
                .filter(|sample| sample.status == SampleStatus::Accepted)
                .map(|sample| sample.values[channel])
                .collect();
            median(&values).ok_or(Error::NotEnoughSamples {
                found: 0,
                required: 1,
            })
        })
        .collect::<Result<_>>()?;
    let rejected_noise = samples
        .iter()
        .filter(|sample| sample.status == SampleStatus::RejectedNoise)
        .count();
    let rejected_residual = samples
        .iter()
        .filter(|sample| sample.status == SampleStatus::RejectedResidual)
        .count();
    let accepted_samples = accepted_count(&samples);
    let candidate_samples = samples.len();
    let samples = samples
        .into_iter()
        .map(|sample| BackgroundSample {
            x: sample.x,
            y: sample.y,
            values: sample
                .values
                .into_iter()
                .map(|value| value as f32)
                .collect(),
            dispersion: sample.dispersion as f32,
            weight: sample.weight as f32,
            status: sample.status,
        })
        .collect();

    Ok(BackgroundFit {
        width,
        height,
        channels,
        model,
        reference,
        samples,
        diagnostics: FitDiagnostics {
            candidate_samples,
            accepted_samples,
            rejected_noise,
            rejected_residual,
            rejection_iterations,
            sample_radius: radius,
            protected_regions: config.protected_regions.len(),
            model_selection,
            reference_scale: None,
            matching: None,
        },
    })
}

impl BackgroundFit {
    /// Validate dimensions, reference levels, and fitted surface coefficients.
    ///
    /// Fits produced by [`fit_background`] are already valid. This is useful
    /// when accepting a deserialized or externally constructed fit.
    pub fn validate(&self) -> Result<()> {
        self.validated_sample_count()?;
        if self.reference.len() != self.channels {
            return Err(Error::InvalidFit(format!(
                "reference has {} channels; expected {}",
                self.reference.len(),
                self.channels
            )));
        }
        if self.reference.iter().any(|value| !value.is_finite()) {
            return Err(Error::InvalidFit(
                "reference levels must all be finite".into(),
            ));
        }
        match &self.model {
            FittedModel::Polynomial {
                degree,
                coefficients,
            } => {
                if *degree > 4 {
                    return Err(Error::InvalidFit(
                        "polynomial degree must be between 0 and 4".into(),
                    ));
                }
                if coefficients.len() != self.channels {
                    return Err(Error::InvalidFit(format!(
                        "polynomial has {} channel coefficient sets; expected {}",
                        coefficients.len(),
                        self.channels
                    )));
                }
                let expected = basis_len(*degree);
                if let Some((channel, actual)) =
                    coefficients
                        .iter()
                        .enumerate()
                        .find_map(|(channel, values)| {
                            (values.len() != expected).then_some((channel, values.len()))
                        })
                {
                    return Err(Error::InvalidFit(format!(
                        "polynomial channel {channel} has {actual} coefficients; expected {expected}"
                    )));
                }
                if coefficients
                    .iter()
                    .flatten()
                    .any(|coefficient| !coefficient.is_finite())
                {
                    return Err(Error::InvalidFit(
                        "polynomial coefficients must all be finite".into(),
                    ));
                }
            }
            FittedModel::RadialBasis {
                smoothing,
                centers,
                coefficients,
            } => {
                if !smoothing.is_finite() || *smoothing < 0.0 {
                    return Err(Error::InvalidFit(
                        "radial-basis smoothing must be finite and non-negative".into(),
                    ));
                }
                if centers.len() < 4
                    || centers
                        .iter()
                        .flatten()
                        .any(|coordinate| !coordinate.is_finite())
                {
                    return Err(Error::InvalidFit(
                        "radial-basis model needs at least four finite centers".into(),
                    ));
                }
                if coefficients.len() != self.channels {
                    return Err(Error::InvalidFit(format!(
                        "radial-basis model has {} channel coefficient sets; expected {}",
                        coefficients.len(),
                        self.channels
                    )));
                }
                let expected = centers.len() + 3;
                if let Some((channel, actual)) =
                    coefficients
                        .iter()
                        .enumerate()
                        .find_map(|(channel, values)| {
                            (values.len() != expected).then_some((channel, values.len()))
                        })
                {
                    return Err(Error::InvalidFit(format!(
                        "radial-basis channel {channel} has {actual} coefficients; expected {expected}"
                    )));
                }
                if coefficients
                    .iter()
                    .flatten()
                    .any(|coefficient| !coefficient.is_finite())
                {
                    return Err(Error::InvalidFit(
                        "radial-basis coefficients must all be finite".into(),
                    ));
                }
            }
            FittedModel::Grid {
                columns,
                rows,
                values,
            } => {
                if *columns == 0 || *rows == 0 || *columns > 4_096 || *rows > 4_096 {
                    return Err(Error::InvalidFit(
                        "grid model needs between 1 and 4096 columns and rows".into(),
                    ));
                }
                if values.len() != self.channels {
                    return Err(Error::InvalidFit(format!(
                        "grid model has {} channel value sets; expected {}",
                        values.len(),
                        self.channels
                    )));
                }
                let expected = columns * rows;
                if let Some((channel, actual)) =
                    values.iter().enumerate().find_map(|(channel, values)| {
                        (values.len() != expected).then_some((channel, values.len()))
                    })
                {
                    return Err(Error::InvalidFit(format!(
                        "grid channel {channel} has {actual} values; expected {expected}"
                    )));
                }
                if values.iter().flatten().any(|value| !value.is_finite()) {
                    return Err(Error::InvalidFit("grid values must all be finite".into()));
                }
            }
        }
        Ok(())
    }

    /// Evaluate one channel of the fitted background at a pixel coordinate.
    pub fn value_at(&self, x: usize, y: usize, channel: usize) -> Result<f64> {
        self.validate()?;
        if x >= self.width || y >= self.height || channel >= self.channels {
            return Err(Error::InvalidImage(
                "background evaluation coordinate is outside the fitted image".into(),
            ));
        }
        let x = normalized_coordinate(x, self.width);
        let y = normalized_coordinate(y, self.height);
        Ok(evaluate_model_normalized(&self.model, x, y, channel))
    }

    /// Render the fitted background as interleaved `f32` samples.
    pub fn render_model(&self) -> Result<Vec<f32>> {
        self.validate()?;
        let mut output = vec![0.0; self.validated_sample_count()?];
        self.render_model_into_validated(&mut output);
        Ok(output)
    }

    /// Render the fitted background into a caller-provided interleaved buffer.
    pub fn render_model_into(&self, output: &mut [f32]) -> Result<()> {
        self.validate()?;
        self.validate_buffer_len(output.len())?;
        self.render_model_into_validated(output);
        Ok(())
    }

    fn render_model_into_validated(&self, output: &mut [f32]) {
        let rows = RowEvaluator::new(self);
        output
            .par_chunks_mut(self.width * self.channels)
            .enumerate()
            .for_each_init(
                || rows.buffer(),
                |buffer, (y, row)| {
                    let background = rows.row(y, buffer);
                    for (x, pixel) in row.chunks_exact_mut(self.channels).enumerate() {
                        for (channel, sample) in pixel.iter_mut().enumerate() {
                            *sample = background[channel * self.width + x] as f32;
                        }
                    }
                },
            );
    }

    /// Return a corrected copy of an interleaved image.
    pub fn correct(&self, data: &[f32], mode: CorrectionMode) -> Result<Vec<f32>> {
        self.correct_with_strength(data, mode, 1.0)
    }

    /// Return a corrected copy with a fractional correction strength.
    ///
    /// A strength of zero leaves finite input samples unchanged; one applies
    /// the full fitted correction.
    pub fn correct_with_strength(
        &self,
        data: &[f32],
        mode: CorrectionMode,
        strength: f64,
    ) -> Result<Vec<f32>> {
        self.validate()?;
        self.validate_buffer_len(data.len())?;
        validate_strength(strength)?;
        let mut corrected = data.to_vec();
        self.correct_in_place_validated(&mut corrected, mode, strength)?;
        Ok(corrected)
    }

    /// Correct an interleaved image in place without allocating a model image.
    pub fn correct_in_place(&self, data: &mut [f32], mode: CorrectionMode) -> Result<()> {
        self.correct_in_place_with_strength(data, mode, 1.0)
    }

    /// Correct an interleaved image in place with a fractional strength.
    pub fn correct_in_place_with_strength(
        &self,
        data: &mut [f32],
        mode: CorrectionMode,
        strength: f64,
    ) -> Result<()> {
        self.validate()?;
        self.validate_buffer_len(data.len())?;
        validate_strength(strength)?;
        self.correct_in_place_validated(data, mode, strength)
    }

    /// Correct a rectangle of the fitted image in place.
    ///
    /// `data` holds the interleaved samples of the `width` by `height`
    /// rectangle whose top-left pixel is (`x`, `y`) in the fitted image. Each
    /// sample gets exactly the value [`Self::correct_in_place_with_strength`]
    /// gives it in the whole image, so an image corrected tile by tile equals
    /// one corrected whole.
    ///
    /// In [`CorrectionMode::Divide`] the divisor is checked inside the
    /// rectangle only. Correcting the whole image refuses a fit whose divisor
    /// is unusable anywhere; correcting a rectangle refuses it when the
    /// rectangle reaches such a pixel.
    /// A caller that corrects an image tile by tile has therefore
    /// already corrected the earlier tiles when a later one is refused: the
    /// tiles equal the whole-image result only where the whole-image
    /// correction succeeds. A refused rectangle is left unchanged.
    ///
    /// An empty rectangle, like a strength of zero, returns before the fit's
    /// reference levels are checked.
    #[allow(clippy::too_many_arguments)]
    pub fn correct_region_in_place_with_strength(
        &self,
        data: &mut [f32],
        x: usize,
        y: usize,
        width: usize,
        height: usize,
        mode: CorrectionMode,
        strength: f64,
    ) -> Result<()> {
        self.validate()?;
        let inside = x
            .checked_add(width)
            .is_some_and(|right| right <= self.width)
            && y.checked_add(height)
                .is_some_and(|bottom| bottom <= self.height);
        if !inside {
            return Err(Error::InvalidImage(format!(
                "the {width} x {height} rectangle at ({x}, {y}) is outside the fitted {} x {} image",
                self.width, self.height
            )));
        }
        let expected = width * height * self.channels;
        if data.len() != expected {
            return Err(Error::InvalidImage(format!(
                "pixel buffer has {} samples; expected {expected}",
                data.len()
            )));
        }
        validate_strength(strength)?;
        self.correct_region_validated(data, x, y, width, height, mode, strength)
    }

    fn correct_in_place_validated(
        &self,
        data: &mut [f32],
        mode: CorrectionMode,
        strength: f64,
    ) -> Result<()> {
        self.correct_region_validated(data, 0, 0, self.width, self.height, mode, strength)
    }

    /// Corrects the rectangle at (`left`, `top`). The caller has checked the
    /// fit, the strength, the rectangle and the buffer's length.
    #[allow(clippy::too_many_arguments)]
    fn correct_region_validated(
        &self,
        data: &mut [f32],
        left: usize,
        top: usize,
        width: usize,
        height: usize,
        mode: CorrectionMode,
        strength: f64,
    ) -> Result<()> {
        if strength == 0.0 || width == 0 || height == 0 {
            return Ok(());
        }
        if let Some(matching) = &self.diagnostics.matching
            && matching.mode != mode
        {
            return Err(Error::InvalidConfig(
                "use subtract for a wavelet gradient and divide for an illumination fit".into(),
            ));
        }
        let rows = RowEvaluator::for_columns(self, left, width);
        if mode == CorrectionMode::Divide {
            for (channel, reference) in self.reference.iter().copied().enumerate() {
                if !reference.is_finite() || reference.abs() <= 1.0e-12 {
                    return Err(Error::InvalidReference { channel });
                }
            }
            // Report the first bad divisor in row order, whichever thread
            // finds one first.
            let first_bad = (0..height).into_par_iter().map_init(
                || rows.buffer(),
                |buffer, row| -> Result<()> {
                    let y = top + row;
                    let background = rows.row(y, buffer);
                    for column in 0..width {
                        for channel in 0..self.channels {
                            let background = background[channel * width + column];
                            let reference = self.reference[channel];
                            let floor = reference.abs().mul_add(1.0e-9, 1.0e-12);
                            if !background.is_finite()
                                || background.abs() <= floor
                                || background.is_sign_positive() != reference.is_sign_positive()
                            {
                                return Err(Error::InvalidDivisor {
                                    x: left + column,
                                    y,
                                    channel,
                                });
                            }
                        }
                    }
                    Ok(())
                },
            );
            if let Some(error) = first_bad.find_first(Result::is_err) {
                return error;
            }
        }
        data.par_chunks_mut(width * self.channels)
            .enumerate()
            .for_each_init(
                || rows.buffer(),
                |buffer, (row, samples)| {
                    let background = rows.row(top + row, buffer);
                    for column in 0..width {
                        for channel in 0..self.channels {
                            let value = &mut samples[column * self.channels + channel];
                            if !value.is_finite() {
                                continue;
                            }
                            let background = background[channel * width + column];
                            let reference = self.reference[channel];
                            *value = match mode {
                                CorrectionMode::Subtract => {
                                    (f64::from(*value) - strength * (background - reference)) as f32
                                }
                                CorrectionMode::Divide => {
                                    let full_factor = reference / background;
                                    (f64::from(*value) * strength.mul_add(full_factor - 1.0, 1.0))
                                        as f32
                                }
                            };
                        }
                    }
                },
            );
        Ok(())
    }

    fn validated_sample_count(&self) -> Result<usize> {
        if self.width == 0 || self.height == 0 || self.channels == 0 {
            return Err(Error::InvalidFit(
                "dimensions and channel count must be non-zero".into(),
            ));
        }
        self.width
            .checked_mul(self.height)
            .and_then(|pixels| pixels.checked_mul(self.channels))
            .ok_or_else(|| Error::InvalidFit("image dimensions overflow".into()))
    }

    fn validate_buffer_len(&self, actual: usize) -> Result<()> {
        let expected = self
            .width
            .checked_mul(self.height)
            .and_then(|pixels| pixels.checked_mul(self.channels))
            .ok_or_else(|| Error::InvalidImage("fitted image dimensions overflow".into()))?;
        if actual != expected {
            return Err(Error::InvalidImage(format!(
                "pixel buffer has {actual} samples; expected {expected}"
            )));
        }
        Ok(())
    }
}

fn validate_strength(strength: f64) -> Result<()> {
    if !strength.is_finite() || !(0.0..=1.0).contains(&strength) {
        return Err(Error::InvalidStrength(strength));
    }
    Ok(())
}

fn validate_image(
    data: &[f32],
    width: usize,
    height: usize,
    channels: usize,
    mask: Option<&[bool]>,
) -> Result<()> {
    if width == 0 || height == 0 || channels == 0 {
        return Err(Error::InvalidImage(
            "dimensions and channel count must be non-zero".into(),
        ));
    }
    let pixels = width
        .checked_mul(height)
        .ok_or_else(|| Error::InvalidImage("image dimensions overflow".into()))?;
    let expected = pixels
        .checked_mul(channels)
        .ok_or_else(|| Error::InvalidImage("image dimensions overflow".into()))?;
    if data.len() != expected {
        return Err(Error::InvalidImage(format!(
            "pixel buffer has {} samples; expected {expected}",
            data.len()
        )));
    }
    if let Some(mask) = mask
        && mask.len() != pixels
    {
        return Err(Error::InvalidImage(format!(
            "exclusion mask has {} entries; expected {pixels}",
            mask.len()
        )));
    }
    Ok(())
}

fn validate_config(config: &BackgroundConfig) -> Result<()> {
    if config.samples_per_axis < 3 {
        return Err(Error::InvalidConfig(
            "samples_per_axis must be at least 3".into(),
        ));
    }
    if config.samples_per_axis > 512 {
        return Err(Error::InvalidConfig(
            "samples_per_axis must not exceed 512".into(),
        ));
    }
    if let Some(radius) = config.sample_radius
        && radius == 0
    {
        return Err(Error::InvalidConfig(
            "sample_radius must be greater than zero".into(),
        ));
    }
    if config.search_steps > 64 {
        return Err(Error::InvalidConfig(
            "search_steps must not exceed 64".into(),
        ));
    }
    if config.fit_rejection_iterations > 16 {
        return Err(Error::InvalidConfig(
            "fit_rejection_iterations must not exceed 16".into(),
        ));
    }
    for (name, value) in [
        ("sample_rejection_sigma", config.sample_rejection_sigma),
        ("fit_rejection_sigma", config.fit_rejection_sigma),
    ] {
        if !value.is_finite() || value <= 0.0 {
            return Err(Error::InvalidConfig(format!(
                "{name} must be finite and greater than zero"
            )));
        }
    }
    if !config.border_fraction.is_finite()
        || config.border_fraction < 0.0
        || config.border_fraction >= 0.45
    {
        return Err(Error::InvalidConfig(
            "border_fraction must be finite and in [0, 0.45)".into(),
        ));
    }
    validate_protected_regions(&config.protected_regions)?;
    match config.model {
        ModelConfig::Automatic {
            max_degree,
            ridge,
            rbf_smoothing,
            max_control_points,
            allow_radial_basis,
            minimum_improvement,
        } => {
            validate_polynomial(max_degree, ridge)?;
            if allow_radial_basis {
                validate_rbf(rbf_smoothing, max_control_points)?;
            }
            if !minimum_improvement.is_finite() || !(0.0..=0.75).contains(&minimum_improvement) {
                return Err(Error::InvalidConfig(
                    "automatic minimum_improvement must be finite and in [0, 0.75]".into(),
                ));
            }
            Ok(())
        }
        ModelConfig::Polynomial { degree, ridge } => validate_polynomial(degree, ridge),
        ModelConfig::RadialBasis {
            smoothing,
            max_control_points,
        } => validate_rbf(smoothing, max_control_points),
        ModelConfig::Illumination => Ok(()),
        ModelConfig::Wavelet {
            scale,
            smoothness,
            ref reference_scale,
        } => {
            if reference_scale.as_ref().is_some_and(|scales| {
                scales.is_empty()
                    || scales
                        .iter()
                        .any(|value| !value.is_finite() || *value <= 0.0)
            }) {
                return Err(Error::InvalidConfig(
                    "reference scale needs a finite positive multiplier per channel".into(),
                ));
            }
            validate_grid(scale, smoothness)
        }
        ModelConfig::Multiscale {
            scale,
            smoothness,
            protection,
        } => {
            validate_grid(scale, smoothness)?;
            if !protection.is_finite() || !(0.0..=1.0).contains(&protection) {
                return Err(Error::InvalidConfig(
                    "multiscale protection must be finite and in [0, 1]".into(),
                ));
            }
            Ok(())
        }
    }
}

fn validate_grid(scale: f64, smoothness: f64) -> Result<()> {
    if !scale.is_finite() || !(1.0 / 64.0..=0.5).contains(&scale) {
        return Err(Error::InvalidConfig(
            "multiscale scale must be finite and in [1/64, 1/2]".into(),
        ));
    }
    if !smoothness.is_finite() || !(0.0..=1.0).contains(&smoothness) {
        return Err(Error::InvalidConfig(
            "multiscale smoothness must be finite and in [0, 1]".into(),
        ));
    }
    Ok(())
}

fn validate_protected_regions(regions: &[ProtectedRegion]) -> Result<()> {
    if regions.len() > 4_096 {
        return Err(Error::InvalidConfig(
            "protected_regions must not contain more than 4096 regions".into(),
        ));
    }
    let mut total_points = 0_usize;
    for region in regions {
        match region {
            ProtectedRegion::Ellipse {
                center,
                radii,
                rotation_degrees,
            } => {
                if center.iter().any(|value| !value.is_finite())
                    || radii
                        .iter()
                        .any(|value| !value.is_finite() || *value <= 0.0 || *value > 4.0)
                    || !rotation_degrees.is_finite()
                {
                    return Err(Error::InvalidConfig(
                        "protected ellipse needs finite coordinates, radii in (0, 4], and a finite rotation"
                            .into(),
                    ));
                }
            }
            ProtectedRegion::Polygon { points } => {
                if points.len() < 3 {
                    return Err(Error::InvalidConfig(
                        "protected polygon needs at least three points".into(),
                    ));
                }
                total_points = total_points.saturating_add(points.len());
                let coordinate_limit = f64::MAX.sqrt() / 8.0;
                if points.iter().flatten().any(|coordinate| {
                    !coordinate.is_finite() || coordinate.abs() > coordinate_limit
                }) {
                    return Err(Error::InvalidConfig(
                        "protected polygon coordinates must be finite and within the safe geometry range"
                            .into(),
                    ));
                }
                if !polygon_has_enclosed_area(points) {
                    return Err(Error::InvalidConfig(
                        "protected polygon must enclose a non-zero area".into(),
                    ));
                }
            }
        }
    }
    if total_points > 20_000 {
        return Err(Error::InvalidConfig(
            "protected polygon data must not exceed 20000 points".into(),
        ));
    }
    Ok(())
}

fn polygon_has_enclosed_area(points: &[[f64; 2]]) -> bool {
    let (mut min_x, mut max_x) = (f64::INFINITY, f64::NEG_INFINITY);
    let (mut min_y, mut max_y) = (f64::INFINITY, f64::NEG_INFINITY);
    for &[x, y] in points {
        min_x = min_x.min(x);
        max_x = max_x.max(x);
        min_y = min_y.min(y);
        max_y = max_y.max(y);
    }
    let scale = (max_x - min_x).max(max_y - min_y);
    if !scale.is_finite() || scale <= 0.0 {
        return false;
    }

    let mut area_twice = 0.0;
    let mut magnitude = 0.0;
    let mut previous = points[points.len() - 1];
    for &current in points {
        let normalized_previous = [(previous[0] - min_x) / scale, (previous[1] - min_y) / scale];
        let normalized_current = [(current[0] - min_x) / scale, (current[1] - min_y) / scale];
        let forward = normalized_previous[0] * normalized_current[1];
        let reverse = normalized_current[0] * normalized_previous[1];
        area_twice += forward - reverse;
        magnitude += forward.abs() + reverse.abs();
        previous = current;
    }

    area_twice.is_finite() && area_twice.abs() > 64.0 * f64::EPSILON * magnitude.max(1.0)
}

fn validate_polynomial(degree: u8, ridge: f64) -> Result<()> {
    if degree > 4 {
        return Err(Error::InvalidConfig(
            "polynomial degree must be between 0 and 4".into(),
        ));
    }
    if !ridge.is_finite() || ridge < 0.0 {
        return Err(Error::InvalidConfig(
            "polynomial ridge must be finite and non-negative".into(),
        ));
    }
    Ok(())
}

fn validate_rbf(smoothing: f64, max_control_points: usize) -> Result<()> {
    if !smoothing.is_finite() || smoothing < 0.0 {
        return Err(Error::InvalidConfig(
            "radial-basis smoothing must be finite and non-negative".into(),
        ));
    }
    if !(16..=512).contains(&max_control_points) {
        return Err(Error::InvalidConfig(
            "radial-basis max_control_points must be between 16 and 512".into(),
        ));
    }
    Ok(())
}

fn required_samples(model: &ModelConfig) -> usize {
    match model {
        ModelConfig::Polynomial { degree, .. } => polynomial_required(*degree),
        ModelConfig::RadialBasis { .. } => 8,
        ModelConfig::Automatic { max_degree, .. } => polynomial_required(*max_degree),
        ModelConfig::Multiscale { .. } => multiscale::REQUIRED_CELLS,
        ModelConfig::Wavelet { .. } | ModelConfig::Illumination => wavelet::REQUIRED_CELLS,
    }
}

fn polynomial_required(degree: u8) -> usize {
    basis_len(degree)
        .saturating_mul(2)
        .max(basis_len(degree) + 2)
}

fn resolved_radius(requested: Option<usize>, width: usize, height: usize) -> usize {
    let max_radius = width.min(height).saturating_sub(1) / 4;
    requested
        .unwrap_or_else(|| ((height as f64 * 0.025).round() as usize).clamp(3, 25))
        .min(max_radius.max(1))
}

#[allow(clippy::too_many_arguments)]
fn collect_samples(
    data: &[f32],
    width: usize,
    height: usize,
    channels: usize,
    mask: Option<&[bool]>,
    protected_regions: &[ProtectedRegion],
    config: &BackgroundConfig,
    radius: usize,
) -> Vec<RawSample> {
    let border_x = ((width as f64 * config.border_fraction).round() as usize).max(radius);
    let border_y = ((height as f64 * config.border_fraction).round() as usize).max(radius);
    let min_x = border_x.min(width.saturating_sub(radius + 1));
    let max_x = width.saturating_sub(border_x + 1).max(min_x);
    let min_y = border_y.min(height.saturating_sub(radius + 1));
    let max_y = height.saturating_sub(border_y + 1).max(min_y);
    let longest = width.max(height) as f64;
    let x_count =
        ((config.samples_per_axis as f64 * width as f64 / longest).round() as usize).max(3);
    let y_count =
        ((config.samples_per_axis as f64 * height as f64 / longest).round() as usize).max(3);
    let step = radius.max(1);
    let mut positions = BTreeSet::new();
    let mut samples = Vec::with_capacity(x_count * y_count);
    for yi in 0..y_count {
        for xi in 0..x_count {
            let seed_x = grid_position(xi, x_count, min_x, max_x);
            let seed_y = grid_position(yi, y_count, min_y, max_y);
            if let Some(sample) = descend_sample(
                data,
                width,
                height,
                channels,
                mask,
                protected_regions,
                seed_x,
                seed_y,
                radius,
                step,
                config.search_steps,
                min_x,
                max_x,
                min_y,
                max_y,
            ) && positions.insert((sample.x, sample.y))
            {
                samples.push(sample);
            }
        }
    }
    samples
}

fn grid_position(index: usize, count: usize, min: usize, max: usize) -> usize {
    if count <= 1 || min >= max {
        return min;
    }
    min + ((max - min) as f64 * index as f64 / (count - 1) as f64).round() as usize
}

#[allow(clippy::too_many_arguments)]
fn descend_sample(
    data: &[f32],
    width: usize,
    height: usize,
    channels: usize,
    mask: Option<&[bool]>,
    protected_regions: &[ProtectedRegion],
    seed_x: usize,
    seed_y: usize,
    radius: usize,
    step: usize,
    search_steps: usize,
    min_x: usize,
    max_x: usize,
    min_y: usize,
    max_y: usize,
) -> Option<RawSample> {
    let mut best = window_statistics(
        data,
        width,
        height,
        channels,
        mask,
        protected_regions,
        seed_x,
        seed_y,
        radius,
    )?;
    let origin = (seed_x, seed_y);
    for _ in 0..search_steps {
        let mut next = best.clone();
        for dy in [-1_isize, 0, 1] {
            for dx in [-1_isize, 0, 1] {
                if dx == 0 && dy == 0 {
                    continue;
                }
                let x = best
                    .x
                    .saturating_add_signed(dx * step as isize)
                    .clamp(min_x, max_x);
                let y = best
                    .y
                    .saturating_add_signed(dy * step as isize)
                    .clamp(min_y, max_y);
                if x.abs_diff(origin.0) > search_steps * step
                    || y.abs_diff(origin.1) > search_steps * step
                {
                    continue;
                }
                if let Some(candidate) = window_statistics(
                    data,
                    width,
                    height,
                    channels,
                    mask,
                    protected_regions,
                    x,
                    y,
                    radius,
                ) && sample_score(&candidate) < sample_score(&next)
                {
                    next = candidate;
                }
            }
        }
        if next.x == best.x && next.y == best.y {
            break;
        }
        best = next;
    }
    Some(best)
}

fn sample_score(sample: &RawSample) -> f64 {
    sample.values.iter().sum::<f64>() / sample.values.len() as f64 + 0.25 * sample.dispersion
}

#[allow(clippy::too_many_arguments)]
fn window_statistics(
    data: &[f32],
    width: usize,
    height: usize,
    channels: usize,
    mask: Option<&[bool]>,
    protected_regions: &[ProtectedRegion],
    x: usize,
    y: usize,
    radius: usize,
) -> Option<RawSample> {
    if sample_center_is_excluded(x, y, width, height, radius, mask, protected_regions) {
        return None;
    }
    let x0 = x.saturating_sub(radius);
    let x1 = (x + radius).min(width - 1);
    let y0 = y.saturating_sub(radius);
    let y1 = (y + radius).min(height - 1);
    let mut values = vec![Vec::new(); channels];
    for py in y0..=y1 {
        for px in x0..=x1 {
            let pixel = py * width + px;
            if mask.is_some_and(|mask| mask[pixel]) {
                continue;
            }
            let start = pixel * channels;
            if data[start..start + channels]
                .iter()
                .any(|value| !value.is_finite())
            {
                continue;
            }
            for channel in 0..channels {
                values[channel].push(data[start + channel]);
            }
        }
    }
    let area = (x1 - x0 + 1) * (y1 - y0 + 1);
    if values[0].len() < area.div_ceil(4).max(9) {
        return None;
    }
    let mut medians = Vec::with_capacity(channels);
    let mut dispersions = Vec::with_capacity(channels);
    for channel_values in &mut values {
        let channel_median = median_in_place(channel_values)?;
        let dispersion = robust_sigma_in_place(channel_values, channel_median)?;
        medians.push(f64::from(channel_median));
        dispersions.push(f64::from(dispersion));
    }
    Some(RawSample {
        x,
        y,
        values: medians,
        dispersion: dispersions.iter().sum::<f64>() / channels as f64,
        weight: 1.0,
        status: SampleStatus::Accepted,
    })
}

fn sample_center_is_excluded(
    x: usize,
    y: usize,
    width: usize,
    height: usize,
    radius: usize,
    mask: Option<&[bool]>,
    protected_regions: &[ProtectedRegion],
) -> bool {
    if mask.is_some_and(|mask| mask[y * width + x]) {
        return true;
    }
    if protected_regions.is_empty() {
        return false;
    }
    let point = [unit_coordinate(x, width), unit_coordinate(y, height)];
    // A sample is square, so its farthest pixel lies one half-diagonal from
    // the center. Cover that corner as well as the horizontal and vertical
    // edges when a catalog region sits close to the window.
    let padding = std::f64::consts::SQRT_2 * radius as f64
        / width.min(height).saturating_sub(1).max(1) as f64;
    protected_regions
        .iter()
        .any(|region| region_contains_with_padding(region, point, padding))
}

fn unit_coordinate(value: usize, extent: usize) -> f64 {
    if extent <= 1 {
        0.5
    } else {
        value as f64 / (extent - 1) as f64
    }
}

#[cfg(test)]
fn region_contains(region: &ProtectedRegion, point: [f64; 2]) -> bool {
    region_contains_with_padding(region, point, 0.0)
}

fn region_contains_with_padding(region: &ProtectedRegion, point: [f64; 2], padding: f64) -> bool {
    match region {
        ProtectedRegion::Ellipse {
            center,
            radii,
            rotation_degrees,
        } => {
            let angle = rotation_degrees.to_radians();
            let (sin, cos) = angle.sin_cos();
            let dx = point[0] - center[0];
            let dy = point[1] - center[1];
            let x = cos.mul_add(dx, sin * dy) / (radii[0] + padding);
            let y = (-sin).mul_add(dx, cos * dy) / (radii[1] + padding);
            x.mul_add(x, y * y) <= 1.0
        }
        ProtectedRegion::Polygon { points } => {
            point_in_polygon(point, points)
                || (padding > 0.0 && polygon_distance_squared(point, points) <= padding * padding)
        }
    }
}

fn polygon_distance_squared(point: [f64; 2], polygon: &[[f64; 2]]) -> f64 {
    let mut distance = f64::INFINITY;
    let mut previous = polygon[polygon.len() - 1];
    for &current in polygon {
        distance = distance.min(segment_distance_squared(point, previous, current));
        previous = current;
    }
    distance
}

fn segment_distance_squared(point: [f64; 2], start: [f64; 2], end: [f64; 2]) -> f64 {
    let dx = end[0] - start[0];
    let dy = end[1] - start[1];
    let length_squared = dx.mul_add(dx, dy * dy);
    if !length_squared.is_finite() {
        return f64::INFINITY;
    }
    if length_squared <= 1.0e-24 {
        let px = point[0] - start[0];
        let py = point[1] - start[1];
        return px.mul_add(px, py * py);
    }
    let projection = ((point[0] - start[0]).mul_add(dx, (point[1] - start[1]) * dy)
        / length_squared)
        .clamp(0.0, 1.0);
    let px = point[0] - start[0] - projection * dx;
    let py = point[1] - start[1] - projection * dy;
    px.mul_add(px, py * py)
}

fn point_in_polygon(point: [f64; 2], polygon: &[[f64; 2]]) -> bool {
    let mut inside = false;
    let mut previous = polygon[polygon.len() - 1];
    for &current in polygon {
        if point_on_segment(point, previous, current) {
            return true;
        }
        if (current[1] > point[1]) != (previous[1] > point[1]) {
            let crossing_x = (previous[0] - current[0]) * (point[1] - current[1])
                / (previous[1] - current[1])
                + current[0];
            if point[0] < crossing_x {
                inside = !inside;
            }
        }
        previous = current;
    }
    inside
}

fn point_on_segment(point: [f64; 2], start: [f64; 2], end: [f64; 2]) -> bool {
    let dx = end[0] - start[0];
    let dy = end[1] - start[1];
    let length_squared = dx.mul_add(dx, dy * dy);
    if !length_squared.is_finite() {
        return false;
    }
    if length_squared <= 1.0e-24 {
        let px = point[0] - start[0];
        let py = point[1] - start[1];
        return px.mul_add(px, py * py) <= 1.0e-24;
    }
    let cross = (point[0] - start[0]).mul_add(dy, -(point[1] - start[1]) * dx);
    let scale = dx.abs().max(dy.abs()).max(1.0);
    if !cross.is_finite() || cross.abs() > 1.0e-12 * scale {
        return false;
    }
    let dot = (point[0] - start[0]).mul_add(dx, (point[1] - start[1]) * dy);
    dot.is_finite() && dot >= 0.0 && dot <= length_squared
}

fn accepted_count(samples: &[RawSample]) -> usize {
    samples
        .iter()
        .filter(|sample| sample.status == SampleStatus::Accepted)
        .count()
}

fn select_surface(
    samples: &[RawSample],
    width: usize,
    height: usize,
    channels: usize,
    config: &ModelConfig,
) -> Result<(SurfaceSpec, Option<ModelSelectionDiagnostics>)> {
    match *config {
        ModelConfig::Polynomial { degree, ridge } => {
            Ok((SurfaceSpec::Polynomial { degree, ridge }, None))
        }
        ModelConfig::RadialBasis {
            smoothing,
            max_control_points,
        } => Ok((
            SurfaceSpec::RadialBasis {
                smoothing,
                max_control_points,
            },
            None,
        )),
        ModelConfig::Automatic {
            max_degree,
            ridge,
            rbf_smoothing,
            max_control_points,
            allow_radial_basis,
            minimum_improvement,
        } => {
            let mut candidates: Vec<SurfaceSpec> = (0..=max_degree)
                .map(|degree| SurfaceSpec::Polynomial { degree, ridge })
                .collect();
            if allow_radial_basis {
                candidates.push(SurfaceSpec::RadialBasis {
                    smoothing: rbf_smoothing,
                    max_control_points,
                });
            }

            let scored: Vec<(SurfaceSpec, f64)> = candidates
                .into_iter()
                .filter_map(|candidate| {
                    cross_validation_error(samples, width, height, channels, candidate)
                        .ok()
                        .map(|score| (candidate, score))
                })
                .collect();
            let Some(selected) = choose_candidate(&scored, minimum_improvement) else {
                return Err(Error::SingularFit);
            };
            let diagnostics = ModelSelectionDiagnostics {
                selected: surface_label(selected),
                candidates: scored
                    .into_iter()
                    .map(|(candidate, validation_error)| ModelCandidateDiagnostics {
                        model: surface_label(candidate),
                        validation_error,
                    })
                    .collect(),
            };
            Ok((selected, Some(diagnostics)))
        }
        // `fit_background_masked` hands a multiscale model to its own fit
        // before any surface is selected.
        ModelConfig::Multiscale { .. }
        | ModelConfig::Wavelet { .. }
        | ModelConfig::Illumination => Err(Error::InvalidConfig(
            "a grid or reference model is not fitted to sample windows".into(),
        )),
    }
}

/// Walk the candidates from stiffest to most flexible and keep a more flexible
/// one only when it beats the current choice by the configured margin.
fn choose_candidate<T: Copy>(scored: &[(T, f64)], minimum_improvement: f64) -> Option<T> {
    let &(mut selected, mut selected_error) = scored.first()?;
    for &(candidate, error) in scored.iter().skip(1) {
        if error + 0.01 < selected_error * (1.0 - minimum_improvement) {
            selected = candidate;
            selected_error = error;
        }
    }
    Some(selected)
}

/// Choose one surface for channels of one scene that were fitted one at a time.
///
/// Automatic selection runs per fit, so the channels of a color image fitted
/// separately can each land on a different surface: a constant in one, a
/// curve in another. Correcting them with different shapes leaves a color
/// cast that grows toward the edges. This averages each candidate's held-out
/// error over every fit and applies the rule automatic selection uses for a
/// single fit. Refit each channel with the returned model.
///
/// Returns `None` when `config` is not [`ModelConfig::Automatic`], when a fit
/// carries no selection diagnostics, or when no candidate was scored in every
/// fit.
pub fn select_shared_model(config: &ModelConfig, fits: &[&BackgroundFit]) -> Option<ModelConfig> {
    let ModelConfig::Automatic {
        ridge,
        rbf_smoothing,
        max_control_points,
        minimum_improvement,
        ..
    } = *config
    else {
        return None;
    };
    let selections: Vec<&ModelSelectionDiagnostics> = fits
        .iter()
        .map(|fit| fit.diagnostics.model_selection.as_ref())
        .collect::<Option<_>>()?;
    let first = selections.first()?;
    let scored: Vec<(&str, f64)> = first
        .candidates
        .iter()
        .filter_map(|candidate| {
            let errors: Vec<f64> = selections
                .iter()
                .map(|selection| {
                    selection
                        .candidates
                        .iter()
                        .find(|other| other.model == candidate.model)
                        .map(|other| other.validation_error)
                })
                .collect::<Option<_>>()?;
            let mean = errors.iter().sum::<f64>() / errors.len() as f64;
            Some((candidate.model.as_str(), mean))
        })
        .collect();
    let selected = choose_candidate(&scored, minimum_improvement)?;
    if selected == "radial_basis" {
        return Some(ModelConfig::RadialBasis {
            smoothing: rbf_smoothing,
            max_control_points,
        });
    }
    let degree = selected.strip_prefix("polynomial_")?.parse().ok()?;
    Some(ModelConfig::Polynomial { degree, ridge })
}

fn surface_label(surface: SurfaceSpec) -> String {
    match surface {
        SurfaceSpec::Polynomial { degree, .. } => format!("polynomial_{degree}"),
        SurfaceSpec::RadialBasis { .. } => "radial_basis".into(),
    }
}

fn cross_validation_error(
    samples: &[RawSample],
    width: usize,
    height: usize,
    channels: usize,
    surface: SurfaceSpec,
) -> Result<f64> {
    let accepted: Vec<usize> = samples
        .iter()
        .enumerate()
        .filter_map(|(index, sample)| (sample.status == SampleStatus::Accepted).then_some(index))
        .collect();
    let folds = 4.min(accepted.len() / 4).max(2);
    let scales: Vec<f64> = (0..channels)
        .map(|channel| {
            let values: Vec<f64> = accepted
                .iter()
                .map(|&index| samples[index].values[channel])
                .collect();
            let center = median(&values).unwrap_or(0.0);
            seiza_stats::robust_sigma_f64(&values, center)
                .unwrap_or(0.0)
                .max(center.abs() * 1.0e-6)
                .max(1.0e-12)
        })
        .collect();
    let mut residuals = Vec::with_capacity(accepted.len() * channels);
    for fold in 0..folds {
        let mut training = samples.to_vec();
        for (position, &index) in accepted.iter().enumerate() {
            if position % folds == fold {
                training[index].status = SampleStatus::RejectedResidual;
            }
        }
        let model = fit_surface(&training, width, height, channels, surface)?;
        for (position, &index) in accepted.iter().enumerate() {
            if position % folds != fold {
                continue;
            }
            let sample = &samples[index];
            let x = normalized_coordinate(sample.x, width);
            let y = normalized_coordinate(sample.y, height);
            for (channel, &scale) in scales.iter().enumerate() {
                residuals.push(
                    (sample.values[channel] - evaluate_model_normalized(&model, x, y, channel))
                        .abs()
                        / scale,
                );
            }
        }
    }
    median(&residuals).ok_or(Error::SingularFit)
}

fn fit_surface(
    samples: &[RawSample],
    width: usize,
    height: usize,
    channels: usize,
    surface: SurfaceSpec,
) -> Result<FittedModel> {
    match surface {
        SurfaceSpec::Polynomial { degree, ridge } => Ok(FittedModel::Polynomial {
            degree,
            coefficients: fit_polynomial_channels(samples, width, height, channels, degree, ridge)?,
        }),
        SurfaceSpec::RadialBasis {
            smoothing,
            max_control_points,
        } => fit_radial_basis(
            samples,
            width,
            height,
            channels,
            smoothing,
            max_control_points,
        ),
    }
}

fn fit_polynomial_channels(
    samples: &[RawSample],
    width: usize,
    height: usize,
    channels: usize,
    degree: u8,
    ridge: f64,
) -> Result<Vec<Vec<f64>>> {
    (0..channels)
        .map(|channel| fit_polynomial_channel(samples, width, height, channel, degree, ridge))
        .collect()
}

fn fit_polynomial_channel(
    samples: &[RawSample],
    width: usize,
    height: usize,
    channel: usize,
    degree: u8,
    ridge: f64,
) -> Result<Vec<f64>> {
    let count = basis_len(degree);
    let mut normal = vec![vec![0.0; count]; count];
    let mut rhs = vec![0.0; count];
    for sample in samples
        .iter()
        .filter(|sample| sample.status == SampleStatus::Accepted)
    {
        let basis = polynomial_basis(
            degree,
            normalized_coordinate(sample.x, width),
            normalized_coordinate(sample.y, height),
        );
        for row in 0..count {
            rhs[row] += sample.weight * basis[row] * sample.values[channel];
            for column in 0..count {
                normal[row][column] += sample.weight * basis[row] * basis[column];
            }
        }
    }
    let scale = (0..count).map(|index| normal[index][index]).sum::<f64>() / count as f64;
    for (index, row) in normal.iter_mut().enumerate().skip(1) {
        row[index] += ridge * scale.max(1.0);
    }
    solve_linear_system(normal, rhs)
}

#[allow(clippy::too_many_arguments)]
fn fit_radial_basis(
    samples: &[RawSample],
    width: usize,
    height: usize,
    channels: usize,
    smoothing: f64,
    max_control_points: usize,
) -> Result<FittedModel> {
    let mut accepted: Vec<&RawSample> = samples
        .iter()
        .filter(|sample| sample.status == SampleStatus::Accepted)
        .collect();
    accepted.sort_by_key(|sample| (sample.y, sample.x));
    let controls: Vec<&RawSample> = if accepted.len() <= max_control_points {
        accepted
    } else {
        (0..max_control_points)
            .map(|index| {
                let source = index * (accepted.len() - 1) / (max_control_points - 1);
                accepted[source]
            })
            .collect()
    };
    if controls.len() < 4 {
        return Err(Error::NotEnoughSamples {
            found: controls.len(),
            required: 4,
        });
    }
    let centers: Vec<[f64; 2]> = controls
        .iter()
        .map(|sample| {
            [
                normalized_coordinate(sample.x, width),
                normalized_coordinate(sample.y, height),
            ]
        })
        .collect();
    let count = centers.len();
    let size = count + 3;
    let coefficients = (0..channels)
        .map(|channel| {
            let mut matrix = vec![vec![0.0; size]; size];
            let mut rhs = vec![0.0; size];
            for row in 0..count {
                for column in 0..count {
                    matrix[row][column] = thin_plate_distance(centers[row], centers[column]);
                }
                matrix[row][row] += smoothing / controls[row].weight.max(0.05);
                matrix[row][count] = 1.0;
                matrix[row][count + 1] = centers[row][0];
                matrix[row][count + 2] = centers[row][1];
                matrix[count][row] = 1.0;
                matrix[count + 1][row] = centers[row][0];
                matrix[count + 2][row] = centers[row][1];
                rhs[row] = controls[row].values[channel];
            }
            solve_linear_system(matrix, rhs)
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(FittedModel::RadialBasis {
        smoothing,
        centers,
        coefficients,
    })
}

fn thin_plate_distance(a: [f64; 2], b: [f64; 2]) -> f64 {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    let radius_squared = dx.mul_add(dx, dy * dy);
    if radius_squared <= 1.0e-24 {
        0.0
    } else {
        0.5 * radius_squared * radius_squared.ln()
    }
}

fn solve_linear_system(mut matrix: Vec<Vec<f64>>, mut rhs: Vec<f64>) -> Result<Vec<f64>> {
    let size = rhs.len();
    for pivot in 0..size {
        let best = (pivot..size)
            .max_by(|&a, &b| matrix[a][pivot].abs().total_cmp(&matrix[b][pivot].abs()))
            .expect("non-empty pivot range");
        if matrix[best][pivot].abs() <= 1.0e-14 {
            return Err(Error::SingularFit);
        }
        matrix.swap(pivot, best);
        rhs.swap(pivot, best);
        let divisor = matrix[pivot][pivot];
        for value in &mut matrix[pivot][pivot..] {
            *value /= divisor;
        }
        rhs[pivot] /= divisor;
        let pivot_row = matrix[pivot].clone();
        for row in 0..size {
            if row == pivot {
                continue;
            }
            let factor = matrix[row][pivot];
            if factor == 0.0 {
                continue;
            }
            for (value, pivot_value) in matrix[row][pivot..].iter_mut().zip(&pivot_row[pivot..]) {
                *value -= factor * pivot_value;
            }
            rhs[row] -= factor * rhs[pivot];
        }
    }
    Ok(rhs)
}

fn basis_len(degree: u8) -> usize {
    let degree = usize::from(degree);
    (degree + 1) * (degree + 2) / 2
}

fn polynomial_basis(degree: u8, x: f64, y: f64) -> Vec<f64> {
    let mut basis = Vec::with_capacity(basis_len(degree));
    for total in 0..=u32::from(degree) {
        for x_power in (0..=total).rev() {
            let y_power = total - x_power;
            basis.push(x.powi(x_power as i32) * y.powi(y_power as i32));
        }
    }
    basis
}

fn evaluate_coefficients(coefficients: &[f64], degree: u8, x: f64, y: f64) -> f64 {
    let mut result = 0.0;
    let mut index = 0;
    for total in 0..=u32::from(degree) {
        for x_power in (0..=total).rev() {
            let y_power = total - x_power;
            result += coefficients[index] * x.powi(x_power as i32) * y.powi(y_power as i32);
            index += 1;
        }
    }
    result
}

fn evaluate_model_normalized(model: &FittedModel, x: f64, y: f64, channel: usize) -> f64 {
    match model {
        FittedModel::Polynomial {
            degree,
            coefficients,
        } => evaluate_coefficients(&coefficients[channel], *degree, x, y),
        FittedModel::RadialBasis {
            centers,
            coefficients,
            ..
        } => {
            let channel = &coefficients[channel];
            let radial = centers
                .iter()
                .zip(channel)
                .map(|(&center, &weight)| weight * thin_plate_distance([x, y], center))
                .sum::<f64>();
            let affine = &channel[centers.len()..];
            radial + affine[0] + affine[1] * x + affine[2] * y
        }
        FittedModel::Grid {
            columns,
            rows,
            values,
        } => PaddedGrid::new(*columns, *rows, &values[channel]).at(x, y),
    }
}

/// Nodes kept either side of a grid, so the spline has four nodes to read at
/// every pixel of the image.
const GRID_PADDING: usize = 2;

/// One channel of a grid model with [`GRID_PADDING`] nodes added on every
/// side, each continuing the straight line through the two nodes inside it.
/// With them the spline continues a gradient to the image's edge.
struct PaddedGrid {
    /// Nodes across and down, without the padding.
    nodes: (usize, usize),
    /// Nodes across, with the padding.
    columns: usize,
    values: Vec<f64>,
}

impl PaddedGrid {
    fn new(columns: usize, rows: usize, values: &[f64]) -> Self {
        let padded_columns = columns + 2 * GRID_PADDING;
        let padded_rows = rows + 2 * GRID_PADDING;
        let mut padded = vec![0.0; padded_columns * padded_rows];
        for row in 0..rows {
            let start = (row + GRID_PADDING) * padded_columns + GRID_PADDING;
            padded[start..start + columns].copy_from_slice(&values[row * columns..][..columns]);
        }
        // Rows of the grid first, then whole columns, so the corners
        // continue both ways.
        for row in GRID_PADDING..GRID_PADDING + rows {
            let line = &mut padded[row * padded_columns..][..padded_columns];
            extend_line(line, 1, columns);
        }
        for column in 0..padded_columns {
            extend_line(&mut padded[column..], padded_columns, rows);
        }
        Self {
            nodes: (columns, rows),
            columns: padded_columns,
            values: padded,
        }
    }

    /// The surface at a normalized coordinate. [`RowEvaluator`] makes the
    /// same sums in the same order a row at a time.
    fn at(&self, x: f64, y: f64) -> f64 {
        let (row, row_weights) = grid_place(y, self.nodes.1);
        let (column, column_weights) = grid_place(x, self.nodes.0);
        let mut along_row = [0.0; 4];
        for (offset, value) in along_row.iter_mut().enumerate() {
            *value = self.down_column(column + offset, row, &row_weights);
        }
        spline_sum(&along_row, &column_weights)
    }

    /// The spline's sum down padded column `column`, over the four rows
    /// from padded row `row`.
    fn down_column(&self, column: usize, row: usize, weights: &[f64; 4]) -> f64 {
        let mut nodes = [0.0; 4];
        for (offset, node) in nodes.iter_mut().enumerate() {
            *node = self.values[(row + offset) * self.columns + column];
        }
        spline_sum(&nodes, weights)
    }
}

/// Fills the padding at both ends of one line of a padded grid: `count`
/// nodes, `stride` apart, starting [`GRID_PADDING`] nodes into `line`.
fn extend_line(line: &mut [f64], stride: usize, count: usize) {
    let at = |index: usize| index * stride;
    let first = line[at(GRID_PADDING)];
    let last = line[at(GRID_PADDING + count - 1)];
    let (rise_in, rise_out) = if count > 1 {
        (
            first - line[at(GRID_PADDING + 1)],
            last - line[at(GRID_PADDING + count - 2)],
        )
    } else {
        (0.0, 0.0)
    };
    for step in 1..=GRID_PADDING {
        line[at(GRID_PADDING - step)] = first + step as f64 * rise_in;
        line[at(GRID_PADDING + count - 1 + step)] = last + step as f64 * rise_out;
    }
}

/// Where a normalized coordinate falls among `count` grid nodes: the first
/// of the four padded nodes the spline reads there, and their Catmull-Rom
/// weights.
fn grid_place(coordinate: f64, count: usize) -> (usize, [f64; 4]) {
    let position = (coordinate + 1.0) * 0.5 * count as f64 - 0.5;
    let floor = position.floor().clamp(-1.0, count as f64 - 1.0);
    let t = position - floor;
    let weights = [
        (-t * t * t + 2.0 * t * t - t) * 0.5,
        (3.0 * t * t * t - 5.0 * t * t + 2.0) * 0.5,
        (-3.0 * t * t * t + 4.0 * t * t + t) * 0.5,
        (t * t * t - t * t) * 0.5,
    ];
    // Node `floor - 1` is the first of the four; padding moves it up by
    // `GRID_PADDING`.
    (
        (floor as isize + GRID_PADDING as isize - 1) as usize,
        weights,
    )
}

fn spline_sum(nodes: &[f64; 4], weights: &[f64; 4]) -> f64 {
    nodes[0] * weights[0] + nodes[1] * weights[1] + nodes[2] * weights[2] + nodes[3] * weights[3]
}

fn normalized_coordinate(value: usize, extent: usize) -> f64 {
    if extent <= 1 {
        0.0
    } else {
        2.0 * value as f64 / (extent - 1) as f64 - 1.0
    }
}

/// A fitted model evaluated a row at a time, for rendering and correcting
/// whole images.
///
/// Every sample comes from the same operations, in the same order, as
/// [`evaluate_model_normalized`] at that pixel, so the two agree bit for bit.
/// What depends only on the column is computed once per image and what
/// depends only on the row once per row, instead of once per sample.
struct RowEvaluator<'a> {
    model: &'a FittedModel,
    width: usize,
    height: usize,
    channels: usize,
    /// The normalized x coordinate of each column.
    columns: Vec<f64>,
    /// For a polynomial, `x.powi(power)` of each column at
    /// `power * width + column`: the same `powi` calls the per-pixel
    /// evaluation makes.
    column_powers: Vec<f64>,
    /// For a grid, each channel's padded nodes and each column's place
    /// among them.
    grids: Vec<PaddedGrid>,
    grid_columns: Vec<(usize, [f64; 4])>,
}

impl<'a> RowEvaluator<'a> {
    fn new(fit: &'a BackgroundFit) -> Self {
        Self::for_columns(fit, 0, fit.width)
    }

    /// An evaluator for `width` columns of the fitted image starting at
    /// column `x`. Each column gets the coordinate it has in the whole
    /// image, so a row here equals the same columns of a whole row.
    fn for_columns(fit: &'a BackgroundFit, x: usize, width: usize) -> Self {
        let columns = (x..x + width)
            .map(|x| normalized_coordinate(x, fit.width))
            .collect::<Vec<_>>();
        let column_powers = match &fit.model {
            FittedModel::Polynomial { degree, .. } => (0..=i32::from(*degree))
                .flat_map(|power| columns.iter().map(move |x| x.powi(power)))
                .collect(),
            FittedModel::RadialBasis { .. } | FittedModel::Grid { .. } => Vec::new(),
        };
        let (grids, grid_columns) = match &fit.model {
            FittedModel::Grid {
                columns: nodes,
                rows,
                values,
            } => (
                values
                    .iter()
                    .map(|values| PaddedGrid::new(*nodes, *rows, values))
                    .collect(),
                columns.iter().map(|&x| grid_place(x, *nodes)).collect(),
            ),
            _ => (Vec::new(), Vec::new()),
        };
        Self {
            model: &fit.model,
            width,
            height: fit.height,
            channels: fit.channels,
            columns,
            column_powers,
            grids,
            grid_columns,
        }
    }

    /// Buffers for one row of [`Self::row`].
    fn buffer(&self) -> RowBuffer {
        RowBuffer {
            background: vec![0.0; self.width * self.channels],
            kernel: match self.model {
                FittedModel::Polynomial { .. } => Vec::new(),
                FittedModel::RadialBasis { .. } => vec![0.0; self.width],
                // One spline sum down each padded column of the grid.
                FittedModel::Grid { columns, .. } => vec![0.0; columns + 2 * GRID_PADDING],
            },
        }
    }

    /// The model along row `y`, one channel after another:
    /// `background[channel * width + x]`.
    fn row<'b>(&self, y: usize, buffer: &'b mut RowBuffer) -> &'b [f64] {
        let y_coordinate = normalized_coordinate(y, self.height);
        let background = &mut buffer.background;
        match self.model {
            FittedModel::Polynomial {
                degree,
                coefficients,
            } => {
                for (background, coefficients) in
                    background.chunks_exact_mut(self.width).zip(coefficients)
                {
                    polynomial_row(
                        background,
                        coefficients,
                        *degree,
                        &self.column_powers,
                        y_coordinate,
                    );
                }
            }
            FittedModel::RadialBasis {
                centers,
                coefficients,
                ..
            } => radial_basis_row(
                background,
                &mut buffer.kernel,
                &self.columns,
                y_coordinate,
                centers,
                coefficients,
            ),
            FittedModel::Grid { rows, .. } => {
                let (row, row_weights) = grid_place(y_coordinate, *rows);
                let sums = &mut buffer.kernel;
                for (background, grid) in background.chunks_exact_mut(self.width).zip(&self.grids) {
                    for (column, value) in sums.iter_mut().enumerate() {
                        *value = grid.down_column(column, row, &row_weights);
                    }
                    for (value, (column, weights)) in background.iter_mut().zip(&self.grid_columns)
                    {
                        let nodes = [
                            sums[*column],
                            sums[*column + 1],
                            sums[*column + 2],
                            sums[*column + 3],
                        ];
                        *value = spline_sum(&nodes, weights);
                    }
                }
            }
        }
        background
    }
}

/// Per-thread buffers for [`RowEvaluator::row`].
struct RowBuffer {
    background: Vec<f64>,
    /// A radial-basis kernel value per column.
    kernel: Vec<f64>,
}

/// One channel of a polynomial along a row: [`evaluate_coefficients`] at
/// every column, term by term across the row. Each sample adds the same
/// `coefficient * x^i * y^j` products to `0.0` in the same order, from powers
/// made by the same `powi` calls, so it matches the per-pixel sum exactly;
/// only the multiply-adds now run over a whole row and vectorize. The AVX2
/// clone runs them four wide instead of two, about 1.5 times as fast.
#[multiversion::multiversion(targets("x86_64+avx2"))]
fn polynomial_row(
    background: &mut [f64],
    coefficients: &[f64],
    degree: u8,
    column_powers: &[f64],
    y: f64,
) {
    let width = background.len();
    background.fill(0.0);
    let mut index = 0;
    for total in 0..=u32::from(degree) {
        for x_power in (0..=total).rev() {
            let y_power = total - x_power;
            let coefficient = coefficients[index];
            let y_factor = y.powi(y_power as i32);
            let start = x_power as usize * width;
            let x_factors = &column_powers[start..start + width];
            for (value, &x_factor) in background.iter_mut().zip(x_factors) {
                *value += coefficient * x_factor * y_factor;
            }
            index += 1;
        }
    }
}

/// Every channel of a thin-plate radial-basis surface along a row.
///
/// Each center's kernel, logarithm and all, is computed once per pixel and
/// shared by the channels; the per-pixel evaluation computed it again for
/// each channel. Per sample, the weighted kernels still add to `-0.0` in
/// center order, as `Iterator::sum` does there, and then the affine terms in
/// the same order, so the values match it bit for bit.
///
/// The AVX2 clone, about 1.5 times as fast, also has FMA, so the kernel's
/// `mul_add` becomes one instruction instead of a libm call; a fused
/// multiply-add rounds once either way, so the result is the same.
#[multiversion::multiversion(targets("x86_64+avx2+fma"))]
fn radial_basis_row(
    background: &mut [f64],
    kernel: &mut [f64],
    columns: &[f64],
    y: f64,
    centers: &[[f64; 2]],
    coefficients: &[Vec<f64>],
) {
    let width = columns.len();
    background.fill(-0.0);
    for (index, &center) in centers.iter().enumerate() {
        for (value, &x) in kernel.iter_mut().zip(columns) {
            *value = thin_plate_distance([x, y], center);
        }
        for (sums, weights) in background.chunks_exact_mut(width).zip(coefficients) {
            let weight = weights[index];
            for (sum, &value) in sums.iter_mut().zip(&*kernel) {
                *sum += weight * value;
            }
        }
    }
    for (sums, weights) in background.chunks_exact_mut(width).zip(coefficients) {
        let affine = &weights[centers.len()..];
        for (sum, &x) in sums.iter_mut().zip(columns) {
            *sum = *sum + affine[0] + affine[1] * x + affine[2] * y;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn configuration_can_be_validated_before_fitting() {
        assert!(BackgroundConfig::default().validate().is_ok());
        let invalid = BackgroundConfig {
            samples_per_axis: 2,
            ..BackgroundConfig::default()
        };
        assert!(matches!(invalid.validate(), Err(Error::InvalidConfig(_))));
    }

    #[test]
    fn configuration_rejects_polygons_without_an_enclosed_area() {
        for points in [
            vec![[0.2, 0.2], [0.5, 0.5], [0.8, 0.8]],
            vec![[0.2, 0.2], [0.8, 0.8], [0.2, 0.2], [0.8, 0.8]],
        ] {
            let config = BackgroundConfig {
                protected_regions: vec![ProtectedRegion::Polygon { points }],
                ..BackgroundConfig::default()
            };
            assert_eq!(
                config.validate(),
                Err(Error::InvalidConfig(
                    "protected polygon must enclose a non-zero area".into()
                ))
            );
        }
    }

    #[test]
    fn configuration_rejects_polygon_coordinates_that_can_overflow_geometry() {
        let points = vec![
            [-f64::MAX, -f64::MAX],
            [f64::MAX, f64::MAX],
            [f64::MAX, -f64::MAX],
        ];
        let config = BackgroundConfig {
            protected_regions: vec![ProtectedRegion::Polygon {
                points: points.clone(),
            }],
            ..BackgroundConfig::default()
        };
        let expected = Err(Error::InvalidConfig(
            "protected polygon coordinates must be finite and within the safe geometry range"
                .into(),
        ));
        assert_eq!(config.validate(), expected);
        assert_eq!(
            ProtectedRegion::polygon_from_pixels(&points, 64, 64),
            Err(Error::InvalidConfig(
                "protected polygon coordinates must be finite and within the safe geometry range"
                    .into()
            ))
        );
        assert!(!point_on_segment(
            [0.5, 0.5],
            [-f64::MAX, -f64::MAX],
            [f64::MAX, f64::MAX]
        ));
        assert!(
            segment_distance_squared([0.5, 0.5], [-f64::MAX, -f64::MAX], [f64::MAX, f64::MAX])
                .is_infinite()
        );
    }

    fn plane(width: usize, height: usize, channels: usize) -> Vec<f32> {
        let mut data = Vec::with_capacity(width * height * channels);
        for y in 0..height {
            let ny = normalized_coordinate(y, height) as f32;
            for x in 0..width {
                let nx = normalized_coordinate(x, width) as f32;
                for channel in 0..channels {
                    let channel = channel as f32;
                    data.push(
                        0.2 + 0.04 * channel + (0.08 - 0.015 * channel) * nx
                            - (0.05 - 0.01 * channel) * ny,
                    );
                }
            }
        }
        data
    }

    #[test]
    fn recovers_and_subtracts_a_color_plane_with_bright_sources() {
        let (width, height, channels) = (128, 96, 3);
        let expected = plane(width, height, channels);
        let mut image = expected.clone();
        for &(cx, cy) in &[(20_usize, 18_usize), (63, 51), (104, 72), (88, 20)] {
            for y in cy - 2..=cy + 2 {
                for x in cx - 2..=cx + 2 {
                    let distance = x.abs_diff(cx) + y.abs_diff(cy);
                    let signal = 0.7 / (distance + 1) as f32;
                    for channel in 0..channels {
                        image[(y * width + x) * channels + channel] += signal;
                    }
                }
            }
        }
        let config = BackgroundConfig {
            model: ModelConfig::Polynomial {
                degree: 1,
                ridge: 0.0,
            },
            samples_per_axis: 10,
            sample_radius: Some(3),
            ..BackgroundConfig::default()
        };
        let fit = fit_background(&image, width, height, channels, &config).unwrap();
        let model = fit.render_model().unwrap();
        let mse = model
            .iter()
            .zip(&expected)
            .map(|(actual, expected)| f64::from(*actual - *expected).powi(2))
            .sum::<f64>()
            / model.len() as f64;
        let rmse = mse.sqrt();
        assert!(rmse < 0.003, "model RMSE was {rmse}");
        let corrected = fit.correct(&image, CorrectionMode::Subtract).unwrap();
        for channel in 0..channels {
            let left = corrected[(height / 2 * width + 5) * channels + channel];
            let right = corrected[(height / 2 * width + width - 6) * channels + channel];
            assert!((left - right).abs() < 0.004);
        }
        assert!(fit.diagnostics.accepted_samples >= 20);
    }

    #[test]
    fn divide_removes_a_multiplicative_plane_and_preserves_nonfinite_pixels() {
        let (width, height) = (96, 72);
        let background = plane(width, height, 1);
        let mut image: Vec<f32> = background.iter().map(|value| value * 2.5).collect();
        image[0] = f32::NAN;
        let config = BackgroundConfig {
            model: ModelConfig::Polynomial {
                degree: 1,
                ridge: 0.0,
            },
            samples_per_axis: 8,
            sample_radius: Some(2),
            border_fraction: 0.05,
            ..BackgroundConfig::default()
        };
        let fit = fit_background(&image, width, height, 1, &config).unwrap();
        fit.correct_in_place(&mut image, CorrectionMode::Divide)
            .unwrap();
        assert!(image[0].is_nan());
        let low = image[width * (height / 2) + 3];
        let high = image[width * (height / 2) + width - 4];
        assert!((low - high).abs() < 0.004);
    }

    #[test]
    fn invalid_divisor_does_not_partially_mutate_an_in_place_image() {
        let fit = BackgroundFit {
            width: 2,
            height: 1,
            channels: 1,
            model: FittedModel::Polynomial {
                degree: 1,
                coefficients: vec![vec![0.5, -0.5, 0.0]],
            },
            reference: vec![1.0],
            samples: Vec::new(),
            diagnostics: FitDiagnostics {
                candidate_samples: 0,
                accepted_samples: 0,
                rejected_noise: 0,
                rejected_residual: 0,
                rejection_iterations: 0,
                sample_radius: 1,
                protected_regions: 0,
                model_selection: None,
                reference_scale: None,
                matching: None,
            },
        };
        let mut image = vec![2.0, 2.0];
        let original = image.clone();
        assert_eq!(
            fit.correct_in_place(&mut image, CorrectionMode::Divide),
            Err(Error::InvalidDivisor {
                x: 1,
                y: 0,
                channel: 0
            })
        );
        assert_eq!(image, original);
    }

    #[test]
    fn invalid_division_reference_does_not_mutate_an_in_place_image() {
        let fit = BackgroundFit {
            width: 2,
            height: 1,
            channels: 1,
            model: FittedModel::Polynomial {
                degree: 0,
                coefficients: vec![vec![1.0]],
            },
            reference: vec![0.0],
            samples: Vec::new(),
            diagnostics: FitDiagnostics {
                candidate_samples: 0,
                accepted_samples: 0,
                rejected_noise: 0,
                rejected_residual: 0,
                rejection_iterations: 0,
                sample_radius: 1,
                protected_regions: 0,
                model_selection: None,
                reference_scale: None,
                matching: None,
            },
        };
        let mut image = vec![2.0, 2.0];
        let original = image.clone();
        assert_eq!(
            fit.correct_in_place(&mut image, CorrectionMode::Divide),
            Err(Error::InvalidReference { channel: 0 })
        );
        assert_eq!(image, original);
    }

    #[test]
    fn correction_rejects_a_mismatched_buffer() {
        let image = plane(64, 48, 1);
        let fit = fit_background(&image, 64, 48, 1, &BackgroundConfig::default()).unwrap();
        assert!(matches!(
            fit.correct(&image[..image.len() - 1], CorrectionMode::Subtract),
            Err(Error::InvalidImage(message)) if message.contains("expected 3072")
        ));
    }

    #[test]
    fn rendering_rejects_a_mismatched_buffer() {
        let image = plane(64, 48, 1);
        let fit = fit_background(&image, 64, 48, 1, &BackgroundConfig::default()).unwrap();
        let mut output = vec![0.0; image.len() - 1];
        assert!(matches!(
            fit.render_model_into(&mut output),
            Err(Error::InvalidImage(message)) if message.contains("expected 3072")
        ));
    }

    #[test]
    fn malformed_deserialized_fit_fails_instead_of_panicking() {
        let fit = BackgroundFit {
            width: 2,
            height: 2,
            channels: 1,
            model: FittedModel::Polynomial {
                degree: 2,
                coefficients: vec![vec![1.0]],
            },
            reference: vec![1.0],
            samples: Vec::new(),
            diagnostics: FitDiagnostics {
                candidate_samples: 0,
                accepted_samples: 0,
                rejected_noise: 0,
                rejected_residual: 0,
                rejection_iterations: 0,
                sample_radius: 1,
                protected_regions: 0,
                model_selection: None,
                reference_scale: None,
                matching: None,
            },
        };
        assert!(matches!(fit.render_model(), Err(Error::InvalidFit(_))));
        assert!(matches!(
            fit.correct(&[1.0; 4], CorrectionMode::Subtract),
            Err(Error::InvalidFit(_))
        ));
    }

    #[test]
    fn exclusion_mask_can_remove_a_large_structure_from_sampling() {
        let (width, height) = (80, 80);
        let mut image = plane(width, height, 1);
        let mut mask = vec![false; width * height];
        for y in 20..60 {
            for x in 20..60 {
                image[y * width + x] += 0.5;
                mask[y * width + x] = true;
            }
        }
        let config = BackgroundConfig {
            model: ModelConfig::Polynomial {
                degree: 1,
                ridge: 0.0,
            },
            samples_per_axis: 9,
            sample_radius: Some(2),
            ..BackgroundConfig::default()
        };
        let fit = fit_background_masked(&image, width, height, 1, Some(&mask), &config).unwrap();
        assert!(
            fit.samples
                .iter()
                .all(|sample| !mask[sample.y * width + sample.x])
        );
        assert!(
            (fit.value_at(40, 40, 0).unwrap()
                - f64::from(plane(width, height, 1)[40 * width + 40]))
            .abs()
                < 0.005
        );
    }

    #[test]
    fn normalized_catalog_outline_protects_a_solved_target() {
        let (width, height) = (80, 80);
        let expected = plane(width, height, 1);
        let mut image = expected.clone();
        for y in 20..60 {
            for x in 20..60 {
                image[y * width + x] += 0.5;
            }
        }
        let outline = ProtectedRegion::Polygon {
            points: vec![[0.24, 0.24], [0.76, 0.24], [0.76, 0.76], [0.24, 0.76]],
        };
        let config = BackgroundConfig {
            model: ModelConfig::Polynomial {
                degree: 1,
                ridge: 0.0,
            },
            samples_per_axis: 9,
            sample_radius: Some(2),
            protected_regions: vec![outline.clone()],
            ..BackgroundConfig::default()
        };
        let fit = fit_background(&image, width, height, 1, &config).unwrap();
        assert_eq!(fit.diagnostics.protected_regions, 1);
        assert!(fit.samples.iter().all(|sample| {
            !region_contains(
                &outline,
                [
                    unit_coordinate(sample.x, width),
                    unit_coordinate(sample.y, height),
                ],
            )
        }));
        assert!(
            (fit.value_at(40, 40, 0).unwrap() - f64::from(expected[40 * width + 40])).abs() < 0.005
        );
    }

    #[test]
    fn rotated_ellipse_and_polygon_edges_are_inclusive() {
        let ellipse = ProtectedRegion::Ellipse {
            center: [0.5, 0.5],
            radii: [0.3, 0.1],
            rotation_degrees: 90.0,
        };
        assert!(region_contains(&ellipse, [0.5, 0.75]));
        assert!(!region_contains(&ellipse, [0.75, 0.5]));
        let polygon = ProtectedRegion::Polygon {
            points: vec![[0.2, 0.2], [0.8, 0.2], [0.5, 0.8]],
        };
        assert!(region_contains(&polygon, [0.5, 0.2]));
        assert!(region_contains(&polygon, [0.5, 0.4]));
        assert!(!region_contains(&polygon, [0.1, 0.1]));

        let normalized = ProtectedRegion::polygon_from_pixels(
            &[[20.0, 10.0], [80.0, 10.0], [50.0, 40.0]],
            101,
            51,
        )
        .unwrap();
        assert!(region_contains(&normalized, [0.5, 0.4]));
    }

    #[test]
    fn pixel_polygon_normalization_removes_repeated_vertices() {
        let normalized = ProtectedRegion::polygon_from_pixels(
            &[
                [20.0, 10.0],
                [20.0, 10.0],
                [80.0, 10.0],
                [80.0, 40.0],
                [20.0, 40.0],
                [20.0, 10.0],
            ],
            101,
            51,
        )
        .unwrap();

        let ProtectedRegion::Polygon { points } = normalized else {
            panic!("expected a polygon");
        };
        assert_eq!(points, vec![[0.2, 0.2], [0.8, 0.2], [0.8, 0.8], [0.2, 0.8]]);
    }

    #[test]
    fn zero_length_polygon_edges_do_not_contain_outside_points() {
        let polygon = ProtectedRegion::Polygon {
            points: vec![
                [0.2, 0.2],
                [0.2, 0.2],
                [0.8, 0.2],
                [0.8, 0.8],
                [0.2, 0.8],
                [0.2, 0.2],
            ],
        };

        assert!(region_contains(&polygon, [0.5, 0.5]));
        assert!(region_contains(&polygon, [0.2, 0.2]));
        assert!(!region_contains(&polygon, [0.1, 0.1]));
        assert!(!region_contains(&polygon, [0.9, 0.9]));
    }

    #[test]
    fn protected_region_padding_covers_a_sample_window_corner() {
        let region = ProtectedRegion::Polygon {
            points: vec![[0.495, 0.495], [0.505, 0.495], [0.5, 0.505]],
        };
        assert!(sample_center_is_excluded(
            60,
            60,
            101,
            101,
            10,
            None,
            &[region],
        ));
    }

    fn with_selection(fit: &BackgroundFit, scores: [f64; 3]) -> BackgroundFit {
        let mut fit = fit.clone();
        fit.diagnostics.model_selection = Some(ModelSelectionDiagnostics {
            selected: "polynomial_0".into(),
            candidates: scores
                .iter()
                .enumerate()
                .map(|(degree, &validation_error)| ModelCandidateDiagnostics {
                    model: format!("polynomial_{degree}"),
                    validation_error,
                })
                .collect(),
        });
        fit
    }

    #[test]
    fn shared_selection_gives_every_channel_one_surface() {
        let automatic = ModelConfig::Automatic {
            max_degree: 2,
            ridge: 1.0e-8,
            rbf_smoothing: 0.01,
            max_control_points: 192,
            allow_radial_basis: false,
            minimum_improvement: 0.08,
        };
        let (width, height) = (112, 84);
        let config = BackgroundConfig {
            model: automatic.clone(),
            samples_per_axis: 14,
            sample_radius: Some(1),
            search_steps: 0,
            ..BackgroundConfig::default()
        };
        let base =
            fit_background(&curved_gradient(width, height), width, height, 1, &config).unwrap();
        // Held-out errors from an RGB stack of NGC 7023 where selection per
        // channel picked a curve for red, a constant for green, and a plane
        // for blue, and the preview came out green in one corner and magenta
        // in the opposite one.
        let red = with_selection(&base, [0.7645, 0.8048, 0.6879]);
        let green = with_selection(&base, [0.6723, 0.6813, 0.6383]);
        let blue = with_selection(&base, [0.6303, 0.5494, 0.5393]);
        for (fit, degree) in [(&red, 2), (&green, 0), (&blue, 1)] {
            let selection = fit.diagnostics.model_selection.as_ref().unwrap();
            let scored: Vec<(&str, f64)> = selection
                .candidates
                .iter()
                .map(|candidate| (candidate.model.as_str(), candidate.validation_error))
                .collect();
            assert_eq!(
                choose_candidate(&scored, 0.08),
                Some(format!("polynomial_{degree}").as_str())
            );
        }

        let shared = select_shared_model(&automatic, &[&red, &green, &blue]).unwrap();
        assert_eq!(
            shared,
            ModelConfig::Polynomial {
                degree: 2,
                ridge: 1.0e-8
            }
        );

        let fixed = BackgroundConfig {
            model: shared,
            ..config
        };
        let refit =
            fit_background(&curved_gradient(width, height), width, height, 1, &fixed).unwrap();
        assert!(matches!(
            refit.model,
            FittedModel::Polynomial { degree: 2, .. }
        ));
    }

    #[test]
    fn shared_selection_needs_automatic_scores_from_every_fit() {
        let (width, height) = (112, 84);
        let config = BackgroundConfig {
            samples_per_axis: 14,
            sample_radius: Some(1),
            search_steps: 0,
            ..BackgroundConfig::default()
        };
        let fixed =
            fit_background(&curved_gradient(width, height), width, height, 1, &config).unwrap();
        assert!(fixed.diagnostics.model_selection.is_none());
        let scored = with_selection(&fixed, [0.5, 0.4, 0.3]);
        let automatic = ModelConfig::Automatic {
            max_degree: 2,
            ridge: 1.0e-8,
            rbf_smoothing: 0.01,
            max_control_points: 192,
            allow_radial_basis: false,
            minimum_improvement: 0.08,
        };
        assert_eq!(select_shared_model(&config.model, &[&scored]), None);
        assert_eq!(select_shared_model(&automatic, &[&scored, &fixed]), None);
        assert_eq!(select_shared_model(&automatic, &[]), None);
        assert_eq!(
            select_shared_model(&automatic, &[&scored]),
            Some(ModelConfig::Polynomial {
                degree: 2,
                ridge: 1.0e-8
            })
        );
    }

    fn curved_gradient(width: usize, height: usize) -> Vec<f32> {
        let mut data = Vec::with_capacity(width * height);
        for y in 0..height {
            let ny = normalized_coordinate(y, height);
            for x in 0..width {
                let nx = normalized_coordinate(x, width);
                data.push(
                    (0.3 + 0.04 * nx - 0.025 * ny
                        + 0.055
                            * (std::f64::consts::PI * nx).sin()
                            * (std::f64::consts::FRAC_PI_2 * ny).cos()) as f32,
                );
            }
        }
        data
    }

    #[test]
    fn radial_basis_recovers_a_smooth_irregular_gradient() {
        let (width, height) = (112, 84);
        let image = curved_gradient(width, height);
        let config = BackgroundConfig {
            model: ModelConfig::RadialBasis {
                smoothing: 0.002,
                max_control_points: 192,
            },
            samples_per_axis: 14,
            sample_radius: Some(1),
            search_steps: 0,
            ..BackgroundConfig::default()
        };
        let fit = fit_background(&image, width, height, 1, &config).unwrap();
        assert!(matches!(fit.model, FittedModel::RadialBasis { .. }));
        let model = fit.render_model().unwrap();
        let rmse = model
            .iter()
            .zip(&image)
            .map(|(actual, expected)| f64::from(*actual - *expected).powi(2))
            .sum::<f64>()
            / model.len() as f64;
        let rmse = rmse.sqrt();
        assert!(rmse < 0.004, "radial-basis model RMSE was {rmse}");
    }

    #[test]
    fn automatic_selection_uses_held_out_samples_for_model_choice() {
        let (width, height) = (112, 84);
        let config = BackgroundConfig {
            model: ModelConfig::Automatic {
                max_degree: 2,
                ridge: 1.0e-8,
                rbf_smoothing: 0.002,
                max_control_points: 192,
                allow_radial_basis: true,
                minimum_improvement: 0.08,
            },
            samples_per_axis: 14,
            sample_radius: Some(1),
            search_steps: 0,
            ..BackgroundConfig::default()
        };
        let curved = curved_gradient(width, height);
        let curved_fit = fit_background(&curved, width, height, 1, &config).unwrap();
        let selection = curved_fit.diagnostics.model_selection.as_ref().unwrap();
        assert_eq!(selection.selected, "radial_basis");
        assert!(selection.candidates.len() >= 4);

        let mut conservative = config.clone();
        let ModelConfig::Automatic {
            allow_radial_basis, ..
        } = &mut conservative.model
        else {
            unreachable!();
        };
        *allow_radial_basis = false;
        let conservative_fit = fit_background(&curved, width, height, 1, &conservative).unwrap();
        let conservative_selection = conservative_fit
            .diagnostics
            .model_selection
            .as_ref()
            .unwrap();
        assert!(matches!(
            conservative_fit.model,
            FittedModel::Polynomial { .. }
        ));
        assert!(
            conservative_selection
                .candidates
                .iter()
                .all(|candidate| candidate.model != "radial_basis")
        );

        let target_outline = ProtectedRegion::Polygon {
            points: vec![[0.35, 0.3], [0.7, 0.3], [0.7, 0.75], [0.35, 0.75]],
        };
        let mut protected_image = curved.clone();
        for y in 26..63 {
            for x in 40..78 {
                protected_image[y * width + x] += 0.5;
            }
        }
        let mut protected_config = config.clone();
        protected_config.protected_regions = vec![target_outline];
        let protected_fit =
            fit_background(&protected_image, width, height, 1, &protected_config).unwrap();
        assert_eq!(
            protected_fit
                .diagnostics
                .model_selection
                .as_ref()
                .unwrap()
                .selected,
            "radial_basis"
        );
        let center = height / 2 * width + width / 2;
        assert!(
            (protected_fit.value_at(width / 2, height / 2, 0).unwrap() - f64::from(curved[center]))
                .abs()
                < 0.015
        );

        let planar = plane(width, height, 1);
        let planar_fit = fit_background(&planar, width, height, 1, &config).unwrap();
        assert_eq!(
            planar_fit
                .diagnostics
                .model_selection
                .as_ref()
                .unwrap()
                .selected,
            "polynomial_1"
        );
    }

    #[test]
    fn correction_strength_blends_from_unchanged_to_full_correction() {
        let (width, height) = (96, 72);
        let image = plane(width, height, 1);
        let config = BackgroundConfig {
            model: ModelConfig::Polynomial {
                degree: 1,
                ridge: 0.0,
            },
            sample_radius: Some(2),
            ..BackgroundConfig::default()
        };
        let fit = fit_background(&image, width, height, 1, &config).unwrap();
        let unchanged = fit
            .correct_with_strength(&image, CorrectionMode::Subtract, 0.0)
            .unwrap();
        assert_eq!(unchanged, image);
        let half = fit
            .correct_with_strength(&image, CorrectionMode::Subtract, 0.5)
            .unwrap();
        let full = fit.correct(&image, CorrectionMode::Subtract).unwrap();
        let left = height / 2 * width + 3;
        let right = height / 2 * width + width - 4;
        let original_span = image[right] - image[left];
        let half_span = half[right] - half[left];
        let full_span = full[right] - full[left];
        assert!((half_span - original_span * 0.5).abs() < 0.002);
        assert!(full_span.abs() < 0.002);
        assert_eq!(
            fit.correct_with_strength(&image, CorrectionMode::Subtract, 1.1),
            Err(Error::InvalidStrength(1.1))
        );
    }

    /// Corrects `image` in tiles of `tile` pixels and returns the result.
    fn corrected_in_tiles(
        fit: &BackgroundFit,
        image: &[f32],
        tile: usize,
        mode: CorrectionMode,
        strength: f64,
    ) -> Vec<f32> {
        let (width, height, channels) = (fit.width, fit.height, fit.channels);
        let mut tiled = image.to_vec();
        for top in (0..height).step_by(tile) {
            for left in (0..width).step_by(tile) {
                let (w, h) = (tile.min(width - left), tile.min(height - top));
                let mut block = Vec::with_capacity(w * h * channels);
                for row in top..top + h {
                    let start = (row * width + left) * channels;
                    block.extend_from_slice(&image[start..start + w * channels]);
                }
                fit.correct_region_in_place_with_strength(
                    &mut block, left, top, w, h, mode, strength,
                )
                .unwrap();
                for (index, row) in (top..top + h).enumerate() {
                    let start = (row * width + left) * channels;
                    tiled[start..start + w * channels]
                        .copy_from_slice(&block[index * w * channels..(index + 1) * w * channels]);
                }
            }
        }
        tiled
    }

    #[test]
    fn an_image_corrected_in_tiles_equals_one_corrected_whole() {
        let (width, height) = (96, 72);
        for (channels, model) in [
            (
                1,
                ModelConfig::Polynomial {
                    degree: 2,
                    ridge: 0.0,
                },
            ),
            (
                3,
                ModelConfig::Polynomial {
                    degree: 1,
                    ridge: 0.0,
                },
            ),
            (
                1,
                ModelConfig::RadialBasis {
                    smoothing: 0.01,
                    max_control_points: 64,
                },
            ),
        ] {
            let image = plane(width, height, channels);
            let config = BackgroundConfig {
                model,
                sample_radius: Some(2),
                ..BackgroundConfig::default()
            };
            let wants_radial_basis = matches!(config.model, ModelConfig::RadialBasis { .. });
            let fit = fit_background(&image, width, height, channels, &config).unwrap();
            assert_eq!(
                matches!(fit.model, FittedModel::RadialBasis { .. }),
                wants_radial_basis
            );
            for (mode, strength) in [
                (CorrectionMode::Subtract, 1.0),
                (CorrectionMode::Subtract, 0.4),
                (CorrectionMode::Divide, 1.0),
            ] {
                let whole = fit.correct_with_strength(&image, mode, strength).unwrap();
                // 40 does not divide either side, so edge tiles are partial.
                let tiled = corrected_in_tiles(&fit, &image, 40, mode, strength);
                assert_eq!(
                    tiled.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    whole.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    "{channels} channel(s), {mode:?} at {strength}"
                );
            }
        }
    }

    /// A fit made by hand, with no samples behind it.
    fn bare_fit(
        width: usize,
        height: usize,
        model: FittedModel,
        reference: Vec<f64>,
    ) -> BackgroundFit {
        BackgroundFit {
            width,
            height,
            channels: reference.len(),
            model,
            reference,
            samples: Vec::new(),
            diagnostics: FitDiagnostics {
                candidate_samples: 0,
                accepted_samples: 0,
                rejected_noise: 0,
                rejected_residual: 0,
                rejection_iterations: 0,
                sample_radius: 1,
                protected_regions: 0,
                model_selection: None,
                reference_scale: None,
                matching: None,
            },
        }
    }

    #[test]
    fn odd_rectangles_with_non_finite_samples_equal_the_whole_image() {
        // Odd sizes and offsets reach the tail of a vectorized row.
        let (width, height, channels) = (53, 31, 2);
        let mut image = plane(width, height, channels);
        image[7] = f32::NAN;
        image[400] = f32::INFINITY;
        image[1201] = f32::NEG_INFINITY;
        let fit = bare_fit(
            width,
            height,
            FittedModel::Polynomial {
                degree: 2,
                coefficients: vec![
                    vec![0.3, 0.05, -0.02, 0.01, 0.004, -0.006],
                    vec![0.25, -0.03, 0.04, -0.008, 0.002, 0.005],
                ],
            },
            vec![0.3, 0.25],
        );
        for (mode, strength) in [
            (CorrectionMode::Subtract, 0.37),
            (CorrectionMode::Divide, 1.0),
            (CorrectionMode::Divide, 0.37),
        ] {
            let whole = fit.correct_with_strength(&image, mode, strength).unwrap();
            for (x, y, w, h) in [(0, 0, 1, 1), (3, 0, 7, 5), (17, 9, 13, 11), (46, 28, 7, 3)] {
                let mut block = Vec::new();
                let mut expected = Vec::new();
                for row in y..y + h {
                    let start = (row * width + x) * channels;
                    block.extend_from_slice(&image[start..start + w * channels]);
                    expected.extend_from_slice(&whole[start..start + w * channels]);
                }
                fit.correct_region_in_place_with_strength(&mut block, x, y, w, h, mode, strength)
                    .unwrap();
                assert_eq!(
                    block.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    expected.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    "{mode:?} at {strength}, rectangle ({x}, {y}, {w}, {h})"
                );
            }
        }
    }

    #[test]
    fn divide_checks_the_divisor_inside_the_rectangle_only() {
        // The model falls through zero near the right edge.
        let fit = bare_fit(
            64,
            16,
            FittedModel::Polynomial {
                degree: 1,
                coefficients: vec![vec![1.0, -1.2, 0.0]],
            },
            vec![2.9],
        );
        let mode = CorrectionMode::Divide;
        let Err(Error::InvalidDivisor {
            x: bad,
            y: 0,
            channel: 0,
        }) = fit.correct(&vec![1.0; 64 * 16], mode)
        else {
            panic!("the whole image must be refused");
        };
        assert!(bad >= 32, "the bad divisor is at column {bad}");

        // A rectangle left of the bad columns is corrected.
        let mut left = vec![1.0; 32 * 16];
        fit.correct_region_in_place_with_strength(&mut left, 0, 0, 32, 16, mode, 1.0)
            .unwrap();
        assert!(left.iter().all(|value| *value != 1.0));

        // One that reaches them is refused, with the pixel's place in the
        // whole image, and is left unchanged.
        let (x, y) = (bad - 2, 3);
        let mut reaching = vec![1.0; 8 * 4];
        assert_eq!(
            fit.correct_region_in_place_with_strength(&mut reaching, x, y, 8, 4, mode, 1.0),
            Err(Error::InvalidDivisor {
                x: bad,
                y,
                channel: 0
            })
        );
        assert_eq!(reaching, vec![1.0; 8 * 4]);
    }

    #[test]
    fn a_rectangle_correction_refuses_what_does_not_fit() {
        let (width, height) = (64, 48);
        let image = plane(width, height, 1);
        let fit = fit_background(&image, width, height, 1, &BackgroundConfig::default()).unwrap();
        let mode = CorrectionMode::Subtract;
        // Past the right edge, past the bottom, and an overflowing corner.
        for (x, y, w, h) in [(60, 0, 8, 4), (0, 46, 4, 4), (usize::MAX, 0, 2, 2)] {
            let mut block = vec![0.0; w * h];
            assert!(matches!(
                fit.correct_region_in_place_with_strength(&mut block, x, y, w, h, mode, 1.0),
                Err(Error::InvalidImage(_))
            ));
        }
        // A buffer of the wrong length.
        let mut block = vec![0.0; 15];
        assert!(matches!(
            fit.correct_region_in_place_with_strength(&mut block, 0, 0, 4, 4, mode, 1.0),
            Err(Error::InvalidImage(_))
        ));
        let mut block = vec![0.0; 16];
        assert_eq!(
            fit.correct_region_in_place_with_strength(&mut block, 0, 0, 4, 4, mode, 1.5),
            Err(Error::InvalidStrength(1.5))
        );
        // An empty rectangle changes nothing and is not an error.
        fit.correct_region_in_place_with_strength(&mut [], 10, 10, 0, 0, mode, 1.0)
            .unwrap();
    }

    #[test]
    fn configuration_and_fit_round_trip_through_json() {
        let config = BackgroundConfig::default();
        let json = serde_json::to_string(&config).unwrap();
        assert_eq!(
            serde_json::from_str::<BackgroundConfig>(&json).unwrap(),
            config
        );
        let image = plane(64, 48, 1);
        let fit = fit_background(&image, 64, 48, 1, &config).unwrap();
        let json = serde_json::to_string(&fit).unwrap();
        let decoded = serde_json::from_str::<BackgroundFit>(&json).unwrap();
        assert_eq!(decoded.width, fit.width);
        assert_eq!(decoded.height, fit.height);
        assert_eq!(decoded.channels, fit.channels);
        assert_eq!(decoded.samples, fit.samples);
        assert_eq!(decoded.diagnostics, fit.diagnostics);
        assert!((decoded.reference[0] - fit.reference[0]).abs() < 1.0e-15);
        let (
            FittedModel::Polynomial { coefficients, .. },
            FittedModel::Polynomial {
                coefficients: expected,
                ..
            },
        ) = (&decoded.model, &fit.model)
        else {
            panic!("default background model should remain polynomial");
        };
        assert!(
            coefficients[0]
                .iter()
                .zip(&expected[0])
                .all(|(actual, expected)| (*actual - *expected).abs() < 1.0e-15)
        );
    }

    /// The model at one pixel, as rendering and correction evaluated it
    /// before they worked a row at a time.
    fn value_per_pixel(fit: &BackgroundFit, x: usize, y: usize, channel: usize) -> f64 {
        let x = normalized_coordinate(x, fit.width);
        let y = normalized_coordinate(y, fit.height);
        evaluate_model_normalized(&fit.model, x, y, channel)
    }

    /// `render_model` evaluating the model per sample, as it did before.
    fn render_per_pixel(fit: &BackgroundFit) -> Vec<f32> {
        let mut output = vec![0.0; fit.width * fit.height * fit.channels];
        for (y, row) in output.chunks_mut(fit.width * fit.channels).enumerate() {
            for x in 0..fit.width {
                for channel in 0..fit.channels {
                    row[x * fit.channels + channel] = value_per_pixel(fit, x, y, channel) as f32;
                }
            }
        }
        output
    }

    /// `correct_in_place_with_strength` evaluating the model per sample, as
    /// it did before.
    fn correct_per_pixel(
        fit: &BackgroundFit,
        data: &mut [f32],
        mode: CorrectionMode,
        strength: f64,
    ) -> Result<()> {
        if strength == 0.0 {
            return Ok(());
        }
        if mode == CorrectionMode::Divide {
            for (channel, reference) in fit.reference.iter().copied().enumerate() {
                if !reference.is_finite() || reference.abs() <= 1.0e-12 {
                    return Err(Error::InvalidReference { channel });
                }
            }
            for pixel in 0..fit.width * fit.height {
                let (x, y) = (pixel % fit.width, pixel / fit.width);
                for channel in 0..fit.channels {
                    let background = value_per_pixel(fit, x, y, channel);
                    let reference = fit.reference[channel];
                    let floor = reference.abs().mul_add(1.0e-9, 1.0e-12);
                    if !background.is_finite()
                        || background.abs() <= floor
                        || background.is_sign_positive() != reference.is_sign_positive()
                    {
                        return Err(Error::InvalidDivisor { x, y, channel });
                    }
                }
            }
        }
        for (y, row) in data.chunks_mut(fit.width * fit.channels).enumerate() {
            for x in 0..fit.width {
                for channel in 0..fit.channels {
                    let value = &mut row[x * fit.channels + channel];
                    if !value.is_finite() {
                        continue;
                    }
                    let background = value_per_pixel(fit, x, y, channel);
                    let reference = fit.reference[channel];
                    *value = match mode {
                        CorrectionMode::Subtract => {
                            (f64::from(*value) - strength * (background - reference)) as f32
                        }
                        CorrectionMode::Divide => {
                            let full_factor = reference / background;
                            (f64::from(*value) * strength.mul_add(full_factor - 1.0, 1.0)) as f32
                        }
                    };
                }
            }
        }
        Ok(())
    }

    /// Deterministic values in `[-1, 1)`.
    fn uniform(state: &mut u64) -> f64 {
        *state ^= *state << 13;
        *state ^= *state >> 7;
        *state ^= *state << 17;
        (*state >> 11) as f64 / (1_u64 << 52) as f64 - 1.0
    }

    /// Polynomials of every degree and radial-basis surfaces with random
    /// terms around a positive level, so every one is also a valid divisor.
    fn random_models(
        state: &mut u64,
        width: usize,
        height: usize,
        channels: usize,
    ) -> Vec<FittedModel> {
        let mut models = (0..=4_u8)
            .map(|degree| FittedModel::Polynomial {
                degree,
                coefficients: (0..channels)
                    .map(|_| {
                        (0..basis_len(degree))
                            .map(|term| {
                                let level = if term == 0 { 3.0 } else { 0.0 };
                                level + 0.1 * uniform(state)
                            })
                            .collect()
                    })
                    .collect(),
            })
            .collect::<Vec<_>>();
        for count in [4, 9] {
            // One center sits exactly on a pixel, where the kernel is zero.
            let mut centers = vec![[
                normalized_coordinate(width / 2, width),
                normalized_coordinate(height / 2, height),
            ]];
            centers.extend((1..count).map(|_| [1.2 * uniform(state), 1.2 * uniform(state)]));
            let coefficients = (0..channels)
                .map(|_| {
                    let mut weights = (0..count)
                        .map(|_| 0.01 * uniform(state))
                        .collect::<Vec<_>>();
                    weights.extend([
                        3.0 + 0.1 * uniform(state),
                        0.1 * uniform(state),
                        0.1 * uniform(state),
                    ]);
                    weights
                })
                .collect();
            models.push(FittedModel::RadialBasis {
                smoothing: 0.01,
                centers,
                coefficients,
            });
        }
        // Grids of one node, one line of nodes and more, coarser and finer
        // than the image.
        for (columns, rows) in [(1, 1), (1, 3), (4, 1), (3, 2), (9, 7)] {
            models.push(FittedModel::Grid {
                columns,
                rows,
                values: (0..channels)
                    .map(|_| {
                        (0..columns * rows)
                            .map(|_| 3.0 + 0.1 * uniform(state))
                            .collect()
                    })
                    .collect(),
            });
        }
        models
    }

    #[test]
    fn a_grid_of_a_plane_is_that_plane_to_the_image_edge() {
        let (width, height, columns, rows) = (40, 30, 5, 4);
        let plane = |x: f64, y: f64| 2.0 + 0.3 * x - 0.2 * y;
        let fit = BackgroundFit {
            width,
            height,
            channels: 1,
            model: FittedModel::Grid {
                columns,
                rows,
                values: vec![
                    (0..columns * rows)
                        .map(|node| {
                            plane(
                                2.0 * ((node % columns) as f64 + 0.5) / columns as f64 - 1.0,
                                2.0 * ((node / columns) as f64 + 0.5) / rows as f64 - 1.0,
                            )
                        })
                        .collect(),
                ],
            },
            reference: vec![2.0],
            samples: Vec::new(),
            diagnostics: FitDiagnostics {
                candidate_samples: 0,
                accepted_samples: 0,
                rejected_noise: 0,
                rejected_residual: 0,
                rejection_iterations: 0,
                sample_radius: 1,
                protected_regions: 0,
                model_selection: None,
                reference_scale: None,
                matching: None,
            },
        };
        for (x, y) in [(0, 0), (39, 0), (0, 29), (39, 29), (17, 11)] {
            let expected = plane(
                normalized_coordinate(x, width),
                normalized_coordinate(y, height),
            );
            let got = fit.value_at(x, y, 0).unwrap();
            assert!(
                (got - expected).abs() < 1.0e-12,
                "({x}, {y}): {got} {expected}"
            );
        }
    }

    #[test]
    fn row_evaluation_matches_the_per_pixel_model_bit_for_bit() {
        let mut state = 0x2545_f491_4f6c_dd1d_u64;
        for (width, height) in [(1, 1), (1, 4), (5, 1), (7, 3), (33, 6)] {
            for channels in [1, 3] {
                for model in random_models(&mut state, width, height, channels) {
                    let fit = BackgroundFit {
                        width,
                        height,
                        channels,
                        model,
                        reference: (0..channels)
                            .map(|channel| 2.9 + 0.1 * channel as f64)
                            .collect(),
                        samples: Vec::new(),
                        diagnostics: FitDiagnostics {
                            candidate_samples: 0,
                            accepted_samples: 0,
                            rejected_noise: 0,
                            rejected_residual: 0,
                            rejection_iterations: 0,
                            sample_radius: 1,
                            protected_regions: 0,
                            model_selection: None,
                            reference_scale: None,
                            matching: None,
                        },
                    };
                    fit.validate().unwrap();
                    let label = format!("{} {width}x{height}x{channels}", fit.model.family_name());
                    let rows = RowEvaluator::new(&fit);
                    let mut buffer = rows.buffer();
                    for y in 0..height {
                        let background = rows.row(y, &mut buffer);
                        for x in 0..width {
                            for channel in 0..channels {
                                let expected = value_per_pixel(&fit, x, y, channel);
                                let got = background[channel * width + x];
                                assert_eq!(
                                    got.to_bits(),
                                    expected.to_bits(),
                                    "{label} at ({x}, {y}, {channel})"
                                );
                            }
                        }
                    }
                    let rendered = fit.render_model().unwrap();
                    let expected = render_per_pixel(&fit);
                    assert!(
                        rendered
                            .iter()
                            .zip(&expected)
                            .all(|(a, b)| a.to_bits() == b.to_bits()),
                        "{label} render"
                    );
                    let data = (0..width * height * channels)
                        .map(|index| match index % 7 {
                            3 => f32::NAN,
                            5 if index % 2 == 0 => f32::INFINITY,
                            _ => (3.0 + uniform(&mut state)) as f32,
                        })
                        .collect::<Vec<_>>();
                    for mode in [CorrectionMode::Subtract, CorrectionMode::Divide] {
                        for strength in [1.0, 0.37] {
                            let mut got = data.clone();
                            fit.correct_in_place_with_strength(&mut got, mode, strength)
                                .unwrap();
                            let mut expected = data.clone();
                            correct_per_pixel(&fit, &mut expected, mode, strength).unwrap();
                            for (index, (a, b)) in got.iter().zip(&expected).enumerate() {
                                assert_eq!(
                                    a.to_bits(),
                                    b.to_bits(),
                                    "{label} {mode:?} {strength} sample {index}"
                                );
                            }
                        }
                    }
                }
            }
        }
    }
}
