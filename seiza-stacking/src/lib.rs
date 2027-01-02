//! Linear calibration, local registration, normalization, and incremental
//! image stacking for astrophotography.
//!
//! # Threads
//!
//! Each call does its parallel work in the Rayon pool of the thread that
//! makes it, or in the global pool when that thread belongs to none. To
//! hold stacking to a number of cores, build a pool that size and make the
//! calls inside it:
//!
//! ```no_run
//! # fn main() -> seiza_stacking::Result<()> {
//! use seiza_stacking::{LiveStacker, StackOptions};
//!
//! let pool = rayon::ThreadPoolBuilder::new().num_threads(2).build().unwrap();
//! let mut stacker = pool.install(|| {
//!     LiveStacker::open_fits("light-1.fits", None, None, None, None, StackOptions::default())
//! })?;
//! pool.install(|| stacker.push_fits("light-2.fits"))?;
//! # Ok(()) }
//! ```
//!
//! A [`LiveStacker`] keeps no threads between calls, so wrap each call that
//! does work, not only the first. A caller that never installs a pool can
//! size the global one with the `RAYON_NUM_THREADS` environment variable.
//!
//! Some calls work ahead: [`LiveStacker::push_fits_pipelined`] prepares
//! several frames at once, and reintegration prepares the next frames and
//! reads the next bands while it integrates this one, and drizzles a frame
//! behind. Called from a thread in no pool, threads of the call's own do
//! that work, so its serial parts overlap the parallel work, and its Rayon
//! work goes to the global pool. Called inside a pool, the work runs as
//! tasks in that pool, which bounds it; helper threads only read the files
//! it will open. [`LiveStacker::push_fits_pipelined_with_pool`] reads and
//! decodes frames on threads of its own and prepares them in the pool it is
//! given; call it from outside that pool.
//!
//! A few threads only read or wait, and run no Rayon work:
//! [`build_master_from_fits`] reads the next frame on one while it combines
//! this one, and [`RcAstroCli`] reads an external program's output on two.
//! That program picks its own threads.

mod acquisition;
mod affine_resample;
mod batch;
mod binning;
mod calibration;
mod comet;
pub use comet::{CometFrame, CometPosition, CometTrack, ObservingSite, locate_nucleus};
pub mod calibration_files;
pub use calibration_files::FileCalibration;
mod calibration_plan;
mod context;
mod continuum;
mod cosmetic;
mod experimental_flat;
pub use experimental_flat::{ExperimentalFlatPreprocessingOptions, preprocess_flat_spatial};
mod defects;
mod drizzle;
#[cfg(feature = "test-support")]
#[doc(hidden)]
pub mod test_support {
    /// The frames, requests, and answers shared by the drizzle binding tests.
    pub const DRIZZLE_EVALUATION_FIXTURE: &str =
        include_str!("../tests/fixtures/drizzle_evaluation/fixture.json");
}
mod emission;
mod emission_flux;
mod exchange;
mod expand;
mod external;
mod fits;
mod fusion;
mod image;
mod lens;
pub use lens::{ExpandedLens, LensResidualCell};
mod ensemble;
#[cfg(feature = "gpu")]
mod gpu;
mod gpu_options;
mod linear_match;
mod mapping;
mod master;
mod normalization;
mod orientation;
mod overscan;
mod paths;
pub use ensemble::{
    ApertureBand, ApertureMatch, ApertureMatchOptions, ApertureStandard, DifferentialPhotometry,
    EnsembleCalibration, EnsembleMagnitude, EnsembleStar, MagnitudeChange, PhotometricRole,
    PhotometricZeroPoint, PhotometryError, PlacedAperture, calibrate_apertures,
    differential_apertures, place_dr4_apertures,
};
mod photometry;
mod pipeline;
mod pixinsight;
mod recycle;
mod reference;
mod registration;
mod replay;
mod report;
mod reproject;
pub use report::{
    PostStackReport, StackReportChannel, StackReportContext, StackReportFrame, StackReportMap,
    StackReportSamples, drizzle_report, stack_report,
};
mod residual_flat;
mod saturation;
pub use saturation::{SaturationLevel, SaturationSource, saturation_level};
mod selection;
mod sessions;
pub use sessions::FileCalibrationSession;
mod snr;
mod stack;
mod tasks;

pub use acquisition::Acquisition;
pub use affine_resample::{AffineResampling, resample_affine};
pub use batch::{
    BatchFrameDiagnostics, BatchStackOptions, BatchStackPass, BatchStackResult,
    integrate_registered_frames, integrate_registered_frames_banded,
};
pub use calibration::{
    CalibrationDiagnostics, CalibrationIssue, CalibrationMasters, MasterDark, MasterFlat,
};
pub use calibration_plan::{
    CalibrationExclusion, CalibrationExclusionReason, CalibrationPlan, CalibrationPlanKind,
    CalibrationPlanRequest, CalibrationRecord, FrameProbe, plan_calibration, probe_frame,
};
pub use continuum::{
    ContinuumClippingOrigin, ContinuumDiagnostics, ContinuumFitOptions, ContinuumFitOutcome,
    ContinuumOrigin, ContinuumPhotometry, ContinuumPhotometryOptions, ContinuumPixelValidation,
    ContinuumPlan, ContinuumPsfMatch, ContinuumPsfOptions, ContinuumSkipReason, ContinuumSource,
    ContinuumSources, ContinuumStar, ContinuumStarDiagnostic, ContinuumTarget, ContinuumTransfer,
    fit_continuum, measure_and_fit_continuum, measure_and_fit_continuum_masked, subtract_continuum,
};
pub use cosmetic::{ImpulseFilterOptions, suppress_impulses};
pub use defects::{DefectDetectionOptions, DefectMap, detect_defects, detect_session_defects};
pub use drizzle::{
    BAYER_DROP_SHRINK, DRIZZLE_PHASE_BINS, DrizzleCandidateCoverage, DrizzleCandidateResult,
    DrizzleChannelCoverage, DrizzleChannelPhases, DrizzleEvaluation, DrizzleEvaluationMemory,
    DrizzleEvaluationPlan, DrizzleEvaluationReport, DrizzleFrameMeasure, DrizzleGeometry,
    DrizzleGeometryOptions, DrizzleKernel, DrizzleOptions, DrizzleRegionGeometry, DrizzleResult,
    DrizzleSource, DrizzleSourceFrame, DrizzleUnsupported, MAX_DRIZZLE_SCALE,
    MONOCHROME_DROP_SHRINK, analyze_drizzle_geometry, estimate_drizzle_evaluation_memory,
    evaluate_drizzle_candidates, integrate_and_drizzle_registered_frames_banded,
};
pub use emission::{
    EmissionBlendLine, EmissionBlendOptions, EmissionNegativePolicy, add_rgb_contribution,
    blend_display_structure, blend_emission_rgb, reduce_green_excess,
};
pub use emission_flux::{EmissionFluxCalibration, EmissionFluxReport, solve_emission_flux};
pub use external::{
    ExternalParameterKind, ExternalParameterValue, ExternalToolParameter, ExternalToolRequest,
    ExternalToolRun, ExternalToolSchema, ProcessedStackImage, RC_ASTRO_TOOLS, RcAstroCli,
};
pub use fits::{
    FitsFrame, FrameCalibrationState, FrameMetadata, FrameSourceRole, cropped_reference_headers,
    drizzle_reference_headers, rescaled_reference_headers, write_drizzle_fits_f32, write_fits_f32,
    write_linear_image_fits_f32, write_master_fits_f32, write_processed_image_fits_f32,
    write_stack_export_fits_f32,
};
pub use fusion::{
    Fusion, FusionError, FusionInput, FusionInputReport, FusionOptions, FusionPrepareOptions,
    FusionPsf, FusionReport, FusionWarning, FusionWarningKind, NoiseSpectrum, fuse,
};
pub use gpu_options::GpuOptions;
pub use image::{BayerLayout, Demosaic, LinearImage};
pub use linear_match::{ChannelMatch, LinearMatchError, LinearMatchOptions, match_linear};
pub use mapping::RegisteredFrameMapping;
pub use master::{
    DarkLevel, DarkLevelScreening, FlatStarMaskingOptions, FlatStarMaskingStatistics,
    MasterBuildOptions, MasterBuildProgress, MasterBuildStage, MasterFrame, MasterFrameKind,
    MasterInputStatistics, MasterProgress, MasterRejectionMethod, MasterRejectionOptions,
    build_master_from_fits, build_master_from_fits_with_scratch, screen_dark_levels,
};
pub use normalization::{NormalizationMap, NormalizationMode};
pub use orientation::{SKY_ORIENTATION_NAME, SKY_ORIENTATION_VERSION, SkyOrientationPlan};
pub use overscan::{Overscan, OverscanCorrection, OverscanLevel, SensorRegion};
pub use paths::{path_identity, paths_refer_to_same_file};
pub use photometry::{
    ApertureFlags, ApertureGeometry, ApertureMaps, ApertureMeasurement, AperturePhotometry,
    AperturePhotometryOptions, AperturePixel, aperture_photometry,
};
pub use pipeline::{
    Continue, MAXIMUM_WORKERS, PipelineExecution, PipelineOptions, PipelineReport, PipelineTimings,
    PoolPipelineMemory, PoolPipelineReport,
};
pub use pixinsight::{
    MlDenoiseLocalSupport, MlDenoiseModel, MlDenoiseOptions, MlDenoisePrecision, MlDenoiseRun,
    MlDenoised, PixInsight,
};
pub use reference::{
    ReferenceScore, SHAPED_STARS_MINIMUM, choose_reference, mosaic_order, rank_references,
    reference_score,
};
pub use registration::{
    AffineTransform, Interpolation, PolynomialWarp, ReferenceRegion, Registrar, RegistrationModel,
    RegistrationOptions, RegistrationResult, SimilarityTransform, resample_region_photosites,
    resample_region_photosites_with_gpu, resample_region_to_reference,
    resample_region_to_reference_affine, resample_region_to_reference_affine_with_gpu,
    resample_region_to_reference_with, resample_region_to_reference_with_gpu,
    resample_region_warped, resample_region_warped_with_gpu, resample_to_reference,
    resample_to_reference_affine, resample_to_reference_affine_with_gpu,
    resample_to_reference_with_gpu,
};
pub use reproject::{MAX_SUPERSAMPLING, ReprojectOptions, Reprojection, reproject};
pub use residual_flat::{
    RESIDUAL_FLAT_ALGORITHM_VERSION, ResidualFlatBuild, ResidualFlatDiagnostics,
    ResidualFlatOptions, ResidualFlatPatch, build_residual_flat_patch,
};
/// Defined in `seiza`, so a solve and a stack take the same signal.
pub use seiza::CancelSignal;
pub use selection::{
    FrameRejection, FrameRejectionKind, FrameSelection, FrameSelectionOptions, select_frames,
};
pub use snr::{
    SIGNAL_FRACTION, SnrSample, checkpoint_depths, frame_noise, measure_depth, noise_at_scale,
};
pub use stack::{
    CanvasChannel, CfaIntegration, DeltaSigmaOptions, FrameAcceptanceCriteria, FrameDiagnostics,
    FrameDisposition, FrameInputMode, FrameRejectionReason, FrameWeighting, FullResolutionStack,
    LiveStacker, RejectionMode, StackExportSnapshot, StackOptions, StackSnapshot, StackView,
};

use std::path::PathBuf;

/// The package version of the stacking algorithms used by this build.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

/// The version of the map that puts an image on the 0 to 1 external tools
/// work on and takes their result back: [`RcAstroCli::process_image`] and
/// [`PixInsight::ml_denoise_image`]. A change to the map changes their
/// results for the same input, tool and options, so a host caching those
/// results keys on it. Version 4 keeps an image on 0 to 1 when no sample
/// lies below -1 and at most one in a thousand above 1, so a normalized
/// stack whose star cores overshoot a little is no longer taken for a camera
/// frame and divided by 65535; the cores go out at 1. Version 3 keeps
/// samples far below the sky, such as a
/// stack's resampling ringing beside a saturated star, out of the map as it
/// keeps samples that are not finite, so a few of them no longer lift the
/// whole image up the range. Version 2 maps from 65535 or the image's span,
/// whichever is larger, and keeps samples that are not finite; version 1,
/// before it was named, divided by the span alone.
pub const EXTERNAL_EXCHANGE_VERSION: u32 = 4;

/// The `seiza-stacking` crate version whose output this build reproduces.
///
/// It is a version of this crate, not a Seiza release: "0.40.0" is
/// seiza-stacking 0.40.0, which shipped in Seiza 0.37.0.
///
/// A caller that caches stacks, masters or stack checkpoints should key them
/// on this, not [`VERSION`], so that a release which changes no output leaves
/// those caches valid. A change that alters what stacking, master building
/// or registration produces for the same inputs and options, in any mode and
/// not only the defaults, sets it to this crate's next minor version, whether
/// the change is in this crate or in a crate it calls. A new option whose
/// default leaves the output alone does not move it. Color composition,
/// color calibration and star layers are in `seiza-compose`, whose own
/// `OUTPUT_VERSION` covers them. `tests/output_version.rs` fails when its
/// fixtures' output changes, and `AGENTS.md` gives the steps.
///
/// One known difference: on an expanded canvas with a lens or quadratic
/// model, seiza-stacking 0.42.0 leaves out the samples a strong distortion
/// folds back onto the frame far beyond it, which 0.40.0 sampled (#307). The
/// value stayed at "0.40.0" because no cache keyed on it predates 0.42.0,
/// the first release to export it.
pub const OUTPUT_VERSION: &str = "0.87.0";

/// Anything that can go wrong while calibrating, registering, normalizing, or
/// stacking frames.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum Error {
    /// Image dimensions, channel count, or sample buffer are inconsistent.
    #[error("invalid image: {0}")]
    InvalidImage(String),
    /// A calibration master or its metadata could not be applied.
    #[error("calibration error: {0}")]
    Calibration(String),
    /// A master flat matches the light in everything but its rotator angle.
    /// When the flats recorded a placeholder rather than a reading (N.I.N.A.
    /// writes 0 when it has no rotator reading), comparing the lights at
    /// [`LightRotation::Unknown`](seiza_calibration::LightRotation::Unknown)
    /// accepts the flat. The message reads as a [`Self::Calibration`] one.
    #[error("calibration error: {0}")]
    FlatRotation(String),
    /// Per-input flat masking could not be evaluated safely.
    #[error("flat star masking failed: {0}")]
    FlatStarMasking(String),
    /// At least one output sample lacks the requested retained input coverage.
    #[error(
        "flat master has insufficient coverage: {insufficient_samples} samples have fewer than {required_clean_samples} unmasked retained inputs (observed range {minimum_clean_samples}..{maximum_clean_samples}, {masked_samples} masked input samples); capture more sky flats with greater star motion or use a different flat set; masked samples were not used to fill gaps"
    )]
    InsufficientFlatCoverage {
        insufficient_samples: u64,
        required_clean_samples: usize,
        minimum_clean_samples: usize,
        maximum_clean_samples: usize,
        masked_samples: u64,
    },
    /// No star match reached the registration thresholds.
    #[error("registration failed: {0}")]
    Registration(String),
    /// A solved image could not be placed on the requested celestial grid.
    #[error("sky orientation failed: {0}")]
    Orientation(String),
    /// Background matching between reference and source failed.
    #[error("normalization failed: {0}")]
    Normalization(String),
    /// A frame could not be integrated into the stack.
    #[error("stacking error: {0}")]
    Stack(String),
    /// A frame chosen for reintegration is not one the stack admitted: it
    /// was never pushed, or was turned away.
    #[error("{} is not an admitted frame of this stack", path.display())]
    NotAdmitted {
        /// The source path that matched no admitted frame.
        path: PathBuf,
    },
    /// The caller asked for the work to stop through a [`CancelSignal`].
    #[error("cancelled by the caller")]
    Cancelled,
    /// Reading a resumable live-stack context failed.
    #[error("failed to read stack context {}: {message}", path.display())]
    StackContextRead {
        /// Context path that could not be read.
        path: PathBuf,
        /// Decode, validation, or I/O failure.
        message: String,
    },
    /// Writing a resumable live-stack context failed.
    #[error("failed to write stack context {}: {message}", path.display())]
    StackContextWrite {
        /// Context path that could not be written.
        path: PathBuf,
        /// Serialization or I/O failure.
        message: String,
    },
    /// Color composition inputs or options were rejected.
    #[error("color composition error: {0}")]
    Color(String),
    /// Aperture photometry's image, geometry, maps or positions were rejected.
    #[error("aperture photometry error: {0}")]
    Photometry(String),
    /// Reading a FITS frame from disk failed.
    #[error("failed to read FITS frame {}: {source}", path.display())]
    FitsRead {
        /// Path that could not be read.
        path: PathBuf,
        /// Underlying FITS decode error.
        #[source]
        source: seiza_fits::FitsError,
    },
    /// Reading an XISF frame from disk failed.
    #[error("failed to read XISF frame {}: {source}", path.display())]
    XisfRead {
        /// Path that could not be read.
        path: PathBuf,
        /// Underlying XISF decode error.
        #[source]
        source: seiza_xisf::XisfError,
    },
    /// Writing a FITS frame to disk failed.
    #[error("failed to write FITS frame {}: {source}", path.display())]
    FitsWrite {
        /// Path that could not be written.
        path: PathBuf,
        /// Underlying FITS encode error.
        #[source]
        source: seiza_fits::FitsError,
    },
    /// Writing an XISF frame to disk failed.
    #[error("failed to write XISF frame {}: {source}", path.display())]
    XisfWrite {
        /// Path that could not be written.
        path: PathBuf,
        /// Underlying XISF encode error.
        #[source]
        source: seiza_xisf::XisfError,
    },
    /// An external image-processing tool failed or refused to run.
    #[error("external tool {tool}: {message}")]
    ExternalTool {
        /// The tool that failed, e.g. "sxt".
        tool: String,
        /// What went wrong.
        message: String,
    },
    /// A request for an external tool that Seiza turned down before starting
    /// it: an option outside the tool's range, or a model that cannot
    /// process the image. Changing the request can make it run.
    #[error("{tool}: {message}")]
    ExternalToolRefused {
        /// The tool the request was for, e.g. "PixInsight MLDenoise".
        tool: String,
        /// What is wrong with the request.
        message: String,
    },
    /// A drizzle evaluation or geometry analysis was estimated to need more
    /// memory than its plan's budget. Nothing was loaded or allocated. Fewer
    /// candidates, smaller regions or a lower scale can make it fit.
    #[error(
        "drizzle evaluation needs an estimated {} bytes, over its budget of {budget_bytes} bytes",
        estimate.peak_bytes
    )]
    DrizzleMemoryBudget {
        /// What the call would hold. For a geometry analysis `peak_bytes` is the
        /// analysis's own need and the integration's fields are 0.
        estimate: DrizzleEvaluationMemory,
        /// The plan's [`DrizzleEvaluationPlan::memory_budget_bytes`].
        budget_bytes: u64,
    },
    /// A drizzle evaluation or geometry analysis was asked for something Seiza
    /// does not do. Nothing was loaded.
    #[error("unsupported drizzle request: {0}")]
    DrizzleUnsupported(DrizzleUnsupported),
}

/// Result specialized to this crate's [`Error`].
pub type Result<T> = std::result::Result<T, Error>;

mod flat_stability;
pub use flat_stability::{
    FLAT_STABILITY_VERSION, FlatSetStability, FlatStabilityBayer, FlatStabilityFileRequest,
    FlatStabilityImageMetadata, FlatStabilityImageOptions, FlatStabilityInput,
    measure_flat_stability, measure_flat_stability_files, measure_flat_stability_images,
    measure_flat_stability_with_overscan,
};
