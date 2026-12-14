use crate::preview::{PreviewTransfer, write_preview};
use crate::provenance::{
    ReportFileIdentity as FileIdentity, validate_output_paths, validate_path_roles,
    write_json_atomic,
};
use anyhow::{Context, Result};
use clap::{Args, ValueEnum};
use rayon::prelude::*;
use seiza_stacking::{
    CalibrationMasters, DeltaSigmaOptions, FitsFrame, FrameAcceptanceCriteria, FrameDisposition,
    NormalizationMode, RegistrationOptions, RejectionMode, StackOptions,
};
use seiza_stacking::{Continue, PipelineOptions};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::PathBuf;

#[derive(Clone, Copy, ValueEnum)]
enum ReportLevel {
    None,
    Cheap,
    Rich,
}
impl ReportLevel {
    fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Cheap => "cheap",
            Self::Rich => "rich",
        }
    }
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum NormalizationArg {
    None,
    Global,
    Local,
    /// The global gain, with local background offsets that remove the
    /// seams frames' edges leave where their sky gradients differ
    LocalBackground,
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum RejectionArg {
    None,
    DeltaSigma,
}

#[derive(Clone, Copy, ValueEnum)]
enum RegistrationModelArg {
    Similarity,
    Affine,
    Quadratic,
}

#[derive(Clone, Copy, ValueEnum)]
enum ReferenceArg {
    Auto,
    First,
    /// Auto-select an anchor and expand to include all connected panels
    Expand,
}

#[derive(Clone, Copy, ValueEnum)]
enum WeightingArg {
    Equal,
    InverseNoise,
}

#[derive(Clone, Copy, ValueEnum)]
enum DemosaicArg {
    Vng,
    Mhc,
    Bilinear,
}

#[derive(Clone, Copy, PartialEq, ValueEnum)]
enum DefectsArg {
    /// Only without --dark, whose master subtracts them
    Auto,
    /// Also with --dark, for the defects its master leaves
    On,
    Off,
}

#[derive(Clone, Copy, ValueEnum)]
enum InterpolationArg {
    Bilinear,
    Lanczos3,
}

#[derive(Args)]
// The flat-matching options apply to --flat and to the flats of
// --joint-canvas groups alike.
#[command(group(clap::ArgGroup::new("flats").args(["flat", "joint_canvas"]).multiple(true)))]
pub(crate) struct StackArgs {
    /// FITS or XISF light frames, in acquisition order; see --reference
    #[arg(required = true, num_args = 2..)]
    images: Vec<PathBuf>,
    /// Which light supplies normalization and noise weighting: the clearest
    /// and sharpest, or the first given. Also sets alignment unless
    /// --reference-image supplies a common grid. Expand anchors on the
    /// clearest light and grows the canvas to hold every connected,
    /// overlapping frame, as for a mosaic
    #[arg(long, value_enum, default_value = "auto")]
    reference: ReferenceArg,
    /// Common FITS or XISF alignment reference for channel
    /// stacks. Prepared without the lights' calibration masters; contributes
    /// no pixels unless also listed as a light. Works with --reintegrate
    #[arg(long)]
    reference_image: Option<PathBuf>,
    /// Reuse an expanded canvas saved with --save-canvas for another filter
    #[arg(long, conflicts_with = "reference_image")]
    reference_canvas: Option<PathBuf>,
    /// Plan a union with additional filter groups from a JSON file. Each group
    /// has paths and optional bias, dark, flat, darkExposureSeconds; paths are
    /// relative to the current directory. This command's lights remain the
    /// only integrated filter. Use --reference-canvas instead to reuse a grid
    #[arg(long, conflicts_with_all = ["reference_canvas", "reference_image"])]
    joint_canvas: Option<PathBuf>,
    /// Save the planned expanded canvas for subsequent per-filter runs
    #[arg(long)]
    save_canvas: Option<PathBuf>,
    /// Largest canvas --reference expand may grow, in millions of samples:
    /// pixels times color channels. A run peaks at about 40 bytes per sample
    /// [default: 256]
    #[arg(long)]
    max_canvas_megasamples: Option<usize>,
    /// Linear 32-bit floating-point FITS stack
    #[arg(short, long)]
    output: PathBuf,
    /// Optional display-stretched PNG; never used by stacking math
    #[arg(long)]
    preview: Option<PathBuf>,
    /// Also write, as a mono 32-bit FITS on the stack's grid, how much of each
    /// pixel came from frames whose raw pixels clipped at the sensor's
    /// saturation level, from 0 to 1, for `color-calibrate --clipped`, which
    /// renders those pixels neutral rather than tinted. The level comes from
    /// SATURATE or SATLEVEL, or the frames' integer encoding
    #[arg(long)]
    clipped: Option<PathBuf>,
    /// JSON completed-stack report; cheap by default, rich includes SHA-256 identities
    #[arg(long)]
    report: Option<PathBuf>,
    /// Self-contained post-stack HTML report (also collects admission provenance)
    #[arg(long)]
    report_html: Option<PathBuf>,
    /// Report detail: none (default without destinations), cheap (retained data),
    /// rich (extra source-analysis pass and SHA-256 checksums). Reporting never changes pixels.
    #[arg(long, value_enum)]
    report_level: Option<ReportLevel>,
    /// Per-light calibration for an ordinary or expanded stack. JSON with
    /// sessions and zero-based assignments in positional light order. Use
    /// --flat and --sky-flat-pedestal-adu for a single shared sky correction.
    #[arg(long, conflicts_with_all = ["bias", "dark", "flat", "dark_exposure_seconds", "reference_image", "reference_canvas", "joint_canvas", "light_rotation", "allow_flat_gain_offset_mismatch", "allow_flat_telescope_mismatch"])]
    calibration_sessions: Option<PathBuf>,
    /// Integrated master bias FITS or XISF
    #[arg(long)]
    bias: Option<PathBuf>,
    /// Integrated master dark FITS or XISF
    #[arg(long)]
    dark: Option<PathBuf>,
    /// Integrated master flat FITS or XISF in the light frame's raw sampling
    #[arg(long)]
    flat: Option<PathBuf>,
    /// Subtract detector sky illumination using --flat as a calibrated
    /// monochrome donor. Give the electronic pedestal remaining in each
    /// light in ADU (zero after bias or dark subtraction).
    #[arg(long, requires = "flat", conflicts_with_all = ["calibration_sessions", "joint_canvas", "reference_canvas"], value_name = "ADU")]
    sky_flat_pedestal_adu: Option<f32>,
    /// Allow a master flat with different gain or offset only when its
    /// calibration headers record DARKSUB=T. Other matching checks still apply
    #[arg(long, requires = "flats")]
    allow_flat_gain_offset_mismatch: bool,
    /// Allow a master flat whose recorded telescope name (TELESCOP)
    /// differs from the lights', as after the capture software's equipment
    /// profile was renamed. Use it only when the flat was shot through the
    /// same optics. Focal length, filter and rotator checks still apply
    #[arg(long, requires = "flats")]
    allow_flat_telescope_mismatch: bool,
    /// The rotator angle each light is compared at; a master flat must lie
    /// within 2 degrees of it. `recorded` (the default) uses the angle each
    /// light recorded. `unknown` skips the angle check, so a flat at any
    /// angle is accepted: use it only when the flats or the lights recorded
    /// a placeholder, such as N.I.N.A.'s 0, instead of a rotator reading.
    /// An angle in degrees compares every light at that one angle. Other
    /// flat checks still apply
    #[arg(
        long,
        requires = "flats",
        allow_negative_numbers = true,
        value_name = "recorded|unknown|DEGREES"
    )]
    light_rotation: Option<seiza_calibration::LightRotation>,
    /// Override master-dark exposure time in seconds
    #[arg(long, requires = "dark")]
    dark_exposure_seconds: Option<f64>,
    /// Learn the sensor's hot and dead pixels from up to 16 of the lights
    /// and repair them in every light before debayering and registration.
    /// A defect stays on its pixel while the sky moves, so the lights must
    /// be dithered or have drifted
    #[arg(long, value_enum, default_value = "auto")]
    defects: DefectsArg,
    /// Background normalization applied after registration [default:
    /// local-background, or global with --reference expand]
    #[arg(long, value_enum)]
    normalization: Option<NormalizationArg>,
    /// Tile size for --normalization local
    #[arg(long, default_value_t = 256)]
    local_tile_size: usize,
    /// Online sample-rejection estimator
    #[arg(long, value_enum, default_value = "delta-sigma")]
    rejection: RejectionArg,
    /// Low residual rejection threshold
    #[arg(long, default_value_t = 3.0)]
    sigma_low: f32,
    /// High residual rejection threshold
    #[arg(long, default_value_t = 3.0)]
    sigma_high: f32,
    /// Accepted observations before online rejection begins
    #[arg(long, default_value_t = 5)]
    rejection_warmup: u32,
    /// After stacking, read every admitted frame back and integrate them again
    /// with three-pass, leave-one-out rejection at --sigma-low and
    /// --sigma-high. This removes satellite trails and other transients from
    /// the reference and warm-up frames, which online rejection cannot
    /// revisit.
    #[arg(long)]
    reintegrate: bool,
    /// Match calibrated panels' backgrounds during expanded-canvas replay.
    /// Requires --reintegrate; leave off for uncorrected vignetting or unequal gains.
    #[arg(long, requires = "reintegrate")]
    match_mosaic_backgrounds: bool,
    /// Plan and push an expanded mosaic newest first by capture time,
    /// breaking ties by path. The newest light anchors the canvas.
    #[arg(long, conflicts_with = "select")]
    mosaic_newest_first: bool,
    /// Drizzle the stack onto a grid this many times finer than the
    /// reference (1 to 4), as PixInsight's DrizzleIntegration does after
    /// ImageIntegration: implies --reintegrate, whose rejection decides which
    /// pixels each frame drops. The output is the drizzled image, with the
    /// reference WCS scaled to it. Bayer frames drizzle their photosites,
    /// each into its own color, without demosaicing.
    #[arg(long, value_parser = clap::value_parser!(u32).range(1..=4))]
    drizzle: Option<u32>,
    /// Each drizzle drop's side as a fraction of a source pixel; smaller
    /// drops keep more detail and need more dithered frames to fill the
    /// grid. Defaults to WBPP's: 0.9 for monochrome frames, 1.0 for Bayer
    #[arg(long, requires = "drizzle")]
    drizzle_drop_shrink: Option<f32>,
    /// Where --reintegrate keeps each admitted frame's registered image,
    /// written as the frame is stacked and read back by each of its passes
    /// (about four bytes per output sample per frame); defaults to the
    /// output's directory
    #[arg(long)]
    scratch_directory: Option<PathBuf>,
    /// Integrate each Bayer frame's photosites without demosaicing: every
    /// registered pixel takes the nearest photosite in its own color, and
    /// the stack fills the colors in. Sharper colors when frames are
    /// dithered by several pixels; lower SNR when they barely move.
    /// Registration still uses the demosaiced frame
    #[arg(long)]
    bayer_drizzle: bool,
    /// How much each frame counts: equally, or by the inverse of its noise
    /// variance relative to the reference, so hazy frames count for less
    #[arg(long, value_enum, default_value = "inverse-noise")]
    weighting: WeightingArg,
    /// Turn away the lights that are outliers against the rest: too little
    /// starlight (cloud, haze), too few stars, stars too elongated (wind,
    /// guiding) or too spread out (focus, seeing). Weight each kept light by
    /// its noise and its stars' spread together, which gives faint stars
    /// the most signal to noise. Needs --reference auto and --weighting
    /// inverse-noise
    #[arg(long)]
    select: bool,
    /// How registration resamples each frame: bilinear, or Lanczos-3 clamped
    /// against ringing, which is sharper and slower
    #[arg(long, value_enum, default_value = "lanczos3")]
    interpolation: InterpolationArg,
    /// How Bayer frames are demosaiced: VNG preserves stars' color across
    /// their profile; MHC is sharper but rings around small stars; bilinear
    /// is fastest and softest
    #[arg(long, value_enum, default_value = "vng")]
    demosaic: DemosaicArg,
    /// Geometry fitted to each frame after the similarity match: similarity
    /// (shift, rotation, scale), affine, or quadratic, which follows lens
    /// distortion, for example after a meridian flip turns it against the
    /// sky. A frame with too few stars for its model keeps the similarity, as
    /// does the first frame of each panel under --reference expand
    #[arg(long, value_enum, default_value = "quadratic")]
    registration_model: RegistrationModelArg,
    /// Maximum registration residual for additive admission
    #[arg(long, default_value_t = 2.0)]
    max_registration_rms: f64,
    /// Largest rotation, in degrees from 0 to 180, a frame may lie from the
    /// reference or its meridian flip and still be admitted. 180 admits a
    /// camera turned to any angle between sessions; matching, residual and
    /// scale checks still guard against a false placement. --reference
    /// expand always admits any rotation [default: 10]
    #[arg(long, value_name = "DEGREES")]
    max_rotation: Option<f64>,
    /// Smallest normalization gain, anywhere in a frame's map, still
    /// admitted. A frame with twice the reference's exposure, or a wider
    /// filter, or a brighter sky, needs a gain well below one
    #[arg(
        long,
        default_value_t = FrameAcceptanceCriteria::default().minimum_normalization_gain
    )]
    min_normalization_gain: f32,
    /// Largest normalization gain, anywhere in a frame's map, still
    /// admitted
    #[arg(
        long,
        default_value_t = FrameAcceptanceCriteria::default().maximum_normalization_gain
    )]
    max_normalization_gain: f32,
    /// Pixel floor for maximum frame-to-reference drift
    #[arg(
        long,
        default_value_t = RegistrationOptions::DEFAULT_MAXIMUM_DRIFT_PIXELS
    )]
    max_registration_drift: f64,
    /// Fraction of the larger image dimension allowed for registration drift
    #[arg(
        long,
        default_value_t = RegistrationOptions::DEFAULT_MAXIMUM_DRIFT_FRACTION
    )]
    max_registration_drift_fraction: f64,
    /// Minimum fraction of samples overlapping the reference. With
    /// --reference expand, the fraction of the smaller footprint a frame must
    /// share with the canvas to join it; panels planned for 10% overlap land
    /// nearer 9% [default: 0.60, or 0.05 with --reference expand]
    #[arg(long)]
    min_overlap: Option<f32>,
    /// Frames read and prepared at once. By default this follows
    /// --pipeline-memory-mib and the threads RAYON_NUM_THREADS allows, or
    /// the machine's cores
    #[arg(long, value_parser = clap::value_parser!(usize))]
    workers: Option<usize>,
    /// Memory for frames prepared ahead of integration, and for the bands of
    /// rows of every frame --reintegrate reads back at once, in MiB
    #[arg(long, default_value_t = 4096)]
    pipeline_memory_mib: usize,
    #[command(flatten)]
    gpu: crate::common::GpuArgs,
    #[command(flatten)]
    comet: crate::comet::CometArgs,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct SessionManifest {
    sessions: Vec<seiza_stacking::FileCalibrationSession>,
    assignments: Vec<usize>,
}

#[derive(Serialize)]
struct CalibrationReport {
    #[serde(skip_serializing_if = "Option::is_none")]
    sessions_manifest: Option<FileIdentity>,
    bias: Option<FileIdentity>,
    dark: Option<FileIdentity>,
    flat: Option<FileIdentity>,
    #[serde(skip_serializing_if = "Option::is_none")]
    sky_flat_pedestal_adu: Option<f32>,
    dark_exposure_seconds: Option<f64>,
    /// The flat-matching options, present only when set, so other reports
    /// are unchanged.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    allow_flat_gain_offset_mismatch: bool,
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    allow_flat_telescope_mismatch: bool,
    #[serde(skip_serializing_if = "seiza_calibration::LightRotation::is_recorded")]
    light_rotation: seiza_calibration::LightRotation,
}

#[derive(Serialize)]
struct ConfigurationReport {
    /// Sensor defects learned from the lights and repaired in each, and the
    /// lights they were learned from; present only when --defects looked.
    #[serde(skip_serializing_if = "Option::is_none")]
    defect_pixels: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    defect_frames: Option<u32>,
    /// Present only for --reference expand, so other reports are unchanged.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    expanded_canvas: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    maximum_canvas_samples: Option<usize>,
    /// The lens distortion the expanded canvas was planned through, when its
    /// panels' overlaps measured one.
    #[serde(skip_serializing_if = "Option::is_none")]
    expanded_lens: Option<seiza_stacking::ExpandedLens>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    expansion_planning_notes: Vec<String>,
    registration_detection_sigma: f32,
    registration_maximum_stars: usize,
    registration_triangle_stars: usize,
    registration_descriptor_tolerance: f64,
    registration_scale_tolerance: f64,
    registration_match_tolerance_pixels: f64,
    registration_maximum_drift_floor_pixels: f64,
    registration_maximum_drift_fraction: f64,
    registration_effective_maximum_drift_pixels: f64,
    registration_minimum_matches: usize,
    registration_maximum_candidates: usize,
    normalization: &'static str,
    local_tile_size: usize,
    rejection: &'static str,
    sigma_low: f32,
    sigma_high: f32,
    rejection_warmup: u32,
    rejection_minimum_sigma: f32,
    reintegrate: bool,
    match_mosaic_backgrounds: bool,
    drizzle_scale: Option<u32>,
    drizzle_drop_shrink: Option<f32>,
    bayer_drizzle: bool,
    weighting: &'static str,
    interpolation: &'static str,
    demosaic: &'static str,
    registration_model: &'static str,
    maximum_registration_rms_pixels: f64,
    maximum_scale_deviation: f64,
    maximum_rotation_degrees: f64,
    minimum_overlap_fraction: f32,
    minimum_normalization_gain: f32,
    maximum_normalization_gain: f32,
    minimum_integrated_fraction: f32,
}

#[derive(Serialize)]
struct DiagnosticReport {
    matched_stars: usize,
    registration_rms_pixels: f64,
    registration_drift_pixels: f64,
    scale: f64,
    rotation_degrees: f64,
    translation_x: f64,
    translation_y: f64,
    normalization_mean_gain: f32,
    normalization_mean_offset: f32,
    overlap_fraction: f32,
    integrated_fraction: f32,
    accepted_samples: usize,
    rejected_samples: usize,
    /// Per-channel weight relative to the reference; absent when frames
    /// count equally.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    weight: Vec<f32>,
}

#[derive(Serialize)]
struct AdmissionRecord {
    source: FileIdentity,
    disposition: &'static str,
    reason: Option<String>,
    diagnostics: Option<DiagnosticReport>,
}

#[derive(Serialize)]
struct StackReport {
    schema_version: u32,
    output: FileIdentity,
    preview: Option<String>,
    reference: FileIdentity,
    #[serde(skip_serializing_if = "Option::is_none")]
    normalization_reference: Option<FileIdentity>,
    reference_integrated: bool,
    calibration: CalibrationReport,
    configuration: ConfigurationReport,
    frames: Vec<AdmissionRecord>,
    accepted_frames: u32,
    rejected_frames: u32,
}

/// End a run stopped by Ctrl-C or SIGTERM once its scratch files are gone.
fn stop_interrupted() -> ! {
    eprintln!("interrupted: stopped and removed scratch files");
    std::process::exit(crate::interrupt::INTERRUPTED_EXIT_CODE);
}

/// With `--reference auto` and `--reference-image`, how many of the best
/// lights to try in turn until one aligns to the shared image.
const CHANNEL_REFERENCE_ATTEMPTS: usize = 5;

/// The sensor temperature a frame recorded (CCD-TEMP, else SET-TEMP).
fn known_temperature(metadata: &seiza_stacking::FrameMetadata) -> Option<f64> {
    metadata
        .signature
        .camera_temp_c
        .filter(|value| value.is_finite())
}

/// The normalization a stack uses when the caller names none: global on an
/// expanded canvas, local-background otherwise.
///
/// On a mosaic local-background matches each frame's background to the
/// canvas under it, whose panels each keep their first frame's sky, and
/// its photometric gains scale the hazier, brighter-sky frames up, so the
/// stack keeps a large smooth gradient. On a 362-frame Seestar S50 mosaic,
/// global left a gradient two to three times smaller (3.0 / 2.4 / 3.4
/// sky-noise units against 8.1 / 6.2 / 5.1), a quarter to a half less lumpy
/// background, and the same seams, for 0.7% more noise. The library's own
/// default, which the C ABI and Python take, is global already.
fn normalization_or_default(chosen: Option<NormalizationArg>, expand: bool) -> NormalizationArg {
    chosen.unwrap_or(if expand {
        NormalizationArg::Global
    } else {
        NormalizationArg::LocalBackground
    })
}

pub(crate) fn run(options: StackArgs) -> Result<()> {
    let recorded_angles = options.calibration_sessions.is_none()
        && options.light_rotation.unwrap_or_default().is_recorded();
    stack(options).map_err(|error| {
        let flat_rotation = error.chain().any(|cause| {
            matches!(
                cause.downcast_ref(),
                Some(seiza_stacking::Error::FlatRotation(_))
            )
        });
        if flat_rotation && recorded_angles {
            anyhow::anyhow!(
                "{error:#}\nIf the flats or the lights recorded a placeholder angle instead of a \
                 rotator reading (N.I.N.A. records 0 when it has none), rerun with \
                 --light-rotation unknown to skip the angle check, or with \
                 --light-rotation DEGREES to compare the lights at an angle you measured"
            )
        } else {
            error
        }
    })
}

fn stack(options: StackArgs) -> Result<()> {
    if options.select && !matches!(options.reference, ReferenceArg::Auto) {
        anyhow::bail!("--select chooses the reference itself; use it with --reference auto");
    }
    if options.select && matches!(options.weighting, WeightingArg::Equal) {
        anyhow::bail!("--select weights frames by their noise; use --weighting inverse-noise");
    }
    let expand = matches!(options.reference, ReferenceArg::Expand)
        || options.reference_canvas.is_some()
        || options.joint_canvas.is_some();
    let normalization_arg = normalization_or_default(options.normalization, expand);
    let registration_model = options.registration_model;
    let min_overlap = options.min_overlap.unwrap_or(if expand {
        FrameAcceptanceCriteria::EXPANDED_MINIMUM_OVERLAP_FRACTION
    } else {
        FrameAcceptanceCriteria::default().minimum_overlap_fraction
    });
    if !expand && options.save_canvas.is_some() {
        anyhow::bail!(
            "--save-canvas requires --reference expand or --reference-canvas or --joint-canvas"
        );
    }
    if expand && options.reference_image.is_some() {
        anyhow::bail!("--reference expand cannot be combined with --reference-image");
    }
    if expand && options.max_rotation.is_some() {
        anyhow::bail!(
            "--max-rotation does not apply to --reference expand, which admits any rotation"
        );
    }
    if let Some(degrees) = options.max_rotation
        && !(degrees.is_finite() && (0.0..=180.0).contains(&degrees))
    {
        anyhow::bail!("--max-rotation must be between 0 and 180 degrees");
    }
    let (min_gain, max_gain) = (
        options.min_normalization_gain,
        options.max_normalization_gain,
    );
    if !(min_gain.is_finite() && min_gain > 0.0 && max_gain.is_finite() && max_gain >= min_gain) {
        anyhow::bail!(
            "--min-normalization-gain must be positive, and --max-normalization-gain finite and no smaller"
        );
    }
    if expand && (options.drizzle.is_some() || options.bayer_drizzle) {
        anyhow::bail!("--reference expand cannot be combined with --drizzle or --bayer-drizzle");
    }
    if !expand && options.max_canvas_megasamples.is_some() {
        anyhow::bail!("--max-canvas-megasamples applies only to --reference expand");
    }
    let maximum_samples = options
        .max_canvas_megasamples
        .unwrap_or(256)
        .checked_mul(1_000_000)
        .filter(|n| *n > 0)
        .context("--max-canvas-megasamples must be positive and fit in memory addressing")?;

    let drizzle = options
        .drizzle
        .map(|scale| {
            let drizzle = seiza_stacking::DrizzleOptions {
                scale,
                drop_shrink: options.drizzle_drop_shrink,
            };
            drizzle.validate().map(|()| drizzle)
        })
        .transpose()?;
    // The drizzle follows reintegration's rejection.
    let reintegrate = options.reintegrate || drizzle.is_some();
    let report_path = options.report.clone();
    let report_requested = options.report.as_ref().or(options.report_html.as_ref());
    let report_level =
        options
            .report_level
            .map(ReportLevel::as_str)
            .unwrap_or(if report_requested.is_some() {
                "cheap"
            } else {
                "none"
            });
    if (report_level == "none") == report_requested.is_some() {
        anyhow::bail!(
            "--report-level none requires no report destinations; cheap/rich requires --report or --report-html"
        );
    }
    let file_identity = |path: &std::path::Path| {
        if report_level == "rich" {
            crate::provenance::file_identity(path).map(Into::into)
        } else {
            crate::provenance::file_metadata(path)
        }
    };
    let preview_path = options.preview.clone();
    let mut path_roles = options
        .images
        .iter()
        .enumerate()
        .map(|(index, path)| (format!("light frame {}", index + 1), path.as_path()))
        .collect::<Vec<_>>();
    let masters = [
        ("master bias", options.bias.as_deref()),
        ("master dark", options.dark.as_deref()),
        ("master flat", options.flat.as_deref()),
    ];
    for (role, path) in masters.into_iter().chain([
        (
            "calibration sessions",
            options.calibration_sessions.as_deref(),
        ),
        ("reference canvas", options.reference_canvas.as_deref()),
        ("joint canvas manifest", options.joint_canvas.as_deref()),
    ]) {
        if let Some(path) = path {
            path_roles.push((role.into(), path));
        }
    }
    validate_path_roles(path_roles.iter().cloned())?;
    let outputs: Vec<_> = [
        ("stack output", Some(options.output.as_path())),
        ("preview output", options.preview.as_deref()),
        ("report output", options.report.as_deref()),
        ("HTML report output", options.report_html.as_deref()),
        ("clipped map output", options.clipped.as_deref()),
        ("saved canvas", options.save_canvas.as_deref()),
    ]
    .into_iter()
    .filter_map(|(role, path)| Some((role, path?)))
    .collect();
    let extra_channels: Vec<seiza_stacking::CanvasChannel> = options
        .joint_canvas
        .as_ref()
        .map(|path| -> Result<_> {
            let bytes = std::fs::read(path).with_context(|| format!("read {}", path.display()))?;
            serde_json::from_slice(&bytes).context("invalid joint canvas channel groups")
        })
        .transpose()?
        .unwrap_or_default();
    let shared_sky =
        options
            .sky_flat_pedestal_adu
            .map(|level| seiza_stacking::FileCalibrationSession {
                bias: options.bias.clone(),
                dark: options.dark.clone(),
                flat: options.flat.clone(),
                sky_flat_pedestal_adu: Some(level),
                dark_exposure_seconds: options.dark_exposure_seconds,
                tolerances: seiza_calibration::MatchTolerances {
                    light_rotation: options.light_rotation.unwrap_or_default(),
                    allow_flat_gain_offset_mismatch: options.allow_flat_gain_offset_mismatch,
                    allow_flat_telescope_mismatch: options.allow_flat_telescope_mismatch,
                    ..Default::default()
                },
                ..Default::default()
            });
    let manifest = options
        .calibration_sessions
        .as_ref()
        .map(|path| -> Result<SessionManifest> {
            let bytes = std::fs::read(path).with_context(|| format!("read {}", path.display()))?;
            let manifest: SessionManifest =
                serde_json::from_slice(&bytes).context("invalid calibration sessions manifest")?;
            if manifest.assignments.len() != options.images.len()
                || manifest
                    .assignments
                    .iter()
                    .any(|&i| i >= manifest.sessions.len())
            {
                anyhow::bail!("provide one valid calibration session index per positional light");
            }
            Ok(manifest)
        })
        .transpose()?
        .or_else(|| {
            shared_sky
                .as_ref()
                .filter(|_| expand)
                .map(|session| SessionManifest {
                    sessions: vec![session.clone()],
                    assignments: vec![0; options.images.len()],
                })
        });
    let session_masters = manifest
        .iter()
        .flat_map(|m| &m.sessions)
        .flat_map(|s| s.bias.iter().chain(&s.dark).chain(&s.flat));
    let mut inputs: Vec<_> = path_roles
        .iter()
        .map(|(role, path)| (role.as_str(), *path))
        .collect();
    inputs.extend(session_masters.map(|path| ("session master", path.as_path())));
    for group in &extra_channels {
        inputs.extend(
            group
                .paths
                .iter()
                .chain(&group.bias)
                .chain(&group.dark)
                .chain(&group.flat)
                .map(|path| ("joint canvas input", path.as_path())),
        );
    }
    if let Some(reference) = options.reference_image.as_deref() {
        // The reference may also be a light, but cannot be a shared master.
        for (role, path) in masters {
            if let Some(path) = path
                && seiza_stacking::paths_refer_to_same_file(reference, path)
            {
                anyhow::bail!(
                    "reference image {} refers to the same file as {role} {}",
                    reference.display(),
                    path.display()
                );
            }
        }
        inputs.push(("reference image", reference));
    }
    validate_output_paths(&inputs, &outputs)?;
    if matches!(options.rejection, RejectionArg::DeltaSigma) {
        if !options.sigma_low.is_finite()
            || options.sigma_low <= 0.0
            || !options.sigma_high.is_finite()
            || options.sigma_high <= 0.0
        {
            anyhow::bail!("--sigma-low and --sigma-high must be positive finite numbers");
        }
        if options.rejection_warmup < 2 {
            anyhow::bail!("--rejection-warmup must be at least 2");
        }
    }
    if options
        .dark_exposure_seconds
        .is_some_and(|seconds| !seconds.is_finite() || seconds <= 0.0)
    {
        anyhow::bail!("--dark-exposure-seconds must be a positive finite number");
    }
    crate::common::validate_registration_flags(
        options.max_registration_rms,
        options.max_registration_drift,
        options.max_registration_drift_fraction,
    )?;
    if !min_overlap.is_finite() || !(0.0..=1.0).contains(&min_overlap) {
        anyhow::bail!("--min-overlap must be between zero and one");
    }
    if matches!(
        normalization_arg,
        NormalizationArg::Local | NormalizationArg::LocalBackground
    ) && options.local_tile_size < 16
    {
        anyhow::bail!("--local-tile-size must be at least 16 pixels");
    }

    let load_master = |path: Option<&PathBuf>| -> Result<Option<FitsFrame>> {
        path.map(|path| crate::common::open_frame(path, "calibration master"))
            .transpose()
    };
    let mut calibration_report = report_requested
        .as_ref()
        .map(|_| {
            Ok::<_, anyhow::Error>(CalibrationReport {
                sessions_manifest: options
                    .calibration_sessions
                    .as_deref()
                    .map(file_identity)
                    .transpose()?,
                bias: options.bias.as_deref().map(file_identity).transpose()?,
                dark: options.dark.as_deref().map(file_identity).transpose()?,
                flat: options.flat.as_deref().map(file_identity).transpose()?,
                sky_flat_pedestal_adu: options.sky_flat_pedestal_adu,
                dark_exposure_seconds: options.dark_exposure_seconds,
                allow_flat_gain_offset_mismatch: options.allow_flat_gain_offset_mismatch,
                allow_flat_telescope_mismatch: options.allow_flat_telescope_mismatch,
                light_rotation: options.light_rotation.unwrap_or_default(),
            })
        })
        .transpose()?;
    let dark_metadata = options
        .dark
        .as_deref()
        .map(|path| -> Result<_> {
            let header = seiza_image_io::read_header(path)
                .with_context(|| format!("failed to read calibration master {}", path.display()))?;
            Ok(seiza_stacking::FrameMetadata::from_headers(&header.cards))
        })
        .transpose()?;
    if let (Some(report), Some(dark)) = (&mut calibration_report, &dark_metadata) {
        report.dark_exposure_seconds = options
            .dark_exposure_seconds
            .or(dark.signature.exposure_seconds);
    }
    let dark_records_temperature = dark_metadata
        .as_ref()
        .map(|dark| known_temperature(dark).is_some());
    let calibration = if manifest.is_some() {
        // The plan opens the masters for each assigned session.
        CalibrationMasters::default()
    } else if let Some(session) = &shared_sky {
        CalibrationMasters::try_from(session)?
    } else {
        CalibrationMasters::from_fits_frames(
            load_master(options.bias.as_ref())?,
            load_master(options.dark.as_ref())?,
            load_master(options.flat.as_ref())?,
            options.dark_exposure_seconds,
        )?
    };

    let normalization = match normalization_arg {
        NormalizationArg::None => NormalizationMode::None,
        NormalizationArg::Global => NormalizationMode::Global,
        NormalizationArg::Local => NormalizationMode::Local {
            tile_size: options.local_tile_size,
        },
        NormalizationArg::LocalBackground => NormalizationMode::LocalBackground {
            tile_size: options.local_tile_size,
        },
    };
    let rejection = match options.rejection {
        RejectionArg::None => RejectionMode::None,
        RejectionArg::DeltaSigma => RejectionMode::DeltaSigma(DeltaSigmaOptions {
            low_sigma: options.sigma_low,
            high_sigma: options.sigma_high,
            warmup_samples: options.rejection_warmup,
            ..DeltaSigmaOptions::default()
        }),
    };
    let mut stack_options = StackOptions {
        // Preserve clipping history for requested maps and saved contexts.
        track_clipping: options.clipped.is_some() || options.save_canvas.is_some(),
        match_mosaic_backgrounds: options.match_mosaic_backgrounds,
        normalization,
        rejection,
        demosaic: match options.demosaic {
            DemosaicArg::Vng => seiza_stacking::Demosaic::Vng,
            DemosaicArg::Mhc => seiza_stacking::Demosaic::Mhc,
            DemosaicArg::Bilinear => seiza_stacking::Demosaic::Bilinear,
        },
        interpolation: match options.interpolation {
            InterpolationArg::Bilinear => seiza_stacking::Interpolation::Bilinear,
            InterpolationArg::Lanczos3 => seiza_stacking::Interpolation::Lanczos3,
        },
        weighting: match options.weighting {
            WeightingArg::Equal => seiza_stacking::FrameWeighting::Equal,
            WeightingArg::InverseNoise => seiza_stacking::FrameWeighting::inverse_noise_variance(),
        },
        cfa_integration: if options.bayer_drizzle {
            seiza_stacking::CfaIntegration::BayerDrizzle
        } else {
            seiza_stacking::CfaIntegration::Demosaic
        },
        gpu: options.gpu.options(),
        ..StackOptions::default()
    };
    stack_options.acceptance.maximum_registration_rms_pixels = options.max_registration_rms;
    stack_options
        .match_tolerances
        .allow_flat_gain_offset_mismatch = options.allow_flat_gain_offset_mismatch;
    stack_options.match_tolerances.allow_flat_telescope_mismatch =
        options.allow_flat_telescope_mismatch;
    if let Some(degrees) = options.max_rotation {
        stack_options.acceptance.maximum_rotation_degrees = degrees;
    }
    stack_options.acceptance.minimum_normalization_gain = options.min_normalization_gain;
    stack_options.acceptance.maximum_normalization_gain = options.max_normalization_gain;
    stack_options.match_tolerances.light_rotation = options.light_rotation.unwrap_or_default();
    stack_options.acceptance.minimum_overlap_fraction = min_overlap;
    stack_options.registration.maximum_drift_pixels = options.max_registration_drift;
    stack_options.registration.model = match registration_model {
        RegistrationModelArg::Similarity => seiza_stacking::RegistrationModel::Similarity,
        RegistrationModelArg::Affine => seiza_stacking::RegistrationModel::Affine,
        RegistrationModelArg::Quadratic => seiza_stacking::RegistrationModel::Quadratic,
    };
    stack_options.registration.maximum_drift_fraction = options.max_registration_drift_fraction;

    // Pick this channel's photometric target even when an external image
    // supplies the alignment grid. The first light of a night can be low
    // in the sky and in twilight.
    let mut ordered = options.images.clone();
    // The lights to try in turn as the channel reference of a stack on
    // `--reference-image`, best first.
    let mut channel_candidates = vec![ordered[0].clone()];
    // Each kept light's PSF weight factor, when --select chose the lights.
    let mut weight_factors = Vec::new();
    if options.mosaic_newest_first {
        if !matches!(options.reference, ReferenceArg::Expand) {
            anyhow::bail!("--mosaic-newest-first requires --reference expand");
        }
        ordered = seiza_stacking::mosaic_order(&ordered)?
            .into_iter()
            .map(|i| ordered[i].clone())
            .collect();
    } else if matches!(options.reference, ReferenceArg::Auto | ReferenceArg::Expand) {
        let (mut best, mut scores) = seiza_stacking::choose_reference(&ordered, 8)?;
        if options.select {
            let selection = seiza_stacking::select_frames(
                &scores,
                &seiza_stacking::FrameSelectionOptions::default(),
            )?;
            for (path, verdict) in ordered.iter().zip(&selection.verdicts) {
                if let Err(rejection) = verdict {
                    eprintln!("selected out {}: {rejection}", path.display());
                }
            }
            best = selection
                .reference(&scores)
                .ok_or_else(|| anyhow::anyhow!("frame selection kept no light"))?;
            weight_factors = selection
                .kept()
                .filter_map(|index| {
                    selection
                        .weight_factor(index, best)
                        .map(|factor| (ordered[index].clone(), factor))
                })
                .collect::<Vec<_>>();
            println!(
                "selected   {} of {} lights; median eccentricity {}, PSF area {:.1}px; \
                 expected point-source SNR x{:.3} against every light at equal weight",
                weight_factors.len(),
                ordered.len(),
                selection
                    .median_eccentricity
                    .map_or_else(|| "unmeasured".into(), |e| format!("{e:.3}")),
                selection.median_psf_area,
                selection.expected_snr_gain,
            );
            let kept = selection
                .verdicts
                .iter()
                .map(Result::is_ok)
                .collect::<Vec<_>>();
            best = kept[..best].iter().filter(|kept| **kept).count();
            let mut flags = kept.iter();
            ordered.retain(|_| *flags.next().expect("one verdict per light"));
            let mut flags = kept.iter();
            scores.retain(|_| *flags.next().expect("one verdict per light"));
        }
        channel_candidates = seiza_stacking::rank_references(&scores)
            .into_iter()
            .take(CHANNEL_REFERENCE_ATTEMPTS)
            .map(|index| ordered[index].clone())
            .collect();
        let chosen = ordered.remove(best);
        if let Some(score) = &scores[best] {
            println!(
                "chose      {} as reference: {} stars, median area {:.1}px, sky variation {:.1}",
                chosen.display(),
                score.stars,
                score.median_star_area,
                score.background_variation,
            );
        }
        ordered.insert(0, chosen);
    }
    // Keep assignments paired with their lights if reference selection moves the anchor.
    let assignments = manifest
        .as_ref()
        .map(|m| {
            let by_path: HashMap<_, _> = options.images.iter().zip(&m.assignments).collect();
            ordered
                .iter()
                .map(|path| *by_path[path])
                .collect::<Vec<_>>()
        })
        .unwrap_or_default();
    // Without a master dark the lights keep their hot pixels: learn them
    // from the lights themselves, beneath which the sky moves.
    let mut defect_report = None;
    if options.defects == DefectsArg::On
        || (options.defects == DefectsArg::Auto
            && manifest.as_ref().map_or(!calibration.has_dark(), |m| {
                assignments.iter().any(|&i| m.sessions[i].dark.is_none())
            }))
    {
        let detection = seiza_stacking::DefectDetectionOptions {
            gpu: stack_options.gpu,
            ..Default::default()
        };
        let map = if let Some(m) = &manifest {
            seiza_stacking::detect_session_defects(&ordered, &m.sessions, &assignments, &detection)?
        } else {
            seiza_stacking::detect_defects(&ordered, &calibration, &detection)?
        };
        println!(
            "defects    {} sensor pixel(s) from {} light(s)",
            map.len(),
            map.frames()
        );
        defect_report = Some((map.len(), map.frames()));
        stack_options.defects = (!map.is_empty()).then_some(map);
    }
    let reference_path = options
        .reference_image
        .clone()
        .unwrap_or_else(|| ordered[0].clone());
    let reference_identity = report_requested
        .as_ref()
        .map(|_| file_identity(options.reference_canvas.as_ref().unwrap_or(&reference_path)))
        .transpose()?;
    let reference = crate::common::open_frame(&reference_path, "reference frame")?;
    if options.comet.is_set() && expand {
        anyhow::bail!("a comet stack cannot expand its canvas; choose another --reference");
    }
    let (comet_track, comet_wcs) = options.comet.track(&reference, &reference_path)?.unzip();
    stack_options.comet = comet_track;
    // Where the track has the nucleus in the reference.
    let comet_nucleus = stack_options
        .comet
        .as_ref()
        .and_then(|track| Some(track.position_at(reference.mid_exposure_julian_date()?)));
    let mut comet_frames = Vec::new();
    let effective_maximum_drift_pixels = stack_options
        .registration
        .effective_maximum_drift_pixels(reference.image.width, reference.image.height);

    let mut configuration_report = ConfigurationReport {
        defect_pixels: defect_report.map(|(pixels, _)| pixels),
        defect_frames: defect_report.map(|(_, frames)| frames),
        expanded_canvas: expand,
        maximum_canvas_samples: expand.then_some(maximum_samples),
        expanded_lens: None,
        expansion_planning_notes: Vec::new(),
        registration_detection_sigma: stack_options.registration.detection_sigma,
        registration_maximum_stars: stack_options.registration.maximum_stars,
        registration_triangle_stars: stack_options.registration.triangle_stars,
        registration_descriptor_tolerance: stack_options.registration.descriptor_tolerance,
        registration_scale_tolerance: stack_options.registration.scale_tolerance,
        registration_match_tolerance_pixels: stack_options.registration.match_tolerance_pixels,
        registration_maximum_drift_floor_pixels: stack_options.registration.maximum_drift_pixels,
        registration_maximum_drift_fraction: stack_options.registration.maximum_drift_fraction,
        registration_effective_maximum_drift_pixels: effective_maximum_drift_pixels,
        registration_minimum_matches: stack_options.registration.minimum_matches,
        registration_maximum_candidates: stack_options.registration.maximum_candidates,
        normalization: match normalization_arg {
            NormalizationArg::None => "none",
            NormalizationArg::Global => "global",
            NormalizationArg::Local => "local",
            NormalizationArg::LocalBackground => "local-background",
        },
        local_tile_size: options.local_tile_size,
        rejection: match options.rejection {
            RejectionArg::None => "none",
            RejectionArg::DeltaSigma => "delta-sigma",
        },
        sigma_low: options.sigma_low,
        sigma_high: options.sigma_high,
        rejection_warmup: options.rejection_warmup,
        reintegrate,
        match_mosaic_backgrounds: options.match_mosaic_backgrounds,
        drizzle_scale: options.drizzle,
        drizzle_drop_shrink: options.drizzle.and(options.drizzle_drop_shrink),
        bayer_drizzle: options.bayer_drizzle,
        registration_model: match registration_model {
            RegistrationModelArg::Similarity => "similarity",
            RegistrationModelArg::Affine => "affine",
            RegistrationModelArg::Quadratic => "quadratic",
        },
        weighting: match options.weighting {
            WeightingArg::Equal => "equal",
            WeightingArg::InverseNoise => "inverse-noise",
        },
        demosaic: match options.demosaic {
            DemosaicArg::Vng => "vng",
            DemosaicArg::Mhc => "mhc",
            DemosaicArg::Bilinear => "bilinear",
        },
        interpolation: match options.interpolation {
            InterpolationArg::Bilinear => "bilinear",
            InterpolationArg::Lanczos3 => "lanczos3",
        },
        rejection_minimum_sigma: match stack_options.rejection {
            RejectionMode::None => DeltaSigmaOptions::default().minimum_sigma,
            RejectionMode::DeltaSigma(options) => options.minimum_sigma,
        },
        maximum_registration_rms_pixels: options.max_registration_rms,
        maximum_scale_deviation: stack_options.acceptance.maximum_scale_deviation,
        maximum_rotation_degrees: stack_options.acceptance.maximum_rotation_degrees,
        minimum_overlap_fraction: min_overlap,
        minimum_normalization_gain: stack_options.acceptance.minimum_normalization_gain,
        maximum_normalization_gain: stack_options.acceptance.maximum_normalization_gain,
        minimum_integrated_fraction: stack_options.acceptance.minimum_integrated_fraction,
    };

    let initialize = || {
        format!(
            "failed to initialize stack from {}",
            reference_path.display()
        )
    };
    let mut stacker = if options.joint_canvas.is_some() {
        crate::interrupt::install();
        let mut channels = vec![seiza_stacking::CanvasChannel {
            paths: ordered.clone(),
            bias: options.bias.clone(),
            dark: options.dark.clone(),
            flat: options.flat.clone(),
            dark_exposure_seconds: options.dark_exposure_seconds,
        }];
        channels.extend(extra_channels);
        seiza_stacking::LiveStacker::open_fits_joint_canvas(
            &channels,
            0,
            stack_options,
            maximum_samples,
            |path, count, width, height| {
                println!(
                    "plan       {count} connected, {width}x{height}: {}",
                    path.display()
                );
                if crate::interrupt::interrupted() {
                    Continue::No
                } else {
                    Continue::Yes
                }
            },
        )
        .with_context(initialize)?
    } else if let Some(path) = &options.reference_canvas {
        crate::interrupt::install();
        let source = seiza_stacking::LiveStacker::open_context_with_gpu(path, stack_options.gpu)?;
        let view = source.view();
        if view.width * view.height * view.channels > maximum_samples {
            anyhow::bail!("shared canvas exceeds --max-canvas-megasamples");
        }
        source
            .open_fits_on_canvas(
                &ordered,
                options.bias.as_deref(),
                options.dark.as_deref(),
                options.flat.as_deref(),
                options.dark_exposure_seconds,
                stack_options,
                |path, count, width, height| {
                    println!(
                        "plan       {count}/{} connected, {width}x{height}: {}",
                        ordered.len(),
                        path.display()
                    );
                    if crate::interrupt::interrupted() {
                        Continue::No
                    } else {
                        Continue::Yes
                    }
                },
            )
            .with_context(initialize)?
    } else if expand {
        crate::interrupt::install();
        let progress = |path: &std::path::Path, count, width, height| {
            println!(
                "plan       {count}/{} connected, {width}x{height}: {}",
                ordered.len(),
                path.display()
            );
            if crate::interrupt::interrupted() {
                Continue::No
            } else {
                Continue::Yes
            }
        };
        if let Some(manifest) = manifest {
            seiza_stacking::LiveStacker::open_fits_expanding_sessions(
                &ordered,
                &manifest.sessions,
                &assignments,
                stack_options,
                maximum_samples,
                progress,
            )
        } else {
            seiza_stacking::LiveStacker::with_expanding_reference(
                &ordered,
                calibration,
                stack_options,
                maximum_samples,
                progress,
            )
        }
        .with_context(initialize)?
    } else if options.reference_image.is_some() {
        let (stacker, used) = seiza_stacking::LiveStacker::with_reference_image_candidates(
            reference,
            channel_candidates
                .iter()
                .map(|path| crate::common::open_frame(path, "channel normalization reference")),
            calibration,
            stack_options,
            |index, reason| {
                eprintln!(
                    "warning: {} does not align to the reference image: {reason}",
                    channel_candidates[index].display()
                );
            },
        )
        .with_context(initialize)?;
        // The channel reference is pushed first, like an integrated reference.
        let used = &channel_candidates[used];
        let position = ordered
            .iter()
            .position(|path| path == used)
            .expect("channel candidates are listed lights");
        let chosen = ordered.remove(position);
        ordered.insert(0, chosen);
        println!("normalize  {} (channel reference)", ordered[0].display());
        stacker
    } else if let Some(m) = manifest {
        drop(reference); // The file plan checks and reads its own reference.
        seiza_stacking::LiveStacker::open_fits_sessions(
            &ordered,
            &m.sessions,
            &assignments,
            stack_options,
        )
        .with_context(initialize)?
    } else {
        seiza_stacking::LiveStacker::new(reference, calibration, stack_options)
            .with_context(initialize)?
    };
    if !weight_factors.is_empty() {
        stacker.set_frame_weight_factors(
            weight_factors
                .iter()
                .map(|(path, factor)| (path.as_path(), *factor)),
        )?;
    }
    let normalization_identity = options
        .reference_image
        .as_ref()
        .or(options.reference_canvas.as_ref())
        .and(report_requested)
        .map(|_| file_identity(&ordered[0]))
        .transpose()?;
    // A dark master that never recorded its temperature is used, since
    // nothing says it is wrong, but nothing says it is right either.
    if dark_records_temperature == Some(false)
        && let Some(temperature) = known_temperature(stacker.reference_metadata())
    {
        eprintln!(
            "warning: the master dark records no sensor temperature, so it cannot be checked against the lights ({temperature}C in {})",
            ordered[0].display()
        );
    }
    if expand {
        // Frames register through the panels they overlap; the canvas
        // diagonal bounds how far any of them lies from its center.
        let drift = stacker.effective_maximum_drift_pixels();
        configuration_report.registration_maximum_drift_floor_pixels = drift;
        configuration_report.registration_effective_maximum_drift_pixels = drift;
        // Sessions may differ in rotation; expansion admits any.
        configuration_report.maximum_rotation_degrees = 180.0;
        configuration_report.expanded_lens = stacker.expanded_lens();
        configuration_report.expansion_planning_notes = stacker.expansion_planning_notes().to_vec();
        for note in &configuration_report.expansion_planning_notes {
            eprintln!("note: {note}");
        }
        if configuration_report.expanded_lens.is_some() {
            eprintln!(
                "note: lens correction changes the pixel grid; original WCS is omitted. Plate-solve the output mosaic for astrometry."
            );
        }
    }
    // Each admitted frame's registered image waits here for reintegration:
    // about four bytes per output sample per frame, beside the output rather
    // than in a temporary directory that may live in memory. The live pass
    // writes it, so reintegration need not prepare the frame again.
    let scratch_directory = options.scratch_directory.clone().unwrap_or_else(|| {
        options
            .output
            .parent()
            .filter(|parent| !parent.as_os_str().is_empty())
            .map_or_else(|| PathBuf::from("."), PathBuf::from)
    });
    if reintegrate {
        // An interrupted run removes its scratch files, and a run left here
        // by a killed process has its files removed now.
        crate::interrupt::install();
        crate::interrupt::watch_scratch_parent(&scratch_directory);
    }
    if reintegrate
        && let Err(error) = stacker.retain_frames_for_reintegration(Some(&scratch_directory))
    {
        eprintln!("warning: {error}; reintegration will prepare each frame again");
    }
    println!(
        "reference  {} ({:.1}px registration drift limit)",
        reference_path.display(),
        configuration_report.registration_effective_maximum_drift_pixels,
    );

    // Rich provenance fingerprints inputs; cheap mode only reads file metadata.
    // An integrated reference is already in the stack.
    let paths = ordered[usize::from(options.reference_image.is_none() && !expand)..].to_vec();
    let mut source_identities = match report_requested {
        Some(_) => paths
            .par_iter()
            .map(|path| file_identity(path).map(Some))
            .collect::<Result<Vec<_>>>()?,
        None => paths.iter().map(|_| None).collect(),
    }
    .into_iter();
    let pipeline = PipelineOptions {
        workers: options.workers,
        ..PipelineOptions::with_budget(options.pipeline_memory_mib.saturating_mul(1024 * 1024))
    };
    let mut unreadable_frames = 0_u32;
    let mut admission_records = Vec::new();
    let _counted_above = stacker.push_fits_pipelined(&paths, &pipeline, |path, outcome| {
        let source_identity = source_identities.next().flatten();
        match outcome {
            Err(error) => {
                eprintln!("rejected   {}: {error}", path.display());
                unreadable_frames = unreadable_frames.saturating_add(1);
                if let Some(source) = source_identity {
                    admission_records.push(AdmissionRecord {
                        source,
                        disposition: "rejected",
                        reason: Some(error.to_string()),
                        diagnostics: None,
                    });
                }
            }
            Ok(FrameDisposition::Accepted(diagnostics)) => {
                println!(
                    "accepted   {}: {} stars, {:.3}px RMS, {:.1}px drift, {:+.3}deg, {:.1}% samples{}",
                    path.display(),
                    diagnostics.matched_stars,
                    diagnostics.registration_rms_pixels,
                    diagnostics.registration_drift_pixels,
                    diagnostics.transform.rotation_radians.to_degrees(),
                    diagnostics.integrated_fraction * 100.0,
                    diagnostics
                        .comet
                        .as_ref()
                        .map(crate::comet::describe)
                        .unwrap_or_default(),
                );
                comet_frames.extend(diagnostics.comet);
                if let Some(source) = source_identity {
                    admission_records.push(AdmissionRecord {
                        source,
                        disposition: "accepted",
                        reason: None,
                        diagnostics: Some(DiagnosticReport {
                            matched_stars: diagnostics.matched_stars,
                            registration_rms_pixels: diagnostics.registration_rms_pixels,
                            registration_drift_pixels: diagnostics.registration_drift_pixels,
                            scale: diagnostics.transform.scale,
                            rotation_degrees: diagnostics.transform.rotation_radians.to_degrees(),
                            translation_x: diagnostics.transform.translation_x,
                            translation_y: diagnostics.transform.translation_y,
                            normalization_mean_gain: diagnostics.normalization_mean_gain,
                            normalization_mean_offset: diagnostics.normalization_mean_offset,
                            overlap_fraction: diagnostics.overlap_fraction,
                            integrated_fraction: diagnostics.integrated_fraction,
                            accepted_samples: diagnostics.accepted_samples,
                            rejected_samples: diagnostics.rejected_samples,
                            weight: diagnostics.weight.clone(),
                        }),
                    });
                }
            }
            Ok(FrameDisposition::Rejected(reason)) => {
                eprintln!("rejected   {}: {reason}", path.display());
                if let Some(source) = source_identity {
                    admission_records.push(AdmissionRecord {
                        source,
                        disposition: "rejected",
                        reason: Some(reason.to_string()),
                        diagnostics: None,
                    });
                }
            }
        }
        if crate::interrupt::interrupted() {
            Continue::No
        } else {
            Continue::Yes
        }
    })?;
    if crate::interrupt::interrupted() {
        // Dropping the stacker removes its scratch directory.
        drop(stacker);
        stop_interrupted();
    }

    if stacker.view().accepted_frames == 0 {
        anyhow::bail!("no light frames were accepted against the reference image");
    }
    if options.comet.is_set() {
        crate::comet::summarize(&comet_frames);
    }

    if let Some(path) = &options.save_canvas {
        stacker.save_context(path)?;
    }
    let mut reference_headers = stacker.reference_headers().to_vec();
    // A reference with no plate solution takes the one that placed the
    // comet, so the stack can go on to colour calibration.
    let solved = |headers: &[(String, seiza_fits::HeaderValue)]| {
        headers
            .iter()
            .any(|(key, _)| key.eq_ignore_ascii_case("CRVAL1"))
    };
    if let Some(wcs) = comet_wcs.flatten().filter(|_| !solved(&reference_headers)) {
        reference_headers.extend(crate::comet::wcs_cards(&wcs));
    }
    let stacked_comet =
        comet_nucleus.map(|nucleus| crate::comet::StackedComet::of(nucleus, &comet_frames));
    // Read before reintegration drops the stacker: the live pass recorded it.
    let clipped = options.clipped.as_ref().map(|_| stacker.clipped_fraction());
    let mut report_context = report_requested.map(|_| stacker.report_context());
    let mut final_samples = None;
    let mut drizzled = None;
    let mut snapshot = if reintegrate {
        if let Some(reason) = stacker.reintegration_unavailable() {
            anyhow::bail!("cannot reintegrate: {reason}");
        }
        let batch = seiza_stacking::BatchStackOptions {
            rejection: seiza_stacking::MasterRejectionOptions {
                low_sigma: options.sigma_low,
                high_sigma: options.sigma_high,
            },
            // For any frame the live pass could not keep.
            scratch_directory: Some(scratch_directory),
            cancel: Some(crate::interrupt::cancel_signal()),
            band_memory_bytes: options.pipeline_memory_mib.saturating_mul(1024 * 1024),
            ..seiza_stacking::BatchStackOptions::default()
        };
        let progress = |pass, index, count| {
            if index == 0 {
                let what = match pass {
                    seiza_stacking::BatchStackPass::Estimate => "estimating",
                    seiza_stacking::BatchStackPass::Refine => "refining",
                    seiza_stacking::BatchStackPass::Integrate if drizzle.is_some() => {
                        "integrating and drizzling"
                    }
                    seiza_stacking::BatchStackPass::Integrate => "integrating",
                };
                println!("reintegrate {what} {count} admitted frame(s)");
            }
        };
        let result = match &drizzle {
            Some(drizzle) => {
                let result = stacker.reintegrate_drizzled(&batch, drizzle, progress);
                drop(stacker);
                result.map(|(result, image)| {
                    drizzled = Some(image);
                    result
                })
            }
            None => stacker.finish_reintegration(&batch, progress),
        };
        // Both paths have consumed or dropped the live stack and its scratch.
        if crate::interrupt::interrupted() {
            stop_interrupted();
        }
        let result = result?;
        let rejected = result
            .snapshot
            .rejected_samples
            .iter()
            .map(|&count| u64::from(count))
            .sum::<u64>();
        println!("reintegrate rejected {rejected} sample(s)");
        final_samples = Some(result.frames);
        result.snapshot
    } else {
        stacker.into_snapshot()?
    };
    snapshot.rejected_frames = snapshot.rejected_frames.saturating_add(unreadable_frames);
    match &drizzled {
        Some(drizzled) => {
            seiza_stacking::write_drizzle_fits_f32(
                &options.output,
                drizzled,
                snapshot.accepted_frames,
                snapshot.rejected_frames,
                &reference_headers,
            )?;
            crate::common::wrote(
                &options.output,
                format_args!(
                    "{} accepted frame(s), {} rejected frame(s), drizzled {}x ({}x{}), linear f32",
                    snapshot.accepted_frames,
                    snapshot.rejected_frames,
                    drizzled.scale,
                    drizzled.image.width,
                    drizzled.image.height,
                ),
            );
        }
        None => {
            seiza_stacking::write_fits_f32(&options.output, &snapshot, &reference_headers)?;
            crate::common::wrote(
                &options.output,
                format_args!(
                    "{} accepted frame(s), {} rejected frame(s), linear f32",
                    snapshot.accepted_frames, snapshot.rejected_frames,
                ),
            );
        }
    }
    // For `seiza color comet`, which puts this stack over a star field.
    if let Some(comet) = stacked_comet {
        let scale = drizzled
            .as_ref()
            .map_or(1.0, |drizzled| drizzled.scale as f64);
        comet.scaled(scale).write_into(&options.output)?;
    }
    if let (Some(path), Some(clipped)) = (options.clipped.as_ref(), clipped) {
        match clipped {
            Some(map) => {
                seiza_stacking::write_linear_image_fits_f32(path, &map, &[], &[])?;
                crate::common::wrote(
                    path,
                    format_args!(
                        "clipped share of each pixel, {}x{}, {} pixel(s) at least half clipped",
                        map.width,
                        map.height,
                        map.data.iter().filter(|&&value| value >= 0.5).count()
                    ),
                );
            }
            None => println!(
                "no clipped map: no accepted frame clipped, or their saturation level is unknown"
            ),
        }
    }
    if let Some(preview) = preview_path.as_ref() {
        let image = drizzled
            .as_ref()
            .map_or(&snapshot.image, |drizzled| &drizzled.image);
        write_preview(image, preview, PreviewTransfer::LinearLight)?;
        crate::common::wrote(
            preview,
            format_args!("display stretch only (not used by the stack)"),
        );
    }
    if report_requested.is_some() {
        let report = StackReport {
            schema_version: 2,
            output: file_identity(&options.output)?,
            preview: preview_path.map(|path| path.display().to_string()),
            reference: reference_identity.expect("report identity was prepared"),
            normalization_reference: normalization_identity,
            reference_integrated: options.reference_image.is_none() && !expand,
            calibration: calibration_report.expect("report calibration was prepared"),
            configuration: configuration_report,
            frames: admission_records,
            accepted_frames: snapshot.accepted_frames,
            rejected_frames: snapshot.rejected_frames,
        };

        if let Some(context) = &mut report_context {
            context.rejected_frames = snapshot.rejected_frames;
        }
        let mut post_stack = match &drizzled {
            Some(result) => seiza_stacking::drizzle_report(
                result,
                snapshot.accepted_frames,
                snapshot.rejected_frames,
                report_context.as_ref(),
                final_samples.as_deref(),
            )?,
            None => seiza_stacking::stack_report(
                &snapshot,
                report_context.as_ref(),
                final_samples.as_deref(),
            )?,
        };
        let mut document = serde_json::to_value(&report)?;
        post_stack.provenance = Some(document.clone());
        if report_level == "rich" {
            eprintln!(
                "rich report: analyzing source frames in a separate pass (not final-stack noise)"
            );
        }
        post_stack =
            seiza_analysis::prepare_stack_report(Some(post_stack), report_level, &ordered)?
                .expect("reporting is enabled");
        document["report_level"] = serde_json::json!(report_level);
        // Envelope schema 2 makes SHA-256 explicitly optional; post_stack remains schema 1.
        document["post_stack"] = serde_json::to_value(&post_stack)?;
        if let Some(path) = report_path {
            write_json_atomic(&path, &document)?;
            crate::common::wrote(
                &path,
                format_args!("admission, provenance and completed-stack report"),
            );
        }
        if let Some(path) = &options.report_html {
            use std::io::Write;
            let html = seiza_analysis::render_stack_html(&post_stack)?;
            let parent = path
                .parent()
                .filter(|p| !p.as_os_str().is_empty())
                .unwrap_or_else(|| std::path::Path::new("."));
            let mut file = tempfile::NamedTempFile::new_in(parent)?;
            file.write_all(html.as_bytes())?;
            seiza_fits::sync_file(file.as_file())?;
            file.persist(path)?;
            crate::common::wrote(path, format_args!("completed-stack HTML report"));
        }
    }
    Ok(())
}
