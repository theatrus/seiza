use crate::{
    Acquisition, BayerLayout, CalibrationMasters, Error, FrameMetadata, LinearImage,
    ReferenceRegion, Result, StackOptions,
    replay::{FrameTolerances, FrameWeightRecord, Ledger},
    stack::FrameInputMode,
};
use seiza_calibration::FrameSignature;
use seiza_fits::{BayerPattern, HeaderValue};
use serde::{Deserialize, Serialize};
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};

const MAGIC: &[u8; 8] = b"SEIZASTK";
const MINIMUM_FORMAT_VERSION: u32 = 1;
/// Written for stacks whose frames are weighted equally.
const FORMAT_VERSION: u32 = 3;
/// The first format version with an admitted-frame ledger section.
const LEDGER_FORMAT_VERSION: u32 = 3;
/// Written for weighted stacks: the equal-weight layout plus per-sample
/// weight sums and the reference frame's noise after the rejection counts.
const WEIGHTED_FORMAT_VERSION: u32 = 4;
const MAXIMUM_FORMAT_VERSION: u32 = WEIGHTED_FORMAT_VERSION;
const MAXIMUM_METADATA_BYTES: u64 = 8 * 1024 * 1024;
/// The ledger holds one registration and normalization mapping per admitted
/// frame. Local normalization grids make those large, so the ledger is a
/// compact binary section with its own, larger limit.
const MAXIMUM_LEDGER_BYTES: u64 = 4 * 1024 * 1024 * 1024;
const IO_BUFFER_VALUES: usize = 16 * 1024;

pub(crate) struct ContextWriteState<'a> {
    pub file_sessions: Option<&'a crate::sessions::FileSessionPlan>,
    pub alignment_reference: Option<&'a LinearImage>,
    pub reference_image_path: Option<&'a Path>,
    pub reference_is_integrated: bool,
    pub options: &'a StackOptions,
    pub calibration: &'a CalibrationMasters,
    pub reference: &'a LinearImage,
    pub reference_headers: &'a [(String, HeaderValue)],
    pub reference_metadata: &'a FrameMetadata,
    pub mean: &'a [f32],
    pub m2: &'a [f32],
    pub count: &'a [u32],
    pub rejected: &'a [u32],
    pub weight_sum: Option<&'a [f32]>,
    pub reference_noise: &'a [f32],
    pub accepted_frames: u32,
    pub rejected_frames: u32,
    pub input_paths: &'a [PathBuf],
    pub input_mode: FrameInputMode,
    pub ledger: &'a Ledger,
    pub expanded_panels: &'a [ReferenceRegion],
    pub expanded_frame_size: Option<(usize, usize)>,
    /// Each panel's matching stars, on its own grid.
    pub expanded_panel_stars: Vec<Vec<seiza::DetectedStar>>,
    pub expanded_panel_projections: Vec<Option<crate::expand::PanelProjection>>,
    pub expanded_lens: Option<crate::lens::LensDistortion>,
    /// How far a comet stack moved its own reference onto a separate
    /// reference image, in working pixels.
    pub comet_reference_shift: Option<(f64, f64)>,
    /// Per-pixel sums of integrated frames' clipped shares.
    pub clipped: Option<&'a [f32]>,
}

pub(crate) struct RestoredContext {
    pub file_sessions: Option<crate::sessions::FileSessionPlan>,
    pub alignment_reference: Option<LinearImage>,
    pub reference_image_path: Option<PathBuf>,
    pub reference_is_integrated: bool,
    pub options: StackOptions,
    pub calibration: CalibrationMasters,
    pub reference: LinearImage,
    pub reference_headers: Vec<(String, HeaderValue)>,
    pub reference_metadata: FrameMetadata,
    pub mean: Vec<f32>,
    pub m2: Vec<f32>,
    pub count: Vec<u32>,
    pub rejected: Vec<u32>,
    pub weight_sum: Option<Vec<f32>>,
    pub reference_noise: Vec<f32>,
    pub accepted_frames: u32,
    pub rejected_frames: u32,
    pub input_paths: Vec<PathBuf>,
    pub input_mode: FrameInputMode,
    /// `None` for a context saved before ledgers existed.
    pub ledger: Option<Ledger>,
    pub expanded_panels: Vec<ReferenceRegion>,
    pub expanded_frame_size: Option<(usize, usize)>,
    /// `None` for a context saved before panels kept their stars.
    pub expanded_panel_stars: Option<Vec<Vec<seiza::DetectedStar>>>,
    pub expanded_panel_projections: Vec<Option<crate::expand::PanelProjection>>,
    pub expanded_lens: Option<crate::lens::LensDistortion>,
    pub comet_reference_shift: Option<(f64, f64)>,
    /// `None` for a context saved before stacks recorded clipping, or of a
    /// stack no clipped frame reached.
    pub clipped: Option<Vec<f32>>,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct ContextMetadata {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    file_sessions: Option<crate::sessions::FileSessionPlan>,
    /// Omitted for existing stacks; older readers reject external-reference
    /// contexts rather than incorrectly caching the target as their first light.
    #[serde(default, skip_serializing_if = "is_false")]
    external_reference: bool,
    /// A separate star-matching target; the main reference contains this
    /// channel's photometric target on the same grid.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    alignment_reference: Option<ImageMetadata>,
    /// Where the alignment reference was read from, when the stack was
    /// opened from paths; outputs must not replace it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    reference_image_path: Option<String>,
    schema_version: u32,
    options: StackOptions,
    calibration: CalibrationMetadata,
    reference: ImageMetadata,
    reference_headers: Vec<HeaderCardMetadata>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    reference_metadata: Option<FrameMetadata>,
    accepted_frames: u32,
    rejected_frames: u32,
    input_paths: Vec<String>,
    #[serde(default)]
    input_mode: FrameInputMode,
    /// Whether a section of per-frame polynomial warps follows the ledger.
    /// Readers that predate warps refuse the field rather than replay
    /// without them.
    #[serde(default, skip_serializing_if = "is_false")]
    frame_warps: bool,
    /// The match tolerances each admitted frame was judged under, written
    /// only when any differ from the defaults. Readers that predate them
    /// refuse the field rather than replay frames under the wrong gate.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    frame_tolerances: Option<FrameTolerances>,
    /// How each admitted frame was taken, written when any frame's file
    /// says. Readers that predate it refuse the field.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    frame_acquisitions: Vec<Acquisition>,
    /// Superpixel offsets omitted by the compact ledger encoding.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    frame_channel_sites: Vec<Option<crate::registration::ChannelSites>>,
    /// Panel footprints an expanded canvas registers frames through.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    expanded_panels: Vec<ReferenceRegion>,
    /// Maximum input width and height on the binned grid, before projection.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    expanded_frame_size: Option<(usize, usize)>,
    /// The lens distortion an expanded canvas is undistorted from. Readers
    /// that predate it refuse the field rather than register new frames
    /// onto the canvas with distorted stars.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    expanded_lens: Option<crate::lens::LensDistortion>,
    /// How far a comet stack moved its own reference onto a separate
    /// reference image. Readers that predate it refuse the field rather
    /// than normalize new frames against stars that are not there.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    comet_reference_shift: Option<(f64, f64)>,
    /// Whether a section of each panel's matching stars ends the payload,
    /// so frames added after reopening register against the stars planning
    /// matched rather than the canvas beneath each panel, which also holds
    /// its neighbors' edges.
    #[serde(default, skip_serializing_if = "is_false")]
    expanded_panel_stars: bool,
    /// Canvas-to-creator geometry for registering new frames after resume.
    /// Older readers refuse this metadata instead of discarding projection.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    expanded_panel_projections: Vec<Option<crate::expand::PanelProjection>>,
    /// Whether a section of per-pixel clipped shares ends the payload.
    /// Readers that predate it refuse the field rather than reopen a stack
    /// that forgets where its frames clipped.
    #[serde(default, skip_serializing_if = "is_false")]
    clipped: bool,
}

/// A panel star as a context stores it.
#[derive(Serialize, Deserialize)]
struct StoredStar {
    x: f64,
    y: f64,
    flux: f64,
    peak: f32,
    area: u32,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct CalibrationMetadata {
    bias: Option<ImageMetadata>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    bias_signature: Option<FrameSignature>,
    dark_signal: Option<ImageMetadata>,
    dark_exposure_seconds: Option<f64>,
    #[serde(default, skip_serializing_if = "is_false")]
    dark_scaling_safe: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    dark_signature: Option<FrameSignature>,
    dark_bayer: Option<BayerMetadata>,
    flat_response: Option<ImageMetadata>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    sky_flat_pedestal_adu: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    flat_signature: Option<FrameSignature>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    flat_pier_side: Option<crate::calibration::meridian::PierSide>,
    flat_bayer: Option<BayerMetadata>,
    #[serde(default, skip_serializing_if = "is_false")]
    flat_dark_subtracted: bool,
}

#[derive(Clone, Copy, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct ImageMetadata {
    width: u64,
    height: u64,
    channels: u8,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct BayerMetadata {
    pattern: String,
    x_offset: u64,
    y_offset: u64,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct HeaderCardMetadata {
    name: String,
    value: HeaderValueMetadata,
}

#[derive(Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
enum HeaderValueMetadata {
    Logical(bool),
    Integer(i64),
    FloatBits(u64),
    String(String),
    Raw(String),
}

fn is_false(value: &bool) -> bool {
    !*value
}

pub(crate) fn write(path: &Path, state: ContextWriteState<'_>) -> Result<()> {
    let version = if state.weight_sum.is_some() {
        WEIGHTED_FORMAT_VERSION
    } else {
        FORMAT_VERSION
    };
    write_version(path, state, version)
}

#[cfg(test)]
pub(crate) fn write_legacy_v1(path: &Path, state: ContextWriteState<'_>) -> Result<()> {
    write_version(path, state, 1)
}

fn write_version(path: &Path, state: ContextWriteState<'_>, format_version: u32) -> Result<()> {
    validate_live_arrays(
        state.reference.sample_count(),
        state.mean,
        state.m2,
        state.count,
        state.rejected,
        state.accepted_frames,
    )
    .map_err(|message| context_write_error(path, message))?;
    validate_weights(
        &state.options.weighting,
        state.reference.channels,
        state.count,
        state.weight_sum,
        state.reference_noise,
    )
    .map_err(|message| context_write_error(path, message))?;
    if state.weight_sum.is_some() != (format_version >= WEIGHTED_FORMAT_VERSION) {
        return Err(context_write_error(
            path,
            format!("context format version {format_version} cannot hold this stack's weighting"),
        ));
    }
    state
        .options
        .validate()
        .map_err(|error| context_write_error(path, error.to_string()))?;
    validate_calibration(
        state.reference,
        state.calibration,
        state.reference_is_integrated,
    )
    .map_err(|message| context_write_error(path, message))?;

    let mut metadata = ContextMetadata::from_state(&state, format_version)
        .map_err(|message| context_write_error(path, message))?;
    if format_version == 1 {
        metadata.reference_metadata = None;
        metadata.calibration.bias_signature = None;
        metadata.calibration.dark_signature = None;
        metadata.calibration.flat_signature = None;
        metadata.calibration.flat_pier_side = None;
        metadata.calibration.dark_scaling_safe = false;
    }
    let metadata = serde_json::to_vec(&metadata)
        .map_err(|error| context_write_error(path, error.to_string()))?;
    if metadata.len() as u64 > MAXIMUM_METADATA_BYTES {
        return Err(context_write_error(path, "context metadata is too large"));
    }
    let ledger = if format_version >= LEDGER_FORMAT_VERSION {
        let bytes = postcard::to_stdvec(state.ledger)
            .map_err(|error| context_write_error(path, error.to_string()))?;
        if bytes.len() as u64 > MAXIMUM_LEDGER_BYTES {
            return Err(context_write_error(
                path,
                "admitted-frame ledger is too large",
            ));
        }
        Some(bytes)
    } else {
        None
    };
    let frame_warps = if format_version >= LEDGER_FORMAT_VERSION && state.ledger.has_warps() {
        let warps = state
            .ledger
            .warps()
            .into_iter()
            .map(|warp| {
                warp.map(|warp| warp.for_context(state.expanded_lens))
                    .transpose()
            })
            .collect::<crate::Result<Vec<_>>>()
            .map_err(|error| context_write_error(path, error.to_string()))?;
        let bytes = postcard::to_stdvec(&warps)
            .map_err(|error| context_write_error(path, error.to_string()))?;
        if bytes.len() as u64 > MAXIMUM_LEDGER_BYTES {
            return Err(context_write_error(path, "frame warps are too large"));
        }
        Some(bytes)
    } else {
        None
    };
    let panel_stars = if state.expanded_panel_stars.is_empty() {
        None
    } else {
        let stored = state
            .expanded_panel_stars
            .iter()
            .map(|stars| {
                stars
                    .iter()
                    .map(|star| StoredStar {
                        x: star.x,
                        y: star.y,
                        flux: star.flux,
                        peak: star.peak,
                        area: star.area,
                    })
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        let bytes = postcard::to_stdvec(&stored)
            .map_err(|error| context_write_error(path, error.to_string()))?;
        if bytes.len() as u64 > MAXIMUM_LEDGER_BYTES {
            return Err(context_write_error(path, "panel stars are too large"));
        }
        Some(bytes)
    };
    let weight_records = if format_version >= WEIGHTED_FORMAT_VERSION {
        let bytes = postcard::to_stdvec(&state.ledger.weights())
            .map_err(|error| context_write_error(path, error.to_string()))?;
        if bytes.len() as u64 > MAXIMUM_LEDGER_BYTES {
            return Err(context_write_error(
                path,
                "frame weight records are too large",
            ));
        }
        Some(bytes)
    } else {
        None
    };

    // Long Windows paths in a form tempfile's persist accepts.
    let path = &*seiza_fits::long_path(path);
    let parent = path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let prefix = format!(
        ".{}.",
        path.file_name().unwrap_or_default().to_string_lossy()
    );
    let mut builder = tempfile::Builder::new();
    builder.prefix(&prefix);
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let permissions = std::fs::metadata(path)
            .map(|metadata| metadata.permissions())
            .unwrap_or_else(|_| std::fs::Permissions::from_mode(0o600));
        builder.permissions(permissions);
    }
    let mut temporary = builder
        .tempfile_in(parent)
        .map_err(|error| context_write_error(path, error.to_string()))?;

    {
        let mut writer = BufWriter::new(temporary.as_file_mut());
        writer
            .write_all(MAGIC)
            .and_then(|()| writer.write_all(&format_version.to_le_bytes()))
            .map_err(|error| context_write_error(path, error.to_string()))?;
        let mut encoder = zstd::stream::write::Encoder::new(writer, 1)
            .map_err(|error| context_write_error(path, error.to_string()))?;
        encoder
            .include_checksum(true)
            .map_err(|error| context_write_error(path, error.to_string()))?;
        encoder
            .write_all(&(metadata.len() as u64).to_le_bytes())
            .and_then(|()| encoder.write_all(&metadata))
            .map_err(|error| context_write_error(path, error.to_string()))?;

        write_f32_values(&mut encoder, &state.reference.data)
            .and_then(|()| write_f32_values(&mut encoder, state.mean))
            .and_then(|()| write_f32_values(&mut encoder, state.m2))
            .and_then(|()| write_u32_values(&mut encoder, state.count))
            .and_then(|()| write_u32_values(&mut encoder, state.rejected))
            .and_then(|()| match state.weight_sum {
                Some(weight_sum) => write_f32_values(&mut encoder, weight_sum)
                    .and_then(|()| write_f32_values(&mut encoder, state.reference_noise)),
                None => Ok(()),
            })
            .and_then(|()| write_optional_image(&mut encoder, state.calibration.bias.as_ref()))
            .and_then(|()| {
                write_optional_image(&mut encoder, state.calibration.dark_signal.as_ref())
            })
            .and_then(|()| {
                write_optional_image(&mut encoder, state.calibration.flat_response.as_ref())
            })
            .and_then(|()| match &ledger {
                Some(ledger) => encoder
                    .write_all(&(ledger.len() as u64).to_le_bytes())
                    .and_then(|()| encoder.write_all(ledger)),
                None => Ok(()),
            })
            .and_then(|()| match &weight_records {
                Some(records) => encoder
                    .write_all(&(records.len() as u64).to_le_bytes())
                    .and_then(|()| encoder.write_all(records)),
                None => Ok(()),
            })
            .and_then(|()| match &frame_warps {
                Some(warps) => encoder
                    .write_all(&(warps.len() as u64).to_le_bytes())
                    .and_then(|()| encoder.write_all(warps)),
                None => Ok(()),
            })
            .and_then(|()| write_optional_image(&mut encoder, state.alignment_reference))
            .and_then(|()| match &panel_stars {
                Some(stars) => encoder
                    .write_all(&(stars.len() as u64).to_le_bytes())
                    .and_then(|()| encoder.write_all(stars)),
                None => Ok(()),
            })
            .and_then(|()| match state.clipped {
                Some(clipped) => write_f32_values(&mut encoder, clipped),
                None => Ok(()),
            })
            .map_err(|error| context_write_error(path, error.to_string()))?;

        let mut writer = encoder
            .finish()
            .map_err(|error| context_write_error(path, error.to_string()))?;
        writer
            .flush()
            .map_err(|error| context_write_error(path, error.to_string()))?;
    }
    seiza_fits::sync_file(temporary.as_file())
        .map_err(|error| context_write_error(path, error.to_string()))?;
    temporary
        .persist(path)
        .map_err(|error| context_write_error(path, error.error.to_string()))?;
    Ok(())
}

pub(crate) fn read(path: &Path) -> Result<RestoredContext> {
    let file = File::open(path).map_err(|error| context_read_error(path, error.to_string()))?;
    let mut reader = BufReader::new(file);
    let mut magic = [0_u8; 8];
    reader
        .read_exact(&mut magic)
        .map_err(|error| context_read_error(path, error.to_string()))?;
    if &magic != MAGIC {
        return Err(context_read_error(path, "not a Seiza live-stack context"));
    }
    let version = read_u32(&mut reader).map_err(|error| context_read_error(path, error))?;
    if !(MINIMUM_FORMAT_VERSION..=MAXIMUM_FORMAT_VERSION).contains(&version) {
        return Err(context_read_error(
            path,
            format!("unsupported context format version {version}"),
        ));
    }

    let mut decoder = zstd::stream::read::Decoder::new(reader)
        .map_err(|error| context_read_error(path, error.to_string()))?;
    let metadata_length =
        read_u64(&mut decoder).map_err(|error| context_read_error(path, error))?;
    if metadata_length > MAXIMUM_METADATA_BYTES {
        return Err(context_read_error(path, "context metadata is too large"));
    }
    let metadata_length = usize::try_from(metadata_length)
        .map_err(|_| context_read_error(path, "context metadata length overflows this platform"))?;
    let mut metadata_bytes = vec![0_u8; metadata_length];
    decoder
        .read_exact(&mut metadata_bytes)
        .map_err(|error| context_read_error(path, error.to_string()))?;
    let metadata: ContextMetadata = serde_json::from_slice(&metadata_bytes)
        .map_err(|error| context_read_error(path, error.to_string()))?;
    metadata
        .validate(version)
        .map_err(|message| context_read_error(path, message))?;

    let reference = read_image(&mut decoder, metadata.reference)
        .map_err(|error| context_read_error(path, error))?;
    let sample_count = reference.sample_count();
    let mean = read_f32_values(&mut decoder, sample_count)
        .map_err(|error| context_read_error(path, error))?;
    let m2 = read_f32_values(&mut decoder, sample_count)
        .map_err(|error| context_read_error(path, error))?;
    let count = read_u32_values(&mut decoder, sample_count)
        .map_err(|error| context_read_error(path, error))?;
    let rejected = read_u32_values(&mut decoder, sample_count)
        .map_err(|error| context_read_error(path, error))?;
    let (weight_sum, reference_noise) = if version >= WEIGHTED_FORMAT_VERSION {
        let weight_sum = read_f32_values(&mut decoder, sample_count)
            .map_err(|error| context_read_error(path, error))?;
        let reference_noise = read_f32_values(&mut decoder, reference.channels)
            .map_err(|error| context_read_error(path, error))?;
        (Some(weight_sum), reference_noise)
    } else {
        (None, Vec::new())
    };
    let bias = read_optional_image(&mut decoder, metadata.calibration.bias)
        .map_err(|error| context_read_error(path, error))?;
    let dark_signal = read_optional_image(&mut decoder, metadata.calibration.dark_signal)
        .map_err(|error| context_read_error(path, error))?;
    let flat_response = read_optional_image(&mut decoder, metadata.calibration.flat_response)
        .map_err(|error| context_read_error(path, error))?;
    let ledger = if version >= LEDGER_FORMAT_VERSION {
        let length = read_u64(&mut decoder).map_err(|error| context_read_error(path, error))?;
        if length > MAXIMUM_LEDGER_BYTES {
            return Err(context_read_error(
                path,
                "admitted-frame ledger is too large",
            ));
        }
        let length = usize::try_from(length).map_err(|_| {
            context_read_error(path, "admitted-frame ledger length overflows this platform")
        })?;
        let mut bytes = Vec::new();
        (&mut decoder)
            .take(length as u64)
            .read_to_end(&mut bytes)
            .map_err(|error| context_read_error(path, error.to_string()))?;
        if bytes.len() != length {
            return Err(context_read_error(
                path,
                "admitted-frame ledger is truncated",
            ));
        }
        let mut ledger: Ledger = postcard::from_bytes(&bytes)
            .map_err(|error| context_read_error(path, error.to_string()))?;
        ledger
            .validate(metadata.accepted_frames)
            .map_err(|message| context_read_error(path, message))?;
        if version >= WEIGHTED_FORMAT_VERSION {
            let bytes = read_section(&mut decoder, "frame weight records")
                .map_err(|message| context_read_error(path, message))?;
            let records: Vec<FrameWeightRecord> = postcard::from_bytes(&bytes)
                .map_err(|error| context_read_error(path, error.to_string()))?;
            ledger
                .attach_weights(records, reference.channels, !metadata.external_reference)
                .map_err(|message| context_read_error(path, message))?;
        }
        if metadata.frame_warps {
            let bytes = read_section(&mut decoder, "frame warps")
                .map_err(|message| context_read_error(path, message))?;
            let mut warps: Vec<Option<crate::PolynomialWarp>> = postcard::from_bytes(&bytes)
                .map_err(|error| context_read_error(path, error.to_string()))?;
            // Every frame of a canvas planned through a lens was registered
            // on undistorted stars, and its warp leads through that lens.
            if let Some(lens) = metadata.expanded_lens {
                for warp in warps.iter_mut() {
                    *warp = warp.take().map(|warp| warp.with_distortion(lens));
                }
            }
            ledger
                .attach_warps(warps)
                .map_err(|message| context_read_error(path, message))?;
        }
        if !metadata.frame_channel_sites.is_empty() {
            ledger
                .attach_channel_sites(&metadata.frame_channel_sites)
                .map_err(|error| context_read_error(path, error.to_string()))?;
        }
        if let Some(tolerances) = metadata.frame_tolerances.clone() {
            ledger
                .attach_tolerances(tolerances)
                .map_err(|message| context_read_error(path, message))?;
        }
        if !metadata.frame_acquisitions.is_empty() {
            ledger
                .attach_acquisitions(metadata.frame_acquisitions.clone())
                .map_err(|message| context_read_error(path, message))?;
        }
        Some(ledger)
    } else {
        None
    };

    let alignment_reference = read_optional_image(&mut decoder, metadata.alignment_reference)
        .map_err(|error| context_read_error(path, error))?;
    let expanded_panel_stars = if metadata.expanded_panel_stars {
        let bytes = read_section(&mut decoder, "panel stars")
            .map_err(|message| context_read_error(path, message))?;
        let stored: Vec<Vec<StoredStar>> = postcard::from_bytes(&bytes)
            .map_err(|error| context_read_error(path, error.to_string()))?;
        if stored.len() != metadata.expanded_panels.len() {
            return Err(context_read_error(
                path,
                format!(
                    "context holds stars for {} of {} panels",
                    stored.len(),
                    metadata.expanded_panels.len()
                ),
            ));
        }
        Some(
            stored
                .into_iter()
                .map(|stars| {
                    stars
                        .into_iter()
                        .map(|star| seiza::DetectedStar {
                            x: star.x,
                            y: star.y,
                            flux: star.flux,
                            peak: star.peak,
                            area: star.area,
                        })
                        .collect()
                })
                .collect(),
        )
    } else {
        None
    };
    let clipped = if metadata.clipped {
        Some(
            read_f32_values(&mut decoder, reference.pixel_count())
                .map_err(|error| context_read_error(path, error))?,
        )
    } else {
        None
    };
    let mut trailing = [0_u8; 1];
    if decoder
        .read(&mut trailing)
        .map_err(|error| context_read_error(path, error.to_string()))?
        != 0
    {
        return Err(context_read_error(
            path,
            "context has trailing payload data",
        ));
    }
    validate_live_arrays(
        sample_count,
        &mean,
        &m2,
        &count,
        &rejected,
        metadata.accepted_frames,
    )
    .map_err(|message| context_read_error(path, message))?;
    validate_weights(
        &metadata.options.weighting,
        reference.channels,
        &count,
        weight_sum.as_deref(),
        &reference_noise,
    )
    .map_err(|message| context_read_error(path, message))?;

    let calibration = CalibrationMasters {
        bias,
        bias_signature: metadata.calibration.bias_signature.clone(),
        dark_signal,
        dark_exposure_seconds: metadata.calibration.dark_exposure_seconds,
        dark_scaling_safe: metadata.calibration.dark_scaling_safe,
        dark_signature: metadata.calibration.dark_signature.clone(),
        dark_bayer: metadata
            .calibration
            .dark_bayer
            .map(BayerLayout::try_from)
            .transpose()
            .map_err(|message| context_read_error(path, message))?,
        flat_response,
        sky_flat_pedestal_adu: metadata.calibration.sky_flat_pedestal_adu,
        flat_signature: metadata.calibration.flat_signature.clone(),
        flat_pier_side: metadata.calibration.flat_pier_side,
        flat_dark_subtracted: metadata.calibration.flat_dark_subtracted,
        flat_bayer: metadata
            .calibration
            .flat_bayer
            .map(BayerLayout::try_from)
            .transpose()
            .map_err(|message| context_read_error(path, message))?,
    };
    calibration
        .validate_master_set_signatures()
        .map_err(|error| context_read_error(path, error.to_string()))?;
    validate_calibration(&reference, &calibration, !metadata.external_reference)
        .map_err(|message| context_read_error(path, message))?;
    let reference_headers = metadata
        .reference_headers
        .into_iter()
        .map(|card| (card.name, HeaderValue::from(card.value)))
        .collect::<Vec<_>>();
    let reference_metadata = metadata
        .reference_metadata
        .unwrap_or_else(|| FrameMetadata::from_image(&reference, &reference_headers));
    let input_paths = metadata
        .input_paths
        .into_iter()
        .map(PathBuf::from)
        .collect();

    Ok(RestoredContext {
        file_sessions: metadata.file_sessions,
        alignment_reference,
        reference_image_path: metadata.reference_image_path.map(PathBuf::from),
        reference_is_integrated: !metadata.external_reference,
        options: metadata.options,
        calibration,
        reference,
        reference_headers,
        reference_metadata,
        mean,
        m2,
        count,
        rejected,
        weight_sum,
        reference_noise,
        accepted_frames: metadata.accepted_frames,
        rejected_frames: metadata.rejected_frames,
        input_paths,
        input_mode: metadata.input_mode,
        ledger,
        expanded_panels: metadata.expanded_panels,
        expanded_frame_size: metadata.expanded_frame_size,
        expanded_panel_stars,
        expanded_panel_projections: metadata.expanded_panel_projections,
        expanded_lens: metadata.expanded_lens,
        comet_reference_shift: metadata.comet_reference_shift,
        clipped,
    })
}

impl ContextMetadata {
    fn from_state(
        state: &ContextWriteState<'_>,
        schema_version: u32,
    ) -> std::result::Result<Self, String> {
        let input_paths = state
            .input_paths
            .iter()
            .map(|path| {
                path.to_str()
                    .map(str::to_owned)
                    .ok_or_else(|| format!("input path {} is not valid UTF-8", path.display()))
            })
            .collect::<std::result::Result<Vec<_>, _>>()?;
        Ok(Self {
            schema_version,
            external_reference: !state.reference_is_integrated,
            alignment_reference: state.alignment_reference.map(ImageMetadata::from),
            reference_image_path: state
                .reference_image_path
                .map(|path| {
                    path.to_str().map(str::to_owned).ok_or_else(|| {
                        format!("reference image path {} is not valid UTF-8", path.display())
                    })
                })
                .transpose()?,
            file_sessions: state.file_sessions.cloned(),
            options: state.options.clone(),
            calibration: CalibrationMetadata::from(state.calibration),
            reference: ImageMetadata::from(state.reference),
            reference_headers: state
                .reference_headers
                .iter()
                .map(|(name, value)| HeaderCardMetadata {
                    name: name.clone(),
                    value: HeaderValueMetadata::from(value),
                })
                .collect(),
            reference_metadata: Some(state.reference_metadata.clone()),
            accepted_frames: state.accepted_frames,
            rejected_frames: state.rejected_frames,
            input_paths,
            input_mode: state.input_mode,
            frame_warps: schema_version >= LEDGER_FORMAT_VERSION && state.ledger.has_warps(),
            frame_tolerances: if schema_version >= LEDGER_FORMAT_VERSION {
                state.ledger.tolerances()
            } else {
                None
            },
            frame_acquisitions: if schema_version >= LEDGER_FORMAT_VERSION {
                state.ledger.acquisitions()
            } else {
                Vec::new()
            },
            frame_channel_sites: if schema_version >= LEDGER_FORMAT_VERSION {
                state.ledger.channel_sites()
            } else {
                Vec::new()
            },
            expanded_panels: state.expanded_panels.to_vec(),
            expanded_frame_size: state.expanded_frame_size,
            expanded_lens: state.expanded_lens,
            comet_reference_shift: state.comet_reference_shift,
            expanded_panel_stars: !state.expanded_panel_stars.is_empty(),
            expanded_panel_projections: state.expanded_panel_projections.clone(),
            clipped: state.clipped.is_some(),
        })
    }

    fn validate(&self, container_version: u32) -> std::result::Result<(), String> {
        if self.schema_version != container_version {
            return Err(format!(
                "metadata schema version {} does not match container version {container_version}",
                self.schema_version,
            ));
        }
        if self.frame_tolerances.is_some() && self.schema_version < LEDGER_FORMAT_VERSION {
            return Err("context holds frame match tolerances but no admitted-frame ledger".into());
        }
        if !self.frame_channel_sites.is_empty() && self.schema_version < LEDGER_FORMAT_VERSION {
            return Err("context holds channel sites but no admitted-frame ledger".into());
        }
        self.options.validate().map_err(|error| error.to_string())?;
        if let Some(plan) = &self.file_sessions {
            plan.validate().map_err(|error| error.to_string())?;
        }
        let weighted = !self.options.weighting.is_equal();
        if weighted && self.schema_version < WEIGHTED_FORMAT_VERSION {
            return Err(format!(
                "context format version {} cannot hold a weighted stack",
                self.schema_version
            ));
        }
        if !weighted && self.schema_version >= WEIGHTED_FORMAT_VERSION {
            return Err("weighted context options do not select frame weighting".into());
        }
        self.reference.sample_count()?;
        if let Some(alignment) = self.alignment_reference {
            alignment.sample_count()?;
            if !self.external_reference
                || alignment.width != self.reference.width
                || alignment.height != self.reference.height
                || alignment.channels != self.reference.channels
            {
                return Err("alignment reference does not match the external output grid".into());
            }
        }
        // Expanded stacks use one synthetic template for both geometry and
        // photometry. It is not integrated, but needs no second image payload.
        if self.external_reference
            && self.alignment_reference.is_none()
            && self.expanded_panels.is_empty()
        {
            return Err("external-reference context holds no alignment reference".into());
        }
        if !self.expanded_panels.is_empty()
            && (!self.external_reference || self.alignment_reference.is_some())
        {
            return Err("expanded-canvas context has an integrated or separate reference".into());
        }
        if let Some((width, height)) = self.expanded_frame_size {
            if self.expanded_panels.is_empty() {
                return Err("context holds a frame size but no expanded canvas".into());
            }
            if width == 0 || height == 0 || width.checked_mul(height).is_none() {
                return Err("expanded canvas has invalid frame dimensions".into());
            }
        }
        if self.expanded_panel_stars && self.expanded_panels.is_empty() {
            return Err("context holds panel stars but no expanded canvas".into());
        }
        if !self.expanded_panel_projections.is_empty() {
            if self.expanded_panel_projections.len() != self.expanded_panels.len() {
                return Err("context must hold projection geometry for every panel".into());
            }
            for projection in self.expanded_panel_projections.iter().flatten() {
                projection.validate().map_err(|error| error.to_string())?;
            }
        }
        if let Some(lens) = &self.expanded_lens {
            if self.expanded_panels.is_empty() {
                return Err("context holds a lens distortion but no expanded canvas".into());
            }
            lens.validate().map_err(|error| error.to_string())?;
        }
        if self.reference_image_path.is_some() && self.alignment_reference.is_none() {
            return Err("context names a reference image but holds no alignment reference".into());
        }
        for image in [
            self.calibration.bias,
            self.calibration.dark_signal,
            self.calibration.flat_response,
        ]
        .into_iter()
        .flatten()
        {
            image.sample_count()?;
        }
        if self.accepted_frames == 0 {
            return Err("context must contain at least its reference frame".into());
        }
        if self
            .calibration
            .dark_exposure_seconds
            .is_some_and(|seconds| !seconds.is_finite() || seconds <= 0.0)
        {
            return Err("context has an invalid master-dark exposure".into());
        }
        if self.calibration.dark_scaling_safe
            && (self.calibration.dark_signal.is_none()
                || self.calibration.dark_exposure_seconds.is_none())
        {
            return Err(
                "context declares safe dark scaling without a usable master exposure".into(),
            );
        }
        if self.schema_version >= 2 {
            if self.reference_metadata.is_none() {
                return Err("context is missing reference-frame metadata".into());
            }
            for (kind, active, signature) in [
                (
                    "bias",
                    self.calibration.bias.is_some(),
                    self.calibration.bias_signature.as_ref(),
                ),
                (
                    "dark",
                    self.calibration.dark_signal.is_some(),
                    self.calibration.dark_signature.as_ref(),
                ),
                (
                    "flat",
                    self.calibration.flat_response.is_some(),
                    self.calibration.flat_signature.as_ref(),
                ),
            ] {
                if active && signature.is_none() {
                    return Err(format!(
                        "context is missing master-{kind} compatibility metadata"
                    ));
                }
            }
        }
        Ok(())
    }
}

impl From<&CalibrationMasters> for CalibrationMetadata {
    fn from(calibration: &CalibrationMasters) -> Self {
        Self {
            bias: calibration.bias.as_ref().map(ImageMetadata::from),
            bias_signature: calibration.bias_signature.clone(),
            dark_signal: calibration.dark_signal.as_ref().map(ImageMetadata::from),
            dark_exposure_seconds: calibration.dark_exposure_seconds,
            dark_scaling_safe: calibration.dark_scaling_safe,
            dark_signature: calibration.dark_signature.clone(),
            dark_bayer: calibration.dark_bayer.map(BayerMetadata::from),
            sky_flat_pedestal_adu: calibration.sky_flat_pedestal_adu,
            flat_response: calibration.flat_response.as_ref().map(ImageMetadata::from),
            flat_signature: calibration.flat_signature.clone(),
            flat_pier_side: calibration.flat_pier_side,
            flat_dark_subtracted: calibration.flat_dark_subtracted,
            flat_bayer: calibration.flat_bayer.map(BayerMetadata::from),
        }
    }
}

impl From<&LinearImage> for ImageMetadata {
    fn from(image: &LinearImage) -> Self {
        Self {
            width: image.width as u64,
            height: image.height as u64,
            channels: image.channels as u8,
        }
    }
}

impl ImageMetadata {
    fn dimensions(self) -> std::result::Result<(usize, usize, usize), String> {
        let width = usize::try_from(self.width)
            .map_err(|_| "image width overflows this platform".to_string())?;
        let height = usize::try_from(self.height)
            .map_err(|_| "image height overflows this platform".to_string())?;
        let channels = usize::from(self.channels);
        if width == 0 || height == 0 || !matches!(channels, 1 | 3) {
            return Err("context has invalid image dimensions or channels".into());
        }
        Ok((width, height, channels))
    }

    fn sample_count(self) -> std::result::Result<usize, String> {
        let (width, height, channels) = self.dimensions()?;
        width
            .checked_mul(height)
            .and_then(|pixels| pixels.checked_mul(channels))
            .ok_or_else(|| "context image dimensions overflow".into())
    }
}

impl From<BayerLayout> for BayerMetadata {
    fn from(layout: BayerLayout) -> Self {
        Self {
            pattern: layout.pattern.as_str().into(),
            x_offset: layout.x_offset as u64,
            y_offset: layout.y_offset as u64,
        }
    }
}

impl TryFrom<BayerMetadata> for BayerLayout {
    type Error = String;

    fn try_from(value: BayerMetadata) -> std::result::Result<Self, Self::Error> {
        Ok(Self {
            pattern: BayerPattern::parse(&value.pattern)
                .ok_or_else(|| format!("invalid Bayer pattern {:?}", value.pattern))?,
            x_offset: usize::try_from(value.x_offset)
                .map_err(|_| "Bayer x offset overflows this platform".to_string())?,
            y_offset: usize::try_from(value.y_offset)
                .map_err(|_| "Bayer y offset overflows this platform".to_string())?,
        })
    }
}

impl From<&HeaderValue> for HeaderValueMetadata {
    fn from(value: &HeaderValue) -> Self {
        match value {
            HeaderValue::Logical(value) => Self::Logical(*value),
            HeaderValue::Integer(value) => Self::Integer(*value),
            HeaderValue::Float(value) => Self::FloatBits(value.to_bits()),
            HeaderValue::String(value) => Self::String(value.clone()),
            HeaderValue::Raw(value) => Self::Raw(value.clone()),
        }
    }
}

impl From<HeaderValueMetadata> for HeaderValue {
    fn from(value: HeaderValueMetadata) -> Self {
        match value {
            HeaderValueMetadata::Logical(value) => Self::Logical(value),
            HeaderValueMetadata::Integer(value) => Self::Integer(value),
            HeaderValueMetadata::FloatBits(value) => Self::Float(f64::from_bits(value)),
            HeaderValueMetadata::String(value) => Self::String(value),
            HeaderValueMetadata::Raw(value) => Self::Raw(value),
        }
    }
}

fn write_optional_image(
    writer: &mut impl Write,
    image: Option<&LinearImage>,
) -> std::io::Result<()> {
    if let Some(image) = image {
        write_f32_values(writer, &image.data)?;
    }
    Ok(())
}

fn read_optional_image(
    reader: &mut impl Read,
    metadata: Option<ImageMetadata>,
) -> std::result::Result<Option<LinearImage>, String> {
    metadata
        .map(|metadata| read_image(reader, metadata))
        .transpose()
}

fn read_image(
    reader: &mut impl Read,
    metadata: ImageMetadata,
) -> std::result::Result<LinearImage, String> {
    let (width, height, channels) = metadata.dimensions()?;
    let data = read_f32_values(reader, metadata.sample_count()?)?;
    LinearImage::new(width, height, channels, data).map_err(|error| error.to_string())
}

fn write_f32_values(writer: &mut impl Write, values: &[f32]) -> std::io::Result<()> {
    let mut bytes = vec![0_u8; IO_BUFFER_VALUES * 4];
    for chunk in values.chunks(IO_BUFFER_VALUES) {
        for (value, output) in chunk.iter().zip(bytes.as_chunks_mut::<4>().0.iter_mut()) {
            output.copy_from_slice(&value.to_bits().to_le_bytes());
        }
        writer.write_all(&bytes[..chunk.len() * 4])?;
    }
    Ok(())
}

fn write_u32_values(writer: &mut impl Write, values: &[u32]) -> std::io::Result<()> {
    let mut bytes = vec![0_u8; IO_BUFFER_VALUES * 4];
    for chunk in values.chunks(IO_BUFFER_VALUES) {
        for (value, output) in chunk.iter().zip(bytes.as_chunks_mut::<4>().0.iter_mut()) {
            output.copy_from_slice(&value.to_le_bytes());
        }
        writer.write_all(&bytes[..chunk.len() * 4])?;
    }
    Ok(())
}

fn read_f32_values(reader: &mut impl Read, length: usize) -> std::result::Result<Vec<f32>, String> {
    let mut values = Vec::with_capacity(length);
    let mut bytes = vec![0_u8; IO_BUFFER_VALUES * 4];
    let mut remaining = length;
    while remaining > 0 {
        let values_to_read = remaining.min(IO_BUFFER_VALUES);
        let bytes_to_read = values_to_read * 4;
        reader
            .read_exact(&mut bytes[..bytes_to_read])
            .map_err(|error| error.to_string())?;
        values.extend(
            bytes[..bytes_to_read]
                .as_chunks::<4>()
                .0
                .iter()
                .map(|bytes| f32::from_bits(u32::from_le_bytes(*bytes))),
        );
        remaining -= values_to_read;
    }
    Ok(values)
}

fn read_u32_values(reader: &mut impl Read, length: usize) -> std::result::Result<Vec<u32>, String> {
    let mut values = Vec::with_capacity(length);
    let mut bytes = vec![0_u8; IO_BUFFER_VALUES * 4];
    let mut remaining = length;
    while remaining > 0 {
        let values_to_read = remaining.min(IO_BUFFER_VALUES);
        let bytes_to_read = values_to_read * 4;
        reader
            .read_exact(&mut bytes[..bytes_to_read])
            .map_err(|error| error.to_string())?;
        values.extend(
            bytes[..bytes_to_read]
                .as_chunks::<4>()
                .0
                .iter()
                .map(|bytes| u32::from_le_bytes(*bytes)),
        );
        remaining -= values_to_read;
    }
    Ok(values)
}

/// Read one length-prefixed binary section of at most
/// [`MAXIMUM_LEDGER_BYTES`].
fn read_section(reader: &mut impl Read, name: &str) -> std::result::Result<Vec<u8>, String> {
    let length = read_u64(reader)?;
    if length > MAXIMUM_LEDGER_BYTES {
        return Err(format!("{name} are too large"));
    }
    let length =
        usize::try_from(length).map_err(|_| format!("{name} length overflows this platform"))?;
    let mut bytes = Vec::new();
    reader
        .take(length as u64)
        .read_to_end(&mut bytes)
        .map_err(|error| error.to_string())?;
    if bytes.len() != length {
        return Err(format!("{name} are truncated"));
    }
    Ok(bytes)
}

fn read_u32(reader: &mut impl Read) -> std::result::Result<u32, String> {
    let mut bytes = [0_u8; 4];
    reader
        .read_exact(&mut bytes)
        .map_err(|error| error.to_string())?;
    Ok(u32::from_le_bytes(bytes))
}

fn read_u64(reader: &mut impl Read) -> std::result::Result<u64, String> {
    let mut bytes = [0_u8; 8];
    reader
        .read_exact(&mut bytes)
        .map_err(|error| error.to_string())?;
    Ok(u64::from_le_bytes(bytes))
}

fn validate_live_arrays(
    sample_count: usize,
    mean: &[f32],
    m2: &[f32],
    count: &[u32],
    rejected: &[u32],
    accepted_frames: u32,
) -> std::result::Result<(), String> {
    for (name, actual) in [
        ("mean", mean.len()),
        ("second moment", m2.len()),
        ("coverage", count.len()),
        ("rejection", rejected.len()),
    ] {
        if actual != sample_count {
            return Err(format!(
                "context {name} buffer has {actual} samples; expected {sample_count}"
            ));
        }
    }
    if accepted_frames == 0 {
        return Err("context must contain at least its reference frame".into());
    }
    for index in 0..sample_count {
        if !mean[index].is_finite() || !m2[index].is_finite() {
            return Err(format!(
                "context has a non-finite accumulator at sample {index}"
            ));
        }
        if count[index] > accepted_frames {
            return Err(format!(
                "context coverage {} exceeds accepted frame count {accepted_frames} at sample {index}",
                count[index]
            ));
        }
    }
    Ok(())
}

/// Check the weighted-stack state against the options: present exactly when
/// frames are weighted, one noise value per channel, and weight sums that are
/// finite, positive where a sample has coverage, and zero where it has none.
fn validate_weights(
    weighting: &crate::FrameWeighting,
    channels: usize,
    count: &[u32],
    weight_sum: Option<&[f32]>,
    reference_noise: &[f32],
) -> std::result::Result<(), String> {
    let Some(weight_sum) = weight_sum else {
        if !weighting.is_equal() {
            return Err("weighted stack has no weight sums".into());
        }
        if !reference_noise.is_empty() {
            return Err("equally weighted stack carries reference noise".into());
        }
        return Ok(());
    };
    if weighting.is_equal() {
        return Err("equally weighted stack carries weight sums".into());
    }
    if weight_sum.len() != count.len() {
        return Err(format!(
            "context weight buffer has {} samples; expected {}",
            weight_sum.len(),
            count.len()
        ));
    }
    if reference_noise.len() != channels
        || !reference_noise
            .iter()
            .all(|noise| noise.is_finite() && *noise > 0.0)
    {
        return Err("context has invalid reference-frame noise".into());
    }
    for (index, (&weight, &count)) in weight_sum.iter().zip(count).enumerate() {
        let valid = if count == 0 {
            weight == 0.0
        } else {
            weight.is_finite() && weight > 0.0
        };
        if !valid {
            return Err(format!(
                "context has an invalid weight sum {weight} for coverage {count} at sample {index}"
            ));
        }
    }
    Ok(())
}

pub(crate) fn validate_calibration(
    reference: &LinearImage,
    calibration: &CalibrationMasters,
    require_reference_dimensions: bool,
) -> std::result::Result<(), String> {
    let images = [
        ("bias", calibration.bias.as_ref()),
        ("dark signal", calibration.dark_signal.as_ref()),
        ("flat response", calibration.flat_response.as_ref()),
    ];
    if let Some(level) = calibration.sky_flat_pedestal_adu
        && (!level.is_finite()
            || level < 0.0
            || calibration.flat_bayer.is_some()
            || calibration
                .flat_response
                .as_ref()
                .is_none_or(|im| im.channels != 1)
            || (level != 0.0 && (calibration.has_bias() || calibration.has_dark())))
    {
        return Err("invalid sky flat calibration in context".into());
    }
    let mut calibration_dimensions = None;
    for (name, image) in images
        .into_iter()
        .filter_map(|(name, image)| image.map(|image| (name, image)))
    {
        if require_reference_dimensions
            && (image.width != reference.width || image.height != reference.height)
        {
            return Err(format!(
                "{name} dimensions do not match the registration reference"
            ));
        }
        if !matches!((reference.channels, image.channels), (1, 1) | (3, 1 | 3)) {
            return Err(format!(
                "{name} channels are incompatible with the registration reference"
            ));
        }
        let dimensions = (image.width, image.height, image.channels);
        if calibration_dimensions.is_some_and(|expected| expected != dimensions) {
            return Err("calibration buffers have inconsistent dimensions".into());
        }
        calibration_dimensions = Some(dimensions);
    }
    if let (Some(dark), Some(flat)) = (calibration.dark_bayer, calibration.flat_bayer)
        && dark != flat
    {
        return Err("master dark and flat have different Bayer layouts".into());
    }
    for (name, layout, image) in [
        (
            "dark signal",
            calibration.dark_bayer,
            calibration.dark_signal.as_ref(),
        ),
        (
            "flat response",
            calibration.flat_bayer,
            calibration.flat_response.as_ref(),
        ),
    ] {
        if layout.is_some() && image.is_none_or(|image| image.channels != 1) {
            return Err(format!(
                "{name} Bayer metadata requires a one-channel buffer"
            ));
        }
    }
    Ok(())
}

fn context_read_error(path: &Path, message: impl Into<String>) -> Error {
    Error::StackContextRead {
        path: path.to_path_buf(),
        message: message.into(),
    }
}

fn context_write_error(path: &Path, message: impl Into<String>) -> Error {
    Error::StackContextWrite {
        path: path.to_path_buf(),
        message: message.into(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::FrameWeighting;

    #[test]
    fn match_tolerances_are_written_only_when_they_differ() {
        // Options under the defaults keep the shape older readers know;
        // under other tolerances they name them, and an older reader
        // refuses them rather than admit lights under the wrong gate.
        use seiza_calibration::MatchTolerances;
        let written = serde_json::to_value(StackOptions::default()).unwrap();
        assert!(written.get("match_tolerances").is_none(), "{written}");

        // Settings that only decide how a master is built leave the
        // options alone: no light is admitted by them.
        let building = StackOptions {
            match_tolerances: MatchTolerances {
                master_temperature_c: 0.5,
                flat_session_seconds: 3_600,
                ..MatchTolerances::default()
            },
            ..StackOptions::default()
        };
        let written = serde_json::to_value(&building).unwrap();
        assert!(written.get("match_tolerances").is_none(), "{written}");
        let wide = MatchTolerances {
            rotation_deg: 180.0,
            ..MatchTolerances::default()
        };
        let options = StackOptions {
            match_tolerances: wide,
            ..StackOptions::default()
        };
        let written = serde_json::to_value(&options).unwrap();
        assert_eq!(written["match_tolerances"]["rotation_deg"], 180.0);
        assert!(
            written["match_tolerances"]
                .get("flat_session_seconds")
                .is_none(),
            "{written}"
        );
        let read: StackOptions = serde_json::from_value(written.clone()).unwrap();
        assert_eq!(read.match_tolerances, wide);
        // A host may name only the tolerances it changes, and a gate added
        // later reads as its default from options saved before it existed.
        let read: StackOptions =
            serde_json::from_str(r#"{"match_tolerances": {"rotation_deg": 180.0}}"#).unwrap();
        assert_eq!(read.match_tolerances, wide);
        // A gate this reader does not know is refused, not ignored, and so
        // is one written by hand that would refuse every light.
        let mut newer = written.clone();
        newer["match_tolerances"]["a_newer_gate"] = 1.0.into();
        assert!(serde_json::from_value::<StackOptions>(newer).is_err());
        let mut negative = written;
        negative["match_tolerances"]["dark_temperature_c"] = (-1.0).into();
        let error = serde_json::from_value::<StackOptions>(negative).unwrap_err();
        assert!(error.to_string().contains("dark_temperature_c"), "{error}");
        // Tolerances that cannot decide anything are refused.
        let negative = StackOptions {
            match_tolerances: MatchTolerances {
                dark_temperature_c: -1.0,
                ..MatchTolerances::default()
            },
            ..StackOptions::default()
        };
        assert!(negative.validate().is_err());
    }

    #[test]
    fn weight_sums_must_match_coverage_and_weighting() {
        let weighted = FrameWeighting::inverse_noise_variance();
        let count = [0, 2, 1];
        let noise = [3.0];
        assert!(validate_weights(&weighted, 1, &count, Some(&[0.0, 1.5, 1.0]), &noise).is_ok());
        for weight_sum in [
            [0.5, 1.5, 1.0],
            [0.0, 0.0, 1.0],
            [0.0, f32::INFINITY, 1.0],
            [0.0, 1.5, -1.0],
        ] {
            assert!(
                validate_weights(&weighted, 1, &count, Some(&weight_sum), &noise).is_err(),
                "{weight_sum:?}"
            );
        }
        assert!(validate_weights(&weighted, 1, &count, Some(&[0.0, 1.0]), &noise).is_err());
        assert!(validate_weights(&weighted, 3, &count, Some(&[0.0, 1.5, 1.0]), &noise).is_err());
        assert!(validate_weights(&weighted, 1, &count, None, &[]).is_err());

        let equal = FrameWeighting::Equal;
        assert!(validate_weights(&equal, 1, &count, None, &[]).is_ok());
        assert!(validate_weights(&equal, 1, &count, None, &noise).is_err());
        assert!(validate_weights(&equal, 1, &count, Some(&[0.0, 1.5, 1.0]), &noise).is_err());
    }
}
