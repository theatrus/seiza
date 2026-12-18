use crate::calibration::normalize_flat_response;
use crate::{
    BayerLayout, CalibrationMasters, CancelSignal, Error, FitsFrame, FrameMetadata,
    FrameSourceRole, LinearImage, MasterDark, Result, paths_refer_to_same_file,
};
use rayon::prelude::*;
use seiza_fits::HeaderValue;
use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::Arc;

mod dark_rejection;
mod flat_rejection;
mod star_masking;

pub use star_masking::{FlatStarMaskingOptions, FlatStarMaskingStatistics};

/// Which kind of calibration master a frame represents.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MasterFrameKind {
    /// Master bias.
    Bias,
    /// Master dark.
    Dark,
    /// Master flat.
    Flat,
}

impl MasterFrameKind {
    pub(crate) fn fits_name(self) -> &'static str {
        match self {
            Self::Bias => "BIAS",
            Self::Dark => "DARK",
            Self::Flat => "FLAT",
        }
    }

    /// The `IMAGETYP` a master of this kind is written with, for software
    /// that sorts calibration frames from lights by `IMAGETYP`, such as
    /// PixInsight and PSF Guard. Seiza itself reads `SEIZAMST`. A master
    /// integrated from flat-darks is a `MASTER DARK`, as Seiza reads it;
    /// PixInsight does not recognize a `MASTER DARK FLAT`.
    pub(crate) fn image_type(self) -> &'static str {
        match self {
            Self::Bias => "MASTER BIAS",
            Self::Dark => "MASTER DARK",
            Self::Flat => "MASTER FLAT",
        }
    }

    /// Stable lowercase name used by user-facing APIs and reports.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Bias => "bias",
            Self::Dark => "dark",
            Self::Flat => "flat",
        }
    }
}

/// Sigma thresholds used when integrating a master. Flats use a temporal
/// median and MAD scale, as do darks; bias masters use leave-one-out statistics.
#[derive(Clone, Copy, Debug)]
pub struct MasterRejectionOptions {
    /// Reject a sample this many sigma below the integration center.
    pub low_sigma: f32,
    /// Reject a sample this many sigma above the integration center.
    pub high_sigma: f32,
}

impl Default for MasterRejectionOptions {
    fn default() -> Self {
        Self {
            low_sigma: 3.0,
            high_sigma: 3.0,
        }
    }
}

/// Rejection actually applied to the accepted calibration inputs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MasterRejectionMethod {
    /// Two inputs cannot identify an outlier; both are averaged.
    None,
    /// Temporal median/MAD rejection for darks and normalized flat inputs.
    MedianMad,
    /// Leave-one-out rejection for bias inputs.
    LeaveOneOut,
}

impl MasterRejectionMethod {
    /// Stable name used by diagnostics and the FITS `REJMETH` card.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::None => "NONE",
            Self::MedianMad => "MEDIAN_MAD",
            Self::LeaveOneOut => "LEAVE_ONE_OUT",
        }
    }
}

/// Which part of a master build is running, in the order they run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MasterBuildStage {
    /// Read each input once: calibrate it, check it matches the first, and
    /// measure it. A flat is also normalized and written to scratch storage.
    Read,
    /// Read the darks the level screen kept once more, so the frames it set
    /// aside do not pull the clipping centre. Runs only when the screen sets
    /// a frame aside.
    Reread,
    /// Read each kept bias again, rejecting outliers and averaging the rest.
    /// Two-input darks also run this stage without clipping.
    Integrate,
    /// Combine prepared flats or source darks, one tile at a time.
    Combine,
}

impl MasterBuildStage {
    /// Stable lowercase name for logs and reports.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Read => "read",
            Self::Reread => "reread",
            Self::Integrate => "integrate",
            Self::Combine => "combine",
        }
    }
}

/// Where a master build is: `done` of the `total` steps of `stage` are
/// finished. A step is one input frame, or one tile in [`MasterBuildStage::Combine`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MasterBuildProgress {
    /// The stage running.
    pub stage: MasterBuildStage,
    /// Steps of this stage finished.
    pub done: usize,
    /// Steps this stage takes.
    pub total: usize,
}

/// Receives a master build's progress as it runs.
///
/// Each stage reports before each of its steps, with `done` counting the
/// steps already finished, and once more when it ends with `done == total`.
/// A frame set aside in [`MasterBuildStage::Read`] still counts as a step.
/// The callback runs on the building thread, between steps, so it should
/// return quickly.
#[derive(Clone)]
pub struct MasterProgress(Arc<dyn Fn(MasterBuildProgress) + Send + Sync>);

impl MasterProgress {
    /// Wrap a callback.
    pub fn new(report: impl Fn(MasterBuildProgress) + Send + Sync + 'static) -> Self {
        Self(Arc::new(report))
    }

    /// Pass one report to the callback.
    pub fn report(&self, progress: MasterBuildProgress) {
        (self.0)(progress)
    }
}

impl fmt::Debug for MasterProgress {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("MasterProgress")
    }
}

/// Inputs and thresholds for building one calibration master.
#[derive(Clone, Debug, Default)]
pub struct MasterBuildOptions {
    /// Sigma-clipping thresholds for the integration.
    pub rejection: MasterRejectionOptions,
    /// Assert an exposure when input headers omit or misreport it.
    pub exposure_seconds: Option<f64>,
    /// Bias used to calibrate dark or flat inputs before integration.
    pub bias: Option<LinearImage>,
    /// Dark or dark-flat used to calibrate flat inputs before integration.
    pub dark: Option<MasterDark>,
    /// Optional cooperative cancellation. A master over dozens of frames is
    /// minutes of work, so an interactive caller needs a way out of it. The
    /// build checks this between input frames and returns
    /// [`Error::Cancelled`] without writing anything.
    pub cancel: Option<CancelSignal>,
    /// Optional progress reports, one per input frame in each pass and one
    /// per tile while a flat or dark combines, plus one as each stage ends. See
    /// [`MasterProgress`].
    pub progress: Option<MasterProgress>,
    /// Replace impulse pixels in the integrated master with their
    /// same-plane neighborhood median. A defective sensor pixel repeats in
    /// every input, so the across-frame clipping keeps it; only a spatial
    /// pass can take it out. Meant for flat masters, whose true response is
    /// smooth at pixel scale — a dark master must keep its hot pixels, they
    /// are what subtracts the light's.
    pub defect_suppression: Option<crate::cosmetic::ImpulseFilterOptions>,
    /// Experimental positive spatial replacement after flat calibration and
    /// before masking/normalization. Off by default; invalid for bias/dark.
    pub experimental_flat_preprocessing: Option<crate::ExperimentalFlatPreprocessingOptions>,
    /// Exclude native star and broad saturation footprints before flat
    /// normalization and combination. Off by default; invalid for bias/dark.
    pub flat_star_masking: Option<FlatStarMaskingOptions>,
    /// Set aside dark inputs whose level rose above the quietest input, the
    /// mark of stray light. Off by default; invalid for bias/flat.
    pub dark_level_screening: Option<DarkLevelScreening>,
    /// Trim each raw input of this sensor readout to its optical area and
    /// subtract its overscan level before it is calibrated, so the master
    /// matches lights stacked with the same [`crate::StackOptions::overscan`].
    /// An input of another size is left as it is. `bias` and `dark` must
    /// then be trimmed masters.
    pub overscan: Option<crate::Overscan>,
}

/// Set aside dark frames that caught stray light.
///
/// A dark's level barely moves from frame to frame: it holds the bias
/// pedestal and a dark current fixed by exposure and temperature. Light that
/// reaches the sensor, such as dawn through an open roof or a cap left off,
/// lifts the whole frame, and usually more with each frame. Each input's
/// robust level is measured after bias subtraction and compared with the
/// quietest input. An input more than `max_excess_sigma` times that input's
/// pixel noise above it is left out and named in
/// [`MasterFrame::skipped_inputs`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DarkLevelScreening {
    /// How far above the quietest input's level a frame may sit, in units of
    /// that input's robust pixel noise.
    pub max_excess_sigma: f32,
}

impl Default for DarkLevelScreening {
    fn default() -> Self {
        Self {
            max_excess_sigma: 1.0,
        }
    }
}

/// Robust level and pixel noise of one dark frame.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DarkLevel {
    /// Median sample value.
    pub level: f32,
    /// Normal-equivalent median absolute deviation around that level.
    pub sigma: f32,
}

impl DarkLevel {
    /// Measure a frame's level from every sixteenth sample, which is plenty
    /// for a median over tens of millions of pixels. Non-finite samples are
    /// ignored.
    pub fn measure(samples: &[f32]) -> Self {
        let mut values: Vec<f32> = samples
            .iter()
            .step_by(16)
            .copied()
            .filter(|value| value.is_finite())
            .collect();
        let level = seiza_stats::median_in_place(&mut values).unwrap_or(0.0);
        let sigma = seiza_stats::robust_sigma_in_place(&mut values, level).unwrap_or(0.0);
        Self { level, sigma }
    }
}

/// Judge a set of darks that should match: same exposure, gain, offset and
/// temperature. Returns one entry per input, `None` for a frame that stays
/// and the reason for one that caught stray light.
///
/// Every level must be measured the same way, raw or bias-subtracted; the
/// rule compares frames only with each other.
pub fn screen_dark_levels(
    levels: &[DarkLevel],
    screening: DarkLevelScreening,
) -> Vec<Option<String>> {
    let Some(quietest) = levels
        .iter()
        .copied()
        .min_by(|a, b| a.level.total_cmp(&b.level))
    else {
        return Vec::new();
    };
    let limit = quietest.level + screening.max_excess_sigma * quietest.sigma;
    levels
        .iter()
        .map(|input| {
            (input.level > limit).then(|| {
                format!(
                    "stray light: level {:.1} sits {:.1} above the quietest dark, more than {} times its pixel noise of {:.1}",
                    input.level,
                    input.level - quietest.level,
                    screening.max_excess_sigma,
                    quietest.sigma
                )
            })
        })
        .collect()
}

/// Per-input tally of samples kept and clipped during integration.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MasterInputStatistics {
    /// Samples from this input that survived clipping.
    pub accepted_samples: u64,
    /// Samples from this input that were clipped.
    pub rejected_samples: u64,
    /// Samples excluded by per-input flat star/saturation masks, not sigma clipping.
    pub masked_samples: u64,
}

/// An integrated calibration master with its provenance and clipping stats.
///
/// Non-exhaustive: this grows a field whenever the build learns to report
/// something new, and a consumer reads what it needs rather than naming every
/// field. Adding one is then a compatible change instead of a break, which
/// `skipped_inputs` — added in the same release that sealed this — otherwise
/// would have been.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct MasterFrame {
    /// Which kind of master this is.
    pub kind: MasterFrameKind,
    /// Integrated image.
    pub image: LinearImage,
    /// Exposure carried on a dark master, when known.
    pub exposure_seconds: Option<f64>,
    /// Raw CFA sampling retained from the inputs, when present.
    pub bayer: Option<BayerLayout>,
    /// Number of frames combined.
    pub input_frames: usize,
    /// Total samples kept across all inputs.
    pub accepted_samples: u64,
    /// Total samples clipped across all inputs.
    pub rejected_samples: u64,
    /// Samples excluded by flat star/saturation masks across every input.
    pub masked_samples: u64,
    /// Mask configuration and retained-sample coverage when masking was enabled.
    pub flat_star_masking: Option<FlatStarMaskingStatistics>,
    /// Pixels where rejection removed every sample. Unmasked flats fall back
    /// to the temporal median; bias/dark use the unclipped mean. Masked flats
    /// fail their retained-coverage requirement and never return a fallback.
    pub fallback_pixels: u64,
    /// Impulse pixels replaced by [`MasterBuildOptions::defect_suppression`].
    /// Zero when suppression was off.
    pub defect_pixels_replaced: u64,
    /// Channel samples replaced across inputs by experimental preprocessing.
    /// Distinct from master corrections and temporal sample rejection.
    pub experimental_flat_samples_replaced: u64,
    /// Per-input accepted and rejected counts.
    pub input_statistics: Vec<MasterInputStatistics>,
    /// True once the bias pedestal has been removed.
    pub bias_subtracted: bool,
    /// True once a dark or dark-flat has been removed (flats only).
    pub dark_subtracted: bool,
    /// True once the flat response has been normalized (flats only).
    pub normalized: bool,
    /// Clipping thresholds used for the integration.
    pub rejection: MasterRejectionOptions,
    /// Rejection method actually applied, including the two-input exception.
    pub rejection_method: MasterRejectionMethod,
    /// Header cards from the first input, copied onto the written master.
    pub reference_headers: Vec<(String, HeaderValue)>,
    /// Inputs left out because their metadata contradicted the reference
    /// frame, each with the reason. Empty for an ordinary build.
    ///
    /// A calibration library is not always tidy. A rotator moves between
    /// nights, a filter wheel runs the whole set back to back, a reducer is
    /// swapped. Refusing the master outright over one such frame throws away
    /// every good frame with it, so they are set aside and named here.
    pub skipped_inputs: Vec<SkippedInput>,
}

/// One input the master build declined, and why.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SkippedInput {
    /// The frame that was left out.
    pub path: PathBuf,
    /// Why it could not join, in the integrator's own words.
    pub reason: String,
}

impl MasterFrame {
    /// Convert a dark master into a [`MasterDark`]; errors on other kinds.
    pub fn into_dark(self) -> Result<MasterDark> {
        if self.kind != MasterFrameKind::Dark {
            return Err(Error::Calibration(
                "only a dark master can be converted to MasterDark".into(),
            ));
        }
        Ok(MasterDark {
            image: self.image,
            exposure_seconds: self.exposure_seconds,
            bias_subtracted: self.bias_subtracted,
            bayer: self.bayer,
        })
    }

    /// Pair each input the build used with its tally, in the order of
    /// `requested_inputs`, the paths the build was given.
    ///
    /// This also checks the build's accounting: at least two frames used,
    /// one tally for each, every requested path either used or set aside
    /// exactly once, and per-input tallies that add up to the master's
    /// totals. Run it before publishing a master, so a caller is never left
    /// with one whose provenance cannot be told.
    pub fn accepted_inputs(
        &self,
        requested_inputs: &[PathBuf],
    ) -> Result<Vec<(PathBuf, MasterInputStatistics)>> {
        let invalid = |message: String| Error::Calibration(message);
        if self.input_frames < MINIMUM_MASTER_INPUTS {
            return Err(invalid(format!(
                "master input accounting is invalid: only {} accepted frame(s)",
                self.input_frames
            )));
        }
        if self.input_frames != self.input_statistics.len() {
            return Err(invalid(format!(
                "master input accounting is invalid: {} accepted frames but {} per-input tallies",
                self.input_frames,
                self.input_statistics.len()
            )));
        }
        let accounted_frames = self
            .input_frames
            .checked_add(self.skipped_inputs.len())
            .ok_or_else(|| invalid("master input accounting overflowed".into()))?;
        if accounted_frames != requested_inputs.len() {
            return Err(invalid(format!(
                "master input accounting is invalid: {} requested, {} accepted, and {} skipped",
                requested_inputs.len(),
                self.input_frames,
                self.skipped_inputs.len()
            )));
        }
        for (index, skipped) in self.skipped_inputs.iter().enumerate() {
            let requested_matches = requested_inputs
                .iter()
                .filter(|path| **path == skipped.path)
                .count();
            if requested_matches != 1 {
                return Err(invalid(format!(
                    "master input accounting is invalid: skipped path {} occurs {requested_matches} times in the request",
                    skipped.path.display()
                )));
            }
            if self.skipped_inputs[..index]
                .iter()
                .any(|previous| previous.path == skipped.path)
            {
                return Err(invalid(format!(
                    "master input accounting is invalid: skipped path {} was reported more than once",
                    skipped.path.display()
                )));
            }
        }

        let mut statistics = self.input_statistics.iter();
        let mut inputs = Vec::with_capacity(self.input_frames);
        for path in requested_inputs {
            if self
                .skipped_inputs
                .iter()
                .any(|skipped| skipped.path == *path)
            {
                continue;
            }
            let tally = statistics.next().ok_or_else(|| {
                invalid(
                    "master input accounting is invalid: an accepted path has no per-input tally"
                        .into(),
                )
            })?;
            inputs.push((path.clone(), *tally));
        }
        if statistics.next().is_some() || inputs.len() != self.input_frames {
            return Err(invalid(format!(
                "master input accounting is invalid: mapped {} accepted paths for {} frames",
                inputs.len(),
                self.input_frames
            )));
        }
        let accepted_samples = self
            .input_statistics
            .iter()
            .try_fold(0_u64, |total, tally| {
                total.checked_add(tally.accepted_samples)
            })
            .ok_or_else(|| invalid("master accepted-sample accounting overflowed".into()))?;
        let rejected_samples = self
            .input_statistics
            .iter()
            .try_fold(0_u64, |total, tally| {
                total.checked_add(tally.rejected_samples)
            })
            .ok_or_else(|| invalid("master rejected-sample accounting overflowed".into()))?;
        if accepted_samples != self.accepted_samples || rejected_samples != self.rejected_samples {
            return Err(invalid(format!(
                "master sample accounting is invalid: per-input totals are {accepted_samples} accepted/{rejected_samples} rejected but the master reports {}/{}",
                self.accepted_samples, self.rejected_samples
            )));
        }
        Ok(inputs)
    }
}

/// Fewest frames that can make a master. Below this, sigma rejection has
/// nothing to compare against and the "master" is just a copy of one frame.
const MINIMUM_MASTER_INPUTS: usize = 2;

/// Build a calibration master with a sigma-clipped mean.
///
/// Flat inputs are calibrated and normalized before temporal median/MAD
/// rejection. A temporary file stores these prepared pixels so each input is
/// decoded once and integration uses bounded tiles, not an in-memory image
/// cube. Scratch storage is about four bytes per input sample and is removed
/// on success, cancellation, or error. Darks retain validated frames in memory
/// when the complete set fits in half the available physical memory; otherwise
/// temporal median/MAD uses bounded source windows without scratch. Bias retains
/// two-pass leave-one-out rejection. Two-frame sets are averaged without clipping.
pub fn build_master_from_fits(
    paths: &[PathBuf],
    kind: MasterFrameKind,
    options: &MasterBuildOptions,
) -> Result<MasterFrame> {
    build_master(paths, kind, options, None)
}

/// Build a master, placing temporary flat pixels in an existing directory.
///
/// Use this when the host's image/cache volume is more appropriate than the
/// operating system's temporary directory. Bias and dark builds need no
/// scratch file. All other behavior matches [`build_master_from_fits`].
pub fn build_master_from_fits_with_scratch(
    paths: &[PathBuf],
    kind: MasterFrameKind,
    options: &MasterBuildOptions,
    scratch_directory: &Path,
) -> Result<MasterFrame> {
    build_master(paths, kind, options, Some(scratch_directory))
}

fn build_master(
    paths: &[PathBuf],
    kind: MasterFrameKind,
    options: &MasterBuildOptions,
    scratch_directory: Option<&Path>,
) -> Result<MasterFrame> {
    validate_options(paths, kind, options)?;
    let calibration = match kind {
        MasterFrameKind::Bias => CalibrationMasters::default(),
        MasterFrameKind::Dark => CalibrationMasters::new(options.bias.clone(), None, None)?,
        MasterFrameKind::Flat => {
            CalibrationMasters::new(options.bias.clone(), options.dark.clone(), None)?
        }
    };

    // Retain network-file cache leases throughout validation and integration.
    let _source_leases = if kind == MasterFrameKind::Dark {
        dark_rejection::keep_sources_open(paths, options)?
    } else {
        Vec::new()
    };

    let mut reference_signature = None;
    let mut reference_headers = Vec::new();
    let mut mechanical_angle = false;
    let mut reference_bayer = None;
    let mut dark_exposure = None;
    let mut mean = Vec::<f32>::new();
    let mut m2 = Vec::<f32>::new();
    let mut flat_scratch = if kind == MasterFrameKind::Flat {
        Some(flat_rejection::FlatScratch::new(scratch_directory)?)
    } else {
        None
    };

    // The first frame sets the reference, so it can never be the odd one out;
    // every later frame is measured against it and set aside if it disagrees.
    // Both passes must combine exactly the same frames, so pass one records
    // what it accepted and pass two walks that list rather than `paths`.
    let mut accepted: Vec<&PathBuf> = Vec::with_capacity(paths.len());
    let mut skipped_inputs: Vec<SkippedInput> = Vec::new();
    let mut experimental_flat_samples_replaced = 0_u64;
    let mut unmasked_saturation_samples = 0_u64;
    let mut unknown_saturation_inputs = 0_usize;
    let mut levels: Vec<DarkLevel> = Vec::new();
    let mut memory_frames = None;
    // What each dark's overscan trim did, so the tiled combine can repeat it
    // on windows of the raw file.
    let mut overscan_corrections = std::collections::HashMap::new();

    with_read_ahead(paths, |frames| -> Result<()> {
        for (index, path) in paths.iter().enumerate() {
            check_cancelled(options)?;
            report_progress(options, MasterBuildStage::Read, index, paths.len());
            let prepared = match prepare_input(
                path,
                frames.next(),
                kind,
                options,
                &calibration,
                reference_signature.as_ref(),
                dark_exposure,
            ) {
                Ok(prepared) => prepared,
                // Only a metadata disagreement is survivable. An unreadable
                // file or a failed calibration is a real fault and still
                // stops here.
                Err(Error::Calibration(reason)) if reference_signature.is_some() => {
                    skipped_inputs.push(SkippedInput {
                        path: path.clone(),
                        reason,
                    });
                    continue;
                }
                Err(error) => return Err(error),
            };
            if accepted.is_empty() {
                if kind == MasterFrameKind::Dark && paths.len() >= 3 {
                    memory_frames = dark_rejection::MemoryFrames::for_inputs(
                        paths.len(),
                        prepared.image.sample_count(),
                    );
                }
                reference_headers = prepared.headers.clone();
                reference_bayer = prepared.bayer;
                reference_signature = Some(InputSignature::from_frame(&prepared, kind));
                if kind == MasterFrameKind::Dark {
                    dark_exposure = prepared.effective_exposure;
                }
                if flat_scratch.is_none() {
                    mean.resize(prepared.image.sample_count(), 0.0);
                    m2.resize(prepared.image.sample_count(), 0.0);
                }
            }
            if kind == MasterFrameKind::Flat {
                mechanical_angle |=
                    crate::calibration::meridian::mechanical_angle(&prepared.headers);
            }
            // The first flat's side is meaningful only if the whole
            // accepted set agrees. Never infer a flip from a mixed set.
            if kind == MasterFrameKind::Flat && !accepted.is_empty() {
                use crate::calibration::meridian::recorded_side;
                if recorded_side(&reference_headers) != recorded_side(&prepared.headers) {
                    reference_headers.retain(|(k, _)| !k.eq_ignore_ascii_case("PIERSIDE"));
                    reference_headers
                        .push(("PIERSIDE".into(), HeaderValue::String("Unknown".into())));
                }
            }
            accepted.push(path);
            if kind == MasterFrameKind::Dark
                && let Some(correction) = prepared.overscan.clone()
            {
                overscan_corrections.insert(path.clone(), correction);
            }
            if options.dark_level_screening.is_some() {
                levels.push(DarkLevel::measure(&prepared.image.data));
            }
            experimental_flat_samples_replaced += prepared.experimental_flat_samples_replaced;
            unmasked_saturation_samples += prepared.unmasked_saturation_samples;
            unknown_saturation_inputs += usize::from(prepared.unknown_saturation);
            if let Some(scratch) = &mut flat_scratch {
                scratch.append(&prepared.image.data, options)?;
                continue;
            }
            accumulate_frame(
                &mut mean,
                &mut m2,
                &prepared.image.data,
                accepted.len() as f32,
            );
            if let Some(memory) = &mut memory_frames {
                memory.push(path, prepared.image.data);
            }
        }
        Ok(())
    })?;

    report_progress(options, MasterBuildStage::Read, paths.len(), paths.len());

    if let Some(screening) = options.dark_level_screening {
        let verdicts = screen_dark_levels(&levels, screening);
        let mut kept = Vec::with_capacity(accepted.len());
        for (path, verdict) in accepted.iter().zip(verdicts) {
            match verdict {
                Some(reason) => skipped_inputs.push(SkippedInput {
                    path: (*path).clone(),
                    reason,
                }),
                None => kept.push(*path),
            }
        }
        if kept.len() < accepted.len() {
            // Rebuild the running statistics from the frames that stay, so
            // the rejected ones do not pull the clipping center.
            accepted = kept;
            mean.fill(0.0);
            m2.fill(0.0);
            with_read_ahead(&accepted, |frames| -> Result<()> {
                for (index, path) in accepted.iter().enumerate() {
                    check_cancelled(options)?;
                    report_progress(options, MasterBuildStage::Reread, index, accepted.len());
                    let prepared = prepare_input(
                        path,
                        frames.next(),
                        kind,
                        options,
                        &calibration,
                        reference_signature.as_ref(),
                        dark_exposure,
                    )?;
                    if index == 0 {
                        reference_headers = prepared.headers.clone();
                    }
                    accumulate_frame(&mut mean, &mut m2, &prepared.image.data, (index + 1) as f32);
                }
                Ok(())
            })?;
            report_progress(
                options,
                MasterBuildStage::Reread,
                accepted.len(),
                accepted.len(),
            );
        }
    }

    if mechanical_angle {
        reference_headers.retain(|(key, _)| !key.eq_ignore_ascii_case("SEIZAMEC"));
        reference_headers.push(("SEIZAMEC".into(), HeaderValue::Logical(true)));
    }

    // Tolerating odd frames must not quietly produce a master from one frame:
    // sigma rejection has nothing to compare and the result is just that frame.
    if accepted.len() < MINIMUM_MASTER_INPUTS {
        let detail = skipped_inputs
            .iter()
            .map(|skipped| skipped.reason.clone())
            .collect::<Vec<_>>()
            .join("; ");
        return Err(Error::Calibration(format!(
            "only {} of {} calibration frames could be combined, fewer than the {} required — {detail}",
            accepted.len(),
            paths.len(),
            MINIMUM_MASTER_INPUTS
        )));
    }

    let robust_dark = kind == MasterFrameKind::Dark && accepted.len() >= 3;
    // A set reduced to two inputs uses the streaming mean, so release its cache.
    let memory_frames = if robust_dark { memory_frames } else { None };
    let output_samples = if robust_dark { 0 } else { mean.len() };
    let mut integrated = vec![0.0_f32; output_samples];
    let mut accepted_counts = vec![0_u32; output_samples];
    let mut input_statistics = Vec::with_capacity(accepted.len());
    let mut accepted_samples = 0_u64;
    let mut rejected_samples = 0_u64;
    let count = accepted.len();

    if flat_scratch.is_none() && !robust_dark {
        with_read_ahead(&accepted, |frames| -> Result<()> {
            for (index, path) in accepted.iter().enumerate() {
                check_cancelled(options)?;
                report_progress(options, MasterBuildStage::Integrate, index, count);
                let prepared = prepare_input(
                    path,
                    frames.next(),
                    kind,
                    options,
                    &calibration,
                    reference_signature.as_ref(),
                    dark_exposure,
                )?;
                let (frame_accepted, frame_rejected) = integrate_frame(
                    &mut integrated,
                    &mut accepted_counts,
                    &prepared.image.data,
                    &mean,
                    &m2,
                    count,
                    options.rejection,
                )?;
                accepted_samples = accepted_samples.saturating_add(frame_accepted);
                rejected_samples = rejected_samples.saturating_add(frame_rejected);
                input_statistics.push(MasterInputStatistics {
                    accepted_samples: frame_accepted,
                    rejected_samples: frame_rejected,
                    masked_samples: 0,
                });
            }
            Ok(())
        })?;
        report_progress(options, MasterBuildStage::Integrate, count, count);
    }

    // Rejection can strike out every sample of a pixel (e.g. a hot pixel
    // flickering across all frames). Fall back to the unclipped running mean
    // so the master stays finite instead of seeding NaN into every
    // calibrated light; the count is surfaced for diagnostics.
    let mut fallback_pixels = if robust_dark {
        // Median/MAD supplies its own center; release the first-pass moments
        // before allocating its bounded temporal tile and final image.
        drop(mean);
        drop(m2);
        let result = if let Some(memory) = memory_frames {
            memory.integrate(&accepted, options)?
        } else {
            dark_rejection::integrate(
                &accepted,
                reference_signature.as_ref().unwrap(),
                options,
                &overscan_corrections,
            )?
        };
        integrated = result.samples;
        input_statistics = result.input_statistics;
        accepted_samples = result.accepted_samples;
        rejected_samples = result.rejected_samples;
        result.fallback_pixels
    } else {
        fall_back_to_mean(&mut integrated, &accepted_counts, &mean)
    };
    let mut masked_samples = 0;
    let mut flat_star_masking = None;
    if let Some(scratch) = flat_scratch {
        let result = scratch.integrate(options)?;
        integrated = result.samples;
        input_statistics = result.input_statistics;
        accepted_samples = result.accepted_samples;
        rejected_samples = result.rejected_samples;
        fallback_pixels = result.fallback_pixels;
        masked_samples = result.masked_samples;
        if let Some(masking) = &options.flat_star_masking {
            flat_star_masking = Some(FlatStarMaskingStatistics {
                options: masking.clone(),
                masked_samples,
                masked_pixels: result.masked_output_samples
                    / reference_signature
                        .as_ref()
                        .expect("accepted inputs")
                        .channels as u64,
                minimum_clean_samples: result.minimum_clean_samples,
                maximum_clean_samples: result.maximum_clean_samples,
                low_coverage_samples: result.low_coverage_samples,
                unmasked_saturation_samples,
                unknown_saturation_inputs,
            });
        }
    }
    let signature = reference_signature.expect("the accepted count was checked above");
    let mut image = LinearImage::new(
        signature.width,
        signature.height,
        signature.channels,
        integrated,
    )?;
    let defect_pixels_replaced = match &options.defect_suppression {
        Some(filter) => {
            crate::cosmetic::suppress_impulses(&mut image, reference_bayer, filter)? as u64
        }
        None => 0,
    };
    let dark_subtracted = kind == MasterFrameKind::Flat && options.dark.is_some();
    let bias_subtracted = match kind {
        MasterFrameKind::Bias => false,
        MasterFrameKind::Dark => options.bias.is_some(),
        MasterFrameKind::Flat => {
            options.bias.is_some()
                || options
                    .dark
                    .as_ref()
                    .is_some_and(|dark| !dark.bias_subtracted)
        }
    };

    Ok(MasterFrame {
        kind,
        image,
        exposure_seconds: (kind == MasterFrameKind::Dark)
            .then_some(dark_exposure)
            .flatten(),
        bayer: reference_bayer,
        input_frames: accepted.len(),
        accepted_samples,
        fallback_pixels,
        defect_pixels_replaced,
        experimental_flat_samples_replaced,
        rejected_samples,
        masked_samples,
        flat_star_masking,
        input_statistics,
        bias_subtracted,
        dark_subtracted,
        normalized: kind == MasterFrameKind::Flat,
        rejection: options.rejection,
        rejection_method: if accepted.len() < 3 {
            MasterRejectionMethod::None
        } else if matches!(kind, MasterFrameKind::Flat | MasterFrameKind::Dark) {
            MasterRejectionMethod::MedianMad
        } else {
            MasterRejectionMethod::LeaveOneOut
        },
        reference_headers,
        skipped_inputs,
    })
}

fn report_progress(
    options: &MasterBuildOptions,
    stage: MasterBuildStage,
    done: usize,
    total: usize,
) {
    if let Some(progress) = &options.progress {
        progress.report(MasterBuildProgress { stage, done, total });
    }
}

/// Frames handed to a build pass in path order by [`with_read_ahead`].
struct ReadAhead<'a> {
    next: &'a dyn Fn() -> Result<FitsFrame>,
}

impl ReadAhead<'_> {
    /// The next path's frame, or why it could not be read. A pass takes
    /// at most one per path, in order.
    fn next(&self) -> Result<FitsFrame> {
        (self.next)()
    }
}

/// Run a pass over `paths` while each next frame is read.
///
/// Reading a frame overlaps the parallel work a pass does with the frame
/// before: the next frame is read once the pass takes one, so at most two
/// frames are held at once. From a thread in no pool a helper thread reads
/// it; from a pool thread it is a task in that pool, so the Rayon work of
/// its decode stays there, while a helper reads its file through (see
/// [`crate::tasks`]). Only reading moves. Cancellation checks, progress
/// reports, validation and calibration stay on the calling thread, so a
/// host's callbacks never run on another thread, and frames are combined in
/// the same order as before, so the master is bit-identical. A pass that
/// stops early (an error or a cancellation) drops its frames; a read not yet
/// begun never starts, and this returns once one already begun has finished.
fn with_read_ahead<P, T>(paths: &[P], pass: impl FnOnce(&ReadAhead<'_>) -> T) -> T
where
    P: AsRef<Path> + Sync,
{
    crate::tasks::ahead(|ahead| {
        std::thread::scope(|scope| {
            let read = |index: usize| {
                let path = paths[index].as_ref();
                ahead.spawn(
                    scope,
                    || vec![path.to_path_buf()],
                    move || FitsFrame::open(path),
                )
            };
            let reading = std::cell::RefCell::new(paths.first().map(|_| read(0)));
            let taken = std::cell::Cell::new(0);
            let next = || {
                let started = reading
                    .borrow_mut()
                    .take()
                    .expect("a pass takes at most one frame per path");
                let frame = ahead.join(started);
                taken.set(taken.get() + 1);
                if taken.get() < paths.len() {
                    *reading.borrow_mut() = Some(read(taken.get()));
                }
                frame
            };
            pass(&ReadAhead { next: &next })
        })
    })
}

/// Checked once per input frame in each pass. Reading and calibrating a frame
/// is the unit of work here, so this is the finest granularity that costs
/// nothing.
fn check_cancelled(options: &MasterBuildOptions) -> Result<()> {
    match &options.cancel {
        Some(cancel) if cancel.is_cancelled() => Err(Error::Cancelled),
        _ => Ok(()),
    }
}

fn validate_options(
    paths: &[PathBuf],
    kind: MasterFrameKind,
    options: &MasterBuildOptions,
) -> Result<()> {
    if paths.len() < MINIMUM_MASTER_INPUTS {
        return Err(Error::Calibration(
            "at least two calibration frames are required".into(),
        ));
    }
    if let Some(overscan) = &options.overscan {
        overscan.validate()?;
    }
    if let Some(screening) = &options.dark_level_screening {
        if kind != MasterFrameKind::Dark {
            return Err(Error::Calibration(
                "level screening is only supported for dark masters".into(),
            ));
        }
        if !screening.max_excess_sigma.is_finite() || screening.max_excess_sigma <= 0.0 {
            return Err(Error::Calibration(
                "dark level screening needs a positive finite sigma limit".into(),
            ));
        }
    }
    if let Some(preprocessing) = &options.experimental_flat_preprocessing {
        if kind != MasterFrameKind::Flat {
            return Err(Error::Calibration(
                "experimental spatial replacement is only supported for flat masters".into(),
            ));
        }
        preprocessing.validate()?;
    }
    if let Some(masking) = &options.flat_star_masking {
        if kind != MasterFrameKind::Flat {
            return Err(Error::Calibration(
                "star masking is only supported for flat masters".into(),
            ));
        }
        masking.validate()?;
    }
    for (index, path) in paths.iter().enumerate() {
        if paths[..index]
            .iter()
            .any(|previous| paths_refer_to_same_file(path, previous))
        {
            return Err(Error::Calibration(format!(
                "duplicate calibration input {}",
                path.display()
            )));
        }
    }
    if !options.rejection.low_sigma.is_finite()
        || options.rejection.low_sigma <= 0.0
        || !options.rejection.high_sigma.is_finite()
        || options.rejection.high_sigma <= 0.0
    {
        return Err(Error::Calibration(
            "master rejection sigmas must be positive finite numbers".into(),
        ));
    }
    if options
        .exposure_seconds
        .is_some_and(|seconds| !seconds.is_finite() || seconds <= 0.0)
    {
        return Err(Error::Calibration(
            "master exposure must be a positive finite number".into(),
        ));
    }
    match kind {
        MasterFrameKind::Bias if options.bias.is_some() || options.dark.is_some() => {
            return Err(Error::Calibration(
                "bias masters cannot use bias or dark calibration inputs".into(),
            ));
        }
        MasterFrameKind::Dark if options.dark.is_some() => {
            return Err(Error::Calibration(
                "dark masters cannot use a dark calibration input".into(),
            ));
        }
        MasterFrameKind::Flat
            if options
                .dark
                .as_ref()
                .is_some_and(|dark| dark.bias_subtracted)
                && options.bias.is_none() =>
        {
            return Err(Error::Calibration(
                "a bias-subtracted dark-flat also requires a master bias".into(),
            ));
        }
        _ => {}
    }
    Ok(())
}

struct PreparedInput {
    image: LinearImage,
    headers: Vec<(String, HeaderValue)>,
    bayer: Option<BayerLayout>,
    effective_exposure: Option<f64>,
    metadata: FrameMetadata,
    experimental_flat_samples_replaced: u64,
    unmasked_saturation_samples: u64,
    unknown_saturation: bool,
    /// The overscan trim and level applied before calibration, if any.
    overscan: Option<crate::OverscanCorrection>,
}

/// Validate and calibrate the frame read from `path`.
fn prepare_input(
    path: &Path,
    frame: Result<FitsFrame>,
    kind: MasterFrameKind,
    options: &MasterBuildOptions,
    calibration: &CalibrationMasters,
    reference: Option<&InputSignature>,
    dark_exposure: Option<f64>,
) -> Result<PreparedInput> {
    let mut frame = frame?;
    let overscan = match &options.overscan {
        Some(overscan) => frame.apply_overscan(overscan)?,
        None => None,
    };
    let metadata = frame.metadata();
    validate_raw_master_input(&metadata, kind, path)?;
    if let Some(reference) = reference {
        reference.validate(&frame, path)?;
    }
    let effective_exposure = options.exposure_seconds.or(frame.exposure_seconds);
    if kind == MasterFrameKind::Dark
        && let (Some(reference), Some(current)) = (dark_exposure, effective_exposure)
        && !close_exposure(reference, current)
    {
        return Err(Error::Calibration(format!(
            "{} has exposure {current:.6}s but the dark set uses {reference:.6}s",
            path.display()
        )));
    }
    if kind == MasterFrameKind::Dark
        && dark_exposure.is_some() != effective_exposure.is_some()
        && reference.is_some()
    {
        return Err(Error::Calibration(format!(
            "{} is missing exposure metadata present on the other dark frames; use an exposure override",
            path.display()
        )));
    }
    if kind == MasterFrameKind::Flat
        && options.bias.is_none()
        && let Some(dark) = &options.dark
        && !dark.bias_subtracted
        && let (Some(flat_exposure), Some(dark_exposure)) =
            (effective_exposure, dark.exposure_seconds)
        && !close_exposure(flat_exposure, dark_exposure)
    {
        return Err(Error::Calibration(format!(
            "{} uses a {flat_exposure:.6}s flat with a {dark_exposure:.6}s dark-flat that still contains bias; matching exposures or a master bias are required",
            path.display()
        )));
    }
    let saturation = options
        .flat_star_masking
        .as_ref()
        .map(|masking| star_masking::saturation_seeds(&frame, masking, options))
        .transpose()?;
    calibration.apply(&mut frame.image, effective_exposure, frame.bayer)?;
    if has_non_finite(&frame.image.data) {
        return Err(Error::Calibration(format!(
            "{} contains non-finite samples after calibration",
            path.display()
        )));
    }
    let experimental_flat_samples_replaced = match &options.experimental_flat_preprocessing {
        Some(preprocessing) => crate::preprocess_flat_spatial(
            &mut frame.image,
            frame.bayer,
            preprocessing,
            None,
            options.cancel.as_ref(),
        )?,
        None => 0,
    };
    let mut unmasked_saturation_samples = 0;
    let mut unknown_saturation = false;
    if let (Some(masking), Some(saturation)) = (&options.flat_star_masking, saturation) {
        unknown_saturation = !saturation.known_ceiling;
        unmasked_saturation_samples =
            star_masking::mask_stars(&mut frame.image, masking, saturation, options)?;
    }
    if kind == MasterFrameKind::Flat {
        normalize_flat_response(&mut frame.image).map_err(|error| {
            if options.flat_star_masking.is_some() {
                Error::FlatStarMasking(format!(
                    "{} has no usable normalization after masking: {error}",
                    path.display()
                ))
            } else {
                error
            }
        })?;
    }
    if options.flat_star_masking.is_none() && has_non_finite(&frame.image.data) {
        return Err(Error::Calibration(format!(
            "{} contains non-finite samples after calibration",
            path.display()
        )));
    }
    Ok(PreparedInput {
        image: frame.image,
        headers: frame.headers,
        bayer: frame.bayer,
        effective_exposure,
        metadata,
        experimental_flat_samples_replaced,
        unmasked_saturation_samples,
        unknown_saturation,
        overscan,
    })
}

fn validate_raw_master_input(
    metadata: &FrameMetadata,
    kind: MasterFrameKind,
    path: &Path,
) -> Result<()> {
    if metadata.is_master {
        return Err(Error::Calibration(format!(
            "{} is already an integrated calibration master; raw calibration inputs are required",
            path.display()
        )));
    }
    if metadata.calibration_state.is_calibrated() {
        return Err(Error::Calibration(format!(
            "{} declares prior calibration; applying master-build calibration again would double-calibrate it",
            path.display()
        )));
    }
    let role_matches = match kind {
        MasterFrameKind::Bias => metadata.role == FrameSourceRole::Bias,
        MasterFrameKind::Dark => matches!(
            metadata.role,
            FrameSourceRole::Dark | FrameSourceRole::DarkFlat
        ),
        MasterFrameKind::Flat => metadata.role == FrameSourceRole::Flat,
    };
    if metadata.role != FrameSourceRole::Unknown && !role_matches {
        return Err(Error::Calibration(format!(
            "{} is a {} frame, not a raw {} calibration input",
            path.display(),
            metadata.role.as_str(),
            kind.as_str()
        )));
    }
    Ok(())
}

/// Whether two exposures are the same exposure.
///
/// Deferred to `seiza-calibration` rather than decided here. This crate asks
/// the question of frames going into one master, and selection asks it of a
/// dark against a light; when the two had their own answers they disagreed by
/// six times at five minutes, so a set could build cleanly while containing a
/// frame selection would have refused.
fn close_exposure(left: f64, right: f64) -> bool {
    let tolerances = seiza_calibration::MatchTolerances::default();
    let allowed = seiza_calibration::exposure_tolerance(Some(left), Some(right), &tolerances);
    (left - right).abs() <= allowed
}

/// What every frame in one master must have in common: the same sensor
/// geometry and the same acquisition headers.
///
/// Not to be confused with `seiza_calibration::FrameSignature`, which answers
/// a different question — whether a *calibration* frame suits a *light*. This
/// one asks whether a set is internally consistent, and compares raw header
/// text rather than parsed settings.
#[derive(Clone, Debug)]
struct InputSignature {
    width: usize,
    height: usize,
    channels: usize,
    bayer: Option<BayerLayout>,
    kind: MasterFrameKind,
    source_metadata: FrameMetadata,
    metadata: Vec<(&'static str, ComparableHeader)>,
}

impl InputSignature {
    fn from_frame(frame: &PreparedInput, kind: MasterFrameKind) -> Self {
        let mut keys = vec![
            "INSTRUME", "CAMERA", "XBINNING", "YBINNING", "CCDXBIN", "CCDYBIN", "XPIXSZ", "YPIXSZ",
            "GAIN", "EGAIN", "OFFSET", "CCD-TEMP", "SET-TEMP", "READOUTM",
        ];
        if kind == MasterFrameKind::Flat {
            keys.push("FILTER");
        }
        let metadata = keys
            .into_iter()
            .filter_map(|key| header(&frame.headers, key).map(|value| (key, value.into())))
            .collect();
        Self {
            width: frame.image.width,
            height: frame.image.height,
            channels: frame.image.channels,
            bayer: frame.bayer,
            kind,
            source_metadata: frame.metadata.clone(),
            metadata,
        }
    }

    fn validate(&self, frame: &FitsFrame, path: &Path) -> Result<()> {
        if self.width != frame.image.width
            || self.height != frame.image.height
            || self.channels != frame.image.channels
        {
            return Err(Error::Calibration(format!(
                "{} is {}x{}x{} but the calibration set is {}x{}x{}",
                path.display(),
                frame.image.width,
                frame.image.height,
                frame.image.channels,
                self.width,
                self.height,
                self.channels
            )));
        }
        if self.bayer != frame.bayer {
            return Err(Error::Calibration(format!(
                "{} has a different Bayer layout from the calibration set",
                path.display()
            )));
        }
        let metadata = frame.metadata();
        if self.source_metadata.role != FrameSourceRole::Unknown
            && metadata.role != FrameSourceRole::Unknown
            && self.source_metadata.role != metadata.role
        {
            return Err(Error::Calibration(format!(
                "{} has role {} but the calibration set uses {} frames",
                path.display(),
                metadata.role.as_str(),
                self.source_metadata.role.as_str()
            )));
        }
        if !seiza_calibration::sensor_consistent(
            &self.source_metadata.signature,
            &metadata.signature,
        ) {
            return Err(Error::Calibration(format!(
                "{} has incompatible sensor or readout metadata",
                path.display()
            )));
        }
        if self.kind == MasterFrameKind::Flat {
            let tolerances = seiza_calibration::MatchTolerances::default();
            if !seiza_calibration::optics_consistent(
                &self.source_metadata.signature,
                &metadata.signature,
                &tolerances,
            ) {
                return Err(Error::Calibration(format!(
                    "{} has incompatible optical metadata",
                    path.display()
                )));
            }
        }
        for (key, expected) in &self.metadata {
            let Some(actual) = header(&frame.headers, key) else {
                continue;
            };
            let actual = ComparableHeader::from(actual);
            if !expected.compatible_with(&actual, key) {
                return Err(Error::Calibration(format!(
                    "{} has incompatible {key} metadata ({actual} instead of {expected})",
                    path.display()
                )));
            }
        }
        Ok(())
    }
}

fn header<'a>(headers: &'a [(String, HeaderValue)], key: &str) -> Option<&'a HeaderValue> {
    headers
        .iter()
        .find(|(candidate, _)| candidate == key)
        .map(|(_, value)| value)
}

#[derive(Clone, Debug)]
enum ComparableHeader {
    Number(f64),
    Text(String),
    Logical(bool),
}

impl ComparableHeader {
    fn compatible_with(&self, other: &Self, key: &str) -> bool {
        match (self, other) {
            (Self::Number(left), Self::Number(right)) => {
                let tolerance = if matches!(key, "CCD-TEMP" | "SET-TEMP") {
                    1.0
                } else {
                    1.0e-6_f64.max(left.abs().max(right.abs()) * 1.0e-6)
                };
                (left - right).abs() <= tolerance
            }
            (Self::Text(left), Self::Text(right)) => left.eq_ignore_ascii_case(right),
            (Self::Logical(left), Self::Logical(right)) => left == right,
            _ => false,
        }
    }
}

impl From<&HeaderValue> for ComparableHeader {
    fn from(value: &HeaderValue) -> Self {
        if let Some(number) = value.as_f64() {
            Self::Number(number)
        } else if let Some(value) = value.as_bool() {
            Self::Logical(value)
        } else if let Some(value) = value.as_str() {
            Self::Text(value.trim().to_string())
        } else {
            Self::Text(format!("{value:?}"))
        }
    }
}

impl std::fmt::Display for ComparableHeader {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Number(value) => write!(formatter, "{value}"),
            Self::Text(value) => formatter.write_str(value),
            Self::Logical(value) => write!(formatter, "{value}"),
        }
    }
}

/// Pixels one rayon task takes in the per-pixel master loops.
///
/// No pixel reads another and each sees its frames in the same order, so any
/// split gives the serial loop's results bit for bit; the size only keeps the
/// scheduling cost small next to the work.
const PIXEL_CHUNK: usize = 16 * 1024;

/// Whether any sample is NaN or infinite. Each chunk is scanned in full,
/// which lets the scan vectorize; no further chunks start once one finds a
/// bad sample.
fn has_non_finite(samples: &[f32]) -> bool {
    samples.par_chunks(PIXEL_CHUNK).any(|chunk| {
        chunk
            .iter()
            .fold(false, |found, value| found | !value.is_finite())
    })
}

/// Fold one frame into each pixel's running mean and sum of squared
/// deviations (Welford). `count` is the number of frames folded so far,
/// this one included.
fn accumulate_frame(mean: &mut [f32], m2: &mut [f32], values: &[f32], count: f32) {
    debug_assert!(mean.len() == m2.len() && mean.len() == values.len());
    mean.par_chunks_mut(PIXEL_CHUNK)
        .zip(m2.par_chunks_mut(PIXEL_CHUNK))
        .zip(values.par_chunks(PIXEL_CHUNK))
        .for_each(|((mean, m2), values)| {
            for ((mean, m2), &value) in mean.iter_mut().zip(m2).zip(values) {
                let delta = value - *mean;
                *mean += delta / count;
                *m2 += delta * (value - *mean);
            }
        });
}

/// Clip one frame against each pixel's leave-one-out statistics from the
/// first pass and fold the samples it keeps into the running clipped mean.
/// Returns how many samples the frame kept and how many it lost.
fn integrate_frame(
    integrated: &mut [f32],
    accepted_counts: &mut [u32],
    values: &[f32],
    mean: &[f32],
    m2: &[f32],
    count: usize,
    rejection: MasterRejectionOptions,
) -> Result<(u64, u64)> {
    debug_assert!(
        [accepted_counts.len(), values.len(), mean.len(), m2.len()]
            .iter()
            .all(|&length| length == integrated.len())
    );
    integrated
        .par_chunks_mut(PIXEL_CHUNK)
        .zip(accepted_counts.par_chunks_mut(PIXEL_CHUNK))
        .zip(values.par_chunks(PIXEL_CHUNK))
        .zip(mean.par_chunks(PIXEL_CHUNK).zip(m2.par_chunks(PIXEL_CHUNK)))
        .map(|(((integrated, counts), values), (mean, m2))| {
            let mut accepted = 0_u64;
            let mut rejected = 0_u64;
            for index in 0..integrated.len() {
                let value = values[index];
                if rejects_sample(value, mean[index], m2[index], count, rejection) {
                    rejected += 1;
                    continue;
                }
                let sample_count = counts[index]
                    .checked_add(1)
                    .ok_or_else(|| Error::Calibration("too many calibration frames".into()))?;
                counts[index] = sample_count;
                integrated[index] += (value - integrated[index]) / sample_count as f32;
                accepted += 1;
            }
            Ok((accepted, rejected))
        })
        .try_reduce(
            || (0, 0),
            |left, right| Ok((left.0 + right.0, left.1 + right.1)),
        )
}

/// Give every pixel whose samples were all clipped its unclipped mean, and
/// count them.
fn fall_back_to_mean(integrated: &mut [f32], accepted_counts: &[u32], mean: &[f32]) -> u64 {
    integrated
        .par_chunks_mut(PIXEL_CHUNK)
        .zip(accepted_counts.par_chunks(PIXEL_CHUNK))
        .zip(mean.par_chunks(PIXEL_CHUNK))
        .map(|((integrated, counts), mean)| {
            let mut fallback = 0_u64;
            for ((value, count), mean) in integrated.iter_mut().zip(counts).zip(mean) {
                if *count == 0 {
                    *value = *mean;
                    fallback += 1;
                }
            }
            fallback
        })
        .sum()
}

fn rejects_sample(
    value: f32,
    mean: f32,
    m2: f32,
    count: usize,
    options: MasterRejectionOptions,
) -> bool {
    if count < 3 {
        return false;
    }
    let count = count as f64;
    let value = f64::from(value);
    let mean = f64::from(mean);
    let other_count = count - 1.0;
    let other_mean = (count * mean - value) / other_count;
    let other_m2 = (f64::from(m2) - (value - mean) * (value - other_mean)).max(0.0);
    let sigma = (other_m2 / (other_count - 1.0)).sqrt();
    let residual = value - other_mean;
    if sigma <= f64::EPSILON {
        let tolerance = f64::from(f32::EPSILON) * other_mean.abs().max(1.0) * 8.0;
        return residual.abs() > tolerance;
    }
    residual < -f64::from(options.low_sigma) * sigma
        || residual > f64::from(options.high_sigma) * sigma
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        StackSnapshot, write_fits_f32, write_master_fits_f32, write_processed_image_fits_f32,
    };
    use seiza_fits::WriteHeaderCard;

    /// The bias/dark loops as they ran on one thread before the per-pixel
    /// work moved onto rayon, kept to show the parallel kernels change no bit.
    mod serial {
        use super::super::{MasterRejectionOptions, rejects_sample};
        use crate::{Error, Result};

        pub fn accumulate(mean: &mut [f32], m2: &mut [f32], values: Vec<f32>, count: f32) {
            for ((mean, m2), value) in mean.iter_mut().zip(m2.iter_mut()).zip(values) {
                let delta = value - *mean;
                *mean += delta / count;
                *m2 += delta * (value - *mean);
            }
        }

        pub fn integrate(
            integrated: &mut [f32],
            accepted_counts: &mut [u32],
            values: &[f32],
            mean: &[f32],
            m2: &[f32],
            count: usize,
            rejection: MasterRejectionOptions,
        ) -> Result<(u64, u64)> {
            let mut frame_accepted = 0_u64;
            let mut frame_rejected = 0_u64;
            for index in 0..integrated.len() {
                let value = values[index];
                if rejects_sample(value, mean[index], m2[index], count, rejection) {
                    frame_rejected += 1;
                    continue;
                }
                let sample_count = accepted_counts[index]
                    .checked_add(1)
                    .ok_or_else(|| Error::Calibration("too many calibration frames".into()))?;
                accepted_counts[index] = sample_count;
                integrated[index] += (value - integrated[index]) / sample_count as f32;
                frame_accepted += 1;
            }
            Ok((frame_accepted, frame_rejected))
        }

        pub fn fall_back(integrated: &mut [f32], accepted_counts: &[u32], mean: &[f32]) -> u64 {
            let mut fallback_pixels = 0_u64;
            for (index, (value, count)) in integrated.iter_mut().zip(accepted_counts).enumerate() {
                if *count == 0 {
                    *value = mean[index];
                    fallback_pixels += 1;
                }
            }
            fallback_pixels
        }
    }

    /// Frames with sensor noise, hot pixels, transient outliers, flat
    /// stretches whose leave-one-out sigma is zero, and a pixel no frame
    /// agrees on — every branch of the two-pass leave-one-out integration.
    fn noisy_dark_frames(frames: usize, pixels: usize) -> Vec<Vec<f32>> {
        let mut state = 0x9e37_79b9_7f4a_7c15_u64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 40) as f32 / (1_u64 << 24) as f32
        };
        (0..frames)
            .map(|frame| {
                (0..pixels)
                    .map(|pixel| {
                        let noise = next() * 6.0 - 3.0;
                        match pixel % 101 {
                            // Identical in every frame: zero sigma.
                            0 => 812.5,
                            // A transient in one frame.
                            1 if frame == 2 => 4000.0 + noise,
                            // Each frame wildly different.
                            2 => frame as f32 * 1.0e4 + noise,
                            // Hot pixel.
                            3 => 9000.0 + noise,
                            _ => 800.0 + (pixel % 7) as f32 + noise,
                        }
                    })
                    .collect()
            })
            .collect()
    }

    #[test]
    fn parallel_bias_and_dark_loops_match_the_serial_loops_bit_for_bit() {
        // Uneven chunks: the split must not matter, including at the seams.
        let pixels = 3 * PIXEL_CHUNK + 123;
        for (frames, sigma) in [(2, 3.0), (3, 3.0), (7, 3.0), (7, 0.2), (12, 1.0)] {
            let inputs = noisy_dark_frames(frames, pixels);
            let rejection = MasterRejectionOptions {
                low_sigma: sigma,
                high_sigma: sigma,
            };

            let (mut mean, mut m2) = (vec![0.0; pixels], vec![0.0; pixels]);
            let (mut serial_mean, mut serial_m2) = (vec![0.0; pixels], vec![0.0; pixels]);
            for (index, values) in inputs.iter().enumerate() {
                let count = (index + 1) as f32;
                accumulate_frame(&mut mean, &mut m2, values, count);
                serial::accumulate(&mut serial_mean, &mut serial_m2, values.clone(), count);
            }
            let bits = |values: &[f32]| {
                values
                    .iter()
                    .map(|value| value.to_bits())
                    .collect::<Vec<_>>()
            };
            assert_eq!(bits(&mean), bits(&serial_mean));
            assert_eq!(bits(&m2), bits(&serial_m2));

            let (mut integrated, mut counts) = (vec![0.0; pixels], vec![0_u32; pixels]);
            let (mut serial_integrated, mut serial_counts) =
                (vec![0.0; pixels], vec![0_u32; pixels]);
            let mut rejected = 0;
            for values in &inputs {
                let tally = integrate_frame(
                    &mut integrated,
                    &mut counts,
                    values,
                    &mean,
                    &m2,
                    frames,
                    rejection,
                )
                .unwrap();
                let serial_tally = serial::integrate(
                    &mut serial_integrated,
                    &mut serial_counts,
                    values,
                    &mean,
                    &m2,
                    frames,
                    rejection,
                )
                .unwrap();
                assert_eq!(tally, serial_tally);
                rejected += tally.1;
            }
            assert_eq!(counts, serial_counts);
            let fallback = fall_back_to_mean(&mut integrated, &counts, &mean);
            let serial_fallback = serial::fall_back(&mut serial_integrated, &serial_counts, &mean);
            assert_eq!(fallback, serial_fallback);
            assert_eq!(bits(&integrated), bits(&serial_integrated));
            // The inputs reach the branches they were built for.
            if frames >= 3 {
                assert!(
                    rejected > 0,
                    "{frames} frames at {sigma} sigma rejected nothing"
                );
            }
            if sigma < 1.0 {
                assert!(
                    fallback > 0,
                    "{frames} frames at {sigma} sigma never fell back"
                );
            }
        }
    }

    #[test]
    fn non_finite_samples_are_found_in_any_chunk() {
        let mut samples = vec![1.0_f32; 2 * PIXEL_CHUNK + 5];
        assert!(!has_non_finite(&samples));
        for (index, value) in [
            (0, f32::NAN),
            (PIXEL_CHUNK, f32::INFINITY),
            (2 * PIXEL_CHUNK + 4, f32::NEG_INFINITY),
        ] {
            samples[index] = value;
            assert!(has_non_finite(&samples), "{value} at {index}");
            samples[index] = 1.0;
        }
    }

    fn write_image(path: &std::path::Path, values: &[f32]) {
        write_sized_image(path, 2, 2, values);
    }

    fn write_sized_image(path: &std::path::Path, width: usize, height: usize, values: &[f32]) {
        let image = LinearImage::new(width, height, 1, values.to_vec()).unwrap();
        let samples = width * height;
        let snapshot = StackSnapshot {
            variance: LinearImage::new(width, height, 1, vec![0.0; samples]).unwrap(),
            coverage: vec![1; samples],
            weight_sum: None,
            rejected_samples: vec![0; samples],
            image,
            accepted_frames: 1,
            rejected_frames: 0,
            acquisition: Default::default(),
        };
        write_fits_f32(path, &snapshot, &[]).unwrap();
    }

    fn write_tagged_image(path: &Path, cards: Vec<WriteHeaderCard>) {
        let image = LinearImage::new(2, 2, 1, vec![100.0; 4]).unwrap();
        write_processed_image_fits_f32(path, &image, &[], &cards).unwrap();
    }

    #[test]
    fn leave_one_out_clipping_rejects_a_single_outlier_in_small_sets() {
        let values = [10.0_f32, 10.0, 1000.0];
        let mean = values.iter().sum::<f32>() / values.len() as f32;
        let m2 = values
            .iter()
            .map(|value| (*value - mean).powi(2))
            .sum::<f32>();
        assert!(!rejects_sample(
            values[0],
            mean,
            m2,
            values.len(),
            MasterRejectionOptions::default()
        ));
        assert!(rejects_sample(
            values[2],
            mean,
            m2,
            values.len(),
            MasterRejectionOptions::default()
        ));
    }

    #[test]
    fn two_frame_sets_are_averaged_without_clipping() {
        assert!(!rejects_sample(
            100.0,
            50.5,
            4900.5,
            2,
            MasterRejectionOptions::default()
        ));
    }

    #[test]
    fn rejects_duplicate_source_paths() {
        let path = PathBuf::from("same.fits");
        let error = build_master_from_fits(
            &[path.clone(), path],
            MasterFrameKind::Bias,
            &MasterBuildOptions::default(),
        )
        .unwrap_err();
        assert!(error.to_string().contains("duplicate calibration input"));
    }

    #[test]
    fn raw_master_build_rejects_wrong_roles_masters_and_preprocessed_inputs() {
        let directory = tempfile::tempdir().unwrap();
        for (name, cards, expected) in [
            (
                "light",
                vec![WriteHeaderCard::new(
                    "IMAGETYP",
                    HeaderValue::String("LIGHT".into()),
                )],
                "not a raw bias",
            ),
            (
                "master",
                vec![WriteHeaderCard::new(
                    "SEIZAMST",
                    HeaderValue::String("BIAS".into()),
                )],
                "already an integrated calibration master",
            ),
            (
                "processed",
                vec![
                    WriteHeaderCard::new("IMAGETYP", HeaderValue::String("BIAS".into())),
                    WriteHeaderCard::new("BIASSUB", HeaderValue::Logical(true)),
                ],
                "double-calibrate",
            ),
        ] {
            let first = directory.path().join(format!("{name}-1.fits"));
            let second = directory.path().join(format!("{name}-2.fits"));
            write_tagged_image(&first, cards.clone());
            write_tagged_image(&second, cards);
            let error = build_master_from_fits(
                &[first, second],
                MasterFrameKind::Bias,
                &MasterBuildOptions::default(),
            )
            .unwrap_err()
            .to_string();
            assert!(error.contains(expected), "{error}");
        }
    }

    #[test]
    fn a_flat_from_another_night_is_set_aside_not_fatal() {
        // Drawn from a real library: C925 flats, filter R, focal length
        // 2350 mm on every night — but one frame's rotator angle sits well
        // past the rotation tolerance, on the other side of a real re-frame.
        // (The night that motivated this was 1.23° of re-homing scatter,
        // which the widened default now rightly accepts; the mechanism under
        // test is the same either way.)
        //
        // The build used to compare each frame against the first and refuse
        // the whole master on the first disagreement, so eight good frames
        // were lost to one from the wrong night.
        let directory = tempfile::tempdir().unwrap();
        let flat = |name: &str, angle: f64| {
            let path = directory.path().join(name);
            write_tagged_image(
                &path,
                vec![
                    WriteHeaderCard::new("IMAGETYP", HeaderValue::String("FLAT".into())),
                    WriteHeaderCard::new("FILTER", HeaderValue::String("R".into())),
                    WriteHeaderCard::new("FOCALLEN", HeaderValue::Float(2350.0)),
                    WriteHeaderCard::new("ROTATANG", HeaderValue::Float(angle)),
                ],
            );
            path
        };
        let paths = vec![
            flat("flat-0.fits", 101.99),
            flat("flat-1.fits", 101.99),
            flat("stray.fits", 106.80),
            flat("flat-2.fits", 101.99),
        ];

        let master = build_master_from_fits(
            &paths,
            MasterFrameKind::Flat,
            &MasterBuildOptions::default(),
        )
        .expect("one frame from another night must not cost the master");

        assert_eq!(master.input_frames, 3, "the three coherent flats combined");
        assert_eq!(master.skipped_inputs.len(), 1);
        assert_eq!(master.skipped_inputs[0].path, paths[2]);
        assert!(
            master.skipped_inputs[0].reason.contains("optical"),
            "the reason must say why: {}",
            master.skipped_inputs[0].reason
        );
        assert_eq!(
            master.input_statistics.len(),
            3,
            "per-input statistics cover exactly the frames that combined"
        );

        // Each used path pairs with its own tally; the stray has none.
        let inputs = master.accepted_inputs(&paths).unwrap();
        assert_eq!(
            inputs.iter().map(|(path, _)| path).collect::<Vec<_>>(),
            [&paths[0], &paths[1], &paths[3]]
        );
        assert_eq!(inputs[2].1, master.input_statistics[2]);
        // A request the build did not make cannot be accounted for.
        let error = master.accepted_inputs(&paths[..3]).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("3 requested, 3 accepted, and 1 skipped"),
            "{error}"
        );
        let mut swapped = paths.clone();
        swapped[2] = directory.path().join("elsewhere.fits");
        let error = master.accepted_inputs(&swapped).unwrap_err();
        assert!(error.to_string().contains("occurs 0 times"), "{error}");
    }

    #[test]
    fn conflicting_side_or_mechanical_position_on_a_later_flat_survives_master_io() {
        use crate::calibration::meridian::{PierSide, pier_side};
        let directory = tempfile::tempdir().unwrap();
        let paths = [
            directory.path().join("first.fits"),
            directory.path().join("second.fits"),
        ];
        let image = LinearImage::new(2, 2, 1, vec![80.0, 100.0, 120.0, 100.0]).unwrap();
        for mechanical in [false, true] {
            for (i, path) in paths.iter().enumerate() {
                let side = if i == 0 || mechanical { "East" } else { "West" };
                let key = if i == 1 && mechanical {
                    "ROTPOS"
                } else {
                    "ROTATOR"
                };
                write_processed_image_fits_f32(
                    path,
                    &image,
                    &[],
                    &[
                        WriteHeaderCard::new("IMAGETYP", HeaderValue::String("FLAT".into())),
                        WriteHeaderCard::new("PIERSIDE", HeaderValue::String(side.into())),
                        WriteHeaderCard::new(key, HeaderValue::Float(45.0)),
                    ],
                )
                .unwrap();
            }
            let master = build_master_from_fits(
                &paths,
                MasterFrameKind::Flat,
                &MasterBuildOptions::default(),
            )
            .unwrap();
            let output = directory.path().join("master.fits");
            write_master_fits_f32(&output, &master).unwrap();
            let reopened = FitsFrame::open(&output).unwrap();
            assert_eq!(reopened.metadata().signature.rotation_deg, Some(45.0));
            assert_eq!(pier_side(&reopened), Some(PierSide::Blocked));
        }
    }

    #[test]
    fn written_flat_master_preserves_matching_metadata_and_reloads_for_its_light() {
        let directory = tempfile::tempdir().unwrap();
        let first = directory.path().join("flat-001.fits");
        let second = directory.path().join("flat-002.fits");
        let light_path = directory.path().join("light.fits");
        let master_path = directory.path().join("master-flat.fits");
        let acquisition_cards =
            |role: &str, exposure: f64, captured: &str| -> Vec<WriteHeaderCard> {
                vec![
                    WriteHeaderCard::new("IMAGETYP", HeaderValue::String(role.into())),
                    WriteHeaderCard::new("CAMERA", HeaderValue::String("ASI2600MM Pro".into())),
                    WriteHeaderCard::new("TELESCOP", HeaderValue::String("C925".into())),
                    WriteHeaderCard::new("CCDXBIN", HeaderValue::Integer(1)),
                    WriteHeaderCard::new("CCDYBIN", HeaderValue::Integer(1)),
                    WriteHeaderCard::new("GAIN", HeaderValue::Integer(100)),
                    WriteHeaderCard::new("OFFSET", HeaderValue::Integer(50)),
                    WriteHeaderCard::new("READMODE", HeaderValue::Integer(2)),
                    WriteHeaderCard::new("BAYERPAT", HeaderValue::String("RGGB".into())),
                    WriteHeaderCard::new("XBAYROFF", HeaderValue::Integer(0)),
                    WriteHeaderCard::new("YBAYROFF", HeaderValue::Integer(0)),
                    WriteHeaderCard::new("FILTER", HeaderValue::String("R".into())),
                    WriteHeaderCard::new("FOCALLEN", HeaderValue::Float(2350.0)),
                    // The normalizer prefers FOCALLEN. The written master
                    // must not carry this contradictory alias beside it.
                    WriteHeaderCard::new("FOCAL", HeaderValue::Float(1200.0)),
                    WriteHeaderCard::new("ROTATOR", HeaderValue::Float(101.99)),
                    WriteHeaderCard::new("EXPTIME", HeaderValue::Float(0.0)),
                    WriteHeaderCard::new("PIERSIDE", HeaderValue::String("East".into())),
                    WriteHeaderCard::new("EXPOSURE", HeaderValue::Float(exposure)),
                    WriteHeaderCard::new("SET-TEMP", HeaderValue::Float(-10.0)),
                    WriteHeaderCard::new("DATE-AVG", HeaderValue::String(captured.into())),
                ]
            };
        let flat = LinearImage::new(2, 2, 1, vec![80.0, 100.0, 120.0, 100.0]).unwrap();
        for path in [&first, &second] {
            write_processed_image_fits_f32(
                path,
                &flat,
                &[],
                &acquisition_cards("FLAT", 2.0, "2026-08-20T04:00:00Z"),
            )
            .unwrap();
        }
        let light = LinearImage::new(2, 2, 1, vec![800.0, 1000.0, 1200.0, 1000.0]).unwrap();
        write_processed_image_fits_f32(
            &light_path,
            &light,
            &[],
            &acquisition_cards("LIGHT", 60.0, "2026-08-20T05:00:00Z"),
        )
        .unwrap();

        let source_signature = FitsFrame::open(&first).unwrap().metadata().signature;
        let master = build_master_from_fits(
            &[first, second],
            MasterFrameKind::Flat,
            &MasterBuildOptions::default(),
        )
        .unwrap();
        write_master_fits_f32(&master_path, &master).unwrap();

        let written = FitsFrame::open(&master_path).unwrap();
        assert_eq!(written.exposure_seconds, Some(2.0));
        assert_eq!(
            header(&written.headers, "REJMETH").and_then(HeaderValue::as_str),
            Some("NONE")
        );
        assert_eq!(
            written.metadata().signature,
            source_signature,
            "the persisted master must retain every normalized acquisition field"
        );
        let focal_cards = written
            .headers
            .iter()
            .filter(|(key, _)| matches!(key.as_str(), "FOCALLEN" | "FOCALLENGTH" | "FOCAL"))
            .count();
        assert_eq!(focal_cards, 1, "semantic aliases must not be duplicated");
        assert_eq!(
            written
                .headers
                .iter()
                .find(|(key, _)| key == "FOCALLEN")
                .and_then(|(_, value)| value.as_f64()),
            Some(2350.0),
            "alias priority must match metadata normalization"
        );

        let calibration =
            CalibrationMasters::from_fits_paths(None, None, Some(&master_path), None).unwrap();
        let mut light = FitsFrame::open(&light_path).unwrap();
        calibration.validate_light_frame(&light).unwrap();
        let mut flipped = light.clone();
        for (key, value) in &mut flipped.headers {
            match key.as_str() {
                "PIERSIDE" => *value = HeaderValue::String("West".into()),
                "ROTATOR" => *value = HeaderValue::Float(281.99),
                _ => {}
            }
        }
        calibration.validate_light_frame(&flipped).unwrap();
        calibration
            .apply(&mut light.image, light.exposure_seconds, light.bayer)
            .unwrap();
        assert!(
            light
                .image
                .data
                .iter()
                .all(|sample| (*sample - 1000.0).abs() < 1.0e-3),
            "the reloaded master must apply to the originating optical train"
        );
    }

    #[test]
    fn a_master_is_never_built_from_one_surviving_frame() {
        // Setting frames aside must not slide into integrating a single
        // frame and calling it a master: rejection has nothing to compare.
        let directory = tempfile::tempdir().unwrap();
        let flat = |name: &str, angle: f64| {
            let path = directory.path().join(name);
            write_tagged_image(
                &path,
                vec![
                    WriteHeaderCard::new("IMAGETYP", HeaderValue::String("FLAT".into())),
                    WriteHeaderCard::new("FILTER", HeaderValue::String("R".into())),
                    WriteHeaderCard::new("ROTATANG", HeaderValue::Float(angle)),
                ],
            );
            path
        };
        let paths = vec![
            flat("keep.fits", 10.0),
            flat("stray-a.fits", 90.0),
            flat("stray-b.fits", 200.0),
        ];

        let error = build_master_from_fits(
            &paths,
            MasterFrameKind::Flat,
            &MasterBuildOptions::default(),
        )
        .unwrap_err()
        .to_string();
        assert!(error.contains("only 1 of 3"), "{error}");
    }

    #[test]
    fn raw_dark_master_does_not_mix_dark_and_dark_flat_roles() {
        let directory = tempfile::tempdir().unwrap();
        let dark = directory.path().join("dark.fits");
        let dark_flat = directory.path().join("dark-flat.fits");
        let cards = |role: &str| {
            vec![
                WriteHeaderCard::new("IMAGETYP", HeaderValue::String(role.into())),
                WriteHeaderCard::new("EXPTIME", HeaderValue::Float(2.0)),
            ]
        };
        write_tagged_image(&dark, cards("DARK"));
        write_tagged_image(&dark_flat, cards("DARKFLAT"));

        let error = build_master_from_fits(
            &[dark, dark_flat],
            MasterFrameKind::Dark,
            &MasterBuildOptions::default(),
        )
        .unwrap_err()
        .to_string();
        assert!(error.contains("role dark-flat"), "{error}");
    }

    /// A 32x32 dark at `level` with a fixed noise pattern of about 4 ADU,
    /// plus `leak` ADU of light that falls off toward the corners.
    fn write_dark(path: &Path, level: f32, leak: f32) {
        let values: Vec<f32> = (0..32 * 32)
            .map(|index| {
                let (x, y) = ((index % 32) as f32 - 15.5, (index / 32) as f32 - 15.5);
                let noise = ((index * 37 + 11) % 17) as f32 * 0.6 - 4.8;
                let falloff = 1.0 - 0.06 * (x * x + y * y) / (2.0 * 15.5 * 15.5);
                level + noise + leak * falloff
            })
            .collect();
        write_sized_image(path, 32, 32, &values);
    }

    #[test]
    fn dark_screening_sets_aside_frames_that_caught_light() {
        let directory = tempfile::tempdir().unwrap();
        // Dawn through an open roof: the level climbs frame by frame.
        let leaks = [0.0, 0.5, 0.0, 40.0, 400.0];
        let paths: Vec<PathBuf> = leaks
            .iter()
            .enumerate()
            .map(|(index, &leak)| {
                let path = directory.path().join(format!("dark-{index}.fits"));
                write_dark(&path, 503.0, leak);
                path
            })
            .collect();

        let unscreened = build_master_from_fits(
            &paths,
            MasterFrameKind::Dark,
            &MasterBuildOptions::default(),
        )
        .unwrap();
        assert_eq!(unscreened.input_frames, 5);
        assert!(unscreened.skipped_inputs.is_empty());

        let options = MasterBuildOptions {
            dark_level_screening: Some(DarkLevelScreening::default()),
            ..MasterBuildOptions::default()
        };
        let screened = build_master_from_fits(&paths, MasterFrameKind::Dark, &options).unwrap();
        assert_eq!(screened.input_frames, 3);
        let skipped: Vec<&Path> = screened
            .skipped_inputs
            .iter()
            .map(|skipped| skipped.path.as_path())
            .collect();
        assert_eq!(skipped, [paths[3].as_path(), paths[4].as_path()]);
        assert!(
            screened.skipped_inputs[0].reason.starts_with("stray light"),
            "{}",
            screened.skipped_inputs[0].reason
        );
        let level = |master: &MasterFrame| {
            master.image.data.iter().sum::<f32>() / master.image.data.len() as f32
        };
        assert!(
            (level(&screened) - 503.2).abs() < 0.5,
            "{}",
            level(&screened)
        );
        // Robust temporal clipping also removes both minority leak levels
        // here; screening still records and excludes the contaminated frames.
        assert!(
            (level(&unscreened) - level(&screened)).abs() < 0.5,
            "unscreened {}, screened {}",
            level(&unscreened),
            level(&screened)
        );
    }

    #[test]
    fn dark_screening_replays_a_dawn_leak() {
        // Raw levels of the 300 s darks one rig used for 2026-09-15 lights:
        // three clean frames from an earlier morning, then a dawn series
        // whose level climbs as the sky brightens.
        let level = |level, sigma| DarkLevel { level, sigma };
        let levels = [
            level(504.0, 4.4),
            level(504.0, 4.4),
            level(505.0, 4.4),
            level(588.0, 19.3),
            level(774.0, 34.1),
            level(1172.0, 53.4),
        ];
        let verdicts = screen_dark_levels(&levels, DarkLevelScreening::default());
        let rejected: Vec<bool> = verdicts.iter().map(Option::is_some).collect();
        assert_eq!(rejected, [false, false, false, true, true, true]);
        assert!(verdicts[3].as_deref().unwrap().contains("84.0 above"));
        assert!(screen_dark_levels(&[], DarkLevelScreening::default()).is_empty());
    }

    #[test]
    fn dark_screening_keeps_a_steady_set_and_refuses_other_kinds() {
        let directory = tempfile::tempdir().unwrap();
        let paths: Vec<PathBuf> = (0..4)
            .map(|index| {
                let path = directory.path().join(format!("dark-{index}.fits"));
                // A cooler settling adds a little dark current, well inside
                // the noise.
                write_dark(&path, 503.0 + index as f32 * 0.5, 0.0);
                path
            })
            .collect();
        let options = MasterBuildOptions {
            dark_level_screening: Some(DarkLevelScreening::default()),
            ..MasterBuildOptions::default()
        };
        let master = build_master_from_fits(&paths, MasterFrameKind::Dark, &options).unwrap();
        assert_eq!(master.input_frames, 4);
        assert!(master.skipped_inputs.is_empty());

        let error = build_master_from_fits(&paths, MasterFrameKind::Bias, &options)
            .unwrap_err()
            .to_string();
        assert!(error.contains("only supported for dark"), "{error}");
        let error = build_master_from_fits(
            &paths,
            MasterFrameKind::Dark,
            &MasterBuildOptions {
                dark_level_screening: Some(DarkLevelScreening {
                    max_excess_sigma: 0.0,
                }),
                ..MasterBuildOptions::default()
            },
        )
        .unwrap_err()
        .to_string();
        assert!(error.contains("positive finite"), "{error}");
    }

    #[test]
    fn builds_a_sigma_clipped_master_without_retaining_inputs() {
        let directory = tempfile::tempdir().unwrap();
        let paths = (0..3)
            .map(|index| directory.path().join(format!("bias-{index}.fits")))
            .collect::<Vec<_>>();
        write_image(&paths[0], &[10.0, 20.0, 30.0, 40.0]);
        write_image(&paths[1], &[10.0, 20.0, 30.0, 40.0]);
        write_image(&paths[2], &[1000.0, 20.0, 30.0, 40.0]);

        let master = build_master_from_fits(
            &paths,
            MasterFrameKind::Bias,
            &MasterBuildOptions::default(),
        )
        .unwrap();
        assert_eq!(master.image.data, [10.0, 20.0, 30.0, 40.0]);
        assert_eq!(master.rejected_samples, 1);
        assert_eq!(master.input_statistics[2].rejected_samples, 1);
        let master_path = directory.path().join("master.fits");
        write_master_fits_f32(&master_path, &master).unwrap();
        let written = FitsFrame::open(master_path).unwrap();
        assert_eq!(
            header(&written.headers, "REJMETH").and_then(HeaderValue::as_str),
            Some("LEAVE_ONE_OUT")
        );
    }

    #[test]
    fn a_cancelled_build_stops_instead_of_returning_a_master() {
        use std::sync::Arc;
        use std::sync::atomic::{AtomicUsize, Ordering};

        let directory = tempfile::tempdir().unwrap();
        let paths = (0..3)
            .map(|index| directory.path().join(format!("bias-{index}.fits")))
            .collect::<Vec<_>>();
        for path in &paths {
            write_image(path, &[10.0, 20.0, 30.0, 40.0]);
        }
        // Let the first frame through, then cancel — where an interactive
        // caller would raise the flag mid-build.
        let checks = Arc::new(AtomicUsize::new(0));
        let counter = Arc::clone(&checks);
        let options = MasterBuildOptions {
            cancel: Some(CancelSignal::new(move || {
                counter.fetch_add(1, Ordering::Relaxed) >= 1
            })),
            ..MasterBuildOptions::default()
        };

        let error = build_master_from_fits(&paths, MasterFrameKind::Bias, &options).unwrap_err();
        assert!(matches!(error, Error::Cancelled));
        // Stopped in the first pass instead of reading every input twice.
        assert_eq!(checks.load(Ordering::Relaxed), 2);
    }

    fn recorded(
        options: MasterBuildOptions,
    ) -> (
        MasterBuildOptions,
        Arc<std::sync::Mutex<Vec<MasterBuildProgress>>>,
    ) {
        let reports = Arc::new(std::sync::Mutex::new(Vec::new()));
        let options = MasterBuildOptions {
            progress: Some(MasterProgress::new({
                let reports = Arc::clone(&reports);
                move |progress| reports.lock().unwrap().push(progress)
            })),
            ..options
        };
        (options, reports)
    }

    fn stage(stage: MasterBuildStage, total: usize) -> Vec<MasterBuildProgress> {
        (0..=total)
            .map(|done| MasterBuildProgress { stage, done, total })
            .collect()
    }

    #[test]
    fn a_bias_reports_each_frame_of_both_passes() {
        let directory = tempfile::tempdir().unwrap();
        let paths = (0..3)
            .map(|index| directory.path().join(format!("bias-{index}.fits")))
            .collect::<Vec<_>>();
        for path in &paths {
            write_image(path, &[10.0, 20.0, 30.0, 40.0]);
        }
        let (options, reports) = recorded(MasterBuildOptions::default());
        build_master_from_fits(&paths, MasterFrameKind::Bias, &options).unwrap();
        let expected = [
            stage(MasterBuildStage::Read, 3),
            stage(MasterBuildStage::Integrate, 3),
        ]
        .concat();
        assert_eq!(*reports.lock().unwrap(), expected);
    }

    #[test]
    fn a_screened_dark_reports_the_reread_and_integrates_only_what_it_kept() {
        let directory = tempfile::tempdir().unwrap();
        let paths: Vec<PathBuf> = [0.0, 0.5, 0.0, 40.0, 400.0]
            .iter()
            .enumerate()
            .map(|(index, &leak)| {
                let path = directory.path().join(format!("dark-{index}.fits"));
                write_dark(&path, 503.0, leak);
                path
            })
            .collect();
        let (options, reports) = recorded(MasterBuildOptions {
            dark_level_screening: Some(DarkLevelScreening::default()),
            ..MasterBuildOptions::default()
        });
        let master = build_master_from_fits(&paths, MasterFrameKind::Dark, &options).unwrap();
        assert_eq!(master.input_frames, 3);
        let expected = [
            stage(MasterBuildStage::Read, 5),
            stage(MasterBuildStage::Reread, 3),
            stage(MasterBuildStage::Combine, 1),
        ]
        .concat();
        assert_eq!(*reports.lock().unwrap(), expected);
    }

    /// Frames are read a frame ahead on a helper thread, but a host's
    /// callbacks must still run only on the thread that called the build,
    /// in every pass: reading, the dark screen's reread, and integration.
    #[test]
    fn callbacks_run_only_on_the_building_thread() {
        let directory = tempfile::tempdir().unwrap();
        let paths: Vec<PathBuf> = [0.0, 0.5, 0.0, 40.0, 400.0]
            .iter()
            .enumerate()
            .map(|(index, &leak)| {
                let path = directory.path().join(format!("dark-{index}.fits"));
                write_dark(&path, 503.0, leak);
                path
            })
            .collect();
        let threads = Arc::new(std::sync::Mutex::new(Vec::new()));
        let record = {
            let threads = Arc::clone(&threads);
            move || threads.lock().unwrap().push(std::thread::current().id())
        };
        let options = MasterBuildOptions {
            cancel: Some(CancelSignal::new({
                let record = record.clone();
                move || {
                    record();
                    false
                }
            })),
            progress: Some(MasterProgress::new(move |_| record())),
            ..MasterBuildOptions::default()
        };
        for kind in [
            MasterFrameKind::Dark,
            MasterFrameKind::Bias,
            MasterFrameKind::Flat,
        ] {
            let options = MasterBuildOptions {
                dark_level_screening: (kind == MasterFrameKind::Dark)
                    .then(DarkLevelScreening::default),
                ..options.clone()
            };
            threads.lock().unwrap().clear();
            build_master_from_fits(&paths, kind, &options).unwrap();
            let threads = threads.lock().unwrap();
            assert!(threads.len() > paths.len(), "{kind:?}");
            assert!(
                threads
                    .iter()
                    .all(|thread| *thread == std::thread::current().id()),
                "{kind:?}"
            );
        }
    }

    /// Reading ahead must not change which frame fails, or keep a build
    /// that stopped waiting on its reader.
    #[test]
    fn a_build_stops_at_an_unreadable_frame_or_a_late_cancel() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        let directory = tempfile::tempdir().unwrap();
        let paths = (0..4)
            .map(|index| directory.path().join(format!("bias-{index}.fits")))
            .collect::<Vec<_>>();
        for path in &paths {
            write_image(path, &[10.0, 20.0, 30.0, 40.0]);
        }
        let truncated = directory.path().join("truncated.fits");
        let bytes = std::fs::read(&paths[0]).unwrap();
        std::fs::write(&truncated, &bytes[..bytes.len() / 2]).unwrap();
        let mut broken = paths.clone();
        broken.insert(2, truncated.clone());
        let (options, reports) = recorded(MasterBuildOptions::default());
        match build_master_from_fits(&broken, MasterFrameKind::Bias, &options) {
            Err(Error::FitsRead { path, .. }) => assert_eq!(path, truncated),
            other => panic!("expected a read error, got {other:?}"),
        }
        assert_eq!(
            *reports.lock().unwrap(),
            stage(MasterBuildStage::Read, 5)[..3]
        );

        // Cancel partway through the second pass, with its reader running.
        let checks = Arc::new(AtomicUsize::new(0));
        let counter = Arc::clone(&checks);
        let allowed = paths.len() + 1;
        let options = MasterBuildOptions {
            cancel: Some(CancelSignal::new(move || {
                counter.fetch_add(1, Ordering::Relaxed) >= allowed
            })),
            ..MasterBuildOptions::default()
        };
        let error = build_master_from_fits(&paths, MasterFrameKind::Bias, &options).unwrap_err();
        assert!(matches!(error, Error::Cancelled));
        assert_eq!(checks.load(Ordering::Relaxed), paths.len() + 2);
    }

    #[test]
    fn a_frame_set_aside_while_reading_still_counts_as_a_step() {
        let directory = tempfile::tempdir().unwrap();
        let flat = |name: &str, angle: f64| {
            let path = directory.path().join(name);
            write_tagged_image(
                &path,
                vec![
                    WriteHeaderCard::new("IMAGETYP", HeaderValue::String("FLAT".into())),
                    WriteHeaderCard::new("FILTER", HeaderValue::String("R".into())),
                    WriteHeaderCard::new("ROTATANG", HeaderValue::Float(angle)),
                ],
            );
            path
        };
        let paths = vec![
            flat("flat-0.fits", 101.99),
            flat("stray.fits", 106.80),
            flat("flat-1.fits", 101.99),
        ];
        let (options, reports) = recorded(MasterBuildOptions::default());
        let master = build_master_from_fits(&paths, MasterFrameKind::Flat, &options).unwrap();
        assert_eq!(master.skipped_inputs.len(), 1);
        assert_eq!(
            reports.lock().unwrap()[..4],
            stage(MasterBuildStage::Read, 3)[..]
        );
    }

    #[test]
    fn a_dark_screen_that_keeps_every_frame_reads_nothing_again() {
        let directory = tempfile::tempdir().unwrap();
        let paths: Vec<PathBuf> = (0..4)
            .map(|index| {
                let path = directory.path().join(format!("dark-{index}.fits"));
                write_dark(&path, 503.0 + index as f32 * 0.5, 0.0);
                path
            })
            .collect();
        let (options, reports) = recorded(MasterBuildOptions {
            dark_level_screening: Some(DarkLevelScreening::default()),
            ..MasterBuildOptions::default()
        });
        build_master_from_fits(&paths, MasterFrameKind::Dark, &options).unwrap();
        let expected = [
            stage(MasterBuildStage::Read, 4),
            stage(MasterBuildStage::Combine, 1),
        ]
        .concat();
        assert_eq!(*reports.lock().unwrap(), expected);
    }

    #[test]
    fn a_flat_reports_its_reads_and_then_the_combine() {
        let directory = tempfile::tempdir().unwrap();
        let paths = (0..3)
            .map(|index| directory.path().join(format!("flat-{index}.fits")))
            .collect::<Vec<_>>();
        for (index, path) in paths.iter().enumerate() {
            let level = 1000.0 + index as f32 * 10.0;
            write_image(path, &[level, level * 1.01, level * 0.99, level]);
        }
        let (options, reports) = recorded(MasterBuildOptions::default());
        build_master_from_fits(&paths, MasterFrameKind::Flat, &options).unwrap();
        let reports = reports.lock().unwrap();
        assert_eq!(reports[..4], stage(MasterBuildStage::Read, 3)[..]);
        assert!(
            reports[4..]
                .iter()
                .all(|progress| progress.stage == MasterBuildStage::Combine)
        );
        let last = reports.last().unwrap();
        assert_eq!(last.done, last.total);
        assert!(last.total >= 1);
    }

    #[test]
    fn a_signal_that_never_fires_leaves_the_build_alone() {
        let directory = tempfile::tempdir().unwrap();
        let paths = (0..2)
            .map(|index| directory.path().join(format!("bias-{index}.fits")))
            .collect::<Vec<_>>();
        for path in &paths {
            write_image(path, &[10.0, 20.0, 30.0, 40.0]);
        }
        let options = MasterBuildOptions {
            cancel: Some(CancelSignal::new(|| false)),
            ..MasterBuildOptions::default()
        };

        let master = build_master_from_fits(&paths, MasterFrameKind::Bias, &options).unwrap();
        assert_eq!(master.image.data, [10.0, 20.0, 30.0, 40.0]);
    }

    #[test]
    fn defect_suppression_removes_a_hot_pixel_every_flat_shares() {
        // A defective sensor pixel repeats identically in every flat, so
        // the across-frame clipping keeps it by construction. Only the
        // spatial pass can take it out of the integrated response.
        let directory = tempfile::tempdir().unwrap();
        let (width, height) = (16usize, 16usize);
        let hot = 7 * width + 9;
        let paths = (0..2)
            .map(|index| directory.path().join(format!("flat-{index}.fits")))
            .collect::<Vec<_>>();
        for path in &paths {
            let values: Vec<f32> = (0..width * height)
                .map(|index| {
                    let jitter = ((index * 2_654_435_761) % 31) as f32 / 31.0;
                    if index == hot {
                        5_000.0
                    } else {
                        200.0 + jitter
                    }
                })
                .collect();
            write_sized_image(path, width, height, &values);
        }

        let unsuppressed = build_master_from_fits(
            &paths,
            MasterFrameKind::Flat,
            &MasterBuildOptions::default(),
        )
        .unwrap();
        assert!(
            unsuppressed.image.data[hot] > 20.0,
            "without suppression the hot pixel dominates the response: {}",
            unsuppressed.image.data[hot]
        );
        assert_eq!(unsuppressed.defect_pixels_replaced, 0);

        let options = MasterBuildOptions {
            defect_suppression: Some(crate::cosmetic::ImpulseFilterOptions::default()),
            ..MasterBuildOptions::default()
        };
        let master = build_master_from_fits(&paths, MasterFrameKind::Flat, &options).unwrap();
        assert!(master.defect_pixels_replaced >= 1);
        assert!(
            (master.image.data[hot] - 1.0).abs() < 0.1,
            "the hot pixel must land on the smooth response: {}",
            master.image.data[hot]
        );
    }

    #[test]
    fn calibrates_and_normalizes_each_flat_before_integration() {
        let directory = tempfile::tempdir().unwrap();
        let paths = (0..2)
            .map(|index| directory.path().join(format!("flat-{index}.fits")))
            .collect::<Vec<_>>();
        write_image(&paths[0], &[110.0, 210.0, 110.0, 210.0]);
        write_image(&paths[1], &[210.0, 410.0, 210.0, 410.0]);
        let options = MasterBuildOptions {
            bias: Some(LinearImage::new(2, 2, 1, vec![10.0; 4]).unwrap()),
            ..MasterBuildOptions::default()
        };

        let master = build_master_from_fits(&paths, MasterFrameKind::Flat, &options).unwrap();
        assert!(master.bias_subtracted);
        assert!(master.normalized);
        assert_eq!(master.rejection_method, MasterRejectionMethod::None);
        for (actual, expected) in
            master
                .image
                .data
                .iter()
                .zip([2.0 / 3.0, 4.0 / 3.0, 2.0 / 3.0, 4.0 / 3.0])
        {
            assert!((actual - expected).abs() < 1.0e-5);
        }
    }

    #[test]
    fn sky_flat_clipping_removes_overlapping_moving_stars_without_erasing_response() {
        let directory = tempfile::tempdir().unwrap();
        let (width, height) = (32, 16);
        let response = (0..width * height)
            .map(|index| {
                let (x, y) = (index % width, index / width);
                if (3..6).contains(&x) && (4..7).contains(&y) {
                    0.65
                } else if x < 3 || x >= width - 3 {
                    0.8
                } else {
                    1.0
                }
            })
            .collect::<Vec<f32>>();
        let bias = (0..width * height)
            .map(|index| 20.0 + (index % 7) as f32)
            .collect::<Vec<_>>();
        let paths = (0..8)
            .map(|index| directory.path().join(format!("sky-flat-{index}.fits")))
            .collect::<Vec<_>>();
        for (frame_index, path) in paths.iter().enumerate() {
            let illumination = 600.0 + 300.0 * frame_index as f32;
            let mut data = response
                .iter()
                .zip(&bias)
                .map(|(response, bias)| illumination * response + bias + 5.0)
                .collect::<Vec<_>>();
            // A compact star moves one pixel per exposure: interior pixels in
            // its path are contaminated twice, not just once.
            let star = 8 * width + 8 + frame_index;
            for (offset, signal) in [(0, 1.0), (1, 1.0), (width, 0.5), (width + 1, 0.5)] {
                data[star + offset] += illumination * signal;
            }
            write_processed_image_fits_f32(
                path,
                &LinearImage::new(width, height, 1, data).unwrap(),
                &[],
                &[
                    WriteHeaderCard::new("IMAGETYP", HeaderValue::String("FLAT".into())),
                    WriteHeaderCard::new("EXPTIME", HeaderValue::Float(4.0)),
                ],
            )
            .unwrap();
        }
        let options = MasterBuildOptions {
            bias: Some(LinearImage::new(width, height, 1, bias).unwrap()),
            dark: Some(MasterDark {
                image: LinearImage::new(width, height, 1, vec![5.0; width * height]).unwrap(),
                exposure_seconds: Some(4.0),
                bias_subtracted: true,
                bayer: None,
            }),
            ..MasterBuildOptions::default()
        };

        let master = build_master_from_fits(&paths, MasterFrameKind::Flat, &options).unwrap();
        assert!(master.bias_subtracted && master.dark_subtracted && master.normalized);
        assert_eq!(master.defect_pixels_replaced, 0);
        for (index, (actual, expected)) in master.image.data.iter().zip(response).enumerate() {
            assert!(
                (actual - expected).abs() < 1.0e-5,
                "pixel {index}: expected sensor response {expected}, got {actual}"
            );
        }
        assert_eq!(master.rejected_samples, 8 * 4);
        assert_eq!(master.fallback_pixels, 0);
        assert_eq!(master.rejection_method, MasterRejectionMethod::MedianMad);
        let master_path = directory.path().join("master.fits");
        write_master_fits_f32(&master_path, &master).unwrap();
        let decoded = FitsFrame::open(&master_path).unwrap();
        assert_eq!(
            header(&decoded.headers, "REJMETH").and_then(HeaderValue::as_str),
            Some("MEDIAN_MAD")
        );
    }

    #[test]
    fn sky_flat_rejection_retains_cfa_sampling_and_persistent_pixel_response() {
        let directory = tempfile::tempdir().unwrap();
        let scratch = tempfile::tempdir().unwrap();
        let (width, height) = (16, 16);
        let mut response = (0..width * height)
            .map(|index| match (index % width % 2, index / width % 2) {
                (0, 0) => 1.0,
                (1, 1) => 2.0,
                _ => 1.5,
            })
            .collect::<Vec<_>>();
        // A real sensor response at one pixel must survive temporal rejection.
        response[90] *= 0.6;
        let paths = (0..8)
            .map(|frame| directory.path().join(format!("cfa-flat-{frame}.fits")))
            .collect::<Vec<_>>();
        for (frame, path) in paths.iter().enumerate() {
            let illumination = 700.0 + frame as f32 * 250.0;
            let mut data = response
                .iter()
                .map(|value| illumination * value + 100.0)
                .collect::<Vec<_>>();
            if frame < 2 {
                data[109] += 5.0 * illumination;
            }
            write_processed_image_fits_f32(
                path,
                &LinearImage::new(width, height, 1, data).unwrap(),
                &[],
                &[
                    WriteHeaderCard::new("BAYERPAT", HeaderValue::String("RGGB".into())),
                    WriteHeaderCard::new("XBAYROFF", HeaderValue::Integer(1)),
                    WriteHeaderCard::new("YBAYROFF", HeaderValue::Integer(1)),
                ],
            )
            .unwrap();
        }
        let master = build_master_from_fits_with_scratch(
            &paths,
            MasterFrameKind::Flat,
            &MasterBuildOptions {
                bias: Some(
                    LinearImage::new(width, height, 1, vec![100.0; width * height]).unwrap(),
                ),
                ..Default::default()
            },
            scratch.path(),
        )
        .unwrap();
        assert_eq!(
            master.bayer,
            Some(BayerLayout {
                pattern: seiza_fits::BayerPattern::Rggb,
                x_offset: 1,
                y_offset: 1,
            })
        );
        let mut expected = LinearImage::new(width, height, 1, response).unwrap();
        normalize_flat_response(&mut expected).unwrap();
        for (actual, expected) in master.image.data.iter().zip(expected.data) {
            assert!((actual - expected).abs() < 1.0e-5);
        }
        assert_eq!(master.rejected_samples, 2);
        assert_eq!(scratch.path().read_dir().unwrap().count(), 0);
    }

    fn masked_sky_flats(directory: &Path, stationary: bool) -> (Vec<PathBuf>, Vec<f32>) {
        let (width, height) = (129, 127);
        let mut response = (0..width * height)
            .map(|index| match (index % width % 2, index / width % 2) {
                (0, 0) => 1.0,
                (1, 1) => 2.0,
                _ => 1.5,
            })
            .collect::<Vec<f32>>();
        for y in 10..20 {
            for x in 10..20 {
                response[y * width + x] *= 0.7;
            }
        }
        let paths = (0..10)
            .map(|frame| directory.join(format!("masked-{frame}.fits")))
            .collect::<Vec<_>>();
        for (frame, path) in paths.iter().enumerate() {
            let illumination = 1000.0 + frame as f32 * 500.0;
            let center_x = if stationary || frame < 6 { 40.0 } else { 88.0 };
            let data = response
                .iter()
                .enumerate()
                .map(|(index, response)| {
                    let radius = (index % width) as f32 - center_x;
                    let radius = radius * radius + ((index / width) as f32 - 64.0).powi(2);
                    let star = if radius <= 36.0 {
                        8.0 * (-radius / 8.0).exp()
                    } else {
                        0.0
                    };
                    illumination * (response + star) + 205.0
                })
                .collect();
            write_processed_image_fits_f32(
                path,
                &LinearImage::new(width, height, 1, data).unwrap(),
                &[],
                &[
                    WriteHeaderCard::new("IMAGETYP", HeaderValue::String("FLAT".into())),
                    WriteHeaderCard::new("EXPTIME", HeaderValue::Float(4.0)),
                    WriteHeaderCard::new("BAYERPAT", HeaderValue::String("RGGB".into())),
                ],
            )
            .unwrap();
        }
        (paths, response)
    }

    fn masking_options() -> MasterBuildOptions {
        MasterBuildOptions {
            bias: Some(LinearImage::new(129, 127, 1, vec![200.0; 129 * 127]).unwrap()),
            dark: Some(MasterDark {
                image: LinearImage::new(129, 127, 1, vec![5.0; 129 * 127]).unwrap(),
                exposure_seconds: Some(4.0),
                bias_subtracted: true,
                bayer: None,
            }),
            flat_star_masking: Some(FlatStarMaskingOptions::default()),
            ..Default::default()
        }
    }

    #[test]
    fn native_masks_remove_majority_stars_with_coverage_preserving_cfa_and_response() {
        let directory = tempfile::tempdir().unwrap();
        let scratch = tempfile::tempdir().unwrap();
        let (mut paths, response) = masked_sky_flats(directory.path(), false);
        let options = masking_options();
        let master = build_master_from_fits_with_scratch(
            &paths,
            MasterFrameKind::Flat,
            &options,
            scratch.path(),
        )
        .unwrap();
        let statistics = master.flat_star_masking.as_ref().unwrap();
        assert!(master.masked_samples > 0);
        assert_eq!(statistics.minimum_clean_samples, 4);
        assert_eq!(statistics.maximum_clean_samples, 10);
        assert_eq!(statistics.low_coverage_samples, 0);
        assert_eq!(statistics.unknown_saturation_inputs, 10);
        assert_eq!(statistics.unmasked_saturation_samples, 0);
        assert_eq!(statistics.masked_samples, master.masked_samples);
        assert_eq!(master.fallback_pixels, 0);
        assert_eq!(
            master.accepted_samples + master.rejected_samples + master.masked_samples,
            129 * 127 * 10
        );
        for input in &master.input_statistics {
            assert_eq!(
                input.accepted_samples + input.rejected_samples + input.masked_samples,
                129 * 127
            );
        }
        assert!(master.bias_subtracted && master.dark_subtracted);
        assert_eq!(
            master.bayer.unwrap().pattern,
            seiza_fits::BayerPattern::Rggb
        );
        let mut expected = LinearImage::new(129, 127, 1, response).unwrap();
        normalize_flat_response(&mut expected).unwrap();
        for (index, (actual, expected)) in master.image.data.iter().zip(expected.data).enumerate() {
            assert!(
                (actual - expected).abs() < 1.0e-5,
                "sample {index}: {actual} != {expected}"
            );
        }
        paths.reverse();
        let reversed = build_master_from_fits_with_scratch(
            &paths,
            MasterFrameKind::Flat,
            &options,
            scratch.path(),
        )
        .unwrap();
        assert_eq!(master.image.data, reversed.image.data);
        assert_eq!(master.masked_samples, reversed.masked_samples);
        assert_eq!(master.rejected_samples, reversed.rejected_samples);
        assert_eq!(scratch.path().read_dir().unwrap().count(), 0);
        let output = directory.path().join("masked-master.fits");
        write_master_fits_f32(&output, &master).unwrap();
        let decoded = FitsFrame::open(&output).unwrap();
        assert_eq!(
            header(&decoded.headers, "STARMASK").and_then(HeaderValue::as_bool),
            Some(true)
        );
        assert_eq!(
            header(&decoded.headers, "COVMIN").and_then(HeaderValue::as_i64),
            Some(4)
        );
        assert_eq!(
            header(&decoded.headers, "COVREQ").and_then(HeaderValue::as_i64),
            Some(2)
        );
        assert_eq!(
            header(&decoded.headers, "MASKSAMP").and_then(HeaderValue::as_i64),
            Some(master.masked_samples as i64)
        );
    }

    #[test]
    fn stationary_star_fails_coverage_and_cleans_scratch_instead_of_filling_holes() {
        let directory = tempfile::tempdir().unwrap();
        let scratch = tempfile::tempdir().unwrap();
        let (paths, _) = masked_sky_flats(directory.path(), true);
        let error = build_master_from_fits_with_scratch(
            &paths,
            MasterFrameKind::Flat,
            &masking_options(),
            scratch.path(),
        )
        .unwrap_err();
        assert!(matches!(
            error,
            Error::InsufficientFlatCoverage {
                minimum_clean_samples: 0,
                required_clean_samples: 2,
                ..
            }
        ));
        assert!(error.to_string().contains("insufficient coverage"));
        assert_eq!(scratch.path().read_dir().unwrap().count(), 0);
    }
}
