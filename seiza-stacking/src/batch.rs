use crate::{CancelSignal, Error, LinearImage, MasterRejectionOptions, Result, StackSnapshot};
use rayon::prelude::*;
use statrs::distribution::{Continuous, ContinuousCDF, Normal, StudentsT};

mod bands;
mod mosaic;
pub(crate) use mosaic::{Corrections, Feather, FrameCorrection};
#[cfg(test)]
mod reference;

pub(crate) use bands::{BandSource, band_rows, for_each_band, integrate_bands};

/// The most distinct panels [`BatchStackOptions::mosaic_panels`] may name.
pub(crate) const MAXIMUM_MOSAIC_PANELS: usize = 256;

/// Rejection options for a completed stack of registered, normalized frames.
#[derive(Clone, Debug)]
pub struct BatchStackOptions {
    /// Nominal Gaussian low and high sigma thresholds. Student-t prediction
    /// limits preserve their tail probabilities when few peers estimate noise.
    pub rejection: MasterRejectionOptions,
    /// Noise floor in the physical sample units of the registered frames.
    pub minimum_sigma: f32,
    /// Optional cancellation checked before and after each frame load.
    pub cancel: Option<CancelSignal>,
    /// Optional per-frame, per-channel weights, in loader index order.
    ///
    /// `None` (the default) weighs every frame equally and gives exactly the
    /// result of earlier releases. `Some` must hold one entry per frame, each
    /// with one finite, positive weight per image channel. Pass the weights a
    /// live stack recorded in [`crate::FrameDiagnostics::weight`] (1 for the
    /// reference frame), so replay does not measure noise again. Weights are
    /// relative to a frame of weight 1: `minimum_sigma` and the variance
    /// output then describe such a frame.
    pub frame_weights: Option<Vec<Vec<f32>>>,
    /// Optional panel ID per registered input, in loader order. Repeated IDs
    /// identify observations of the same sky panel. Registered-frame
    /// integration matches additive background planes across panel overlaps,
    /// then tapers remaining smooth differences using footprint distances.
    /// Photometric gains must already match; this does not flatten the sky.
    /// Star detail participates in rejection at its frame weight. Where one
    /// panel loses exposure depth, accepted samples taper toward the panel
    /// that retains coverage.
    /// At most 256 distinct panels are supported. `None` leaves normalization
    /// untouched. A `LiveStacker` refuses this option on reintegration: on an
    /// expanded canvas it names the panels itself, each frame's being the
    /// panel planning made that its footprint shares the most pixels with,
    /// and matches them this way when [`crate::StackOptions::match_mosaic_backgrounds`]
    /// is enabled, unless its normalization is
    /// [`crate::NormalizationMode::None`].
    ///
    /// Matching retains corresponding positions and independent channel
    /// support, including partial overlap cells. A cell's difference is the
    /// median of its paired samples', and a cell matched at fewer than half
    /// its positions takes its neighbours' residual. At most 64 positions per
    /// cell on grids at most 128 by 128 use 24 bytes per panel and channel
    /// per position, with aggregate sample storage capped at 128 MiB by
    /// increasing grid spacing. Cell means, distances and corrections need
    /// additional working storage per panel and channel. The plane solve has
    /// three unknowns per panel, plus about 40 bytes per usable pairwise
    /// overlap cell. The whole-frame path reads each input once more to fit
    /// backgrounds before its passes.
    pub mosaic_panels: Option<Vec<u32>>,
    /// With panel matching, allow two extra overlap fits to correct one
    /// coherent edge gradient. Off by default because extended emission
    /// can mimic drift. Has no effect without panel matching.
    pub correct_mosaic_gradient: bool,
    /// Where [`crate::LiveStacker::reintegrate`] keeps each frame's prepared
    /// image between passes, or `None` for the system temporary directory.
    /// An explicitly selected directory must exist and be writable; failure
    /// to initialize or write it is an error rather than a silent switch to the
    /// higher-memory whole-frame algorithm.
    /// It needs up to four bytes per output sample per admitted frame (29 GB
    /// for 92 frames of a 26 MP colour sensor), so choose a disk with room:
    /// where `/tmp` is held in memory, the system default may be too small.
    /// If the system temporary directory runs out of room, reintegration
    /// instead prepares each frame again on every pass, using more memory.
    /// Mosaics keep each registered footprint and its intersecting background
    /// sample tiles, rather than storing the uncovered canvas for every frame.
    /// A stack told to [`crate::LiveStacker::retain_frames_for_reintegration`]
    /// keeps its frames in the directory given there instead.
    pub scratch_directory: Option<std::path::PathBuf>,
    /// Memory for frames [`crate::LiveStacker::reintegrate`] reads back from
    /// its scratch files, in bytes.
    ///
    /// Reintegration reads every frame's scratch file in bands of rows and
    /// runs all three passes on one band of every frame before it reads the
    /// next, so each file is read once rather than three times and the
    /// per-pixel statistics stay in the processor's caches. Each input band
    /// fits within half this memory, at most 128 MiB on the CPU and 512 MiB
    /// on a GPU, limited further by the device's storage bindings, and
    /// never less than a row. The CPU holds two bands, one being integrated
    /// and one being read. A stack whose frames are read whole first, to
    /// fit their normalization again, reads as many at once as half this
    /// memory holds, from two to four. GPU integration fills two reusable
    /// device band sets from bounded decoded rows, through two upload bands
    /// on a discrete GPU, without additional full CPU input bands. Device
    /// outputs use those same rows. The result does not depend on it.
    pub band_memory_bytes: usize,
    /// Which passes may run on the GPU: here the rejection passes of
    /// [`integrate_registered_frames_banded`], as
    /// [`crate::GpuOptions::integration`] says. [`crate::LiveStacker::reintegrate`]
    /// prepares and integrates its frames under the stack's
    /// [`crate::StackOptions::gpu`] narrowed by these: a pass runs on the GPU
    /// only where both allow it.
    pub gpu: crate::GpuOptions,
}

/// Bytes of frame bands reintegration holds by default.
const DEFAULT_BAND_MEMORY_BYTES: usize = 1024 * 1024 * 1024;

impl Default for BatchStackOptions {
    fn default() -> Self {
        Self {
            rejection: MasterRejectionOptions::default(),
            minimum_sigma: 1.0e-6,
            cancel: None,
            frame_weights: None,
            mosaic_panels: None,
            correct_mosaic_gradient: false,
            scratch_directory: None,
            band_memory_bytes: DEFAULT_BAND_MEMORY_BYTES,
            gpu: crate::GpuOptions::default(),
        }
    }
}

/// Which of the three sequential reads is requesting an input frame, in the
/// order they run.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum BatchStackPass {
    /// Estimate moments using every finite registered sample.
    Estimate,
    /// Reread frames and estimate moments again from only the samples the
    /// first estimate keeps.
    Refine,
    /// Reread frames and accumulate only samples which survive rejection.
    Integrate,
}

/// Per-frame sample decisions from the completed rejection pass.
#[derive(Clone, Debug)]
pub struct BatchFrameDiagnostics {
    /// Finite registered samples before rejection, excluding missing borders.
    pub finite_samples: usize,
    /// Samples which contributed to the final mean.
    pub integrated_samples: usize,
}

/// Completed image and per-frame decisions in loader index order.
#[derive(Clone, Debug)]
pub struct BatchStackResult {
    /// Final clipped mean, sample variance, and per-sample coverage/rejections.
    pub snapshot: StackSnapshot,
    /// Sample statistics for each supplied frame.
    pub frames: Vec<BatchFrameDiagnostics>,
}

/// Integrate already-registered frames with three-pass leave-one-out
/// rejection.
///
/// Unlike live delta-sigma rejection, this revisits the reference and warm-up
/// frames, so an isolated early transient cannot remain in the final average.
/// Pixels with fewer than three finite observations are averaged without
/// rejection. A Student-t prediction limit accounts for uncertain noise
/// estimates at low depth while preserving the configured Gaussian tail
/// probabilities.
///
/// One large outlier inflates the dispersion a pixel's other samples are
/// judged by, which would let moderate outliers at that pixel through: a
/// bright satellite trail in one frame would leave a line of the hazier
/// frames' samples behind it. So the first pass estimates moments from every
/// sample, the second estimates them again from only the samples the first
/// keeps, and the third rejects each sample against the second, leaving the
/// sample's own contribution out when the second counted it. The first
/// estimate also leaves out each pixel's largest and smallest sample once it
/// has ten, so a single trail cannot set the scale the second is clipped by.
/// Both estimates are corrected for the variance that trimming and clipping
/// take from Gaussian noise, so plain noise is rejected at the configured
/// rate.
/// Three or more large outliers at one pixel can still mask one another; this
/// is not a median/MAD estimator.
///
/// The loader must return the same calibrated, registered, normalized image
/// for an index on every pass. Shapes and sample checksums are checked
/// before accumulation. The caller owns registration, whole-frame admission,
/// and source provenance; no registration, normalization, or frame-level
/// quality decisions are repeated here. All supplied frames count as
/// admitted.
///
/// Memory is approximately 40 bytes per sample (44 with frame weights) plus
/// one loaded input, and one bit per sample per frame for the second pass's
/// decisions, which the third reuses rather than working out again. Drop any
/// online accumulator before calling this when memory is tight.
///
/// With [`BatchStackOptions::frame_weights`] every pass uses West's weighted
/// mean and variance. A candidate is compared to the weighted mean of the
/// other frames, and its allowed deviation grows as `sqrt(1/w + 1/W_o)`,
/// where `w` is its weight and `W_o` the others' total weight. With every
/// weight 1 the result is bit-identical to the unweighted one.
pub fn integrate_registered_frames(
    frame_count: usize,
    options: &BatchStackOptions,
    load: impl FnMut(BatchStackPass, usize) -> Result<LinearImage>,
) -> Result<BatchStackResult> {
    integrate_registered_frames_observed(frame_count, options, load, None)
}

/// [`integrate_registered_frames`], loading each frame once rather than on
/// every pass, in less memory.
///
/// `load` is called for each index in turn, once. Each frame is kept in a
/// scratch file, four bytes per sample, inside
/// [`BatchStackOptions::scratch_directory`] or the system temporary
/// directory, and the three passes then read the files back a band of rows
/// at a time, as [`crate::LiveStacker::reintegrate`] reads its frames: each
/// file once, running all three passes on one band of every frame before the
/// next. The result is bit-identical to [`integrate_registered_frames`]'s.
/// The files are removed before this returns.
///
/// Memory is the outputs, 16 bytes per sample (20 with frame weights), two
/// bands of every frame within [`BatchStackOptions::band_memory_bytes`], and
/// the frame being loaded, against [`integrate_registered_frames`]'s 40 (44)
/// bytes per sample, one bit per sample per frame, and the frame being
/// loaded. A chosen scratch directory must exist and take every frame, or
/// this fails. When the system temporary directory cannot take every frame,
/// the frames are integrated whole as [`integrate_registered_frames`]
/// integrates them, and `load` is called again for each frame on each pass.
///
/// `progress` receives the pass, a zero-based frame index and the frame
/// count: [`BatchStackPass::Estimate`] before each frame is loaded, then
/// [`BatchStackPass::Integrate`] for the frame indices in turn, spread over
/// the bands so that they follow the work done. When the frames are
/// integrated whole instead, it hears each pass and frame before the load.
pub fn integrate_registered_frames_banded(
    frame_count: usize,
    options: &BatchStackOptions,
    mut load: impl FnMut(usize) -> Result<LinearImage>,
    mut progress: impl FnMut(BatchStackPass, usize, usize),
) -> Result<BatchStackResult> {
    integrate_registered_frames_banded_with(frame_count, options, &mut load, &mut progress, false)
        .map(|banded| banded.result)
}

/// What [`integrate_registered_frames_banded_with`] integrated.
pub(crate) struct BandedIntegration {
    pub(crate) result: BatchStackResult,
    /// Each frame's sample fates, when they were recorded.
    pub(crate) fates: Option<Vec<PackedFates>>,
    /// The bands the frames were read in, or `None` when they were
    /// integrated whole.
    pub(crate) bands: Option<usize>,
    /// How the frames' panel backgrounds were matched and blended, when
    /// [`BatchStackOptions::mosaic_panels`] names panels.
    pub(crate) corrections: Option<Corrections>,
}

/// [`integrate_registered_frames_banded`], also recording each frame's
/// sample fates for a drizzle when `drizzle` is set. Banded progress is then
/// spread over the bands and as many units again as there are frames, which
/// the drizzle reports as it takes each frame.
pub(crate) fn integrate_registered_frames_banded_with(
    frame_count: usize,
    options: &BatchStackOptions,
    load: &mut dyn FnMut(usize) -> Result<LinearImage>,
    progress: &mut dyn FnMut(BatchStackPass, usize, usize),
    drizzle: bool,
) -> Result<BandedIntegration> {
    validate_options(frame_count, options)?;
    let Some(mut frames) =
        crate::replay::LoadedFrames::new(options.scratch_directory.as_deref(), frame_count)?
    else {
        return integrate_registered_frames_whole_with(
            frame_count,
            options,
            load,
            progress,
            drizzle,
        );
    };
    let mut shape = None;
    let mut mosaic = None;
    for index in 0..frame_count {
        check_cancelled(options)?;
        progress(BatchStackPass::Estimate, index, frame_count);
        let image = load(index)?;
        check_cancelled(options)?;
        validate_image(&image, shape)?;
        shape = Some((image.width, image.height, image.channels));
        if let Some(panels) = &options.mosaic_panels {
            let samples = mosaic.get_or_insert_with(|| {
                mosaic::Samples::new((image.width, image.height, image.channels), panels)
            });
            samples.add(index, &image, options)?;
        }
        if !frames.keep(index, &image)? {
            drop((image, frames));
            return integrate_registered_frames_whole_with(
                frame_count,
                options,
                load,
                progress,
                drizzle,
            );
        }
    }
    let shape = shape.expect("a batch has at least one frame");
    let corrections = mosaic.map(|samples| samples.finish(options)).transpose()?;
    let source = mosaic::Corrected {
        source: &frames,
        corrections: corrections.as_ref(),
    };
    let drizzle_units = if drizzle { frame_count } else { 0 };
    let mut reported = 0;
    let mut counted = 0;
    let (result, fates) = integrate_bands(
        shape,
        frame_count,
        options,
        &source,
        drizzle,
        &mut |band, bands| {
            counted = bands;
            let until = ((band + 1) * frame_count)
                .div_ceil(bands + drizzle_units)
                .min(frame_count);
            while reported < until {
                progress(BatchStackPass::Integrate, reported, frame_count);
                reported += 1;
            }
        },
    )?;
    Ok(BandedIntegration {
        result,
        fates,
        bands: Some(counted),
        corrections,
    })
}

/// [`integrate_registered_frames_banded_with`] where the frames cannot be
/// kept in scratch files: they are integrated whole, as
/// [`integrate_registered_frames`] integrates them, `load` is called again
/// for each frame on each pass, `progress` hears each pass and frame before
/// the load, and no bands are reported.
pub(crate) fn integrate_registered_frames_whole_with(
    frame_count: usize,
    options: &BatchStackOptions,
    load: &mut dyn FnMut(usize) -> Result<LinearImage>,
    progress: &mut dyn FnMut(BatchStackPass, usize, usize),
    drizzle: bool,
) -> Result<BandedIntegration> {
    let mut fates = drizzle.then(|| vec![None; frame_count]);
    let mut observe = |index: usize, frame: PackedFates| {
        if let Some(fates) = fates.as_mut() {
            fates[index] = Some(frame);
        }
        Ok(())
    };
    let (result, corrections) = integrate_registered_frames_corrected(
        frame_count,
        options,
        |pass, index| {
            progress(pass, index, frame_count);
            load(index)
        },
        drizzle.then_some(&mut observe as _),
    )?;
    let fates = fates
        .map(|fates| {
            fates
                .into_iter()
                .map(|frame| {
                    frame.ok_or_else(|| {
                        Error::Stack("a frame's rejections were never recorded".into())
                    })
                })
                .collect::<Result<Vec<_>>>()
        })
        .transpose()?;
    Ok(BandedIntegration {
        result,
        fates,
        bands: None,
        corrections,
    })
}

/// [`integrate_bands`], first matching the backgrounds of the panels
/// [`BatchStackOptions::mosaic_panels`] names, when it names any, as
/// [`integrate_registered_frames_banded`] matches them: every frame is read
/// from `source` once more, a row of background cells at a time, before the
/// bands are integrated.
pub(crate) fn integrate_panel_bands(
    shape: (usize, usize, usize),
    frame_count: usize,
    options: &BatchStackOptions,
    source: &impl BandSource,
    record_fates: bool,
    progress: &mut dyn FnMut(usize, usize),
) -> Result<(BatchStackResult, Option<Vec<PackedFates>>)> {
    validate_options(frame_count, options)?;
    let corrections = match &options.mosaic_panels {
        Some(panels) => {
            let mut samples = mosaic::Samples::new(shape, panels);
            for index in 0..frame_count {
                check_cancelled(options)?;
                samples.add_bands(index, source, options)?;
            }
            Some(samples.finish(options)?)
        }
        None => None,
    };
    let source = mosaic::Corrected {
        source,
        corrections: corrections.as_ref(),
    };
    integrate_bands(shape, frame_count, options, &source, record_fates, progress)
}

/// What the final pass did with one registered sample.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum SampleFate {
    /// Not finite: the frame does not cover it.
    Missing,
    /// Finite and rejected.
    Rejected,
    /// Finite and averaged in.
    Integrated,
}

impl SampleFate {
    /// Two bits per fate in [`PackedFates`]; a missing sample sets none.
    const BITS: usize = 2;
    const PER_WORD: usize = 64 / Self::BITS;

    fn code(self) -> u64 {
        match self {
            Self::Missing => 0,
            Self::Rejected => 1,
            Self::Integrated => 2,
        }
    }
}

/// What the final pass did with every sample of one frame, two bits each:
/// a quarter of a byte per sample, so a whole stack's fates can wait in
/// memory for the drizzle.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct PackedFates {
    words: Vec<u64>,
    len: usize,
}

impl PackedFates {
    /// All missing, for `len` samples.
    fn missing(len: usize) -> Self {
        Self {
            words: vec![0; len.div_ceil(SampleFate::PER_WORD)],
            len,
        }
    }

    /// All integrated, for `len` samples: the fates of a frame no sample of
    /// which was missing or rejected.
    // Used by drizzle::geometry.
    #[allow(dead_code)]
    pub(crate) fn integrated(len: usize) -> Self {
        // `SampleFate::Integrated` in every two bits of a word.
        const EVERY: u64 = 0xaaaa_aaaa_aaaa_aaaa;
        let mut words = vec![EVERY; len.div_ceil(SampleFate::PER_WORD)];
        // Past the last sample the words stay zero, as `missing` leaves
        // them, so that equal fates are equal values.
        let used = len % SampleFate::PER_WORD * SampleFate::BITS;
        if used != 0
            && let Some(last) = words.last_mut()
        {
            *last &= (1 << used) - 1;
        }
        Self { words, len }
    }

    /// Sample count.
    pub(crate) fn len(&self) -> usize {
        self.len
    }

    /// The fate of sample `index`.
    #[inline]
    pub(crate) fn get(&self, index: usize) -> SampleFate {
        let word = self.words[index / SampleFate::PER_WORD];
        match word >> (index % SampleFate::PER_WORD * SampleFate::BITS) & 3 {
            0 => SampleFate::Missing,
            1 => SampleFate::Rejected,
            _ => SampleFate::Integrated,
        }
    }

    /// Every fate in order.
    #[cfg(test)]
    pub(crate) fn to_vec(&self) -> Vec<SampleFate> {
        (0..self.len).map(|index| self.get(index)).collect()
    }

    /// Packed `fates`.
    #[cfg(test)]
    pub(crate) fn from_fates(fates: &[SampleFate]) -> Self {
        let mut packed = Self::missing(fates.len());
        for (at, &fate) in fates.iter().enumerate() {
            pack_fate(&mut packed.words, at, fate);
        }
        packed
    }
}

/// Set fate `fate` for sample `at` in `words`, which start at sample 0 and
/// hold missing (zero) fates there so far.
#[inline]
fn pack_fate(words: &mut [u64], at: usize, fate: SampleFate) {
    words[at / SampleFate::PER_WORD] |=
        fate.code() << (at % SampleFate::PER_WORD * SampleFate::BITS);
}

/// What the final pass did with each sample of each frame, in loader index
/// order.
pub(crate) type RejectionObserver<'a> = &'a mut dyn FnMut(usize, PackedFates) -> Result<()>;

/// Pixels in the run of samples one task takes through a pass: a multiple
/// of 64, so a run of keep bits starts on a word whatever the channel count.
const CHUNK_PIXELS: usize = 1024;

/// [`integrate_registered_frames`], also handing each frame's rejections to
/// `observe` as the final pass integrates it.
pub(crate) fn integrate_registered_frames_observed(
    frame_count: usize,
    options: &BatchStackOptions,
    load: impl FnMut(BatchStackPass, usize) -> Result<LinearImage>,
    observe: Option<RejectionObserver<'_>>,
) -> Result<BatchStackResult> {
    integrate_registered_frames_corrected(frame_count, options, load, observe)
        .map(|(result, _)| result)
}

/// [`integrate_registered_frames_observed`], also returning the corrections
/// that matched the backgrounds of the panels
/// [`BatchStackOptions::mosaic_panels`] names, when it names any.
pub(crate) fn integrate_registered_frames_corrected(
    frame_count: usize,
    options: &BatchStackOptions,
    mut load: impl FnMut(BatchStackPass, usize) -> Result<LinearImage>,
    observe: Option<RejectionObserver<'_>>,
) -> Result<(BatchStackResult, Option<Corrections>)> {
    validate_options(frame_count, options)?;
    if let Some(panels) = &options.mosaic_panels {
        let mut samples = None;
        let mut checksums = Vec::with_capacity(frame_count);
        let mut shape = None;
        for index in 0..frame_count {
            let image = load_unchanged(options, &mut load, BatchStackPass::Estimate, index, shape)?;
            shape = Some((image.width, image.height, image.channels));
            checksums.push(sample_checksum(&image.data));
            samples
                .get_or_insert_with(|| {
                    mosaic::Samples::new((image.width, image.height, image.channels), panels)
                })
                .add(index, &image, options)?;
        }
        let corrections = samples.expect("a batch has inputs").finish(options)?;
        let plain_options = BatchStackOptions {
            mosaic_panels: None,
            ..options.clone()
        };
        let result = integrate_registered_frames_plain(
            frame_count,
            &plain_options,
            corrections.feather.as_ref(),
            |pass, index| {
                let mut image =
                    load_matching(options, &mut load, pass, index, shape, checksums[index])?;
                corrections.apply(index, 0, &mut image.data);
                Ok(image)
            },
            observe,
        )?;
        return Ok((result, Some(corrections)));
    }
    integrate_registered_frames_plain(frame_count, options, None, load, observe)
        .map(|result| (result, None))
}

fn integrate_registered_frames_plain(
    frame_count: usize,
    options: &BatchStackOptions,
    feather: Option<&Feather>,
    mut load: impl FnMut(BatchStackPass, usize) -> Result<LinearImage>,
    observe: Option<RejectionObserver<'_>>,
) -> Result<BatchStackResult> {
    let first_image = load_unchanged(options, &mut load, BatchStackPass::Estimate, 0, None)?;
    match (&options.frame_weights, first_image.channels) {
        (None, _) => {
            let weights = vec![ChannelWeights::<1>::unit(); frame_count];
            integrate_frames::<1, false>(
                options,
                &weights,
                feather,
                first_image,
                &mut load,
                observe,
            )
        }
        (Some(frame_weights), 1) => {
            let weights = ChannelWeights::<1>::for_frames(frame_weights)?;
            integrate_frames::<1, true>(options, &weights, feather, first_image, &mut load, observe)
        }
        (Some(frame_weights), _) => {
            let weights = ChannelWeights::<3>::for_frames(frame_weights)?;
            integrate_frames::<3, true>(options, &weights, feather, first_image, &mut load, observe)
        }
    }
}

/// Check the frame count, the rejection options and any frame weights.
pub(crate) fn validate_options(frame_count: usize, options: &BatchStackOptions) -> Result<()> {
    if frame_count == 0 || frame_count > u32::MAX as usize {
        return Err(Error::Stack(
            "batch stack frame count must fit a nonzero u32".into(),
        ));
    }
    if !options.rejection.low_sigma.is_finite()
        || options.rejection.low_sigma <= 0.0
        || !options.rejection.high_sigma.is_finite()
        || options.rejection.high_sigma <= 0.0
        || !options.minimum_sigma.is_finite()
        || options.minimum_sigma <= 0.0
    {
        return Err(Error::Stack("invalid batch rejection options".into()));
    }
    if let Some(weights) = &options.frame_weights {
        if weights.len() != frame_count {
            return Err(Error::Stack(format!(
                "batch stack has {} frame weights for {frame_count} frames",
                weights.len()
            )));
        }
        if weights.iter().any(|frame| {
            frame.is_empty()
                || frame
                    .iter()
                    .any(|weight| !weight.is_finite() || *weight <= 0.0)
        }) {
            return Err(Error::Stack(
                "batch frame weights must be finite and positive".into(),
            ));
        }
    }
    if let Some(panels) = &options.mosaic_panels {
        if panels.len() != frame_count {
            return Err(Error::Stack(
                "mosaic_panels must contain one panel ID per registered frame".into(),
            ));
        }
        let ids: std::collections::BTreeSet<_> = panels.iter().collect();
        if ids.len() > MAXIMUM_MOSAIC_PANELS {
            return Err(Error::Stack(
                "mosaic integration supports at most 256 distinct panels".into(),
            ));
        }
    }
    options.gpu.validate()
}

/// The three passes, one whole frame at a time, over frames of `C` channels
/// (or any channel count when every weight is 1 and `C` is 1). `WEIGHTED`
/// chooses West's weighted integration over Welford's.
/// Erase only the frame loader so the Rayon passes are compiled per channel
/// and weighting mode, rather than again for every caller's loading closure.
fn integrate_frames<const C: usize, const WEIGHTED: bool>(
    options: &BatchStackOptions,
    weights: &[ChannelWeights<C>],
    feather: Option<&Feather>,
    first_image: LinearImage,
    load: &mut dyn FnMut(BatchStackPass, usize) -> Result<LinearImage>,
    mut observe: Option<RejectionObserver<'_>>,
) -> Result<BatchStackResult> {
    let frame_count = weights.len();
    let rejection = Rejection::new(frame_count, options);
    let (width, height, channels) = (first_image.width, first_image.height, first_image.channels);
    let shape = Some((width, height, channels));
    let samples = first_image.sample_count();
    let chunk = CHUNK_PIXELS * C;

    // First estimate: every finite sample, and each pixel's extremes.
    let mut first = vec![FirstEstimate::default(); samples];
    let mut checksums = Vec::with_capacity(frame_count);
    let mut first_image = Some(first_image);
    for (index, weights) in weights.iter().enumerate() {
        let image = match first_image.take() {
            Some(image) => image,
            None => load_unchanged(options, load, BatchStackPass::Estimate, index, shape)?,
        };
        checksums.push(sample_checksum(&image.data));
        first
            .par_chunks_mut(chunk)
            .zip(image.data.par_chunks(chunk))
            .for_each(|(first, samples)| estimate_chunk(first, samples, weights));
    }
    first
        .par_chunks_mut(chunk)
        .for_each(|first| first.iter_mut().for_each(|first| first.finish(&rejection)));

    // Second estimate: only the samples the first keeps, noting which
    // those were so the final pass need not judge them again.
    let mut kept = vec![Moments::default(); samples];
    let mut keep = Vec::with_capacity(frame_count);
    for (index, (weights, &checksum)) in weights.iter().zip(&checksums).enumerate() {
        let image = load_matching(
            options,
            load,
            BatchStackPass::Refine,
            index,
            shape,
            checksum,
        )?;
        let mut bits = vec![0_u64; samples.div_ceil(64)];
        kept.par_chunks_mut(chunk)
            .zip(first.par_chunks(chunk))
            .zip(image.data.par_chunks(chunk))
            .zip(bits.par_chunks_mut(chunk / 64))
            .for_each(|(((kept, first), samples), bits)| {
                refine_chunk(kept, first, samples, weights, &rejection, bits);
            });
        keep.push(bits);
    }
    drop(first);

    // Integrate the samples the second estimate keeps.
    let mut outputs = Outputs::new(samples, WEIGHTED || feather.is_some());
    let mut frames = Vec::with_capacity(frame_count);
    for (index, (weights, &checksum)) in weights.iter().zip(&checksums).enumerate() {
        let image = load_matching(
            options,
            load,
            BatchStackPass::Integrate,
            index,
            shape,
            checksum,
        )?;
        let keep = std::mem::take(&mut keep[index]);
        let chunks = outputs
            .chunks_mut(0..samples, chunk)
            .zip(kept.par_chunks(chunk))
            .zip(image.data.par_chunks(chunk))
            .zip(keep.par_chunks(chunk / 64))
            .enumerate()
            .map(|(run, chunk_data)| {
                (chunk_data, feather.map(|grid| grid.run(index, run * chunk)))
            });
        let sum =
            |left: (usize, usize), right: (usize, usize)| (left.0 + right.0, left.1 + right.1);
        let (finite_samples, integrated_samples) = match &mut observe {
            Some(observe) => {
                let mut fates = PackedFates::missing(samples);
                let counts = chunks
                    .zip(fates.words.par_chunks_mut(chunk / SampleFate::PER_WORD))
                    .map(|(((((mut output, kept), samples), keep), blend), fates)| {
                        integrate_chunk::<C, WEIGHTED>(
                            &mut output,
                            kept,
                            samples,
                            keep,
                            weights,
                            blend,
                            &rejection,
                            |at, fate| pack_fate(fates, at, fate),
                        )
                    })
                    .reduce(|| (0, 0), sum);
                observe(index, fates)?;
                counts
            }
            None => chunks
                .map(|((((mut output, kept), samples), keep), blend)| {
                    integrate_chunk::<C, WEIGHTED>(
                        &mut output,
                        kept,
                        samples,
                        keep,
                        weights,
                        blend,
                        &rejection,
                        |_, _| {},
                    )
                })
                .reduce(|| (0, 0), sum),
        };
        frames.push(BatchFrameDiagnostics {
            finite_samples,
            integrated_samples,
        });
    }
    check_cancelled(options)?;
    outputs.finish(width, height, channels, frame_count, frames)
}

/// One frame's weight, and its reciprocal, in each of `C` channels.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ChannelWeights<const C: usize> {
    weight: [f64; C],
    inverse: [f64; C],
}

impl<const C: usize> ChannelWeights<C> {
    /// Weight 1 in every channel.
    pub(crate) fn unit() -> Self {
        Self {
            weight: [1.0; C],
            inverse: [1.0; C],
        }
    }

    /// Each frame's weights, checking one per channel.
    pub(crate) fn for_frames(frame_weights: &[Vec<f32>]) -> Result<Vec<Self>> {
        frame_weights
            .iter()
            .enumerate()
            .map(|(index, weights)| {
                validate_frame_weights(index, weights, C)?;
                let weight = std::array::from_fn(|channel| f64::from(weights[channel]));
                Ok(Self {
                    weight,
                    inverse: weight.map(|weight| 1.0 / weight),
                })
            })
            .collect()
    }
}

/// The integration's per-sample output: the running mean, the sum of
/// squared deviations, the integrated weight (weighted stacks only), and
/// the integrated and rejected sample counts.
pub(crate) struct Outputs {
    mean: Vec<f32>,
    variance: Vec<f32>,
    weight: Vec<f32>,
    coverage: Vec<u32>,
    rejected: Vec<u32>,
}

/// The outputs for one run of samples.
pub(crate) struct OutputChunk<'a> {
    mean: &'a mut [f32],
    variance: &'a mut [f32],
    /// Empty unless the stack is weighted.
    weight: &'a mut [f32],
    coverage: &'a mut [u32],
    rejected: &'a mut [u32],
}

impl Outputs {
    pub(crate) fn new(samples: usize, weighted: bool) -> Self {
        Self {
            mean: vec![0.0; samples],
            variance: vec![0.0; samples],
            weight: if weighted {
                vec![0.0; samples]
            } else {
                Vec::new()
            },
            coverage: vec![0; samples],
            rejected: vec![0; samples],
        }
    }

    /// The outputs for `range` as one band, for the GPU's band kernel.
    #[cfg(feature = "gpu")]
    pub(crate) fn band(&mut self, range: std::ops::Range<usize>) -> crate::gpu::BandOutputs<'_> {
        crate::gpu::BandOutputs {
            mean: &mut self.mean[range.clone()],
            variance: &mut self.variance[range.clone()],
            weight: if self.weight.is_empty() {
                &mut []
            } else {
                &mut self.weight[range.clone()]
            },
            coverage: &mut self.coverage[range.clone()],
            rejected: &mut self.rejected[range],
        }
    }

    /// The outputs for `range`, in runs of `size` samples.
    pub(crate) fn chunks_mut(
        &mut self,
        range: std::ops::Range<usize>,
        size: usize,
    ) -> impl IndexedParallelIterator<Item = OutputChunk<'_>> {
        let runs = range.len().div_ceil(size);
        let weight = if self.weight.is_empty() {
            rayon::iter::Either::Left((0..runs).into_par_iter().map(|_| &mut [][..]))
        } else {
            rayon::iter::Either::Right(self.weight[range.clone()].par_chunks_mut(size))
        };
        self.mean[range.clone()]
            .par_chunks_mut(size)
            .zip(self.variance[range.clone()].par_chunks_mut(size))
            .zip(weight)
            .zip(self.coverage[range.clone()].par_chunks_mut(size))
            .zip(self.rejected[range].par_chunks_mut(size))
            .map(
                |((((mean, variance), weight), coverage), rejected)| OutputChunk {
                    mean,
                    variance,
                    weight,
                    coverage,
                    rejected,
                },
            )
    }

    /// The final mean and variance, with `NaN` where nothing was integrated.
    pub(crate) fn finish(
        self,
        width: usize,
        height: usize,
        channels: usize,
        frame_count: usize,
        frames: Vec<BatchFrameDiagnostics>,
    ) -> Result<BatchStackResult> {
        let Self {
            mut mean,
            mut variance,
            weight,
            coverage,
            rejected,
        } = self;
        for ((integrated, variance), &coverage) in mean.iter_mut().zip(&mut variance).zip(&coverage)
        {
            if coverage == 0 {
                *integrated = f32::NAN;
            }
            *variance = if coverage > 1 {
                (*variance / (coverage - 1) as f32).max(0.0)
            } else {
                0.0
            };
        }
        Ok(BatchStackResult {
            snapshot: StackSnapshot {
                image: LinearImage::new(width, height, channels, mean)?,
                variance: LinearImage::new(width, height, channels, variance)?,
                coverage,
                // Kept only for a weighted stack.
                weight_sum: (!weight.is_empty()).then_some(weight),
                rejected_samples: rejected,
                accepted_frames: frame_count as u32,
                rejected_frames: 0,
                acquisition: Default::default(),
            },
            frames,
        })
    }
}

/// Pass 1 over a run of one frame's samples, which starts on a pixel of `C`
/// channels.
#[inline]
pub(crate) fn estimate_chunk<const C: usize>(
    first: &mut [FirstEstimate],
    samples: &[f32],
    weights: &ChannelWeights<C>,
) {
    for (first, samples) in first
        .as_chunks_mut::<C>()
        .0
        .iter_mut()
        .zip(samples.as_chunks::<C>().0.iter())
    {
        for channel in 0..C {
            let sample = samples[channel];
            if sample.is_finite() {
                first[channel].take(sample, weights.weight[channel]);
            }
        }
    }
}

/// Pass 2 over a run of one frame's samples, setting the bit in `keep`
/// (zeroed, one per sample) of each sample the first estimate keeps.
#[inline]
pub(crate) fn refine_chunk<const C: usize>(
    kept: &mut [Moments],
    first: &[FirstEstimate],
    samples: &[f32],
    weights: &ChannelWeights<C>,
    rejection: &Rejection,
    keep: &mut [u64],
) {
    for (pixel, ((kept, first), samples)) in kept
        .as_chunks_mut::<C>()
        .0
        .iter_mut()
        .zip(first.as_chunks::<C>().0.iter())
        .zip(samples.as_chunks::<C>().0.iter())
        .enumerate()
    {
        for channel in 0..C {
            let sample = samples[channel];
            let (weight, inverse) = (weights.weight[channel], weights.inverse[channel]);
            if sample.is_finite() && first[channel].keeps(sample, weight, inverse, rejection) {
                kept[channel] = kept[channel].with(sample, weight);
                let at = pixel * C + channel;
                keep[at / 64] |= 1 << (at % 64);
            }
        }
    }
}

/// Pass 3 over a run of one frame's samples: reject each against the
/// second estimate's other samples and integrate the rest, handing each
/// sample's fate to `record` and returning the run's finite and integrated
/// counts.
#[inline]
#[allow(clippy::too_many_arguments)]
pub(crate) fn integrate_chunk<const C: usize, const WEIGHTED: bool>(
    output: &mut OutputChunk<'_>,
    kept: &[Moments],
    samples: &[f32],
    keep: &[u64],
    weights: &ChannelWeights<C>,
    blend: Option<mosaic::BlendRun<'_>>,
    rejection: &Rejection,
    mut record: impl FnMut(usize, SampleFate),
) -> (usize, usize) {
    let (mut finite, mut integrated) = (0, 0);
    for pixel in 0..samples.len() / C {
        for channel in 0..C {
            let at = pixel * C + channel;
            let sample = samples[at];
            let fate = if sample.is_finite() {
                finite += 1;
                let (weight, inverse) = (weights.weight[channel], weights.inverse[channel]);
                let peers = if keep[at / 64] >> (at % 64) & 1 != 0 {
                    kept[at].without(sample, weight)
                } else {
                    kept[at]
                };
                if peers
                    .scaled(rejection.clipped_correction)
                    .rejects(sample, weight, inverse, rejection)
                {
                    output.rejected[at] += 1;
                    SampleFate::Rejected
                } else {
                    integrated += 1;
                    output.coverage[at] += 1;
                    let mean = &mut output.mean[at];
                    let variance = &mut output.variance[at];
                    if WEIGHTED || blend.is_some() {
                        // All returned moments use the same integration weight.
                        // Rejection above still uses inverse noise variance.
                        let weight = blend.map_or(weight, |run| weight * run.factor(at));
                        let integrated_weight = &mut output.weight[at];
                        let next_weight = f64::from(*integrated_weight) + weight;
                        let weighted_delta = (f64::from(sample) - f64::from(*mean)) * weight;
                        let next_mean = f64::from(*mean) + weighted_delta / next_weight;
                        *variance = (f64::from(*variance)
                            + weighted_delta * (f64::from(sample) - next_mean))
                            as f32;
                        *mean = next_mean as f32;
                        *integrated_weight = next_weight as f32;
                    } else {
                        let delta = f64::from(sample) - f64::from(*mean);
                        let next_mean = f64::from(*mean) + delta / f64::from(output.coverage[at]);
                        *variance =
                            (f64::from(*variance) + delta * (f64::from(sample) - next_mean)) as f32;
                        *mean = next_mean as f32;
                    }
                    SampleFate::Integrated
                }
            } else {
                SampleFate::Missing
            };
            record(at, fate);
        }
    }
    (finite, integrated)
}

fn validate_frame_weights(index: usize, weights: &[f32], channels: usize) -> Result<()> {
    if weights.len() != channels {
        return Err(Error::Stack(format!(
            "frame {index} has {} weights for {channels} channel(s)",
            weights.len()
        )));
    }
    Ok(())
}

pub(crate) fn check_cancelled(options: &BatchStackOptions) -> Result<()> {
    if options
        .cancel
        .as_ref()
        .is_some_and(CancelSignal::is_cancelled)
    {
        Err(Error::Cancelled)
    } else {
        Ok(())
    }
}

fn validate_image(image: &LinearImage, shape: Option<(usize, usize, usize)>) -> Result<()> {
    if image.width == 0
        || image.height == 0
        || !matches!(image.channels, 1 | 3)
        || image
            .width
            .checked_mul(image.height)
            .and_then(|n| n.checked_mul(image.channels))
            != Some(image.data.len())
        || shape.is_some_and(|shape| shape != (image.width, image.height, image.channels))
    {
        return Err(Error::Stack(
            "batch frames must share a valid registered image shape".into(),
        ));
    }
    Ok(())
}

/// A checksum of every sample's bits and position, so a later pass can
/// tell that the loader handed it the samples the first pass saw. It
/// guards against a loader that changes its answer, not against tampering,
/// so it is a sum of mixed values rather than a cryptographic digest: it
/// runs at memory speed, and any single changed sample changes it.
fn sample_checksum(samples: &[f32]) -> u64 {
    const CHUNK: usize = 1 << 16;
    samples
        .par_chunks(CHUNK)
        .enumerate()
        .map(|(chunk, part)| {
            let sum = part
                .iter()
                .zip(0_u32..)
                .fold(0_u32, |sum, (sample, index)| {
                    sum.wrapping_add(mix(sample.to_bits() ^ index.wrapping_mul(0x9e37_79b9)))
                });
            (u64::from(sum) | (chunk as u64) << 32).wrapping_mul(0x9e37_79b9_7f4a_7c15)
        })
        .reduce(|| 0, u64::wrapping_add)
        ^ samples.len() as u64
}

/// MurmurHash3's finalizer: a bijection that spreads every input bit.
fn mix(mut value: u32) -> u32 {
    value ^= value >> 16;
    value = value.wrapping_mul(0x85eb_ca6b);
    value ^= value >> 13;
    value = value.wrapping_mul(0xc2b2_ae35);
    value ^ value >> 16
}

fn rejection_thresholds(frame_count: usize, options: &BatchStackOptions) -> Vec<(f64, f64)> {
    let normal = Normal::new(0.0, 1.0).expect("valid standard normal parameters");
    // The lower tail avoids cancellation in 1 - CDF for large sigma settings.
    let low_tail = normal.sf(f64::from(options.rejection.low_sigma));
    let high_tail = normal.sf(f64::from(options.rejection.high_sigma));
    (0..=frame_count)
        .map(|count| {
            if count < 3 {
                return (f64::INFINITY, f64::INFINITY);
            }
            // Each candidate is a new observation relative to its N-1 peers:
            // studentized predictive residuals have N-2 degrees of freedom.
            let peers = (count - 1) as f64;
            let predictive = StudentsT::new(0.0, (1.0 + 1.0 / peers).sqrt(), peers - 1.0)
                .expect("at least two peers give valid predictive parameters");
            (
                -predictive.inverse_cdf(low_tail),
                -predictive.inverse_cdf(high_tail),
            )
        })
        .collect()
}

/// Read one frame for a pass, checking cancellation around the read and
/// the shape against the first pass.
fn load_unchanged(
    options: &BatchStackOptions,
    load: &mut (impl FnMut(BatchStackPass, usize) -> Result<LinearImage> + ?Sized),
    pass: BatchStackPass,
    index: usize,
    shape: Option<(usize, usize, usize)>,
) -> Result<LinearImage> {
    check_cancelled(options)?;
    let image = load(pass, index)?;
    check_cancelled(options)?;
    validate_image(&image, shape)?;
    Ok(image)
}

/// [`load_unchanged`] for a later pass, which must see the samples the first
/// pass saw.
fn load_matching(
    options: &BatchStackOptions,
    load: &mut (impl FnMut(BatchStackPass, usize) -> Result<LinearImage> + ?Sized),
    pass: BatchStackPass,
    index: usize,
    shape: Option<(usize, usize, usize)>,
    expected_checksum: u64,
) -> Result<LinearImage> {
    let image = load_unchanged(options, load, pass, index, shape)?;
    if sample_checksum(&image.data) != expected_checksum {
        return Err(Error::Stack(format!(
            "registered frame {index} changed between batch passes"
        )));
    }
    Ok(image)
}

/// West's weighted running moments of one pixel's samples, stored in single
/// precision to hold the pass's memory to 16 bytes per sample and updated in
/// double precision. With every weight 1 they are Welford's: `weight_sum`
/// equals `count`.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Moments {
    mean: f32,
    m2: f32,
    weight_sum: f32,
    count: u32,
}

impl Moments {
    /// These moments with one more sample of weight `weight`.
    #[inline]
    fn with(self, value: f32, weight: f64) -> Self {
        let (mean, m2) = (f64::from(self.mean), f64::from(self.m2));
        let weight_sum = f64::from(self.weight_sum) + weight;
        let value = f64::from(value);
        let weighted_delta = (value - mean) * weight;
        let next_mean = mean + weighted_delta / weight_sum;
        Self {
            mean: next_mean as f32,
            m2: (m2 + weighted_delta * (value - next_mean)) as f32,
            weight_sum: weight_sum as f32,
            count: self.count + 1,
        }
    }

    /// These moments with one sample of weight `weight` taken back out.
    #[inline]
    fn without(self, value: f32, weight: f64) -> Self {
        let weight_sum = f64::from(self.weight_sum) - weight;
        if self.count <= 1 || weight_sum.is_nan() || weight_sum <= 0.0 {
            return Self::default();
        }
        let (mean, m2) = (f64::from(self.mean), f64::from(self.m2));
        let value = f64::from(value);
        let other_mean = mean + weight * (mean - value) / weight_sum;
        Self {
            mean: other_mean as f32,
            m2: (m2 - weight * (value - mean) * (value - other_mean)).max(0.0) as f32,
            weight_sum: weight_sum as f32,
            count: self.count - 1,
        }
    }

    /// The same moments with `m2` scaled by `factor`, correcting a variance
    /// estimate known to run low.
    #[inline]
    fn scaled(self, factor: f64) -> Self {
        Self {
            m2: (f64::from(self.m2) * factor) as f32,
            ..self
        }
    }

    /// Whether a sample of weight `weight` lies outside the prediction limits
    /// these moments, its peers, set for it. A peer set describes the other
    /// samples, so the thresholds are those for `count + 1` observations.
    /// `m2 / (count - 1)` estimates a weight-1 sample's variance; the
    /// candidate's residual from the peers' weighted mean has variance
    /// `s^2 (1/w + 1/W)`, and the Student-t thresholds already carry the
    /// unweighted factor `1 + 1/count`, so sigma is scaled by the ratio of
    /// the two, which is exactly 1 when every weight is 1. Sigma never falls
    /// below the configured floor, nor below a few steps of single precision
    /// at the mean, since the samples themselves carry no finer distinction.
    /// Fewer than two peers reject nothing. `inverse_weight` is
    /// `1 / weight`, worked out once per frame.
    #[inline]
    fn rejects(self, value: f32, weight: f64, inverse_weight: f64, rejection: &Rejection) -> bool {
        let weight_sum = f64::from(self.weight_sum);
        if self.count < 2 || weight_sum.is_nan() || weight_sum <= 0.0 {
            return false;
        }
        let peers = f64::from(self.count);
        let mean = f64::from(self.mean);
        // Equal weights make the scale exactly 1; skip its divisions.
        let scale = if weight == 1.0 && weight_sum == peers {
            1.0
        } else {
            ((inverse_weight + 1.0 / weight_sum) / rejection.peer_factor[self.count as usize])
                .sqrt()
        };
        let sigma = ((f64::from(self.m2) / (peers - 1.0)).sqrt() * scale)
            .max(f64::from(rejection.minimum_sigma))
            .max(mean.abs() * PRECISION_STEPS * f64::from(f32::EPSILON));
        let (low, high) = rejection.thresholds[self.count as usize + 1];
        let residual = f64::from(value) - mean;
        residual < -low * sigma || residual > high * sigma
    }
}

/// Steps of single precision at a pixel's mean below which samples are
/// treated as equal.
const PRECISION_STEPS: f64 = 8.0;

/// What every pass needs to judge a sample: the prediction limits by depth,
/// the noise floor, and the corrections for the two estimates' known low
/// variance.
pub(crate) struct Rejection {
    thresholds: Vec<(f64, f64)>,
    /// By a peer count `n`: `1 + 1/n`, the unweighted factor the Student-t
    /// thresholds carry, worked out once rather than per sample.
    peer_factor: Vec<f64>,
    minimum_sigma: f32,
    /// By a pixel's sample count `n`: `E[z^2]` of the largest of `n`
    /// standard normal samples, which the trimmed first estimate leaves out
    /// along with the smallest.
    expected_extreme_square: Vec<f64>,
    /// One over the variance of a standard normal clipped at the configured
    /// sigmas, which is what the kept moments of Gaussian noise estimate:
    /// the factor that scales them back up.
    clipped_correction: f64,
}

impl Rejection {
    pub(crate) fn new(frame_count: usize, options: &BatchStackOptions) -> Self {
        let normal = Normal::new(0.0, 1.0).expect("valid standard normal parameters");
        let (low, high) = (
            f64::from(options.rejection.low_sigma),
            f64::from(options.rejection.high_sigma),
        );
        let kept = normal.cdf(high) - normal.cdf(-low);
        let (density_low, density_high) = (normal.pdf(low), normal.pdf(high));
        let clipped_variance = 1.0
            - (low * density_low + high * density_high) / kept
            - ((density_low - density_high) / kept).powi(2);
        // E[z^2] of the maximum of n samples: the integral of
        // z^2 n phi(z) Phi(z)^(n-1) over a grid wide enough for any count.
        const STEPS: usize = 1600;
        let (from, to) = (-8.0_f64, 8.0_f64);
        let step = (to - from) / STEPS as f64;
        let grid = (0..=STEPS)
            .map(|index| {
                let z = from + index as f64 * step;
                (z, normal.pdf(z), normal.cdf(z))
            })
            .collect::<Vec<_>>();
        let expected_extreme_square = (0..=frame_count)
            .map(|count| {
                if (count as u32) < TRIMMED_FIRST_ESTIMATE {
                    return 0.0;
                }
                let n = count as f64;
                grid.iter()
                    .map(|&(z, density, cumulative)| {
                        z * z * n * density * cumulative.powf(n - 1.0) * step
                    })
                    .sum()
            })
            .collect();
        let clipped_variance = clipped_variance.clamp(0.05, 1.0);
        Self {
            thresholds: rejection_thresholds(frame_count, options),
            peer_factor: (0..=frame_count)
                .map(|count| 1.0 + 1.0 / count as f64)
                .collect(),
            minimum_sigma: options.minimum_sigma,
            expected_extreme_square,
            clipped_correction: 1.0 / clipped_variance,
        }
    }

    /// These constants in single precision, by sample count, for the GPU's
    /// band kernel.
    #[cfg(feature = "gpu")]
    pub(crate) fn gpu_tables(&self) -> crate::gpu::BandTables {
        let counts = self.thresholds.len();
        crate::gpu::BandTables {
            thresholds: self
                .thresholds
                .iter()
                .map(|&(low, high)| [low as f32, high as f32])
                .collect(),
            factors: (0..counts)
                .map(|count| {
                    let trimmed = count as u32 >= TRIMMED_FIRST_ESTIMATE;
                    [
                        self.peer_factor[count] as f32,
                        if trimmed {
                            self.trim_factor(count as u32, true) as f32
                        } else {
                            1.0
                        },
                        if trimmed {
                            self.trim_factor(count as u32, false) as f32
                        } else {
                            1.0
                        },
                        0.0,
                    ]
                })
                .collect(),
            minimum_sigma: self.minimum_sigma,
            clipped_correction: self.clipped_correction as f32,
            precision: (PRECISION_STEPS * f64::from(f32::EPSILON)) as f32,
        }
    }

    /// The factor that corrects a trimmed first estimate of `count` samples,
    /// which also leaves out the candidate when `without_candidate`.
    fn trim_factor(&self, count: u32, without_candidate: bool) -> f64 {
        let n = f64::from(count);
        let extremes = 2.0 * self.expected_extreme_square[count as usize];
        let (degrees, expected) = if without_candidate {
            (n - 4.0, n - 2.0 - extremes)
        } else {
            (n - 3.0, n - 1.0 - extremes)
        };
        if expected > 0.0 {
            degrees / expected
        } else {
            1.0
        }
    }
}

/// One pixel's first estimate. Pass 1 accumulates every sample's moments
/// and the largest and smallest sample; [`Self::finish`] then takes those two
/// out of the moments once the pixel has [`TRIMMED_FIRST_ESTIMATE`] samples
/// and records the variance corrections, so later passes pay for at most one
/// leave-one-out step per sample.
#[derive(Clone, Copy, Debug)]
pub(crate) struct FirstEstimate {
    moments: Moments,
    high: f32,
    low: f32,
    /// Until [`Self::finish`], the weight of the largest sample; after it,
    /// the variance correction for a candidate that is not an extreme.
    high_weight_or_member_factor: f32,
    /// Until [`Self::finish`], the weight of the smallest sample; after it,
    /// the variance correction for a candidate that is one.
    low_weight_or_extreme_factor: f32,
}

impl Default for FirstEstimate {
    fn default() -> Self {
        Self {
            moments: Moments::default(),
            high: f32::NEG_INFINITY,
            low: f32::INFINITY,
            high_weight_or_member_factor: 0.0,
            low_weight_or_extreme_factor: 0.0,
        }
    }
}

impl FirstEstimate {
    #[inline]
    fn take(&mut self, value: f32, weight: f64) {
        self.moments = self.moments.with(value, weight);
        if value > self.high {
            self.high = value;
            self.high_weight_or_member_factor = weight as f32;
        }
        if value < self.low {
            self.low = value;
            self.low_weight_or_extreme_factor = weight as f32;
        }
    }

    /// Trim the extremes and record the corrections. A pixel too shallow to
    /// trim keeps every sample and marks its extremes `NaN`, which no sample
    /// equals.
    fn finish(&mut self, rejection: &Rejection) {
        let count = self.moments.count;
        if count < TRIMMED_FIRST_ESTIMATE {
            self.high = f32::NAN;
            self.low = f32::NAN;
            self.high_weight_or_member_factor = 1.0;
            self.low_weight_or_extreme_factor = 1.0;
            return;
        }
        self.moments = self
            .moments
            .without(self.high, f64::from(self.high_weight_or_member_factor))
            .without(self.low, f64::from(self.low_weight_or_extreme_factor));
        self.high_weight_or_member_factor = rejection.trim_factor(count, true) as f32;
        self.low_weight_or_extreme_factor = rejection.trim_factor(count, false) as f32;
    }

    /// A sample's peers in the first estimate: every other sample, less the
    /// extremes, with the variance corrected for trimming Gaussian noise. A
    /// sample that is itself an extreme is already out.
    #[inline]
    fn peers(&self, value: f32, weight: f64) -> Moments {
        if value == self.high || value == self.low {
            self.moments
                .scaled(f64::from(self.low_weight_or_extreme_factor))
        } else {
            self.moments
                .without(value, weight)
                .scaled(f64::from(self.high_weight_or_member_factor))
        }
    }

    /// Whether the first estimate keeps a sample.
    #[inline]
    fn keeps(&self, value: f32, weight: f64, inverse_weight: f64, rejection: &Rejection) -> bool {
        !self
            .peers(value, weight)
            .rejects(value, weight, inverse_weight, rejection)
    }
}

/// Samples a pixel needs before the first estimate leaves its extremes out.
/// Below this the correction for trimming is too large to trust.
const TRIMMED_FIRST_ESTIMATE: u32 = 10;

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use std::sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    };

    fn integrate(values: &[Vec<f32>], options: &BatchStackOptions) -> StackSnapshot {
        integrate_registered_frames(values.len(), options, |_, index| {
            LinearImage::new(values[index].len(), 1, 1, values[index].clone())
        })
        .unwrap()
        .snapshot
    }

    #[test]
    fn fates_made_integrated_are_the_packed_fates_of_integrated_samples() {
        // Empty, within a word, a whole word, one past it, and several.
        for len in [0, 1, 31, 32, 33, 64, 97] {
            let fates = PackedFates::integrated(len);
            assert_eq!(fates.len(), len);
            assert_eq!(
                fates,
                PackedFates::from_fates(&vec![SampleFate::Integrated; len])
            );
            assert!(
                fates
                    .to_vec()
                    .iter()
                    .all(|&fate| fate == SampleFate::Integrated)
            );
        }
    }

    /// One frame's bright trail used to inflate the dispersion every other
    /// sample at that pixel was judged by, so hazy frames a little brighter
    /// than the rest survived there and nowhere else, drawing the trail's
    /// line in the stack. Taken from the samples at one pixel of a 98-frame
    /// M45 stack: about 300 of noise on a 16 800 sky, a trail 50 000 above it
    /// in one frame, and four hazy frames 1 600 to 9 300 above it. The trail
    /// and the three largest hazy samples must go, and the pixel must land
    /// within the stack's own noise of the sky.
    /// Deterministic test frames: sky with noise, quantized in places so
    /// samples tie with a pixel's extremes, a few bright and dark outliers
    /// (so rejection is heavy), uncovered borders and scattered `NaN` and
    /// infinite samples.
    pub(crate) fn synthetic_frames(
        width: usize,
        height: usize,
        channels: usize,
        depth: usize,
        seed: u64,
    ) -> Vec<LinearImage> {
        let mut state = seed | 1;
        let mut uniform = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 11) as f64 / (1_u64 << 53) as f64
        };
        (0..depth)
            .map(|frame| {
                let shift = frame % 4;
                let data = (0..width * height * channels)
                    .map(|sample| {
                        let pixel = sample / channels;
                        let (x, y) = (pixel % width, pixel / width);
                        if x < shift || y + shift >= height {
                            return f32::NAN;
                        }
                        let roll = uniform();
                        if roll < 0.02 {
                            return f32::NAN;
                        }
                        if roll < 0.022 {
                            return f32::INFINITY;
                        }
                        let noise = (uniform() + uniform() + uniform() - 1.5) * 40.0;
                        let mut value = 1000.0 + 300.0 * (sample % 7) as f64 + noise;
                        if roll > 0.95 {
                            value += (uniform() - 0.3) * 30_000.0;
                        }
                        if pixel.is_multiple_of(5) {
                            value = value.round();
                        }
                        value as f32
                    })
                    .collect();
                LinearImage::new(width, height, channels, data).unwrap()
            })
            .collect()
    }

    fn bits(values: &[f32]) -> Vec<u32> {
        values.iter().map(|value| value.to_bits()).collect()
    }

    /// Every output, every frame's counts and every sample's fate must be
    /// the reference's bit for bit.
    pub(crate) fn assert_same_result(
        actual: &BatchStackResult,
        actual_fates: &[Vec<SampleFate>],
        expected: &BatchStackResult,
        expected_fates: &[Vec<SampleFate>],
    ) {
        let (actual_snapshot, expected_snapshot) = (&actual.snapshot, &expected.snapshot);
        assert_eq!(
            bits(&actual_snapshot.image.data),
            bits(&expected_snapshot.image.data)
        );
        assert_eq!(
            bits(&actual_snapshot.variance.data),
            bits(&expected_snapshot.variance.data)
        );
        assert_eq!(actual_snapshot.coverage, expected_snapshot.coverage);
        assert_eq!(
            actual_snapshot.weight_sum.as_deref().map(bits),
            expected_snapshot.weight_sum.as_deref().map(bits)
        );
        assert_eq!(
            actual_snapshot.rejected_samples,
            expected_snapshot.rejected_samples
        );
        assert_eq!(
            actual_snapshot.accepted_frames,
            expected_snapshot.accepted_frames
        );
        for (actual, expected) in actual.frames.iter().zip(&expected.frames) {
            assert_eq!(actual.finite_samples, expected.finite_samples);
            assert_eq!(actual.integrated_samples, expected.integrated_samples);
        }
        assert_eq!(actual.frames.len(), expected.frames.len());
        assert_eq!(actual_fates, expected_fates);
    }

    /// Weights from a fixed pattern, one per channel, with the first frame
    /// at 1 as a replay's reference is.
    pub(crate) fn pattern_weights(depth: usize, channels: usize) -> Vec<Vec<f32>> {
        (0..depth)
            .map(|frame| {
                (0..channels)
                    .map(|channel| {
                        if frame == 0 {
                            1.0
                        } else {
                            0.35 + ((frame * 7 + channel * 3) % 11) as f32 * 0.13
                        }
                    })
                    .collect()
            })
            .collect()
    }

    /// The test cases: depths either side of the trimmed first estimate,
    /// mono and colour, equal and unequal weights.
    pub(crate) fn reference_cases() -> Vec<(Vec<LinearImage>, BatchStackOptions)> {
        let mut cases = Vec::new();
        for (depth, channels, width, height) in [
            (3, 1, 61, 47),
            (5, 3, 23, 19),
            (9, 3, 61, 47),
            (10, 1, 64, 33),
            (12, 3, 61, 47),
            (25, 1, 37, 29),
            (25, 3, 41, 31),
            // Wide enough for several tiles in a band of one row.
            (4, 3, 1501, 9),
            (11, 1, 2333, 5),
        ] {
            let frames = synthetic_frames(width, height, channels, depth, depth as u64 * 31 + 7);
            cases.push((frames.clone(), BatchStackOptions::default()));
            cases.push((
                frames.clone(),
                BatchStackOptions {
                    frame_weights: Some(pattern_weights(depth, channels)),
                    rejection: MasterRejectionOptions {
                        low_sigma: 2.5,
                        high_sigma: 3.5,
                    },
                    ..BatchStackOptions::default()
                },
            ));
            cases.push((
                frames,
                BatchStackOptions {
                    frame_weights: Some(vec![vec![1.0; channels]; depth]),
                    minimum_sigma: 5.0,
                    ..BatchStackOptions::default()
                },
            ));
        }
        cases
    }

    #[test]
    fn whole_frame_passes_match_the_original_bit_for_bit() {
        for (frames, options) in reference_cases() {
            let (expected, expected_fates) = reference::integrate(&frames, &options);
            let mut fates = vec![Vec::new(); frames.len()];
            let mut observe = |index: usize, frame_fates: PackedFates| {
                fates[index] = frame_fates.to_vec();
                Ok(())
            };
            let actual = integrate_registered_frames_observed(
                frames.len(),
                &options,
                |_, index| Ok(frames[index].clone()),
                Some(&mut observe),
            )
            .unwrap();
            assert_same_result(&actual, &fates, &expected, &expected_fates);
            let unobserved = integrate_registered_frames(frames.len(), &options, |_, index| {
                Ok(frames[index].clone())
            })
            .unwrap();
            assert_same_result(&unobserved, &fates, &expected, &expected_fates);
        }
    }

    /// Frames held in memory, read a band at a time.
    struct MemoryBands<'a>(&'a [LinearImage]);

    impl BandSource for MemoryBands<'_> {
        fn read(&self, index: usize, top: usize, band: &mut [f32]) -> Result<()> {
            let image = &self.0[index];
            let start = top * image.width * image.channels;
            band.copy_from_slice(&image.data[start..start + band.len()]);
            Ok(())
        }
    }

    /// [`MemoryBands`] whose frames each cover one region, and say so.
    struct PlacedBands<'a> {
        frames: &'a [LinearImage],
        regions: Vec<Option<crate::ReferenceRegion>>,
    }

    impl BandSource for PlacedBands<'_> {
        fn read(&self, index: usize, top: usize, band: &mut [f32]) -> Result<()> {
            MemoryBands(self.frames).read(index, top, band)
        }

        fn region(&self, index: usize) -> Option<crate::ReferenceRegion> {
            self.regions[index]
        }
    }

    /// Frames that cover only part of the grid, as on an expanded canvas, and
    /// say which part, integrate band by band as they do when every frame is
    /// read whole: bands they do not reach are not read, and tiles they do
    /// not reach, within one row or across several, leave them out, to the
    /// bit, fates and all.
    #[test]
    fn band_passes_leave_out_frames_beyond_their_regions_to_the_bit() {
        for (frames, options) in reference_cases() {
            let image = &frames[0];
            let (width, height, channels) = (image.width, image.height, image.channels);
            // Regions of every shape, some a single row or column, one frame
            // whole; samples beyond each are `NaN`.
            let regions = (0..frames.len())
                .map(|index| {
                    (index % 4 != 3).then(|| {
                        let x = (index * 7) % width;
                        let y = (index * 3) % height;
                        crate::ReferenceRegion {
                            x,
                            y,
                            width: (1 + index * 11 % width).min(width - x),
                            height: (1 + index * 5 % height).min(height - y),
                        }
                    })
                })
                .collect::<Vec<_>>();
            let placed = frames
                .iter()
                .zip(&regions)
                .map(|(frame, region)| {
                    let mut frame = frame.clone();
                    if let Some(region) = region {
                        for (pixel, samples) in frame.data.chunks_exact_mut(channels).enumerate() {
                            let (x, y) = (pixel % width, pixel / width);
                            if !(region.x..region.x + region.width).contains(&x)
                                || !(region.y..region.y + region.height).contains(&y)
                            {
                                samples.fill(f32::NAN);
                            }
                        }
                    }
                    frame
                })
                .collect::<Vec<_>>();
            for rows in [1, 2, 7, height] {
                let options = BatchStackOptions {
                    band_memory_bytes: band_memory(&placed, rows),
                    ..options.clone()
                };
                let (expected, expected_fates) = integrate_bands(
                    (width, height, channels),
                    placed.len(),
                    &options,
                    &MemoryBands(&placed),
                    true,
                    &mut |_, _| {},
                )
                .unwrap();
                let (actual, fates) = integrate_bands(
                    (width, height, channels),
                    placed.len(),
                    &options,
                    &PlacedBands {
                        frames: &placed,
                        regions: regions.clone(),
                    },
                    true,
                    &mut |_, _| {},
                )
                .unwrap();
                let unpack = |fates: Option<Vec<PackedFates>>| {
                    fates
                        .unwrap()
                        .iter()
                        .map(PackedFates::to_vec)
                        .collect::<Vec<_>>()
                };
                assert_same_result(&actual, &unpack(fates), &expected, &unpack(expected_fates));
            }
        }
    }

    /// The bytes of band memory that give bands of `rows` rows.
    fn band_memory(frames: &[LinearImage], rows: usize) -> usize {
        let image = &frames[0];
        2 * frames.len() * image.width * image.channels * 4 * rows
    }

    #[test]
    fn band_passes_match_the_original_bit_for_bit() {
        for (frames, options) in reference_cases() {
            let (expected, expected_fates) = reference::integrate(&frames, &options);
            let image = &frames[0];
            let shape = (image.width, image.height, image.channels);
            for rows in [1, 2, 7, image.height] {
                let options = BatchStackOptions {
                    band_memory_bytes: band_memory(&frames, rows),
                    ..options.clone()
                };
                let mut bands_seen = Vec::new();
                let (actual, fates) = integrate_bands(
                    shape,
                    frames.len(),
                    &options,
                    &MemoryBands(&frames),
                    true,
                    &mut |band, bands| bands_seen.push((band, bands)),
                )
                .unwrap();
                let bands = image.height.div_ceil(rows);
                assert_eq!(
                    bands_seen,
                    (0..bands).map(|band| (band, bands)).collect::<Vec<_>>()
                );
                let fates = fates
                    .unwrap()
                    .iter()
                    .map(PackedFates::to_vec)
                    .collect::<Vec<_>>();
                assert_same_result(&actual, &fates, &expected, &expected_fates);
                let (unrecorded, no_fates) = integrate_bands(
                    shape,
                    frames.len(),
                    &options,
                    &MemoryBands(&frames),
                    false,
                    &mut |_, _| {},
                )
                .unwrap();
                assert!(no_fates.is_none());
                assert_same_result(&unrecorded, &fates, &expected, &expected_fates);
            }
        }
    }

    /// Frames loaded once and kept in scratch files integrate to the bit as
    /// frames loaded on every pass do, whatever the bands, in a chosen
    /// directory or the system's, which is left as it was found. Each frame
    /// is loaded once, in order, and progress follows the loads and then
    /// the bands.
    #[test]
    fn frames_loaded_once_match_the_original_bit_for_bit() {
        for (mut frames, options) in reference_cases() {
            // A negative zero is kept as it was loaded.
            frames[1].data[0] = -0.0;
            let (expected, _) = reference::integrate(&frames, &options);
            let count = frames.len();
            let scratch = tempfile::tempdir().unwrap();
            for (rows, directory) in [
                (1, Some(scratch.path())),
                (7, None),
                (frames[0].height, Some(scratch.path())),
            ] {
                let options = BatchStackOptions {
                    band_memory_bytes: band_memory(&frames, rows),
                    scratch_directory: directory.map(std::path::Path::to_path_buf),
                    ..options.clone()
                };
                let mut loads = Vec::new();
                let mut heard = Vec::new();
                let actual = integrate_registered_frames_banded(
                    count,
                    &options,
                    |index| {
                        loads.push(index);
                        Ok(frames[index].clone())
                    },
                    |pass, index, frames| heard.push((pass, index, frames)),
                )
                .unwrap();
                assert_same_result(&actual, &[], &expected, &[]);
                assert_eq!(loads, (0..count).collect::<Vec<_>>());
                let passes = [BatchStackPass::Estimate, BatchStackPass::Integrate];
                let expected_progress = passes
                    .into_iter()
                    .flat_map(|pass| (0..count).map(move |index| (pass, index, count)))
                    .collect::<Vec<_>>();
                assert_eq!(heard, expected_progress);
                assert_eq!(std::fs::read_dir(scratch.path()).unwrap().count(), 0);
            }
        }
    }

    #[test]
    fn frames_loaded_once_need_a_usable_directory_and_matching_shapes() {
        let missing = tempfile::tempdir().unwrap().path().join("missing");
        let options = BatchStackOptions {
            scratch_directory: Some(missing),
            ..BatchStackOptions::default()
        };
        let error =
            integrate_registered_frames_banded(2, &options, |_| unreachable!(), |_, _, _| {})
                .unwrap_err();
        assert!(error.to_string().contains("scratch directory"), "{error}");
        let options = BatchStackOptions::default();
        assert!(
            integrate_registered_frames_banded(0, &options, |_| unreachable!(), |_, _, _| {})
                .is_err()
        );
        assert!(
            integrate_registered_frames_banded(
                2,
                &options,
                |index| LinearImage::new(index + 1, 1, 1, vec![1.0; index + 1]),
                |_, _, _| {}
            )
            .is_err()
        );
        let error = integrate_registered_frames_banded(
            3,
            &options,
            |index| {
                if index == 2 {
                    Err(Error::Stack("source disappeared".into()))
                } else {
                    LinearImage::new(1, 1, 1, vec![10.0])
                }
            },
            |_, _, _| {},
        )
        .unwrap_err();
        assert!(error.to_string().contains("source disappeared"));
        let flag = Arc::new(AtomicBool::new(false));
        let options = BatchStackOptions {
            cancel: Some(Arc::clone(&flag).into()),
            ..BatchStackOptions::default()
        };
        let result = integrate_registered_frames_banded(
            3,
            &options,
            |index| {
                if index == 1 {
                    flag.store(true, Ordering::Relaxed);
                }
                LinearImage::new(1, 1, 1, vec![10.0])
            },
            |_, _, _| {},
        );
        assert!(matches!(result, Err(Error::Cancelled)));
    }

    /// The next band is read while this one is integrated, and the reads
    /// must stay in the pool the caller runs in, however small.
    #[test]
    fn band_reads_stay_in_the_callers_pool() {
        struct Watched<'a> {
            frames: MemoryBands<'a>,
            pool: &'a rayon::ThreadPool,
            threads: std::sync::Mutex<std::collections::HashSet<std::thread::ThreadId>>,
        }
        impl BandSource for Watched<'_> {
            fn read(&self, index: usize, top: usize, band: &mut [f32]) -> Result<()> {
                assert!(
                    self.pool.current_thread_index().is_some(),
                    "a band was read outside the caller's pool"
                );
                self.threads
                    .lock()
                    .unwrap()
                    .insert(std::thread::current().id());
                self.frames.read(index, top, band)
            }
        }
        let (frames, options) = reference_cases().swap_remove(6);
        let (expected, expected_fates) = reference::integrate(&frames, &options);
        let image = &frames[0];
        let shape = (image.width, image.height, image.channels);
        let options = BatchStackOptions {
            band_memory_bytes: band_memory(&frames, 2),
            ..options
        };
        for threads in [1, 2] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            let source = Watched {
                frames: MemoryBands(&frames),
                pool: &pool,
                threads: Default::default(),
            };
            let (actual, fates) = pool
                .install(|| {
                    integrate_bands(shape, frames.len(), &options, &source, true, &mut |_, _| {})
                })
                .unwrap();
            let fates = fates
                .unwrap()
                .iter()
                .map(PackedFates::to_vec)
                .collect::<Vec<_>>();
            assert_same_result(&actual, &fates, &expected, &expected_fates);
            assert!(source.threads.lock().unwrap().len() <= threads);
        }
    }

    #[test]
    fn band_passes_stop_when_cancelled_or_a_read_fails() {
        let frames = synthetic_frames(41, 31, 3, 12, 5);
        let flag = Arc::new(AtomicBool::new(false));
        let options = BatchStackOptions {
            cancel: Some(Arc::clone(&flag).into()),
            band_memory_bytes: band_memory(&frames, 4),
            ..BatchStackOptions::default()
        };
        let result = integrate_bands(
            (41, 31, 3),
            frames.len(),
            &options,
            &MemoryBands(&frames),
            true,
            &mut |band, _| {
                if band == 2 {
                    flag.store(true, Ordering::Relaxed);
                }
            },
        );
        assert!(matches!(result, Err(Error::Cancelled)));

        struct Failing<'a>(MemoryBands<'a>);
        impl BandSource for Failing<'_> {
            fn read(&self, index: usize, top: usize, band: &mut [f32]) -> Result<()> {
                if index == 3 && top > 10 {
                    return Err(Error::Stack("scratch file vanished".into()));
                }
                self.0.read(index, top, band)
            }
        }
        let error = integrate_bands(
            (41, 31, 3),
            frames.len(),
            &BatchStackOptions {
                band_memory_bytes: band_memory(&frames, 4),
                ..BatchStackOptions::default()
            },
            &Failing(MemoryBands(&frames)),
            false,
            &mut |_, _| {},
        )
        .unwrap_err();
        assert!(error.to_string().contains("scratch file vanished"));
    }

    #[test]
    fn one_large_outlier_does_not_mask_moderate_ones() {
        let sky = 16_800.0;
        let mut values = (0..98)
            .map(|index| vec![sky + ((index * 37) % 21) as f32 * 50.0 - 500.0])
            .collect::<Vec<_>>();
        let outliers = [
            (17, 66_723.0),
            (96, 26_084.0),
            (91, 20_239.0),
            (97, 20_161.0),
        ];
        for (frame, value) in outliers {
            values[frame][0] = value;
        }
        values[92][0] = 18_383.0;
        let check = |options: &BatchStackOptions| {
            let result = integrate_registered_frames(values.len(), options, |_, index| {
                LinearImage::new(1, 1, 1, values[index].clone())
            })
            .unwrap();
            for (frame, _) in outliers {
                assert_eq!(
                    result.frames[frame].integrated_samples, 0,
                    "frame {frame} kept"
                );
            }
            let snapshot = result.snapshot;
            let stack_noise = 300.0 / (snapshot.coverage[0] as f32).sqrt();
            assert!(
                (snapshot.image.data[0] - sky).abs() < stack_noise,
                "{} against {sky}",
                snapshot.image.data[0]
            );
        };
        check(&BatchStackOptions::default());
        // Equal frame weights take the weighted path.
        check(&BatchStackOptions {
            frame_weights: Some(vec![vec![1.0]; values.len()]),
            ..BatchStackOptions::default()
        });
    }

    #[test]
    fn isolated_bright_and_dark_trails_are_removed_at_every_position_and_depth() {
        for depth in [3, 5, 10, 20, 100] {
            for position in 0..depth {
                let mut values = vec![vec![1000.0, 50_000.0, 12_000.0, -50.0]; depth];
                values[position][0] += 20_000.0;
                values[position][3] -= 1000.0;
                let snapshot = integrate(&values, &BatchStackOptions::default());
                assert_eq!(
                    snapshot.image.data,
                    vec![1000.0, 50_000.0, 12_000.0, -50.0],
                    "depth={depth} trail={position}"
                );
                assert_eq!(
                    snapshot.coverage,
                    vec![
                        depth as u32 - 1,
                        depth as u32,
                        depth as u32,
                        depth as u32 - 1
                    ]
                );
                assert_eq!(snapshot.rejected_samples, vec![1, 0, 0, 1]);
            }
        }
    }

    #[test]
    fn two_intermittent_trails_are_removed_with_sufficient_depth() {
        for depth in [20, 100] {
            for positions in [[0, 1], [0, depth - 1], [depth / 2, depth - 1]] {
                let mut values = vec![vec![1000.0, 30_000.0]; depth];
                for position in positions {
                    values[position][0] += 10_000.0;
                }
                let snapshot = integrate(&values, &BatchStackOptions::default());
                assert_eq!(snapshot.image.data, vec![1000.0, 30_000.0]);
                assert_eq!(snapshot.coverage, vec![depth as u32 - 2, depth as u32]);
                assert_eq!(snapshot.rejected_samples, vec![2, 0]);
            }
        }
    }

    #[test]
    fn noisy_star_field_retains_flux_while_rejecting_crossing_trails() {
        let width = 32;
        let height = 24;
        let depth = 20;
        let mut frames = Vec::new();
        let mut expected = vec![0.0_f64; width * height];
        let mut expected_count = vec![0_u32; width * height];
        for frame in 0..depth {
            let mut samples = Vec::new();
            for y in 0..height {
                for x in 0..width {
                    let r2 = (x as f32 - 13.5).powi(2) + (y as f32 - 10.5).powi(2);
                    let noise = ((frame * 7 + x * 3 + y * 11) % 11) as f32 - 5.0;
                    let value = 1000.0 + 40_000.0 * (-r2 / 8.0).exp() + noise;
                    let trail = (frame == 0 && y == 10) || (frame == 19 && x == 13);
                    samples.push(value + if trail { 20_000.0 } else { 0.0 });
                    if !trail {
                        expected[y * width + x] += f64::from(value);
                        expected_count[y * width + x] += 1;
                    }
                }
            }
            frames.push(LinearImage::new(width, height, 1, samples).unwrap());
        }
        let result =
            integrate_registered_frames(depth, &BatchStackOptions::default(), |_, index| {
                Ok(frames[index].clone())
            })
            .unwrap();
        assert_eq!(result.frames[0].finite_samples, width * height);
        assert_eq!(result.frames[0].integrated_samples, width * height - width);
        assert_eq!(
            result.frames[19].integrated_samples,
            width * height - height
        );
        let snapshot = result.snapshot;
        for (index, &sample) in snapshot.image.data.iter().enumerate() {
            let target = expected[index] / f64::from(expected_count[index]);
            assert!(
                (f64::from(sample) - target).abs() < 0.02,
                "sample {index}: {sample}, expected {target}"
            );
            assert_eq!(snapshot.coverage[index], expected_count[index]);
        }
    }

    #[test]
    #[ignore = "set SEIZA_STACKING_REAL_FRAME to a local FITS/XISF light"]
    fn real_frame_pixels_survive_injected_early_and_late_crossing_trails() {
        let path = std::env::var("SEIZA_STACKING_REAL_FRAME").expect("fixture path required");
        let frame = crate::FitsFrame::open(path)
            .unwrap()
            .into_prepared()
            .unwrap();
        let region = crate::ReferenceRegion {
            x: frame.image.width / 2 - 128,
            y: frame.image.height / 2 - 128,
            width: 256,
            height: 256,
        };
        let source = frame.image.crop(region).unwrap();
        let depth = 20;
        let mut expected = vec![0.0_f64; source.sample_count()];
        let mut counts = vec![0_u32; source.sample_count()];
        let mut inputs = Vec::new();
        for index in 0..depth {
            let mut image = source.clone();
            for (sample, value) in image.data.iter_mut().enumerate() {
                if !value.is_finite() {
                    continue;
                }
                let pixel = sample / image.channels;
                let (x, y) = (pixel % image.width, pixel / image.width);
                let noise = ((index * 7 + x * 3 + y * 11) % 11) as f32 - 5.0;
                *value += noise;
                let trail = (index == 0 && x == 128) || (index == depth - 1 && y == 128);
                if trail {
                    *value += 100_000.0;
                } else {
                    expected[sample] += f64::from(*value);
                    counts[sample] += 1;
                }
            }
            inputs.push(image);
        }
        let result =
            integrate_registered_frames(depth, &BatchStackOptions::default(), |_, index| {
                Ok(inputs[index].clone())
            })
            .unwrap();
        for (sample, &value) in result.snapshot.image.data.iter().enumerate() {
            if counts[sample] == 0 {
                assert!(value.is_nan());
                continue;
            }
            assert_eq!(result.snapshot.coverage[sample], counts[sample]);
            let target = expected[sample] / f64::from(counts[sample]);
            assert!(
                (f64::from(value) - target).abs() < 0.0625,
                "sample {sample}: {value}, expected {target}"
            );
        }
    }

    #[test]
    fn finite_coverage_is_per_sample_and_low_depth_is_not_clipped() {
        let frames = [
            vec![1.0, 3.0, f32::NAN, f32::NAN, 7.0, 2.0],
            vec![1.0, 30.0, 6.0, f32::INFINITY, 7.0, f32::NAN],
            vec![99.0, f32::NAN, f32::NAN, f32::NEG_INFINITY, 7.0, f32::NAN],
        ];
        let snapshot = integrate(&frames, &BatchStackOptions::default());
        assert_eq!(&snapshot.image.data[..3], &[1.0, 16.5, 6.0]);
        assert!(snapshot.image.data[3].is_nan());
        assert_eq!(&snapshot.image.data[4..], &[7.0, 2.0]);
        assert_eq!(snapshot.coverage, vec![2, 2, 1, 0, 3, 1]);
        assert_eq!(snapshot.rejected_samples, vec![1, 0, 0, 0, 0, 0]);
        assert_eq!(snapshot.variance.data, vec![0.0, 364.5, 0.0, 0.0, 0.0, 0.0]);
    }

    #[test]
    fn rgb_samples_keep_physical_scale_and_independent_masks() {
        let frames = [
            vec![10.0, 2000.0, 30_000.0],
            vec![10.0, 9000.0, 30_000.0],
            vec![10.0, 2000.0, 30_000.0],
        ];
        let snapshot = integrate_registered_frames(3, &BatchStackOptions::default(), |_, index| {
            LinearImage::new(1, 1, 3, frames[index].clone())
        })
        .unwrap()
        .snapshot;
        assert_eq!(snapshot.image.channels, 3);
        assert_eq!(snapshot.image.data, vec![10.0, 2000.0, 30_000.0]);
        assert_eq!(snapshot.coverage, vec![3, 2, 3]);
    }

    #[test]
    fn explicit_noise_floor_preserves_near_constant_samples() {
        let snapshot = integrate(
            &[vec![1000.0], vec![1000.0], vec![1001.0]],
            &BatchStackOptions {
                minimum_sigma: 1.0,
                ..BatchStackOptions::default()
            },
        );
        assert_eq!(snapshot.coverage, vec![3]);
        assert!((snapshot.image.data[0] - 1000.3333).abs() < 0.001);
    }

    #[test]
    fn independent_gaussian_noise_retains_unbiased_finite_means() {
        let pixels = 16_384;
        let mut seed = 0x923a_583d_13b7_049e_u64;
        let mut uniform = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            ((seed >> 11) as f64 + 0.5) / (1_u64 << 53) as f64
        };
        for depth in [3, 5, 20, 100] {
            let mut inputs = Vec::new();
            let mut raw = vec![0.0_f64; pixels];
            for _ in 0..depth {
                let values: Vec<_> = raw
                    .iter_mut()
                    .map(|mean| {
                        let noise = (-2.0 * uniform().ln()).sqrt()
                            * (std::f64::consts::TAU * uniform()).cos();
                        let value = (1000.0 + 10.0 * noise) as f32;
                        *mean += f64::from(value) / depth as f64;
                        value
                    })
                    .collect();
                inputs.push(values);
            }
            let snapshot = integrate(&inputs, &BatchStackOptions::default());
            let bias = snapshot
                .image
                .data
                .iter()
                .map(|&value| f64::from(value) - 1000.0)
                .sum::<f64>()
                / pixels as f64;
            let rms = (snapshot
                .image
                .data
                .iter()
                .map(|&value| (f64::from(value) - 1000.0).powi(2))
                .sum::<f64>()
                / pixels as f64)
                .sqrt();
            let raw_rms = (raw
                .iter()
                .map(|value| (value - 1000.0).powi(2))
                .sum::<f64>()
                / pixels as f64)
                .sqrt();
            let rejected: u32 = snapshot.rejected_samples.iter().sum();
            let rejected_fraction = f64::from(rejected) / (pixels * depth) as f64;
            eprintln!(
                "Gaussian depth={depth}: bias={bias:.5} clipped_rmse={rms:.5} mean_rmse={raw_rms:.5} rejected={rejected_fraction:.5}"
            );
            assert!(snapshot.image.data.iter().all(|value| value.is_finite()));
            assert!(snapshot.coverage.iter().all(|&count| count > 0));
            assert!(bias.abs() < 0.2);
            assert!(rms / raw_rms < 1.03);
            assert!((rejected_fraction - 0.0027).abs() < 0.001);
        }
    }

    #[test]
    fn predictive_thresholds_keep_asymmetric_tail_probabilities() {
        let options = BatchStackOptions {
            rejection: MasterRejectionOptions {
                low_sigma: 2.0,
                high_sigma: 4.0,
            },
            ..BatchStackOptions::default()
        };
        let thresholds = rejection_thresholds(100, &options);
        let normal = Normal::new(0.0, 1.0).unwrap();
        for count in [3, 5, 20, 100] {
            let peers = (count - 1) as f64;
            let predictive = StudentsT::new(0.0, (1.0 + 1.0 / peers).sqrt(), peers - 1.0).unwrap();
            let (low, high) = thresholds[count];
            assert!(low < high);
            assert!((predictive.cdf(-low) - normal.sf(2.0)).abs() < 1.0e-10);
            assert!((predictive.cdf(-high) - normal.sf(4.0)).abs() < 1.0e-10);
        }
        assert!(thresholds[3].0 > thresholds[5].0);
        assert!(thresholds[5].0 > thresholds[100].0);
        let high = rejection_thresholds(
            3,
            &BatchStackOptions {
                rejection: MasterRejectionOptions {
                    low_sigma: 40.0,
                    high_sigma: 40.0,
                },
                ..BatchStackOptions::default()
            },
        );
        assert_eq!(high[3], (f64::INFINITY, f64::INFINITY));
    }

    #[test]
    fn cancellation_and_loader_errors_do_not_return_partial_images() {
        let flag = Arc::new(AtomicBool::new(false));
        let options = BatchStackOptions {
            cancel: Some(Arc::clone(&flag).into()),
            ..BatchStackOptions::default()
        };
        let mut calls = 0;
        let result = integrate_registered_frames(3, &options, |pass, index| {
            calls += 1;
            if pass == BatchStackPass::Integrate && index == 0 {
                flag.store(true, Ordering::Relaxed);
            }
            LinearImage::new(1, 1, 1, vec![10.0])
        });
        assert!(matches!(result, Err(Error::Cancelled)));
        assert_eq!(calls, 7);
        let error = integrate_registered_frames(3, &BatchStackOptions::default(), |pass, _| {
            if pass == BatchStackPass::Integrate {
                Err(Error::Stack("source disappeared".into()))
            } else {
                LinearImage::new(1, 1, 1, vec![10.0])
            }
        })
        .unwrap_err();
        assert!(error.to_string().contains("source disappeared"));
    }

    #[test]
    fn changed_shapes_samples_and_invalid_options_are_rejected() {
        let options = BatchStackOptions::default();
        assert!(integrate_registered_frames(0, &options, |_, _| unreachable!()).is_err());
        assert!(
            integrate_registered_frames(
                2,
                &BatchStackOptions {
                    minimum_sigma: f32::NAN,
                    ..options.clone()
                },
                |_, _| unreachable!()
            )
            .is_err()
        );
        assert!(
            integrate_registered_frames(2, &options, |_, index| LinearImage::new(
                index + 1,
                1,
                1,
                vec![1.0; index + 1]
            ))
            .is_err()
        );
        let error = integrate_registered_frames(2, &options, |pass, _| {
            LinearImage::new(
                1,
                1,
                1,
                vec![if pass == BatchStackPass::Estimate {
                    1.0
                } else {
                    2.0
                }],
            )
        })
        .unwrap_err();
        assert!(error.to_string().contains("changed between batch passes"));
        assert!(
            integrate_registered_frames(1, &options, |_, _| Ok(LinearImage {
                width: 2,
                height: 2,
                channels: 1,
                data: vec![1.0]
            }))
            .is_err()
        );
    }
}
