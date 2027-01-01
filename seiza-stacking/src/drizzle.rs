//! Drizzle integration: each calibrated source pixel, shrunk to a drop,
//! is carried through its frame's registration onto an output grid that can
//! be finer than the reference, and spread over the output pixels it
//! overlaps in proportion to the overlap.
//!
//! Unlike resampling, a drop never mixes neighbouring source pixels, so
//! dithered frames resolve detail that interpolation smooths away, and at
//! twice the reference scale an undersampled star can be recovered at a
//! finer pixel. A Bayer frame drizzles its photosites: each lands in its own
//! colour only, with no demosaicing at all.
//!
//! The drizzle pass follows a rejecting integration on the reference grid,
//! as PixInsight's DrizzleIntegration follows ImageIntegration: a source
//! pixel whose registered sample the integration rejected is left out, and
//! each pixel is normalized with its frame's map at the registered position.

use crate::batch::{
    BatchStackOptions, BatchStackPass, BatchStackResult, FrameCorrection, PackedFates, SampleFate,
};
use crate::image::BayerLayout;
use crate::normalization::CoefficientSampler;
use crate::registration::PolynomialWarp;
use crate::{
    Error, LinearImage, NormalizationMap, ReferenceRegion, RegisteredFrameMapping, Result,
};
use rayon::prelude::*;
use std::sync::Arc;

/// The largest [`DrizzleOptions::scale`].
pub const MAX_DRIZZLE_SCALE: u32 = 4;

/// The drop size [`DrizzleOptions::drop_shrink`] `None` gives a monochrome
/// frame: WBPP's.
pub const MONOCHROME_DROP_SHRINK: f32 = 0.9;

/// The drop size [`DrizzleOptions::drop_shrink`] `None` gives a Bayer
/// frame: WBPP's. Its photosites of one colour already leave gaps between
/// them, so its drops are not shrunk.
pub const BAYER_DROP_SHRINK: f32 = 1.0;

/// Drizzle output scale and drop size.
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize)]
pub struct DrizzleOptions {
    /// Output pixels per reference pixel along each axis: 1 keeps the
    /// reference grid, 2 doubles its resolution. At most
    /// [`MAX_DRIZZLE_SCALE`].
    pub scale: u32,
    /// Drop side as a fraction of a source pixel, in `(0, 1]`. Smaller drops
    /// keep more resolution and need more frames, with more dithering, to
    /// cover every output pixel. `None` uses WBPP's defaults:
    /// [`MONOCHROME_DROP_SHRINK`] for a monochrome frame and
    /// [`BAYER_DROP_SHRINK`] for a Bayer frame.
    pub drop_shrink: Option<f32>,
}

impl Default for DrizzleOptions {
    /// WBPP's defaults: the reference scale, with drops sized by frame type.
    fn default() -> Self {
        Self {
            scale: 1,
            drop_shrink: None,
        }
    }
}

impl DrizzleOptions {
    /// Check the scale and drop size.
    pub fn validate(&self) -> Result<()> {
        if !(1..=MAX_DRIZZLE_SCALE).contains(&self.scale) {
            return Err(Error::Stack(format!(
                "drizzle scale must be 1 to {MAX_DRIZZLE_SCALE}"
            )));
        }
        if let Some(shrink) = self.drop_shrink
            && !(shrink.is_finite() && shrink > 0.0 && shrink <= 1.0)
        {
            return Err(Error::Stack(
                "drizzle drop shrink must be greater than 0 and at most 1".into(),
            ));
        }
        Ok(())
    }

    /// The drop side a source takes: [`Self::drop_shrink`], or WBPP's
    /// default for its kind of frame, a Bayer frame's when `bayer`.
    pub(crate) fn shrink_for(&self, bayer: bool) -> f32 {
        self.drop_shrink.unwrap_or(if bayer {
            BAYER_DROP_SHRINK
        } else {
            MONOCHROME_DROP_SHRINK
        })
    }
}

/// A drizzled integration on a grid `scale` times the reference's.
#[derive(Clone, Debug)]
pub struct DrizzleResult {
    /// The weighted mean of every drop over each output pixel; `NaN` where
    /// no drop landed, as can happen along the edges or, with too little
    /// dithering, between a Bayer frame's photosites at a finer scale.
    pub image: LinearImage,
    /// The total weight behind each output sample: drop area in output
    /// pixels times frame weight, summed over frames.
    pub weight: LinearImage,
    /// The output scale relative to the reference grid.
    pub scale: u32,
    /// What the drizzled frames record of how they were taken.
    pub acquisition: crate::Acquisition,
}

/// One frame's calibrated source, read for [`integrate_and_drizzle_registered_frames_banded`].
#[derive(Clone, Debug)]
pub struct DrizzleSource {
    /// The calibrated frame before debayering or resampling: one channel
    /// with `layout` for a Bayer frame, otherwise one channel per output
    /// channel.
    pub image: LinearImage,
    pub layout: Option<BayerLayout>,
    /// The frame's mapping from its own pixels to the reference grid, with
    /// the normalization its registered image was given.
    pub mapping: RegisteredFrameMapping,
}

/// The most frames drizzled together, each output tile taking them in turn.
const FRAMES_TOGETHER: usize = 4;

/// [`crate::integrate_registered_frames_banded`], then a drizzle of every
/// frame onto a grid `drizzle.scale` times the reference's, from the
/// rejections that integration made.
///
/// This is [`crate::LiveStacker::reintegrate_drizzled`] for a caller that
/// prepares its own registered frames. `load` returns frame `index`
/// calibrated, registered and normalized, as
/// [`crate::integrate_registered_frames_banded`] requires; for a Bayer frame
/// it is the demosaiced image. After the integration, `load_source` returns
/// the same frame calibrated but neither debayered nor resampled, with the
/// mapping and normalization its registered image was made with. A source
/// pixel whose registered sample the integration rejected is left out, and
/// every pixel is normalized and weighted as its registered sample was,
/// with [`BatchStackOptions::frame_weights`] when it is set. A Bayer frame
/// drizzles its photosites, each into its own colour.
///
/// The drizzle needs eight bytes per output sample on top of the
/// integration's memory, and the integration keeps every sample's fate for
/// it, a quarter of a byte per sample per frame. Up to four sources, within
/// half of [`BatchStackOptions::band_memory_bytes`], are drizzled together.
///
/// When [`BatchStackOptions::mosaic_panels`] names panels, each source pixel
/// takes the background correction its registered sample took, and its
/// weight is blended as that sample's was where its panel hands over to a
/// deeper one, so the drizzle keeps the integration's matched skies and
/// seams.
///
/// `progress` hears what [`crate::integrate_registered_frames_banded`]
/// reports, with the [`BatchStackPass::Integrate`] frame indices spread over
/// the bands and the drizzle, which reports each frame as it reads its
/// source. When the frames were integrated whole, the drizzle reports
/// [`BatchStackPass::Integrate`] for each frame once more.
pub fn integrate_and_drizzle_registered_frames_banded(
    frame_count: usize,
    options: &BatchStackOptions,
    drizzle: &DrizzleOptions,
    mut load: impl FnMut(usize) -> Result<LinearImage>,
    mut load_source: impl FnMut(usize) -> Result<DrizzleSource>,
    mut progress: impl FnMut(BatchStackPass, usize, usize),
) -> Result<(BatchStackResult, DrizzleResult)> {
    drizzle.validate()?;
    let banded = crate::batch::integrate_registered_frames_banded_with(
        frame_count,
        options,
        &mut load,
        &mut progress,
        true,
    )?;
    let mut fates = banded
        .fates
        .expect("a drizzle's integration records its fates");
    let image = &banded.result.snapshot.image;
    let (width, height, channels) = (image.width, image.height, image.channels);
    let mut accumulator = DrizzleAccumulator::new(*drizzle, width, height, channels)?;
    let units = banded.bands.map(|bands| bands + frame_count);
    let mut reported = 0;
    let mut report = |index: usize| match (banded.bands, units) {
        (Some(bands), Some(units)) => {
            let until = ((bands + index + 1) * frame_count)
                .div_ceil(units)
                .min(frame_count);
            while reported < until {
                progress(BatchStackPass::Integrate, reported, frame_count);
                reported += 1;
            }
        }
        _ => progress(BatchStackPass::Integrate, index, frame_count),
    };
    let weight = |index: usize| match &options.frame_weights {
        Some(weights) => weights[index].clone(),
        None => vec![1.0; channels],
    };
    let frame_bytes = width * height * channels * std::mem::size_of::<f32>();
    let together = FRAMES_TOGETHER.min((options.band_memory_bytes / 2 / frame_bytes.max(1)).max(1));
    let mut first = 0;
    while first < frame_count {
        crate::batch::check_cancelled(options)?;
        let last = (first + together).min(frame_count);
        let sources = (first..last)
            .map(|index| {
                report(index);
                load_source(index)
            })
            .collect::<Result<Vec<_>>>()?;
        let taken = (first..last)
            .map(|index| std::mem::take(&mut fates[index]))
            .collect::<Vec<_>>();
        let weights = (first..last).map(weight).collect::<Vec<_>>();
        let frames = (first..last)
            .zip(&sources)
            .zip(taken.iter().zip(&weights))
            .map(|((index, source), (fates, weight))| DrizzleFrame {
                image: &source.image,
                layout: source.layout,
                mapping: &source.mapping,
                normalization: source.mapping.normalization(),
                fates,
                weight,
                panel: banded
                    .corrections
                    .as_ref()
                    .map(|corrections| corrections.frame(index)),
            })
            .collect::<Vec<_>>();
        accumulator.add_frames(&frames)?;
        first = last;
    }
    crate::batch::check_cancelled(options)?;
    Ok((banded.result, accumulator.finish()?))
}

/// Output rows and columns handled together. A tile's source pixels are
/// found from its corners, so tiles keep that search tight even where frames
/// are rotated against the reference.
const TILE: usize = 64;

/// Source pixels between the nodes at which a warped frame's
/// source-to-reference map is solved exactly. In between it is interpolated;
/// a quadratic lens warp bends far too little over this span to matter.
const GRID_STEP: usize = 16;

/// Part of a drizzle's output grid, in output pixels from 0; the upper
/// bounds are exclusive.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct OutputWindow {
    left: usize,
    top: usize,
    right: usize,
    bottom: usize,
}

impl OutputWindow {
    fn width(&self) -> usize {
        self.right - self.left
    }

    fn height(&self) -> usize {
        self.bottom - self.top
    }
}

/// The output rows and columns one band's slices of the sums hold, a row
/// after another from the top left.
#[derive(Clone, Copy)]
struct Slab {
    top: usize,
    bottom: usize,
    left: usize,
    right: usize,
    /// Samples in one row of the slices.
    row_samples: usize,
}

impl Slab {
    /// For a band of the whole grid, whose tiles read no slab.
    const UNUSED: Self = Self {
        top: 0,
        bottom: 0,
        left: 0,
        right: 0,
        row_samples: 0,
    };
}

/// The running sums of a drizzle integration, over the whole output grid or
/// over a window of it.
pub(crate) struct DrizzleAccumulator {
    options: DrizzleOptions,
    reference_width: usize,
    reference_height: usize,
    channels: usize,
    /// The whole output grid's width and height, whatever part of it the
    /// sums hold.
    width: usize,
    height: usize,
    /// The part of the output grid `sum` and `weight` hold, a row after
    /// another.
    window: OutputWindow,
    /// Whether the sums are fed as a window, each band clipped from the
    /// grid's tiles, rather than as the whole grid.
    windowed: bool,
    sum: Vec<f32>,
    weight: Vec<f32>,
}

/// One calibrated frame ready to drizzle.
pub(crate) struct DrizzleFrame<'a> {
    /// The calibrated frame before debayering: one channel with `layout` for
    /// a Bayer frame, otherwise one channel per output channel.
    pub(crate) image: &'a LinearImage,
    pub(crate) layout: Option<BayerLayout>,
    pub(crate) mapping: &'a RegisteredFrameMapping,
    pub(crate) normalization: &'a NormalizationMap,
    /// What the integration did with each registered sample of this frame,
    /// on the reference grid.
    pub(crate) fates: &'a PackedFates,
    /// Per-channel frame weight.
    pub(crate) weight: &'a [f32],
    /// The background matching and seam blending a mosaic's integration
    /// gave this frame's registered samples, or `None` outside a mosaic.
    pub(crate) panel: Option<FrameCorrection<'a>>,
}

impl DrizzleAccumulator {
    pub(crate) fn new(
        options: DrizzleOptions,
        reference_width: usize,
        reference_height: usize,
        channels: usize,
    ) -> Result<Self> {
        let (width, height) = Self::grid(&options, reference_width, reference_height, channels)?;
        let window = OutputWindow {
            left: 0,
            top: 0,
            right: width,
            bottom: height,
        };
        Self::over(
            options,
            (reference_width, reference_height, channels),
            (width, height),
            window,
            false,
        )
    }

    /// The sums of a drizzle of `region` of the reference grid alone: the
    /// output pixels over it, each of which takes what it would take in a
    /// drizzle of the whole grid, to the bit. `region` must hold a pixel and
    /// lie inside the reference grid.
    // Used by drizzle::evaluation.
    #[allow(dead_code)]
    fn for_region(
        options: DrizzleOptions,
        reference_width: usize,
        reference_height: usize,
        channels: usize,
        region: ReferenceRegion,
    ) -> Result<Self> {
        let (width, height) = Self::grid(&options, reference_width, reference_height, channels)?;
        let right = region
            .x
            .checked_add(region.width)
            .filter(|&right| right <= reference_width);
        let bottom = region
            .y
            .checked_add(region.height)
            .filter(|&bottom| bottom <= reference_height);
        let (Some(right), Some(bottom)) = (right, bottom) else {
            return Err(Error::Stack(
                "a drizzle region must lie inside the reference grid".into(),
            ));
        };
        if region.width == 0 || region.height == 0 {
            return Err(Error::Stack("a drizzle region must hold a pixel".into()));
        }
        let scaled = |reference: usize| {
            reference
                .checked_mul(options.scale as usize)
                .ok_or_else(|| Error::Stack("drizzle output dimensions overflow".into()))
        };
        let window = OutputWindow {
            left: scaled(region.x)?,
            top: scaled(region.y)?,
            right: scaled(right)?,
            bottom: scaled(bottom)?,
        };
        // A region that is the whole grid is drizzled as the whole grid is.
        let whole = window.width() == width && window.height() == height;
        Self::over(
            options,
            (reference_width, reference_height, channels),
            (width, height),
            window,
            !whole,
        )
    }

    /// The sums of `window` of the output grid alone, fed as a window
    /// whatever its size. `window` must hold a pixel and lie inside the
    /// grid.
    // Used by drizzle::geometry.
    #[allow(dead_code)]
    fn for_window(
        options: DrizzleOptions,
        reference_width: usize,
        reference_height: usize,
        channels: usize,
        window: OutputWindow,
    ) -> Result<Self> {
        let (width, height) = Self::grid(&options, reference_width, reference_height, channels)?;
        if window.left >= window.right
            || window.top >= window.bottom
            || window.right > width
            || window.bottom > height
        {
            return Err(Error::Stack(
                "a drizzle window must hold a pixel and lie inside the output grid".into(),
            ));
        }
        Self::over(
            options,
            (reference_width, reference_height, channels),
            (width, height),
            window,
            true,
        )
    }

    /// The whole output grid's width and height, once the options and the
    /// channel count are checked.
    fn grid(
        options: &DrizzleOptions,
        reference_width: usize,
        reference_height: usize,
        channels: usize,
    ) -> Result<(usize, usize)> {
        options.validate()?;
        // As the integration the drizzle follows requires.
        if !matches!(channels, 1 | 3) {
            return Err(Error::Stack("a drizzle needs one or three channels".into()));
        }
        let scale = options.scale as usize;
        reference_width
            .checked_mul(scale)
            .zip(reference_height.checked_mul(scale))
            .filter(|&(width, height)| {
                width
                    .checked_mul(height)
                    .and_then(|pixels| pixels.checked_mul(channels))
                    .is_some()
            })
            .ok_or_else(|| Error::Stack("drizzle output dimensions overflow".into()))
    }

    /// Empty sums for `window` of a `grid.0` by `grid.1` output grid over a
    /// reference of `reference.0` by `reference.1` pixels and `reference.2`
    /// channels.
    fn over(
        options: DrizzleOptions,
        reference: (usize, usize, usize),
        grid: (usize, usize),
        window: OutputWindow,
        windowed: bool,
    ) -> Result<Self> {
        let (reference_width, reference_height, channels) = reference;
        let samples = window
            .width()
            .checked_mul(window.height())
            .and_then(|pixels| pixels.checked_mul(channels))
            .ok_or_else(|| Error::Stack("drizzle output dimensions overflow".into()))?;
        Ok(Self {
            options,
            reference_width,
            reference_height,
            channels,
            width: grid.0,
            height: grid.1,
            window,
            windowed,
            sum: vec![0.0; samples],
            weight: vec![0.0; samples],
        })
    }

    /// Drop every unrejected pixel of one frame onto the output grid.
    pub(crate) fn add(&mut self, frame: &DrizzleFrame<'_>) -> Result<()> {
        self.add_frames(std::slice::from_ref(frame))
    }

    /// Drop every unrejected pixel of each frame in turn onto the output
    /// grid, as [`Self::add`] would one frame after another, to the bit.
    ///
    /// Each output tile takes every frame before the next tile, so its sums
    /// stay in the core's cache rather than streaming the whole grid, eight
    /// bytes per output sample, through memory once per frame.
    pub(crate) fn add_frames(&mut self, frames: &[DrizzleFrame<'_>]) -> Result<()> {
        let channels = self.channels;
        let shared = share_frames(
            frames,
            (self.reference_width, self.reference_height, channels),
        )?;
        if self.windowed {
            return accumulate(&mut [self], &shared);
        }
        let maps = self.maps(&shared);
        let contexts = self.contexts(&shared, &maps);
        if contexts.is_empty() {
            return Ok(());
        }
        let band_samples = self.width * channels * TILE;
        self.sum
            .par_chunks_mut(band_samples)
            .zip(self.weight.par_chunks_mut(band_samples))
            .enumerate()
            .for_each(|(band, (sum, weight))| drizzle_band(&contexts, band * TILE, sum, weight));
        Ok(())
    }

    /// Each frame's forward map with the drops this drizzle's scale and drop
    /// size give it.
    fn maps(&self, frames: &[SharedFrame<'_>]) -> Vec<ForwardMap> {
        let scale = f64::from(self.options.scale);
        frames
            .iter()
            .map(|shared| {
                let shrink = self.options.shrink_for(shared.frame.layout.is_some());
                ForwardMap::with_shapes(&shared.nodes, f64::from(shrink) * 0.5 * scale)
            })
            .collect()
    }

    /// What a band of this drizzle's output grid needs of each frame.
    fn contexts<'a>(
        &self,
        frames: &'a [SharedFrame<'a>],
        maps: &'a [ForwardMap],
    ) -> Vec<BandContext<'a>> {
        frames
            .iter()
            .zip(maps)
            .map(|(shared, map)| BandContext {
                frame: shared.frame,
                cfa: shared.frame.layout.map(|layout| {
                    [0, 1].map(|row| [0, 1].map(|column| layout.channel_at(column, row)))
                }),
                map,
                inverse: &shared.inverse,
                normalization: shared.frame.normalization.sampler(),
                scale: f64::from(self.options.scale),
                width: self.width,
                height: self.height,
                channels: self.channels,
                reference_width: self.reference_width,
                reference_height: self.reference_height,
            })
            .collect()
    }

    /// Whether one set of frame maps serves this drizzle and `other`: the
    /// same reference grid, scale and drop size.
    fn shares_maps_with(&self, other: &Self) -> bool {
        self.options.scale == other.options.scale
            && self.options.drop_shrink.map(f32::to_bits)
                == other.options.drop_shrink.map(f32::to_bits)
            && self.reference_width == other.reference_width
            && self.reference_height == other.reference_height
            && self.channels == other.channels
    }

    /// The sums cut into bands along the rows of the output grid's tiles,
    /// so that each band can be drizzled on its own: a window's first and
    /// last bands are short where it starts or ends inside a row of tiles.
    fn band_tasks(&mut self) -> Vec<BandTask<'_>> {
        if self.sum.is_empty() {
            return Vec::new();
        }
        let (window, height) = (self.window, self.height);
        let band_samples = window.width() * self.channels * TILE;
        if !self.windowed {
            return self
                .sum
                .chunks_mut(band_samples)
                .zip(self.weight.chunks_mut(band_samples))
                .enumerate()
                .map(|(band, (sum, weight))| BandTask {
                    window: None,
                    top: band * TILE,
                    bottom: ((band + 1) * TILE).min(height),
                    sum,
                    weight,
                })
                .collect();
        }
        let first_bottom = ((window.top / TILE + 1) * TILE).min(window.bottom);
        let first_samples = (first_bottom - window.top) * window.width() * self.channels;
        let (first_sum, sum) = self.sum.split_at_mut(first_samples);
        let (first_weight, weight) = self.weight.split_at_mut(first_samples);
        let mut tasks = vec![BandTask {
            window: Some(window),
            top: window.top,
            bottom: first_bottom,
            sum: first_sum,
            weight: first_weight,
        }];
        tasks.extend(
            sum.chunks_mut(band_samples)
                .zip(weight.chunks_mut(band_samples))
                .enumerate()
                .map(|(band, (sum, weight))| {
                    let top = first_bottom + band * TILE;
                    BandTask {
                        window: Some(window),
                        top,
                        bottom: (top + TILE).min(window.bottom),
                        sum,
                        weight,
                    }
                }),
        );
        tasks
    }

    /// The weighted mean of every drop over each output pixel the sums
    /// hold, and the weights: an image of the window's size, the whole
    /// grid's unless the sums were made for a region or a window.
    pub(crate) fn finish(mut self) -> Result<DrizzleResult> {
        self.sum
            .par_iter_mut()
            .zip(self.weight.par_iter())
            .for_each(|(sum, &weight)| {
                *sum = if weight > 0.0 {
                    *sum / weight
                } else {
                    f32::NAN
                }
            });
        let (width, height) = (self.window.width(), self.window.height());
        Ok(DrizzleResult {
            image: LinearImage::new(width, height, self.channels, self.sum)?,
            weight: LinearImage::new(width, height, self.channels, self.weight)?,
            scale: self.options.scale,
            acquisition: Default::default(),
        })
    }
}

/// One resident frame with what every drizzle of it shares, whatever the
/// scale, drop size or part of the output grid.
struct SharedFrame<'a> {
    frame: &'a DrizzleFrame<'a>,
    nodes: ForwardNodes,
    inverse: InverseMap<'a>,
}

/// Check that `frame` fits an integration on a reference grid of
/// `reference.0` by `reference.1` pixels and `reference.2` channels.
fn check_frame(frame: &DrizzleFrame<'_>, reference: (usize, usize, usize)) -> Result<()> {
    let (reference_width, reference_height, channels) = reference;
    let expected_channels = if frame.layout.is_some() { 1 } else { channels };
    if frame.image.channels != expected_channels
        || (frame.layout.is_some() && channels != 3)
        || frame.weight.len() != channels
        || frame.normalization.channels() != channels
        || frame.normalization.width() != reference_width
        || frame.normalization.height() != reference_height
        || frame.fates.len() != reference_width * reference_height * channels
    {
        return Err(Error::Stack(
            "drizzle frame does not match the integration's shape".into(),
        ));
    }
    Ok(())
}

/// Check each frame against the integration's shape, `reference` as width,
/// height and channels, solve its forward map's nodes and build its inverse
/// map: the work no scale, drop size or region changes, done once.
fn share_frames<'a>(
    frames: &'a [DrizzleFrame<'a>],
    reference: (usize, usize, usize),
) -> Result<Vec<SharedFrame<'a>>> {
    frames
        .iter()
        .map(|frame| {
            check_frame(frame, reference)?;
            Ok(SharedFrame {
                frame,
                nodes: ForwardNodes::solve(frame.mapping, frame.image.width, frame.image.height)?,
                inverse: InverseMap::new(frame.mapping),
            })
        })
        .collect()
}

/// One band of an accumulator's sums: rows `top..bottom` of the output
/// grid, inside one row of its tiles.
struct BandTask<'a> {
    /// The window whose columns the slices hold, or `None` for a band of
    /// the whole grid.
    window: Option<OutputWindow>,
    top: usize,
    bottom: usize,
    sum: &'a mut [f32],
    weight: &'a mut [f32],
}

/// Drop every unrejected pixel of each frame in turn onto every
/// accumulator, as [`DrizzleAccumulator::add_frames`] would onto each, to
/// the bit. The accumulators must share a reference grid, a scale and a
/// drop size, so that each frame's map is built once for all of them; they
/// may hold different parts of the output grid, or the same part.
///
/// Every band of every accumulator is one task of a single parallel pass,
/// so that small windows do not leave the pool idle.
fn accumulate(
    accumulators: &mut [&mut DrizzleAccumulator],
    frames: &[SharedFrame<'_>],
) -> Result<()> {
    let Some(first) = accumulators.first() else {
        return Ok(());
    };
    if accumulators
        .iter()
        .any(|accumulator| !accumulator.shares_maps_with(first))
    {
        return Err(Error::Stack(
            "drizzles fed together must share a reference grid, a scale and a drop size".into(),
        ));
    }
    let reference = (
        first.reference_width,
        first.reference_height,
        first.channels,
    );
    for shared in frames {
        check_frame(shared.frame, reference)?;
    }
    let maps = first.maps(frames);
    let contexts = first.contexts(frames, &maps);
    if contexts.is_empty() {
        return Ok(());
    }
    let tasks = accumulators
        .iter_mut()
        .flat_map(|accumulator| accumulator.band_tasks())
        .collect::<Vec<_>>();
    tasks.into_par_iter().for_each(|task| match task.window {
        None => drizzle_band(&contexts, task.top, task.sum, task.weight),
        Some(window) => drizzle_window_band(
            &contexts,
            window,
            task.top,
            task.bottom,
            task.sum,
            task.weight,
        ),
    });
    Ok(())
}

struct BandContext<'a> {
    frame: &'a DrizzleFrame<'a>,
    /// A Bayer frame's channel at each photosite of its repeating 2x2
    /// cell, by row and column.
    cfa: Option<[[usize; 2]; 2]>,
    map: &'a ForwardMap,
    inverse: &'a InverseMap<'a>,
    normalization: CoefficientSampler<'a>,
    scale: f64,
    width: usize,
    height: usize,
    channels: usize,
    reference_width: usize,
    reference_height: usize,
}

/// The most output pixels a drop can touch along one axis. At four times
/// the scale a full drop turned 45 degrees spans about 5.7 output pixels,
/// so this leaves room for frames at a different image scale and for warps.
const SPAN: usize = 16;

/// Drizzle every frame into output rows `top..top + TILE`, held in `sum`
/// and `weight`, one tile of columns at a time, each tile taking the frames
/// in order.
///
/// Built for processors with SSE4.1, and with AVX2 and FMA, too, where the
/// rounding and fused multiply-add the drops need are single instructions
/// rather than calls into the maths library; each gives the same result to
/// the bit.
#[multiversion::multiversion(targets("x86_64+avx2+fma", "x86_64+sse4.1"))]
fn drizzle_band(frames: &[BandContext<'_>], top: usize, sum: &mut [f32], weight: &mut [f32]) {
    let (width, height) = (frames[0].width, frames[0].height);
    let bottom = (top + TILE).min(height);
    let mut left = 0;
    while left < width {
        let right = (left + TILE).min(width);
        for frame in frames {
            frame.tile(top, bottom, left, right, sum, weight);
        }
        left = right;
    }
}

/// Drizzle every frame into rows `band_top..band_bottom` of `window`, which
/// lie inside one row of the output grid's tiles and are held in `sum` and
/// `weight`, one tile of the grid at a time, each tile taking the frames in
/// order.
///
/// The tiles are the whole grid's, found and walked as [`drizzle_band`]
/// finds and walks them, and only what a tile adds outside the window is
/// left out: each sample takes the additions it takes in a drizzle of the
/// whole grid, in the same order. Built as [`drizzle_band`] is.
///
/// The walk starts at the grid's tile, not at the window's left edge, for
/// the drops that reach more than [`SPAN`] output pixels along an axis: a
/// tile takes such a drop's first [`SPAN`] columns and rows inside it, so
/// where the drop is cut short depends on where the tiles lie. Smaller
/// drops land the same whatever the tiles, and only a build without debug
/// assertions drizzles the larger ones: no sum shows a build with them
/// where the tiles lie, so there [`BandContext::tile_within`] stops at a
/// tile that is not one of the grid's.
#[multiversion::multiversion(targets("x86_64+avx2+fma", "x86_64+sse4.1"))]
fn drizzle_window_band(
    frames: &[BandContext<'_>],
    window: OutputWindow,
    band_top: usize,
    band_bottom: usize,
    sum: &mut [f32],
    weight: &mut [f32],
) {
    let (grid_width, grid_height) = (frames[0].width, frames[0].height);
    debug_assert!(
        window.left < window.right && window.right <= grid_width && band_bottom <= grid_height,
        "a drizzle window lies inside the output grid"
    );
    let tile_top = band_top / TILE * TILE;
    let tile_bottom = (tile_top + TILE).min(grid_height);
    let slab = Slab {
        top: band_top,
        bottom: band_bottom,
        left: window.left,
        right: window.right,
        row_samples: window.width() * frames[0].channels,
    };
    // The grid has no tile past its right edge, so the walk ends there
    // whatever the window says.
    let end = window.right.min(grid_width);
    let mut left = window.left / TILE * TILE;
    while left < end {
        let right = (left + TILE).min(grid_width);
        for frame in frames {
            if let Some(bounds) = frame.source_bounds(tile_top, tile_bottom, left, right) {
                frame.tile_within::<true>(
                    bounds,
                    tile_top,
                    tile_bottom,
                    left,
                    right,
                    &slab,
                    sum,
                    weight,
                );
            }
        }
        left = right;
    }
}

/// One channel a source pixel drops into: its normalized value, and the
/// frame's weight in that channel.
#[derive(Clone, Copy, Default)]
struct ChannelDrop {
    channel: usize,
    value: f32,
    frame_weight: f32,
}

impl BandContext<'_> {
    /// Drop this frame onto the output tile of rows `top..bottom` and
    /// columns `left..right`, in the band of the whole grid `sum` and
    /// `weight` hold.
    #[inline(always)]
    fn tile(
        &self,
        top: usize,
        bottom: usize,
        left: usize,
        right: usize,
        sum: &mut [f32],
        weight: &mut [f32],
    ) {
        let Some(bounds) = self.source_bounds(top, bottom, left, right) else {
            return;
        };
        self.tile_within::<false>(bounds, top, bottom, left, right, &Slab::UNUSED, sum, weight)
    }

    /// Drop this frame's source pixels of columns `x0..x1` and rows
    /// `y0..y1` onto the output tile of rows `top..bottom` and columns
    /// `left..right`, a tile of the whole grid's lattice.
    ///
    /// Without `WINDOWED`, `sum` and `weight` hold the tile's band of the
    /// whole grid and `slab` is not read. With it they hold `slab`, and
    /// what the tile adds outside the slab is left out: the tile's source
    /// pixels, each drop's reach and its overlaps are worked out for the
    /// whole tile either way, so a sample takes the same additions in the
    /// same order.
    ///
    /// A build with debug assertions stops at a tile off the lattice. Its
    /// sums would not show one: only a drop wider than the overlap buffers
    /// lands differently there, and such a build stops at that drop too.
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn tile_within<const WINDOWED: bool>(
        &self,
        (x0, y0, x1, y1): (usize, usize, usize, usize),
        top: usize,
        bottom: usize,
        left: usize,
        right: usize,
        slab: &Slab,
        sum: &mut [f32],
        weight: &mut [f32],
    ) {
        debug_assert!(
            top.is_multiple_of(TILE)
                && left.is_multiple_of(TILE)
                && bottom == (top + TILE).min(self.height)
                && right == (left + TILE).min(self.width),
            "a drizzle tile is one of the output grid's"
        );
        let source = self.frame.image;
        let channels = self.channels;
        let row_samples = if WINDOWED {
            slab.row_samples
        } else {
            self.width * channels
        };
        let (origin_y, origin_x) = if WINDOWED {
            (slab.top, slab.left)
        } else {
            (top, 0)
        };
        let (tile_left, tile_right) = (left as f64, right as f64);
        let (tile_top, tile_bottom) = (top as f64, bottom as f64);
        let mut x_overlaps = [0.0_f64; SPAN];
        let mut y_overlaps = [0.0_f64; SPAN];
        // A parallelogram's overlap with each output pixel it can reach, by
        // row and then column.
        let mut areas = [[0.0_f64; SPAN]; SPAN];
        // The channels a source pixel drops into, at most three.
        let mut drops = [ChannelDrop::default(); 3];
        for y in y0..y1 {
            for x in x0..x1 {
                let (center, shape) = self.map.at(x, y);
                // Output coordinates put pixel k's edges at k and k + 1.
                let output_x = (center.0 + 0.5) * self.scale;
                let output_y = (center.1 + 0.5) * self.scale;
                let (min_x, min_y, max_x, max_y) = shape.bounds(output_x, output_y);
                if max_x <= tile_left
                    || min_x >= tile_right
                    || max_y <= tile_top
                    || min_y >= tile_bottom
                {
                    continue;
                }
                // A drop that misses the slab writes nothing to it.
                if WINDOWED
                    && (max_x <= slab.left as f64
                        || min_x >= slab.right as f64
                        || max_y <= slab.top as f64
                        || min_y >= slab.bottom as f64)
                {
                    continue;
                }
                // The registered sample this pixel's centre falls on decides
                // its rejection and normalization.
                let reference_x = center.0.round();
                let reference_y = center.1.round();
                if reference_x < 0.0
                    || reference_y < 0.0
                    || reference_x >= self.reference_width as f64
                    || reference_y >= self.reference_height as f64
                {
                    continue;
                }
                let (reference_x, reference_y) = (reference_x as usize, reference_y as usize);
                let mut count = 0;
                match self.cfa {
                    // A Bayer photosite drops into its own colour only.
                    Some(cfa) => {
                        let channel = cfa[y & 1][x & 1];
                        let value = source.data[y * source.width + x];
                        if let Some(drop) =
                            self.channel_drop(reference_x, reference_y, channel, value)
                        {
                            drops[0] = drop;
                            count = 1;
                        }
                    }
                    None => {
                        let pixel = (y * source.width + x) * channels;
                        for channel in 0..channels {
                            let value = source.data[pixel + channel];
                            if let Some(drop) =
                                self.channel_drop(reference_x, reference_y, channel, value)
                            {
                                drops[count] = drop;
                                count += 1;
                            }
                        }
                    }
                }
                if count == 0 {
                    continue;
                }
                debug_assert!(
                    max_x - min_x < (SPAN - 1) as f64 && max_y - min_y < (SPAN - 1) as f64,
                    "a drop spans more output pixels than the overlap buffers hold"
                );
                let first_x = (min_x.max(tile_left).floor() as usize).max(left);
                let last_x = (max_x.min(tile_right).ceil() as usize)
                    .min(right)
                    .min(first_x + SPAN);
                let first_y = (min_y.max(tile_top).floor() as usize).max(top);
                let last_y = (max_y.min(tile_bottom).ceil() as usize)
                    .min(bottom)
                    .min(first_y + SPAN);
                match shape.rectangle {
                    // A rectangle's overlap with a pixel is the product of
                    // its overlaps along each axis.
                    Some((half_width, half_height)) => {
                        for (overlap, pixel) in x_overlaps.iter_mut().zip(first_x..last_x) {
                            *overlap = interval_overlap(output_x, half_width, pixel as f64);
                        }
                        for (overlap, pixel) in y_overlaps.iter_mut().zip(first_y..last_y) {
                            *overlap = interval_overlap(output_y, half_height, pixel as f64);
                        }
                    }
                    None => parallelogram_overlaps(
                        &shape.corners(output_x, output_y),
                        first_x..last_x,
                        first_y..last_y,
                        &mut areas,
                    ),
                }
                // The overlaps above are the tile's; a slab takes those of
                // its own rows and columns.
                let columns = if WINDOWED {
                    first_x.max(slab.left)..last_x.min(slab.right)
                } else {
                    first_x..last_x
                };
                for drop in &drops[..count] {
                    let rows = if WINDOWED {
                        first_y.max(slab.top)..last_y.min(slab.bottom)
                    } else {
                        first_y..last_y
                    };
                    for output_y_index in rows {
                        let row_offset = output_y_index - first_y;
                        let row = (output_y_index - origin_y) * row_samples;
                        for output_x_index in columns.clone() {
                            let column_offset = output_x_index - first_x;
                            let area = match shape.rectangle {
                                Some(_) => x_overlaps[column_offset] * y_overlaps[row_offset],
                                None => areas[row_offset][column_offset],
                            };
                            if area <= 0.0 {
                                continue;
                            }
                            let drop_weight = area as f32 * drop.frame_weight;
                            let index = row + (output_x_index - origin_x) * channels + drop.channel;
                            sum[index] += drop_weight * drop.value;
                            weight[index] += drop_weight;
                        }
                    }
                }
            }
        }
    }

    /// A source pixel's `value` in `channel`, normalized, background-matched
    /// and weighted as the integration treated the registered sample at
    /// `(x, y)` it falls on, unless it is not finite or the integration
    /// rejected that sample.
    #[inline(always)]
    fn channel_drop(&self, x: usize, y: usize, channel: usize, value: f32) -> Option<ChannelDrop> {
        if !value.is_finite() || self.fate(x, y, channel) == SampleFate::Rejected {
            return None;
        }
        let (gain, offset) = self.normalization.at(x, y, channel);
        let value = value.mul_add(gain, offset);
        let frame_weight = self.frame.weight[channel];
        Some(match &self.frame.panel {
            Some(panel) => ChannelDrop {
                channel,
                value: panel.background(x, y, channel, value),
                frame_weight: frame_weight * panel.blend(x, y, channel),
            },
            None => ChannelDrop {
                channel,
                value,
                frame_weight,
            },
        })
    }

    /// What the integration did with the registered sample under a source
    /// pixel's centre. Under Bayer drizzle a registered pixel holds only the
    /// colour of its nearest photosite, so where the centre's pixel has no
    /// sample in this colour, the nearest neighbour that has one carries this
    /// photosite's sample.
    #[inline(always)]
    fn fate(&self, x: usize, y: usize, channel: usize) -> SampleFate {
        let at = |x: usize, y: usize| {
            self.frame
                .fates
                .get((y * self.reference_width + x) * self.channels + channel)
        };
        let fate = at(x, y);
        if fate != SampleFate::Missing || self.frame.layout.is_none() {
            return fate;
        }
        let neighbours = [
            (1, 0),
            (-1, 0),
            (0, 1),
            (0, -1),
            (1, 1),
            (-1, -1),
            (1, -1),
            (-1, 1),
        ];
        neighbours
            .into_iter()
            .filter_map(|(dx, dy)| {
                let x = x
                    .checked_add_signed(dx)
                    .filter(|&x| x < self.reference_width)?;
                let y = y
                    .checked_add_signed(dy)
                    .filter(|&y| y < self.reference_height)?;
                Some(at(x, y))
            })
            .find(|&fate| fate != SampleFate::Missing)
            .unwrap_or(SampleFate::Missing)
    }

    /// The source pixels whose drops can reach an output tile: the bounding
    /// box of the tile's outline mapped back to the source, with a margin
    /// for the drop size and the warp's curvature between the sampled
    /// points.
    #[inline(always)]
    fn source_bounds(
        &self,
        top: usize,
        bottom: usize,
        left: usize,
        right: usize,
    ) -> Option<(usize, usize, usize, usize)> {
        let to_reference = |output: usize| output as f64 / self.scale - 0.5;
        let (reference_left, reference_right) = (to_reference(left), to_reference(right));
        let (reference_top, reference_bottom) = (to_reference(top), to_reference(bottom));
        let mut min_x = f64::INFINITY;
        let mut min_y = f64::INFINITY;
        let mut max_x = f64::NEG_INFINITY;
        let mut max_y = f64::NEG_INFINITY;
        for step_y in 0..=2 {
            for step_x in 0..=2 {
                let x =
                    reference_left + (reference_right - reference_left) * f64::from(step_x) / 2.0;
                let y =
                    reference_top + (reference_bottom - reference_top) * f64::from(step_y) / 2.0;
                let (source_x, source_y) = self.inverse.apply(x, y);
                min_x = min_x.min(source_x);
                min_y = min_y.min(source_y);
                max_x = max_x.max(source_x);
                max_y = max_y.max(source_y);
            }
        }
        const MARGIN: f64 = 2.0;
        let source = self.frame.image;
        let x0 = (min_x - MARGIN).floor().max(0.0);
        let y0 = (min_y - MARGIN).floor().max(0.0);
        let x1 = (max_x + MARGIN).ceil().min(source.width as f64);
        let y1 = (max_y + MARGIN).ceil().min(source.height as f64);
        (x0 < x1 && y0 < y1).then_some((x0 as usize, y0 as usize, x1 as usize, y1 as usize))
    }
}

/// The length of `[center - half, center + half]` inside `[pixel, pixel + 1]`.
#[inline(always)]
fn interval_overlap(center: f64, half: f64, pixel: f64) -> f64 {
    ((center + half).min(pixel + 1.0) - (center - half).max(pixel)).max(0.0)
}

/// A drop's shape on the output grid, about its centre: a parallelogram
/// given by its half-diagonals, or an axis-aligned rectangle when the frame
/// is (nearly) square to the reference.
#[derive(Clone, Copy, Debug)]
struct DropShape {
    /// Half the drop's edge vectors: the Jacobian's columns times half the
    /// drop side.
    u: (f64, f64),
    v: (f64, f64),
    /// Half width and half height, when the drop is treated as a rectangle.
    rectangle: Option<(f64, f64)>,
    /// Half the bounding box's width and height.
    extent: (f64, f64),
}

impl DropShape {
    /// The drop of a source pixel whose reference Jacobian is
    /// `[dx/dsx, dx/dsy, dy/dsx, dy/dsy]`, `half` output pixels from centre
    /// to edge along each source axis.
    fn new(jacobian: [f64; 4], half: f64) -> Self {
        let [a, b, c, d] = jacobian;
        let u = (a * half, c * half);
        let v = (b * half, d * half);
        // A rotation under about half a degree, or that much off a quarter
        // turn, moves a drop's corners by under 1% of its side: treat it as
        // the rectangle of the same centre and area.
        let straight = b.abs().max(c.abs()) <= 0.01 * a.abs().min(d.abs());
        let quarter = a.abs().max(d.abs()) <= 0.01 * b.abs().min(c.abs());
        let rectangle = (straight || quarter).then(|| {
            let area = (a * d - b * c).abs() * 4.0 * half * half;
            let (half_width, half_height) = if straight {
                (a.abs() * half, d.abs() * half)
            } else {
                (b.abs() * half, c.abs() * half)
            };
            // Keep the parallelogram's area exactly.
            let correction = (area / (4.0 * half_width * half_height)).sqrt();
            (half_width * correction, half_height * correction)
        });
        let extent = rectangle.unwrap_or((u.0.abs() + v.0.abs(), u.1.abs() + v.1.abs()));
        Self {
            u,
            v,
            rectangle,
            extent,
        }
    }

    #[inline(always)]
    fn bounds(&self, x: f64, y: f64) -> (f64, f64, f64, f64) {
        let (half_width, half_height) = self.extent;
        (
            x - half_width,
            y - half_height,
            x + half_width,
            y + half_height,
        )
    }

    #[inline(always)]
    fn corners(&self, x: f64, y: f64) -> [(f64, f64); 4] {
        let (u, v) = (self.u, self.v);
        [
            (x - u.0 - v.0, y - u.1 - v.1),
            (x + u.0 - v.0, y + u.1 - v.1),
            (x + u.0 + v.0, y + u.1 + v.1),
            (x - u.0 + v.0, y - u.1 + v.1),
        ]
    }

    /// The drop's area inside output pixel `[x, x + 1) × [y, y + 1)` when
    /// centred at `center`.
    #[cfg(test)]
    fn overlap(&self, center: (f64, f64), x: f64, y: f64) -> f64 {
        match self.rectangle {
            Some((half_width, half_height)) => {
                interval_overlap(center.0, half_width, x)
                    * interval_overlap(center.1, half_height, y)
            }
            None => clipped_area(&self.corners(center.0, center.1), x, y),
        }
    }
}

/// The area of a convex quadrilateral inside each unit square at
/// `(x, y)` for `x` in `columns` and `y` in `rows`, into
/// `areas[y - rows.start][x - columns.start]`, by clipping it against each
/// square's four edges: left, right, top and bottom, in that order.
///
/// The left and right edges are shared by a column of squares, so the
/// quadrilateral is clipped to each column once, then to each square of it.
/// Every square sees the same arithmetic as a clip against its own four
/// edges in turn.
#[inline(always)]
fn parallelogram_overlaps(
    corners: &[(f64, f64); 4],
    columns: std::ops::Range<usize>,
    rows: std::ops::Range<usize>,
    areas: &mut [[f64; SPAN]; SPAN],
) {
    let corners = Polygon::of(corners);
    let mut left = Polygon::default();
    let mut column = Polygon::default();
    let mut top = Polygon::default();
    let mut square = Polygon::default();
    for (column_offset, x) in columns.enumerate() {
        let x = x as f64;
        let kept = corners.clip::<false, false>(x, &mut left)
            && left.clip::<false, true>(x + 1.0, &mut column);
        for (row_offset, y) in rows.clone().enumerate() {
            areas[row_offset][column_offset] = if kept {
                column.square_area(y as f64, &mut top, &mut square)
            } else {
                0.0
            };
        }
    }
}

/// Room for a clipped polygon: a quadrilateral clipped to a square has at
/// most eight vertices. A power of two, so that masking an index keeps it
/// in bounds.
const CLIPPED: usize = 16;

/// The vertices of a convex polygon, coordinates apart.
#[derive(Clone, Copy)]
struct Polygon {
    x: [f64; CLIPPED],
    y: [f64; CLIPPED],
    count: usize,
}

impl Default for Polygon {
    fn default() -> Self {
        Self {
            x: [0.0; CLIPPED],
            y: [0.0; CLIPPED],
            count: 0,
        }
    }
}

impl Polygon {
    fn of(corners: &[(f64, f64); 4]) -> Self {
        let mut polygon = Self::default();
        for (index, &(x, y)) in corners.iter().enumerate() {
            polygon.x[index] = x;
            polygon.y[index] = y;
        }
        polygon.count = 4;
        polygon
    }

    /// This polygon, already clipped to a column of unit squares, clipped
    /// to the square at row `y`, top edge first, and its area there.
    #[inline(always)]
    fn square_area(&self, y: f64, top: &mut Polygon, square: &mut Polygon) -> f64 {
        if self.clip::<true, false>(y, top) && top.clip::<true, true>(y + 1.0, square) {
            square.area()
        } else {
            0.0
        }
    }

    /// Keep the part of this convex polygon on one side of an axis-aligned
    /// line in `clipped`, reporting whether three vertices or more are left:
    /// the side of `x = at`, or of `y = at` when `ROWS`, below `at` when
    /// `UPPER` and above it otherwise.
    ///
    /// Sutherland and Hodgman's way, one vertex after another: each adds
    /// the cut on its way in from the one before, if it crossed the line,
    /// and then itself, if it is inside.
    #[inline(always)]
    fn clip<const ROWS: bool, const UPPER: bool>(&self, at: f64, clipped: &mut Polygon) -> bool {
        let count = self.count;
        debug_assert!((3..=8).contains(&count));
        let inside = |x: f64, y: f64| {
            let coordinate = if ROWS { y } else { x };
            if UPPER {
                coordinate <= at
            } else {
                coordinate >= at
            }
        };
        let mut next = 0;
        let last = (count - 1) % CLIPPED;
        let (mut previous_x, mut previous_y) = (self.x[last], self.y[last]);
        let mut previous_inside = inside(previous_x, previous_y);
        for index in 0..count {
            let (x, y) = (self.x[index % CLIPPED], self.y[index % CLIPPED]);
            let current_inside = inside(x, y);
            if previous_inside != current_inside {
                let fraction = if ROWS {
                    (at - previous_y) / (y - previous_y)
                } else {
                    (at - previous_x) / (x - previous_x)
                };
                clipped.x[next % CLIPPED] = previous_x + (x - previous_x) * fraction;
                clipped.y[next % CLIPPED] = previous_y + (y - previous_y) * fraction;
                next += 1;
            }
            if current_inside {
                clipped.x[next % CLIPPED] = x;
                clipped.y[next % CLIPPED] = y;
                next += 1;
            }
            (previous_x, previous_y, previous_inside) = (x, y, current_inside);
        }
        // A convex polygon gains at most a vertex a clip, so a clipped
        // quadrilateral keeps at most eight.
        assert!(
            next <= 8,
            "a clipped quadrilateral has at most eight vertices"
        );
        clipped.count = next;
        next >= 3
    }

    /// The area, by the shoelace formula.
    #[inline(always)]
    fn area(&self) -> f64 {
        let (x, y) = (&self.x, &self.y);
        let last = (self.count - 1) % CLIPPED;
        let mut twice_area = 0.0;
        for index in 0..last {
            twice_area += x[index] * y[index + 1] - x[index + 1] * y[index];
        }
        twice_area += x[last] * y[0] - x[0] * y[last];
        twice_area.abs() * 0.5
    }
}

/// The area of a convex quadrilateral inside the unit square at `(x, y)`,
/// clipped as [`parallelogram_overlaps`] clips it.
#[cfg(test)]
fn clipped_area(corners: &[(f64, f64); 4], x: f64, y: f64) -> f64 {
    let corners = Polygon::of(corners);
    let (mut left, mut column) = (Polygon::default(), Polygon::default());
    if corners.clip::<false, false>(x, &mut left) && left.clip::<false, true>(x + 1.0, &mut column)
    {
        column.square_area(y, &mut Polygon::default(), &mut Polygon::default())
    } else {
        0.0
    }
}

/// A frame's forward map without its drop shapes: what no scale or drop
/// size changes, so that it is worked out once for every drizzle of the
/// frame.
enum ForwardNodes {
    /// A similarity's rotation and scale as the cosine and sine terms
    /// [`crate::SimilarityTransform::apply`] works out for every point.
    Similarity {
        cosine: f64,
        sine: f64,
        translation: (f64, f64),
    },
    /// A warped frame's map, solved at `rows` rows of `columns` grid nodes.
    Grid {
        columns: usize,
        rows: usize,
        nodes: Arc<[(f64, f64)]>,
    },
}

impl ForwardNodes {
    /// The map of a `width` by `height` source carried by `mapping`.
    fn solve(mapping: &RegisteredFrameMapping, width: usize, height: usize) -> Result<Self> {
        let transform = mapping.transform();
        transform.validate()?;
        let Some(warp) = mapping.warp() else {
            let cosine = transform.rotation_radians.cos() * transform.scale;
            let sine = transform.rotation_radians.sin() * transform.scale;
            return Ok(Self::Similarity {
                cosine,
                sine,
                translation: (transform.translation_x, transform.translation_y),
            });
        };
        let columns = width.div_ceil(GRID_STEP) + 1;
        let rows = height.div_ceil(GRID_STEP) + 1;
        let nodes = (0..rows * columns)
            .into_par_iter()
            .map(|node| {
                let source_x = ((node % columns) * GRID_STEP) as f64;
                let source_y = ((node / columns) * GRID_STEP) as f64;
                invert_warp(warp, transform, source_x, source_y)
            })
            .collect::<Vec<_>>();
        Ok(Self::Grid {
            columns,
            rows,
            nodes: nodes.into(),
        })
    }
}

/// Reference positions of source pixels, and the drop shape each takes.
enum ForwardMap {
    /// A similarity's rotation and scale as the cosine and sine terms
    /// [`crate::SimilarityTransform::apply`] works out for every point,
    /// worked out once.
    Similarity {
        cosine: f64,
        sine: f64,
        translation: (f64, f64),
        shape: DropShape,
    },
    /// A warped frame's map, solved at grid nodes and interpolated between,
    /// with one drop shape per grid cell from the cell's mean Jacobian.
    Grid {
        columns: usize,
        nodes: Arc<[(f64, f64)]>,
        shapes: Vec<DropShape>,
    },
}

impl ForwardMap {
    /// The map of a `width` by `height` source carried by `mapping`, with
    /// drops of `half` output pixels from centre to edge.
    #[cfg(test)]
    fn new(
        mapping: &RegisteredFrameMapping,
        width: usize,
        height: usize,
        half: f64,
    ) -> Result<Self> {
        Ok(Self::with_shapes(
            &ForwardNodes::solve(mapping, width, height)?,
            half,
        ))
    }

    /// `nodes` with the drop shapes of drops `half` output pixels from
    /// centre to edge: half the drop side in output pixels.
    fn with_shapes(nodes: &ForwardNodes, half: f64) -> Self {
        let (columns, rows, nodes) = match nodes {
            &ForwardNodes::Similarity {
                cosine,
                sine,
                translation,
            } => {
                return Self::Similarity {
                    cosine,
                    sine,
                    translation,
                    shape: DropShape::new([cosine, -sine, sine, cosine], half),
                };
            }
            ForwardNodes::Grid {
                columns,
                rows,
                nodes,
            } => (*columns, *rows, nodes),
        };
        let step = GRID_STEP as f64;
        let shapes = (0..rows * columns)
            .into_par_iter()
            .map(|cell| {
                let (column, row) = (cell % columns, cell / columns);
                if column + 1 >= columns || row + 1 >= rows {
                    return DropShape::new([1.0, 0.0, 0.0, 1.0], half);
                }
                let node = |c: usize, r: usize| nodes[r * columns + c];
                let (p00, p10) = (node(column, row), node(column + 1, row));
                let (p01, p11) = (node(column, row + 1), node(column + 1, row + 1));
                let along_x = (
                    (p10.0 - p00.0 + p11.0 - p01.0) / (2.0 * step),
                    (p10.1 - p00.1 + p11.1 - p01.1) / (2.0 * step),
                );
                let along_y = (
                    (p01.0 - p00.0 + p11.0 - p10.0) / (2.0 * step),
                    (p01.1 - p00.1 + p11.1 - p10.1) / (2.0 * step),
                );
                DropShape::new([along_x.0, along_y.0, along_x.1, along_y.1], half)
            })
            .collect();
        Self::Grid {
            columns,
            nodes: Arc::clone(nodes),
            shapes,
        }
    }

    #[inline(always)]
    fn at(&self, x: usize, y: usize) -> ((f64, f64), &DropShape) {
        match self {
            Self::Similarity {
                cosine,
                sine,
                translation,
                shape,
            } => {
                let (x, y) = (x as f64, y as f64);
                (
                    (
                        cosine * x - sine * y + translation.0,
                        sine * x + cosine * y + translation.1,
                    ),
                    shape,
                )
            }
            Self::Grid {
                columns,
                nodes,
                shapes,
            } => {
                let (column, row) = (x / GRID_STEP, y / GRID_STEP);
                let fx = (x % GRID_STEP) as f64 / GRID_STEP as f64;
                let fy = (y % GRID_STEP) as f64 / GRID_STEP as f64;
                let cell = row * columns + column;
                let (p00, p10) = (nodes[cell], nodes[cell + 1]);
                let (p01, p11) = (nodes[cell + columns], nodes[cell + columns + 1]);
                let lerp = |a: f64, b: f64, t: f64| a + (b - a) * t;
                let top = (lerp(p00.0, p10.0, fx), lerp(p00.1, p10.1, fx));
                let bottom = (lerp(p01.0, p11.0, fx), lerp(p01.1, p11.1, fx));
                (
                    (lerp(top.0, bottom.0, fy), lerp(top.1, bottom.1, fy)),
                    &shapes[cell],
                )
            }
        }
    }
}

/// The reference position a warp sends to `(x, y)` in the source, by
/// Newton's method from the frame's similarity estimate.
fn invert_warp(
    warp: &PolynomialWarp,
    transform: crate::SimilarityTransform,
    x: f64,
    y: f64,
) -> (f64, f64) {
    let mut point = transform.apply(x, y);
    for _ in 0..8 {
        let (source_x, source_y) = warp.apply(point.0, point.1);
        let (error_x, error_y) = (source_x - x, source_y - y);
        if error_x.abs() < 1.0e-6 && error_y.abs() < 1.0e-6 {
            break;
        }
        let (right_x, right_y) = warp.apply(point.0 + 1.0, point.1);
        let (down_x, down_y) = warp.apply(point.0, point.1 + 1.0);
        let (a, b) = (right_x - source_x, down_x - source_x);
        let (c, d) = (right_y - source_y, down_y - source_y);
        let determinant = a * d - b * c;
        if determinant.abs() < 1.0e-12 {
            break;
        }
        point.0 -= (d * error_x - b * error_y) / determinant;
        point.1 -= (a * error_y - c * error_x) / determinant;
    }
    point
}

/// Reference-to-source positions, the direction registration reads.
enum InverseMap<'a> {
    Similarity(crate::SimilarityTransform),
    Warp(&'a PolynomialWarp),
}

impl<'a> InverseMap<'a> {
    fn new(mapping: &'a RegisteredFrameMapping) -> Self {
        match mapping.warp() {
            Some(warp) => Self::Warp(warp),
            None => Self::Similarity(mapping.transform()),
        }
    }

    #[inline(always)]
    fn apply(&self, x: f64, y: f64) -> (f64, f64) {
        match self {
            Self::Similarity(transform) => transform.inverse_apply(x, y),
            Self::Warp(warp) => warp.apply(x, y),
        }
    }
}

mod evaluation;
mod geometry;
mod memory;
mod plan;
#[cfg(test)]
mod reference;

pub use evaluation::{
    DrizzleCandidateResult, DrizzleEvaluation, DrizzleEvaluationReport, evaluate_drizzle_candidates,
};
pub use geometry::{
    DRIZZLE_PHASE_BINS, DrizzleCandidateCoverage, DrizzleChannelCoverage, DrizzleChannelPhases,
    DrizzleFrameMeasure, DrizzleGeometry, DrizzleGeometryOptions, DrizzleRegionGeometry,
    analyze_drizzle_geometry,
};
pub use memory::{DrizzleEvaluationMemory, estimate_drizzle_evaluation_memory};
pub use plan::{DrizzleEvaluationPlan, DrizzleKernel, DrizzleSourceFrame, DrizzleUnsupported};

#[cfg(test)]
mod tests {
    use super::*;

    /// Eight 48 by 48 frames of one star field, each shifted by whole
    /// pixels, with a bright trail across row 20 of the fourth: their
    /// sources, registered images and mappings.
    fn shifted_frames() -> Vec<(LinearImage, LinearImage, RegisteredFrameMapping)> {
        let size = 48;
        let shifts = [
            (0, 0),
            (2, 1),
            (-1, 3),
            (3, -2),
            (-2, -1),
            (1, 2),
            (-3, 0),
            (0, -3),
        ];
        let sky = |x: f64, y: f64| {
            let star = |cx: f64, cy: f64, peak: f64| {
                peak * (-((x - cx).powi(2) + (y - cy).powi(2)) / 4.0).exp()
            };
            1000.0
                + 5.0 * ((x * 0.7).sin() + (y * 0.4).cos())
                + star(20.0, 24.0, 800.0)
                + star(31.0, 14.0, 400.0)
        };
        shifts
            .iter()
            .enumerate()
            .map(|(frame, &(dx, dy))| {
                let mut data = Vec::with_capacity(size * size);
                for y in 0..size {
                    for x in 0..size {
                        // The frame sees the sky moved by (-dx, -dy), so its
                        // pixel (x, y) is the reference's (x + dx, y + dy).
                        let mut value = sky((x as i32 + dx) as f64, (y as i32 + dy) as f64);
                        if frame == 3 && y == 20 {
                            value += 5000.0;
                        }
                        data.push(value as f32);
                    }
                }
                let source = LinearImage::new(size, size, 1, data).unwrap();
                let mapping = RegisteredFrameMapping::new(
                    size,
                    size,
                    crate::SimilarityTransform {
                        scale: 1.0,
                        rotation_radians: 0.0,
                        translation_x: dx as f64,
                        translation_y: dy as f64,
                    },
                    crate::NormalizationMap::identity(&source),
                )
                .unwrap();
                let registered = mapping
                    .extract_region(
                        &source,
                        crate::ReferenceRegion {
                            x: 0,
                            y: 0,
                            width: size,
                            height: size,
                        },
                    )
                    .unwrap();
                (source, registered, mapping)
            })
            .collect()
    }

    fn integrate_and_drizzle(
        frames: &[(LinearImage, LinearImage, RegisteredFrameMapping)],
        options: &BatchStackOptions,
        drizzle: DrizzleOptions,
    ) -> Result<(BatchStackResult, DrizzleResult)> {
        integrate_and_drizzle_registered_frames_banded(
            frames.len(),
            options,
            &drizzle,
            |index| Ok(frames[index].1.clone()),
            |index| {
                Ok(DrizzleSource {
                    image: frames[index].0.clone(),
                    layout: None,
                    mapping: frames[index].2.clone(),
                })
            },
            |_, _, _| {},
        )
    }

    #[test]
    fn a_drizzle_of_registered_frames_integrates_them_as_the_batch_does() {
        let frames = shifted_frames();
        let options = BatchStackOptions::default();
        let (integrated, _) =
            integrate_and_drizzle(&frames, &options, DrizzleOptions::default()).unwrap();
        let expected = crate::integrate_registered_frames_banded(
            frames.len(),
            &options,
            |index| Ok(frames[index].1.clone()),
            |_, _, _| {},
        )
        .unwrap();
        let bits = |image: &LinearImage| image.data.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        assert_eq!(
            bits(&integrated.snapshot.image),
            bits(&expected.snapshot.image)
        );
    }

    #[test]
    fn a_unit_scale_drizzle_of_registered_frames_matches_their_integration_without_the_trail() {
        let frames = shifted_frames();
        let (integrated, drizzled) = integrate_and_drizzle(
            &frames,
            &BatchStackOptions::default(),
            DrizzleOptions {
                scale: 1,
                drop_shrink: Some(1.0),
            },
        )
        .unwrap();
        let reference = &integrated.snapshot.image;
        let image = &drizzled.image;
        assert_eq!(
            (image.width, image.height),
            (reference.width, reference.height)
        );
        // Whole-pixel shifts put each full drop on one output pixel, where
        // its registered sample was integrated.
        for y in 4..44 {
            for x in 4..44 {
                let at = y * 48 + x;
                assert!(
                    (image.data[at] - reference.data[at]).abs() < 0.05,
                    "({x}, {y}): {} vs {}",
                    image.data[at],
                    reference.data[at]
                );
            }
        }
        // The fourth frame, shifted by (3, -2), laid its trail on reference
        // row 18. Averaged in, it would raise the row by 625.
        for x in 4..44 {
            let truth = 1000.0
                + 5.0 * ((x as f64 * 0.7).sin() + (18.0_f64 * 0.4).cos())
                + 800.0 * (-((x as f64 - 20.0).powi(2) + 36.0) / 4.0).exp()
                + 400.0 * (-((x as f64 - 31.0).powi(2) + 16.0) / 4.0).exp();
            let value = f64::from(image.data[18 * 48 + x]);
            assert!((value - truth).abs() < 2.0, "({x}, 18): {value} vs {truth}");
        }
    }

    #[test]
    fn a_double_scale_drizzle_of_registered_frames_keeps_surface_brightness() {
        let frames = shifted_frames();
        let (integrated, drizzled) = integrate_and_drizzle(
            &frames,
            &BatchStackOptions::default(),
            DrizzleOptions {
                scale: 2,
                drop_shrink: None,
            },
        )
        .unwrap();
        assert_eq!(drizzled.scale, 2);
        assert_eq!((drizzled.image.width, drizzled.image.height), (96, 96));
        let mean = |image: &LinearImage, from: usize, to: usize| {
            let values = (from..to)
                .flat_map(|y| (from..to).map(move |x| (x, y)))
                .map(|(x, y)| f64::from(image.data[y * image.width + x]))
                .collect::<Vec<_>>();
            values.iter().sum::<f64>() / values.len() as f64
        };
        let integrated = mean(&integrated.snapshot.image, 6, 42);
        let drizzled = mean(&drizzled.image, 12, 84);
        assert!(
            (drizzled / integrated - 1.0).abs() < 0.002,
            "{drizzled} vs {integrated}"
        );
    }

    /// Two panels of four 80 by 64 frames each on a 128 by 64 canvas,
    /// overlapping in columns 48 to 79, with their panel IDs. Panel 1's
    /// night was brighter, by 40 ADU plus 0.3 a row. Two of panel 0's
    /// frames lie 8 pixels further left, so panel 0 has half its depth in
    /// columns 72 to 79, where panel 1 has all of its own.
    fn mosaic_frames() -> (
        Vec<(LinearImage, LinearImage, RegisteredFrameMapping)>,
        Vec<u32>,
    ) {
        let (width, height, columns) = (128, 64, 80);
        let sky = |x: f64, y: f64| {
            let star = |cx: f64, cy: f64, peak: f64| {
                peak * (-((x - cx).powi(2) + (y - cy).powi(2)) / 4.0).exp()
            };
            1000.0
                + 5.0 * ((x * 0.2).sin() + (y * 0.15).cos())
                + star(20.0, 40.0, 600.0)
                + star(60.0, 30.0, 800.0)
                + star(100.0, 20.0, 500.0)
        };
        let shifts = [
            (0, (0, 0)),
            (0, (1, 1)),
            (0, (-8, -1)),
            (0, (-7, 2)),
            (1, (48, 0)),
            (1, (49, -1)),
            (1, (47, 1)),
            (1, (50, 2)),
        ];
        let canvas = LinearImage::new(width, height, 1, vec![0.0; width * height]).unwrap();
        let mut noise = Noise(0x9e37_79b9_7f4a_7c15);
        let frames = shifts
            .iter()
            .map(|&(panel, (dx, dy))| {
                let mut data = Vec::with_capacity(columns * height);
                for y in 0..height {
                    for x in 0..columns {
                        let (rx, ry) = ((x as i32 + dx) as f64, (y as i32 + dy) as f64);
                        let night = if panel == 1 { 40.0 + 0.3 * ry } else { 0.0 };
                        data.push((sky(rx, ry) + night + 4.0 * (noise.next() - 0.5)) as f32);
                    }
                }
                let source = LinearImage::new(columns, height, 1, data).unwrap();
                let mapping = RegisteredFrameMapping::new(
                    width,
                    height,
                    crate::SimilarityTransform {
                        scale: 1.0,
                        rotation_radians: 0.0,
                        translation_x: dx as f64,
                        translation_y: dy as f64,
                    },
                    crate::NormalizationMap::identity(&canvas),
                )
                .unwrap();
                let registered = mapping
                    .extract_region(
                        &source,
                        crate::ReferenceRegion {
                            x: 0,
                            y: 0,
                            width,
                            height,
                        },
                    )
                    .unwrap();
                (source, registered, mapping)
            })
            .collect();
        (frames, shifts.iter().map(|&(panel, _)| panel).collect())
    }

    /// The mean of `image` minus `other` over columns `from..to` and rows
    /// 4 to 59, where both are finite.
    fn mean_difference(image: &LinearImage, other: &LinearImage, from: usize, to: usize) -> f64 {
        let differences = (4..60)
            .flat_map(|y| (from..to).map(move |x| y * image.width + x))
            .map(|at| f64::from(image.data[at]) - f64::from(other.data[at]))
            .filter(|difference| difference.is_finite())
            .collect::<Vec<_>>();
        differences.iter().sum::<f64>() / differences.len() as f64
    }

    #[test]
    fn a_unit_scale_drizzle_of_a_mosaic_keeps_its_matched_backgrounds_and_seams() {
        let (frames, panels) = mosaic_frames();
        let options = BatchStackOptions {
            mosaic_panels: Some(panels),
            ..BatchStackOptions::default()
        };
        let whole_drops = DrizzleOptions {
            scale: 1,
            drop_shrink: Some(1.0),
        };
        let (integrated, drizzled) = integrate_and_drizzle(&frames, &options, whole_drops).unwrap();
        let reference = &integrated.snapshot.image;
        let image = &drizzled.image;
        // Whole-pixel shifts put each full drop on the registered sample it
        // came from, so the drizzle averages what the integration averaged,
        // corrected and weighted alike, through the overlap and its seams.
        for y in 4..60 {
            for x in 4..124 {
                let at = y * 128 + x;
                let (value, expected) = (image.data[at], reference.data[at]);
                assert!(
                    (value - expected).abs() < 0.05,
                    "({x}, {y}): {value} vs {expected}"
                );
            }
        }
        // Drizzled without the panels' corrections, panel 1's sky stays
        // apart from panel 0's.
        let (_, unmatched) =
            integrate_and_drizzle(&frames, &BatchStackOptions::default(), whole_drops).unwrap();
        let step = mean_difference(&unmatched.image, reference, 84, 124)
            - mean_difference(&unmatched.image, reference, 4, 44);
        assert!(step > 20.0, "{step}");
    }

    #[test]
    fn a_double_scale_drizzle_of_a_mosaic_keeps_surface_brightness() {
        let (frames, panels) = mosaic_frames();
        let options = BatchStackOptions {
            mosaic_panels: Some(panels),
            ..BatchStackOptions::default()
        };
        let (integrated, drizzled) = integrate_and_drizzle(
            &frames,
            &options,
            DrizzleOptions {
                scale: 2,
                drop_shrink: None,
            },
        )
        .unwrap();
        // Each reference pixel is the mean of the four output pixels on it.
        let reference = &integrated.snapshot.image;
        let binned = LinearImage::new(
            128,
            64,
            1,
            (0..64_usize)
                .flat_map(|y| (0..128_usize).map(move |x| (x, y)))
                .map(|(x, y)| {
                    let at =
                        |dx: usize, dy: usize| drizzled.image.data[(2 * y + dy) * 256 + 2 * x + dx];
                    (at(0, 0) + at(1, 0) + at(0, 1) + at(1, 1)) / 4.0
                })
                .collect(),
        )
        .unwrap();
        for (from, to) in [(4, 44), (48, 80), (84, 124)] {
            let difference = mean_difference(&binned, reference, from, to);
            assert!(difference.abs() < 0.5, "columns {from}..{to}: {difference}");
        }
    }

    #[test]
    fn a_drizzle_of_a_mosaic_read_whole_matches_one_read_in_bands() {
        let (frames, panels) = mosaic_frames();
        let options = BatchStackOptions {
            mosaic_panels: Some(panels),
            ..BatchStackOptions::default()
        };
        let banded = integrate_and_drizzle(&frames, &options, DrizzleOptions::default()).unwrap();
        let mut whole_fates = vec![None; frames.len()];
        let mut observe = |index: usize, fates: PackedFates| {
            whole_fates[index] = Some(fates);
            Ok(())
        };
        let (whole, corrections) = crate::batch::integrate_registered_frames_corrected(
            frames.len(),
            &options,
            |_, index| Ok(frames[index].1.clone()),
            Some(&mut observe),
        )
        .unwrap();
        let corrections = corrections.unwrap();
        // Panel 0's frames 8 pixels to the left leave it shallow in the
        // columns it hands over to panel 1, where its weight tapers.
        assert!((72..80).any(|x| corrections.frame(0).blend(x, 32, 0) < 0.9));
        let bits = |image: &LinearImage| image.data.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&whole.snapshot.image), bits(&banded.0.snapshot.image));
        let mut accumulator =
            DrizzleAccumulator::new(DrizzleOptions::default(), 128, 64, 1).unwrap();
        for (index, frame) in frames.iter().enumerate() {
            accumulator
                .add(&DrizzleFrame {
                    image: &frame.0,
                    layout: None,
                    mapping: &frame.2,
                    normalization: frame.2.normalization(),
                    fates: whole_fates[index].as_ref().unwrap(),
                    weight: &[1.0],
                    panel: Some(corrections.frame(index)),
                })
                .unwrap();
        }
        let expected = accumulator.finish().unwrap();
        assert_eq!(bits(&expected.image), bits(&banded.1.image));
    }

    #[test]
    fn a_drizzle_of_registered_frames_read_whole_matches_one_read_in_bands() {
        let frames = shifted_frames();
        let banded = integrate_and_drizzle(
            &frames,
            &BatchStackOptions::default(),
            DrizzleOptions::default(),
        )
        .unwrap();
        // Without room for scratch files the frames are read whole on each
        // pass, and the drizzle follows from the same rejections.
        let mut whole_fates = vec![None; frames.len()];
        let mut observe = |index: usize, fates: PackedFates| {
            whole_fates[index] = Some(fates);
            Ok(())
        };
        let whole = crate::batch::integrate_registered_frames_observed(
            frames.len(),
            &BatchStackOptions::default(),
            |_, index| Ok(frames[index].1.clone()),
            Some(&mut observe),
        )
        .unwrap();
        let bits = |image: &LinearImage| image.data.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&whole.snapshot.image), bits(&banded.0.snapshot.image));
        let mut accumulator =
            DrizzleAccumulator::new(DrizzleOptions::default(), 48, 48, 1).unwrap();
        for (index, frame) in frames.iter().enumerate() {
            accumulator
                .add(&DrizzleFrame {
                    image: &frame.0,
                    layout: None,
                    mapping: &frame.2,
                    normalization: frame.2.normalization(),
                    fates: whole_fates[index].as_ref().unwrap(),
                    weight: &[1.0],
                    panel: None,
                })
                .unwrap();
        }
        let expected = accumulator.finish().unwrap();
        assert_eq!(bits(&expected.image), bits(&banded.1.image));
    }

    /// A deterministic stream of numbers in `[0, 1)`.
    struct Noise(u64);

    impl Noise {
        fn next(&mut self) -> f64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            (self.0 >> 11) as f64 / (1_u64 << 53) as f64
        }
    }

    /// A local normalization map of random gains and offsets.
    fn local_map(
        width: usize,
        height: usize,
        channels: usize,
        tile_size: usize,
        noise: &mut Noise,
    ) -> NormalizationMap {
        let (columns, rows) = (width.div_ceil(tile_size), height.div_ceil(tile_size));
        let cells = columns * rows * channels;
        let gains = (0..cells)
            .map(|_| 0.8 + 0.4 * noise.next() as f32)
            .collect::<Vec<_>>();
        let offsets = (0..cells)
            .map(|_| 20.0 * noise.next() as f32 - 10.0)
            .collect::<Vec<_>>();
        serde_json::from_value(serde_json::json!({
            "schema_version": 1,
            "width": width,
            "height": height,
            "channels": channels,
            "tile_size": tile_size,
            "columns": columns,
            "rows": rows,
            "gains": gains,
            "offsets": offsets,
        }))
        .unwrap()
    }

    /// One frame's inputs to a drizzle.
    struct Inputs {
        image: LinearImage,
        layout: Option<BayerLayout>,
        mapping: RegisteredFrameMapping,
        normalization: NormalizationMap,
        fates: PackedFates,
        weight: Vec<f32>,
    }

    impl Inputs {
        fn frame(&self) -> DrizzleFrame<'_> {
            DrizzleFrame {
                image: &self.image,
                layout: self.layout,
                mapping: &self.mapping,
                normalization: &self.normalization,
                fates: &self.fates,
                weight: &self.weight,
                panel: None,
            }
        }
    }

    /// A frame of `width` by `height` source pixels, the reference's size,
    /// carried onto it by `transform` and, when `warped`, a radial lens
    /// term, with some samples not finite and a quarter of them rejected.
    #[allow(clippy::too_many_arguments)]
    fn inputs(
        width: usize,
        height: usize,
        channels: usize,
        bayer: bool,
        transform: crate::SimilarityTransform,
        warped: bool,
        tile_size: usize,
        noise: &mut Noise,
    ) -> Inputs {
        let source_channels = if bayer { 1 } else { channels };
        let data = (0..width * height * source_channels)
            .map(|_| match noise.next() {
                draw if draw < 0.02 => f32::NAN,
                draw if draw < 0.025 => f32::INFINITY,
                draw if draw < 0.03 => -0.0,
                _ => 100.0 + 900.0 * noise.next() as f32,
            })
            .collect();
        let image = LinearImage::new(width, height, source_channels, data).unwrap();
        let layout = bayer.then_some(BayerLayout {
            pattern: seiza_fits::BayerPattern::Gbrg,
            x_offset: 1,
            y_offset: 0,
        });
        let identity = NormalizationMap::identity(
            &LinearImage::new(
                width,
                height,
                channels,
                vec![0.0; width * height * channels],
            )
            .unwrap(),
        );
        let mut mapping = RegisteredFrameMapping::new(width, height, transform, identity).unwrap();
        if warped {
            let (center_x, center_y) = (width as f64 / 2.0, height as f64 / 2.0);
            // Three pixels at the corners.
            let strength = 3.0 / center_x.hypot(center_y).powi(3);
            let pairs = (0..=12)
                .flat_map(|row| {
                    (0..=12).map(move |column| {
                        (
                            column as f64 * width as f64 / 12.0,
                            row as f64 * height as f64 / 12.0,
                        )
                    })
                })
                .map(|(x, y)| {
                    let (source_x, source_y) = transform.inverse_apply(x, y);
                    let radius = ((x - center_x).powi(2) + (y - center_y).powi(2)) * strength;
                    (
                        (x, y),
                        (
                            source_x + (x - center_x) * radius,
                            source_y + (y - center_y) * radius,
                        ),
                    )
                })
                .collect::<Vec<_>>();
            mapping
                .set_warp(Some(PolynomialWarp::fit(2, width, height, &pairs).unwrap()))
                .unwrap();
        }
        let fates = (0..width * height * channels)
            .map(|_| match noise.next() {
                draw if draw < 0.1 => SampleFate::Missing,
                draw if draw < 0.35 => SampleFate::Rejected,
                _ => SampleFate::Integrated,
            })
            .collect::<Vec<_>>();
        Inputs {
            image,
            layout,
            mapping,
            normalization: local_map(width, height, channels, tile_size, noise),
            fates: PackedFates::from_fates(&fates),
            weight: (0..channels).map(|_| 0.5 + noise.next() as f32).collect(),
        }
    }

    fn bits(values: &[f32]) -> Vec<u32> {
        values.iter().map(|value| value.to_bits()).collect()
    }

    /// Drizzle `frames` one at a time with the reference, one at a time
    /// with [`DrizzleAccumulator::add`], and all at once, and check the
    /// three agree to the bit.
    fn assert_matches_reference(
        options: DrizzleOptions,
        width: usize,
        height: usize,
        channels: usize,
        frames: &[Inputs],
    ) {
        let accumulator = || DrizzleAccumulator::new(options, width, height, channels).unwrap();
        let mut expected = accumulator();
        for frame in frames {
            reference::add(&mut expected, &frame.frame()).unwrap();
        }
        let mut each = accumulator();
        for frame in frames {
            each.add(&frame.frame()).unwrap();
        }
        let mut together = accumulator();
        together
            .add_frames(&frames.iter().map(Inputs::frame).collect::<Vec<_>>())
            .unwrap();
        assert!(expected.weight.iter().any(|&weight| weight > 0.0));
        for actual in [&each, &together] {
            assert!(
                bits(&actual.sum) == bits(&expected.sum),
                "{options:?}: sums differ"
            );
            assert!(
                bits(&actual.weight) == bits(&expected.weight),
                "{options:?}: weights differ"
            );
        }
        let (expected, together) = (expected.finish().unwrap(), together.finish().unwrap());
        assert!(bits(&together.image.data) == bits(&expected.image.data));
    }

    fn turned(
        degrees: f64,
        scale: f64,
        translation_x: f64,
        translation_y: f64,
    ) -> crate::SimilarityTransform {
        crate::SimilarityTransform {
            scale,
            rotation_radians: degrees.to_radians(),
            translation_x,
            translation_y,
        }
    }

    #[test]
    fn bayer_frames_drizzle_as_the_reference_does() {
        let (width, height) = (150, 110);
        let mut noise = Noise(0x2545_f491_4f6c_dd1d);
        // Nearly square to the reference, so drops are rectangles; then
        // turned by a meridian flip and a little more, so drops are
        // parallelograms; then a quarter turn. Some frames are warped, and
        // every frame hangs over an edge.
        let frames = [
            (turned(0.05, 1.0, 3.7, -2.2), false),
            (turned(-0.2, 1.0, -6.1, 4.4), true),
            (turned(179.2, 1.0, 152.3, 105.6), true),
            (turned(180.8, 1.0, 145.0, 111.9), false),
            (turned(90.3, 1.0, 130.0, -12.0), true),
        ]
        .map(|(transform, warped)| {
            inputs(width, height, 3, true, transform, warped, 32, &mut noise)
        });
        for scale in 1..=4 {
            for drop_shrink in [None, Some(0.55)] {
                let options = DrizzleOptions { scale, drop_shrink };
                assert_matches_reference(options, width, height, 3, &frames);
            }
        }
    }

    #[test]
    fn colour_and_monochrome_frames_drizzle_as_the_reference_does() {
        let (width, height) = (131, 97);
        let mut noise = Noise(0x9e37_79b9_7f4a_7c15);
        for channels in [1, 3] {
            let frames = [
                (turned(0.0, 1.0, 0.0, 0.0), false),
                (turned(23.0, 1.0, 30.0, -20.0), false),
                (turned(-37.0, 1.04, -15.0, 60.0), true),
                (turned(179.4, 0.97, 128.0, 99.0), true),
                (turned(-90.0, 1.0, 1.5, 130.5), false),
            ]
            .map(|(transform, warped)| {
                inputs(
                    width, height, channels, false, transform, warped, 16, &mut noise,
                )
            });
            for scale in [1, 2, 3] {
                for drop_shrink in [None, Some(1.0), Some(0.3)] {
                    let options = DrizzleOptions { scale, drop_shrink };
                    assert_matches_reference(options, width, height, channels, &frames);
                }
            }
        }
    }

    /// Drizzle a full-size frame of a 26-megapixel colour sensor at twice
    /// the scale with the reference and the reworked accumulation, and
    /// report how long each takes. Run with
    /// `cargo test --release -p seiza-stacking drizzle_timing -- --ignored --nocapture`.
    #[test]
    #[ignore = "a timing run on a full-size frame"]
    fn drizzle_timing() {
        let (width, height) = (6248, 4176);
        let mut noise = Noise(0x1234_5678_9abc_def1);
        let frames = [
            (turned(0.05, 1.0, 3.7, -2.2), true),
            (turned(179.2, 1.0, 6250.3, 4180.6), true),
        ]
        .map(|(transform, warped)| {
            inputs(width, height, 3, true, transform, warped, 256, &mut noise)
        });
        let options = DrizzleOptions {
            scale: 2,
            drop_shrink: None,
        };
        let accumulator = || DrizzleAccumulator::new(options, width, height, 3).unwrap();
        let median = |mut times: Vec<std::time::Duration>| {
            times.sort();
            times[times.len() / 2]
        };
        let timed = |add: &mut dyn FnMut(&mut DrizzleAccumulator)| {
            let mut sums = accumulator();
            // Fault the sums' pages in first, as an earlier frame has in a
            // real drizzle.
            sums.sum.fill(0.0);
            sums.weight.fill(0.0);
            let start = std::time::Instant::now();
            add(&mut sums);
            (start.elapsed(), sums)
        };
        for (name, frame) in ["straight", "flipped"].iter().zip(&frames) {
            let (mut before, mut after) = (Vec::new(), Vec::new());
            for _ in 0..3 {
                let (time, expected) =
                    timed(&mut |sums| reference::add(sums, &frame.frame()).unwrap());
                before.push(time);
                let (time, actual) = timed(&mut |sums| sums.add(&frame.frame()).unwrap());
                after.push(time);
                assert!(bits(&actual.sum) == bits(&expected.sum));
                assert!(bits(&actual.weight) == bits(&expected.weight));
            }
            println!(
                "{name}: reference {:?}, reworked {:?}",
                median(before),
                median(after)
            );
        }
        let batch = (0..4)
            .map(|index| frames[index % 2].frame())
            .collect::<Vec<_>>();
        let (mut before, mut after) = (Vec::new(), Vec::new());
        for _ in 0..3 {
            let (time, expected) = timed(&mut |sums| {
                for frame in &batch {
                    sums.add(frame).unwrap();
                }
            });
            before.push(time);
            let (time, actual) = timed(&mut |sums| sums.add_frames(&batch).unwrap());
            after.push(time);
            assert!(bits(&actual.sum) == bits(&expected.sum));
            assert!(bits(&actual.weight) == bits(&expected.weight));
        }
        println!(
            "four frames: one at a time {:?}, together {:?}",
            median(before),
            median(after)
        );
    }

    /// The sums of a drizzle of the whole grid, and the drizzle finished.
    struct Whole {
        width: usize,
        channels: usize,
        sum: Vec<f32>,
        weight: Vec<f32>,
        result: DrizzleResult,
    }

    /// Drizzle `frames` onto the whole grid with
    /// [`DrizzleAccumulator::add_frames`].
    fn whole(
        options: DrizzleOptions,
        width: usize,
        height: usize,
        channels: usize,
        frames: &[Inputs],
    ) -> Whole {
        let mut accumulator = DrizzleAccumulator::new(options, width, height, channels).unwrap();
        assert!(!accumulator.windowed);
        accumulator
            .add_frames(&frames.iter().map(Inputs::frame).collect::<Vec<_>>())
            .unwrap();
        assert!(accumulator.weight.iter().any(|&weight| weight > 0.0));
        Whole {
            width: accumulator.width,
            channels,
            sum: accumulator.sum.clone(),
            weight: accumulator.weight.clone(),
            result: accumulator.finish().unwrap(),
        }
    }

    /// The samples of `window` in `values`, which hold a grid `width`
    /// pixels wide.
    fn cropped(values: &[f32], width: usize, channels: usize, window: OutputWindow) -> Vec<f32> {
        (window.top..window.bottom)
            .flat_map(|row| {
                let start = (row * width + window.left) * channels;
                values[start..start + window.width() * channels]
                    .iter()
                    .copied()
            })
            .collect()
    }

    impl Whole {
        /// Check that `actual` holds what this drizzle holds in its window,
        /// in its sums and weights and, finished, in its image and weights,
        /// to the bit.
        fn assert_holds(&self, actual: DrizzleAccumulator, what: &str) {
            let window = actual.window;
            let crop = |values: &[f32]| cropped(values, self.width, self.channels, window);
            let same = |actual: &[f32], expected: &[f32], part: &str| {
                assert_eq!(actual.len(), expected.len(), "{what}, {window:?}: {part}");
                let differing = actual
                    .iter()
                    .zip(expected)
                    .position(|(actual, expected)| actual.to_bits() != expected.to_bits());
                if let Some(at) = differing {
                    let pixel = at / self.channels;
                    panic!(
                        "{what}, {window:?}: {part} differ first at output ({}, {}), channel {}: \
                         {} against {}",
                        window.left + pixel % window.width(),
                        window.top + pixel / window.width(),
                        at % self.channels,
                        actual[at],
                        expected[at]
                    );
                }
            };
            same(&actual.sum, &crop(&self.sum), "sums");
            same(&actual.weight, &crop(&self.weight), "weights");
            let finished = actual.finish().unwrap();
            for image in [&finished.image, &finished.weight] {
                assert_eq!(
                    (image.width, image.height, image.channels),
                    (window.width(), window.height(), self.channels),
                    "{what}, {window:?}"
                );
            }
            assert_eq!(finished.scale, self.result.scale);
            let (image, weight) = (
                crop(&self.result.image.data),
                crop(&self.result.weight.data),
            );
            let uncovered = |values: &[f32]| {
                values
                    .iter()
                    .map(|value| value.is_nan())
                    .collect::<Vec<_>>()
            };
            assert!(
                uncovered(&finished.image.data) == uncovered(&image),
                "{what}, {window:?}: uncovered pixels differ"
            );
            let empty = |values: &[f32]| values.iter().filter(|&&value| value == 0.0).count();
            assert_eq!(
                empty(&finished.weight.data),
                empty(&weight),
                "{what}, {window:?}: pixels without weight"
            );
            same(&finished.image.data, &image, "images");
            same(&finished.weight.data, &weight, "finished weights");
        }
    }

    /// Drizzle `frames` onto every one of `accumulators` together.
    fn feed(accumulators: &mut [DrizzleAccumulator], frames: &[Inputs]) {
        let frames = frames.iter().map(Inputs::frame).collect::<Vec<_>>();
        let first = &accumulators[0];
        let reference = (
            first.reference_width,
            first.reference_height,
            first.channels,
        );
        let shared = share_frames(&frames, reference).unwrap();
        accumulate(&mut accumulators.iter_mut().collect::<Vec<_>>(), &shared).unwrap();
    }

    /// The reference size of [`plain_frames`].
    const PLAIN: (usize, usize) = (131, 97);

    /// Five frames of `channels` channels on a [`PLAIN`] reference: square
    /// to it, turned, at other scales, flipped and a quarter turn, two of
    /// them warped, each normalized from place to place.
    fn plain_frames(channels: usize, noise: &mut Noise) -> Vec<Inputs> {
        [
            (turned(0.0, 1.0, 0.0, 0.0), false),
            (turned(23.0, 1.0, 30.0, -20.0), false),
            (turned(-37.0, 1.04, -15.0, 60.0), true),
            (turned(179.4, 0.97, 128.0, 99.0), true),
            (turned(-90.0, 1.0, 1.5, 130.5), false),
        ]
        .into_iter()
        .map(|(transform, warped)| {
            inputs(
                PLAIN.0, PLAIN.1, channels, false, transform, warped, 16, noise,
            )
        })
        .collect()
    }

    /// The reference size of [`bayer_frames`].
    const BAYER: (usize, usize) = (150, 110);

    /// Five Bayer frames on a [`BAYER`] reference, each hanging over an
    /// edge: nearly square to it, flipped and a little more, and a quarter
    /// turn, three of them warped.
    fn bayer_frames(noise: &mut Noise) -> Vec<Inputs> {
        [
            (turned(0.05, 1.0, 3.7, -2.2), false),
            (turned(-0.2, 1.0, -6.1, 4.4), true),
            (turned(179.2, 1.0, 152.3, 105.6), true),
            (turned(180.8, 1.0, 145.0, 111.9), false),
            (turned(90.3, 1.0, 130.0, -12.0), true),
        ]
        .into_iter()
        .map(|(transform, warped)| inputs(BAYER.0, BAYER.1, 3, true, transform, warped, 32, noise))
        .collect()
    }

    /// A monochrome frame of `width` by `height` pixels, the reference's
    /// size, shifted by `(dx, dy)` reference pixels, with every sample
    /// finite and integrated and nothing to normalize.
    fn clean(width: usize, height: usize, dx: f64, dy: f64, noise: &mut Noise) -> Inputs {
        let data = (0..width * height)
            .map(|_| 100.0 + 900.0 * noise.next() as f32)
            .collect();
        let image = LinearImage::new(width, height, 1, data).unwrap();
        let mapping = RegisteredFrameMapping::new(
            width,
            height,
            turned(0.0, 1.0, dx, dy),
            NormalizationMap::identity(&image),
        )
        .unwrap();
        Inputs {
            normalization: NormalizationMap::identity(&image),
            image,
            layout: None,
            mapping,
            fates: PackedFates::integrated(width * height),
            weight: vec![1.0],
        }
    }

    fn region(x: usize, y: usize, width: usize, height: usize) -> ReferenceRegion {
        ReferenceRegion {
            x,
            y,
            width,
            height,
        }
    }

    #[test]
    fn a_region_s_sums_hold_its_window_of_the_output_grid() {
        let options = DrizzleOptions {
            scale: 3,
            drop_shrink: None,
        };
        let sums = DrizzleAccumulator::for_region(options, 40, 30, 3, region(5, 7, 11, 2)).unwrap();
        assert_eq!((sums.width, sums.height), (120, 90));
        assert_eq!(
            sums.window,
            OutputWindow {
                left: 15,
                top: 21,
                right: 48,
                bottom: 27
            }
        );
        assert!(sums.windowed);
        assert_eq!(sums.sum.len(), 33 * 6 * 3);
        assert_eq!(sums.weight.len(), 33 * 6 * 3);
        let finished = sums.finish().unwrap();
        for image in [&finished.image, &finished.weight] {
            assert_eq!((image.width, image.height, image.channels), (33, 6, 3));
        }
        assert!(finished.image.data.iter().all(|value| value.is_nan()));
        assert_eq!(finished.scale, 3);
        // The whole reference is drizzled as the whole grid is.
        let sums =
            DrizzleAccumulator::for_region(options, 40, 30, 3, region(0, 0, 40, 30)).unwrap();
        assert!(!sums.windowed);
        assert_eq!(
            sums.window,
            DrizzleAccumulator::new(options, 40, 30, 3).unwrap().window
        );
        // A window of the whole grid is still fed as a window.
        let window = sums.window;
        assert!(
            DrizzleAccumulator::for_window(options, 40, 30, 3, window)
                .unwrap()
                .windowed
        );
        // So is a region across the whole width or down the whole height,
        // but not both.
        for strip in [
            region(0, 7, 40, 2),
            region(0, 0, 40, 29),
            region(5, 0, 11, 30),
            region(1, 0, 39, 30),
        ] {
            let sums = DrizzleAccumulator::for_region(options, 40, 30, 3, strip).unwrap();
            assert!(sums.windowed, "{strip:?}");
            assert_eq!(
                sums.sum.len(),
                strip.width * 3 * strip.height * 3 * 3,
                "{strip:?}"
            );
        }
        for refused in [
            region(5, 7, 0, 2),
            region(5, 7, 11, 0),
            region(30, 7, 11, 2),
            region(5, 29, 11, 2),
            region(40, 0, 1, 1),
            region(usize::MAX, 0, 2, 1),
            region(0, usize::MAX - 1, 1, 3),
        ] {
            assert!(
                DrizzleAccumulator::for_region(options, 40, 30, 3, refused).is_err(),
                "{refused:?}"
            );
        }
        for (left, top, right, bottom) in [
            (15, 21, 15, 27),
            (15, 27, 48, 27),
            (48, 21, 15, 27),
            (15, 21, 121, 27),
            (15, 21, 48, 91),
        ] {
            let window = OutputWindow {
                left,
                top,
                right,
                bottom,
            };
            assert!(
                DrizzleAccumulator::for_window(options, 40, 30, 3, window).is_err(),
                "{window:?}"
            );
        }
        // A grid too large to count is refused before anything is allocated.
        let huge = usize::MAX / 2;
        assert!(DrizzleAccumulator::new(options, huge, 8, 1).is_err());
        assert!(DrizzleAccumulator::for_region(options, huge, 8, 1, region(0, 0, 4, 4)).is_err());
        assert!(
            DrizzleAccumulator::for_region(options, huge, huge, 1, region(0, 0, 4, 4)).is_err()
        );
        assert!(DrizzleAccumulator::for_window(options, 8, huge, 1, window).is_err());
    }

    #[test]
    fn drizzle_options_serialize_with_their_field_names() {
        let options = DrizzleOptions {
            scale: 2,
            drop_shrink: Some(0.5),
        };
        assert_eq!(
            serde_json::to_value(options).unwrap(),
            serde_json::json!({ "scale": 2, "drop_shrink": 0.5 })
        );
        assert_eq!(
            serde_json::to_value(DrizzleOptions::default()).unwrap(),
            serde_json::json!({ "scale": 1, "drop_shrink": null })
        );
    }

    #[test]
    fn a_drop_s_default_size_follows_the_frame_s_kind() {
        let options = DrizzleOptions::default();
        assert_eq!(options.shrink_for(false), MONOCHROME_DROP_SHRINK);
        assert_eq!(options.shrink_for(true), BAYER_DROP_SHRINK);
        let options = DrizzleOptions {
            scale: 2,
            drop_shrink: Some(0.6),
        };
        assert_eq!(options.shrink_for(false), 0.6);
        assert_eq!(options.shrink_for(true), 0.6);
    }

    #[test]
    fn a_windowed_run_over_the_whole_grid_matches_add_frames() {
        let mut noise = Noise(0x6a09_e667_f3bc_c908);
        let sets = [
            (PLAIN, 1, plain_frames(1, &mut noise)),
            (PLAIN, 3, plain_frames(3, &mut noise)),
            (BAYER, 3, bayer_frames(&mut noise)),
        ];
        for ((width, height), channels, frames) in &sets {
            let (width, height, channels) = (*width, *height, *channels);
            for scale in 1..=4 {
                for drop_shrink in [None, Some(1.0), Some(0.55)] {
                    let options = DrizzleOptions { scale, drop_shrink };
                    let expected = whole(options, width, height, channels, frames);
                    let grid = OutputWindow {
                        left: 0,
                        top: 0,
                        right: width * scale as usize,
                        bottom: height * scale as usize,
                    };
                    let windowed = || {
                        DrizzleAccumulator::for_window(options, width, height, channels, grid)
                            .unwrap()
                    };
                    // Every frame together, and one frame after another.
                    let mut together = [windowed()];
                    assert!(together[0].windowed);
                    feed(&mut together, frames);
                    let [together] = together;
                    expected.assert_holds(together, &format!("{options:?}, together"));
                    let mut each = windowed();
                    for frame in frames {
                        each.add(&frame.frame()).unwrap();
                    }
                    expected.assert_holds(each, &format!("{options:?}, each"));
                }
            }
        }
    }

    /// Windows of a `width` by `height` output grid on and off its lattice
    /// of 64-pixel tiles, clipped to the grid.
    fn lattice_windows(width: usize, height: usize) -> Vec<OutputWindow> {
        let sizes = [1, 31, 32, 33, 63, 64, 65];
        let mut windows = Vec::new();
        for (left, top) in [(1, 1), (63, 63), (64, 64), (65, 1)] {
            for (index, across) in sizes.into_iter().enumerate() {
                let down = sizes[(index + 3) % sizes.len()];
                windows.push((left, top, left + across, top + down));
            }
        }
        // One pixel: the grid's first and last, and each side of a tile's
        // corner.
        for (left, top) in [
            (0, 0),
            (width - 1, height - 1),
            (63, 63),
            (64, 63),
            (63, 64),
            (64, 64),
        ] {
            windows.push((left, top, left + 1, top + 1));
        }
        // Three tiles across and down, one tile exactly, and the grid's
        // last row and last column.
        windows.push((60, 60, 200, 200));
        windows.push((64, 64, 128, 128));
        windows.push((0, height - 1, width, height));
        windows.push((width - 1, 0, width, height));
        windows
            .into_iter()
            .map(|(left, top, right, bottom)| OutputWindow {
                left,
                top,
                right: right.min(width),
                bottom: bottom.min(height),
            })
            .filter(|window| window.left < window.right && window.top < window.bottom)
            .collect()
    }

    #[test]
    fn windows_on_and_off_the_tile_lattice_match_the_crop() {
        let mut noise = Noise(0xbb67_ae85_84ca_a73b);
        // A grid no scale brings to a whole number of tiles, and one whose
        // last tiles are whole at twice and four times the scale.
        let tiled = (96, 64);
        let sets = [
            (PLAIN, plain_frames(1, &mut noise)),
            (
                tiled,
                [
                    (turned(0.1, 1.0, 1.3, -0.6), false),
                    (turned(31.0, 1.0, 20.0, -18.0), true),
                ]
                .into_iter()
                .map(|(transform, warped)| {
                    inputs(
                        tiled.0, tiled.1, 1, false, transform, warped, 16, &mut noise,
                    )
                })
                .collect(),
            ),
        ];
        for ((width, height), frames) in &sets {
            let (width, height) = (*width, *height);
            for scale in 1..=4 {
                for drop_shrink in [None, Some(1.0)] {
                    let options = DrizzleOptions { scale, drop_shrink };
                    let expected = whole(options, width, height, 1, frames);
                    let windows = lattice_windows(width * scale as usize, height * scale as usize);
                    // Fewer where the grid is too small to hold them all.
                    assert!(windows.len() >= 25);
                    let mut accumulators = windows
                        .iter()
                        .map(|&window| {
                            DrizzleAccumulator::for_window(options, width, height, 1, window)
                                .unwrap()
                        })
                        .collect::<Vec<_>>();
                    feed(&mut accumulators, frames);
                    for accumulator in accumulators {
                        expected
                            .assert_holds(accumulator, &format!("{width}x{height}, {options:?}"));
                    }
                }
            }
        }
    }

    #[test]
    fn strips_across_the_whole_width_or_height_match_the_crop() {
        let (width, height) = PLAIN;
        let mut noise = Noise(0xcbbb_9d5d_c105_9ed8);
        // Across the whole width at the top, in the middle and at the
        // bottom, and down the whole height at the left, in the middle and
        // at the right: as wide or as high as the grid, and still a window
        // of it. The middle strips cross a row or a column of tiles at
        // twice and four times the scale.
        let strips = [
            region(0, 0, width, 5),
            region(0, 30, width, 9),
            region(0, height - 3, width, 3),
            region(0, 0, 4, height),
            region(30, 0, 7, height),
            region(width - 2, 0, 2, height),
        ];
        for channels in [1, 3] {
            let frames = plain_frames(channels, &mut noise);
            for scale in 1..=4 {
                let options = DrizzleOptions {
                    scale,
                    drop_shrink: None,
                };
                let expected = whole(options, width, height, channels, &frames);
                let sums = || {
                    strips.map(|strip| {
                        DrizzleAccumulator::for_region(options, width, height, channels, strip)
                            .unwrap()
                    })
                };
                // Every strip fed with the others, and each fed alone.
                let mut together = sums();
                assert!(together.iter().all(|sums| sums.windowed));
                feed(&mut together, &frames);
                for accumulator in together {
                    expected.assert_holds(
                        accumulator,
                        &format!("{channels} channels, {options:?}, together"),
                    );
                }
                let list = frames.iter().map(Inputs::frame).collect::<Vec<_>>();
                for mut alone in sums() {
                    alone.add_frames(&list).unwrap();
                    expected
                        .assert_holds(alone, &format!("{channels} channels, {options:?}, alone"));
                }
            }
        }
    }

    /// Run with `cargo test --release -p seiza-stacking --lib drizzle`: a
    /// build with debug assertions refuses the drops this test is about,
    /// and is held to the grid's tiles by
    /// `a_tile_off_the_grid_s_lattice_stops_a_build_with_debug_assertions`.
    #[test]
    #[cfg_attr(
        debug_assertions,
        ignore = "drops wider than the overlap buffers need a build without debug assertions"
    )]
    fn windows_cut_drops_wider_than_the_overlap_buffers_where_the_grid_s_tiles_do() {
        let (width, height) = PLAIN;
        let mut noise = Noise(0x629a_292a_367c_d507);
        // Frames of pixels about six times the reference's, square to it
        // and turned: at three and four times the scale every drop is wider
        // than the buffers, and each tile takes what it can hold of it.
        let transforms = [
            turned(0.0, 6.0, -3.0, -2.0),
            turned(17.0, 6.5, 40.0, -60.0),
            turned(-40.0, 5.8, -30.0, 70.0),
        ];
        let frames = transforms
            .map(|transform| inputs(width, height, 1, false, transform, false, 16, &mut noise));
        for scale in [3, 4] {
            for drop_shrink in [None, Some(1.0)] {
                let options = DrizzleOptions { scale, drop_shrink };
                let side = f64::from(options.shrink_for(false)) * f64::from(scale);
                assert!(
                    transforms
                        .iter()
                        .all(|transform| side * transform.scale > (SPAN - 1) as f64)
                );
                let expected = whole(options, width, height, 1, &frames);
                let (grid_width, grid_height) = (width * scale as usize, height * scale as usize);
                // Windows anywhere on the grid, few of them on its tiles.
                let mut accumulators = (0..48)
                    .map(|_| {
                        let mut span = |length: usize| {
                            let first = (noise.next() * (length - 1) as f64) as usize;
                            let size = 1 + (noise.next() * 150.0) as usize;
                            (first, (first + size).min(length))
                        };
                        let (left, right) = span(grid_width);
                        let (top, bottom) = span(grid_height);
                        let window = OutputWindow {
                            left,
                            top,
                            right,
                            bottom,
                        };
                        DrizzleAccumulator::for_window(options, width, height, 1, window).unwrap()
                    })
                    .collect::<Vec<_>>();
                assert!(
                    accumulators
                        .iter()
                        .filter(|sums| !sums.window.left.is_multiple_of(TILE))
                        .count()
                        >= 40
                );
                feed(&mut accumulators, &frames);
                for accumulator in accumulators {
                    expected.assert_holds(accumulator, &format!("{options:?}"));
                }
            }
        }
    }

    /// Where a window's tiles lie shows in no sum a build with debug
    /// assertions makes, so such a build checks each tile instead, and every
    /// test that drizzles a window there holds the walk to the grid's
    /// tiles. This holds the check: each tile here is one a walk from the
    /// window's own corner, or to its own edges, would make.
    #[test]
    #[cfg(debug_assertions)]
    fn a_tile_off_the_grid_s_lattice_stops_a_build_with_debug_assertions() {
        let (width, height) = (96, 64);
        let mut noise = Noise(0x1f83_d9ab_fb41_bd6b);
        let options = DrizzleOptions {
            scale: 2,
            drop_shrink: None,
        };
        let inputs = clean(width, height, 0.25, -0.5, &mut noise);
        let frames = [inputs.frame()];
        let shared = share_frames(&frames, (width, height, 1)).unwrap();
        // Rows 70 to 99 and columns 70 to 149 of a grid of 192 by 128: the
        // grid's tiles over them start at row 64 and at columns 64 and 128.
        let window = OutputWindow {
            left: 70,
            top: 70,
            right: 150,
            bottom: 100,
        };
        let sums = DrizzleAccumulator::for_window(options, width, height, 1, window).unwrap();
        let maps = sums.maps(&shared);
        let contexts = sums.contexts(&shared, &maps);
        let slab = Slab {
            top: window.top,
            bottom: window.bottom,
            left: window.left,
            right: window.right,
            row_samples: window.width(),
        };
        let drizzle = |top: usize, bottom: usize, left: usize, right: usize| {
            let mut sum = vec![0.0_f32; window.width() * window.height()];
            let mut weight = sum.clone();
            let every = (0, 0, width, height);
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                contexts[0].tile_within::<true>(
                    every,
                    top,
                    bottom,
                    left,
                    right,
                    &slab,
                    &mut sum,
                    &mut weight,
                )
            }))
            .map(|()| weight.iter().any(|&weight| weight > 0.0))
            .map_err(|panic| *panic.downcast::<&str>().unwrap())
        };
        // The grid's own tiles drizzle, the last of each row and column
        // short where the grid ends.
        assert_eq!(drizzle(64, 128, 64, 128), Ok(true));
        assert_eq!(drizzle(64, 128, 128, 192), Ok(true));
        let refused = Err("a drizzle tile is one of the output grid's");
        for (top, bottom, left, right) in [
            // From the window's top, and from its left edge.
            (70, 128, 64, 128),
            (64, 128, 70, 128),
            // To the window's bottom, and to its right edge.
            (64, 100, 64, 128),
            (64, 128, 128, 150),
            // A tile's size from the window's corner.
            (70, 134, 70, 134),
        ] {
            assert_eq!(
                drizzle(top, bottom, left, right),
                refused,
                "rows {top}..{bottom}, columns {left}..{right}"
            );
        }
    }

    /// No constructor makes such a window. Should one be made, a build with
    /// debug assertions stops at it, and any other drizzles what the grid
    /// holds of it and ends.
    #[test]
    #[cfg_attr(
        debug_assertions,
        should_panic(expected = "a drizzle window lies inside the output grid")
    )]
    fn a_window_past_the_grid_s_right_edge_ends_at_the_edge() {
        let (width, height) = (96, 64);
        let mut noise = Noise(0x9159_015a_3070_dd17);
        let options = DrizzleOptions {
            scale: 2,
            drop_shrink: None,
        };
        let frames = [
            clean(width, height, 0.0, 0.0, &mut noise),
            clean(width, height, 0.5, -0.25, &mut noise),
        ];
        let expected = whole(options, width, height, 1, &frames);
        let (grid_width, grid_height) = (width * 2, height * 2);
        // Ten columns past the grid, across two rows of tiles.
        let window = OutputWindow {
            left: grid_width - 70,
            top: 50,
            right: grid_width + 10,
            bottom: 90,
        };
        let mut sums = DrizzleAccumulator::over(
            options,
            (width, height, 1),
            (grid_width, grid_height),
            window,
            true,
        )
        .unwrap();
        feed(std::slice::from_mut(&mut sums), &frames);
        for (row, (sum, weight)) in sums
            .sum
            .chunks(window.width())
            .zip(sums.weight.chunks(window.width()))
            .enumerate()
        {
            let inside = OutputWindow {
                left: window.left,
                top: window.top + row,
                right: grid_width,
                bottom: window.top + row + 1,
            };
            let (held, past) = sum.split_at(inside.width());
            assert_eq!(
                bits(held),
                bits(&cropped(&expected.sum, grid_width, 1, inside))
            );
            assert!(past.iter().all(|&sum| sum == 0.0));
            let (held, past) = weight.split_at(inside.width());
            assert_eq!(
                bits(held),
                bits(&cropped(&expected.weight, grid_width, 1, inside))
            );
            assert!(held.iter().all(|&weight| weight > 0.0));
            assert!(past.iter().all(|&weight| weight == 0.0));
        }
    }

    #[test]
    fn a_drop_centred_outside_a_window_still_lands_in_it() {
        let (width, height) = (96, 64);
        let mut noise = Noise(0x3c6e_f372_fe94_f82b);
        let options = DrizzleOptions {
            scale: 4,
            drop_shrink: Some(1.0),
        };
        // Shifted by half a pixel across and a quarter down, source pixel
        // (x, y) drops a square of 4 by 4 output pixels centred at
        // (4x + 4, 4y + 3): columns 4x + 2 to 4x + 5, rows 4y + 1 to 4y + 4.
        let mut frame = clean(width, height, 0.5, 0.25, &mut noise);
        // One reference pixel wide: output columns 160 to 163. Source
        // column 40's drops are centred on column 164, outside, and are all
        // that reaches columns 162 and 163.
        let expected = whole(options, width, height, 1, std::slice::from_ref(&frame));
        let mut sums =
            DrizzleAccumulator::for_region(options, width, height, 1, region(40, 10, 1, 30))
                .unwrap();
        sums.add(&frame.frame()).unwrap();
        assert_eq!(
            sums.window,
            OutputWindow {
                left: 160,
                top: 40,
                right: 164,
                bottom: 160
            }
        );
        assert!(sums.weight.iter().all(|&weight| weight > 0.0));
        expected.assert_holds(sums, "a column of reference pixels");
        // One reference pixel: output columns 160 to 163, rows 80 to 83.
        // The one drop centred in it is source pixel (39, 20)'s, at
        // (160, 83). Without that, whatever the window holds fell from
        // drops centred outside it: (40, 20)'s on its right, and (39, 19)'s
        // and (40, 19)'s above, which reach its first row.
        frame.image.data[20 * width + 39] = f32::NAN;
        let expected = whole(options, width, height, 1, std::slice::from_ref(&frame));
        let mut sums =
            DrizzleAccumulator::for_region(options, width, height, 1, region(40, 20, 1, 1))
                .unwrap();
        sums.add(&frame.frame()).unwrap();
        for row in 0..4 {
            for column in 0..4 {
                assert_eq!(
                    sums.weight[row * 4 + column] > 0.0,
                    row == 0 || column >= 2,
                    "row {row}, column {column}"
                );
            }
        }
        expected.assert_holds(sums, "one reference pixel");
    }

    #[test]
    fn windows_keep_bayer_parity() {
        use seiza_fits::BayerPattern;
        let (width, height) = BAYER;
        let mut noise = Noise(0xa54f_f53a_5f1d_36f1);
        let mut frames = [
            (turned(0.05, 1.0, 3.7, -2.2), false),
            (turned(0.0, 1.0, -5.0, 4.0), false),
            (turned(179.2, 1.0, 152.3, 105.6), true),
        ]
        .map(|(transform, warped)| {
            inputs(width, height, 3, true, transform, warped, 32, &mut noise)
        });
        for pattern in [
            BayerPattern::Rggb,
            BayerPattern::Bggr,
            BayerPattern::Grbg,
            BayerPattern::Gbrg,
        ] {
            for (x_offset, y_offset) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                let layout = BayerLayout {
                    pattern,
                    x_offset,
                    y_offset,
                };
                for frame in &mut frames {
                    frame.layout = Some(layout);
                }
                for scale in 1..=3 {
                    let options = DrizzleOptions {
                        scale,
                        drop_shrink: None,
                    };
                    let expected = whole(options, width, height, 3, &frames);
                    // Even and odd origins on the reference grid, where
                    // the photosites lie, with the frame's corners, and
                    // even and odd origins on the output grid.
                    let mut accumulators = [
                        region(10, 6, 21, 15),
                        region(11, 6, 21, 15),
                        region(10, 7, 21, 15),
                        region(11, 7, 21, 15),
                        region(0, 0, 9, 7),
                        region(width - 7, height - 5, 7, 5),
                    ]
                    .into_iter()
                    .map(|region| {
                        DrizzleAccumulator::for_region(options, width, height, 3, region).unwrap()
                    })
                    .chain(
                        [(2, 2), (3, 2), (2, 3), (3, 3), (64, 1), (65, 66)]
                            .into_iter()
                            .map(|(left, top)| {
                                let window = OutputWindow {
                                    left,
                                    top,
                                    right: left + 37,
                                    bottom: top + 35,
                                };
                                DrizzleAccumulator::for_window(options, width, height, 3, window)
                                    .unwrap()
                            }),
                    )
                    .collect::<Vec<_>>();
                    feed(&mut accumulators, &frames);
                    for accumulator in accumulators {
                        expected.assert_holds(accumulator, &format!("{layout:?}, {options:?}"));
                    }
                }
            }
        }
    }

    #[test]
    fn rejected_samples_stay_out_across_a_window_s_edges() {
        let (width, height) = (96, 64);
        let mut noise = Noise(0x510e_527f_ade6_82d1);
        let mut frames = [
            clean(width, height, 0.0, 0.0, &mut noise),
            clean(width, height, 0.5, 0.5, &mut noise),
            clean(width, height, -1.25, 0.75, &mut noise),
        ];
        // The integration rejected a trail across the first frame: along
        // reference row 20 from column 10 to column 79, and down column 50
        // from row 5 to row 59.
        let fates = (0..width * height)
            .map(|at| {
                let (x, y) = (at % width, at / width);
                if (y == 20 && (10..80).contains(&x)) || (x == 50 && (5..60).contains(&y)) {
                    SampleFate::Rejected
                } else {
                    SampleFate::Integrated
                }
            })
            .collect::<Vec<_>>();
        frames[0].fates = PackedFates::from_fates(&fates);
        // Regions with an edge along each side of the trail, and regions
        // the trail starts in, ends in and crosses.
        let regions = [
            region(30, 20, 15, 10),
            region(30, 10, 15, 10),
            region(30, 12, 15, 9),
            region(30, 21, 15, 9),
            region(50, 25, 10, 12),
            region(40, 25, 10, 12),
            region(51, 25, 10, 12),
            region(5, 18, 10, 5),
            region(75, 18, 10, 5),
            region(49, 19, 3, 3),
            region(48, 2, 5, 8),
        ];
        for scale in 1..=4 {
            for drop_shrink in [Some(1.0), Some(0.6)] {
                let options = DrizzleOptions { scale, drop_shrink };
                let expected = whole(options, width, height, 1, &frames);
                let mut accumulators = regions
                    .iter()
                    .map(|&region| {
                        DrizzleAccumulator::for_region(options, width, height, 1, region).unwrap()
                    })
                    .collect::<Vec<_>>();
                feed(&mut accumulators, &frames);
                // The first region's first rows lie under the trail, where
                // the first frame dropped nothing; the rows one reference
                // pixel down took its drops.
                let first = &accumulators[0];
                let row_samples = first.window.width();
                assert!(
                    first.weight[0] < first.weight[scale as usize * row_samples],
                    "{options:?}"
                );
                for accumulator in accumulators {
                    expected.assert_holds(accumulator, &format!("{options:?}"));
                }
            }
        }
    }

    #[test]
    fn warped_frames_normalized_from_place_to_place_match_the_crop_in_windows() {
        let (width, height) = PLAIN;
        let mut noise = Noise(0x9b05_688c_2b3e_6c1f);
        for channels in [1, 3] {
            // Every frame is warped, and its normalization changes every
            // sixteen reference pixels: within the larger regions, and
            // from one end to the other of the smaller ones.
            let frames = [
                turned(0.4, 1.0, 2.3, -1.6),
                turned(-37.0, 1.04, -15.0, 60.0),
                turned(179.4, 0.97, 128.0, 99.0),
            ]
            .map(|transform| {
                inputs(
                    width, height, channels, false, transform, true, 16, &mut noise,
                )
            });
            assert!(frames.iter().all(|frame| frame.mapping.warp().is_some()));
            for scale in 1..=4 {
                let options = DrizzleOptions {
                    scale,
                    drop_shrink: None,
                };
                let expected = whole(options, width, height, channels, &frames);
                let mut accumulators = [
                    region(51, 29, 13, 17),
                    region(1, 1, 7, 5),
                    region(27, 3, 11, 9),
                    region(30, 30, 40, 40),
                    region(width - 5, height - 4, 5, 4),
                    region(0, 0, width, height),
                ]
                .map(|region| {
                    DrizzleAccumulator::for_region(options, width, height, channels, region)
                        .unwrap()
                });
                // The whole reference is fed as the whole grid is.
                assert!(!accumulators[5].windowed);
                feed(&mut accumulators, &frames);
                for accumulator in accumulators {
                    expected
                        .assert_holds(accumulator, &format!("{channels} channels, {options:?}"));
                }
            }
        }
    }

    #[test]
    fn drizzles_fed_together_match_each_fed_alone() {
        let (width, height) = BAYER;
        let mut noise = Noise(0x1f83_d9ab_fb41_bd6b);
        let frames = bayer_frames(&mut noise);
        let groups = [
            DrizzleOptions {
                scale: 2,
                drop_shrink: None,
            },
            DrizzleOptions {
                scale: 3,
                drop_shrink: Some(0.7),
            },
        ];
        // In each group: the whole grid twice, once as a region; two
        // regions that overlap, the first of them again; and a window.
        let mut fed = groups.map(|options| {
            let of =
                |region| DrizzleAccumulator::for_region(options, width, height, 3, region).unwrap();
            let window = OutputWindow {
                left: 61,
                top: 3,
                right: 131,
                bottom: 130,
            };
            vec![
                DrizzleAccumulator::new(options, width, height, 3).unwrap(),
                of(region(0, 0, width, height)),
                of(region(4, 4, 24, 20)),
                of(region(20, 10, 24, 20)),
                of(region(4, 4, 24, 20)),
                DrizzleAccumulator::for_window(options, width, height, 3, window).unwrap(),
            ]
        });
        assert!(
            fed.iter()
                .all(|group| !group[0].windowed && !group[1].windowed)
        );
        assert!(
            fed.iter()
                .all(|group| group[2..].iter().all(|sums| sums.windowed))
        );
        // The frames come in two batches, and each batch's maps are solved
        // once for both groups.
        let list = frames.iter().map(Inputs::frame).collect::<Vec<_>>();
        for batch in [&list[..2], &list[2..]] {
            let shared = share_frames(batch, (width, height, 3)).unwrap();
            for group in &mut fed {
                accumulate(&mut group.iter_mut().collect::<Vec<_>>(), &shared).unwrap();
            }
            // Nothing to feed, and nothing to feed it to.
            accumulate(&mut [], &shared).unwrap();
            accumulate(&mut fed[0].iter_mut().collect::<Vec<_>>(), &[]).unwrap();
            // One set of maps cannot serve two scales or two drop sizes.
            let [first, second] = &mut fed;
            assert!(accumulate(&mut [&mut first[0], &mut second[0]], &shared).is_err());
        }
        for (options, group) in groups.into_iter().zip(fed) {
            let expected = whole(options, width, height, 3, &frames);
            for (index, accumulator) in group.into_iter().enumerate() {
                expected.assert_holds(accumulator, &format!("{options:?}, drizzle {index}"));
            }
        }
        // Accumulators of different drop sizes at one scale are refused too,
        // and so are frames of another reference.
        let sums = |drop_shrink, width| {
            DrizzleAccumulator::new(
                DrizzleOptions {
                    scale: 2,
                    drop_shrink,
                },
                width,
                height,
                3,
            )
            .unwrap()
        };
        let shared = share_frames(&list, (width, height, 3)).unwrap();
        let (mut default, mut full) = (sums(None, width), sums(Some(1.0), width));
        assert!(accumulate(&mut [&mut default, &mut full], &shared).is_err());
        assert!(accumulate(&mut [&mut sums(None, width + 1)], &shared).is_err());
        assert!(share_frames(&list, (width + 1, height, 3)).is_err());
    }

    /// Feed `frames` to `accumulator` as [`accumulate`] does, but with each
    /// tile taking every source pixel of every frame rather than those
    /// [`BandContext::source_bounds`] finds for it.
    fn add_unpruned(accumulator: &mut DrizzleAccumulator, frames: &[Inputs]) {
        let frames = frames.iter().map(Inputs::frame).collect::<Vec<_>>();
        let reference = (
            accumulator.reference_width,
            accumulator.reference_height,
            accumulator.channels,
        );
        let shared = share_frames(&frames, reference).unwrap();
        let maps = accumulator.maps(&shared);
        let contexts = accumulator.contexts(&shared, &maps);
        let (grid_width, grid_height) = (accumulator.width, accumulator.height);
        let channels = accumulator.channels;
        accumulator.band_tasks().into_par_iter().for_each(|task| {
            let top = task.top / TILE * TILE;
            let bottom = (top + TILE).min(grid_height);
            let (first, last) = task
                .window
                .map_or((0, grid_width), |window| (window.left, window.right));
            let slab = Slab {
                top: task.top,
                bottom: task.bottom,
                left: first,
                right: last,
                row_samples: (last - first) * channels,
            };
            let mut left = first / TILE * TILE;
            while left < last {
                let right = (left + TILE).min(grid_width);
                for frame in &contexts {
                    let source = frame.frame.image;
                    let every = (0, 0, source.width, source.height);
                    if task.window.is_some() {
                        frame.tile_within::<true>(
                            every,
                            top,
                            bottom,
                            left,
                            right,
                            &slab,
                            task.sum,
                            task.weight,
                        );
                    } else {
                        frame.tile_within::<false>(
                            every,
                            top,
                            bottom,
                            left,
                            right,
                            &Slab::UNUSED,
                            task.sum,
                            task.weight,
                        );
                    }
                }
                left = right;
            }
        });
    }

    /// Check that no tile of a drizzle of `frames` misses a drop by looking
    /// only at the source pixels [`BandContext::source_bounds`] finds for
    /// it, over the whole grid and in windows of it.
    fn assert_no_drop_is_pruned(
        options: DrizzleOptions,
        width: usize,
        height: usize,
        channels: usize,
        frames: &[Inputs],
    ) {
        let expected = whole(options, width, height, channels, frames);
        let scale = options.scale as usize;
        let mut unpruned = DrizzleAccumulator::new(options, width, height, channels).unwrap();
        add_unpruned(&mut unpruned, frames);
        expected.assert_holds(unpruned, &format!("{options:?}, every source pixel"));
        for (left, top, right, bottom) in [(1, 1, 66, 34), (63, 40, 130, 97), (20, 64, 21, 65)] {
            let window = OutputWindow {
                left,
                top,
                right: right.min(width * scale),
                bottom: bottom.min(height * scale),
            };
            let mut unpruned =
                DrizzleAccumulator::for_window(options, width, height, channels, window).unwrap();
            add_unpruned(&mut unpruned, frames);
            expected.assert_holds(unpruned, &format!("{options:?}, every source pixel"));
        }
    }

    #[test]
    fn full_source_bounds_add_no_drop() {
        let mut noise = Noise(0x5be0_cd19_137e_2179);
        // Warped frames square to the reference and turned 3 and 45
        // degrees, one at another scale and flipped, and the turned frames
        // again without a warp.
        let (width, height) = PLAIN;
        for channels in [1, 3] {
            let frames = [
                (turned(0.1, 1.0, 1.7, -2.4), true),
                (turned(3.0, 1.0, 6.0, -4.0), true),
                (turned(45.0, 1.0, 70.0, -40.0), true),
                (turned(179.4, 0.97, 128.0, 99.0), true),
                (turned(3.0, 1.0, -5.0, 2.0), false),
                (turned(45.0, 1.0, 60.0, -35.0), false),
            ]
            .map(|(transform, warped)| {
                inputs(
                    width, height, channels, false, transform, warped, 16, &mut noise,
                )
            });
            for scale in 1..=4 {
                for drop_shrink in [None, Some(1.0)] {
                    let options = DrizzleOptions { scale, drop_shrink };
                    assert_no_drop_is_pruned(options, width, height, channels, &frames);
                }
            }
        }
        // Bayer frames, with two more turned 3 and 45 degrees.
        let (width, height) = BAYER;
        let mut frames = bayer_frames(&mut noise);
        frames.extend(
            [
                (turned(3.0, 1.0, 4.0, -6.0), true),
                (turned(45.0, 1.0, 80.0, -45.0), false),
            ]
            .map(|(transform, warped)| {
                inputs(width, height, 3, true, transform, warped, 32, &mut noise)
            }),
        );
        for scale in 1..=4 {
            for drop_shrink in [None, Some(0.55)] {
                let options = DrizzleOptions { scale, drop_shrink };
                assert_no_drop_is_pruned(options, width, height, 3, &frames);
            }
        }
    }

    /// A drop shape's numbers, as bits.
    fn shape_bits(shape: &DropShape) -> ([u64; 6], Option<[u64; 2]>) {
        (
            [
                shape.u.0,
                shape.u.1,
                shape.v.0,
                shape.v.1,
                shape.extent.0,
                shape.extent.1,
            ]
            .map(f64::to_bits),
            shape
                .rectangle
                .map(|(half_width, half_height)| [half_width, half_height].map(f64::to_bits)),
        )
    }

    #[test]
    fn nodes_solved_once_give_the_same_map() {
        let (width, height) = PLAIN;
        let mut noise = Noise(0xcbbb_9d5d_c105_9ed8);
        let point_bits = |point: (f64, f64)| (point.0.to_bits(), point.1.to_bits());
        for (transform, warped) in [
            (turned(0.05, 1.0, 3.7, -2.2), false),
            (turned(23.0, 1.0, 30.0, -20.0), false),
            (turned(0.1, 1.0, 1.7, -2.4), true),
            (turned(-37.0, 1.04, -15.0, 60.0), true),
            (turned(179.4, 0.97, 128.0, 99.0), true),
        ] {
            let frame = inputs(width, height, 1, false, transform, warped, 16, &mut noise);
            let solved = ForwardNodes::solve(&frame.mapping, width, height).unwrap();
            // Half the drop side of a small drop at the reference scale, a
            // full drop at twice it, and a full drop at four times it.
            for half in [0.275, 1.0, 2.0] {
                let shared = ForwardMap::with_shapes(&solved, half);
                let fresh = ForwardMap::new(&frame.mapping, width, height, half).unwrap();
                match (&shared, &fresh) {
                    (
                        ForwardMap::Similarity {
                            cosine,
                            sine,
                            translation,
                            shape,
                        },
                        ForwardMap::Similarity {
                            cosine: fresh_cosine,
                            sine: fresh_sine,
                            translation: fresh_translation,
                            shape: fresh_shape,
                        },
                    ) => {
                        assert!(!warped);
                        assert_eq!(
                            point_bits((*cosine, *sine)),
                            point_bits((*fresh_cosine, *fresh_sine))
                        );
                        assert_eq!(point_bits(*translation), point_bits(*fresh_translation));
                        assert_eq!(shape_bits(shape), shape_bits(fresh_shape));
                    }
                    (
                        ForwardMap::Grid {
                            columns,
                            nodes,
                            shapes,
                        },
                        ForwardMap::Grid {
                            columns: fresh_columns,
                            nodes: fresh_nodes,
                            shapes: fresh_shapes,
                        },
                    ) => {
                        assert!(warped);
                        assert_eq!(columns, fresh_columns);
                        assert_eq!(nodes.len(), columns * (height.div_ceil(GRID_STEP) + 1));
                        assert_eq!(shapes.len(), nodes.len());
                        assert!(
                            nodes.iter().copied().map(point_bits).collect::<Vec<_>>()
                                == fresh_nodes
                                    .iter()
                                    .copied()
                                    .map(point_bits)
                                    .collect::<Vec<_>>()
                        );
                        assert!(
                            shapes.iter().map(shape_bits).collect::<Vec<_>>()
                                == fresh_shapes.iter().map(shape_bits).collect::<Vec<_>>()
                        );
                        // Each node is the warp solved at its own source
                        // position, every sixteenth pixel.
                        let warp = frame.mapping.warp().unwrap();
                        for (index, &node) in nodes.iter().enumerate() {
                            let source_x = (index % columns * GRID_STEP) as f64;
                            let source_y = (index / columns * GRID_STEP) as f64;
                            assert_eq!(
                                point_bits(node),
                                point_bits(invert_warp(warp, transform, source_x, source_y)),
                                "node {index}"
                            );
                        }
                        // The shapes are made for the nodes already solved,
                        // which are shared rather than solved or copied
                        // again.
                        let ForwardNodes::Grid {
                            nodes: solved_nodes,
                            ..
                        } = &solved
                        else {
                            panic!("a warped frame's nodes are a grid");
                        };
                        assert!(Arc::ptr_eq(nodes, solved_nodes));
                    }
                    _ => panic!("one map is a similarity's and the other a warp's"),
                }
                // So every source pixel lands in the same place with the
                // same drop.
                for y in 0..height {
                    for x in 0..width {
                        let (center, shape) = shared.at(x, y);
                        let (fresh_center, fresh_shape) = fresh.at(x, y);
                        assert_eq!(point_bits(center), point_bits(fresh_center));
                        assert_eq!(shape_bits(shape), shape_bits(fresh_shape));
                    }
                }
            }
        }
    }

    #[test]
    fn clipped_area_matches_known_overlaps() {
        let square = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)];
        assert!((clipped_area(&square, 0.0, 0.0) - 1.0).abs() < 1e-12);
        assert!((clipped_area(&square, 0.5, 0.0) - 0.5).abs() < 1e-12);
        assert!((clipped_area(&square, 0.5, 0.5) - 0.25).abs() < 1e-12);
        assert_eq!(clipped_area(&square, 2.0, 0.0), 0.0);
        // A diamond of area 2 centred on a pixel corner covers half of
        // each of the four pixels around it.
        let diamond = [(1.0, 0.0), (2.0, 1.0), (1.0, 2.0), (0.0, 1.0)];
        for (x, y) in [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0)] {
            assert!((clipped_area(&diamond, x, y) - 0.5).abs() < 1e-12);
        }
    }

    #[test]
    fn a_rotated_drop_spreads_its_whole_area() {
        let angle: f64 = 0.4;
        let jacobian = [angle.cos(), -angle.sin(), angle.sin(), angle.cos()];
        let shape = DropShape::new(jacobian, 0.45 * 2.0);
        assert!(shape.rectangle.is_none());
        let center = (10.3, 7.8);
        let (min_x, min_y, max_x, max_y) = shape.bounds(center.0, center.1);
        let mut total = 0.0;
        for y in min_y.floor() as i32..max_y.ceil() as i32 {
            for x in min_x.floor() as i32..max_x.ceil() as i32 {
                total += shape.overlap(center, f64::from(x), f64::from(y));
            }
        }
        assert!((total - 1.8 * 1.8).abs() < 1e-9, "{total}");
        // A nearly straight drop is a rectangle of the same area.
        let shape = DropShape::new([1.0, -0.002, 0.002, 1.0], 0.45);
        let (half_width, half_height) = shape.rectangle.unwrap();
        assert!((4.0 * half_width * half_height - 0.81 * (1.0 + 0.002 * 0.002)).abs() < 1e-12);
    }

    #[test]
    fn warp_inversion_recovers_the_reference_position() {
        let transform = crate::SimilarityTransform {
            scale: 1.0,
            rotation_radians: 0.01,
            translation_x: 3.0,
            translation_y: -2.0,
        };
        // A lens-like warp: the similarity plus a radial term.
        let pairs = (0..20)
            .flat_map(|row| (0..20).map(move |column| (column as f64 * 50.0, row as f64 * 40.0)))
            .map(|(x, y)| {
                let (source_x, source_y) = transform.inverse_apply(x, y);
                let radius = ((x - 500.0).powi(2) + (y - 400.0).powi(2)) * 2.0e-6;
                (
                    (x, y),
                    (
                        source_x + (x - 500.0) * radius,
                        source_y + (y - 400.0) * radius,
                    ),
                )
            })
            .collect::<Vec<_>>();
        let warp = PolynomialWarp::fit(2, 1000, 800, &pairs).unwrap();
        for (x, y) in [(0.0, 0.0), (500.0, 400.0), (999.0, 10.0)] {
            let reference = invert_warp(&warp, transform, x, y);
            let (back_x, back_y) = warp.apply(reference.0, reference.1);
            assert!((back_x - x).abs() < 1e-5 && (back_y - y).abs() < 1e-5);
        }
    }
}
