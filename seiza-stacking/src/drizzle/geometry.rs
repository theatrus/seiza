//! Where a stack's frames sample the reference grid and the weight each
//! drizzle candidate would give each output pixel, from the mappings alone.

use super::memory::{DrizzleEvaluationMemory, GeometrySizes, estimate_geometry};
use super::plan::{DrizzleEvaluationPlan, DrizzleSourceFrame, Plan, overflow};
use super::{
    DrizzleAccumulator, DrizzleFrame, DrizzleOptions, FRAMES_TOGETHER, GRID_STEP, OutputWindow,
    SharedFrame, TILE, accumulate, invert_warp, share_frames,
};
use crate::batch::PackedFates;
use crate::{CancelSignal, Error, LinearImage, ReferenceRegion, Result};
use rayon::prelude::*;
use std::collections::BinaryHeap;

/// Where the frames' pixels fall on the reference grid, and the weight each
/// candidate would give each output pixel, from the mappings alone.
///
/// Reads no pixel and runs no rejection: it takes no loader and no path.
/// Predicted weights are, to the bit, the weight map of a drizzle of constant
/// frames with nothing rejected and no mosaic panel blending, made by the
/// drizzle's own accumulation: for every output pixel, or for a sample of
/// 64-pixel output tiles with its sampling error
/// ([`DrizzleGeometryOptions::sampled_tiles`]). Bad pixels, clipped samples,
/// rejected transients and panel blending lower a real drizzle's weights
/// below these. Nothing here measures sharpness.
///
/// The plan's budget is compared with this call's own need (one pair's sums
/// and weights at a time, a constant image per distinct source shape, one
/// set of fates and the maps).
pub fn analyze_drizzle_geometry(
    plan: &DrizzleEvaluationPlan<'_>,
    options: &DrizzleGeometryOptions<'_>,
) -> Result<DrizzleGeometry> {
    let plan = Plan::for_geometry(plan)?;
    options.validate(&plan)?;
    plan.admit(&memory(&plan, options)?)?;

    let weights = FrameWeights::of(&plan, options);
    let sensors = plan.frames.iter().map(Sensor::of).collect::<Vec<_>>();
    let mut regions = Vec::with_capacity(plan.regions.len());
    for &region in &plan.regions {
        options.check_cancelled()?;
        regions.push(sampling(&plan, options, &weights, &sensors, region));
    }
    // Without a candidate there is no weight to predict, and no frame is
    // built.
    if !plan.candidates.is_empty() {
        with_frames(&plan, &weights, |frames| {
            let scene = Scene {
                plan: &plan,
                options,
                weights: &weights,
                sensors: &sensors,
                frames,
            };
            for geometry in &mut regions {
                for candidate in 0..plan.candidates.len() {
                    let coverage = scene.coverage(candidate, geometry)?;
                    geometry.coverage.push(coverage);
                }
            }
            Ok(())
        })?;
    }
    Ok(DrizzleGeometry {
        reference_width: plan.reference_width,
        reference_height: plan.reference_height,
        channels: plan.channels,
        regions,
    })
}

/// What a geometry analysis takes besides the plan.
#[derive(Clone, Debug, Default)]
pub struct DrizzleGeometryOptions<'a> {
    /// Each frame's weight per reference channel, as
    /// [`crate::BatchStackOptions::frame_weights`] holds them; `None` weighs
    /// every frame 1.
    pub frame_weights: Option<&'a [Vec<f32>]>,
    /// Each frame's stellar FWHM in that frame's own source pixels, `None`
    /// where it was not measured.
    pub fwhm_pixels: Option<&'a [Option<f64>]>,
    /// Each frame's registration residual, RMS in reference pixels, as the
    /// program that registered it reports it; `None` where unknown.
    pub registration_rms_pixels: Option<&'a [Option<f64>]>,
    /// `None` weighs every output pixel of every region. `Some(n)`, `n` at
    /// least 2, weighs `n` of the 64-pixel output tiles each region's window
    /// touches (all of them when there are no more), each exactly, and
    /// reports the sampling error. The tiles are the same on every call. A
    /// sample can miss holes gathered in a few tiles, as along the field's
    /// edge: it then reports fewer of them than there are, down to a
    /// fraction of 0 with an error of 0.
    pub sampled_tiles: Option<usize>,
    /// Checked on the calling thread between batches of frames.
    pub cancel: Option<CancelSignal>,
}

impl DrizzleGeometryOptions<'_> {
    /// Check these options against a plan that passed its own checks.
    fn validate(&self, plan: &Plan<'_>) -> Result<()> {
        let frame_count = plan.frames.len();
        if let Some(weights) = self.frame_weights {
            if weights.len() != frame_count {
                return Err(Error::Stack(format!(
                    "a drizzle geometry analysis has {} frame weights for {frame_count} frames",
                    weights.len()
                )));
            }
            for (index, weights) in weights.iter().enumerate() {
                if weights.len() != plan.channels {
                    return Err(Error::Stack(format!(
                        "frame {index} has {} weights for {} channel(s)",
                        weights.len(),
                        plan.channels
                    )));
                }
                if weights
                    .iter()
                    .any(|weight| !weight.is_finite() || *weight < 0.0)
                {
                    return Err(Error::Stack(format!(
                        "frame {index}'s weights must be finite and not negative"
                    )));
                }
            }
        }
        let measures = [
            ("FWHM", self.fwhm_pixels),
            ("registration RMS", self.registration_rms_pixels),
        ];
        for (name, values) in measures {
            let Some(values) = values else {
                continue;
            };
            if values.len() != frame_count {
                return Err(Error::Stack(format!(
                    "a drizzle geometry analysis has {} {name} values for {frame_count} frames",
                    values.len()
                )));
            }
            for (index, value) in values.iter().enumerate() {
                if value.is_some_and(|value| !value.is_finite() || value <= 0.0) {
                    return Err(Error::Stack(format!(
                        "frame {index}'s {name} must be finite and above 0"
                    )));
                }
            }
        }
        if matches!(self.sampled_tiles, Some(0 | 1)) {
            return Err(Error::Stack(
                "a sampled drizzle geometry analysis needs at least two tiles".into(),
            ));
        }
        Ok(())
    }

    /// [`Error::Cancelled`] once the caller's signal asks the analysis to
    /// stop.
    fn check_cancelled(&self) -> Result<()> {
        if self.cancel.as_ref().is_some_and(CancelSignal::is_cancelled) {
            Err(Error::Cancelled)
        } else {
            Ok(())
        }
    }
}

/// Bins per reference pixel along each axis of a phase histogram: whole,
/// half, third and quarter pixel dithers fall on bin centres.
pub const DRIZZLE_PHASE_BINS: u32 = 12;

/// Sampling and predicted coverage, from geometry alone.
#[derive(Clone, Debug, PartialEq, serde::Serialize)]
pub struct DrizzleGeometry {
    /// The reference grid's width, in reference pixels.
    pub reference_width: usize,
    /// The reference grid's height, in reference pixels.
    pub reference_height: usize,
    /// Output channels: 1, or 3 for colour and Bayer sources (0 red, 1
    /// green, 2 blue).
    pub channels: usize,
    /// One entry per region, in request order; the whole grid when the plan
    /// named none.
    pub regions: Vec<DrizzleRegionGeometry>,
}

/// One region's sampling, and each candidate's predicted coverage of it.
#[derive(Clone, Debug, PartialEq, serde::Serialize)]
pub struct DrizzleRegionGeometry {
    /// The region, in reference pixels.
    pub region: ReferenceRegion,
    /// Frames whose source holds at least one of the region's nine probe
    /// points (its corners, edge middles and centre).
    pub reaching_frames: usize,
    /// One entry per reference channel: where the frames' samples fall.
    pub phases: Vec<DrizzleChannelPhases>,
    /// The reaching frames' stellar FWHM, in reference pixels: each frame's
    /// own times its mapping's local linear scale at the region's centre.
    /// `None` when no reaching frame has one.
    pub fwhm_pixels: Option<DrizzleFrameMeasure>,
    /// The reaching frames' registration RMS, in reference pixels. A
    /// residual of the registration's fit, not the uncertainty of any mapped
    /// pixel. `None` when no reaching frame has one.
    pub registration_rms_pixels: Option<DrizzleFrameMeasure>,
    /// One entry per candidate, in request order: none when the plan names
    /// no candidate.
    pub coverage: Vec<DrizzleCandidateCoverage>,
}

/// Where one channel's samples fall against the reference grid's pixels.
#[derive(Clone, Debug, PartialEq, serde::Serialize)]
pub struct DrizzleChannelPhases {
    /// Reference pixels after which the channel's sampling lattice repeats:
    /// 1, or 2 when any frame is a Bayer source.
    pub period_pixels: u32,
    /// Bins per reference pixel along each axis: [`DRIZZLE_PHASE_BINS`].
    pub bins_per_pixel: u32,
    /// `(period_pixels * bins_per_pixel)` squared fractions, rows of y then
    /// x. Bin `k` along an axis is centred on `k / bins_per_pixel` reference
    /// pixels and covers `[(k - 1/2) / bins_per_pixel, (k + 1/2) /
    /// bins_per_pixel)`, wrapped at the period: a sample on a pixel centre
    /// is in the middle of bin 0. Each is the fraction of the contributing
    /// weight whose sample position falls in the bin, pooled over the nine
    /// probe points; they sum to 1, or are all 0 when nothing contributes.
    pub histogram: Vec<f64>,
    /// The summed frame weights of the samples counted, averaged over the
    /// probe points (a Bayer frame's green counts twice, once per site;
    /// where the period is 2, a frame without a layout counts four times,
    /// once per pixel of the cell).
    pub total_weight: f64,
    /// Frames with a weight above 0 in this channel and a sample at one
    /// probe point or more.
    pub contributing_frames: usize,
    /// Distinct sample positions at each probe point, rows of y then x
    /// (nine entries; 0 where no frame reaches): positions within half a bin
    /// of each other along both axes count as one. Eight frames at
    /// whole-pixel shifts give 1; a two by two half-pixel dither gives 4.
    pub distinct_phases: Vec<u32>,
    /// The smallest of `distinct_phases`: the worst place in the region,
    /// which is what rotation and warps change across it.
    pub distinct_phases_minimum: u32,
}

/// A per-frame measurement over the frames that reach a region and have it.
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize)]
pub struct DrizzleFrameMeasure {
    /// Frames counted.
    pub frames: usize,
    /// The smallest, in reference pixels.
    pub minimum: f64,
    /// The lower median, in reference pixels.
    pub median: f64,
    /// The largest, in reference pixels.
    pub maximum: f64,
}

/// One candidate's predicted coverage of one region.
#[derive(Clone, Debug, PartialEq, serde::Serialize)]
pub struct DrizzleCandidateCoverage {
    /// The candidate as requested.
    pub options: DrizzleOptions,
    /// As [`crate::DrizzleCandidateResult::monochrome_drop_shrink`].
    pub monochrome_drop_shrink: Option<f32>,
    /// As [`crate::DrizzleCandidateResult::bayer_drop_shrink`].
    pub bayer_drop_shrink: Option<f32>,
    /// The 64-pixel output tiles the region's window touches.
    pub total_tiles: usize,
    /// The tiles that were weighed: `total_tiles` when nothing was sampled.
    pub evaluated_tiles: usize,
    /// The region's median FWHM in this candidate's output pixels
    /// (reference pixels times `scale`); `None` with it.
    pub fwhm_output_pixels: Option<f64>,
    /// The region's median registration RMS in output pixels; `None` with it.
    pub registration_rms_output_pixels: Option<f64>,
    /// One entry per reference channel.
    pub channels: Vec<DrizzleChannelCoverage>,
}

/// One channel of a [`DrizzleCandidateCoverage`].
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize)]
pub struct DrizzleChannelCoverage {
    /// Output pixels weighed.
    pub pixels: u64,
    /// The fraction of them with no weight: what a drizzle would leave NaN.
    /// `interior_hole_fraction + boundary_hole_fraction`.
    pub zero_weight_fraction: f64,
    /// Its standard error; 0 when every tile was weighed.
    pub zero_weight_fraction_error: f64,
    /// The fraction with no weight although the centre of the pixel lies on
    /// the sensor of a frame with a weight above 0 in this channel: gaps the
    /// dithers and the drop size left.
    pub interior_hole_fraction: f64,
    /// Its standard error; 0 when every tile was weighed.
    pub interior_hole_fraction_error: f64,
    /// The fraction with no weight where no such frame reaches: the field's
    /// edge.
    pub boundary_hole_fraction: f64,
    /// Its standard error; 0 when every tile was weighed.
    pub boundary_hole_fraction_error: f64,
    /// The median weight over the pixels inside the field: every pixel with
    /// a weight, and every interior hole counted as 0. Boundary holes are
    /// left out. In [`crate::DrizzleResult::weight`]'s unit: drop area in
    /// output pixels times frame weight. `None` when no pixel is inside the
    /// field. A sampled analysis carries no error figure for it.
    pub weight_median: Option<f64>,
    /// The weight a tenth of those pixels lie at or below, interior holes
    /// counted as 0 likewise: 0 when a tenth of the field or more is holes.
    /// `None` with the median.
    pub weight_lower_decile: Option<f64>,
}

/// Each frame's weight per reference channel: the options', or 1.
struct FrameWeights<'a> {
    given: Option<&'a [Vec<f32>]>,
    unit: Vec<f32>,
}

impl<'a> FrameWeights<'a> {
    fn of(plan: &Plan<'_>, options: &DrizzleGeometryOptions<'a>) -> Self {
        Self {
            given: options.frame_weights,
            unit: vec![1.0; plan.channels],
        }
    }

    /// Frame `frame`'s weight in each reference channel.
    fn frame(&self, frame: usize) -> &[f32] {
        match self.given {
            Some(weights) => &weights[frame],
            None => &self.unit,
        }
    }
}

/// A reference position carried to a frame's source.
type ToSource<'a> = Box<dyn Fn(f64, f64) -> (f64, f64) + Send + Sync + 'a>;

/// A frame's sensor as the reference grid sees it: where a reference
/// position falls on the source, and whether the source holds it.
struct Sensor<'a> {
    /// Reference to source, as the drizzle's inverse map carries a point:
    /// the similarity's inverse, or the warp.
    to_source: ToSource<'a>,
    width: f64,
    height: f64,
}

impl<'a> Sensor<'a> {
    fn of(frame: &DrizzleSourceFrame<'a>) -> Self {
        let mapping = frame.mapping;
        let to_source: ToSource<'a> = match mapping.warp() {
            Some(warp) => Box::new(move |x, y| warp.apply(x, y)),
            None => Box::new(mapping.transform().inverse_map()),
        };
        Self {
            to_source,
            width: frame.width as f64,
            height: frame.height as f64,
        }
    }

    /// The source position of reference position `(x, y)`.
    fn at(&self, x: f64, y: f64) -> (f64, f64) {
        (self.to_source)(x, y)
    }

    /// Whether source position `(x, y)` lies on a pixel of the source:
    /// within half a pixel of a pixel's centre.
    fn holds(&self, (x, y): (f64, f64)) -> bool {
        (-0.5..self.width - 0.5).contains(&x) && (-0.5..self.height - 0.5).contains(&y)
    }

    /// Whether the source holds reference position `(x, y)`.
    fn covers(&self, x: f64, y: f64) -> bool {
        self.holds(self.at(x, y))
    }
}

/// The reference position of source position `(x, y)` of `frame`: the
/// similarity's, or under a warp its exact solution. The drizzle solves a
/// warp at nodes 16 source pixels apart and interpolates between them, which
/// differs from this by far less than a phase bin.
fn to_reference(frame: &DrizzleSourceFrame<'_>, x: f64, y: f64) -> (f64, f64) {
    let transform = frame.mapping.transform();
    match frame.mapping.warp() {
        Some(warp) => invert_warp(warp, transform, x, y),
        None => transform.apply(x, y),
    }
}

/// Reference pixels per source pixel of `frame` at reference position
/// `(x, y)`: the similarity's scale, or under a warp the root of the area a
/// source pixel takes there, from the warp's differences over half a
/// reference pixel either way.
fn local_scale(frame: &DrizzleSourceFrame<'_>, sensor: &Sensor<'_>, (x, y): (f64, f64)) -> f64 {
    if frame.mapping.warp().is_none() {
        return frame.mapping.transform().scale;
    }
    let (left, right) = (sensor.at(x - 0.5, y), sensor.at(x + 0.5, y));
    let (above, below) = (sensor.at(x, y - 0.5), sensor.at(x, y + 0.5));
    let along_x = (right.0 - left.0, right.1 - left.1);
    let along_y = (below.0 - above.0, below.1 - above.1);
    let determinant = along_x.0 * along_y.1 - along_y.0 * along_x.1;
    1.0 / determinant.abs().sqrt()
}

/// A region's nine probe points, rows of y then x: its corner pixels'
/// centres, the middles of its edges and its centre.
fn probes(region: ReferenceRegion) -> [(f64, f64); 9] {
    let along = |origin: usize, size: usize, step: usize| {
        origin as f64 + step as f64 * (size - 1) as f64 / 2.0
    };
    std::array::from_fn(|probe| {
        (
            along(region.x, region.width, probe % 3),
            along(region.y, region.height, probe / 3),
        )
    })
}

/// One region's sampling: the frames that reach it, each channel's phases
/// and the seeing summaries, with no candidate's coverage yet.
fn sampling(
    plan: &Plan<'_>,
    options: &DrizzleGeometryOptions<'_>,
    weights: &FrameWeights<'_>,
    sensors: &[Sensor<'_>],
    region: ReferenceRegion,
) -> DrizzleRegionGeometry {
    let probes = probes(region);
    // Where each probe falls on each frame's source, when the source holds
    // it.
    let landings = sensors
        .iter()
        .map(|sensor| {
            probes.map(|(x, y)| {
                let at = sensor.at(x, y);
                sensor.holds(at).then_some(at)
            })
        })
        .collect::<Vec<_>>();
    let reaching = landings
        .iter()
        .map(|landings| landings.iter().any(Option::is_some))
        .collect::<Vec<_>>();
    let period = if plan.frames.iter().any(|frame| frame.layout.is_some()) {
        2
    } else {
        1
    };
    let phases = (0..plan.channels)
        .map(|channel| channel_phases(plan, weights, &landings, channel, period))
        .collect();
    let centre = probes[4];
    let reaching_values = |values: &[Option<f64>]| {
        values
            .iter()
            .enumerate()
            .filter(|&(frame, _)| reaching[frame])
            .filter_map(|(frame, value)| value.map(|value| (frame, value)))
            .collect::<Vec<_>>()
    };
    let fwhm_pixels =
        options.fwhm_pixels.and_then(|values| {
            measure(reaching_values(values).into_iter().map(|(frame, fwhm)| {
                fwhm * local_scale(&plan.frames[frame], &sensors[frame], centre)
            }))
        });
    let registration_rms_pixels = options
        .registration_rms_pixels
        .and_then(|values| measure(reaching_values(values).into_iter().map(|(_, rms)| rms)));
    DrizzleRegionGeometry {
        region,
        reaching_frames: reaching.iter().filter(|&&reaches| reaches).count(),
        phases,
        fwhm_pixels,
        registration_rms_pixels,
        coverage: Vec::new(),
    }
}

/// The count, smallest, lower median and largest of `values`; `None` when
/// there is none. A value that is not finite, as a warp with no area at the
/// region's centre would give, is left out.
fn measure(values: impl Iterator<Item = f64>) -> Option<DrizzleFrameMeasure> {
    let mut values = values.filter(|value| value.is_finite()).collect::<Vec<_>>();
    values.sort_by(f64::total_cmp);
    Some(DrizzleFrameMeasure {
        frames: values.len(),
        minimum: *values.first()?,
        median: values[(values.len() - 1) / 2],
        maximum: *values.last()?,
    })
}

/// The source pixels of `frame` that sample `channel` nearest source
/// position `(x, y)`: the pixel it lies in, or for a Bayer frame the nearest
/// photosite of each place the channel has in the 2 by 2 cell, rows of the
/// cell first, where the source has one.
fn sites(
    frame: &DrizzleSourceFrame<'_>,
    channel: usize,
    (x, y): (f64, f64),
) -> impl Iterator<Item = (f64, f64)> {
    let mut sites = [None; 4];
    match frame.layout {
        // The pixel whose centre is within half a pixel: the nearest whole
        // number, and the upper of two as near.
        None => sites[0] = Some(((x + 0.5).floor(), (y + 0.5).floor())),
        Some(layout) => {
            for (place, site) in sites.iter_mut().enumerate() {
                let (dx, dy) = (place % 2, place / 2);
                if layout.channel_at(dx, dy) != channel {
                    continue;
                }
                let nearest = |at: f64, parity: usize| {
                    let parity = parity as f64;
                    parity + 2.0 * ((at - parity) / 2.0).round()
                };
                *site = Some((nearest(x, dx), nearest(y, dy)));
            }
        }
    }
    let (width, height) = (frame.width as f64, frame.height as f64);
    sites
        .into_iter()
        .flatten()
        .filter(move |&(x, y)| (0.0..width).contains(&x) && (0.0..height).contains(&y))
}

/// Where one channel's samples fall against the reference grid's pixels, at
/// the nine probes whose `landings` on each frame's source are given.
fn channel_phases(
    plan: &Plan<'_>,
    weights: &FrameWeights<'_>,
    landings: &[[Option<(f64, f64)>; 9]],
    channel: usize,
    period: u32,
) -> DrizzleChannelPhases {
    let bins = (period * DRIZZLE_PHASE_BINS) as usize;
    let (period_pixels, bins_per_pixel) = (f64::from(period), f64::from(DRIZZLE_PHASE_BINS));
    // Positions this near along both axes are one phase.
    let near = 0.5 / bins_per_pixel;
    let apart = |a: f64, b: f64| {
        let apart = (a - b).abs();
        apart.min(period_pixels - apart)
    };
    let mut histogram = vec![0.0_f64; bins * bins];
    let mut total = 0.0;
    let mut contributing = vec![false; plan.frames.len()];
    let mut distinct_phases = Vec::with_capacity(9);
    for probe in 0..9 {
        // The first position of each distinct phase seen at this probe.
        let mut phases = Vec::<(f64, f64)>::new();
        for (index, (frame, landings)) in plan.frames.iter().zip(landings).enumerate() {
            let weight = f64::from(weights.frame(index)[channel]);
            let Some(landing) = landings[probe].filter(|_| weight > 0.0) else {
                continue;
            };
            for (x, y) in sites(frame, channel, landing) {
                let position = to_reference(frame, x, y);
                if !position.0.is_finite() || !position.1.is_finite() {
                    continue;
                }
                let within =
                    |position: f64| position - period_pixels * (position / period_pixels).floor();
                let phase = (within(position.0), within(position.1));
                // A frame that samples the channel at every pixel has a
                // sample at each pixel of the cell a Bayer frame's lattice
                // repeats over.
                let images = if frame.layout.is_none() { period } else { 1 };
                for image in 0..images * images {
                    let wrapped = |phase: f64, step: u32| {
                        let phase = phase + f64::from(step);
                        if phase >= period_pixels {
                            phase - period_pixels
                        } else {
                            phase
                        }
                    };
                    let phase = (
                        wrapped(phase.0, image % images),
                        wrapped(phase.1, image / images),
                    );
                    let bin = |phase: f64| (phase * bins_per_pixel + 0.5).floor() as usize % bins;
                    histogram[bin(phase.1) * bins + bin(phase.0)] += weight;
                    total += weight;
                    contributing[index] = true;
                    if !phases.iter().any(|first| {
                        apart(first.0, phase.0) <= near && apart(first.1, phase.1) <= near
                    }) {
                        phases.push(phase);
                    }
                }
            }
        }
        distinct_phases.push(phases.len() as u32);
    }
    if total > 0.0 {
        for bin in &mut histogram {
            *bin /= total;
        }
    }
    DrizzleChannelPhases {
        period_pixels: period,
        bins_per_pixel: DRIZZLE_PHASE_BINS,
        histogram,
        total_weight: total / 9.0,
        contributing_frames: contributing.iter().filter(|&&counted| counted).count(),
        distinct_phases_minimum: distinct_phases.iter().copied().min().unwrap_or(0),
        distinct_phases,
    }
}

/// The distinct shapes of the plan's sources, as width, height and channels
/// in order of first appearance, and each frame's place among them.
fn source_shapes(plan: &Plan<'_>) -> (Vec<(usize, usize, usize)>, Vec<usize>) {
    let mut shapes = Vec::new();
    let places = plan
        .frames
        .iter()
        .enumerate()
        .map(|(index, frame)| {
            let shape = (frame.width, frame.height, plan.source_channels(index));
            shapes
                .iter()
                .position(|&known| known == shape)
                .unwrap_or_else(|| {
                    shapes.push(shape);
                    shapes.len() - 1
                })
        })
        .collect();
    (shapes, places)
}

/// What the analysis plans to hold to predict coverage, as
/// [`estimate_geometry`] counts it: nothing when the plan names no
/// candidate, since the sampling alone is worked out from the mappings.
fn memory(
    plan: &Plan<'_>,
    options: &DrizzleGeometryOptions<'_>,
) -> Result<DrizzleEvaluationMemory> {
    if plan.candidates.is_empty() {
        return Ok(DrizzleEvaluationMemory::default());
    }
    let product = |left: u64, right: u64| left.checked_mul(right).ok_or_else(overflow);
    let source_samples = source_shapes(plan)
        .0
        .into_iter()
        .map(|(width, height, channels)| {
            product(product(width as u64, height as u64)?, channels as u64)
        })
        .collect::<Result<Vec<_>>>()?;
    // A warped frame's forward map has a node every `GRID_STEP` source
    // pixels, and one past the last.
    let map_nodes = plan
        .frames
        .iter()
        .filter(|frame| frame.mapping.warp().is_some())
        .map(|frame| {
            let along = |pixels: usize| pixels.div_ceil(GRID_STEP) as u64 + 1;
            product(along(frame.width), along(frame.height))
        })
        .collect::<Result<Vec<_>>>()?;
    let mut weighed_pixels = 0;
    for candidate in plan.candidates {
        for &region in &plan.regions {
            let weighing = Weighing::of(candidate.scale, region, options.sampled_tiles);
            weighed_pixels = weighed_pixels.max(weighing.pixels());
        }
    }
    let channels = plan.channels as u64;
    estimate_geometry(&GeometrySizes {
        reference_samples: product(
            product(plan.reference_width as u64, plan.reference_height as u64)?,
            channels,
        )?,
        channels,
        source_samples: &source_samples,
        map_nodes: &map_nodes,
        weighed_pixels,
    })
}

/// Run `run` on the plan's frames as a drizzle takes them, each a frame of
/// ones no sample of which was rejected: one image of ones per distinct
/// source shape and one set of fates, shared by every frame, each frame's
/// own mapping, normalization and weights, and no mosaic panel. A drop's
/// weight does not depend on the value it carries, so neither the ones nor
/// the normalization show in the weights.
///
/// Every frame's forward map is solved once here, for every candidate and
/// region, and held until `run` returns.
fn with_frames<T>(
    plan: &Plan<'_>,
    weights: &FrameWeights<'_>,
    run: impl FnOnce(&[SharedFrame<'_>]) -> Result<T>,
) -> Result<T> {
    let reference = (plan.reference_width, plan.reference_height, plan.channels);
    let (shapes, places) = source_shapes(plan);
    let ones = shapes
        .into_iter()
        .map(|(width, height, channels)| {
            LinearImage::new(
                width,
                height,
                channels,
                vec![1.0; width * height * channels],
            )
        })
        .collect::<Result<Vec<_>>>()?;
    // `Integrated` rather than `Missing`, which would send every lookup of
    // a Bayer frame through its eight neighbours.
    let fates = PackedFates::integrated(reference.0 * reference.1 * reference.2);
    let frames = plan
        .frames
        .iter()
        .enumerate()
        .map(|(index, frame)| DrizzleFrame {
            image: &ones[places[index]],
            layout: frame.layout,
            mapping: frame.mapping,
            normalization: frame.mapping.normalization(),
            fates: &fates,
            weight: weights.frame(index),
            panel: None,
        })
        .collect::<Vec<_>>();
    run(&share_frames(&frames, reference)?)
}

/// The seed of the hash the sampled tiles are chosen by.
const TILE_SEED: u64 = 0x5EED_D812_2E0A_0001;

/// The first output of a SplitMix64 generator seeded with `seed`.
fn splitmix64(seed: u64) -> u64 {
    let mut mixed = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    mixed = (mixed ^ (mixed >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    mixed = (mixed ^ (mixed >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    mixed ^ (mixed >> 31)
}

/// The key a tile of the output grid's lattice is sampled by, from its row
/// and column among the grid's tiles: the tiles with the smallest keys are
/// taken, a fixed pseudo-random sample without replacement.
fn tile_key(row: usize, column: usize) -> u64 {
    splitmix64(TILE_SEED ^ ((row as u64) << 32 | column as u64))
}

/// The part of a region's window one candidate's weights are worked out
/// for.
struct Weighing {
    /// The region's window on the candidate's output grid.
    window: OutputWindow,
    /// The tiles of the output grid's lattice the window touches.
    total_tiles: usize,
    /// The sampled tiles, each cut to the window, rows of tiles first;
    /// `None` when every pixel of the window is weighed.
    tiles: Option<Vec<OutputWindow>>,
}

impl Weighing {
    /// What is weighed of `region` at `scale` output pixels a reference
    /// pixel, with `sampled_tiles` of its tiles or all of it.
    fn of(scale: u32, region: ReferenceRegion, sampled_tiles: Option<usize>) -> Self {
        let scale = scale as usize;
        let window = OutputWindow {
            left: region.x * scale,
            top: region.y * scale,
            right: (region.x + region.width) * scale,
            bottom: (region.y + region.height) * scale,
        };
        let rows = window.top / TILE..window.bottom.div_ceil(TILE);
        let columns = window.left / TILE..window.right.div_ceil(TILE);
        let total_tiles = rows.len() * columns.len();
        let tiles = sampled_tiles.map(|count| {
            // The `count` smallest keys, the largest of them on top.
            let mut chosen = BinaryHeap::new();
            for row in rows {
                for column in columns.clone() {
                    let tile = (tile_key(row, column), row, column);
                    if chosen.len() < count {
                        chosen.push(tile);
                    } else if chosen.peek().is_some_and(|largest| tile < *largest) {
                        chosen.pop();
                        chosen.push(tile);
                    }
                }
            }
            let mut chosen = chosen.into_vec();
            chosen.sort_unstable_by_key(|&(_, row, column)| (row, column));
            chosen
                .into_iter()
                .map(|(_, row, column)| OutputWindow {
                    left: (column * TILE).max(window.left),
                    top: (row * TILE).max(window.top),
                    right: ((column + 1) * TILE).min(window.right),
                    bottom: ((row + 1) * TILE).min(window.bottom),
                })
                .collect()
        });
        Self {
            window,
            total_tiles,
            tiles,
        }
    }

    /// The output pixels weighed.
    fn pixels(&self) -> u64 {
        let pixels = |window: &OutputWindow| window.width() as u64 * window.height() as u64;
        match &self.tiles {
            Some(tiles) => tiles.iter().map(pixels).sum(),
            None => pixels(&self.window),
        }
    }

    /// The tiles weighed.
    fn evaluated_tiles(&self) -> usize {
        self.tiles.as_ref().map_or(self.total_tiles, Vec::len)
    }
}

/// What predicting a candidate's coverage works from.
struct Scene<'a> {
    plan: &'a Plan<'a>,
    options: &'a DrizzleGeometryOptions<'a>,
    weights: &'a FrameWeights<'a>,
    sensors: &'a [Sensor<'a>],
    /// The plan's frames as a drizzle takes them, from [`with_frames`].
    frames: &'a [SharedFrame<'a>],
}

impl Scene<'_> {
    /// The weights `settings` gives what `weighing` names of `region`: one
    /// drizzle's sums over the whole window, or one over each sampled tile,
    /// fed every frame by the drizzle's own accumulation. A sample's weight
    /// is therefore the weight it has in a drizzle of the whole grid, to the
    /// bit.
    fn weigh(
        &self,
        settings: DrizzleOptions,
        region: ReferenceRegion,
        weighing: &Weighing,
    ) -> Result<Vec<DrizzleAccumulator>> {
        let plan = self.plan;
        let (width, height, channels) =
            (plan.reference_width, plan.reference_height, plan.channels);
        let mut parts = match &weighing.tiles {
            None => vec![DrizzleAccumulator::for_region(
                settings, width, height, channels, region,
            )?],
            Some(tiles) => tiles
                .iter()
                .map(|&tile| {
                    DrizzleAccumulator::for_window(settings, width, height, channels, tile)
                })
                .collect::<Result<Vec<_>>>()?,
        };
        for frames in self.frames.chunks(FRAMES_TOGETHER) {
            self.options.check_cancelled()?;
            accumulate(&mut parts.iter_mut().collect::<Vec<_>>(), frames)?;
        }
        Ok(parts)
    }

    /// Candidate `candidate`'s predicted coverage of the region `geometry`
    /// describes.
    fn coverage(
        &self,
        candidate: usize,
        geometry: &DrizzleRegionGeometry,
    ) -> Result<DrizzleCandidateCoverage> {
        let plan = self.plan;
        let settings = plan.candidates[candidate];
        let weighing = Weighing::of(settings.scale, geometry.region, self.options.sampled_tiles);
        let parts = self.weigh(settings, geometry.region, &weighing)?;
        let scale = f64::from(settings.scale);
        // Without a sample the one part is the whole window: every tile.
        let tiles = if weighing.tiles.is_some() {
            weighing.total_tiles
        } else {
            parts.len()
        };
        let mut weights = Vec::new();
        let channels = (0..plan.channels)
            .map(|channel| {
                // The frames that give this channel a weight: where none of
                // their sensors reaches, a pixel without weight is the
                // field's edge.
                let sensors = self
                    .sensors
                    .iter()
                    .enumerate()
                    .filter(|&(frame, _)| self.weights.frame(frame)[channel] > 0.0)
                    .map(|(_, sensor)| sensor)
                    .collect::<Vec<_>>();
                channel_coverage(&parts, tiles, channel, scale, &sensors, &mut weights)
            })
            .collect();
        let in_output_pixels =
            |measure: Option<DrizzleFrameMeasure>| measure.map(|measure| measure.median * scale);
        Ok(DrizzleCandidateCoverage {
            options: settings,
            monochrome_drop_shrink: plan.drop_shrinks[candidate].monochrome,
            bayer_drop_shrink: plan.drop_shrinks[candidate].bayer,
            total_tiles: weighing.total_tiles,
            evaluated_tiles: weighing.evaluated_tiles(),
            fwhm_output_pixels: in_output_pixels(geometry.fwhm_pixels),
            registration_rms_output_pixels: in_output_pixels(geometry.registration_rms_pixels),
            channels,
        })
    }
}

/// The pixels of `part` without weight in `channel`, as those inside the
/// field and those at its edge: a pixel is inside when its centre lies on
/// one of `sensors`, the frames with a weight in the channel.
fn holes(
    part: &DrizzleAccumulator,
    channel: usize,
    scale: f64,
    sensors: &[&Sensor<'_>],
) -> (u64, u64) {
    let window = part.window;
    // An output pixel's centre on the reference grid, whose pixel `k` the
    // output pixels `scale * k` to `scale * (k + 1)` lie over.
    let on_reference = |output: usize| (output as f64 + 0.5) / scale - 0.5;
    part.weight
        .par_chunks(window.width() * part.channels)
        .enumerate()
        .map(|(row, weights)| {
            let y = on_reference(window.top + row);
            let (mut interior, mut boundary) = (0, 0);
            // The frame that covered the last hole most likely covers the
            // next.
            let mut last = 0;
            for (column, weights) in weights.chunks_exact(part.channels).enumerate() {
                if weights[channel] > 0.0 {
                    continue;
                }
                let x = on_reference(window.left + column);
                let covering = (0..sensors.len())
                    .map(|step| (last + step) % sensors.len())
                    .find(|&sensor| sensors[sensor].covers(x, y));
                match covering {
                    Some(sensor) => {
                        last = sensor;
                        interior += 1;
                    }
                    None => boundary += 1,
                }
            }
            (interior, boundary)
        })
        .reduce(
            || (0, 0),
            |left, right| (left.0 + right.0, left.1 + right.1),
        )
}

/// One channel's coverage over `parts`, which are `parts.len()` of `tiles`
/// tiles, or all that is weighed when `tiles` is their number. `weights` is
/// scratch space.
fn channel_coverage(
    parts: &[DrizzleAccumulator],
    tiles: usize,
    channel: usize,
    scale: f64,
    sensors: &[&Sensor<'_>],
    weights: &mut Vec<f32>,
) -> DrizzleChannelCoverage {
    // Room for every pixel weighed, which is what the estimate counts.
    weights.clear();
    let weighed = |part: &DrizzleAccumulator| part.window.width() * part.window.height();
    weights.reserve_exact(parts.iter().map(weighed).sum());
    let (mut interior, mut boundary, mut every) = (Vec::new(), Vec::new(), Vec::new());
    for part in parts {
        let pixels = weighed(part) as u64;
        let (inside, edge) = holes(part, channel, scale, sensors);
        interior.push((inside, pixels));
        boundary.push((edge, pixels));
        every.push((inside + edge, pixels));
        weights.extend(
            part.weight
                .iter()
                .skip(channel)
                .step_by(part.channels)
                .copied()
                .filter(|&weight| weight > 0.0),
        );
    }
    let (interior_hole_fraction, interior_hole_fraction_error) = ratio(&interior, tiles);
    let (boundary_hole_fraction, boundary_hole_fraction_error) = ratio(&boundary, tiles);
    let (_, zero_weight_fraction_error) = ratio(&every, tiles);
    // The field's pixels: those with a weight, and the holes inside it as
    // zeros.
    let inside = interior.iter().map(|&(holes, _)| holes).sum();
    let quantiles = quantiles(weights, inside);
    DrizzleChannelCoverage {
        pixels: every.iter().map(|&(_, pixels)| pixels).sum(),
        zero_weight_fraction: interior_hole_fraction + boundary_hole_fraction,
        zero_weight_fraction_error,
        interior_hole_fraction,
        interior_hole_fraction_error,
        boundary_hole_fraction,
        boundary_hole_fraction_error,
        weight_median: quantiles.map(|(median, _)| median),
        weight_lower_decile: quantiles.map(|(_, decile)| decile),
    }
}

/// The fraction of pixels counted in `counts`, each a sampled tile's count
/// beside its pixels, and the fraction's standard error when the tiles are
/// a sample of `tiles`: that of a ratio of totals from a sample drawn
/// without replacement, in which a tile counts by how far its count lies
/// from the fraction of its own pixels. The error is 0 when every tile was
/// counted.
fn ratio(counts: &[(u64, u64)], tiles: usize) -> (f64, f64) {
    let counted: u64 = counts.iter().map(|&(count, _)| count).sum();
    let pixels: u64 = counts.iter().map(|&(_, pixels)| pixels).sum();
    let fraction = counted as f64 / pixels as f64;
    let sampled = counts.len();
    if sampled >= tiles || sampled < 2 {
        return (fraction, 0.0);
    }
    let squares: f64 = counts
        .iter()
        .map(|&(count, pixels)| (count as f64 - fraction * pixels as f64).powi(2))
        .sum();
    let (sampled, tiles) = (sampled as f64, tiles as f64);
    let error = ((1.0 - sampled / tiles) * sampled / (sampled - 1.0) * squares).sqrt();
    (fraction, error / pixels as f64)
}

/// The median and the lower decile of `weights`, every one above 0, and
/// `zeros` zeros beside them, by nearest rank: of `n` values in ascending
/// order, the one at place `ceil(n / 2)` and the one at place
/// `ceil(n / 10)`, counting from 1. `None` when there is no value. `weights`
/// is left in another order.
fn quantiles(weights: &mut [f32], zeros: u64) -> Option<(f64, f64)> {
    let count = weights.len() as u64 + zeros;
    if count == 0 {
        return None;
    }
    // The zeros come first; the decile is never past the median, so it is
    // found among the weights the median's selection left below it.
    let mut below = weights.len();
    let mut at_rank = |rank: u64| {
        if rank <= zeros {
            return 0.0;
        }
        let place = (rank - zeros - 1) as usize;
        let (_, weight, _) = weights[..below].select_nth_unstable_by(place, f32::total_cmp);
        below = place + 1;
        f64::from(*weight)
    };
    let median = at_rank(count.div_ceil(2));
    let decile = at_rank(count.div_ceil(10));
    Some((median, decile))
}

/// The weight map a drizzle of constant frames would give candidate
/// `candidate` of the plan over `region`: the window's samples, a row after
/// another.
#[cfg(test)]
pub(crate) fn predicted_weights(
    plan: &DrizzleEvaluationPlan<'_>,
    options: &DrizzleGeometryOptions<'_>,
    candidate: usize,
    region: ReferenceRegion,
) -> Result<Vec<f32>> {
    let plan = Plan::for_geometry(plan)?;
    options.validate(&plan)?;
    let weights = FrameWeights::of(&plan, options);
    with_frames(&plan, &weights, |frames| {
        let scene = Scene {
            plan: &plan,
            options,
            weights: &weights,
            sensors: &[],
            frames,
        };
        let settings = plan.candidates[candidate];
        let mut parts = scene.weigh(
            settings,
            region,
            &Weighing::of(settings.scale, region, None),
        )?;
        Ok(parts.remove(0).weight)
    })
}

#[cfg(test)]
mod tests {
    use super::super::plan::tests::{RGGB, mapping, warped};
    use super::*;
    use crate::{
        BatchStackOptions, BayerLayout, DrizzleSource, DrizzleUnsupported, MasterRejectionOptions,
        NormalizationMap, RegisteredFrameMapping, SimilarityTransform,
    };

    fn mappings() -> Vec<RegisteredFrameMapping> {
        (0..3)
            .map(|frame| mapping(40, 30, 3, (0.5 * frame as f64, 0.25)))
            .collect()
    }

    fn frames_of(mappings: &[RegisteredFrameMapping]) -> Vec<DrizzleSourceFrame<'_>> {
        mappings
            .iter()
            .map(|mapping| DrizzleSourceFrame {
                mapping,
                width: 40,
                height: 30,
                layout: None,
            })
            .collect()
    }

    /// The message a geometry analysis of three colour frames is refused
    /// with under `options`.
    fn refusal(options: &DrizzleGeometryOptions<'_>) -> String {
        let mappings = mappings();
        let frames = frames_of(&mappings);
        let plan = DrizzleEvaluationPlan {
            frames: &frames,
            candidates: &[],
            regions: &[],
            memory_budget_bytes: None,
        };
        match analyze_drizzle_geometry(&plan, options) {
            Err(Error::Stack(message)) => message,
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn frame_weights_must_match_the_frames_and_channels() {
        let weights = vec![vec![1.0, 1.0, 1.0]; 2];
        assert_eq!(
            refusal(&DrizzleGeometryOptions {
                frame_weights: Some(&weights),
                ..Default::default()
            }),
            "a drizzle geometry analysis has 2 frame weights for 3 frames"
        );
        let mut weights = vec![vec![1.0, 1.0, 1.0]; 3];
        weights[1] = vec![1.0];
        assert_eq!(
            refusal(&DrizzleGeometryOptions {
                frame_weights: Some(&weights),
                ..Default::default()
            }),
            "frame 1 has 1 weights for 3 channel(s)"
        );
        for bad in [-0.5, f32::NAN, f32::INFINITY] {
            let mut weights = vec![vec![1.0, 1.0, 1.0]; 3];
            weights[2][1] = bad;
            assert_eq!(
                refusal(&DrizzleGeometryOptions {
                    frame_weights: Some(&weights),
                    ..Default::default()
                }),
                "frame 2's weights must be finite and not negative"
            );
        }
    }

    #[test]
    fn seeing_measures_must_match_the_frames_and_be_positive() {
        let short = [Some(2.5), None];
        assert_eq!(
            refusal(&DrizzleGeometryOptions {
                fwhm_pixels: Some(&short),
                ..Default::default()
            }),
            "a drizzle geometry analysis has 2 FWHM values for 3 frames"
        );
        assert_eq!(
            refusal(&DrizzleGeometryOptions {
                registration_rms_pixels: Some(&short),
                ..Default::default()
            }),
            "a drizzle geometry analysis has 2 registration RMS values for 3 frames"
        );
        for bad in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            let values = [Some(2.5), None, Some(bad)];
            assert_eq!(
                refusal(&DrizzleGeometryOptions {
                    fwhm_pixels: Some(&values),
                    ..Default::default()
                }),
                "frame 2's FWHM must be finite and above 0"
            );
            assert_eq!(
                refusal(&DrizzleGeometryOptions {
                    registration_rms_pixels: Some(&values),
                    ..Default::default()
                }),
                "frame 2's registration RMS must be finite and above 0"
            );
        }
    }

    #[test]
    fn a_sample_needs_two_tiles() {
        for tiles in [0, 1] {
            assert_eq!(
                refusal(&DrizzleGeometryOptions {
                    sampled_tiles: Some(tiles),
                    ..Default::default()
                }),
                "a sampled drizzle geometry analysis needs at least two tiles"
            );
        }
    }

    #[test]
    fn the_plan_is_checked_before_the_options() {
        let mappings = mappings();
        let mut sited = mappings[0].clone();
        sited.set_channel_sites(Some(crate::registration::ChannelSites([
            (-0.25, -0.25),
            (0.0, 0.0),
            (0.25, 0.25),
        ])));
        let mut frames = frames_of(&mappings);
        frames[0].mapping = &sited;
        let candidates = [DrizzleOptions {
            scale: 9,
            drop_shrink: None,
        }];
        let options = DrizzleGeometryOptions {
            sampled_tiles: Some(0),
            ..Default::default()
        };
        let plan = DrizzleEvaluationPlan {
            frames: &frames,
            candidates: &[],
            regions: &[],
            memory_budget_bytes: None,
        };
        assert!(matches!(
            analyze_drizzle_geometry(&plan, &options),
            Err(Error::DrizzleUnsupported(
                DrizzleUnsupported::ChannelSites { frame: 0 }
            ))
        ));
        let frames = frames_of(&mappings);
        let plan = DrizzleEvaluationPlan {
            frames: &frames,
            candidates: &candidates,
            regions: &[],
            memory_budget_bytes: None,
        };
        assert!(matches!(
            analyze_drizzle_geometry(&plan, &options),
            Err(Error::Stack(message)) if message == "candidate 0: drizzle scale must be 1 to 4"
        ));
        let plan = DrizzleEvaluationPlan {
            frames: &[],
            candidates: &[],
            regions: &[],
            memory_budget_bytes: None,
        };
        assert!(matches!(
            analyze_drizzle_geometry(&plan, &options),
            Err(Error::Stack(message)) if message == "a drizzle evaluation needs at least one frame"
        ));
    }

    /// Frames of one size for an analysis.
    struct Set {
        mappings: Vec<RegisteredFrameMapping>,
        /// Each source's width and height.
        size: (usize, usize),
        layout: Option<BayerLayout>,
    }

    impl Set {
        /// Monochrome frames the size of their `reference`, each moved by
        /// its entry of `shifts`.
        fn mono(reference: (usize, usize), shifts: &[(f64, f64)]) -> Self {
            Self {
                mappings: shifts
                    .iter()
                    .map(|&shift| mapping(reference.0, reference.1, 1, shift))
                    .collect(),
                size: reference,
                layout: None,
            }
        }

        /// RGGB mosaics the size of their `reference`, each moved by its
        /// entry of `shifts`.
        fn bayer(reference: (usize, usize), shifts: &[(f64, f64)]) -> Self {
            Self {
                mappings: shifts
                    .iter()
                    .map(|&shift| mapping(reference.0, reference.1, 3, shift))
                    .collect(),
                size: reference,
                layout: Some(RGGB),
            }
        }

        fn frames(&self) -> Vec<DrizzleSourceFrame<'_>> {
            self.mappings
                .iter()
                .map(|mapping| DrizzleSourceFrame {
                    mapping,
                    width: self.size.0,
                    height: self.size.1,
                    layout: self.layout,
                })
                .collect()
        }

        fn analyze(
            &self,
            candidates: &[DrizzleOptions],
            regions: &[ReferenceRegion],
            options: &DrizzleGeometryOptions<'_>,
        ) -> DrizzleGeometry {
            let plan = DrizzleEvaluationPlan {
                frames: &self.frames(),
                candidates,
                regions,
                memory_budget_bytes: None,
            };
            analyze_drizzle_geometry(&plan, options).unwrap()
        }

        /// The weights of a drizzle of these frames, every one of ones,
        /// with nothing rejected: the single call's, over the whole grid.
        fn drizzled(&self, candidate: DrizzleOptions, weights: Option<&[Vec<f32>]>) -> LinearImage {
            let first = &self.mappings[0];
            let (width, height) = (first.reference_width(), first.reference_height());
            let channels = first.normalization().channels();
            let ones = |width: usize, height: usize, channels: usize| {
                LinearImage::new(
                    width,
                    height,
                    channels,
                    vec![1.0; width * height * channels],
                )
                .unwrap()
            };
            let registered = ones(width, height, channels);
            let source = ones(
                self.size.0,
                self.size.1,
                if self.layout.is_some() { 1 } else { channels },
            );
            let options = BatchStackOptions {
                rejection: MasterRejectionOptions {
                    low_sigma: 1.0e9,
                    high_sigma: 1.0e9,
                },
                frame_weights: weights.map(<[_]>::to_vec),
                ..Default::default()
            };
            let (_, drizzle) = crate::integrate_and_drizzle_registered_frames_banded(
                self.mappings.len(),
                &options,
                &candidate,
                |_| Ok(registered.clone()),
                |index| {
                    Ok(DrizzleSource {
                        image: source.clone(),
                        layout: self.layout,
                        mapping: self.mappings[index].clone(),
                    })
                },
                |_, _, _| {},
            )
            .unwrap();
            assert_eq!(drizzle.weight.channels, channels);
            drizzle.weight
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

    fn scaled(scale: u32, drop_shrink: Option<f32>) -> DrizzleOptions {
        DrizzleOptions { scale, drop_shrink }
    }

    /// A mapping onto a `width` by `height` reference of `channels`
    /// channels under `transform`.
    fn placed(
        width: usize,
        height: usize,
        channels: usize,
        transform: SimilarityTransform,
    ) -> RegisteredFrameMapping {
        let reference = LinearImage::new(
            width,
            height,
            channels,
            vec![0.0; width * height * channels],
        )
        .unwrap();
        RegisteredFrameMapping::new(
            width,
            height,
            transform,
            NormalizationMap::identity(&reference),
        )
        .unwrap()
    }

    /// A turn by `radians` about `centre`.
    fn turned(radians: f64, centre: (f64, f64), shift: (f64, f64)) -> SimilarityTransform {
        let (sine, cosine) = radians.sin_cos();
        SimilarityTransform {
            scale: 1.0,
            rotation_radians: radians,
            translation_x: centre.0 - (cosine * centre.0 - sine * centre.1) + shift.0,
            translation_y: centre.1 - (sine * centre.0 + cosine * centre.1) + shift.1,
        }
    }

    /// A histogram of `bins` bins along each axis with `fractions` at
    /// their (x, y) bins and 0 elsewhere.
    fn histogram(bins: usize, fractions: &[((usize, usize), f64)]) -> Vec<f64> {
        let mut histogram = vec![0.0; bins * bins];
        for &((x, y), fraction) in fractions {
            histogram[y * bins + x] = fraction;
        }
        histogram
    }

    /// The samples of `window` of `image`, a row after another.
    fn cropped(image: &LinearImage, window: OutputWindow) -> Vec<f32> {
        (window.top..window.bottom)
            .flat_map(|y| {
                let row = (y * image.width + window.left) * image.channels;
                image.data[row..row + window.width() * image.channels]
                    .iter()
                    .copied()
            })
            .collect()
    }

    fn bits(samples: &[f32]) -> Vec<u32> {
        samples.iter().map(|sample| sample.to_bits()).collect()
    }

    #[test]
    fn whole_pixel_shifts_share_one_phase() {
        let shifts = [
            (0.0, 0.0),
            (1.0, 0.0),
            (2.0, -1.0),
            (-3.0, 2.0),
            (5.0, 5.0),
            (0.0, -4.0),
            (-2.0, -2.0),
            (3.0, 1.0),
        ];
        let geometry = Set::mono((40, 30), &shifts).analyze(
            &[],
            &[region(10, 10, 20, 10)],
            &Default::default(),
        );
        assert_eq!(
            (
                geometry.reference_width,
                geometry.reference_height,
                geometry.channels
            ),
            (40, 30, 1)
        );
        let sampling = &geometry.regions[0];
        assert_eq!(sampling.region, region(10, 10, 20, 10));
        assert_eq!(sampling.reaching_frames, 8);
        // Every frame reaches every probe, and every pixel of every frame
        // lies on a reference pixel's centre.
        assert_eq!(
            sampling.phases,
            [DrizzleChannelPhases {
                period_pixels: 1,
                bins_per_pixel: 12,
                histogram: histogram(12, &[((0, 0), 1.0)]),
                total_weight: 8.0,
                contributing_frames: 8,
                distinct_phases: vec![1; 9],
                distinct_phases_minimum: 1,
            }]
        );
    }

    #[test]
    fn the_probes_are_the_corners_the_edge_middles_and_the_centre() {
        assert_eq!(
            probes(region(10, 20, 5, 4)),
            [
                (10.0, 20.0),
                (12.0, 20.0),
                (14.0, 20.0),
                (10.0, 21.5),
                (12.0, 21.5),
                (14.0, 21.5),
                (10.0, 23.0),
                (12.0, 23.0),
                (14.0, 23.0),
            ]
        );
        assert_eq!(probes(region(7, 3, 1, 1)), [(7.0, 3.0); 9]);

        // Over the whole 40 by 30 grid the probes' columns are 0, 19.5 and
        // 39. A frame a pixel to the right has no pixel at column 0, so it
        // reaches six probes where the unmoved frame reaches nine.
        let geometry =
            Set::mono((40, 30), &[(0.0, 0.0), (1.0, 0.0)]).analyze(&[], &[], &Default::default());
        let sampling = &geometry.regions[0];
        assert_eq!(sampling.region, region(0, 0, 40, 30));
        assert_eq!(sampling.reaching_frames, 2);
        assert_eq!(sampling.phases[0].total_weight, 15.0 / 9.0);
        assert_eq!(sampling.phases[0].distinct_phases, [1; 9]);

        // Frames five and six pixels to the right reach no probe of the
        // left edge.
        let geometry =
            Set::mono((40, 30), &[(5.0, 0.0), (6.0, 0.0)]).analyze(&[], &[], &Default::default());
        let phases = &geometry.regions[0].phases[0];
        assert_eq!(phases.distinct_phases, [0, 1, 1, 0, 1, 1, 0, 1, 1]);
        assert_eq!(phases.distinct_phases_minimum, 0);
        assert_eq!(phases.total_weight, 12.0 / 9.0);
        assert_eq!(phases.contributing_frames, 2);

        // A frame that reaches no probe at all.
        let geometry =
            Set::mono((40, 30), &[(0.0, 0.0), (100.0, 0.0)]).analyze(&[], &[], &Default::default());
        assert_eq!(geometry.regions[0].reaching_frames, 1);
        assert_eq!(geometry.regions[0].phases[0].contributing_frames, 1);
    }

    #[test]
    fn a_half_pixel_dither_has_four_phases_in_known_bins() {
        let shifts = [(0.0, 0.0), (0.5, 0.0), (0.0, 0.5), (0.5, 0.5)];
        for region in [region(8, 6, 21, 15), region(8, 6, 20, 14)] {
            let geometry =
                Set::mono((40, 30), &shifts).analyze(&[], &[region], &Default::default());
            assert_eq!(
                geometry.regions[0].phases,
                [DrizzleChannelPhases {
                    period_pixels: 1,
                    bins_per_pixel: 12,
                    histogram: histogram(
                        12,
                        &[
                            ((0, 0), 0.25),
                            ((6, 0), 0.25),
                            ((0, 6), 0.25),
                            ((6, 6), 0.25)
                        ]
                    ),
                    total_weight: 4.0,
                    contributing_frames: 4,
                    distinct_phases: vec![4; 9],
                    distinct_phases_minimum: 4,
                }]
            );
        }
    }

    #[test]
    fn a_shift_on_a_bin_s_edge_is_in_the_bin_above() {
        // Bin `k` covers `[(k - 1/2) / 12, (k + 1/2) / 12)`: its lower edge
        // is its own, and the last bin's upper edge is bin 0's.
        let cases = [
            (0.0, 0),
            (0.125, 2),
            (0.25, 3),
            (1.0 / 3.0, 4),
            (0.375, 5),
            (0.5, 6),
            (0.625, 8),
            (0.875, 11),
            (-0.125, 11),
            (0.9375, 11),
            (0.96875, 0),
            (-0.03125, 0),
            (7.125, 2),
        ];
        for (shift, bin) in cases {
            let geometry = Set::mono((40, 30), &[(shift, 0.0)]).analyze(
                &[],
                &[region(12, 10, 9, 9)],
                &Default::default(),
            );
            assert_eq!(
                geometry.regions[0].phases[0].histogram,
                histogram(12, &[((bin, 0), 1.0)]),
                "a shift of {shift}"
            );
        }
        // Rows of y, then x.
        let geometry = Set::mono((40, 30), &[(0.125, 0.375)]).analyze(
            &[],
            &[region(12, 10, 9, 9)],
            &Default::default(),
        );
        let phases = &geometry.regions[0].phases[0];
        assert_eq!(phases.histogram, histogram(12, &[((2, 5), 1.0)]));
        assert_eq!(phases.histogram[5 * 12 + 2], 1.0);
    }

    #[test]
    fn frames_a_twelfth_of_a_pixel_apart_are_distinct_and_nearer_ones_are_not() {
        let distinct = |shifts: &[(f64, f64)]| {
            Set::mono((40, 30), shifts)
                .analyze(&[], &[region(12, 10, 9, 9)], &Default::default())
                .regions[0]
                .phases[0]
                .distinct_phases_minimum
        };
        // Half a bin is a twenty-fourth of a pixel.
        assert_eq!(distinct(&[(0.0, 0.0), (0.03125, 0.0)]), 1);
        assert_eq!(distinct(&[(0.0, 0.0), (0.03125, 0.03125)]), 1);
        assert_eq!(distinct(&[(0.0, 0.0), (0.0625, 0.0)]), 2);
        assert_eq!(distinct(&[(0.0, 0.0), (0.0, 0.0625)]), 2);
        // The distance wraps at the pixel.
        assert_eq!(distinct(&[(0.0, 0.0), (0.96875, 0.0)]), 1);
        assert_eq!(distinct(&[(0.0, 0.0), (0.9375, 0.0)]), 2);
        // A frame joins the first phase it is near, in frame order.
        assert_eq!(distinct(&[(0.0, 0.0), (0.03125, 0.0), (0.0625, 0.0)]), 2);
        assert_eq!(distinct(&[(0.03125, 0.0), (0.0, 0.0), (0.0625, 0.0)]), 1);
    }

    #[test]
    fn a_mosaic_at_even_whole_shifts_leaves_each_colour_its_own_sites() {
        let set = Set::bayer((32, 32), &[(0.0, 0.0), (2.0, 0.0), (0.0, 2.0), (-2.0, 2.0)]);
        let candidates = [scaled(2, None), scaled(2, Some(0.6))];
        let geometry = set.analyze(&candidates, &[region(8, 8, 16, 16)], &Default::default());
        let sampling = &geometry.regions[0];
        assert_eq!(geometry.channels, 3);
        assert_eq!(sampling.reaching_frames, 4);

        // The lattice repeats every two pixels: red sits on the cell's first
        // pixel, green on the two beside it, blue on the last, in every
        // frame.
        let phases =
            |fractions: &[((usize, usize), f64)], total_weight: f64| DrizzleChannelPhases {
                period_pixels: 2,
                bins_per_pixel: 12,
                histogram: histogram(24, fractions),
                total_weight,
                contributing_frames: 4,
                distinct_phases: vec![fractions.len() as u32; 9],
                distinct_phases_minimum: fractions.len() as u32,
            };
        assert_eq!(
            sampling.phases,
            [
                phases(&[((0, 0), 1.0)], 4.0),
                phases(&[((12, 0), 0.5), ((0, 12), 0.5)], 8.0),
                phases(&[((12, 12), 1.0)], 4.0),
            ]
        );

        // At twice the scale a drop of a pixel or less stays on the four
        // output pixels of its own reference pixel. The region's 16 by 16
        // reference pixels are 1,024 output pixels: red reaches the 256 of
        // its 64 sites and leaves 768, green leaves 512 and blue 768, every
        // one of them inside the field.
        assert_eq!(sampling.coverage.len(), 2);
        for (coverage, candidate) in sampling.coverage.iter().zip(candidates) {
            assert_eq!(coverage.options, candidate);
            assert_eq!(coverage.monochrome_drop_shrink, None);
            assert_eq!(
                coverage.bayer_drop_shrink,
                Some(candidate.drop_shrink.unwrap_or(1.0))
            );
            assert_eq!((coverage.total_tiles, coverage.evaluated_tiles), (1, 1));
            let holes = [768.0 / 1024.0, 512.0 / 1024.0, 768.0 / 1024.0];
            for (channel, holes) in coverage.channels.iter().zip(holes) {
                assert_eq!(
                    *channel,
                    DrizzleChannelCoverage {
                        pixels: 1024,
                        zero_weight_fraction: holes,
                        zero_weight_fraction_error: 0.0,
                        interior_hole_fraction: holes,
                        interior_hole_fraction_error: 0.0,
                        boundary_hole_fraction: 0.0,
                        boundary_hole_fraction_error: 0.0,
                        // Half the field or more is holes.
                        weight_median: Some(0.0),
                        weight_lower_decile: Some(0.0),
                    }
                );
            }
        }
        // Where a full drop lands, each of the four frames gives the output
        // pixel its whole area.
        let plan = DrizzleEvaluationPlan {
            frames: &set.frames(),
            candidates: &candidates,
            regions: &[],
            memory_budget_bytes: None,
        };
        let weights =
            predicted_weights(&plan, &Default::default(), 0, region(8, 8, 16, 16)).unwrap();
        assert_eq!(weights.len(), 1024 * 3);
        assert_eq!(
            &weights[..12],
            [4.0, 0.0, 0.0, 4.0, 0.0, 0.0, 0.0, 4.0, 0.0, 0.0, 4.0, 0.0]
        );
    }

    #[test]
    fn a_frame_without_a_layout_samples_every_pixel_of_a_mosaic_s_cell() {
        // A colour frame beside a mosaic, both unmoved, on a three-channel
        // grid.
        let mappings = [
            mapping(32, 32, 3, (0.0, 0.0)),
            mapping(32, 32, 3, (0.0, 0.0)),
        ];
        let frames = [
            DrizzleSourceFrame {
                mapping: &mappings[0],
                width: 32,
                height: 32,
                layout: Some(RGGB),
            },
            DrizzleSourceFrame {
                mapping: &mappings[1],
                width: 32,
                height: 32,
                layout: None,
            },
        ];
        let plan = DrizzleEvaluationPlan {
            frames: &frames,
            candidates: &[scaled(1, None)],
            regions: &[region(8, 8, 16, 16)],
            memory_budget_bytes: None,
        };
        let geometry = analyze_drizzle_geometry(&plan, &Default::default()).unwrap();
        let sampling = &geometry.regions[0];
        // Red: the mosaic's one site and the colour frame's four pixels of
        // the cell, one of which is the mosaic's.
        let red = &sampling.phases[0];
        assert_eq!(red.period_pixels, 2);
        assert_eq!(
            red.histogram,
            histogram(
                24,
                &[
                    ((0, 0), 0.4),
                    ((12, 0), 0.2),
                    ((0, 12), 0.2),
                    ((12, 12), 0.2)
                ]
            )
        );
        assert_eq!(red.total_weight, 5.0);
        assert_eq!(red.contributing_frames, 2);
        assert_eq!(red.distinct_phases, [4; 9]);
        let green = &sampling.phases[1];
        assert_eq!(green.total_weight, 6.0);
        assert_eq!(green.distinct_phases, [4; 9]);
        let coverage = &sampling.coverage[0];
        assert_eq!(coverage.monochrome_drop_shrink, Some(0.9));
        assert_eq!(coverage.bayer_drop_shrink, Some(1.0));
        assert!(
            coverage
                .channels
                .iter()
                .all(|channel| channel.zero_weight_fraction == 0.0)
        );
    }

    #[test]
    fn a_turned_frame_s_phase_changes_across_a_region() {
        // The second frame is turned by a hundredth of a radian about the
        // region's centre, (50, 50): there its pixels lie on the first
        // frame's, and 40 pixels away along both axes they lie 0.4 of a
        // pixel off.
        let set = Set {
            mappings: vec![
                placed(101, 101, 1, SimilarityTransform::IDENTITY),
                placed(101, 101, 1, turned(0.01, (50.0, 50.0), (0.0, 0.0))),
            ],
            size: (101, 101),
            layout: None,
        };
        let geometry = set.analyze(&[], &[region(10, 10, 81, 81)], &Default::default());
        let sampling = &geometry.regions[0];
        assert_eq!(sampling.reaching_frames, 2);
        let phases = &sampling.phases[0];
        assert_eq!(phases.distinct_phases[4], 1);
        assert_eq!(phases.distinct_phases, [2, 2, 2, 2, 1, 2, 2, 2, 2]);
        assert_eq!(phases.distinct_phases_minimum, 1);
        assert_eq!(phases.total_weight, 2.0);
        // The unmoved frame at all nine probes and the turned one at the
        // centre are on bin 0. At the corner (10, 10) the turned frame's
        // pixel (10, 10) lies at (10.402, 9.602): bins 5 and 7.
        assert!((phases.histogram[0] - 10.0 / 18.0).abs() < 1.0e-12);
        assert!((phases.histogram[7 * 12 + 5] - 1.0 / 18.0).abs() < 1.0e-12);
        assert!((phases.histogram.iter().sum::<f64>() - 1.0).abs() < 1.0e-12);
    }

    #[test]
    fn frame_weights_weigh_the_histogram_and_the_prediction() {
        let set = Set::mono((40, 30), &[(0.0, 0.0), (0.5, 0.0)]);
        let weighted = |weights: &[Vec<f32>]| {
            let options = DrizzleGeometryOptions {
                frame_weights: Some(weights),
                ..Default::default()
            };
            set.analyze(&[], &[region(8, 6, 21, 15)], &options)
        };
        let geometry = weighted(&[vec![1.0], vec![3.0]]);
        assert_eq!(
            geometry.regions[0].phases,
            [DrizzleChannelPhases {
                period_pixels: 1,
                bins_per_pixel: 12,
                histogram: histogram(12, &[((0, 0), 0.25), ((6, 0), 0.75)]),
                total_weight: 4.0,
                contributing_frames: 2,
                distinct_phases: vec![2; 9],
                distinct_phases_minimum: 2,
            }]
        );
        // A frame without weight reaches the region and contributes
        // nothing.
        let geometry = weighted(&[vec![1.0], vec![0.0]]);
        assert_eq!(geometry.regions[0].reaching_frames, 2);
        assert_eq!(
            geometry.regions[0].phases,
            [DrizzleChannelPhases {
                period_pixels: 1,
                bins_per_pixel: 12,
                histogram: histogram(12, &[((0, 0), 1.0)]),
                total_weight: 1.0,
                contributing_frames: 1,
                distinct_phases: vec![1; 9],
                distinct_phases_minimum: 1,
            }]
        );
        let geometry = weighted(&[vec![0.0], vec![0.0]]);
        assert_eq!(geometry.regions[0].reaching_frames, 2);
        assert_eq!(
            geometry.regions[0].phases,
            [DrizzleChannelPhases {
                period_pixels: 1,
                bins_per_pixel: 12,
                histogram: vec![0.0; 144],
                total_weight: 0.0,
                contributing_frames: 0,
                distinct_phases: vec![0; 9],
                distinct_phases_minimum: 0,
            }]
        );

        // Full drops of frames a whole pixel apart at the reference scale:
        // each output pixel takes each frame's weight. The second frame, a
        // pixel to the right, has nothing for column 0.
        let set = Set::mono((40, 30), &[(0.0, 0.0), (1.0, 0.0)]);
        let regions = [region(0, 5, 10, 10), region(10, 5, 10, 10)];
        let predicted = |weights: &[Vec<f32>]| {
            let options = DrizzleGeometryOptions {
                frame_weights: Some(weights),
                ..Default::default()
            };
            let geometry = set.analyze(&[scaled(1, Some(1.0))], &regions, &options);
            [0, 1].map(|region| geometry.regions[region].coverage[0].channels[0])
        };
        let covered = |median: f64, decile: f64| DrizzleChannelCoverage {
            pixels: 100,
            zero_weight_fraction: 0.0,
            zero_weight_fraction_error: 0.0,
            interior_hole_fraction: 0.0,
            interior_hole_fraction_error: 0.0,
            boundary_hole_fraction: 0.0,
            boundary_hole_fraction_error: 0.0,
            weight_median: Some(median),
            weight_lower_decile: Some(decile),
        };
        // Ten of the first region's hundred pixels have the first frame
        // alone.
        assert_eq!(
            predicted(&[vec![1.0], vec![3.0]]),
            [covered(4.0, 1.0), covered(4.0, 4.0)]
        );
        assert_eq!(
            predicted(&[vec![2.5], vec![0.0]]),
            [covered(2.5, 2.5), covered(2.5, 2.5)]
        );
        // With no weight for the first frame, column 0 has none, and no
        // frame with a weight reaches it: the field's edge.
        assert_eq!(
            predicted(&[vec![0.0], vec![3.0]]),
            [
                DrizzleChannelCoverage {
                    zero_weight_fraction: 0.1,
                    boundary_hole_fraction: 0.1,
                    ..covered(3.0, 3.0)
                },
                covered(3.0, 3.0)
            ]
        );
    }

    #[test]
    fn without_a_candidate_only_the_sampling_is_reported() {
        let set = Set::mono((40, 30), &[(0.0, 0.0), (0.5, 0.25)]);
        let regions = [region(0, 0, 40, 30), region(5, 5, 8, 8)];
        // Nothing is held to predict coverage, so no budget is too small.
        let plan = DrizzleEvaluationPlan {
            frames: &set.frames(),
            candidates: &[],
            regions: &regions,
            memory_budget_bytes: Some(0),
        };
        let options = DrizzleGeometryOptions {
            sampled_tiles: Some(2),
            ..Default::default()
        };
        let geometry = analyze_drizzle_geometry(&plan, &options).unwrap();
        assert_eq!(geometry.regions.len(), 2);
        for (sampling, region) in geometry.regions.iter().zip(regions) {
            assert_eq!(sampling.region, region);
            assert!(sampling.coverage.is_empty());
            assert_eq!(sampling.phases.len(), 1);
            assert_eq!(sampling.phases[0].distinct_phases_minimum, 2);
            assert_eq!(
                (sampling.fwhm_pixels, sampling.registration_rms_pixels),
                (None, None)
            );
        }
        let checked = Plan::for_geometry(&plan).unwrap();
        assert_eq!(
            memory(&checked, &options).unwrap(),
            DrizzleEvaluationMemory::default()
        );
    }

    /// A fixture's name, frames and each frame's weights.
    type Fixture = (&'static str, Set, Option<Vec<Vec<f32>>>);

    /// The fixtures the predicted weights are held to a drizzle on.
    fn fixtures() -> Vec<Fixture> {
        let shifts = [
            (0.0, 0.0),
            (2.3, -1.6),
            (-3.1, 2.7),
            (4.6, 1.2),
            (-1.8, -3.9),
        ];
        let (width, height) = (80, 56);
        let centre = ((width - 1) as f64 / 2.0, (height - 1) as f64 / 2.0);
        let turns = [0.0, 0.03, -0.05, 0.016, -0.021];
        let turned_mappings = |channels: usize| {
            shifts
                .iter()
                .zip(turns)
                .map(|(&shift, turn)| placed(width, height, channels, turned(turn, centre, shift)))
                .collect::<Vec<_>>()
        };
        let mut scaled_mappings = turned_mappings(1);
        scaled_mappings.push(placed(
            width,
            height,
            1,
            SimilarityTransform {
                scale: 1.25,
                rotation_radians: 0.0,
                translation_x: -3.4,
                translation_y: -2.2,
            },
        ));
        let mut bent = Set::mono((width, height), &shifts);
        bent.mappings = bent.mappings.iter().map(warped).collect();
        bent.mappings.push(mapping(width, height, 1, (1.5, 0.5)));
        let mut bent_mosaic = Set::bayer((width, height), &shifts);
        bent_mosaic.mappings[1] = warped(&bent_mosaic.mappings[1]);
        vec![
            ("shifted", Set::mono((width, height), &shifts), None),
            (
                "shifted and weighted",
                Set::mono((width, height), &shifts),
                Some(vec![vec![1.0], vec![0.5], vec![2.0], vec![1.5], vec![0.25]]),
            ),
            (
                "turned",
                Set {
                    mappings: scaled_mappings,
                    size: (width, height),
                    layout: None,
                },
                None,
            ),
            ("warped", bent, None),
            (
                "colour",
                Set {
                    mappings: turned_mappings(3),
                    size: (width, height),
                    layout: None,
                },
                Some(vec![
                    vec![1.0, 0.5, 2.0],
                    vec![0.5, 1.0, 1.0],
                    vec![2.0, 2.0, 0.75],
                    vec![1.0, 1.0, 1.0],
                    vec![0.25, 3.0, 1.5],
                ]),
            ),
            ("mosaic", Set::bayer((width, height), &shifts), None),
            (
                "mosaic, turned, warped and weighted",
                bent_mosaic,
                Some(vec![
                    vec![1.0, 0.5, 2.0],
                    vec![0.5, 1.0, 1.0],
                    vec![2.0, 2.0, 0.75],
                    vec![1.0, 1.0, 1.0],
                    vec![0.25, 3.0, 1.5],
                ]),
            ),
        ]
    }

    /// The settings the fixtures are drizzled at.
    fn settings() -> [DrizzleOptions; 6] {
        [
            scaled(1, None),
            scaled(1, Some(0.6)),
            scaled(2, Some(0.6)),
            scaled(2, Some(0.85)),
            scaled(3, Some(1.0)),
            scaled(4, None),
        ]
    }

    /// The window of `region` on a grid `scale` times the reference's.
    fn window_of(region: ReferenceRegion, scale: u32) -> OutputWindow {
        let scale = scale as usize;
        OutputWindow {
            left: region.x * scale,
            top: region.y * scale,
            right: (region.x + region.width) * scale,
            bottom: (region.y + region.height) * scale,
        }
    }

    #[test]
    fn predicted_weights_are_a_constant_field_drizzle_s_weights() {
        let regions = [
            region(0, 0, 80, 56),
            region(7, 5, 41, 23),
            region(64, 40, 16, 16),
            region(33, 17, 1, 1),
        ];
        for (name, set, weights) in fixtures() {
            let frames = set.frames();
            let candidates = settings();
            let plan = DrizzleEvaluationPlan {
                frames: &frames,
                candidates: &candidates,
                regions: &[],
                memory_budget_bytes: None,
            };
            let options = DrizzleGeometryOptions {
                frame_weights: weights.as_deref(),
                ..Default::default()
            };
            for (index, candidate) in candidates.into_iter().enumerate() {
                let drizzled = set.drizzled(candidate, weights.as_deref());
                assert!(
                    drizzled.data.iter().any(|&weight| weight > 0.0),
                    "{name}, {candidate:?}"
                );
                for region in regions {
                    let predicted = predicted_weights(&plan, &options, index, region).unwrap();
                    assert!(
                        bits(&predicted)
                            == bits(&cropped(&drizzled, window_of(region, candidate.scale))),
                        "{name}, {candidate:?}, {region:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn predicted_weights_are_an_evaluation_s_weights_of_frames_of_ones() {
        // Whole and half pixel shifts. The last six frames lie a dozen
        // pixels to the left, so only the first two reach the reference's
        // last twelve columns.
        let shifts = [
            (0.0, 0.0),
            (0.5, 0.5),
            (-12.0, 0.0),
            (-11.5, 0.0),
            (-12.0, 0.5),
            (-11.5, 0.5),
            (-13.0, 1.0),
            (-12.5, -1.5),
        ];
        let (width, height) = (96, 80);
        let candidates = [1, 2]
            .into_iter()
            .flat_map(|scale| [0.6, 0.85, 1.0].map(|drop_shrink| scaled(scale, Some(drop_shrink))))
            .collect::<Vec<_>>();
        // Stars, sky, the thin edge, a region across a tile's edge at twice
        // the scale, and the whole grid.
        let regions = [
            region(20, 12, 24, 18),
            region(50, 50, 24, 20),
            region(84, 20, 12, 40),
            region(27, 3, 11, 9),
            region(0, 0, width, height),
        ];
        let sets = [
            ("mono", Set::mono((width, height), &shifts)),
            ("mosaic", Set::bayer((width, height), &shifts)),
        ];
        for (name, set) in sets {
            let frames = set.frames();
            let plan = DrizzleEvaluationPlan {
                frames: &frames,
                candidates: &candidates,
                regions: &regions,
                memory_budget_bytes: None,
            };
            // One evaluation of frames of ones with nothing rejected, every
            // candidate over every region.
            let channels = set.mappings[0].normalization().channels();
            let ones = |channels: usize| {
                LinearImage::new(
                    width,
                    height,
                    channels,
                    vec![1.0; width * height * channels],
                )
                .unwrap()
            };
            let registered = ones(channels);
            let source = ones(if set.layout.is_some() { 1 } else { channels });
            let stack = BatchStackOptions {
                rejection: MasterRejectionOptions {
                    low_sigma: 1.0e9,
                    high_sigma: 1.0e9,
                },
                ..Default::default()
            };
            let evaluation = crate::evaluate_drizzle_candidates(
                &plan,
                &stack,
                |_| Ok(registered.clone()),
                |index| {
                    Ok(DrizzleSource {
                        image: source.clone(),
                        layout: set.layout,
                        mapping: set.mappings[index].clone(),
                    })
                },
                |_, _, _| {},
            )
            .unwrap();
            let options = DrizzleGeometryOptions::default();
            for (candidate, settings) in candidates.iter().enumerate() {
                for (place, &region) in regions.iter().enumerate() {
                    let drizzled = &evaluation.result(candidate, place).unwrap().weight;
                    assert_eq!(drizzled.channels, channels);
                    assert!(
                        drizzled.data.iter().any(|&weight| weight > 0.0),
                        "{name}, {settings:?}, {region:?}"
                    );
                    let predicted = predicted_weights(&plan, &options, candidate, region).unwrap();
                    assert!(
                        bits(&predicted) == bits(&drizzled.data),
                        "{name}, {settings:?}, {region:?}"
                    );
                }
            }
        }
    }

    /// The weights of each sampled tile of `region` for candidate
    /// `candidate` of `plan`, beside the tile's window.
    fn sampled_weights(
        plan: &DrizzleEvaluationPlan<'_>,
        options: &DrizzleGeometryOptions<'_>,
        candidate: usize,
        region: ReferenceRegion,
    ) -> Vec<(OutputWindow, Vec<f32>)> {
        let plan = Plan::for_geometry(plan).unwrap();
        let weights = FrameWeights::of(&plan, options);
        with_frames(&plan, &weights, |frames| {
            let scene = Scene {
                plan: &plan,
                options,
                weights: &weights,
                sensors: &[],
                frames,
            };
            let settings = plan.candidates[candidate];
            let weighing = Weighing::of(settings.scale, region, options.sampled_tiles);
            let parts = scene.weigh(settings, region, &weighing)?;
            Ok(parts
                .into_iter()
                .map(|part| (part.window, part.weight))
                .collect())
        })
        .unwrap()
    }

    #[test]
    fn sampled_tiles_hold_the_exact_weights() {
        let regions = [region(0, 0, 80, 56), region(7, 5, 41, 23)];
        for (name, set, weights) in fixtures() {
            let frames = set.frames();
            let candidates = settings();
            let channels = set.mappings[0].normalization().channels();
            let plan = DrizzleEvaluationPlan {
                frames: &frames,
                candidates: &candidates,
                regions: &[],
                memory_budget_bytes: None,
            };
            for (index, candidate) in candidates.into_iter().enumerate() {
                let exact_options = DrizzleGeometryOptions {
                    frame_weights: weights.as_deref(),
                    ..Default::default()
                };
                let whole = region(0, 0, 80, 56);
                let exact = LinearImage::new(
                    80 * candidate.scale as usize,
                    56 * candidate.scale as usize,
                    channels,
                    predicted_weights(&plan, &exact_options, index, whole).unwrap(),
                )
                .unwrap();
                for region in regions {
                    for tiles in [2, 3, usize::MAX] {
                        let options = DrizzleGeometryOptions {
                            sampled_tiles: Some(tiles),
                            ..exact_options.clone()
                        };
                        let sampled = sampled_weights(&plan, &options, index, region);
                        let weighing = Weighing::of(candidate.scale, region, Some(tiles));
                        assert_eq!(sampled.len(), tiles.min(weighing.total_tiles));
                        for (tile, weights) in sampled {
                            assert!(
                                bits(&weights) == bits(&cropped(&exact, tile)),
                                "{name}, {candidate:?}, {region:?}, {tile:?}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn the_sampled_tiles_are_those_with_the_smallest_keys() {
        // SplitMix64's first outputs for seeds 0, 1 and 1234567.
        assert_eq!(splitmix64(0), 0xE220_A839_7B1D_CDAF);
        assert_eq!(splitmix64(1), 0x910A_2DEC_8902_5CC1);
        assert_eq!(splitmix64(1_234_567), 0x599E_D017_FB08_FC85);
        assert_eq!(tile_key(0, 0), 0x4FAB_B47D_7F7B_CF95);
        assert_eq!(tile_key(3, 5), 0xB365_F8A9_3713_16B9);

        let tile = |left, top, right, bottom| OutputWindow {
            left,
            top,
            right,
            bottom,
        };
        // A 200 by 100 grid at twice the scale: seven columns of four rows
        // of tiles, the last column 16 pixels wide and the last row 8 high.
        let weighing = Weighing::of(2, region(0, 0, 200, 100), Some(5));
        assert_eq!(weighing.window, tile(0, 0, 400, 200));
        assert_eq!((weighing.total_tiles, weighing.evaluated_tiles()), (28, 5));
        // Tiles (row 0, column 2), (1, 3), (1, 5), (2, 2) and (2, 6).
        assert_eq!(
            weighing.tiles.as_deref(),
            Some(
                &[
                    tile(128, 0, 192, 64),
                    tile(192, 64, 256, 128),
                    tile(320, 64, 384, 128),
                    tile(128, 128, 192, 192),
                    tile(384, 128, 400, 192),
                ][..]
            )
        );
        assert_eq!(weighing.pixels(), 4 * 4096 + 16 * 64);

        // A region whose window starts and ends inside tiles, at three
        // times the scale: columns 1 to 6 of rows 1 to 3 of the grid's
        // tiles, each cut to the window.
        let inner = region(40, 30, 100, 50);
        let weighing = Weighing::of(3, inner, Some(4));
        assert_eq!(weighing.window, tile(120, 90, 420, 240));
        assert_eq!((weighing.total_tiles, weighing.evaluated_tiles()), (18, 4));
        // Tiles (1, 3), (1, 5), (2, 2) and (2, 6).
        assert_eq!(
            weighing.tiles.as_deref(),
            Some(
                &[
                    tile(192, 90, 256, 128),
                    tile(320, 90, 384, 128),
                    tile(128, 128, 192, 192),
                    tile(384, 128, 420, 192),
                ][..]
            )
        );
        assert_eq!(weighing.pixels(), 2 * 64 * 38 + 64 * 64 + 36 * 64);

        // More tiles than there are takes them all, each once; no sample
        // weighs the window in one piece.
        let every = Weighing::of(3, inner, Some(100));
        assert_eq!((every.total_tiles, every.evaluated_tiles()), (18, 18));
        assert_eq!(every.pixels(), 300 * 150);
        let tiles = every.tiles.unwrap();
        assert_eq!(tiles[0], tile(120, 90, 128, 128));
        assert_eq!(tiles[17], tile(384, 192, 420, 240));
        assert!(
            tiles
                .windows(2)
                .all(|pair| { (pair[0].top, pair[0].left) < (pair[1].top, pair[1].left) })
        );
        let exact = Weighing::of(3, inner, None);
        assert_eq!(exact.tiles, None);
        assert_eq!((exact.total_tiles, exact.evaluated_tiles()), (18, 18));
        assert_eq!(exact.pixels(), 300 * 150);
    }

    #[test]
    fn a_fraction_s_error_is_that_of_a_ratio_of_totals() {
        // Two of four tiles: 10 of 100 pixels and 30 of 50. The fraction is
        // 40 / 150. The tiles lie 10 - 26.667 and 30 - 13.333 from it,
        // 16.667 either way: the error is
        // sqrt((1 - 2/4) * 2/1 * 2 * 16.667^2) / 150.
        let (fraction, error) = ratio(&[(10, 100), (30, 50)], 4);
        assert_eq!(fraction, 40.0 / 150.0);
        assert!((error - (5000.0_f64 / 9.0).sqrt() / 150.0).abs() < 1.0e-15);
        assert!((error - 0.157_134_840).abs() < 1.0e-9);
        // Tiles of one fraction have no error, whatever their sizes.
        assert_eq!(ratio(&[(10, 100), (5, 50), (1, 10)], 9), (0.1, 0.0));
        // Every tile counted is the answer.
        assert_eq!(ratio(&[(10, 100), (30, 50)], 2), (40.0 / 150.0, 0.0));
        assert_eq!(ratio(&[(7, 100)], 1), (0.07, 0.0));
        // Three of ten tiles of 64 pixels, with 0, 32 and 64 counted: the
        // fraction is a half, and the error
        // sqrt((1 - 3/10) * 3/2 * 2 * 32^2) / 192.
        let (fraction, error) = ratio(&[(0, 64), (32, 64), (64, 64)], 10);
        assert_eq!(fraction, 0.5);
        assert!((error - (0.7_f64 * 1.5 * 2048.0).sqrt() / 192.0).abs() < 1.0e-15);
    }

    #[test]
    fn quantiles_are_nearest_ranks_with_the_holes_as_zeros() {
        let of = |weights: &[f32], zeros: u64| quantiles(&mut weights.to_vec(), zeros);
        assert_eq!(of(&[], 0), None);
        assert_eq!(of(&[], 3), Some((0.0, 0.0)));
        assert_eq!(of(&[7.0], 0), Some((7.0, 7.0)));
        // Of five values the third and the first.
        assert_eq!(of(&[5.0, 1.0, 4.0, 2.0, 3.0], 0), Some((3.0, 1.0)));
        // Of ten the fifth and the first; of nine the fifth and the first.
        assert_eq!(of(&[5.0, 1.0, 4.0, 2.0, 3.0], 5), Some((0.0, 0.0)));
        assert_eq!(of(&[5.0, 1.0, 4.0, 2.0, 3.0], 4), Some((1.0, 0.0)));
        // Of twenty the tenth and the second; of twenty-one the eleventh
        // and the third.
        let twenty = (1..=20).rev().map(|value| value as f32).collect::<Vec<_>>();
        assert_eq!(of(&twenty, 0), Some((10.0, 2.0)));
        assert_eq!(of(&twenty[1..], 1), Some((9.0, 1.0)));
        assert_eq!(of(&twenty, 1), Some((10.0, 2.0)));
        assert_eq!(of(&twenty, 2), Some((9.0, 1.0)));
        assert_eq!(of(&twenty, 3), Some((9.0, 0.0)));
    }

    #[test]
    fn holes_inside_the_field_are_told_from_its_edge() {
        // One frame's drops of 0.3 pixels at three times the scale are 0.9
        // output pixels wide, inside the middle one of the nine output
        // pixels of each reference pixel: eight in nine are holes on the
        // sensor.
        let geometry = Set::mono((40, 30), &[(0.0, 0.0)]).analyze(
            &[scaled(3, Some(0.3))],
            &[region(10, 10, 10, 10)],
            &Default::default(),
        );
        let coverage = geometry.regions[0].coverage[0].channels[0];
        assert_eq!(
            coverage,
            DrizzleChannelCoverage {
                pixels: 900,
                zero_weight_fraction: 800.0 / 900.0,
                zero_weight_fraction_error: 0.0,
                interior_hole_fraction: 800.0 / 900.0,
                interior_hole_fraction_error: 0.0,
                boundary_hole_fraction: 0.0,
                boundary_hole_fraction_error: 0.0,
                weight_median: Some(0.0),
                weight_lower_decile: Some(0.0),
            }
        );

        // Two frames two pixels to the right leave the region's first two
        // of ten columns with no frame: the field's edge, which the
        // quantiles leave out.
        let geometry = Set::mono((40, 30), &[(2.0, 0.0), (2.0, 0.0)]).analyze(
            &[scaled(1, Some(1.0))],
            &[region(0, 5, 10, 10)],
            &Default::default(),
        );
        assert_eq!(
            geometry.regions[0].coverage[0].channels[0],
            DrizzleChannelCoverage {
                pixels: 100,
                zero_weight_fraction: 0.2,
                zero_weight_fraction_error: 0.0,
                interior_hole_fraction: 0.0,
                interior_hole_fraction_error: 0.0,
                boundary_hole_fraction: 0.2,
                boundary_hole_fraction_error: 0.0,
                weight_median: Some(2.0),
                weight_lower_decile: Some(2.0),
            }
        );

        // The same drops at three times the scale, a region over the edge:
        // of 900 output pixels 180 lie past the frames, and of the other
        // 720 the 80 middle ones are covered.
        let geometry = Set::mono((40, 30), &[(2.0, 0.0), (2.0, 0.0)]).analyze(
            &[scaled(3, Some(0.3))],
            &[region(0, 5, 10, 10)],
            &Default::default(),
        );
        let coverage = geometry.regions[0].coverage[0].channels[0];
        assert_eq!(coverage.pixels, 900);
        assert_eq!(coverage.boundary_hole_fraction, 180.0 / 900.0);
        assert_eq!(coverage.interior_hole_fraction, 640.0 / 900.0);
        assert_eq!(
            coverage.zero_weight_fraction,
            coverage.interior_hole_fraction + coverage.boundary_hole_fraction
        );
        assert_eq!(coverage.weight_lower_decile, Some(0.0));
    }

    #[test]
    fn weight_quantiles_count_interior_holes_and_not_the_edge() {
        // Mosaics at (0, 0), a pixel right and a pixel down, drizzled with
        // full drops at the reference scale. Red reaches every pixel but
        // those of odd column and odd row; blue every pixel but those of
        // even column and even row; green reaches the pixels whose column
        // and row are both even or both odd twice and the others once.
        let set = Set::bayer((32, 32), &[(0.0, 0.0), (1.0, 0.0), (0.0, 1.0)]);
        // Columns 8 to 12 of rows 8 and 9: ten pixels, two of them red's
        // holes and three of them blue's.
        let geometry = set.analyze(
            &[scaled(1, None)],
            &[region(8, 8, 5, 2)],
            &Default::default(),
        );
        let covered = |holes: f64, median: f64, decile: f64| DrizzleChannelCoverage {
            pixels: 10,
            zero_weight_fraction: holes,
            zero_weight_fraction_error: 0.0,
            interior_hole_fraction: holes,
            interior_hole_fraction_error: 0.0,
            boundary_hole_fraction: 0.0,
            boundary_hole_fraction_error: 0.0,
            weight_median: Some(median),
            weight_lower_decile: Some(decile),
        };
        assert_eq!(
            geometry.regions[0].coverage[0].channels,
            [
                // Two zeros and eight ones: the first of ten is a hole, the
                // fifth is not.
                covered(0.2, 1.0, 0.0),
                // Five ones and five twos.
                covered(0.0, 1.0, 1.0),
                covered(0.3, 1.0, 0.0),
            ]
        );
    }

    #[test]
    fn a_sample_s_fractions_carry_the_error_of_its_tiles() {
        // One 64 by 64 frame on a 256 by 64 grid, over columns 128 to 191:
        // the third of the grid's four tiles at the reference scale. Two
        // tiles are sampled, the first and the third: one all edge, one all
        // covered.
        let mappings = [mapping(256, 64, 1, (128.0, 0.0))];
        let frames = [DrizzleSourceFrame {
            mapping: &mappings[0],
            width: 64,
            height: 64,
            layout: None,
        }];
        let analyzed = |sampled_tiles: Option<usize>| {
            let plan = DrizzleEvaluationPlan {
                frames: &frames,
                candidates: &[scaled(1, Some(1.0))],
                regions: &[],
                memory_budget_bytes: None,
            };
            let options = DrizzleGeometryOptions {
                sampled_tiles,
                ..Default::default()
            };
            analyze_drizzle_geometry(&plan, &options)
                .unwrap()
                .regions
                .remove(0)
                .coverage
                .remove(0)
        };
        let sampled = analyzed(Some(2));
        assert_eq!((sampled.total_tiles, sampled.evaluated_tiles), (4, 2));
        // Half the sampled pixels are holes. Each tile lies 2,048 pixels
        // from that: sqrt((1 - 2/4) * 2/1 * 2 * 2048^2) / 8192.
        let error = 2.0_f64.sqrt() / 4.0;
        assert_eq!(
            sampled.channels,
            [DrizzleChannelCoverage {
                pixels: 8192,
                zero_weight_fraction: 0.5,
                zero_weight_fraction_error: error,
                interior_hole_fraction: 0.0,
                interior_hole_fraction_error: 0.0,
                boundary_hole_fraction: 0.5,
                boundary_hole_fraction_error: error,
                weight_median: Some(1.0),
                weight_lower_decile: Some(1.0),
            }]
        );
        // Three tiles: the second, all edge, as well.
        let sampled = analyzed(Some(3));
        assert_eq!((sampled.total_tiles, sampled.evaluated_tiles), (4, 3));
        assert_eq!(sampled.channels[0].pixels, 3 * 4096);
        assert_eq!(sampled.channels[0].boundary_hole_fraction, 2.0 / 3.0);
        // sqrt((1 - 3/4) * 3/2 * (2 * (4096/3)^2 + (8192/3)^2)) / 12288.
        let expected = (0.25_f64 * 1.5 * 6.0 * (4096.0_f64 / 3.0).powi(2)).sqrt() / 12288.0;
        assert!((sampled.channels[0].boundary_hole_fraction_error - expected).abs() < 1.0e-15);
        // Every tile, sampled or not: three in four are edge, with no
        // error.
        for tiles in [None, Some(4), Some(9)] {
            let every = analyzed(tiles);
            assert_eq!((every.total_tiles, every.evaluated_tiles), (4, 4));
            assert_eq!(
                every.channels,
                [DrizzleChannelCoverage {
                    pixels: 4 * 4096,
                    zero_weight_fraction: 0.75,
                    zero_weight_fraction_error: 0.0,
                    interior_hole_fraction: 0.0,
                    interior_hole_fraction_error: 0.0,
                    boundary_hole_fraction: 0.75,
                    boundary_hole_fraction_error: 0.0,
                    weight_median: Some(1.0),
                    weight_lower_decile: Some(1.0),
                }]
            );
        }
    }

    #[test]
    fn seeing_is_summarized_over_the_frames_that_reach_in_reference_pixels() {
        // On a 240 by 60 grid: an unmoved frame; a frame of pixels twice
        // the size; a frame whose warp stretches the source by 1 + 0.0002
        // of the distance from column 120; a frame far off the grid.
        let plain = mapping(240, 60, 1, (0.0, 0.0));
        let coarse = placed(
            240,
            60,
            1,
            SimilarityTransform {
                scale: 2.0,
                ..SimilarityTransform::IDENTITY
            },
        );
        let bent = warped(&plain);
        let far = mapping(240, 60, 1, (1000.0, 0.0));
        let frame = |mapping, width, height| DrizzleSourceFrame {
            mapping,
            width,
            height,
            layout: None,
        };
        let frames = [
            frame(&plain, 240, 60),
            frame(&coarse, 120, 30),
            frame(&bent, 240, 60),
            frame(&far, 240, 60),
        ];
        let candidates = [scaled(1, None), scaled(2, None)];
        let analyzed = |fwhm: Option<&[Option<f64>]>, rms: Option<&[Option<f64>]>| {
            let plan = DrizzleEvaluationPlan {
                frames: &frames,
                candidates: &candidates,
                // Its centre is (170, 20).
                regions: &[region(160, 10, 21, 21)],
                memory_budget_bytes: None,
            };
            let options = DrizzleGeometryOptions {
                fwhm_pixels: fwhm,
                registration_rms_pixels: rms,
                ..Default::default()
            };
            analyze_drizzle_geometry(&plan, &options)
                .unwrap()
                .regions
                .remove(0)
        };

        let sampling = analyzed(
            Some(&[Some(3.0), Some(3.0), Some(3.0), Some(1.0)]),
            Some(&[Some(0.3), None, Some(0.1), Some(9.0)]),
        );
        assert_eq!(sampling.reaching_frames, 3);
        // 3 source pixels are 3 reference pixels, 6, and at column 170,
        // where the warp's source pixels are 1 / 1.01 of a reference pixel
        // wide and as high as one, 3 / sqrt(1.01).
        let fwhm = sampling.fwhm_pixels.unwrap();
        assert_eq!((fwhm.frames, fwhm.median, fwhm.maximum), (3, 3.0, 6.0));
        assert!((fwhm.minimum - 3.0 / 1.01_f64.sqrt()).abs() < 1.0e-9);
        assert_eq!(
            sampling.registration_rms_pixels,
            Some(DrizzleFrameMeasure {
                frames: 2,
                minimum: 0.1,
                // The lower of the two middle values.
                median: 0.1,
                maximum: 0.3,
            })
        );
        let in_output_pixels = sampling
            .coverage
            .iter()
            .map(|coverage| {
                (
                    coverage.fwhm_output_pixels,
                    coverage.registration_rms_output_pixels,
                )
            })
            .collect::<Vec<_>>();
        assert_eq!(
            in_output_pixels,
            [(Some(3.0), Some(0.1)), (Some(6.0), Some(0.2))]
        );

        // Four values: the lower median is the second.
        let sampling = analyzed(
            Some(&[Some(2.0), Some(2.5), None, None]),
            Some(&[Some(0.4), Some(0.2), Some(0.3), None]),
        );
        let fwhm = sampling.fwhm_pixels.unwrap();
        assert_eq!(
            (fwhm.frames, fwhm.minimum, fwhm.median, fwhm.maximum),
            (2, 2.0, 2.0, 5.0)
        );
        assert_eq!(
            sampling.registration_rms_pixels,
            Some(DrizzleFrameMeasure {
                frames: 3,
                minimum: 0.2,
                median: 0.3,
                maximum: 0.4,
            })
        );

        // No reaching frame has a value, and none was given.
        let sampling = analyzed(Some(&[None, None, None, Some(1.0)]), None);
        assert_eq!(
            (sampling.fwhm_pixels, sampling.registration_rms_pixels),
            (None, None)
        );
        for coverage in &sampling.coverage {
            assert_eq!(
                (
                    coverage.fwhm_output_pixels,
                    coverage.registration_rms_output_pixels
                ),
                (None, None)
            );
        }
    }

    #[test]
    fn the_signal_is_asked_before_each_region_s_phases_and_each_batch_of_frames() {
        use std::sync::Arc;
        use std::sync::atomic::{AtomicUsize, Ordering};

        // Eight frames are two batches for each of two candidates over each
        // of two regions: two regions' phases, then eight batches.
        let shifts = [(0.0, 0.0), (0.5, 0.25)].repeat(4);
        let set = Set::mono((40, 30), &shifts);
        let frames = set.frames();
        let plan = DrizzleEvaluationPlan {
            frames: &frames,
            candidates: &[scaled(1, None), scaled(2, None)],
            regions: &[region(0, 0, 40, 30), region(5, 5, 8, 8)],
            memory_budget_bytes: None,
        };
        let run = |stop_at: usize| {
            let asked = Arc::new(AtomicUsize::new(0));
            let counter = Arc::clone(&asked);
            let options = DrizzleGeometryOptions {
                cancel: Some(CancelSignal::new(move || {
                    counter.fetch_add(1, Ordering::SeqCst) + 1 >= stop_at
                })),
                ..Default::default()
            };
            let result = analyze_drizzle_geometry(&plan, &options);
            (result, asked.load(Ordering::SeqCst))
        };
        for stop_at in 1..=10 {
            let (result, asked) = run(stop_at);
            assert!(
                matches!(result, Err(Error::Cancelled)),
                "{stop_at}: {result:?}"
            );
            assert_eq!(asked, stop_at);
        }
        let (result, asked) = run(11);
        assert_eq!(result.unwrap().regions.len(), 2);
        assert_eq!(asked, 10);
    }

    #[test]
    fn the_budget_is_held_to_what_the_analysis_holds() {
        // A 40 by 30 grid: an unmoved frame, a warped one, and one of
        // another shape.
        let plain = mapping(40, 30, 1, (0.0, 0.0));
        let bent = warped(&plain);
        let frame = |mapping, width| DrizzleSourceFrame {
            mapping,
            width,
            height: 30,
            layout: None,
        };
        let frames = [frame(&plain, 40), frame(&bent, 40), frame(&plain, 48)];
        let candidates = [scaled(1, None), scaled(2, None)];
        let regions = [region(0, 0, 10, 10), region(0, 0, 40, 30)];
        let planned = |memory_budget_bytes| DrizzleEvaluationPlan {
            frames: &frames,
            candidates: &candidates,
            regions: &regions,
            memory_budget_bytes,
        };
        let options = DrizzleGeometryOptions::default();
        let plan = planned(None);
        let estimate = memory(&Plan::for_geometry(&plan).unwrap(), &options).unwrap();
        // The largest candidate and region is 80 by 60 output pixels: its
        // sums and weights, and a copy of its weights. Two shapes of ones.
        // 1,200 reference samples are 38 words of fates. The warped frame's
        // map has 4 by 3 nodes, held, held once more while they are solved,
        // and a drop shape for each.
        let shape = std::mem::size_of::<super::super::DropShape>() as u64;
        assert_eq!(
            estimate,
            DrizzleEvaluationMemory {
                accumulator_bytes: 8 * 4800 + 4 * 4800,
                source_bytes: 4 * (40 * 30 + 48 * 30),
                fate_bytes: 8 * 38,
                map_bytes: 24 * 16 + 12 * shape,
                peak_bytes: 57_600 + 10_560 + 304 + 24 * 16 + 12 * shape,
                ..DrizzleEvaluationMemory::default()
            }
        );
        assert!(analyze_drizzle_geometry(&planned(Some(estimate.peak_bytes)), &options).is_ok());
        match analyze_drizzle_geometry(&planned(Some(estimate.peak_bytes - 1)), &options) {
            Err(Error::DrizzleMemoryBudget {
                estimate: refused,
                budget_bytes,
            }) => {
                assert_eq!(refused, estimate);
                assert_eq!(budget_bytes, estimate.peak_bytes - 1);
            }
            other => panic!("{other:?}"),
        }

        // A sample holds its tiles alone: two of the 28 tiles of the
        // 400 by 200 window of a 200 by 100 grid at twice the scale hold at
        // most 4,096 pixels each, where the whole window holds 80,000.
        let wide = mapping(200, 100, 1, (0.0, 0.0));
        let frames = [DrizzleSourceFrame {
            mapping: &wide,
            width: 200,
            height: 100,
            layout: None,
        }];
        let plan = DrizzleEvaluationPlan {
            frames: &frames,
            candidates: &[scaled(2, None)],
            regions: &[],
            memory_budget_bytes: None,
        };
        let checked = Plan::for_geometry(&plan).unwrap();
        let exact = memory(&checked, &options).unwrap();
        assert_eq!(exact.accumulator_bytes, 12 * 80_000);
        let sampled = DrizzleGeometryOptions {
            sampled_tiles: Some(2),
            ..Default::default()
        };
        let sample = memory(&checked, &sampled).unwrap();
        let pixels = Weighing::of(2, region(0, 0, 200, 100), Some(2)).pixels();
        assert!(pixels <= 2 * 4096);
        assert_eq!(sample.accumulator_bytes, 12 * pixels);
        assert_eq!(
            (sample.source_bytes, sample.fate_bytes, sample.map_bytes),
            (exact.source_bytes, exact.fate_bytes, exact.map_bytes)
        );
        // The sample is admitted under a budget the whole window is over.
        let plan = DrizzleEvaluationPlan {
            memory_budget_bytes: Some(sample.peak_bytes),
            ..plan
        };
        assert!(analyze_drizzle_geometry(&plan, &sampled).is_ok());
        assert!(matches!(
            analyze_drizzle_geometry(&plan, &options),
            Err(Error::DrizzleMemoryBudget { estimate, .. }) if estimate == exact
        ));
    }
}
