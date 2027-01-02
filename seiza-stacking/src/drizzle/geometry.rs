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
/// drizzle's own accumulation: for every output pixel, or for every 64-pixel
/// output tile a frame's edge crosses and a sample of the others, with the
/// sampling error
/// ([`DrizzleGeometryOptions::sampled_tiles`]). Bad pixels, clipped samples,
/// rejected transients and panel blending lower a real drizzle's weights
/// below these. Nothing here measures sharpness.
///
/// The plan's budget is compared with this call's own need (one pair's sums
/// and weights at a time, a constant image per distinct source shape, one
/// set of fates, the maps and the answer), before any of it is allocated.
pub fn analyze_drizzle_geometry(
    plan: &DrizzleEvaluationPlan<'_>,
    options: &DrizzleGeometryOptions<'_>,
) -> Result<DrizzleGeometry> {
    let plan = Plan::for_geometry(plan)?;
    options.validate(&plan)?;
    let weights = FrameWeights::of(&plan, options);
    let sensors = plan.frames.iter().map(Sensor::of).collect::<Vec<_>>();
    plan.admit(&memory(
        &plan,
        options,
        &Field::of(&plan, &weights, &sensors),
    )?)?;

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
    /// every frame 1. A weight of 0 is allowed here, and leaves the frame out
    /// of that channel; an integration, and so an evaluation, refuses it.
    pub frame_weights: Option<&'a [Vec<f32>]>,
    /// Each frame's stellar FWHM in that frame's own source pixels, `None`
    /// where it was not measured.
    pub fwhm_pixels: Option<&'a [Option<f64>]>,
    /// Each frame's registration residual, RMS in reference pixels, as the
    /// program that registered it reports it; `None` where unknown.
    pub registration_rms_pixels: Option<&'a [Option<f64>]>,
    /// `None` weighs every output pixel of every region. `Some(n)`, `n` at
    /// least 2, samples the 64-pixel output tiles each region's window
    /// touches, in three groups:
    ///
    /// - Every tile that no one frame holds whole, in some channel, is
    ///   weighed. The field's edge runs through these alone, so it is exact.
    /// - Of the others that some frame's edge crosses, `n` are weighed, and
    ///   stand for the rest. Coverage changes at an edge, so they are a
    ///   group of their own. A mosaic's panels, or frames turned and shifted
    ///   far apart, can leave nearly every tile in it.
    /// - Of those no edge crosses, `n` are weighed likewise.
    ///
    /// A group of `n` tiles or fewer is weighed whole, and where both are,
    /// the answer is the exact one. Only holes inside the field carry a
    /// sampling error. How far a warp bends an edge within a tile is judged
    /// from nine points of it, with room to spare; a warp that swings by
    /// pixels between those, far more than a lens or a registration fit
    /// bends a frame, could still hide an edge. The tiles are the same on
    /// every call.
    pub sampled_tiles: Option<usize>,
    /// Checked on the calling thread before each candidate's tiles over a
    /// region are looked through, and between batches of frames.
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
    /// (nine entries; 0 where no frame with a weight in the channel has a
    /// sample): positions within half a bin of each other along both axes
    /// count as one. Eight monochrome frames at whole-pixel shifts give 1,
    /// and at a two by two half-pixel dither 4; a Bayer set at even whole
    /// shifts gives red 1, green 2 and blue 1.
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
    /// The tiles that were weighed: `total_tiles` when nothing was left to a
    /// sample.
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
    /// The fraction of the region's output pixels with no weight: what a
    /// drizzle of constant frames with nothing rejected would leave NaN. A
    /// real drizzle leaves at least as many.
    /// `interior_hole_fraction + boundary_hole_fraction`.
    pub zero_weight_fraction: f64,
    /// Its standard error: that of `interior_hole_fraction`.
    pub zero_weight_fraction_error: f64,
    /// The fraction with no weight although the centre of the pixel lies on
    /// the sensor of a frame with a weight above 0 in this channel: gaps the
    /// dithers and the drop size left. Only a weight of exactly 0 is a hole:
    /// a pixel that a sliver of a drop touches is not, so read
    /// `weight_lower_decile` beside this.
    pub interior_hole_fraction: f64,
    /// Its standard error; 0 when every tile was weighed, and never 0 when
    /// some were not. For each group of tiles a sample stands for it is that
    /// of a ratio of the sampled tiles' totals, and no less than what one
    /// wholly empty tile, unseen for every tile sampled, would add: 64 tiles
    /// sampled of very many that show no hole give 0 with an error of 1/64.
    /// The groups' errors are added in quadrature. A spread, not a bound.
    pub interior_hole_fraction_error: f64,
    /// The fraction with no weight where no such frame reaches: the field's
    /// edge. Exact, sampled or not: every tile it runs through is weighed.
    pub boundary_hole_fraction: f64,
    /// Its standard error: always 0.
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
/// cell first: the nearest the source has, which at its edge is the one
/// inside. A source too small to have one leaves it out.
fn sites(
    frame: &DrizzleSourceFrame<'_>,
    channel: usize,
    (x, y): (f64, f64),
) -> impl Iterator<Item = (f64, f64)> {
    let (width, height) = (frame.width as f64, frame.height as f64);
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
                let nearest = |at: f64, parity: usize, size: f64| {
                    let parity = parity as f64;
                    let site = parity + 2.0 * ((at - parity) / 2.0).round();
                    if site < 0.0 {
                        site + 2.0
                    } else if site >= size {
                        site - 2.0
                    } else {
                        site
                    }
                };
                *site = Some((nearest(x, dx, width), nearest(y, dy, height)));
            }
        }
    }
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
///
/// Allocates nothing that grows with the grid, so that a request over the
/// budget is refused without the sample it asks for being chosen.
fn memory(
    plan: &Plan<'_>,
    options: &DrizzleGeometryOptions<'_>,
    field: &Field<'_>,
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
    let (mut weighed_pixels, mut weighed_tiles, mut lattice_bytes) = (0, 0, 0);
    for candidate in plan.candidates {
        for &region in &plan.regions {
            options.check_cancelled()?;
            let grid = TileGrid::of(candidate.scale, region);
            if options.sampled_tiles.is_some() {
                lattice_bytes = lattice_bytes.max(grid.reach_map_bytes());
            }
            let (pixels, tiles) = grid.most_weighed(field, options.sampled_tiles);
            weighed_pixels = weighed_pixels.max(pixels);
            weighed_tiles = weighed_tiles.max(tiles);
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
        weighed_tiles,
        lattice_bytes,
        frames: plan.frames.len() as u64,
        regions: plan.regions.len() as u64,
        candidates: plan.candidates.len() as u64,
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

/// How the frames that give some channel a weight lie over a tile.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum TileReach {
    /// Some channel has no frame that holds the whole tile, so the field's
    /// edge can run through it.
    Open,
    /// Every channel has a frame that holds the whole tile, and another
    /// frame's edge crosses it.
    Crossed,
    /// Every channel has such a frame and no edge comes near.
    Even,
}

/// The frames that give some channel a weight, as the tiles of an output
/// grid meet them.
struct Field<'a> {
    /// Each such frame's sensor, whether its map is a warp, and its weight
    /// per channel.
    frames: Vec<(&'a Sensor<'a>, bool, &'a [f32])>,
    channels: usize,
}

impl<'a> Field<'a> {
    fn of(plan: &Plan<'_>, weights: &'a FrameWeights<'_>, sensors: &'a [Sensor<'a>]) -> Self {
        Self {
            frames: sensors
                .iter()
                .zip(plan.frames)
                .enumerate()
                .map(|(index, (sensor, frame))| {
                    let warped = frame.mapping.warp().is_some();
                    (sensor, warped, weights.frame(index))
                })
                .filter(|(_, _, weights)| weights.iter().any(|&weight| weight > 0.0))
                .collect(),
            channels: plan.channels,
        }
    }

    /// How the frames lie over the output pixels of `tile`, at `scale` of
    /// them a reference pixel. A frame holds the tile when its edge comes no
    /// nearer than a reference pixel, and crosses it when it does. No pixel
    /// of a tile that is not [`TileReach::Open`] lies past the field's edge.
    fn reach(&self, tile: &OutputWindow, scale: u32) -> TileReach {
        let scale = f64::from(scale);
        // The tile's outer edges on the reference grid, a pixel further out.
        let (left, right) = (
            tile.left as f64 / scale - 1.5,
            tile.right as f64 / scale + 0.5,
        );
        let (top, bottom) = (
            tile.top as f64 / scale - 1.5,
            tile.bottom as f64 / scale + 0.5,
        );
        let mut held = [false; 3];
        let mut crossed = false;
        for &(sensor, warped, weights) in &self.frames {
            let all_held = held[..self.channels].iter().all(|&held| held);
            if crossed && all_held {
                return TileReach::Crossed;
            }
            // A similarity carries the box's corners to its image's. A warp
            // bends the lines between them: points half-way along show by
            // how much, `bow` below.
            let steps = if warped { 3 } else { 2 };
            let mut points = [(0.0, 0.0); 9];
            let (mut low, mut high) = ((f64::MAX, f64::MAX), (f64::MIN, f64::MIN));
            for (point, place) in points.iter_mut().enumerate().take(steps * steps) {
                let part = |step: usize| step as f64 / (steps - 1) as f64;
                let (x, y) = sensor.at(
                    left + part(point % steps) * (right - left),
                    top + part(point / steps) * (bottom - top),
                );
                if !x.is_finite() || !y.is_finite() {
                    return TileReach::Open;
                }
                *place = (x, y);
                low = (low.0.min(x), low.1.min(y));
                high = (high.0.max(x), high.1.max(y));
            }
            if warped {
                // How far a line's middle lies from where its ends would
                // have it, twice over. A parabola strays from the chords
                // between the three by an eighth of that; the whole of it
                // and a pixel allow for a steeper curve.
                let mut bow = (1.0_f64, 1.0_f64);
                for line in 0..3 {
                    for [a, b, c] in [
                        [3 * line, 3 * line + 1, 3 * line + 2],
                        [line, line + 3, line + 6],
                    ] {
                        let (a, b, c) = (points[a], points[b], points[c]);
                        bow.0 = bow.0.max(1.0 + (a.0 - 2.0 * b.0 + c.0).abs());
                        bow.1 = bow.1.max(1.0 + (a.1 - 2.0 * b.1 + c.1).abs());
                    }
                }
                low = (low.0 - bow.0, low.1 - bow.1);
                high = (high.0 + bow.0, high.1 + bow.1);
            }
            let (width, height) = (sensor.width - 0.5, sensor.height - 0.5);
            if high.0 < -0.5 || high.1 < -0.5 || low.0 >= width || low.1 >= height {
                continue;
            }
            if low.0 < -0.5 || low.1 < -0.5 || high.0 >= width || high.1 >= height {
                crossed = true;
                continue;
            }
            for (held, &weight) in held.iter_mut().zip(weights) {
                *held |= weight > 0.0;
            }
        }
        match (held[..self.channels].iter().all(|&held| held), crossed) {
            (false, _) => TileReach::Open,
            (true, true) => TileReach::Crossed,
            (true, false) => TileReach::Even,
        }
    }
}

/// How many tiles a [`TileGrid`] has of a kind, and their output pixels.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
struct TileCount {
    tiles: usize,
    pixels: u64,
}

impl TileCount {
    fn add(self, other: Self) -> Self {
        Self {
            tiles: self.tiles + other.tiles,
            pixels: self.pixels + other.pixels,
        }
    }
}

/// A region's window on an output grid, and the tiles of the grid's lattice
/// it touches.
#[derive(Clone, Debug)]
struct TileGrid {
    scale: u32,
    window: OutputWindow,
    rows: std::ops::Range<usize>,
    columns: std::ops::Range<usize>,
}

impl TileGrid {
    fn of(scale: u32, region: ReferenceRegion) -> Self {
        let size = scale as usize;
        let window = OutputWindow {
            left: region.x * size,
            top: region.y * size,
            right: (region.x + region.width) * size,
            bottom: (region.y + region.height) * size,
        };
        Self {
            scale,
            rows: window.top / TILE..window.bottom.div_ceil(TILE),
            columns: window.left / TILE..window.right.div_ceil(TILE),
            window,
        }
    }

    fn tiles(&self) -> usize {
        self.rows.len() * self.columns.len()
    }

    /// The bytes [`Weighing::sample`] notes each tile's [`TileReach`] in: one
    /// a tile, and a vector a row.
    fn reach_map_bytes(&self) -> u64 {
        self.tiles() as u64 + (self.rows.len() * std::mem::size_of::<Vec<TileReach>>()) as u64
    }

    /// The tile at `row` and `column` of the lattice, cut to the window.
    fn tile(&self, row: usize, column: usize) -> OutputWindow {
        OutputWindow {
            left: (column * TILE).max(self.window.left),
            top: (row * TILE).max(self.window.top),
            right: ((column + 1) * TILE).min(self.window.right),
            bottom: ((row + 1) * TILE).min(self.window.bottom),
        }
    }

    /// The most output pixels and separate tiles a [`Weighing`] of this
    /// window with `sampled_tiles` takes, without choosing any: a sampled
    /// tile counts whole.
    fn most_weighed(&self, field: &Field<'_>, sampled_tiles: Option<usize>) -> (u64, u64) {
        let whole = (pixels(&self.window), 1);
        let Some(count) = sampled_tiles else {
            return whole;
        };
        let counts = self
            .rows
            .clone()
            .into_par_iter()
            .map(|row| {
                let mut counts = [TileCount::default(); 3];
                for column in self.columns.clone() {
                    let tile = self.tile(row, column);
                    let count = &mut counts[field.reach(&tile, self.scale) as usize];
                    *count = count.add(TileCount {
                        tiles: 1,
                        pixels: pixels(&tile),
                    });
                }
                counts
            })
            .reduce(Default::default, |left, right| {
                std::array::from_fn(|kind| left[kind].add(right[kind]))
            });
        let sampled = [TileReach::Crossed, TileReach::Even].map(|kind| counts[kind as usize]);
        if sampled.iter().all(|kind| kind.tiles <= count) {
            return whole;
        }
        let most = sampled
            .into_iter()
            .map(|kind| {
                if kind.tiles <= count {
                    return kind;
                }
                TileCount {
                    tiles: count,
                    pixels: kind.pixels.min(count as u64 * (TILE * TILE) as u64),
                }
            })
            .fold(counts[TileReach::Open as usize], TileCount::add);
        (most.pixels, most.tiles as u64)
    }
}

/// The output pixels of `window`.
fn pixels(window: &OutputWindow) -> u64 {
    window.width() as u64 * window.height() as u64
}

/// The part of a region's window one candidate's weights are worked out
/// for.
struct Weighing {
    /// The region's window on the candidate's output grid.
    window: OutputWindow,
    /// The tiles of the output grid's lattice the window touches.
    total_tiles: usize,
    /// What is weighed when that is not all of the window.
    sample: Option<Sample>,
}

/// The tiles weighed for a window that is not weighed whole, each cut to the
/// window.
struct Sample {
    /// Every tile of the groups weighed whole, rows of tiles first, and then
    /// each of `drawn` in turn, rows first.
    tiles: Vec<OutputWindow>,
    /// How many of `tiles` are weighed for themselves alone.
    known: usize,
    /// The groups a sample stands for, in the order their tiles follow.
    drawn: Vec<Drawn>,
}

/// A group of tiles some of which are weighed for all of them.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct Drawn {
    /// How many are weighed.
    sampled: usize,
    /// The tiles they were drawn from, themselves included.
    of: TileCount,
}

impl Weighing {
    /// What is weighed of `region` at `scale` output pixels a reference
    /// pixel: all of it, or with `sampled_tiles` every tile that is open to
    /// `field`'s edge, that many of those a frame's edge crosses and that
    /// many of the even ones.
    fn of(
        scale: u32,
        region: ReferenceRegion,
        sampled_tiles: Option<usize>,
        field: &Field<'_>,
    ) -> Self {
        let grid = TileGrid::of(scale, region);
        Self {
            window: grid.window,
            total_tiles: grid.tiles(),
            sample: sampled_tiles.and_then(|count| Self::sample(&grid, count, field)),
        }
    }

    /// The tiles weighed of `grid`; `None` when that is every one.
    fn sample(grid: &TileGrid, count: usize, field: &Field<'_>) -> Option<Sample> {
        let reaches = grid
            .rows
            .clone()
            .into_par_iter()
            .map(|row| {
                grid.columns
                    .clone()
                    .map(|column| field.reach(&grid.tile(row, column), grid.scale))
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        // The places of the tiles of some kinds, rows first.
        let places = |wanted: [bool; 3]| {
            let reaches = &reaches;
            grid.rows.clone().zip(reaches).flat_map(move |(row, line)| {
                grid.columns
                    .clone()
                    .zip(line)
                    .filter(move |&(_, &reach)| wanted[reach as usize])
                    .map(move |(column, _)| (row, column))
            })
        };
        let only = |kind: TileReach| std::array::from_fn(|other| other == kind as usize);
        let kinds = [TileReach::Crossed, TileReach::Even].map(|kind| {
            let of = places(only(kind)).fold(TileCount::default(), |sum, (row, column)| {
                sum.add(TileCount {
                    tiles: 1,
                    pixels: pixels(&grid.tile(row, column)),
                })
            });
            (kind, of)
        });
        if kinds.iter().all(|(_, of)| of.tiles <= count) {
            return None;
        }
        let mut whole = [true; 3];
        for (kind, of) in kinds {
            whole[kind as usize] = of.tiles <= count;
        }
        let mut tiles = places(whole)
            .map(|(row, column)| grid.tile(row, column))
            .collect::<Vec<_>>();
        let known = tiles.len();
        let mut drawn = Vec::new();
        for (kind, of) in kinds {
            if whole[kind as usize] {
                continue;
            }
            // The `count` smallest keys, the largest of them on top.
            let mut chosen = BinaryHeap::with_capacity(count);
            for (row, column) in places(only(kind)) {
                let tile = (tile_key(row, column), row, column);
                if chosen.len() < count {
                    chosen.push(tile);
                } else if chosen.peek().is_some_and(|largest| tile < *largest) {
                    chosen.pop();
                    chosen.push(tile);
                }
            }
            let mut chosen = chosen.into_vec();
            chosen.sort_unstable_by_key(|&(_, row, column)| (row, column));
            tiles.extend(
                chosen
                    .into_iter()
                    .map(|(_, row, column)| grid.tile(row, column)),
            );
            drawn.push(Drawn { sampled: count, of });
        }
        Some(Sample {
            tiles,
            known,
            drawn,
        })
    }

    /// The tiles weighed.
    fn evaluated_tiles(&self) -> usize {
        self.sample
            .as_ref()
            .map_or(self.total_tiles, |sample| sample.tiles.len())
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
        let mut parts = match &weighing.sample {
            None => vec![DrizzleAccumulator::for_region(
                settings, width, height, channels, region,
            )?],
            Some(sample) => sample
                .tiles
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
        let weighing = Weighing::of(
            settings.scale,
            geometry.region,
            self.options.sampled_tiles,
            &Field::of(plan, self.weights, self.sensors),
        );
        let parts = self.weigh(settings, geometry.region, &weighing)?;
        let scale = f64::from(settings.scale);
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
                channel_coverage(&parts, &weighing, channel, scale, &sensors, &mut weights)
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

/// One channel's coverage over `parts`, the sums of what `weighing` names.
/// `weights` is scratch space.
fn channel_coverage(
    parts: &[DrizzleAccumulator],
    weighing: &Weighing,
    channel: usize,
    scale: f64,
    sensors: &[&Sensor<'_>],
    weights: &mut Vec<f32>,
) -> DrizzleChannelCoverage {
    // Room for every pixel weighed, which is what the estimate counts.
    let weighed = parts.iter().map(|part| pixels(&part.window)).sum::<u64>();
    weights.clear();
    weights.reserve_exact(weighed as usize);
    let (known_parts, drawn) = match &weighing.sample {
        Some(sample) => (sample.known, &sample.drawn[..]),
        None => (parts.len(), &[][..]),
    };
    // Each part's holes inside the field, beside its pixels, and where its
    // weights end in `weights`.
    let mut counts = Vec::with_capacity(parts.len());
    let mut ends = Vec::with_capacity(parts.len());
    let mut boundary = 0;
    for (index, part) in parts.iter().enumerate() {
        let (inside, edge) = holes(part, channel, scale, sensors);
        weights.extend(
            part.weight
                .iter()
                .skip(channel)
                .step_by(part.channels)
                .copied()
                .filter(|&weight| weight > 0.0),
        );
        // A sampled tile lies inside the field, so it has no edge to count.
        debug_assert!(
            index < known_parts || edge == 0,
            "a sampled tile reaches past the field's edge"
        );
        boundary += edge;
        counts.push((inside, pixels(&part.window)));
        ends.push(weights.len());
    }

    let total = pixels(&weighing.window) as f64;
    let boundary_hole_fraction = boundary as f64 / total;
    let interior = |counts: &[(u64, u64)]| counts.iter().map(|&(holes, _)| holes).sum::<u64>();
    let known_holes = interior(&counts[..known_parts]);
    let (interior_hole_fraction, interior_hole_fraction_error, quantiles) = if drawn.is_empty() {
        // The field's pixels are those with a weight, and the holes inside
        // it as zeros.
        (
            known_holes as f64 / total,
            0.0,
            quantiles(weights, known_holes),
        )
    } else {
        let end = |parts: usize| parts.checked_sub(1).map_or(0, |last| ends[last]);
        let (known, mut rest) = weights.split_at_mut(end(known_parts));
        let mut shares = vec![Share {
            weights: known,
            zeros: known_holes,
            each: 1.0,
        }];
        let (mut holes, mut variance) = (known_holes as f64, 0.0);
        let mut first = known_parts;
        for group in drawn {
            let counts = &counts[first..first + group.sampled];
            let (fraction, error) = ratio(counts, group.of.tiles);
            let of = group.of.pixels as f64;
            holes += fraction * of;
            variance += (error * of).powi(2);
            let (weights, after) = rest.split_at_mut(end(first + group.sampled) - end(first));
            rest = after;
            shares.push(Share {
                weights,
                zeros: interior(counts),
                each: of / counts.iter().map(|&(_, pixels)| pixels).sum::<u64>() as f64,
            });
            first += group.sampled;
        }
        (
            holes / total,
            variance.sqrt() / total,
            weighted_quantiles(&mut shares),
        )
    };
    DrizzleChannelCoverage {
        pixels: weighed,
        zero_weight_fraction: interior_hole_fraction + boundary_hole_fraction,
        zero_weight_fraction_error: interior_hole_fraction_error,
        interior_hole_fraction,
        interior_hole_fraction_error,
        boundary_hole_fraction,
        boundary_hole_fraction_error: 0.0,
        weight_median: quantiles.map(|(median, _)| median),
        weight_lower_decile: quantiles.map(|(_, decile)| decile),
    }
}

/// The fraction of pixels counted in `counts`, each a sampled tile's count
/// beside its pixels, and the fraction's standard error, the tiles being a
/// sample of two or more of `tiles`: that of a ratio of totals from a sample
/// drawn without replacement, in which a tile counts by how far its count
/// lies from the fraction of its own pixels.
///
/// Holes can gather in tiles the sample missed, which the spread of those it
/// took does not show. So the error is no less than one wholly empty tile
/// for every tile sampled would make it among those that were not.
fn ratio(counts: &[(u64, u64)], tiles: usize) -> (f64, f64) {
    let counted: u64 = counts.iter().map(|&(count, _)| count).sum();
    let pixels: u64 = counts.iter().map(|&(_, pixels)| pixels).sum();
    let fraction = counted as f64 / pixels as f64;
    let squares: f64 = counts
        .iter()
        .map(|&(count, pixels)| (count as f64 - fraction * pixels as f64).powi(2))
        .sum();
    let sampled = counts.len() as f64;
    let left_out = 1.0 - sampled / tiles as f64;
    let spread = (left_out * sampled / (sampled - 1.0) * squares).sqrt() / pixels as f64;
    (fraction, spread.max(left_out / sampled))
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

/// Weights that each stand for a number of them.
struct Share<'a> {
    /// The weights above 0.
    weights: &'a mut [f32],
    /// How many zeros lie beside them.
    zeros: u64,
    /// How many values each of both stands for.
    each: f64,
}

/// The median and the lower decile of `shares` together: the smallest value
/// that, with all below it, makes up half the count, and a tenth. `None`
/// when there is no value. Each share's weights are left sorted.
fn weighted_quantiles(shares: &mut [Share<'_>]) -> Option<(f64, f64)> {
    let zeros = shares
        .iter()
        .map(|share| share.each * share.zeros as f64)
        .sum::<f64>();
    let count = shares.iter().fold(zeros, |count, share| {
        count + share.each * share.weights.len() as f64
    });
    if count == 0.0 {
        return None;
    }
    for share in &mut *shares {
        share.weights.sort_unstable_by(f32::total_cmp);
    }
    // How many of each share's weights are passed, and the last of them.
    let mut passed = vec![0; shares.len()];
    let mut last = 0.0;
    let mut at_part = |part: f64| {
        loop {
            let reached = shares
                .iter()
                .zip(&passed)
                .fold(zeros, |sum, (share, &passed)| {
                    sum + share.each * passed as f64
                });
            if reached >= part * count {
                break;
            }
            let next = shares
                .iter()
                .zip(&passed)
                .enumerate()
                .filter_map(|(index, (share, &passed))| Some((*share.weights.get(passed)?, index)))
                .min_by(|left, right| left.0.total_cmp(&right.0));
            // Rounding alone can leave the count short of its whole.
            let Some((weight, index)) = next else {
                break;
            };
            passed[index] += 1;
            last = f64::from(weight);
        }
        last
    };
    let decile = at_part(0.1);
    let median = at_part(0.5);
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
            &Weighing::of(
                settings.scale,
                region,
                None,
                &Field::of(&plan, &weights, &[]),
            ),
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

        /// `run` on the field of these frames under `weights`.
        fn in_field<T>(
            &self,
            weights: Option<&[Vec<f32>]>,
            run: impl FnOnce(&Field<'_>) -> T,
        ) -> T {
            let frames = self.frames();
            let plan = Plan::for_geometry(&DrizzleEvaluationPlan {
                frames: &frames,
                candidates: &[],
                regions: &[],
                memory_budget_bytes: None,
            })
            .unwrap();
            let options = DrizzleGeometryOptions {
                frame_weights: weights,
                ..Default::default()
            };
            let weights = FrameWeights::of(&plan, &options);
            let sensors = plan.frames.iter().map(Sensor::of).collect::<Vec<_>>();
            run(&Field::of(&plan, &weights, &sensors))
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
            set.in_field(None, |field| memory(&checked, &options, field).unwrap()),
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
            let sensors = plan.frames.iter().map(Sensor::of).collect::<Vec<_>>();
            let scene = Scene {
                plan: &plan,
                options,
                weights: &weights,
                sensors: &sensors,
                frames,
            };
            let settings = plan.candidates[candidate];
            let field = Field::of(&plan, &weights, &sensors);
            let weighing = Weighing::of(settings.scale, region, options.sampled_tiles, &field);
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
        let mut samples = 0;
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
                        samples += usize::from(sampled.len() > 1);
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
        assert!(samples >= 4, "{samples}");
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
        let pixels_of = |weighing: &Weighing| {
            let tiles = &weighing.sample.as_ref().unwrap().tiles;
            tiles.iter().map(pixels).sum::<u64>()
        };
        let set = Set::mono((200, 100), &[(0.0, 0.0)]);
        set.in_field(None, |field| {
            // A 200 by 100 grid at twice the scale: seven columns of four
            // rows of tiles, the last column 16 pixels wide and the last row
            // 8 high. The one frame ends with the grid, so its edge is
            // within a pixel of the outer columns and rows, and 2 rows of 5
            // are even.
            let whole = region(0, 0, 200, 100);
            let weighing = Weighing::of(2, whole, Some(3), field);
            assert_eq!(weighing.window, tile(0, 0, 400, 200));
            assert_eq!((weighing.total_tiles, weighing.evaluated_tiles()), (28, 21));
            let sample = weighing.sample.as_ref().unwrap();
            let drawn = |sampled, tiles, pixels| Drawn {
                sampled,
                of: TileCount { tiles, pixels },
            };
            assert_eq!(sample.known, 18);
            assert_eq!(sample.drawn, [drawn(3, 10, 10 * 4096)]);
            // Open: the first row, two tiles of each row between, and the
            // last row.
            assert_eq!(sample.tiles[6], tile(384, 0, 400, 64));
            assert_eq!(sample.tiles[7], tile(0, 64, 64, 128));
            assert_eq!(sample.tiles[8], tile(384, 64, 400, 128));
            assert_eq!(sample.tiles[17], tile(384, 192, 400, 200));
            // Sampled: tiles (row 1, column 3), (1, 5) and (2, 2).
            assert_eq!(
                sample.tiles[18..],
                [
                    tile(192, 64, 256, 128),
                    tile(320, 64, 384, 128),
                    tile(128, 128, 192, 192),
                ]
            );
            assert_eq!(pixels_of(&weighing), 80_000 - 7 * 4096);
            let grid = TileGrid::of(2, whole);
            assert_eq!(grid.most_weighed(field, Some(3)), (80_000 - 7 * 4096, 21));

            // A region whose window starts and ends inside tiles, at three
            // times the scale, and no edge near it: columns 1 to 6 of rows 1
            // to 3 of the grid's tiles, each cut to the window.
            let inner = region(40, 30, 100, 50);
            let weighing = Weighing::of(3, inner, Some(4), field);
            assert_eq!(weighing.window, tile(120, 90, 420, 240));
            assert_eq!((weighing.total_tiles, weighing.evaluated_tiles()), (18, 4));
            let sample = weighing.sample.as_ref().unwrap();
            assert_eq!(sample.known, 0);
            assert_eq!(sample.drawn, [drawn(4, 18, 300 * 150)]);
            // Tiles (1, 3), (1, 5), (2, 2) and (2, 6).
            assert_eq!(
                sample.tiles,
                [
                    tile(192, 90, 256, 128),
                    tile(320, 90, 384, 128),
                    tile(128, 128, 192, 192),
                    tile(384, 128, 420, 192),
                ]
            );
            // What is held for the sample is not less than it takes.
            assert_eq!(
                TileGrid::of(3, inner).most_weighed(field, Some(4)),
                (4 * 4096, 4)
            );

            // As many tiles as are even, or more, is the window in one
            // piece, as without a sample.
            for (scale, region, tiles) in [
                (2, whole, Some(10)),
                (3, inner, Some(18)),
                (3, inner, Some(usize::MAX)),
                (3, inner, None),
            ] {
                let weighing = Weighing::of(scale, region, tiles, field);
                assert!(weighing.sample.is_none());
                assert_eq!(weighing.evaluated_tiles(), weighing.total_tiles);
                assert_eq!(
                    TileGrid::of(scale, region).most_weighed(field, tiles),
                    (pixels(&weighing.window), 1)
                );
            }
        });
    }

    #[test]
    fn crossed_tiles_and_even_ones_are_sampled_apart() {
        // One frame over the whole 384 by 256 grid and one over its columns
        // from 200 on, whose edge crosses the fourth of six columns of tiles.
        // The outer two of four rows and the first column are open: no frame
        // holds them. The second frame holds the last column, where the
        // first ends, so four tiles are crossed and six even.
        let set = Set::mono((384, 256), &[(0.0, 0.0), (200.0, 0.0)]);
        let tile = |row: usize, column: usize| OutputWindow {
            left: 64 * column,
            top: 64 * row,
            right: 64 * (column + 1),
            bottom: 64 * (row + 1),
        };
        set.in_field(None, |field| {
            let whole = region(0, 0, 384, 256);
            let grid = TileGrid::of(1, whole);
            let drawn = |sampled, tiles: usize| Drawn {
                sampled,
                of: TileCount {
                    tiles,
                    pixels: tiles as u64 * 4096,
                },
            };
            let sample = |tiles| Weighing::sample(&grid, tiles, field).unwrap();
            let count =
                |sample: &Sample| (sample.tiles.len() as u64 * 4096, sample.tiles.len() as u64);

            // One of each: the smallest keys of each group, crossed first.
            let one = sample(1);
            assert_eq!(one.known, 14);
            assert_eq!(one.drawn, [drawn(1, 4), drawn(1, 6)]);
            let smallest = |places: &[(usize, usize)]| {
                let &(row, column) = places
                    .iter()
                    .min_by_key(|&&(row, column)| tile_key(row, column))
                    .unwrap();
                tile(row, column)
            };
            let even = [(1, 1), (1, 2), (1, 4), (2, 1), (2, 2), (2, 4)];
            assert_eq!(
                one.tiles[14..],
                [smallest(&[(1, 3), (1, 5), (2, 3), (2, 5)]), smallest(&even)]
            );
            assert_eq!(grid.most_weighed(field, Some(1)), count(&one));

            // Four are all the crossed ones, which then stand for themselves
            // in their places among the open ones.
            let four = sample(4);
            assert_eq!((four.known, &four.drawn[..]), (18, &[drawn(4, 6)][..]));
            assert_eq!(
                four.tiles[6..10],
                [tile(1, 0), tile(1, 3), tile(1, 5), tile(2, 0)]
            );
            assert_eq!(grid.most_weighed(field, Some(4)), count(&four));

            // Six are all of both.
            assert!(Weighing::sample(&grid, 6, field).is_none());
            assert_eq!(grid.most_weighed(field, Some(6)), (384 * 256, 1));
        });
    }

    #[test]
    fn a_tile_is_held_crossed_or_open_to_the_field_s_edge() {
        use TileReach::{Crossed, Even, Open};
        // Two 60 by 40 colour frames on a 200 by 100 grid: one over columns
        // 20 to 79 of rows 10 to 49, one over columns 50 to 109.
        let frames = |second: SimilarityTransform| Set {
            mappings: vec![
                mapping(200, 100, 3, (20.0, 10.0)),
                placed(200, 100, 3, second),
            ],
            size: (60, 40),
            layout: None,
        };
        let moved = mapping(200, 100, 1, (50.0, 10.0)).transform();
        let tile = |left, top| OutputWindow {
            left,
            top,
            right: left + 16,
            bottom: top + 16,
        };
        let reach = |second, weights: Option<&[Vec<f32>]>, tiles: &[OutputWindow]| {
            frames(second).in_field(weights, |field| {
                tiles
                    .iter()
                    .map(|tile| field.reach(tile, 1))
                    .collect::<Vec<_>>()
            })
        };
        // Under the first frame alone, under both, and under the second
        // alone; across the second's left edge, across the top edge, and
        // past both.
        let tiles = [
            tile(30, 20),
            tile(60, 20),
            tile(90, 20),
            tile(40, 20),
            tile(60, 0),
            tile(150, 60),
        ];
        assert_eq!(
            reach(moved, None, &tiles),
            [Even, Even, Even, Crossed, Open, Open]
        );
        // An edge less than a pixel away is too near, on either side.
        assert_eq!(
            reach(
                moved,
                None,
                &[tile(20, 20), tile(21, 20), tile(33, 20), tile(32, 20)]
            ),
            [Open, Even, Crossed, Even]
        );
        // A frame with no weight is no edge and holds nothing; one without a
        // weight in a channel does not hold that channel.
        let first_alone = [vec![1.0; 3], vec![0.0; 3]];
        assert_eq!(
            reach(moved, Some(&first_alone), &tiles),
            [Even, Even, Open, Even, Open, Open]
        );
        let second_lacks_green = [vec![1.0; 3], vec![1.0, 0.0, 1.0]];
        assert_eq!(
            reach(moved, Some(&second_lacks_green), &tiles),
            [Even, Even, Open, Crossed, Open, Open]
        );
        // Turned an eighth about a point of its own, the second frame's
        // corner reaches into a tile whose corners it holds none of.
        let corner = turned(std::f64::consts::FRAC_PI_4, (0.0, 0.0), (40.0, 22.0));
        assert_eq!(reach(corner, None, &[tile(32, 20)]), [Crossed]);
    }

    #[test]
    fn a_sample_weighs_every_tile_a_warp_bends_an_edge_into() {
        // One frame on a 256 by 256 grid whose top edge bulges down into
        // the grid as a power of x, to its lowest at `column`: half-way
        // between a tile's corners, or between those and its middle.
        for (column, order, bulge) in [
            (32.0, 2, 60.0),
            (32.0, 4, 40.0),
            (16.0, 2, 250.0),
            (16.0, 4, 60.0),
            (16.0, 4, 100.0),
        ] {
            let mut missed = 0;
            for top in (0..24).map(|step| 63.25 + 0.5 * f64::from(step)) {
                // `bulge * u^order + slope * u + level`, 0 and flat there.
                let at: f64 = (column - 128.0) / 128.0;
                let slope = -bulge * f64::from(order) * at.powi(order - 1);
                let level = -bulge * at.powi(order) - slope * at;
                let terms = if order == 2 { 6 } else { 15 };
                let mut x = vec![0.0; terms];
                (x[0], x[1]) = (148.0, 128.0);
                let mut y = vec![0.0; terms];
                (y[0], y[1], y[2]) = (128.0 - top + level, slope, 128.0);
                y[if order == 2 { 3 } else { 10 }] = bulge;
                let mut mapping = mapping(256, 256, 1, (-20.0, top));
                let warp = serde_json::from_value(serde_json::json!({
                    "order": order, "center_x": 128.0, "center_y": 128.0, "scale": 128.0,
                    "x": x, "y": y,
                }))
                .unwrap();
                mapping.set_warp(Some(warp)).unwrap();
                let frames = [DrizzleSourceFrame {
                    mapping: &mapping,
                    width: 296,
                    height: 1200,
                    layout: None,
                }];
                let candidate = scaled(1, Some(1.0));
                let exact = one_coverage(&frames, candidate, None);
                let sampled = one_coverage(&frames, candidate, Some(2));
                assert!(exact.channels[0].boundary_hole_fraction > 0.0);
                assert_eq!(
                    sampled.channels[0].boundary_hole_fraction,
                    exact.channels[0].boundary_hole_fraction,
                    "column {column}, order {order}, {bulge} pixels, from {top}"
                );
                missed += usize::from(sampled.evaluated_tiles < sampled.total_tiles);
            }
            // The sample left tiles out, so there was something to miss.
            assert!(missed > 0, "column {column}, order {order}, {bulge} pixels");
        }
    }

    #[test]
    fn a_fraction_s_error_is_its_spread_or_an_unseen_tile_s() {
        // Two of four tiles of 100 pixels, one all holes and one with none:
        // the fraction is a half, each tile lies 50 pixels from it, and the
        // error is sqrt((1 - 2/4) * 2/1 * 2 * 50^2) / 200.
        let (fraction, error) = ratio(&[(0, 100), (100, 100)], 4);
        assert_eq!(fraction, 0.5);
        assert!((error - 5000.0_f64.sqrt() / 200.0).abs() < 1.0e-15);
        // Three of ten tiles of 64 pixels, with 0, 32 and 64 counted:
        // sqrt((1 - 3/10) * 3/2 * 2 * 32^2) / 192.
        let (fraction, error) = ratio(&[(0, 64), (32, 64), (64, 64)], 10);
        assert_eq!(fraction, 0.5);
        assert!((error - (0.7_f64 * 1.5 * 2048.0).sqrt() / 192.0).abs() < 1.0e-15);
        // Tiles of unlike sizes, four empty of 100 pixels and four all holes
        // of 50: a third, from which each lies 33.3 pixels.
        let tiles = [(0, 100), (50, 50)].repeat(4);
        let (fraction, error) = ratio(&tiles, 100);
        assert_eq!(fraction, 1.0 / 3.0);
        let squares = 8.0 * (100.0_f64 / 3.0).powi(2);
        assert!((error - (0.92 * 8.0 / 7.0 * squares).sqrt() / 600.0).abs() < 1.0e-15);
        // Tiles of one fraction, whatever their sizes, have no spread. Three
        // of nine leave two thirds unseen, a third of which one empty tile
        // for every one sampled would be.
        let (fraction, error) = ratio(&[(10, 100), (5, 50), (1, 10)], 9);
        assert_eq!(fraction, 0.1);
        assert!((error - 2.0 / 9.0).abs() < 1.0e-15);
        // So has a sample without a hole.
        let (fraction, error) = ratio(&[(0, 4096); 64], 6400);
        assert_eq!(fraction, 0.0);
        assert!((error - 0.99 / 64.0).abs() < 1.0e-15);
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
    fn a_sampled_value_stands_for_its_share_in_the_quantiles() {
        let of = |known: &[f32], known_zeros, sampled: &[f32], sampled_zeros, share| {
            weighted_quantiles(&mut [
                Share {
                    weights: &mut known.to_vec(),
                    zeros: known_zeros,
                    each: 1.0,
                },
                Share {
                    weights: &mut sampled.to_vec(),
                    zeros: sampled_zeros,
                    each: share,
                },
            ])
        };
        assert_eq!(of(&[], 0, &[], 0, 3.0), None);
        // One for one it is the plain quantile of both.
        for zeros in [0, 1, 3] {
            let mut every = vec![5.0, 1.0, 4.0, 2.0, 3.0, 8.0, 7.0];
            let expected = quantiles(&mut every, zeros);
            assert_eq!(
                of(&[5.0, 1.0, 4.0], zeros, &[2.0, 3.0, 8.0, 7.0], 0, 1.0),
                expected
            );
            assert_eq!(
                of(&[5.0, 1.0, 4.0], 0, &[2.0, 3.0, 8.0, 7.0], zeros, 1.0),
                expected
            );
        }
        // Three known values against one sampled that stands for four: the
        // fourth of seven is the sampled one, and the first of them known.
        assert_eq!(of(&[1.0, 2.0, 3.0], 0, &[9.0], 0, 4.0), Some((9.0, 1.0)));
        assert_eq!(of(&[1.0, 2.0, 3.0], 0, &[9.0], 0, 2.0), Some((3.0, 1.0)));
        // A sampled hole stands for as many.
        assert_eq!(of(&[1.0, 2.0, 3.0], 0, &[9.0], 1, 4.0), Some((2.0, 0.0)));
        // Three shares: a one, five twos and four threes, by five.
        let mut weights = ([1.0], [2.0], [3.0, 3.0]);
        let share = |weights, each| Share {
            weights,
            zeros: 0,
            each,
        };
        assert_eq!(
            weighted_quantiles(&mut [
                share(&mut weights.0[..], 1.0),
                share(&mut weights.1[..], 5.0),
                share(&mut weights.2[..], 2.0),
            ]),
            Some((2.0, 1.0))
        );
    }

    /// The one coverage of a plan of `frames` on their whole grid.
    fn one_coverage(
        frames: &[DrizzleSourceFrame<'_>],
        candidate: DrizzleOptions,
        sampled_tiles: Option<usize>,
    ) -> DrizzleCandidateCoverage {
        let plan = DrizzleEvaluationPlan {
            frames,
            candidates: &[candidate],
            regions: &[],
            memory_budget_bytes: None,
        };
        let options = DrizzleGeometryOptions {
            sampled_tiles,
            ..Default::default()
        };
        let mut geometry = analyze_drizzle_geometry(&plan, &options).unwrap();
        geometry.regions.remove(0).coverage.remove(0)
    }

    #[test]
    fn a_sample_s_holes_carry_an_error_and_the_field_s_edge_none() {
        // One 256 by 192 frame over the right part of a 320 by 192 grid at
        // three times the scale, its drops nine tenths of an output pixel
        // wide: each reference pixel's middle output pixel has a weight of
        // 0.81 and the eight about it none. The frame starts at column 64,
        // output column 192, which is a tile's edge.
        let mappings = [mapping(320, 192, 1, (64.0, 0.0))];
        let frames = [DrizzleSourceFrame {
            mapping: &mappings[0],
            width: 256,
            height: 192,
            layout: None,
        }];
        let candidate = scaled(3, Some(0.3));
        let exact = one_coverage(&frames, candidate, None);
        assert_eq!((exact.total_tiles, exact.evaluated_tiles), (15 * 9, 15 * 9));
        let whole = exact.channels[0];
        assert_eq!(whole.boundary_hole_fraction, 0.2);
        assert!((whole.interior_hole_fraction - 0.8 * 8.0 / 9.0).abs() < 1.0e-15);

        // Seven rows of ten tiles are even: columns 4 to 13 of rows 1 to 7.
        let sampled = one_coverage(&frames, candidate, Some(5));
        assert_eq!(
            (sampled.total_tiles, sampled.evaluated_tiles),
            (15 * 9, 15 * 9 - 65)
        );
        let sample = sampled.channels[0];
        assert_eq!(sample.pixels, (15 * 9 - 65) * 4096);
        // The edge is exact.
        assert_eq!(sample.boundary_hole_fraction, 0.2);
        assert_eq!(sample.boundary_hole_fraction_error, 0.0);
        // Every tile holds much the same holes, so the error is that of an
        // unseen empty tile for each of the five: a fifth of the 65 of 70
        // that were not weighed, of the 70 in 135 tiles.
        let error = (65.0 / 70.0) / 5.0 * (70.0 / 135.0);
        assert!((sample.interior_hole_fraction_error - error).abs() < 1.0e-15);
        assert_eq!(
            sample.zero_weight_fraction_error,
            sample.interior_hole_fraction_error
        );
        assert!((sample.interior_hole_fraction - whole.interior_hole_fraction).abs() < 0.001);
        assert_eq!(
            sample.zero_weight_fraction,
            sample.interior_hole_fraction + 0.2
        );
        assert_eq!(
            (sample.weight_median, sample.weight_lower_decile),
            (Some(0.0), Some(0.0))
        );

        // One 64 by 64 frame on a 256 by 64 grid: its edges cross or come
        // near every tile, or nothing holds them, and a sample is exact.
        let mappings = [mapping(256, 64, 1, (128.0, 0.0))];
        let frames = [DrizzleSourceFrame {
            mapping: &mappings[0],
            width: 64,
            height: 64,
            layout: None,
        }];
        let exact = one_coverage(&frames, scaled(1, Some(1.0)), None);
        assert_eq!(exact.channels[0].boundary_hole_fraction, 0.75);
        assert_eq!(one_coverage(&frames, scaled(1, Some(1.0)), Some(2)), exact);
    }

    #[test]
    fn a_mosaic_s_probes_on_the_sensor_s_edge_find_every_colour() {
        // Over the whole grid the outer probes lie on the sensor's first and
        // last rows and columns, where the nearest site of a colour can lie
        // off the sensor: each finds the one inside.
        for shifts in [
            &[(0.0, 0.0)][..],
            &[(0.0, 0.0), (2.0, 0.0), (0.0, 2.0), (-2.0, 2.0), (4.0, -2.0)],
        ] {
            let set = Set::bayer((64, 48), shifts);
            let geometry = set.analyze(&[], &[region(0, 0, 64, 48)], &Default::default());
            let sampling = &geometry.regions[0];
            assert_eq!(sampling.reaching_frames, shifts.len());
            for (phases, distinct) in sampling.phases.iter().zip([1, 2, 1]) {
                assert_eq!(phases.distinct_phases, [distinct; 9], "{shifts:?}");
                assert_eq!(phases.distinct_phases_minimum, distinct);
                assert_eq!(phases.contributing_frames, shifts.len());
            }
        }
        // A frame that holds every probe counts once at each.
        let set = Set::bayer((64, 48), &[(0.0, 0.0)]);
        let geometry = set.analyze(&[], &[region(0, 0, 64, 48)], &Default::default());
        let totals = geometry.regions[0]
            .phases
            .iter()
            .map(|phases| phases.total_weight);
        assert_eq!(totals.collect::<Vec<_>>(), [1.0, 2.0, 1.0]);
    }

    #[test]
    fn each_bayer_pattern_s_colours_fall_on_their_own_sites() {
        // The bins, x before y, of red and of blue on an unmoved sensor: 12
        // bins are a pixel. Green and red and green and blue are told apart
        // by row and by column.
        for (pattern, red, blue) in [
            (seiza_fits::BayerPattern::Rggb, (0, 0), (12, 12)),
            (seiza_fits::BayerPattern::Grbg, (12, 0), (0, 12)),
            (seiza_fits::BayerPattern::Gbrg, (0, 12), (12, 0)),
            (seiza_fits::BayerPattern::Bggr, (12, 12), (0, 0)),
        ] {
            let set = Set {
                layout: Some(BayerLayout {
                    pattern,
                    x_offset: 0,
                    y_offset: 0,
                }),
                ..Set::bayer((32, 32), &[(0.0, 0.0)])
            };
            let geometry = set.analyze(&[], &[region(8, 8, 16, 16)], &Default::default());
            let phases = &geometry.regions[0].phases;
            assert_eq!(phases[0].histogram, histogram(24, &[(red, 1.0)]));
            assert_eq!(phases[2].histogram, histogram(24, &[(blue, 1.0)]));
        }
    }

    #[test]
    fn a_frame_over_one_corner_of_a_region_reaches_it() {
        // Of two frames the second holds the region's last corner alone.
        let set = Set::mono((64, 48), &[(0.0, 0.0), (30.0, 30.0)]);
        let geometry = set.analyze(&[], &[region(4, 4, 28, 28)], &Default::default());
        let sampling = &geometry.regions[0];
        assert_eq!(sampling.reaching_frames, 2);
        assert_eq!(sampling.phases[0].contributing_frames, 2);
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
        // of two regions: the tiles of four pairs, two regions' phases,
        // then eight batches.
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
        for stop_at in 1..=14 {
            let (result, asked) = run(stop_at);
            assert!(
                matches!(result, Err(Error::Cancelled)),
                "{stop_at}: {result:?}"
            );
            assert_eq!(asked, stop_at);
        }
        let (result, asked) = run(15);
        assert_eq!(result.unwrap().regions.len(), 2);
        assert_eq!(asked, 14);
    }

    #[test]
    fn the_options_are_checked_before_the_budget() {
        let mappings = mappings();
        let plan = DrizzleEvaluationPlan {
            frames: &frames_of(&mappings),
            candidates: &[scaled(2, None)],
            regions: &[],
            memory_budget_bytes: Some(0),
        };
        let options = DrizzleGeometryOptions {
            sampled_tiles: Some(1),
            ..Default::default()
        };
        assert!(matches!(
            analyze_drizzle_geometry(&plan, &options),
            Err(Error::Stack(_))
        ));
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
        let needed = |plan: &DrizzleEvaluationPlan<'_>, options: &DrizzleGeometryOptions<'_>| {
            let plan = Plan::for_geometry(plan).unwrap();
            let weights = FrameWeights::of(&plan, options);
            let sensors = plan.frames.iter().map(Sensor::of).collect::<Vec<_>>();
            memory(&plan, options, &Field::of(&plan, &weights, &sensors)).unwrap()
        };
        let plan = planned(None);
        let estimate = needed(&plan, &options);
        // The largest candidate and region is 80 by 60 output pixels: its
        // sums and weights, and a copy of its weights. Two shapes of ones.
        // 1,200 reference samples are 38 words of fates. The warped frame's
        // map has 4 by 3 nodes, held, held once more while they are solved,
        // and a drop shape for each. Each frame has a kilobyte of tables.
        // The answer is two regions' histograms of 576 bins, and a kilobyte
        // for each region and for each candidate in it.
        let shape = std::mem::size_of::<super::super::DropShape>() as u64;
        let answer = 2 * (576 * 8 + 3 * 1024);
        assert_eq!(
            estimate,
            DrizzleEvaluationMemory {
                accumulator_bytes: 8 * 4800 + 4 * 4800 + 512,
                source_bytes: 4 * (40 * 30 + 48 * 30),
                fate_bytes: 8 * 38,
                map_bytes: 24 * 16 + 12 * shape + 3 * 1024,
                peak_bytes: 57_600 + 512 + 10_560 + 304 + 24 * 16 + 12 * shape + 3 * 1024 + answer,
                retained_bytes: answer,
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

        // A sample holds its tiles alone: of the 28 tiles of the 400 by 200
        // window of a 200 by 100 grid at twice the scale, the 18 the frame's
        // edge is near and two of the 10 even ones.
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
        let exact = needed(&plan, &options);
        assert_eq!(exact.accumulator_bytes, 12 * 80_000 + 512);
        let sampled = DrizzleGeometryOptions {
            sampled_tiles: Some(2),
            ..Default::default()
        };
        let sample = needed(&plan, &sampled);
        // Beside them, a byte for each of the 28 and a vector for each of
        // their four rows, which tell the even ones.
        assert_eq!(
            sample.accumulator_bytes,
            12 * (80_000 - 8 * 4096) + 20 * 512 + 28 + 4 * 24
        );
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
