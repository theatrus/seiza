//! Where a stack's frames sample the reference grid and the weight each
//! drizzle candidate would give each output pixel, from the mappings alone.

use super::DrizzleOptions;
use super::plan::{DrizzleEvaluationPlan, Plan};
use crate::{CancelSignal, Error, ReferenceRegion, Result};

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
    Err(Error::Stack("not implemented".into()))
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
    /// reports the sampling error.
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
    /// probe points (a Bayer frame's green counts twice, once per site).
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

#[cfg(test)]
mod tests {
    use super::super::plan::DrizzleSourceFrame;
    use super::super::plan::tests::mapping;
    use super::*;
    use crate::{DrizzleUnsupported, RegisteredFrameMapping};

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
}
