//! Several drizzles of the same frames, over the whole reference grid or
//! parts of it, from one integration and one read of each source.

use super::memory::{DrizzleEvaluationMemory, estimate_for};
use super::plan::{DrizzleEvaluationPlan, Plan};
use super::{DrizzleOptions, DrizzleResult, DrizzleSource};
use crate::batch::{
    BandedIntegration, BatchStackOptions, BatchStackPass, BatchStackResult,
    integrate_registered_frames_banded_with,
};
use crate::{Acquisition, Error, LinearImage, ReferenceRegion, Result};

/// Integrate registered frames once, then drizzle every candidate over every
/// region from that one integration and one read of each calibrated source.
///
/// `load` and `load_source` are those of
/// [`crate::integrate_and_drizzle_registered_frames_banded`]: `load(i)`
/// returns frame `i` calibrated, registered and normalized; `load_source(i)`
/// returns it calibrated but neither debayered nor resampled, with its layout
/// and mapping. Both inputs must be on one intensity scale, and a registered
/// sample the source does not reach must be NaN, not 0: the integration
/// counts every finite sample as data.
///
/// A candidate's result over the whole grid is that function's for the same
/// options, to the bit. A region's result is the crop of the whole-grid
/// result that starts at output pixel `(scale * x, scale * y)` and is
/// `scale * width` by `scale * height`, to the bit: image, weight and the
/// NaNs where no drop landed. Mapping, normalization, rejection lookup, warp
/// interpolation and colour-filter parity stay in whole-grid coordinates,
/// and a drop centred outside a region still lands in it. A centroid `c`
/// measured in a region's result is at reference position
/// `(c + 0.5) / scale - 0.5 + origin`.
///
/// Before `load` is first called the plan is checked (a mapping that records
/// binning or per-channel sites is [`Error::DrizzleUnsupported`]), the memory
/// is estimated as [`crate::estimate_drizzle_evaluation_memory`] estimates
/// it, and the estimate is held to
/// [`DrizzleEvaluationPlan::memory_budget_bytes`]
/// ([`Error::DrizzleMemoryBudget`]). Each registered frame must then have
/// the reference grid's shape, and each source the size, layout and mapping
/// its [`crate::DrizzleSourceFrame`] gives.
///
/// `load` is called once per frame when the integration runs in bands, and
/// again on every pass when it integrates whole frames instead
/// ([`DrizzleEvaluationReport::integration_bands`]); naming a
/// [`BatchStackOptions::scratch_directory`] makes that fallback an error.
/// `load_source` is called exactly once per frame, in ascending order, after
/// the integration; while up to four sources are held, every candidate and
/// region takes them.
///
/// `progress` hears what the single call reports. [`BatchStackOptions::cancel`]
/// is checked on the calling thread before each load, between the
/// integration's bands, before each group of candidates takes a batch of
/// sources and before each result is finished. On cancellation
/// ([`Error::Cancelled`]) or any error nothing is returned, every buffer is
/// released and no scratch file is left. A loader's own error is returned
/// unchanged.
pub fn evaluate_drizzle_candidates(
    plan: &DrizzleEvaluationPlan<'_>,
    stack: &BatchStackOptions,
    mut load: impl FnMut(usize) -> Result<LinearImage>,
    mut load_source: impl FnMut(usize) -> Result<DrizzleSource>,
    mut progress: impl FnMut(BatchStackPass, usize, usize),
) -> Result<DrizzleEvaluation> {
    let plan = Plan::new(plan)?;
    plan.admit(&estimate_for(&plan, stack)?)?;
    let frame_count = plan.frames.len();
    evaluate_with(
        &plan,
        stack,
        |load, progress| {
            integrate_registered_frames_banded_with(frame_count, stack, load, progress, true)
        },
        &mut load,
        &mut load_source,
        &mut progress,
    )
}

/// [`evaluate_drizzle_candidates`] for a plan already checked and admitted,
/// with the integration it follows handed in as `integrate`, which is given
/// the registered frames' loader and the progress callback to integrate
/// with. Tests hand in the whole-frame integration, which no caller can
/// force from outside.
pub(crate) fn evaluate_with(
    plan: &Plan<'_>,
    stack: &BatchStackOptions,
    integrate: impl FnOnce(
        &mut dyn FnMut(usize) -> Result<LinearImage>,
        &mut dyn FnMut(BatchStackPass, usize, usize),
    ) -> Result<BandedIntegration>,
    load: &mut dyn FnMut(usize) -> Result<LinearImage>,
    load_source: &mut dyn FnMut(usize) -> Result<DrizzleSource>,
    progress: &mut dyn FnMut(BatchStackPass, usize, usize),
) -> Result<DrizzleEvaluation> {
    let _ = (plan, stack, integrate, load, load_source, progress);
    Err(Error::Stack("not implemented".into()))
}

/// What [`evaluate_drizzle_candidates`] made.
#[derive(Clone, Debug, serde::Serialize)]
pub struct DrizzleEvaluation {
    /// The conventional integration every result followed, on the whole
    /// reference grid, held once. [`crate::StackSnapshot::crop`] gives the
    /// part beside a regional result.
    #[serde(skip)]
    pub baseline: BatchStackResult,
    /// The regions evaluated, in request order, in reference pixels; the
    /// whole grid, spelled out, when the plan named none.
    pub regions: Vec<ReferenceRegion>,
    /// One entry per candidate, in request order.
    pub candidates: Vec<DrizzleCandidateResult>,
    /// What the call loaded and how long each part took.
    pub report: DrizzleEvaluationReport,
    /// The estimate the call was admitted under.
    pub memory: DrizzleEvaluationMemory,
}

impl DrizzleEvaluation {
    /// Candidate `candidate`'s drizzle of region `region` (indices into
    /// [`Self::candidates`] and [`Self::regions`]), or `None` out of range.
    pub fn result(&self, candidate: usize, region: usize) -> Option<&DrizzleResult> {
        self.candidates.get(candidate)?.results.get(region)
    }

    /// Record how the frames were taken on the baseline and on every result.
    pub fn set_acquisition(&mut self, acquisition: Acquisition) {
        for result in self
            .candidates
            .iter_mut()
            .flat_map(|candidate| &mut candidate.results)
        {
            result.acquisition = acquisition.clone();
        }
        self.baseline.snapshot.acquisition = acquisition;
    }
}

/// One candidate as it ran, and its results.
#[derive(Clone, Debug, serde::Serialize)]
pub struct DrizzleCandidateResult {
    /// The candidate as requested.
    pub options: DrizzleOptions,
    /// The drop side, in source pixels, that sources without a layout took:
    /// the candidate's, or [`crate::MONOCHROME_DROP_SHRINK`] when it named
    /// none. `None` when the stack has no such source.
    pub monochrome_drop_shrink: Option<f32>,
    /// The drop side Bayer sources took: the candidate's, or
    /// [`crate::BAYER_DROP_SHRINK`]. `None` when the stack has no Bayer
    /// source.
    pub bayer_drop_shrink: Option<f32>,
    /// One result per entry of [`DrizzleEvaluation::regions`], in that
    /// order: image (NaN where the weight is 0), weight (drop area in output
    /// pixels times frame weight), `scale`, acquisition.
    #[serde(skip)]
    pub results: Vec<DrizzleResult>,
}

/// What an evaluation loaded and how long each part took. Times are wall
/// clock seconds.
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize)]
pub struct DrizzleEvaluationReport {
    /// Calls of `load`: the frame count when the integration ran in bands.
    pub registered_loads: u64,
    /// Calls of `load_source`: the frame count.
    pub source_loads: u64,
    /// The bands the integration read its scratch files in; `None` when the
    /// temporary directory could not take the frames and they were
    /// integrated whole, with `load` called again on every pass.
    pub integration_bands: Option<usize>,
    /// The integration, its `load` calls included.
    pub integration_seconds: f64,
    /// Inside `load` alone; the rejection's own time is
    /// `integration_seconds - registered_load_seconds`.
    pub registered_load_seconds: f64,
    /// Inside `load_source` alone.
    pub source_load_seconds: f64,
    /// Building maps, accumulating drops and dividing the sums; loader time
    /// excluded.
    pub drizzle_seconds: f64,
    /// Of `drizzle_seconds`, building the frames' forward maps: the part
    /// that does not shrink with a region.
    pub map_seconds: f64,
}

#[cfg(test)]
mod tests {
    use super::super::plan::DrizzleSourceFrame;
    use super::super::plan::tests::mapping;
    use super::*;
    use crate::batch::BatchFrameDiagnostics;
    use crate::{DrizzleUnsupported, StackSnapshot};

    #[test]
    fn a_kernel_word_other_than_square_is_refused() {
        assert_eq!(
            "square".parse::<crate::DrizzleKernel>().unwrap(),
            crate::DrizzleKernel::Square
        );
        assert_eq!(crate::DrizzleKernel::default().to_string(), "square");
        for word in ["gaussian", "Square", "variable-shape", ""] {
            match word.parse::<crate::DrizzleKernel>() {
                Err(Error::DrizzleUnsupported(DrizzleUnsupported::Kernel { word: refused })) => {
                    assert_eq!(refused, word)
                }
                other => panic!("{word:?} gave {other:?}"),
            }
        }
        assert_eq!(
            "gaussian"
                .parse::<crate::DrizzleKernel>()
                .unwrap_err()
                .to_string(),
            "unsupported drizzle request: kernel `gaussian`: only square drops are drizzled"
        );
    }

    fn image(width: usize, height: usize, value: f32) -> LinearImage {
        LinearImage::new(width, height, 1, vec![value; width * height]).unwrap()
    }

    fn drizzled(width: usize, height: usize, scale: u32, value: f32) -> DrizzleResult {
        DrizzleResult {
            image: image(width, height, value),
            weight: image(width, height, 1.0),
            scale,
            acquisition: Acquisition::default(),
        }
    }

    /// An evaluation of two candidates over two regions of a 4 by 3
    /// reference, as the call would return it.
    fn evaluation() -> DrizzleEvaluation {
        let regions = vec![
            ReferenceRegion {
                x: 0,
                y: 0,
                width: 4,
                height: 3,
            },
            ReferenceRegion {
                x: 1,
                y: 1,
                width: 2,
                height: 1,
            },
        ];
        let candidate = |scale: u32, drop_shrink: Option<f32>, value: f32| {
            let options = DrizzleOptions { scale, drop_shrink };
            let side = scale as usize;
            DrizzleCandidateResult {
                options,
                monochrome_drop_shrink: Some(options.shrink_for(false)),
                bayer_drop_shrink: None,
                results: vec![
                    drizzled(4 * side, 3 * side, scale, value),
                    drizzled(2 * side, side, scale, value + 0.5),
                ],
            }
        };
        DrizzleEvaluation {
            baseline: BatchStackResult {
                snapshot: StackSnapshot {
                    image: image(4, 3, 7.0),
                    variance: image(4, 3, 0.5),
                    coverage: vec![2; 12],
                    weight_sum: None,
                    rejected_samples: vec![0; 12],
                    accepted_frames: 2,
                    rejected_frames: 0,
                    acquisition: Acquisition::default(),
                },
                frames: vec![
                    BatchFrameDiagnostics {
                        finite_samples: 12,
                        integrated_samples: 12,
                    };
                    2
                ],
            },
            regions,
            candidates: vec![candidate(1, Some(0.6), 1.0), candidate(2, None, 2.0)],
            report: DrizzleEvaluationReport {
                registered_loads: 2,
                source_loads: 2,
                integration_bands: Some(1),
                integration_seconds: 0.5,
                registered_load_seconds: 0.25,
                source_load_seconds: 0.125,
                drizzle_seconds: 0.75,
                map_seconds: 0.0,
            },
            memory: DrizzleEvaluationMemory {
                baseline_bytes: 192,
                peak_bytes: 1024,
                whole_frame_fallback: true,
                ..Default::default()
            },
        }
    }

    #[test]
    fn a_result_is_found_by_candidate_and_region() {
        let evaluation = evaluation();
        let found = evaluation.result(1, 1).unwrap();
        assert_eq!((found.image.width, found.image.height), (4, 2));
        assert_eq!(found.scale, 2);
        assert_eq!(found.image.data[0], 2.5);
        assert_eq!(evaluation.result(0, 0).unwrap().image.data[0], 1.0);
        assert!(evaluation.result(2, 0).is_none());
        assert!(evaluation.result(0, 2).is_none());
    }

    #[test]
    fn an_acquisition_is_recorded_on_the_baseline_and_every_result() {
        let mut evaluation = evaluation();
        let acquisition: Acquisition =
            serde_json::from_value(serde_json::json!({ "filter": "Ha" })).unwrap();
        assert_ne!(acquisition, Acquisition::default());
        evaluation.set_acquisition(acquisition.clone());
        assert_eq!(evaluation.baseline.snapshot.acquisition, acquisition);
        for candidate in 0..2 {
            for region in 0..2 {
                assert_eq!(
                    evaluation.result(candidate, region).unwrap().acquisition,
                    acquisition
                );
            }
        }
    }

    #[test]
    fn an_evaluation_serializes_without_its_pixels() {
        let value = serde_json::to_value(evaluation()).unwrap();
        assert_eq!(
            value,
            serde_json::json!({
                "regions": [
                    { "x": 0, "y": 0, "width": 4, "height": 3 },
                    { "x": 1, "y": 1, "width": 2, "height": 1 },
                ],
                "candidates": [
                    {
                        "options": { "scale": 1, "drop_shrink": 0.6_f32 },
                        "monochrome_drop_shrink": 0.6_f32,
                        "bayer_drop_shrink": null,
                    },
                    {
                        "options": { "scale": 2, "drop_shrink": null },
                        "monochrome_drop_shrink": crate::MONOCHROME_DROP_SHRINK,
                        "bayer_drop_shrink": null,
                    },
                ],
                "report": {
                    "registered_loads": 2,
                    "source_loads": 2,
                    "integration_bands": 1,
                    "integration_seconds": 0.5,
                    "registered_load_seconds": 0.25,
                    "source_load_seconds": 0.125,
                    "drizzle_seconds": 0.75,
                    "map_seconds": 0.0,
                },
                "memory": {
                    "baseline_bytes": 192,
                    "fate_bytes": 0,
                    "integration_bytes": 0,
                    "source_bytes": 0,
                    "map_bytes": 0,
                    "accumulator_bytes": 0,
                    "peak_bytes": 1024,
                    "retained_bytes": 0,
                    "scratch_disk_bytes": 0,
                    "whole_frame_fallback": true,
                },
            })
        );
    }

    /// Loaders and a progress callback that must not be called.
    fn refused(plan: &DrizzleEvaluationPlan<'_>, stack: &BatchStackOptions) -> Error {
        evaluate_drizzle_candidates(
            plan,
            stack,
            |index| panic!("registered frame {index} was loaded"),
            |index| panic!("source {index} was loaded"),
            |pass, index, _| panic!("progress heard {pass:?} {index}"),
        )
        .expect_err("the request was served")
    }

    #[test]
    fn a_request_is_checked_and_budgeted_before_anything_loads() {
        let mappings = (0..4)
            .map(|frame| mapping(40, 30, 1, (0.5 * frame as f64, 0.0)))
            .collect::<Vec<_>>();
        let frames = mappings
            .iter()
            .map(|mapping| DrizzleSourceFrame {
                mapping,
                width: 40,
                height: 30,
                layout: None,
            })
            .collect::<Vec<_>>();
        let candidates = [DrizzleOptions {
            scale: 2,
            drop_shrink: None,
        }];
        let plan = DrizzleEvaluationPlan {
            frames: &frames,
            candidates: &candidates,
            regions: &[],
            memory_budget_bytes: None,
        };
        let stack = BatchStackOptions::default();

        // The plan's refusals, by kind.
        let none = DrizzleEvaluationPlan {
            candidates: &[],
            ..plan
        };
        assert!(matches!(
            refused(&none, &stack),
            Error::Stack(message) if message == "a drizzle evaluation needs at least one candidate"
        ));
        let mut binned = mappings[1].clone();
        binned.set_bin_factor(2);
        let mut with_binned = frames.clone();
        with_binned[1].mapping = &binned;
        let unsupported = DrizzleEvaluationPlan {
            frames: &with_binned,
            ..plan
        };
        assert!(matches!(
            refused(&unsupported, &stack),
            Error::DrizzleUnsupported(DrizzleUnsupported::BinnedMapping {
                frame: 1,
                bin_factor: 2
            })
        ));

        // The integration's options.
        let weights = BatchStackOptions {
            frame_weights: Some(vec![vec![1.0]; 3]),
            ..Default::default()
        };
        assert!(matches!(
            refused(&plan, &weights),
            Error::Stack(message) if message == "batch stack has 3 frame weights for 4 frames"
        ));

        // The budget: one byte short is refused with the estimate.
        let estimate = crate::estimate_drizzle_evaluation_memory(&plan, &stack).unwrap();
        let short = DrizzleEvaluationPlan {
            memory_budget_bytes: Some(estimate.peak_bytes - 1),
            ..plan
        };
        match refused(&short, &stack) {
            Error::DrizzleMemoryBudget {
                estimate: refused,
                budget_bytes,
            } => {
                assert_eq!(refused, estimate);
                assert_eq!(budget_bytes, estimate.peak_bytes - 1);
            }
            other => panic!("{other:?}"),
        }
    }
}
