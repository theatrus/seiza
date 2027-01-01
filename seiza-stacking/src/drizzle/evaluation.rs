//! Several drizzles of the same frames, over the whole reference grid or
//! parts of it, from one integration and one read of each source.

use super::memory::{DrizzleEvaluationMemory, estimate_for};
use super::plan::{DrizzleEvaluationPlan, Plan, frames_together};
use super::{
    DrizzleAccumulator, DrizzleFrame, DrizzleOptions, DrizzleResult, DrizzleSource, accumulate,
    share_frames,
};
use crate::batch::{
    BandedIntegration, BatchStackOptions, BatchStackPass, BatchStackResult, check_cancelled,
    integrate_registered_frames_banded_with,
};
use crate::{Acquisition, Error, LinearImage, ReferenceRegion, Result};
use std::time::Instant;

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
/// is checked before each load, between the integration's bands, before each
/// group of candidates takes a batch of sources and before each result is
/// finished, on the calling thread; while it integrates a band the
/// integration also asks it from the pool's threads, as the single call
/// does. On cancellation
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
    let memory = estimate_for(&plan, stack)?;
    plan.admit(&memory)?;
    let frame_count = plan.frames.len();
    evaluate_with(
        &plan,
        memory,
        stack,
        |load, progress| {
            integrate_registered_frames_banded_with(frame_count, stack, load, progress, true)
        },
        &mut load,
        &mut load_source,
        &mut progress,
    )
}

/// [`evaluate_drizzle_candidates`] for a plan already checked and admitted
/// at an estimate of `memory`, with the integration it follows handed in as `integrate`, which is given
/// the registered frames' loader and the progress callback to integrate
/// with. Tests hand in the whole-frame integration, which no caller can
/// force from outside.
pub(crate) fn evaluate_with(
    plan: &Plan<'_>,
    memory: DrizzleEvaluationMemory,
    stack: &BatchStackOptions,
    integrate: impl FnOnce(
        &mut dyn FnMut(usize) -> Result<LinearImage>,
        &mut dyn FnMut(BatchStackPass, usize, usize),
    ) -> Result<BandedIntegration>,
    load: &mut dyn FnMut(usize) -> Result<LinearImage>,
    load_source: &mut dyn FnMut(usize) -> Result<DrizzleSource>,
    progress: &mut dyn FnMut(BatchStackPass, usize, usize),
) -> Result<DrizzleEvaluation> {
    let (width, height, channels) = (plan.reference_width, plan.reference_height, plan.channels);
    let frame_count = plan.frames.len();

    // The one integration. Every registered frame is counted, timed and
    // held to the reference grid on every call, whichever way it runs.
    let integration_started = Instant::now();
    let mut registered_loads = 0_u64;
    let mut registered_load_seconds = 0.0_f64;
    let mut load_registered = |index: usize| {
        registered_loads += 1;
        let started = Instant::now();
        let loaded = load(index);
        registered_load_seconds += started.elapsed().as_secs_f64();
        let image = loaded?;
        if (image.width, image.height, image.channels) != (width, height, channels) {
            return Err(Error::Stack(format!(
                "registered frame {index} is {}x{}x{}, not the {width}x{height}x{channels} \
                 reference its mapping names",
                image.width, image.height, image.channels
            )));
        }
        Ok(image)
    };
    let BandedIntegration {
        result: baseline,
        fates,
        bands,
        corrections,
    } = integrate(&mut load_registered, &mut *progress)?;
    let integration_seconds = integration_started.elapsed().as_secs_f64();
    let mut fates = fates.expect("a drizzle's integration records its fates");

    // The drizzles' sums, allocated only now that the integration has let
    // its bands go: one per candidate and region, candidates outermost.
    let drizzle_started = Instant::now();
    let region_count = plan.regions.len();
    let mut accumulators = Vec::with_capacity(plan.candidates.len() * region_count);
    for candidate in plan.candidates {
        for &region in &plan.regions {
            accumulators.push(DrizzleAccumulator::for_region(
                *candidate, width, height, channels, region,
            )?);
        }
    }
    // Candidates of one scale and drop size take one set of frame maps:
    // each candidate's group, groups in order of first appearance.
    let mut keys = Vec::new();
    let groups = plan
        .candidates
        .iter()
        .map(|candidate| {
            let key = (candidate.scale, candidate.drop_shrink.map(f32::to_bits));
            keys.iter()
                .position(|known| *known == key)
                .unwrap_or_else(|| {
                    keys.push(key);
                    keys.len() - 1
                })
        })
        .collect::<Vec<_>>();

    // The single call's progress: the frames it has yet to report, spread
    // over the bands and the sources.
    let units = bands.map(|bands| bands + frame_count);
    let mut reported = 0;
    let mut report = |index: usize| match (bands, units) {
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
    let weight = |index: usize| match &stack.frame_weights {
        Some(weights) => weights[index].clone(),
        None => vec![1.0; channels],
    };
    let together = frames_together(plan.largest_source_bytes, stack.band_memory_bytes);
    let mut source_loads = 0_u64;
    let mut source_load_seconds = 0.0_f64;
    let mut map_seconds = 0.0_f64;
    let mut first = 0;
    while first < frame_count {
        check_cancelled(stack)?;
        let last = (first + together).min(frame_count);
        let mut sources = Vec::with_capacity(last - first);
        for index in first..last {
            check_cancelled(stack)?;
            report(index);
            source_loads += 1;
            let started = Instant::now();
            let loaded = load_source(index);
            source_load_seconds += started.elapsed().as_secs_f64();
            let source = loaded?;
            let described = &plan.frames[index];
            if (source.image.width, source.image.height) != (described.width, described.height)
                || source.image.channels != plan.source_channels(index)
                || source.layout != described.layout
                || source.mapping != *described.mapping
            {
                return Err(Error::Stack(format!(
                    "frame {index}'s source does not match its description"
                )));
            }
            sources.push(source);
        }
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
                panel: corrections
                    .as_ref()
                    .map(|corrections| corrections.frame(index)),
            })
            .collect::<Vec<_>>();
        let started = Instant::now();
        let shared = share_frames(&frames, (width, height, channels))?;
        map_seconds += started.elapsed().as_secs_f64();
        for group in 0..keys.len() {
            check_cancelled(stack)?;
            let mut fed = accumulators
                .iter_mut()
                .enumerate()
                .filter(|(pair, _)| groups[pair / region_count] == group)
                .map(|(_, accumulator)| accumulator)
                .collect::<Vec<_>>();
            accumulate(&mut fed, &shared)?;
        }
        first = last;
    }

    // Each drizzle's sums become its result, in candidate order and then
    // region order.
    let mut results = Vec::with_capacity(accumulators.len());
    for accumulator in accumulators {
        check_cancelled(stack)?;
        results.push(accumulator.finish()?);
    }
    let mut results = results.into_iter();
    let candidates = plan
        .candidates
        .iter()
        .zip(&plan.drop_shrinks)
        .map(|(options, shrinks)| DrizzleCandidateResult {
            options: *options,
            monochrome_drop_shrink: shrinks.monochrome,
            bayer_drop_shrink: shrinks.bayer,
            results: results.by_ref().take(region_count).collect(),
        })
        .collect();
    let drizzle_seconds = (drizzle_started.elapsed().as_secs_f64() - source_load_seconds).max(0.0);
    Ok(DrizzleEvaluation {
        baseline,
        regions: plan.regions.clone(),
        candidates,
        report: DrizzleEvaluationReport {
            registered_loads,
            source_loads,
            integration_bands: bands,
            integration_seconds,
            registered_load_seconds,
            source_load_seconds,
            drizzle_seconds,
            map_seconds,
        },
        memory,
    })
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
    /// Of `drizzle_seconds`, solving the nodes of each warped frame's
    /// forward map, once a frame whatever the candidates and regions: the
    /// part that does not shrink with a region. Near 0 without a warp.
    pub map_seconds: f64,
}

#[cfg(test)]
mod tests {
    use super::super::plan::DrizzleSourceFrame;
    use super::super::plan::tests::{RGGB, mapping, warped};
    use super::*;
    use crate::batch::BatchFrameDiagnostics;
    use crate::image::BayerLayout;
    use crate::{DrizzleUnsupported, RegisteredFrameMapping, StackSnapshot};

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

    /// The dithers of the frames below, in reference pixels.
    const DITHERS: [(f64, f64); 5] = [
        (0.0, 0.0),
        (0.5, 0.25),
        (-1.25, 0.75),
        (2.5, -1.5),
        (-0.75, -2.25),
    ];

    /// Frames a host registered itself: each calibrated source, its
    /// registered image and the mapping between them.
    struct Registered {
        sources: Vec<LinearImage>,
        registered: Vec<LinearImage>,
        mappings: Vec<RegisteredFrameMapping>,
        layout: Option<BayerLayout>,
    }

    impl Registered {
        fn count(&self) -> usize {
            self.sources.len()
        }

        fn descriptions(&self) -> Vec<DrizzleSourceFrame<'_>> {
            self.mappings
                .iter()
                .zip(&self.sources)
                .map(|(mapping, source)| DrizzleSourceFrame {
                    mapping,
                    width: source.width,
                    height: source.height,
                    layout: self.layout,
                })
                .collect()
        }

        fn source(&self, index: usize) -> DrizzleSource {
            DrizzleSource {
                image: self.sources[index].clone(),
                layout: self.layout,
                mapping: self.mappings[index].clone(),
            }
        }
    }

    /// Five 48 by 40 frames of a sloping sky with three stars and a little
    /// noise, each moved by its entry of [`DITHERS`], with a bright trail
    /// along source row 17 of the third: monochrome for one channel, colour
    /// for three, mosaics when `layout` is given, and bent when `warp`.
    fn registered(channels: usize, layout: Option<BayerLayout>, warp: bool) -> Registered {
        const WIDTH: usize = 48;
        const HEIGHT: usize = 40;
        const STARS: [(f64, f64, f64); 3] = [
            (11.3, 9.6, 900.0),
            (30.7, 21.2, 1500.0),
            (40.1, 33.4, 600.0),
        ];
        let whole = ReferenceRegion {
            x: 0,
            y: 0,
            width: WIDTH,
            height: HEIGHT,
        };
        let mut frames = Registered {
            sources: Vec::new(),
            registered: Vec::new(),
            mappings: Vec::new(),
            layout,
        };
        for (frame, &(dx, dy)) in DITHERS.iter().enumerate() {
            let mut frame_mapping = mapping(WIDTH, HEIGHT, channels, (dx, dy));
            if warp {
                frame_mapping = warped(&frame_mapping);
            }
            let mut data = Vec::with_capacity(WIDTH * HEIGHT * channels);
            for index in 0..WIDTH * HEIGHT {
                let (x, y) = ((index % WIDTH) as f64 + dx, (index / WIDTH) as f64 + dy);
                let light = STARS
                    .iter()
                    .map(|&(star_x, star_y, flux)| {
                        flux * (-((x - star_x).powi(2) + (y - star_y).powi(2)) / 3.0).exp()
                    })
                    .sum::<f64>();
                let trail = if frame == 2 && index / WIDTH == 17 {
                    2_000.0
                } else {
                    0.0
                };
                for channel in 0..channels {
                    let hash = ((index * channels + channel) as u64)
                        .wrapping_mul(0x9e37_79b9_7f4a_7c15)
                        .wrapping_add((frame as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9));
                    let noise = ((hash >> 40) as f64 / (1_u64 << 24) as f64 - 0.5) * 4.0;
                    let sky = 100.0 + 50.0 * channel as f64 + 0.3 * x + 0.2 * y;
                    data.push((sky + light + trail + noise) as f32);
                }
            }
            let full = LinearImage::new(WIDTH, HEIGHT, channels, data).unwrap();
            frames
                .registered
                .push(frame_mapping.extract_region(&full, whole).unwrap());
            frames.sources.push(match layout {
                Some(layout) => LinearImage::new(
                    WIDTH,
                    HEIGHT,
                    1,
                    (0..WIDTH * HEIGHT)
                        .map(|index| {
                            full.data[index * 3 + layout.channel_at(index % WIDTH, index / WIDTH)]
                        })
                        .collect(),
                )
                .unwrap(),
                None => full,
            });
            frames.mappings.push(frame_mapping);
        }
        frames
    }

    fn region(x: usize, y: usize, width: usize, height: usize) -> ReferenceRegion {
        ReferenceRegion {
            x,
            y,
            width,
            height,
        }
    }

    fn candidate(scale: u32, drop_shrink: Option<f32>) -> DrizzleOptions {
        DrizzleOptions { scale, drop_shrink }
    }

    /// Integration options that keep the frames in a scratch directory, so
    /// that they are integrated in bands whatever the temporary directory
    /// holds.
    fn banded(scratch: &tempfile::TempDir) -> BatchStackOptions {
        BatchStackOptions {
            scratch_directory: Some(scratch.path().to_path_buf()),
            ..Default::default()
        }
    }

    /// How an evaluation's frames are integrated.
    #[derive(Clone, Copy, Debug, PartialEq)]
    enum Integration {
        /// From scratch files, a band at a time: what the public call does.
        Banded,
        /// Whole frames on every pass: what it falls back to.
        Whole,
    }

    /// [`evaluate_with`] over `frames`, with loaders and a progress callback
    /// that tell `heard` what they were asked for.
    fn evaluate_hearing(
        frames: &Registered,
        candidates: &[DrizzleOptions],
        regions: &[ReferenceRegion],
        stack: &BatchStackOptions,
        integration: Integration,
        heard: &mut dyn FnMut(Heard),
    ) -> Result<DrizzleEvaluation> {
        let descriptions = frames.descriptions();
        let plan = Plan::new(&DrizzleEvaluationPlan {
            frames: &descriptions,
            candidates,
            regions,
            memory_budget_bytes: None,
        })?;
        let count = frames.count();
        let heard = std::cell::RefCell::new(heard);
        let tell = |event: Heard| (*heard.borrow_mut())(event);
        evaluate_with(
            &plan,
            estimate_for(&plan, stack)?,
            stack,
            |load, progress| {
                let integrated = match integration {
                    Integration::Banded => {
                        integrate_registered_frames_banded_with(count, stack, load, progress, true)
                    }
                    Integration::Whole => crate::batch::integrate_registered_frames_whole_with(
                        count, stack, load, progress, true,
                    ),
                };
                tell(Heard::Integrated);
                integrated
            },
            &mut |index| {
                tell(Heard::Registered(index));
                Ok(frames.registered[index].clone())
            },
            &mut |index| {
                tell(Heard::Source(index));
                Ok(frames.source(index))
            },
            &mut |pass, index, total| tell(Heard::Progress(pass, index, total)),
        )
    }

    /// What an evaluation asked of its caller, in the order it asked.
    #[derive(Clone, Copy, Debug, PartialEq)]
    enum Heard {
        /// `load` was called for a frame.
        Registered(usize),
        /// The integration returned.
        Integrated,
        /// `load_source` was called for a frame.
        Source(usize),
        /// `progress` was called.
        Progress(BatchStackPass, usize, usize),
        /// The cancel signal was asked, and whether it said to stop.
        Asked(bool),
    }

    fn evaluate(
        frames: &Registered,
        candidates: &[DrizzleOptions],
        regions: &[ReferenceRegion],
        stack: &BatchStackOptions,
        integration: Integration,
    ) -> DrizzleEvaluation {
        evaluate_hearing(frames, candidates, regions, stack, integration, &mut |_| {}).unwrap()
    }

    /// The integration and the drizzle the single call makes of `frames`,
    /// and the progress it reports.
    fn single(
        frames: &Registered,
        options: DrizzleOptions,
        stack: &BatchStackOptions,
    ) -> (
        BatchStackResult,
        DrizzleResult,
        Vec<(BatchStackPass, usize, usize)>,
    ) {
        let mut heard = Vec::new();
        let (integration, drizzle) = crate::integrate_and_drizzle_registered_frames_banded(
            frames.count(),
            stack,
            &options,
            |index| Ok(frames.registered[index].clone()),
            |index| Ok(frames.source(index)),
            |pass, index, total| heard.push((pass, index, total)),
        )
        .unwrap();
        (integration, drizzle, heard)
    }

    fn bits(values: &[f32]) -> Vec<u32> {
        values.iter().map(|value| value.to_bits()).collect()
    }

    /// `actual` is the part of `whole` over `region`, to the bit: image,
    /// weights, and so the uncovered samples.
    fn assert_is_the_crop(
        actual: &DrizzleResult,
        whole: &DrizzleResult,
        region: ReferenceRegion,
        what: &str,
    ) {
        let scale = whole.scale as usize;
        let window = ReferenceRegion {
            x: region.x * scale,
            y: region.y * scale,
            width: region.width * scale,
            height: region.height * scale,
        };
        assert_eq!(actual.scale, whole.scale, "{what}");
        for (name, actual, whole) in [
            ("image", &actual.image, &whole.image),
            ("weight", &actual.weight, &whole.weight),
        ] {
            let expected = whole.crop(window).unwrap();
            assert_eq!(
                (actual.width, actual.height, actual.channels),
                (expected.width, expected.height, expected.channels),
                "{what}: {name}"
            );
            assert!(
                bits(&actual.data) == bits(&expected.data),
                "{what}: the {name} differs"
            );
        }
    }

    fn assert_same_baseline(actual: &BatchStackResult, expected: &BatchStackResult, what: &str) {
        let (actual_stack, expected_stack) = (&actual.snapshot, &expected.snapshot);
        assert!(
            bits(&actual_stack.image.data) == bits(&expected_stack.image.data),
            "{what}: image"
        );
        assert!(
            bits(&actual_stack.variance.data) == bits(&expected_stack.variance.data),
            "{what}: variance"
        );
        assert_eq!(actual_stack.coverage, expected_stack.coverage, "{what}");
        assert_eq!(
            actual_stack.rejected_samples, expected_stack.rejected_samples,
            "{what}"
        );
        assert_eq!(
            actual_stack.weight_sum.as_deref().map(bits),
            expected_stack.weight_sum.as_deref().map(bits),
            "{what}"
        );
        assert_eq!(
            (actual_stack.accepted_frames, actual_stack.rejected_frames),
            (
                expected_stack.accepted_frames,
                expected_stack.rejected_frames
            ),
            "{what}"
        );
        assert_eq!(actual.frames.len(), expected.frames.len(), "{what}");
        for (actual, expected) in actual.frames.iter().zip(&expected.frames) {
            assert_eq!(
                (actual.finite_samples, actual.integrated_samples),
                (expected.finite_samples, expected.integrated_samples),
                "{what}"
            );
        }
    }

    /// Candidates that share a scale and a drop size, that share a scale
    /// alone, that are equal, and that name no drop size; regions that
    /// overlap, that are equal, and that are the whole grid.
    #[test]
    fn every_candidate_and_region_is_the_single_call_s_in_request_order() {
        let scratch = tempfile::tempdir().unwrap();
        let stack = banded(&scratch);
        let candidates = [
            candidate(2, Some(0.6)),
            candidate(1, None),
            candidate(2, Some(1.0)),
            candidate(2, Some(0.6)),
            candidate(3, None),
            candidate(1, Some(0.9)),
        ];
        let regions = [
            region(5, 7, 9, 11),
            region(0, 0, 48, 40),
            region(10, 12, 20, 6),
            region(5, 7, 9, 11),
            region(47, 39, 1, 1),
        ];
        for (name, frames) in [
            ("monochrome", registered(1, None, false)),
            ("warped colour", registered(3, None, true)),
            ("mosaics", registered(3, Some(RGGB), false)),
        ] {
            let evaluation = evaluate(&frames, &candidates, &regions, &stack, Integration::Banded);
            assert_eq!(evaluation.regions, regions, "{name}");
            assert_eq!(evaluation.candidates.len(), candidates.len(), "{name}");
            let mut rejected = 0;
            for (index, options) in candidates.iter().enumerate() {
                let (baseline, whole, _) = single(&frames, *options, &stack);
                assert_same_baseline(&evaluation.baseline, &baseline, name);
                rejected = baseline
                    .snapshot
                    .rejected_samples
                    .iter()
                    .filter(|&&count| count > 0)
                    .count();
                let result = &evaluation.candidates[index];
                assert_eq!(result.options, *options, "{name}");
                assert_eq!(
                    (result.monochrome_drop_shrink, result.bayer_drop_shrink),
                    match frames.layout {
                        None => (Some(options.shrink_for(false)), None),
                        Some(_) => (None, Some(options.shrink_for(true))),
                    },
                    "{name}"
                );
                assert_eq!(result.results.len(), regions.len(), "{name}");
                for (at, &region) in regions.iter().enumerate() {
                    let what = format!("{name}, candidate {index}, region {at}");
                    assert_is_the_crop(
                        evaluation.result(index, at).unwrap(),
                        &whole,
                        region,
                        &what,
                    );
                }
            }
            // The trail was rejected, so the fates the drizzles shared were
            // not all alike.
            assert!(rejected >= 30, "{name}: {rejected}");
            assert_eq!(
                (
                    evaluation.report.registered_loads,
                    evaluation.report.source_loads
                ),
                (5, 5),
                "{name}"
            );
            assert!(evaluation.report.integration_bands.is_some(), "{name}");
        }
        assert_eq!(std::fs::read_dir(scratch.path()).unwrap().count(), 0);
    }

    /// The estimate an evaluation returns is the one its plan is admitted
    /// under.
    #[test]
    fn an_evaluation_carries_its_estimate() {
        let frames = registered(1, None, false);
        let candidates = [candidate(2, None)];
        let regions = [region(3, 4, 10, 8)];
        let stack = BatchStackOptions::default();
        let evaluation = evaluate(&frames, &candidates, &regions, &stack, Integration::Banded);
        let descriptions = frames.descriptions();
        let estimate = crate::estimate_drizzle_evaluation_memory(
            &DrizzleEvaluationPlan {
                frames: &descriptions,
                candidates: &candidates,
                regions: &regions,
                memory_budget_bytes: None,
            },
            &stack,
        )
        .unwrap();
        assert_eq!(evaluation.memory, estimate);
        assert_eq!(estimate.accumulator_bytes, 8 * 20 * 16);
    }

    /// The integration no caller can force: whole frames, loaded again on
    /// every pass. The evaluation serves it, says so, and still reads each
    /// source once.
    #[test]
    fn whole_frame_integration_is_reported() {
        let scratch = tempfile::tempdir().unwrap();
        let stack = banded(&scratch);
        let candidates = [candidate(2, Some(0.6)), candidate(1, None)];
        let regions = [region(0, 0, 48, 40), region(20, 10, 17, 13)];
        for frames in [registered(1, None, false), registered(3, Some(RGGB), true)] {
            let mut heard = Vec::new();
            let whole = evaluate_hearing(
                &frames,
                &candidates,
                &regions,
                &stack,
                Integration::Whole,
                &mut |event| heard.push(event),
            )
            .unwrap();
            assert_eq!(whole.report.integration_bands, None);
            assert_eq!(whole.report.registered_loads, 3 * 5);
            assert_eq!(whole.report.source_loads, 5);
            // Every pass loads every frame, and is heard before it does;
            // then each source is read once, with its frame heard once more.
            let passes = [
                BatchStackPass::Estimate,
                BatchStackPass::Refine,
                BatchStackPass::Integrate,
            ];
            let mut expected = passes
                .into_iter()
                .flat_map(|pass| {
                    (0..5).flat_map(move |index| {
                        [Heard::Progress(pass, index, 5), Heard::Registered(index)]
                    })
                })
                .collect::<Vec<_>>();
            expected.push(Heard::Integrated);
            expected.extend((0..5).flat_map(|index| {
                [
                    Heard::Progress(BatchStackPass::Integrate, index, 5),
                    Heard::Source(index),
                ]
            }));
            assert_eq!(heard, expected);

            let banded = evaluate(&frames, &candidates, &regions, &stack, Integration::Banded);
            assert!(banded.report.integration_bands.is_some());
            assert_eq!(banded.report.registered_loads, 5);
            assert_same_baseline(&whole.baseline, &banded.baseline, "whole against banded");
            for candidate in 0..candidates.len() {
                for (at, &region) in regions.iter().enumerate() {
                    let (whole, banded) = (
                        whole.result(candidate, at).unwrap(),
                        banded.result(candidate, at).unwrap(),
                    );
                    let here = ReferenceRegion {
                        x: 0,
                        y: 0,
                        ..region
                    };
                    assert_is_the_crop(whole, banded, here, "whole against banded");
                }
            }
        }
    }

    /// Each registered frame and each source is asked for once, in order,
    /// however many sources are held together, and the progress is the
    /// single call's.
    #[test]
    fn each_frame_is_loaded_once_in_order_and_reported_as_the_single_call_reports() {
        let scratch = tempfile::tempdir().unwrap();
        let frames = registered(1, None, false);
        let candidates = [candidate(2, Some(0.6)), candidate(1, None)];
        let regions = [region(4, 4, 12, 9)];
        let source_bytes = 48 * 40 * 4;
        let mut results = Vec::new();
        // Four sources together, two, and one.
        for band_memory_bytes in [1 << 30, 2 * 2 * source_bytes, 1] {
            let stack = BatchStackOptions {
                band_memory_bytes,
                ..banded(&scratch)
            };
            let mut heard = Vec::new();
            let evaluation = evaluate_hearing(
                &frames,
                &candidates,
                &regions,
                &stack,
                Integration::Banded,
                &mut |event| heard.push(event),
            )
            .unwrap();
            let loads = |wanted: fn(usize) -> Heard| {
                (0..5)
                    .map(|index| {
                        heard
                            .iter()
                            .filter(|&&event| event == wanted(index))
                            .count()
                    })
                    .collect::<Vec<_>>()
            };
            assert_eq!(loads(Heard::Registered), [1; 5]);
            assert_eq!(loads(Heard::Source), [1; 5]);
            let order = |wanted: fn(&Heard) -> Option<usize>| {
                heard.iter().filter_map(wanted).collect::<Vec<_>>()
            };
            assert_eq!(
                order(|event| match event {
                    Heard::Registered(index) => Some(*index),
                    _ => None,
                }),
                [0, 1, 2, 3, 4]
            );
            assert_eq!(
                order(|event| match event {
                    Heard::Source(index) => Some(*index),
                    _ => None,
                }),
                [0, 1, 2, 3, 4]
            );
            // Every source is read after the integration.
            let integrated = heard
                .iter()
                .position(|&event| event == Heard::Integrated)
                .unwrap();
            assert!(
                heard[..integrated]
                    .iter()
                    .all(|event| !matches!(event, Heard::Source(_)))
            );
            assert!(
                heard[integrated..]
                    .iter()
                    .all(|event| !matches!(event, Heard::Registered(_)))
            );
            assert_eq!(
                (
                    evaluation.report.registered_loads,
                    evaluation.report.source_loads
                ),
                (5, 5)
            );

            let (_, _, single_progress) = single(&frames, candidates[0], &stack);
            let progress = heard
                .iter()
                .filter_map(|event| match event {
                    Heard::Progress(pass, index, total) => Some((*pass, *index, *total)),
                    _ => None,
                })
                .collect::<Vec<_>>();
            assert_eq!(progress, single_progress);
            assert_eq!(
                progress
                    .iter()
                    .filter(|(pass, _, _)| *pass == BatchStackPass::Estimate)
                    .count(),
                5
            );
            results.push(evaluation);
        }
        // How many sources are held together changes no result.
        for other in &results[1..] {
            for candidate in 0..candidates.len() {
                let (first, other) = (
                    results[0].result(candidate, 0).unwrap(),
                    other.result(candidate, 0).unwrap(),
                );
                assert!(bits(&first.image.data) == bits(&other.image.data));
                assert!(bits(&first.weight.data) == bits(&other.weight.data));
            }
        }
    }

    /// The error of an evaluation whose loaders answer through `registered`
    /// and `source`, and the sources it asked for.
    fn refusal(
        frames: &Registered,
        described: &[DrizzleSourceFrame<'_>],
        registered: impl Fn(usize) -> LinearImage,
        source: impl Fn(usize) -> DrizzleSource,
    ) -> (Error, Vec<usize>) {
        let candidates = [candidate(2, None), candidate(1, Some(0.7))];
        let regions = [region(2, 3, 8, 8)];
        let plan = Plan::new(&DrizzleEvaluationPlan {
            frames: described,
            candidates: &candidates,
            regions: &regions,
            memory_budget_bytes: None,
        })
        .unwrap();
        let stack = BatchStackOptions::default();
        let count = frames.count();
        let mut asked = Vec::new();
        let error = evaluate_with(
            &plan,
            estimate_for(&plan, &stack).unwrap(),
            &stack,
            |load, progress| {
                integrate_registered_frames_banded_with(count, &stack, load, progress, true)
            },
            &mut |index| Ok(registered(index)),
            &mut |index| {
                asked.push(index);
                Ok(source(index))
            },
            &mut |_, _, _| {},
        )
        .expect_err("the evaluation was served");
        (error, asked)
    }

    #[test]
    fn a_registered_frame_of_another_shape_is_refused() {
        let frames = registered(1, None, false);
        let colour = registered(3, None, false);
        let descriptions = frames.descriptions();
        for (bad, message) in [
            (
                LinearImage::new(47, 40, 1, vec![1.0; 47 * 40]).unwrap(),
                "registered frame 3 is 47x40x1, not the 48x40x1 reference its mapping names",
            ),
            (
                LinearImage::new(48, 41, 1, vec![1.0; 48 * 41]).unwrap(),
                "registered frame 3 is 48x41x1, not the 48x40x1 reference its mapping names",
            ),
            (
                colour.registered[3].clone(),
                "registered frame 3 is 48x40x3, not the 48x40x1 reference its mapping names",
            ),
        ] {
            let (error, asked) = refusal(
                &frames,
                &descriptions,
                |index| {
                    if index == 3 {
                        bad.clone()
                    } else {
                        frames.registered[index].clone()
                    }
                },
                |index| frames.source(index),
            );
            assert!(
                matches!(&error, Error::Stack(refused) if refused == message),
                "{error}"
            );
            assert!(asked.is_empty());
        }
        // The first frame is held to the reference too: frames that agree
        // with one another and not with their mappings are refused.
        let (error, _) = refusal(
            &frames,
            &descriptions,
            |_| LinearImage::new(47, 40, 1, vec![1.0; 47 * 40]).unwrap(),
            |index| frames.source(index),
        );
        assert!(
            matches!(&error, Error::Stack(refused) if refused.starts_with("registered frame 0 is 47x40x1")),
            "{error}"
        );
    }

    #[test]
    fn a_source_unlike_its_description_is_refused_by_its_frame() {
        let refused_at = |error: &Error, frame: usize| {
            matches!(
                error,
                Error::Stack(message)
                    if *message == format!("frame {frame}'s source does not match its description")
            )
        };

        // Another size, and another channel count.
        let frames = registered(1, None, false);
        let colour = registered(3, None, false);
        let descriptions = frames.descriptions();
        let narrow = LinearImage::new(47, 40, 1, vec![100.0; 47 * 40]).unwrap();
        let tall = LinearImage::new(48, 41, 1, vec![100.0; 48 * 41]).unwrap();
        for (frame, image) in [(0, &narrow), (2, &tall), (4, &colour.sources[4])] {
            let (error, asked) = refusal(
                &frames,
                &descriptions,
                |index| frames.registered[index].clone(),
                |index| DrizzleSource {
                    image: if index == frame {
                        image.clone()
                    } else {
                        frames.sources[index].clone()
                    },
                    ..frames.source(index)
                },
            );
            assert!(refused_at(&error, frame), "{error}");
            // No source after the refused one was read.
            assert_eq!(asked, (0..=frame).collect::<Vec<_>>());
        }

        // Another mapping: a neighbour's, or the same with another
        // normalization.
        let mut renormalized = frames.mappings[1].clone();
        renormalized = renormalized
            .with_normalization(
                serde_json::from_value(serde_json::json!({
                    "schema_version": 1,
                    "width": 48,
                    "height": 40,
                    "channels": 1,
                    "tile_size": 48,
                    "columns": 1,
                    "rows": 1,
                    "gains": [1.01],
                    "offsets": [0.0],
                }))
                .unwrap(),
            )
            .unwrap();
        for other in [frames.mappings[2].clone(), renormalized] {
            let (error, asked) = refusal(
                &frames,
                &descriptions,
                |index| frames.registered[index].clone(),
                |index| DrizzleSource {
                    mapping: if index == 1 {
                        other.clone()
                    } else {
                        frames.mappings[index].clone()
                    },
                    ..frames.source(index)
                },
            );
            assert!(refused_at(&error, 1), "{error}");
            assert_eq!(asked, [0, 1]);
        }

        // Another layout: a mosaic that starts a column further on, a mosaic
        // described as none, and none described as a mosaic.
        let mosaics = registered(3, Some(RGGB), false);
        let descriptions = mosaics.descriptions();
        let moved = BayerLayout {
            x_offset: 1,
            ..RGGB
        };
        for layout in [Some(moved), None] {
            let (error, _) = refusal(
                &mosaics,
                &descriptions,
                |index| mosaics.registered[index].clone(),
                |index| DrizzleSource {
                    layout: if index == 3 { layout } else { Some(RGGB) },
                    ..mosaics.source(index)
                },
            );
            assert!(refused_at(&error, 3), "{error}");
        }
        let descriptions = colour.descriptions();
        let (error, _) = refusal(
            &colour,
            &descriptions,
            |index| colour.registered[index].clone(),
            |index| {
                if index == 2 {
                    mosaics.source(index)
                } else {
                    colour.source(index)
                }
            },
        );
        assert!(refused_at(&error, 2), "{error}");
    }

    /// A loader's own error comes back as it was given.
    #[test]
    fn a_loader_s_error_is_returned_unchanged() {
        let frames = registered(1, None, false);
        let descriptions = frames.descriptions();
        let candidates = [candidate(2, None)];
        let plan = Plan::new(&DrizzleEvaluationPlan {
            frames: &descriptions,
            candidates: &candidates,
            regions: &[],
            memory_budget_bytes: None,
        })
        .unwrap();
        let stack = BatchStackOptions::default();
        for (registered_fails, source_fails) in [(Some(2), None), (None, Some(4))] {
            let mut sources = 0;
            let error = evaluate_with(
                &plan,
                estimate_for(&plan, &stack).unwrap(),
                &stack,
                |load, progress| {
                    integrate_registered_frames_banded_with(5, &stack, load, progress, true)
                },
                &mut |index| {
                    if registered_fails == Some(index) {
                        return Err(Error::InvalidImage(format!("light {index} is gone")));
                    }
                    Ok(frames.registered[index].clone())
                },
                &mut |index| {
                    sources += 1;
                    if source_fails == Some(index) {
                        return Err(Error::Calibration(format!("source {index} is gone")));
                    }
                    Ok(frames.source(index))
                },
                &mut |_, _, _| {},
            )
            .expect_err("the evaluation was served");
            match (registered_fails, error) {
                (Some(_), Error::InvalidImage(message)) => {
                    assert_eq!(message, "light 2 is gone");
                    assert_eq!(sources, 0);
                }
                (None, Error::Calibration(message)) => {
                    assert_eq!(message, "source 4 is gone");
                    assert_eq!(sources, 5);
                }
                (_, other) => panic!("{other:?}"),
            }
        }
    }

    /// An evaluation's cancel signal is asked, after the integration, before
    /// each batch of sources, before each source, before each group of
    /// candidates takes a batch and before each result is finished, and at
    /// no other point. Raised at any of them, or anywhere in the
    /// integration, it stops the evaluation there.
    #[test]
    fn cancelling_at_any_point_stops_the_evaluation_there() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::sync::{Arc, Mutex};

        let scratch = tempfile::tempdir().unwrap();
        let frames = registered(1, None, false);
        // Three groups: two candidates share a scale and a drop size.
        let candidates = [
            candidate(2, Some(0.6)),
            candidate(1, None),
            candidate(2, Some(0.6)),
            candidate(2, Some(0.7)),
        ];
        let regions = [region(4, 4, 12, 9), region(0, 0, 48, 40)];
        let source_bytes = 48 * 40 * 4;
        for (integration, band_memory_bytes, batches) in [
            (Integration::Banded, 2 * 2 * source_bytes, vec![2, 2, 1]),
            (Integration::Banded, 1 << 30, vec![4, 1]),
            (Integration::Whole, 1, vec![1; 5]),
        ] {
            // What the signal is asked after the integration, when it never
            // says to stop.
            let mut expected = Vec::new();
            let mut index = 0;
            for &batch in &batches {
                expected.push(Heard::Asked(false));
                for _ in 0..batch {
                    expected.push(Heard::Asked(false));
                    expected.push(Heard::Progress(BatchStackPass::Integrate, index, 5));
                    expected.push(Heard::Source(index));
                    index += 1;
                }
                expected.extend([Heard::Asked(false); 3]);
            }
            expected.extend([Heard::Asked(false); 8]);

            // The signal says to stop from the `stop`-th time it is asked.
            let run = |stop: usize| {
                let events = Arc::new(Mutex::new(Vec::new()));
                let asked = Arc::new(AtomicUsize::new(0));
                let stack = BatchStackOptions {
                    band_memory_bytes,
                    cancel: Some(crate::CancelSignal::new({
                        let (events, asked) = (Arc::clone(&events), Arc::clone(&asked));
                        move || {
                            let stopped = asked.fetch_add(1, Ordering::SeqCst) >= stop;
                            events.lock().unwrap().push(Heard::Asked(stopped));
                            stopped
                        }
                    })),
                    ..banded(&scratch)
                };
                let result = evaluate_hearing(
                    &frames,
                    &candidates,
                    &regions,
                    &stack,
                    integration,
                    &mut |event| events.lock().unwrap().push(event),
                );
                let events = events.lock().unwrap().clone();
                (result, events)
            };

            let (result, events) = run(usize::MAX);
            let complete = result.unwrap();
            let integrated = events
                .iter()
                .position(|&event| event == Heard::Integrated)
                .unwrap();
            let after = events[integrated + 1..]
                .iter()
                .filter(|event| {
                    // With bands, a source's progress depends on how many
                    // there were; the loads and the questions do not.
                    integration == Integration::Whole || !matches!(event, Heard::Progress(..))
                })
                .copied()
                .collect::<Vec<_>>();
            let expected = expected
                .into_iter()
                .filter(|event| {
                    integration == Integration::Whole || !matches!(event, Heard::Progress(..))
                })
                .collect::<Vec<_>>();
            assert_eq!(after, expected, "{integration:?}, {band_memory_bytes}");
            let asked = |events: &[Heard]| {
                events
                    .iter()
                    .filter(|event| matches!(event, Heard::Asked(_)))
                    .count()
            };
            let (before, total) = (asked(&events[..integrated]), asked(&events));
            assert!(before >= 10, "{before}");

            // Stopped at each question after the integration, and at a
            // spread of those inside it: no result, nothing loaded after the
            // signal first said to stop, and no scratch file left.
            let stops = (0..before)
                .step_by(before / 7)
                .chain(before..total)
                .collect::<Vec<_>>();
            for stop in stops {
                let (result, events) = run(stop);
                assert!(
                    matches!(result, Err(Error::Cancelled)),
                    "{integration:?}, stopped at {stop} of {total}"
                );
                let stopped = events
                    .iter()
                    .position(|&event| event == Heard::Asked(true))
                    .unwrap();
                assert!(
                    events[stopped..]
                        .iter()
                        .all(|event| !matches!(event, Heard::Registered(_) | Heard::Source(_))),
                    "{integration:?}, stopped at {stop}: {:?}",
                    &events[stopped..]
                );
                if stop >= before {
                    // After the integration the signal is asked on the
                    // calling thread alone: once it says to stop, nothing
                    // more is reported and it is not asked again.
                    assert_eq!(events.len(), stopped + 1, "stopped at {stop}");
                    assert_eq!(asked(&events), stop + 1, "stopped at {stop}");
                }
                assert_eq!(std::fs::read_dir(scratch.path()).unwrap().count(), 0);
            }
            // Asked once more than it was ever asked, it stops nothing.
            let (result, _) = run(total);
            let unstopped = result.unwrap();
            for candidate in 0..candidates.len() {
                for region in 0..regions.len() {
                    let (unstopped, complete) = (
                        unstopped.result(candidate, region).unwrap(),
                        complete.result(candidate, region).unwrap(),
                    );
                    assert!(bits(&unstopped.image.data) == bits(&complete.image.data));
                }
            }
        }
    }

    /// The report's times: the integration holds its loads, and the drizzle
    /// leaves the source loads out.
    #[test]
    fn the_report_times_each_part_apart() {
        let frames = registered(1, None, true);
        let descriptions = frames.descriptions();
        let candidates = [candidate(2, None)];
        let plan = Plan::new(&DrizzleEvaluationPlan {
            frames: &descriptions,
            candidates: &candidates,
            regions: &[],
            memory_budget_bytes: None,
        })
        .unwrap();
        let stack = BatchStackOptions::default();
        let pause = std::time::Duration::from_millis(30);
        let started = Instant::now();
        let evaluation = evaluate_with(
            &plan,
            estimate_for(&plan, &stack).unwrap(),
            &stack,
            |load, progress| {
                integrate_registered_frames_banded_with(5, &stack, load, progress, true)
            },
            &mut |index| {
                std::thread::sleep(pause);
                Ok(frames.registered[index].clone())
            },
            &mut |index| {
                std::thread::sleep(pause);
                Ok(frames.source(index))
            },
            &mut |_, _, _| {},
        )
        .unwrap();
        let elapsed = started.elapsed().as_secs_f64();
        let report = evaluation.report;
        let loads = 5.0 * pause.as_secs_f64();
        assert!(report.registered_load_seconds >= loads, "{report:?}");
        assert!(report.source_load_seconds >= loads, "{report:?}");
        assert!(
            report.integration_seconds >= report.registered_load_seconds,
            "{report:?}"
        );
        assert!(report.map_seconds > 0.0, "{report:?}");
        assert!(report.drizzle_seconds >= report.map_seconds, "{report:?}");
        // Counted once each: were the source loads inside the drizzle's
        // time too, the parts would pass the whole by those 150 ms.
        let parts =
            report.integration_seconds + report.source_load_seconds + report.drizzle_seconds;
        assert!(parts <= elapsed + 1.0e-3, "{report:?} in {elapsed}");
    }
}
