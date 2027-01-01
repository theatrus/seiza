//! What a drizzle evaluation plans to hold, worked out before anything is
//! loaded or allocated.

use super::plan::{DrizzleEvaluationPlan, Plan, buffer_bytes, frames_together, overflow};
use super::{DropShape, GRID_STEP};
use crate::batch::{BatchStackOptions, band_rows};
use crate::{Error, Result};

/// The memory [`crate::evaluate_drizzle_candidates`] would plan to hold for
/// `plan` under `stack`, after the same checks, in checked arithmetic,
/// without loading or allocating anything. The plan's budget is not applied:
/// the estimate is returned whether or not it is over.
pub fn estimate_drizzle_evaluation_memory(
    plan: &DrizzleEvaluationPlan<'_>,
    stack: &BatchStackOptions,
) -> Result<DrizzleEvaluationMemory> {
    estimate_for(&Plan::new(plan)?, stack)
}

/// What a drizzle evaluation plans to hold, in bytes, as upper estimates.
/// Not counted: the host's loaders, allocator overhead, thread stacks,
/// per-frame tables under a megabyte, and copies a binding makes of a result.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize)]
pub struct DrizzleEvaluationMemory {
    /// The integration's outputs, kept to the end: 16 bytes per reference
    /// sample, 20 with frame weights or mosaic panels.
    pub baseline_bytes: u64,
    /// Every frame's sample fates, a quarter of a byte per reference sample
    /// per frame, and one frame's again while they are packed.
    pub fate_bytes: u64,
    /// The most the integration holds beyond its outputs and the fates: two
    /// bands of every frame within
    /// [`BatchStackOptions::band_memory_bytes`] and the frame being loaded,
    /// and with mosaic panels 128 MiB more for the samples their backgrounds
    /// are matched from. When whole frames may be integrated instead
    /// ([`Self::whole_frame_fallback`]), what that holds if it is more: 36
    /// bytes per reference sample and one bit per sample per frame, or with
    /// panels a frame and two sets of their samples.
    pub integration_bytes: u64,
    /// The calibrated sources held together while they are drizzled.
    pub source_bytes: u64,
    /// The resident sources' forward maps.
    pub map_bytes: u64,
    /// Every result's sums and weights, 8 bytes per output sample, which
    /// become the results themselves.
    pub accumulator_bytes: u64,
    /// The most held at once, at any stage: what a budget is compared with.
    pub peak_bytes: u64,
    /// What the returned evaluation holds: the baseline and every result.
    pub retained_bytes: u64,
    /// Scratch files the banded integration writes, on disk.
    pub scratch_disk_bytes: u64,
    /// Whether `integration_bytes` allows for integrating whole frames,
    /// which can happen when no scratch directory is named.
    pub whole_frame_fallback: bool,
}

/// The estimate for a plan that passed [`Plan::new`], once `stack` is
/// checked for its frames as the integration checks it: what
/// [`estimate_drizzle_evaluation_memory`] returns and what
/// [`crate::evaluate_drizzle_candidates`] holds to the plan's budget.
pub(crate) fn estimate_for(
    plan: &Plan<'_>,
    stack: &BatchStackOptions,
) -> Result<DrizzleEvaluationMemory> {
    crate::batch::validate_options(plan.frames.len(), stack)?;
    // The integration refuses these as it takes each frame; here they are
    // refused before the first is loaded.
    for (index, weights) in stack.frame_weights.iter().flatten().enumerate() {
        if weights.len() != plan.channels {
            return Err(Error::Stack(format!(
                "frame {index} has {} weights for {} channel(s)",
                weights.len(),
                plan.channels
            )));
        }
    }

    let mut largest_map_nodes = 0;
    for frame in plan.frames {
        if frame.mapping.warp().is_some() {
            let along = |pixels: usize| (pixels.div_ceil(GRID_STEP) as u64).checked_add(1);
            let nodes = along(frame.width)
                .zip(along(frame.height))
                .and_then(|(columns, rows)| columns.checked_mul(rows))
                .ok_or_else(overflow)?;
            largest_map_nodes = largest_map_nodes.max(nodes);
        }
    }
    let scales = plan
        .candidates
        .iter()
        .map(|candidate| u64::from(candidate.scale))
        .collect::<Vec<_>>();
    let regions = plan
        .regions
        .iter()
        .map(|region| (region.width as u64, region.height as u64))
        .collect::<Vec<_>>();
    estimate(&Sizes {
        reference: (
            plan.reference_width as u64,
            plan.reference_height as u64,
            plan.channels as u64,
        ),
        frames: plan.frames.len() as u64,
        largest_source_bytes: plan.largest_source_bytes,
        largest_map_nodes,
        scales: &scales,
        regions: &regions,
        weighted: stack.frame_weights.is_some() || stack.mosaic_panels.is_some(),
        mosaic_panels: stack.mosaic_panels.is_some(),
        scratch_directory: stack.scratch_directory.is_some(),
        band_memory_bytes: stack.band_memory_bytes,
    })
}

/// What a mosaic's integration gathers to match its panels' backgrounds, at
/// most: `SAMPLE_BYTES` of `batch/mosaic.rs`.
const MOSAIC_SAMPLE_BYTES: u64 = 128 * 1024 * 1024;

/// The sizes an estimate is worked out from, as plain numbers.
#[derive(Clone, Debug)]
struct Sizes<'a> {
    /// The reference grid's width, height and channels.
    reference: (u64, u64, u64),
    /// The frames.
    frames: u64,
    /// The largest source's samples, in bytes.
    largest_source_bytes: u64,
    /// The most nodes a warped frame's forward map has: 0 without a warp.
    largest_map_nodes: u64,
    /// Each candidate's scale.
    scales: &'a [u64],
    /// Each region's width and height, in reference pixels.
    regions: &'a [(u64, u64)],
    /// Whether the integration keeps a weight sum: it has frame weights or
    /// mosaic panels.
    weighted: bool,
    /// Whether the integration has mosaic panels.
    mosaic_panels: bool,
    /// Whether a scratch directory is named, so that whole frames are never
    /// integrated.
    scratch_directory: bool,
    /// [`BatchStackOptions::band_memory_bytes`].
    band_memory_bytes: usize,
}

/// `left` times `right`, or the refusal of sizes that overflow.
fn times(left: u64, right: u64) -> Result<u64> {
    left.checked_mul(right).ok_or_else(overflow)
}

/// `left` plus `right`, or the refusal of sizes that overflow.
fn plus(left: u64, right: u64) -> Result<u64> {
    left.checked_add(right).ok_or_else(overflow)
}

/// The estimate of `sizes`, every term an upper estimate of what the code
/// named beside it holds.
fn estimate(sizes: &Sizes<'_>) -> Result<DrizzleEvaluationMemory> {
    let (width, height, channels) = sizes.reference;
    let frames = sizes.frames;
    let sample = std::mem::size_of::<f32>() as u64;
    let samples = times(times(width, height)?, channels)?;
    // One plane of the reference grid: a registered frame, and each of the
    // integration's outputs.
    let frame_bytes = buffer_bytes(times(samples, sample)?)?;

    // `Outputs` of batch.rs: mean, variance, coverage and rejected counts,
    // and a weight sum when frames are weighted or panels feathered.
    let baseline_bytes = times(samples, if sizes.weighted { 20 } else { 16 })?;

    // `PackedFates`: two bits a sample in 64-bit words, for every frame,
    // and one frame's again while its atomic words are packed.
    let fate_words = samples.div_ceil(32);
    let fate_bytes = times(plus(frames, 1)?, times(fate_words, 8)?)?;

    // `for_each_band` of batch/bands.rs holds two sets of `rows` rows of
    // every frame. The frame being loaded is gone before them, and is
    // counted with them all the same.
    let mosaic_bytes = if sizes.mosaic_panels {
        MOSAIC_SAMPLE_BYTES
    } else {
        0
    };
    let as_length = |value: u64| usize::try_from(value).map_err(|_| overflow());
    // No product inside `band_rows` can overflow once a frame's bytes fit a
    // buffer.
    let rows = band_rows(
        (as_length(width)?, as_length(height)?, as_length(channels)?),
        as_length(frames)?,
        sizes.band_memory_bytes,
    ) as u64;
    let row_bytes = times(times(width, channels)?, sample)?;
    let band_set_bytes = times(times(rows, frames)?, row_bytes)?;
    let banded_bytes = plus(plus(times(band_set_bytes, 2)?, frame_bytes)?, mosaic_bytes)?;

    // `integrate_frames` of batch.rs. Its second pass holds both estimates,
    // 32 and 16 bytes a sample, the frame it reads and a bit per sample per
    // frame, before there are outputs or fates: 52 bytes a sample, of which
    // the outputs counted above cover 16. Its third pass holds less beside
    // the outputs and the fates: the second estimate and the frame it reads.
    // A mosaic's frames are first read once more for its panels' samples,
    // and the samples the banded integration gathered before it gave up are
    // held until the whole one returns: two sets and a frame at first, one
    // set through the passes.
    let keep_bytes = times(frames, times(samples.div_ceil(64), 8)?)?;
    let whole_bytes = plus(plus(times(samples, 36)?, keep_bytes)?, mosaic_bytes)?
        .max(plus(frame_bytes, times(mosaic_bytes, 2)?)?);
    let integration_bytes = if sizes.scratch_directory {
        banded_bytes
    } else {
        banded_bytes.max(whole_bytes)
    };

    // The sources drizzled together, and their forward maps: a warped
    // frame's nodes, and one drop shape per node for the candidates being
    // fed.
    let together = frames_together(sizes.largest_source_bytes, sizes.band_memory_bytes) as u64;
    let source_bytes = times(together, buffer_bytes(sizes.largest_source_bytes)?)?;
    let node_bytes = (std::mem::size_of::<(f64, f64)>() + std::mem::size_of::<DropShape>()) as u64;
    let map_bytes = times(
        together,
        buffer_bytes(times(sizes.largest_map_nodes, node_bytes)?)?,
    )?;

    // A sum and a weight per output sample of every candidate's drizzle of
    // every region, which `finish` turns into the result in place.
    let mut accumulator_bytes = 0_u64;
    for &scale in sizes.scales {
        for &(region_width, region_height) in sizes.regions {
            let pixels = times(times(region_width, scale)?, times(region_height, scale)?)?;
            let plane_bytes = buffer_bytes(times(times(pixels, channels)?, sample)?)?;
            accumulator_bytes = plus(accumulator_bytes, times(plane_bytes, 2)?)?;
        }
    }

    let drizzle_bytes = plus(plus(accumulator_bytes, source_bytes)?, map_bytes)?;
    let peak_bytes = plus(
        plus(baseline_bytes, fate_bytes)?,
        integration_bytes.max(drizzle_bytes),
    )?;
    Ok(DrizzleEvaluationMemory {
        baseline_bytes,
        fate_bytes,
        integration_bytes,
        source_bytes,
        map_bytes,
        accumulator_bytes,
        peak_bytes,
        retained_bytes: plus(baseline_bytes, accumulator_bytes)?,
        scratch_disk_bytes: times(frame_bytes, frames)?,
        whole_frame_fallback: !sizes.scratch_directory,
    })
}

#[cfg(test)]
mod tests {
    use super::super::plan::DrizzleSourceFrame;
    use super::super::plan::tests::{RGGB, mapping, warped};
    use super::*;
    use crate::drizzle::DrizzleOptions;
    use crate::{ReferenceRegion, RegisteredFrameMapping};

    const MEBIBYTE: u64 = 1024 * 1024;

    fn scaled(scale: u32) -> DrizzleOptions {
        DrizzleOptions {
            scale,
            drop_shrink: None,
        }
    }

    fn frames_of(mappings: &[RegisteredFrameMapping]) -> Vec<DrizzleSourceFrame<'_>> {
        mappings
            .iter()
            .map(|mapping| DrizzleSourceFrame {
                mapping,
                width: mapping.reference_width(),
                height: mapping.reference_height(),
                layout: None,
            })
            .collect()
    }

    /// Eight monochrome frames on a 200 by 100 reference.
    fn mono_mappings() -> Vec<RegisteredFrameMapping> {
        (0..8)
            .map(|frame| mapping(200, 100, 1, (0.25 * frame as f64, 0.0)))
            .collect()
    }

    #[test]
    fn each_term_follows_its_formula() {
        // Monochrome: eight 200 by 100 frames, once and twice the scale over
        // the whole grid, integrated with the defaults.
        let mappings = mono_mappings();
        let frames = frames_of(&mappings);
        let candidates = [scaled(1), scaled(2)];
        let plan = DrizzleEvaluationPlan {
            frames: &frames,
            candidates: &candidates,
            regions: &[],
            memory_budget_bytes: None,
        };
        let estimate =
            estimate_drizzle_evaluation_memory(&plan, &BatchStackOptions::default()).unwrap();
        // 20,000 samples: four outputs of four bytes.
        assert_eq!(estimate.baseline_bytes, 320_000);
        // 625 words a frame, nine times.
        assert_eq!(estimate.fate_bytes, 9 * 8 * 625);
        // Every row fits a band: two sets of 100 rows of eight frames of 800
        // bytes, and a loaded frame. Whole frames would take less: 36 bytes
        // a sample and eight frames' 313 words of decisions, 740,032.
        assert_eq!(estimate.integration_bytes, 2 * 100 * 8 * 800 + 80_000);
        assert!(estimate.whole_frame_fallback);
        // Four sources of 80,000 bytes, and no warp.
        assert_eq!(estimate.source_bytes, 320_000);
        assert_eq!(estimate.map_bytes, 0);
        // 200 by 100 and 400 by 200 output pixels, eight bytes each.
        assert_eq!(estimate.accumulator_bytes, 160_000 + 640_000);
        // The integration is the larger stage.
        assert_eq!(estimate.peak_bytes, 320_000 + 45_000 + 1_360_000);
        assert_eq!(estimate.retained_bytes, 320_000 + 800_000);
        assert_eq!(estimate.scratch_disk_bytes, 8 * 80_000);

        // Warped Bayer: five 70 by 50 mosaics on a 64 by 48 colour
        // reference, one of them warped, weighted, three times the scale
        // over a small region and the whole grid, with a scratch directory
        // and little band memory.
        let colour = mapping(64, 48, 3, (0.0, 0.0));
        let mappings = [
            colour.clone(),
            colour.clone(),
            warped(&colour),
            colour.clone(),
            colour,
        ];
        let frames = mappings
            .iter()
            .map(|mapping| DrizzleSourceFrame {
                mapping,
                width: 70,
                height: 50,
                layout: Some(RGGB),
            })
            .collect::<Vec<_>>();
        let candidates = [scaled(3)];
        let regions = [
            ReferenceRegion {
                x: 5,
                y: 7,
                width: 10,
                height: 8,
            },
            ReferenceRegion {
                x: 0,
                y: 0,
                width: 64,
                height: 48,
            },
        ];
        let plan = DrizzleEvaluationPlan {
            frames: &frames,
            candidates: &candidates,
            regions: &regions,
            memory_budget_bytes: None,
        };
        let stack = BatchStackOptions {
            frame_weights: Some(vec![vec![1.0, 2.0, 0.5]; 5]),
            scratch_directory: Some(std::env::temp_dir()),
            band_memory_bytes: 60_000,
            ..Default::default()
        };
        let estimate = estimate_drizzle_evaluation_memory(&plan, &stack).unwrap();
        // 9,216 samples, with a weight sum.
        assert_eq!(estimate.baseline_bytes, 9_216 * 20);
        assert_eq!(estimate.fate_bytes, 6 * 8 * 288);
        // Half the band memory holds seven rows of five frames of 768 bytes.
        assert_eq!(estimate.integration_bytes, 2 * 7 * 5 * 768 + 9_216 * 4);
        assert!(!estimate.whole_frame_fallback);
        // Two 14,000 byte mosaics fit half the band memory.
        assert_eq!(estimate.source_bytes, 2 * 14_000);
        // Six by five nodes, each a position and a drop shape.
        let node = 16 + std::mem::size_of::<DropShape>() as u64;
        assert_eq!(estimate.map_bytes, 2 * 30 * node);
        // 30 by 24 and 192 by 144 output pixels of three channels.
        let accumulators = 8 * 3 * (30 * 24) + 8 * 3 * (192 * 144);
        assert_eq!(estimate.accumulator_bytes, accumulators);
        // The drizzle is the larger stage.
        assert_eq!(
            estimate.peak_bytes,
            9_216 * 20 + 6 * 8 * 288 + accumulators + 28_000 + 60 * node
        );
        assert_eq!(estimate.retained_bytes, 9_216 * 20 + accumulators);
        assert_eq!(estimate.scratch_disk_bytes, 5 * 9_216 * 4);
    }

    #[test]
    fn the_fallback_is_budgeted_without_a_scratch_directory() {
        // Band memory for one row a band: whole frames hold far more.
        let mappings = mono_mappings();
        let frames = frames_of(&mappings);
        let candidates = [scaled(1)];
        let plan = DrizzleEvaluationPlan {
            frames: &frames,
            candidates: &candidates,
            regions: &[],
            memory_budget_bytes: None,
        };
        let unnamed = BatchStackOptions {
            band_memory_bytes: 2 * 8 * 800,
            ..Default::default()
        };
        let named = BatchStackOptions {
            scratch_directory: Some(std::env::temp_dir()),
            ..unnamed.clone()
        };
        let banded = 2 * 8 * 800 + 80_000;
        let whole = 36 * 20_000 + 8 * 8 * 313;
        let with_fallback = estimate_drizzle_evaluation_memory(&plan, &unnamed).unwrap();
        assert!(with_fallback.whole_frame_fallback);
        assert_eq!(with_fallback.integration_bytes, whole);
        let without = estimate_drizzle_evaluation_memory(&plan, &named).unwrap();
        assert!(!without.whole_frame_fallback);
        assert_eq!(without.integration_bytes, banded);
        // Nothing else depends on the directory but the peak: the
        // integration's with the fallback, the drizzle's of one source and
        // one result without.
        assert_eq!(
            with_fallback.peak_bytes,
            with_fallback.baseline_bytes + with_fallback.fate_bytes + whole
        );
        assert_eq!(
            DrizzleEvaluationMemory {
                integration_bytes: banded,
                whole_frame_fallback: false,
                peak_bytes: without.baseline_bytes + without.fate_bytes + 160_000 + 80_000,
                ..with_fallback
            },
            without
        );
        // Whole frames hold both estimates, a frame and the decisions before
        // there are outputs: the peak covers that, and the third pass.
        assert_eq!(std::mem::size_of::<crate::batch::FirstEstimate>(), 32);
        assert_eq!(std::mem::size_of::<crate::batch::Moments>(), 16);
        let second_pass = (32 + 16 + 4) * 20_000 + 8 * 8 * 313;
        let third_pass = with_fallback.baseline_bytes
            + with_fallback.fate_bytes
            + (16 + 4) * 20_000
            + 8 * 8 * 313;
        assert!(with_fallback.peak_bytes >= second_pass);
        assert!(with_fallback.peak_bytes >= third_pass);
    }

    #[test]
    fn panels_weigh_the_baseline() {
        let mappings = mono_mappings();
        let frames = frames_of(&mappings);
        let candidates = [scaled(1)];
        let plan = DrizzleEvaluationPlan {
            frames: &frames,
            candidates: &candidates,
            regions: &[],
            memory_budget_bytes: None,
        };
        let plain = estimate_drizzle_evaluation_memory(&plan, &BatchStackOptions::default());
        let plain = plain.unwrap();
        assert_eq!(plain.baseline_bytes, 16 * 20_000);

        // Frame weights add a weight sum to the outputs and nothing else.
        let weighted = BatchStackOptions {
            frame_weights: Some(vec![vec![1.5]; 8]),
            ..Default::default()
        };
        let weighted = estimate_drizzle_evaluation_memory(&plan, &weighted).unwrap();
        assert_eq!(weighted.baseline_bytes, 20 * 20_000);
        assert_eq!(weighted.integration_bytes, plain.integration_bytes);
        assert_eq!(weighted.peak_bytes, plain.peak_bytes + 4 * 20_000);
        assert_eq!(weighted.retained_bytes, plain.retained_bytes + 4 * 20_000);

        // Panels add it too, and the samples their backgrounds are matched
        // from. With a scratch directory that is one set beside the bands.
        let panels = |scratch_directory| {
            let stack = BatchStackOptions {
                mosaic_panels: Some(vec![0, 0, 0, 0, 1, 1, 1, 1]),
                scratch_directory,
                ..Default::default()
            };
            estimate_drizzle_evaluation_memory(&plan, &stack).unwrap()
        };
        let banded = panels(Some(std::env::temp_dir()));
        assert_eq!(banded.baseline_bytes, 20 * 20_000);
        assert_eq!(
            banded.integration_bytes,
            plain.integration_bytes + 128 * MEBIBYTE
        );
        assert_eq!(
            banded.peak_bytes,
            plain.peak_bytes + 4 * 20_000 + 128 * MEBIBYTE
        );
        // Without one, whole frames may be integrated while the banded
        // integration's samples are still held: a frame and two sets, which
        // here is more than the bands or the whole frames' passes take.
        let whole = panels(None);
        assert_eq!(whole.baseline_bytes, 20 * 20_000);
        assert_eq!(whole.integration_bytes, 80_000 + 2 * 128 * MEBIBYTE);
        assert_eq!(
            whole.peak_bytes,
            whole.baseline_bytes + whole.fate_bytes + whole.integration_bytes
        );
        // Frames large enough take more through the passes: 36 bytes a
        // sample, the decisions and one set.
        let mappings = vec![mapping(4000, 3000, 1, (0.0, 0.0)); 8];
        let frames = frames_of(&mappings);
        let plan = DrizzleEvaluationPlan {
            frames: &frames,
            ..plan
        };
        let stack = BatchStackOptions {
            mosaic_panels: Some(vec![0, 0, 0, 0, 1, 1, 1, 1]),
            ..Default::default()
        };
        let large = estimate_drizzle_evaluation_memory(&plan, &stack).unwrap();
        assert_eq!(
            large.integration_bytes,
            36 * 12_000_000 + 8 * 8 * 187_500 + 128 * MEBIBYTE
        );
    }

    #[test]
    fn the_integration_s_options_are_checked_first() {
        let mappings = mono_mappings();
        let frames = frames_of(&mappings);
        let candidates = [scaled(1)];
        let plan = DrizzleEvaluationPlan {
            frames: &frames,
            candidates: &candidates,
            regions: &[],
            memory_budget_bytes: None,
        };
        let refusal =
            |stack: BatchStackOptions| match estimate_drizzle_evaluation_memory(&plan, &stack) {
                Err(Error::Stack(message)) => message,
                other => panic!("{other:?}"),
            };
        assert_eq!(
            refusal(BatchStackOptions {
                frame_weights: Some(vec![vec![1.0]; 7]),
                ..Default::default()
            }),
            "batch stack has 7 frame weights for 8 frames"
        );
        assert_eq!(
            refusal(BatchStackOptions {
                mosaic_panels: Some(vec![0; 3]),
                ..Default::default()
            }),
            "mosaic_panels must contain one panel ID per registered frame"
        );
        assert_eq!(
            refusal(BatchStackOptions {
                minimum_sigma: 0.0,
                ..Default::default()
            }),
            "invalid batch rejection options"
        );
        // A frame's weights are per reference channel.
        let mut weights = vec![vec![1.0]; 8];
        weights[5] = vec![1.0, 1.0, 1.0];
        assert_eq!(
            refusal(BatchStackOptions {
                frame_weights: Some(weights),
                ..Default::default()
            }),
            "frame 5 has 3 weights for 1 channel(s)"
        );
        // The plan's own refusals come before the stack's.
        let none = DrizzleEvaluationPlan {
            candidates: &[],
            ..plan
        };
        assert!(matches!(
            estimate_drizzle_evaluation_memory(&none, &BatchStackOptions {
                minimum_sigma: 0.0,
                ..Default::default()
            }),
            Err(Error::Stack(message)) if message == "a drizzle evaluation needs at least one candidate"
        ));
    }

    #[test]
    fn a_budget_does_not_change_the_estimate() {
        let mappings = mono_mappings();
        let frames = frames_of(&mappings);
        let candidates = [scaled(2)];
        let plan = DrizzleEvaluationPlan {
            frames: &frames,
            candidates: &candidates,
            regions: &[],
            memory_budget_bytes: None,
        };
        let stack = BatchStackOptions::default();
        let free = estimate_drizzle_evaluation_memory(&plan, &stack).unwrap();
        let tight = DrizzleEvaluationPlan {
            memory_budget_bytes: Some(1),
            ..plan
        };
        assert_eq!(
            estimate_drizzle_evaluation_memory(&tight, &stack).unwrap(),
            free
        );
    }

    #[test]
    fn sizes_that_overflow_are_refused() {
        let modest = Sizes {
            reference: (200, 100, 1),
            frames: 8,
            largest_source_bytes: 80_000,
            largest_map_nodes: 0,
            scales: &[4],
            regions: &[(200, 100)],
            weighted: false,
            mosaic_panels: false,
            scratch_directory: false,
            band_memory_bytes: 1 << 30,
        };
        assert!(estimate(&modest).is_ok());
        let half = u64::MAX / 2;
        let cases = [
            // A grid whose samples overflow, and one whose outputs do.
            Sizes {
                reference: (1 << 40, 1 << 40, 1),
                regions: &[(1 << 40, 1 << 40)],
                ..modest.clone()
            },
            Sizes {
                reference: (1 << 31, 1 << 31, 1),
                regions: &[(16, 16)],
                ..modest.clone()
            },
            Sizes {
                reference: (half, 1, 3),
                regions: &[(16, 16)],
                ..modest.clone()
            },
            // Frames without number: their fates.
            Sizes {
                frames: half,
                ..modest.clone()
            },
            // Bands of one row of every frame.
            Sizes {
                reference: (1 << 21, 1, 1),
                frames: 1 << 40,
                regions: &[(16, 1)],
                ..modest.clone()
            },
            // A source no buffer holds, and four of one that a buffer does.
            Sizes {
                largest_source_bytes: half + 1,
                ..modest.clone()
            },
            Sizes {
                largest_source_bytes: half,
                band_memory_bytes: usize::MAX,
                regions: &[(1 << 28, 1 << 28)],
                ..modest.clone()
            },
            // Maps.
            Sizes {
                largest_map_nodes: half,
                ..modest.clone()
            },
            // One result too large for a buffer, and results whose sum
            // overflows.
            Sizes {
                regions: &[(1 << 30, 1 << 30)],
                ..modest.clone()
            },
            Sizes {
                scales: &[4, 4, 4, 4],
                regions: &[(1 << 28, 1 << 28), (1 << 28, 1 << 28)],
                ..modest.clone()
            },
            // Scratch files.
            Sizes {
                reference: (1 << 15, 1 << 15, 1),
                frames: 1 << 33,
                regions: &[(16, 16)],
                scratch_directory: true,
                ..modest.clone()
            },
        ];
        for (case, sizes) in cases.iter().enumerate() {
            match estimate(sizes) {
                Err(Error::Stack(message)) => {
                    assert_eq!(message, "drizzle evaluation sizes overflow", "case {case}")
                }
                other => panic!("case {case}: {other:?}"),
            }
        }
    }
}
